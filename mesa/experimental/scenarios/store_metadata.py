"""Durably store metadata: store manifest, scenario manifest, and status log.

Store-agnostic; reusable by any persistent store implementation. It deals only
with the small root-written files that describe a parameter sweep:

- ``store.json``      written first, read first; carries the version number
                      of the storage format, a description of the config,
                      and a list of all sessions. A sweep has one session, plus
                      one for every time it was resumed. Each session holds
                      provenance information about which mesa version and, if
                      available, which version of the model files was used.
- ``scenarios.json``  the authoritative, seed-complete ensemble of scenarios.
- ``status.log``      A log of the status of each scenario run. Append-only JSON
                      lines, root-written, replayed with tolerance for a torn
                      final line. The last line of a run counts. A run that
                      isn't in the log is PENDING. A PENDING line is only
                      written when a sweep is resumed, for a run that is going
                      to be repeated. Every line records the session
                      that produced it. A SUCCEEDED line is the *commit point*
                      of a run: the run's data counts only if it lies in the
                      files of the session named on that line.

"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import time
import warnings
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import RunId, Status
from mesa.utils import convert_numpy_scalar

if TYPE_CHECKING:
    from mesa import Model
    from mesa.scenarios import Scenario

#: Bump on any change to file layout, filename conventions, or the schema of
#: the files below. ``DiskStore.from_directory`` refuses other versions.
#: Version 3: every ``status.log`` line records the ``session`` that wrote it,
#: and ``store.json`` records the durability mode.
#: Version 4: a ``scenarios.json`` entry keeps the user's parameters apart from
#: Mesa's own information, and its ``rng`` block holds the full state of the
#: seed sequence and, for a generator that was already drawn from, its current
#: state.
#: Version 5: ``store.json`` holds the config, the schemas and the provenance of
#: every session, and a SUCCEEDED line in ``status.log`` holds the number of rows
#: the run wrote to each output. ``scenarios.json`` marks tuples, and dicts with
#: keys that aren't text (see ``_encode_parameter``).
#: Version 6: every run is a separate Arrow stream in a worker file, with its ids in
#: the metadata of the schema instead of in columns. ``store.json`` has no schemas.
#: Version 7: a run that was aborted is FAILED in ``status.log``, and no longer ABORTED.
STORE_FORMAT_VERSION = 7

STORE_MANIFEST = "store.json"
SCENARIOS_MANIFEST = "scenarios.json"
STATUS_LOG = "status.log"


def _json_default(obj: object) -> Any:
    """Convert numpy scalars to JSON-native types; reject everything else."""
    try:
        return convert_numpy_scalar(obj)
    except TypeError:
        raise TypeError(
            f"{type(obj).__name__} is not JSON-serializable; scenario parameters "
            "must be JSON-native, tuples or numpy scalars"
        ) from None


# ---------------------------------------------------------------------------
# store.json
# ---------------------------------------------------------------------------


def write_store_manifest(
    store_dir: Path,
    *,
    session: str,
    durability: str = "flush",
    provenance: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Write ``store.json``. Fails if it already exists.

    Args:
        store_dir: root directory of the store.
        session: token of the creating session (first entry of the session list).
            Resuming the sweep adds an entry with ``add_session``.
        durability: the store's durability mode, so a reloaded store reports it.
        provenance: informational, non-gating metadata about this session.
            Build this via ``collect_provenance`` before calling.
        config: ``RunConfiguration.describe()`` of the config of the sweep, which
            does gate resuming it.

    We dump the manifest to a string first to avoid writing partial data to the
    file if an error occurs during serialization.

    """
    manifest = {
        "store_format_version": STORE_FORMAT_VERSION,
        "sessions": [{"id": session, "provenance": provenance or {}}],
        "durability": durability,
        "config": config or {},
    }

    content = json.dumps(
        manifest,
        indent=2,
    )

    path = store_dir / STORE_MANIFEST
    with path.open("x") as f:  # "x": creation is a one-time event; fail loud
        f.write(content)


def read_store_manifest(store_dir: Path) -> dict[str, Any]:
    """Read and return ``store.json`` as a dict."""
    with (store_dir / STORE_MANIFEST).open() as f:
        return json.load(f)


def add_session(
    store_dir: Path, session: str, provenance: dict[str, Any] | None = None
) -> None:
    """Append a session to the manifest's ordered session list.

    Args:
        store_dir: root directory of the store.
        session: session token.
        provenance: see ``write_store_manifest``.

    This function is only executed from a root. Appending a session token
    means rewriting the entire file, since we cannot append to a JSON file.
    The rewrite is atomic (write to a temp file, sync it, then
    ``os.replace``), so a reader never observes a half-written manifest, also
    after a node crash.

    This is the only read-modify-write in the store; it is safe because
    exactly one root process exists per session.
    """
    manifest = read_store_manifest(store_dir)
    manifest["sessions"].append({"id": session, "provenance": provenance or {}})
    tmp = store_dir / (STORE_MANIFEST + ".tmp")
    with tmp.open("w") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, store_dir / STORE_MANIFEST)


def _mesa_version() -> str | None:
    """Private helper function which returns mesa version."""
    try:
        import mesa  # noqa: PLC0415

        return getattr(mesa, "__version__", None)
    except Exception:
        return None


def _model_git_provenance(model_class: type | None) -> dict[str, Any]:
    """Best-effort git commit + dirty flag for the tree containing the model.

    Locates the model class's source file and runs git against its
    directory, so the recorded commit describes the user's model code —
    the code whose provenance a resumer actually cares about — not Mesa's
    installed source. Returns {} if the model isn't in a checkout, its
    source can't be located (e.g. defined in a notebook or REPL), the source
    file is not tracked by Git, or git is unavailable. Never raises.

    This requires that git is available from the command line.

    """
    if model_class is None:
        return {}

    try:
        source_file = inspect.getfile(model_class)
    except (TypeError, OSError):
        # builtin, dynamically generated, or no source on disk
        return {}

    repo = Path(source_file).resolve().parent
    try:
        subprocess.run(
            [  # noqa: S607
                "git",
                "--literal-pathspecs",
                "ls-files",
                "--error-unmatch",
                "--",
                str(Path(source_file).resolve()),
            ],
            cwd=repo,
            capture_output=True,
            timeout=5,
            check=True,
        )
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = (
            subprocess.run(
                ["git", "status", "--porcelain"],  # noqa: S607
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
            != ""
        )
        return {"commit": commit, "dirty": dirty, "source_path": source_file}
    except Exception:
        return {}


def collect_provenance(
    *,
    model_class: type[Model] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble informational, non-gating store provenance.

    Every field is best-effort: anything that cannot be determined is
    omitted rather than raising, because provenance never gates resume —
    it only lets a human judge whether a store's runs came from code they
    trust.
    """
    provenance: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
    }

    if (mesa_version := _mesa_version()) is not None:
        provenance["mesa_version"] = mesa_version

    git = _model_git_provenance(model_class)  # {"commit": ..., "dirty": ...} or {}
    if git:
        provenance["git"] = git

    if extra:
        provenance["extra"] = extra

    return provenance


# ---------------------------------------------------------------------------
# scenarios.json
# ---------------------------------------------------------------------------


# Mark the values in scenarios.json that JSON can't keep apart from others
_TUPLE = "__tuple__"
_DICT = "__dict__"


def _encode_parameter(value: Any) -> Any:
    """Return a parameter in a form that JSON gives back unchanged.

    JSON turns a tuple into a list, and the keys of a dict into text. So a tuple
    becomes ``{"__tuple__": [...]}``, and a dict with other keys than text becomes
    ``{"__dict__": [[key, value], ...]}``, also inside other lists and dicts.
    ``_decode_parameter`` does the reverse.

    Raises:
        TypeError: for a member of an enum. JSON would store that of a ``StrEnum``
            or an ``IntEnum`` as normal text or a number.
    """
    if isinstance(value, Enum):
        raise TypeError(
            f"{value!r} is a member of an enum, which can't be stored as a scenario "
            "parameter. Use its value in the scenario instead, and turn that into "
            "the member again in your model"
        )
    if isinstance(value, tuple):
        return {_TUPLE: [_encode_parameter(item) for item in value]}
    if isinstance(value, list):
        return [_encode_parameter(item) for item in value]
    if isinstance(value, dict):
        # A dict that uses one of the marks as a key is marked itself as well
        if all(isinstance(key, str) and key not in (_TUPLE, _DICT) for key in value):
            return {
                _encode_parameter(key): _encode_parameter(item)
                for key, item in value.items()
            }
        return {
            _DICT: [
                [_encode_parameter(key), _encode_parameter(item)]
                for key, item in value.items()
            ]
        }
    return value


def _decode_parameter(value: Any) -> Any:
    """Return the parameter that ``_encode_parameter`` was given."""
    if isinstance(value, list):
        return [_decode_parameter(item) for item in value]
    if isinstance(value, dict):
        if _TUPLE in value:
            return tuple(_decode_parameter(item) for item in value[_TUPLE])
        if _DICT in value:
            return {
                _decode_parameter(key): _decode_parameter(item)
                for key, item in value[_DICT]
            }
        return {key: _decode_parameter(item) for key, item in value.items()}
    return value


def write_scenarios_manifest(store_dir: Path, scenarios: list[Scenario]) -> None:
    """Write the authoritative, seed-complete scenario manifest.

    Args:
        store_dir: root directory of the store.
        scenarios: scenarios to write.

    Serializes each scenario via ``Scenario._to_dict()``, which keeps the user's
    parameters apart from the scenario's ids and the description of its random
    number generator. ``read_scenarios_manifest`` rebuilds scenarios that
    behave exactly like these.

    The other parameters in a scenario are cast to python native types. So e.g.,
    a np.int64 is cast to a python int. Tuples, and dicts with other keys than
    text, are marked so they come back unchanged. A named tuple comes back as a
    normal tuple. A member of an enum raises a ``TypeError``.

    We dump the manifest to a string first to avoid writing partial data to the file
    if an error occurs during serialization.

    """
    entries = [scenario._to_dict() for scenario in scenarios]
    for entry in entries:
        entry["parameters"] = {
            name: _encode_parameter(value)
            for name, value in entry["parameters"].items()
        }
    content = json.dumps(entries, default=_json_default, indent=2)
    with (store_dir / SCENARIOS_MANIFEST).open("x") as f:
        f.write(content)


def read_scenarios_manifest(
    store_dir: Path, scenario_class: type[Scenario]
) -> list[Scenario]:
    """Reconstruct scenarios from the manifest.

    Args:
        store_dir: root directory of the store.
        scenario_class: the concrete Scenario subclass to instantiate. JSON
            cannot carry the class safely, so the caller supplies it — this
            matches how ``DiskStore.from_directory`` invokes it.

    Returns:
        Scenario instances, in manifest order, that behave exactly like the
        ones that were written: the same random streams, and the same further
        replications when spawned. See ``Scenario._from_dict``.
    """
    with (store_dir / SCENARIOS_MANIFEST).open() as f:
        entries = json.load(f)
    for entry in entries:
        entry["parameters"] = {
            name: _decode_parameter(value)
            for name, value in entry["parameters"].items()
        }

    return [scenario_class._from_dict(entry) for entry in entries]


# ---------------------------------------------------------------------------
# status.log
# ---------------------------------------------------------------------------


class StatusEntry(NamedTuple):
    """The last recorded status of one run, as replayed from ``status.log``."""

    status: Status
    failure: FailureInfo | None
    session: str
    rows: dict[str, int] | None = None


def _drop_torn_tail(path: Path) -> None:
    """Cut ``path`` back to its last newline, dropping a torn final line."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        content = f.read()
        if not content or content.endswith(b"\n"):
            return
        warnings.warn(
            f"dropping torn final line of {STATUS_LOG}", UserWarning, stacklevel=3
        )
        f.truncate(content.rfind(b"\n") + 1)


class StatusLog:
    """Root-side, append-only handle on ``status.log``.

    Keeps one line-buffered file handle open instead of reopening the file for
    every status line, which on a shared filesystem costs a metadata round trip
    per run. Line buffering hands every completed line to the OS immediately,
    so a root killed at any point loses at most the line it was writing (the
    reader tolerates a torn final line).

    Surviving a *node* crash needs an ``fsync``. It happens on the first append
    after ``sync_interval`` seconds have passed, and on ``close``. Losing the
    unsynced tail is safe by design: a run whose status line is missing reads as
    PENDING and is simply run again. Data it wrote is ignored, because a run's
    data only counts in the session named on its SUCCEEDED line.

    A kill of the root mid-append can leave a torn final line without a
    newline. Opening the log cuts it off, so a new line is never glued onto it.
    The run it recorded reads as PENDING, the same as ``read_status`` treats it.

    Not safe for concurrent writers; only the root writes the log.
    """

    def __init__(self, store_dir: Path, *, sync_interval: float = 5.0):
        """Open (creating if needed) ``status.log`` in ``store_dir`` for appending.

        Args:
            store_dir: root directory of the store.
            sync_interval: minimum seconds between ``fsync`` calls while appending.
        """
        path = store_dir / STATUS_LOG
        _drop_torn_tail(path)
        self._file = path.open("a", buffering=1)
        self._sync_interval = sync_interval
        self._last_sync = time.monotonic()
        self._dirty = False

    def append(
        self,
        run_id: RunId,
        status: Status,
        failure: FailureInfo | None = None,
        *,
        session: str,
        rows: dict[str, int] | None = None,
    ) -> None:
        """Append one status line.

        Args:
            run_id: run_id of the current run.
            status: status of the current run.
            failure: failure info from the current run.
            session: the session that produced this status. For SUCCEEDED
                this is the session whose files hold the run's data.
            rows: for SUCCEEDED, the number of rows the run wrote to each output.
        """
        line: dict[str, Any] = {
            "scenario_id": run_id.scenario_id,
            "replication_id": run_id.replication_id,
            "status": status.value,
            "session": session,
        }
        if rows is not None:
            line["rows"] = rows
        if failure is not None:
            line["failure"] = {
                "origin": failure.origin.value,
                "exception_type": failure.exception_type,
                "message": failure.message,
                "traceback": failure.traceback,
            }
        self._file.write(json.dumps(line) + "\n")
        self._dirty = True
        if time.monotonic() - self._last_sync >= self._sync_interval:
            self.sync()

    def sync(self) -> None:
        """Force everything appended so far to stable storage."""
        if self._file.closed or not self._dirty:
            return
        self._file.flush()
        os.fsync(self._file.fileno())
        self._dirty = False
        self._last_sync = time.monotonic()

    def close(self) -> None:
        """Sync and close the handle. Safe to call more than once."""
        if self._file.closed:
            return
        self.sync()
        self._file.close()

    def __enter__(self) -> StatusLog:
        """Return self, for use as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the log on leaving the ``with`` block."""
        self.close()


def read_status(
    store_dir: Path,
) -> dict[RunId, StatusEntry]:
    """Read the status log and return the latest read status for each unique run.

    Args:
        store_dir: root directory of the store.

    Tolerates exactly one torn line: a final one without a newline, which a hard
    kill of the root mid-append can leave behind. It is dropped with a warning,
    even if only the newline is missing, because opening the log to resume the
    sweep drops it as well. The run it recorded simply reads as PENDING, which
    resume handles by re-running. A malformed line that does end with a newline
    is not a torn-tail artifact but corruption, and raises.

    Returns:
        Mapping of RunId to its final ``StatusEntry`` (status, failure or
        None, the session that recorded it, and the number of rows the run
        wrote to each output, or None). Runs never marked do not
        appear; callers derive PENDING from the scenario manifest minus this
        mapping.
    """
    path = store_dir / STATUS_LOG
    result: dict[RunId, StatusEntry] = {}
    if not path.exists():
        return result

    complete, _, torn = path.read_bytes().rpartition(b"\n")
    if torn:
        warnings.warn(
            f"dropping torn final line of {STATUS_LOG}", UserWarning, stacklevel=2
        )
    lines = complete.splitlines()
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            entry = json.loads(raw)
        except ValueError as e:  # not JSON, or not even text
            raise ValueError(
                f"corrupt {STATUS_LOG}: undecodable line {i + 1} of "
                f"{len(lines)} is not a torn tail"
            ) from e

        run_id = RunId(entry["scenario_id"], entry["replication_id"])
        failure = None
        if (f := entry.get("failure")) is not None:
            failure = FailureInfo(
                origin=FailureOrigin(f["origin"]),
                exception_type=f["exception_type"],
                message=f["message"],
                traceback=f["traceback"],
            )
        result[run_id] = StatusEntry(
            Status(entry["status"]), failure, entry["session"], entry.get("rows")
        )
    return result
