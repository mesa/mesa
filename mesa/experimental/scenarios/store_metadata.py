"""Durably store metadata: store manifest, scenario manifest, and status log.

Store-agnostic; reusable by any persistent store implementation. It deals only
with the small root-written files that describe a parameter sweep:

- ``store.json``      written first, read first; carries the version number
                      of the storage format, a list of all sessions (in
                      case of e.g., resume after a timeout), and provenance
                      information about which mesa version and, if available,
                      which version of the model files.
- ``scenarios.json``  the authoritative, seed-complete ensemble of scenarios.
- ``status.log``      A log of the status of each scenario run. Append-only JSON
                      lines, root-written, replayed with tolerance for a torn
                      final line. This log only contains ABORTED, SUCCEEDED,
                      or FAILED. By comparing with scenarios.json, PENDING runs
                      can easily be identified.

"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import RunId, Status
from mesa.utils import convert_numpy_scalar

if TYPE_CHECKING:
    from mesa import Model
    from mesa.experimental.scenarios.scenario import Scenario

#: Bump on any change to file layout, filename conventions, or the schema of
#: the files below. PR 5 only records this; enforcement on resume is PR 8.
#: Version 3 adds the optional ``bit_generator_state`` key to scenarios.json.
STORE_FORMAT_VERSION = 3

#: Format versions this code can read. Version 2 stores predate
#: ``bit_generator_state`` and are still readable; their scenarios restart
#: from the seed sequence instead of a saved bit generator state.
SUPPORTED_STORE_FORMAT_VERSIONS = (2, STORE_FORMAT_VERSION)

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
            "must be JSON-native or numpy scalars"
        ) from None


# ---------------------------------------------------------------------------
# store.json
# ---------------------------------------------------------------------------


def write_store_manifest(
    store_dir: Path,
    *,
    session: str,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Write ``store.json``. Fails if it already exists.

    Args:
        store_dir: root directory of the store.
        session: token of the creating session (first entry of the session list).
        provenance: informational, non-gating metadata to record alongside the
            manifest. Build this via ``collect_provenance`` before calling.

    We dump the manifest to a string first to avoid writing partial data to the
    file if an error occurs during serialization.

    """
    manifest = {
        "store_format_version": STORE_FORMAT_VERSION,
        "sessions": [session],
        "provenance": provenance or {},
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


def add_session(store_dir: Path, session: str) -> None:
    """Append a session token to the manifest's ordered session list.

    Args:
        store_dir: root directory of the store.
        session: session token.

    This function is only executed from a root. Appending a session token
    means rewriting the entire file, since we cannot append to a JSON file.
    The rewrite is atomic (write to a temp file, then
    ``os.replace``), so a reader never observes a half-written manifest.

    This is the only read-modify-write in the store; it is safe because
    exactly one root process exists per session.
    """
    manifest = read_store_manifest(store_dir)
    manifest["sessions"].append(session)
    tmp = store_dir / (STORE_MANIFEST + ".tmp")
    with tmp.open("w") as f:
        json.dump(manifest, f, indent=2)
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


def write_scenarios_manifest(store_dir: Path, scenarios: list[Scenario]) -> None:
    """Write the authoritative, seed-complete scenario manifest.

    Args:
        store_dir: root directory of the store.
        scenarios: scenarios to write.

    Serializes each scenario via ``to_dict()``: user parameters plus
    ``scenario_id``, ``replication_id``, ``seed_sequence_entropy``,
    ``seed_sequence_spawn_key``, ``seed_sequence_pool_size``,
    ``generator_class``, and ``bit_generator_state``. Together these
    round-trip the SeedSequence bit-exactly.

    The bit_generator_state carries the generator's current state in
    JSON-native form, so a generator that has already drawn numbers resumes
    at the same position on read. Stores written before this key existed
    (format version 2) fall back to the seed sequence start.

    The other parameters in a scenario are cast to python native types. So e.g.,
    a np.int64 is cast to a python int.

    We dump the manifest to a string first to avoid writing partial data to the file
    if an error occurs during serialization.

    """
    entries = [scenario.to_dict() for scenario in scenarios]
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
            matches how resume (PR 8) will invoke it.

    Returns:
        Scenario instances with bit-exact SeedSequences and the original
        generator class, in manifest order. When the entry carries a
        ``bit_generator_state`` the rng is restored to that saved position
        in the stream; entries without the key (format version 2 stores)
        restart from the seed sequence, exactly as before.
    """
    with (store_dir / SCENARIOS_MANIFEST).open() as f:
        entries = json.load(f)

    scenarios = []
    for entry in entries:
        entropy = entry.pop("seed_sequence_entropy")
        spawn_key = tuple(entry.pop("seed_sequence_spawn_key"))
        pool_size = entry.pop("seed_sequence_pool_size")
        generator_class = entry.pop("generator_class")
        scenario_id = entry.pop("scenario_id")
        replication_id = entry.pop("replication_id")
        bit_generator_state = entry.pop("bit_generator_state", None)

        seed_seq = np.random.SeedSequence(
            entropy, spawn_key=spawn_key, pool_size=pool_size
        )
        try:
            bg_class = getattr(np.random, generator_class)
        except AttributeError as e:
            # mirrors Scenario.__setstate__
            raise NotImplementedError(
                "only default numpy generators are currently supported"
            ) from e
        # default_rng passes a Generator through unchanged, so the
        # reconstructed scenario keeps this bit generator class rather than
        # being collapsed to PCG64.
        rng = np.random.Generator(bg_class(seed_seq))
        if bit_generator_state is not None:
            # Restore the saved position in the stream. Entries written by
            # format version 2 stores carry no bit_generator_state and keep
            # the seed sequence start, as before.
            rng.bit_generator.state = bit_generator_state

        scenarios.append(
            scenario_class(
                rng=rng,
                scenario_id=scenario_id,
                replication_id=replication_id,
                **entry,
            )
        )
    return scenarios


# ---------------------------------------------------------------------------
# status.log
# ---------------------------------------------------------------------------


def append_status(
    store_dir: Path,
    run_id: RunId,
    status: Status,
    failure: FailureInfo | None = None,
) -> None:
    """Append one status line. Root-only.

    Args:
        store_dir: root directory of the store.
        run_id: run_id of the current run.
        status: status of the current run.
        failure: failure info from the current run.

    One JSON object per line; the write is flushed so a completed run's
    status survives if the root is being killed immediately after. Opening per
    append keeps this function stateless; a store may later hold the handle
    open if append frequency warrants it.
    """
    line: dict[str, Any] = {
        "scenario_id": run_id.scenario_id,
        "replication_id": run_id.replication_id,
        "status": status.value,
    }
    if failure is not None:
        line["failure"] = {
            "origin": failure.origin.value,
            "exception_type": failure.exception_type,
            "message": failure.message,
            "traceback": failure.traceback,
        }
    with (store_dir / STATUS_LOG).open("a") as f:
        f.write(json.dumps(line) + "\n")
        f.flush()


def read_status(
    store_dir: Path,
) -> dict[RunId, tuple[Status, FailureInfo | None]]:
    """Read the status log and return the latest read status for each unique run.

    Args:
        store_dir: root directory of the store.

    Tolerates exactly one torn line: the final one, which a hard kill of the
    root mid-append can leave behind. It is dropped with a warning — the run
    it recorded simply reads as PENDING, which resume handles by re-running.
    A malformed line anywhere *before* the tail is not a torn-tail artifact
    but corruption, and raises.

    Returns:
        Mapping of RunId to its final (Status, FailureInfo or None). Runs
        never marked do not appear; callers derive PENDING from the scenario
        manifest minus this mapping.
    """
    path = store_dir / STATUS_LOG
    result: dict[RunId, tuple[Status, FailureInfo | None]] = {}
    if not path.exists():
        return result

    lines = path.read_text().splitlines()
    last = len(lines) - 1
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError as e:
            if i == last:
                warnings.warn(
                    f"dropping torn final line of {STATUS_LOG}",
                    UserWarning,
                    stacklevel=2,
                )
                break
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
        result[run_id] = (Status(entry["status"]), failure)
    return result
