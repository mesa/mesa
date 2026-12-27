"""DiskStore — durable, resumable Store backed by Arrow IPC and JSON manifests.

The root-side counterpart to ``disk_writer``. It owns the store directory,
writes the JSON manifests, records status, and reads outcomes back by fanning
over the per-worker Arrow files.

Layout::

    store_dir/
    ├── store.json          # format version, sessions with provenance, durability, config
    ├── scenarios.json      # authoritative, seed-complete (written once)
    ├── status.log          # append-only, root-written, torn-tail-tolerant, session-tagged
    └── outputs/
        └── {output_name}/
            └── worker-{session}-{host}-{uuid}.arrow

Two construction paths:

- ``DiskStore(store_dir, ...)`` prepares a NEW store directory and mints a
  session token, but does not yet write ``store.json`` — that happens in
  ``write_scenarios``, once a ``RunConfiguration`` is available to derive
  provenance from (see ``write_scenarios``). ``write_scenarios`` writes
  ``store.json`` exclusively (failing if the directory already holds one).
- ``DiskStore.from_directory(store_dir, scenario_class)`` attaches to an
  EXISTING store to read it back: it reads the manifests and the status log
  into the run set instead of writing anything. It is read-only, until
  ``resume_scenarios`` calls ``start_session``, which adds a new session to
  ``store.json``.

Status lives on the RunRecord in ``self._records`` and is the in-process source
of truth; ``status.log`` is its durable, replayable shadow. Every ``mark_*``
writes to both — appends a log line and updates the record — so they
never disagree, and a fresh process reconstructs the records by replaying the
log. The RunRecord ``output`` field is always None: DiskStore never
funnels outcomes to root, so output is resolved on demand by retrieve_output.

Durability: when is a run committed?
------------------------------------
A run is committed when its SUCCEEDED line is in ``status.log``. That line
names the session whose worker files hold the run's data, and
``retrieve_output`` reads only the files of that session. Data and status are
written by different processes (worker and root), so a kill can land between
the two. The design makes every such outcome safe without any rollback:

- data written, status line missing: the run reads as PENDING and is run again;
  the orphaned rows sit in a session that no SUCCEEDED line names, so they are
  never read;
- a run that failed half-way through writing its outputs (the ``WRITING``
  failure): same thing, the leftover rows are never read;
- a run repeated in a later session: only the later session's rows are read.

A SUCCEEDED line also holds the number of rows the run wrote to each output.
``start_session`` compares those with the files, so a run whose data was lost is
found and repeated when the sweep is resumed. ``retrieve_output`` raises for
such a run.

Reading
-------
A worker file holds the streams of many runs after each other (see
``disk_writer``). The first time a run of a session is read, the store goes through
the files of that session once and remembers where each run is.

What the status line does not guarantee, unless ``durability="fsync"``, is that
the data survived a crash of the *node* the worker ran on (see ``DiskStore``).
"""

from __future__ import annotations

import uuid
import warnings
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from mesa.experimental.scenarios import store_metadata
from mesa.experimental.scenarios.disk_writer import (
    DiskStreamWriter,
    _close_session_files,
    _validate_durability,
)
from mesa.experimental.scenarios.exceptions import (
    ScenarioAbortedException,
    ScenarioDataMissingException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
)
from mesa.experimental.scenarios.store import (
    ID_COLUMNS,
    RunId,
    RunRecord,
    Status,
    check_same_config,
    combine_runs,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mesa.experimental.scenarios.exceptions import FailureInfo
    from mesa.experimental.scenarios.runner import RunConfiguration
    from mesa.experimental.scenarios.scenario import Scenario
    from mesa.experimental.scenarios.store import Reference


def _new_session() -> str:
    """Return a unique token to identify a single session."""
    return uuid.uuid4().hex[:12]


# The bytes that Arrow writes at the end of every stream
_END_OF_STREAM = b"\xff\xff\xff\xff\0\0\0\0"


class _Location(NamedTuple):
    """Where one output of one run is."""

    path: Path
    offset: int
    rows: int


class DiskStore:
    """A durable Store persisting scenarios, status, and outcomes to disk.

    Not safe with thread-backed executors (``ThreadPoolExecutor``): worker
    threads share one stream writer, which can silently corrupt the output
    files. Use a ``ProcessPoolExecutor``, an MPI executor, or run sequentially
    (``executor=None``).

    Under MPI (``mpi4py.futures.MPIPoolExecutor``, launched with e.g.
    ``mpiexec -n 8 python -m mpi4py.futures script.py``), workers write their
    Arrow files directly, so ``store_dir`` must be on a filesystem that every
    rank can reach (a shared or parallel filesystem, not node-local scratch).
    Only small key-only references travel back to rank 0. ``mpi4py.futures``
    workers exit without closing their Arrow files; that is harmless, because the
    data of a run is complete once it is written.

    Durability applies differently to the two kinds of files. A worker's output
    is flushed, or with ``durability="fsync"`` synced, before the run is
    reported. The root's ``status.log`` is line-buffered and synced at most
    every few seconds and on ``close()``, whatever the durability mode. So
    after a node crash a run that finished just before can read as PENDING.
    That is safe, because such a run is simply run again.

    Use the store as a context manager, or call ``close()`` when done::

        with DiskStore("results") as store:
            run_scenarios(scenarios, config, store=store)

    Closing syncs and closes the status log, and closes the output files this
    process opened, so the directory can be moved or removed (Windows locks
    open files). A closed store can still be read, but not written to. If you
    forget to close, a finalizer closes the status log at garbage collection
    or interpreter exit.

    To continue a sweep that didn't finish, load its store and pass it to
    ``resume_scenarios``::

        with DiskStore.from_directory("results", MyScenario) as store:
            resume_scenarios(config, store)

    Only one process at a time may write to a store. Make sure that the first
    job has ended before you resume its sweep, and never resume the same store
    from two jobs at the same time. This isn't checked, and it damages the
    status log.

    Read the results with ``to_pandas``, ``to_arrow`` or ``retrieve_output``. The
    Arrow files themselves hold a separate stream for each run, so most other
    programs only see the first run in a file.
    """

    def __init__(
        self,
        store_dir: str | Path,
        *,
        durability: str = "flush",
    ):
        """Create a new store rooted at ``store_dir``.

        Only prepares the directory; ``store.json`` is not written until
        ``write_scenarios`` runs, because provenance is derived from the
        ``RunConfiguration`` supplied there (see ``write_scenarios``), not from
        anything known at construction time.

        Args:
            store_dir: root directory of the store. The directory is created if
                       it does not yet exist on disk.
            durability: what a worker guarantees about a run's data before it
                reports the run as done. ``"flush"`` (default) hands the data
                to the operating system: it survives the worker or root
                process being killed (e.g. a walltime limit) but not the
                worker's *node* crashing, and on NFS-style filesystems another
                node may not see it until the worker's files are closed.
                ``"fsync"`` additionally forces the data (and the new files'
                directory entries) to stable storage before the run is
                reported, which also covers node loss and makes the data
                visible across nodes, at the cost of a filesystem round trip
                per output per run. Prefer ``"fsync"`` on flaky nodes or
                NFS-style shared filesystems; on Lustre/GPFS and local disks
                ``"flush"`` is normally enough.

        Raises:
            ValueError: if ``durability`` is invalid.
        """
        _validate_durability(durability)
        self.store_dir = Path(store_dir)
        self.durability = durability
        self.session: str | None = _new_session()

        self.store_dir.mkdir(parents=True, exist_ok=True)
        (self.store_dir / "outputs").mkdir(exist_ok=True)

        # The run set: RunId -> RunRecord. Seeded by write_scenarios; each
        # record's status is updated in place by mark_* and is the in-process
        # source of truth. status.log is the durable shadow.
        self._records: dict[RunId, RunRecord] = {}

        # For each SUCCEEDED run, the session whose files hold its data. This
        # is what makes the SUCCEEDED status line the commit point.
        self._commit_session: dict[RunId, str] = {}

        # For each SUCCEEDED run, the number of rows it wrote to each output.
        self._rows: dict[RunId, dict[str, int]] = {}

        # For each session that was read, where the outputs of its runs are.
        self._locations: dict[str, dict[tuple[RunId, str], _Location]] = {}

        # status.log handle, opened on the first status write and closed by
        # close() or, as a safety net, by the finalizer.
        self._status_log: store_metadata.StatusLog | None = None
        self._finalizer: weakref.finalize | None = None
        self._closed = False

    # -- construction --------------------------------------------------------

    @classmethod
    def from_directory(
        cls,
        store_dir: str | Path,
        scenario_class: type[Scenario],
    ) -> DiskStore:
        """Attach to an existing store, to read it back or to resume its sweep.

        Reconstructs the run set from ``scenarios.json`` and ``status.log``
        instead of writing anything: every recorded scenario becomes a
        ``RunRecord``, with its status taken from the replayed log (runs the
        log never mentions default to PENDING, same as a fresh
        ``write_scenarios`` call).

        The store is read-only: no session is minted, so ``self.session`` is
        ``None`` rather than reused from the manifest — reusing a prior,
        already-closed session would let ``writer()`` silently mint writes
        under a stale identity instead of failing loudly. ``writer()`` raises
        if called on a store returned by this method. Pass the store to
        ``resume_scenarios`` to do the runs that are missing, which starts a
        new session.

        Args:
            store_dir: root directory of the store.
            scenario_class: the concrete Scenario subclass to instantiate.
                JSON cannot carry the class safely, so the caller supplies it.
        """
        store_dir = Path(store_dir)
        manifest = store_metadata.read_store_manifest(store_dir)
        if manifest["store_format_version"] != store_metadata.STORE_FORMAT_VERSION:
            raise ValueError(
                f"store format version {manifest['store_format_version']} != "
                f"supported {store_metadata.STORE_FORMAT_VERSION}"
            )
        scenarios = store_metadata.read_scenarios_manifest(store_dir, scenario_class)
        statuses = store_metadata.read_status(store_dir)

        self = cls.__new__(cls)
        self.store_dir = store_dir
        self.durability = manifest["durability"]
        self.session = None
        self._status_log = None
        self._finalizer = None
        self._closed = False

        self._records = {}
        self._commit_session = {}
        self._rows = {}
        self._locations = {}
        for scenario in scenarios:
            run_id = RunId(scenario.scenario_id, scenario.replication_id)
            entry = statuses.get(run_id)
            if entry is None:
                status, failure = Status.PENDING, None
            else:
                status, failure = entry.status, entry.failure
                if status == Status.SUCCEEDED:
                    self._commit_session[run_id] = entry.session
                    self._rows[run_id] = entry.rows or {}
            self._records[run_id] = RunRecord(
                scenario=scenario, status=status, failure=failure
            )
        return self

    # -- write side ----------------------------------------------------------

    def writer(self) -> DiskStreamWriter:
        """Return the per-job-pickleable, write-only handle for workers."""
        self._check_writable()
        return DiskStreamWriter(
            self.store_dir, self.session, durability=self.durability
        )

    def write_scenarios(
        self, scenarios: list[Scenario], config: RunConfiguration
    ) -> None:
        """Record the full ensemble before dispatch.

        Writes the authoritative ``scenarios.json`` first, then ``store.json``
        exclusively (failing if the directory already holds one, so a new
        sweep never silently overwrites an existing store), then seeds the
        run set. Every run starts PENDING (the RunRecord default, and absent
        from the status log); terminal states are recorded in place as the
        sweep runs.

        Deliberately scenarios-before-manifest — the reverse of the files'
        read order in ``from_directory``, which reads ``store.json`` first.
        ``scenarios.json`` is the one that can fail on arbitrary user data
        (a scenario parameter ``write_scenarios_manifest`` can't serialize);
        ``store.json`` is Mesa-controlled and essentially never fails.
        Writing the failure-prone one first means a bad parameter raises
        before either file exists on disk, so a retry on the same directory
        — after fixing the data — isn't blocked by a ``store.json`` left
        over from a write that got further than it should have.

        Provenance is derived from ``config.model_class`` — the model that
        will actually execute these scenarios — rather than from a value
        supplied separately at construction time, so recorded provenance can
        never diverge from the config that actually ran.

        Raises:
            FileExistsError: if the directory holds files of an earlier sweep.
        """
        self._check_writable()
        if (self.store_dir / store_metadata.STATUS_LOG).exists():
            # New lines would be added to it, so the old ones would count as well
            raise FileExistsError(
                f"{self.store_dir} holds the {store_metadata.STATUS_LOG} of an "
                "earlier sweep. Load the store with DiskStore.from_directory and use "
                "resume_scenarios to continue that sweep. To start a new one, use "
                "another directory or delete this one completely"
            )
        store_metadata.write_scenarios_manifest(self.store_dir, scenarios)
        store_metadata.write_store_manifest(
            self.store_dir,
            session=self.session,
            durability=self.durability,
            provenance=store_metadata.collect_provenance(
                model_class=config.model_class
            ),
            config=config.describe(),
        )

        for scenario in scenarios:
            run_id = RunId(scenario.scenario_id, scenario.replication_id)
            self._records[run_id] = RunRecord(scenario=scenario)

    def read_scenarios(self) -> list[Scenario]:
        """Return the recorded scenarios."""
        return [r.scenario for r in self._records.values()]

    def start_session(self, config: RunConfiguration) -> None:
        """Start a new session, to resume the sweep in this store.

        Makes a store that was loaded with ``from_directory`` writable. Workers
        write to new files in the new session. Runs that succeeded but whose data
        isn't on disk anymore, which can happen when a node crashes, are marked as
        pending.

        Raises:
            RuntimeError: if the store was closed.
            ValueError: if ``config`` differs from the one the sweep was
                started with.

        Warns:
            UserWarning: if the Mesa version or the git commit of the model
                differs from the previous session, or if data is missing.
        """
        if self._closed:
            raise RuntimeError(
                "this DiskStore is closed; load it with DiskStore.from_directory "
                "to resume its sweep"
            )
        manifest = store_metadata.read_store_manifest(self.store_dir)
        check_same_config(manifest["config"], config.describe())
        provenance = store_metadata.collect_provenance(model_class=config.model_class)
        self._warn_if_changed(manifest["sessions"][-1]["provenance"], provenance)
        lost = self._find_lost_runs()

        if self.session is not None:
            _close_session_files(self.session)
        session = _new_session()
        store_metadata.add_session(self.store_dir, session, provenance)
        self.session = session

        if lost:
            warnings.warn(
                f"the data of {len(lost)} runs that had succeeded is missing or "
                "incomplete, so these runs are repeated",
                UserWarning,
                stacklevel=3,
            )
        for run_id in lost:
            self.mark_pending(run_id)

    @staticmethod
    def _warn_if_changed(previous: dict[str, Any], current: dict[str, Any]) -> None:
        """Warn if the code differs from that of the previous session.

        Only what is known for both sessions is compared. Whether there were
        uncommitted changes is not, because the store itself can cause that.
        """
        versions = [
            (name, old, new)
            for name, old, new in (
                (
                    "Mesa version",
                    previous.get("mesa_version"),
                    current.get("mesa_version"),
                ),
                (
                    "git commit of the model",
                    previous.get("git", {}).get("commit"),
                    current.get("git", {}).get("commit"),
                ),
            )
            if old and new and old != new
        ]
        for name, old, new in versions:
            warnings.warn(
                f"the {name} was {old} in the previous session and is now {new}, "
                "so the results in this store come from different code",
                UserWarning,
                stacklevel=4,
            )

    def _find_lost_runs(self) -> list[RunId]:
        """Return the succeeded runs whose data is missing or incomplete on disk."""
        self._locations.clear()  # look at the files as they are now, but only once
        return [
            run_id
            for run_id in self._commit_session
            if self._locate(run_id, look_again=False)[1]
        ]

    def mark_pending(self, run_id: RunId) -> None:
        """Record that a run still has to be done, so it can be repeated."""
        self._record_status(run_id, Status.PENDING, None)

    def mark_succeeded(self, ref: Reference) -> None:
        """Record that a run completed. Writes through to log and record.

        Unlike the in-memory store, no output is carried on the reference — the
        outcome is already on disk in the worker's Arrow files. Only status is
        recorded here; the output is resolved lazily by ``retrieve_output``.
        """
        self._record_status(ref.run_id, Status.SUCCEEDED, None, ref.rows)

    def mark_failed(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run failed, with diagnostics."""
        self._record_status(run_id, Status.FAILED, failure)

    def mark_aborted(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run was aborted (e.g. the executor pool broke)."""
        self._record_status(run_id, Status.ABORTED, failure)

    def _record_status(
        self,
        run_id: RunId,
        status: Status,
        failure: FailureInfo | None,
        rows: dict[str, int] | None = None,
    ) -> None:
        """Write one status transition through to the log and the record.

        The log line carries this store's session. For SUCCEEDED that makes it
        the commit point: it names the session whose files hold the run's data.
        """
        record = self._records.get(run_id)
        if record is None:
            raise ScenarioNotFoundException(run_id)
        self._check_writable()
        self._get_status_log().append(
            run_id, status, failure, session=self.session, rows=rows
        )
        record.status = status
        record.failure = failure
        if status == Status.SUCCEEDED:
            self._commit_session[run_id] = self.session
            self._rows[run_id] = rows or {}
        else:
            self._commit_session.pop(run_id, None)
            self._rows.pop(run_id, None)

    def _check_writable(self) -> None:
        """Raise if this store can't be written to.

        Raises:
            RuntimeError: if the store was closed, or loaded with
                ``from_directory``, which is read-only until its sweep is resumed.
        """
        if self._closed:
            raise RuntimeError("this DiskStore is closed and can only be read")
        if self.session is None:
            raise RuntimeError(
                "this DiskStore has no active session (it was loaded via "
                "from_directory, which is read-only); use resume_scenarios to "
                "continue its sweep"
            )

    def _get_status_log(self) -> store_metadata.StatusLog:
        """Return the open status log, opening it (and its finalizer) if needed."""
        if self._status_log is None:
            self._status_log = store_metadata.StatusLog(self.store_dir)
            # The callback is a bound method of the log, not of self, so the
            # finalizer does not keep this store alive.
            self._finalizer = weakref.finalize(self, self._status_log.close)
        return self._status_log

    def close(self) -> None:
        """Close the store's files. Safe to call more than once.

        Syncs and closes the status log, and closes the output files this
        process opened for this session (with the default serial executor,
        that is all of them). The store can still be read afterwards, but
        ``writer()`` and ``mark_*`` raise. A writer handed out before the close
        that writes again opens new files, so no data already written is lost.
        """
        if self._finalizer is not None:
            self._finalizer()  # runs StatusLog.close once, then deactivates
        self._status_log = None
        self._finalizer = None
        if self.session is not None:
            _close_session_files(self.session)
        self._closed = True

    def __enter__(self) -> DiskStore:
        """Return self, for use as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the store on leaving the ``with`` block."""
        self.close()

    # -- status queries ------------------------------------------------------

    def check_status(self, run_id: RunId) -> Status:
        """Check the status of a run."""
        record = self._records.get(run_id)
        if record is None:
            raise ScenarioNotFoundException(run_id)
        return record.status

    def status(self) -> pd.DataFrame:
        """One row per run: its current status."""
        rows = [
            (rid.scenario_id, rid.replication_id, record.status.value)
            for rid, record in self._records.items()
        ]
        frame = pd.DataFrame(rows, columns=[*ID_COLUMNS, "status"])
        return frame.set_index(list(ID_COLUMNS))

    def succeeded(self) -> dict[RunId, RunRecord]:
        """Return all succeeded runs."""
        return {
            rid: r for rid, r in self._records.items() if r.status == Status.SUCCEEDED
        }

    def failed(self) -> dict[RunId, RunRecord]:
        """Return all failed runs."""
        return {rid: r for rid, r in self._records.items() if r.status == Status.FAILED}

    def pending(self) -> dict[RunId, RunRecord]:
        """Return all pending runs."""
        return {
            rid: r for rid, r in self._records.items() if r.status == Status.PENDING
        }

    def aborted(self) -> dict[RunId, RunRecord]:
        """Return all aborted runs."""
        return {
            rid: r for rid, r in self._records.items() if r.status == Status.ABORTED
        }

    # -- read side -----------------------------------------------------------

    def retrieve_output(self, run_id: RunId) -> dict[str, pd.DataFrame]:
        """Return the output of one run, read from disk.

        A pending run is not ready, a failed or aborted run raises with its
        diagnostics, and only the output of a run that succeeded is returned. It
        comes from the session that committed the run (the one named on its
        SUCCEEDED status line). Data of the run in any other session — from an
        earlier attempt, or from a write that failed half-way — is never read.

        The first call goes through the files of the session to find all its runs.
        Later calls only read the run itself, so you can go through a sweep that
        doesn't fit in memory one run at a time.

        Raises:
            ScenarioDataMissingException: if data of the run isn't on disk anymore.
        """
        record = self._records.get(run_id)
        if record is None:
            raise ScenarioNotFoundException(run_id)
        if record.status == Status.FAILED:
            raise ScenarioFailedException(run_id, record.failure)
        if record.status == Status.ABORTED:
            raise ScenarioAbortedException(run_id, record.failure)
        if record.status != Status.SUCCEEDED:
            raise ScenarioNotReadyException(run_id)

        locations, missing = self._locate(run_id)
        if missing:
            raise ScenarioDataMissingException(run_id, missing)
        tables = self._read(
            {(run_id, name): location for name, location in locations.items()}
        )
        return {name: tables[run_id, name].to_pandas() for name in locations}

    def to_arrow(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pa.Table:
        """Return one output of all runs that succeeded. See ``Store.to_arrow``.

        Raises a ``ScenarioDataMissingException`` if data of one of these runs isn't
        on disk anymore.
        """
        wanted = {}
        for run_id in self.succeeded():
            if name in self._rows[run_id]:
                locations, missing = self._locate(run_id)
                if name in missing:
                    raise ScenarioDataMissingException(run_id, [name])
                wanted[run_id, name] = locations[name]
        tables = self._read(wanted)
        return combine_runs(
            name,
            {run_id: tables[run_id, name] for run_id, _ in wanted},
            {run_id: self._records[run_id].scenario for run_id, _ in wanted},
            parameters,
        )

    def to_pandas(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pd.DataFrame:
        """Return one output of all runs that succeeded. See ``Store.to_pandas``."""
        return self.to_arrow(name, parameters).to_pandas()

    def _locate(
        self, run_id: RunId, *, look_again: bool = True
    ) -> tuple[dict[str, _Location], list[str]]:
        """Return where the outputs of a succeeded run are, and which are missing.

        An output with another number of rows than the run wrote is missing as well.
        With ``look_again``, the files are gone through again if something is missing,
        because the run can have been written after the last time.
        """
        session = self._commit_session[run_id]
        if session not in self._locations:
            self._locations[session] = self._find_locations(session)
            look_again = False
        found = self._locations[session]
        locations = {
            name: found[run_id, name]
            for name, rows in self._rows[run_id].items()
            if (run_id, name) in found and found[run_id, name].rows == rows
        }
        missing = [name for name in self._rows[run_id] if name not in locations]
        if missing and look_again:
            del self._locations[session]
            return self._locate(run_id)
        return locations, missing

    def _find_locations(self, session: str) -> dict[tuple[RunId, str], _Location]:
        """Go through the files of a session to find the outputs of all its runs."""
        return {
            (run_id, path.parent.name): location
            for path in self.store_dir.glob(f"outputs/*/worker-{session}-*.arrow")
            for run_id, location in self._find_runs(path)
        }

    @staticmethod
    def _find_runs(path: Path) -> list[tuple[RunId, _Location]]:
        """Return the runs in a worker file, and where they are.

        The file is memory-mapped, so the data itself isn't read. A worker or node
        that crashed can leave a damaged stream at the end of its file. How that
        shows depends on where it was cut off, so any error means that the last
        complete stream has been read.
        """
        runs = []
        try:
            with pa.memory_map(str(path)) as source:
                size = source.size()
                while (offset := source.tell()) < size:
                    table = pa_ipc.open_stream(source).read_all()
                    # A crash can leave zeros at the end of a file. These would be
                    # read as values, so check that the stream has its end.
                    source.seek(source.tell() - len(_END_OF_STREAM))
                    if source.read(len(_END_OF_STREAM)) != _END_OF_STREAM:
                        break
                    ids = table.schema.metadata
                    run_id = RunId(*(int(ids[name.encode()]) for name in ID_COLUMNS))
                    runs.append((run_id, _Location(path, offset, table.num_rows)))
        except (pa.ArrowException, OSError, ValueError, KeyError, TypeError):
            pass
        return runs

    def _read(
        self, locations: dict[tuple[RunId, str], _Location]
    ) -> dict[tuple[RunId, str], pa.Table]:
        """Read outputs of runs, opening each file once."""
        per_file: dict[Path, list[tuple[RunId, str]]] = {}
        for key, location in locations.items():
            per_file.setdefault(location.path, []).append(key)

        tables = {}
        for path, keys in per_file.items():
            key = keys[0]
            try:
                with pa.OSFile(str(path), "rb") as source:
                    for key in sorted(keys, key=lambda k: locations[k].offset):
                        source.seek(locations[key].offset)
                        table = pa_ipc.open_stream(source).read_all()
                        tables[key] = table.replace_schema_metadata(None)
            except (pa.ArrowException, OSError) as e:
                # The file has changed since it was last gone through
                run_id, name = key
                raise ScenarioDataMissingException(run_id, [name]) from e
        return tables
