"""DiskStore writer — worker-side Arrow IPC streaming.

The writer is re-pickled and handed in with every job (matching run_scenarios'
dispatch via ``store.writer()``), so it CANNOT hold open files on itself:
each job receives a fresh copy without any. Instead, the open files live
in a module-level per-process registry. The worker PROCESS persists across
jobs even though the writer OBJECT is reconstructed each task, so a file
opened on a worker's first run is reused by its later runs.

One file, one stream per run. A worker writes all its runs of an output to one
file, because file systems on clusters are slow with many small files. An Arrow
IPC stream has one schema, but a file can hold several streams after each other.
Every run is written as a stream of its own, so it keeps its own types, whatever
the types of the other runs are. The metadata of the schema of each stream holds
the ids of the run. The rows themselves don't have them, since ``DiskStore``
adds them when it combines runs.

The filename ``{output}/worker-{session}-{host}-{uuid}.arrow`` keeps each
worker's file distinct along every axis that can collide:
  - ``uuid``     a token minted once per ``DiskStreamWriter`` INSTANCE, on
                 first use inside ``_file_for`` (see ``_instance_uuid``) —
                 stored on the instance, not the module. A module-level
                 value, even computed lazily, is not enough: if the SAME
                 process that later forks workers had already itself
                 written a batch (e.g. an earlier sequential/in-process run
                 reusing the same store before a parallel one), that
                 process's cached value would already be set before any
                 fork happens, and every forked child would inherit that
                 identical cached value via the fork-time memory copy — the
                 exact collision this token exists to prevent. An instance
                 attribute sidesteps this entirely: this class is re-pickled
                 and independently unpickled for every job (see the opening
                 paragraph above), and unpickling always produces a
                 genuinely new object with its own ``None`` ``_uuid``, never
                 a shared reference to whatever writer computed one before
                 it — so there is nothing left for a fork (or any other
                 process) to duplicate. Must stay ``None`` until first
                 actually needed; setting it eagerly in ``__init__`` would
                 bake one value into every pickled copy, reproducing the
                 identical collision without even requiring a fork to do it;
  - ``host``     not needed for uniqueness now that the uuid provides it, but
                 kept alongside it so a file can still be eyeballed to the
                 node that produced it — an opaque uuid can't be read that
                 way the way a pid once could. Useful for MPI runs across
                 nodes;
  - ``session``  distinguishes invocations (resume), so that the data of an
                 earlier attempt at a run is never read.

A file can be closed while its writer is still in use: by ``_rotate_session``
when two stores write alternately in one process, or by ``DiskStore.close()``.
Reopening the same file would truncate it and lose the runs already committed
there, so ``_open_file`` mints a new uuid whenever the writer's current file
already exists. A writer can therefore leave several files per output, which the
reader handles like any other files of the session.

Data is written where it is produced; only a small ``DiskReference`` crosses back
to the root. That is the whole point of a worker-side writer.

The module-level file registry (``_SINKS`` below) has the same fork hazard as
the uuid above, from a different angle: if the process that later forks workers
had already opened files itself, every forked child would inherit those entries
and write into a file whose descriptor is shared with the parent process (and any
sibling that inherited the same entry), corrupting it for everyone.
``_rotate_session`` guards against this by comparing ``os.getpid()`` against
``_REGISTRY_PID`` (module-level, tracking whichever process last legitimately
wrote the registry) on every call. A mismatch means this process did not open
what it just inherited, so ``_discard_inherited_registry`` forgets every entry
without closing it, since the file may still be in use elsewhere. The same guard
covers process-exit cleanup in ``_close_all_files``, for a worker that was forked
but never itself wrote anything before exiting.

Durability. ``_append`` hands the data of each run to the operating system before
returning. This ensures that a run's data survives the worker being
killed as soon as ``to_reference`` returns. With ``durability="fsync"`` the
writer also forces the data to stable storage — and, when it creates a file,
the new file's and output directory's entries — before returning, which covers
the worker's *node* crashing and makes the data visible to other nodes on
NFS-style filesystems. The root records a run as SUCCEEDED only after
``to_reference`` returns, so the durability level applies to every run the
status log calls committed.

A clean shutdown is best-effort and nothing depends on it, because the stream of
a run is complete once it is written. Closing the files at process exit (the
``atexit`` hook below) does not happen in every worker: workers of
``mpi4py.futures`` exit without running ``atexit`` handlers (checked with
mpi4py 4.1 on MPICH, launched via ``mpiexec -n 3 python -m mpi4py.futures``),
and a killed worker never gets to either. Such a kill can only damage the last
stream in a file, of a run that wasn't committed.

Concurrency preconditions:

- One single-threaded worker process per writer. The registry is a bare dict
  with NO lock. A thread-backed executor (``ThreadPoolExecutor``) would
  violate this — threads share one process and, since threads (unlike
  process-pool workers) share Python objects directly rather than each
  getting an independently unpickled copy, would share the exact same
  writer instance and hence the exact same ``_uuid`` and registry entries,
  all ending up writing into one file per output. Interleaved
  writes would corrupt the IPC streams *silently* (no
  exception, unreadable file). To support threaded workers, restore a lock
  guarding every registry access below and give each thread its own key.
- ``run_scenarios`` is blocking, so a worker only ever serves one session at
  a time. Sessions can change either due to a resume or due to a second call
  to ``run_scenarios``.
"""

from __future__ import annotations

import atexit
import os
import socket
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.ipc

from mesa.experimental.data_collection.baserecorder import check_dataset_name
from mesa.experimental.scenarios.store import ID_COLUMNS, RunId

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import BinaryIO

# Eager and safe: gethostname() returns the same string whether it's called
# fresh in a child process or inherited via a fork-time memory copy, since it
# describes the physical machine, not per-process identity. Do NOT apply the
# same "make it lazy/instance-scoped" fix here that _uuid needed below —
# there is nothing to fix.
_HOST = socket.gethostname()

# NOT a module-level uuid — see the module docstring's ``uuid`` bullet.
# _instance_uuid() on DiskStreamWriter is where this actually lives now.

_DURABILITY_MODES = ("flush", "fsync")


def _validate_durability(durability: str) -> None:
    """Reject an unknown durability mode.

    Shared by ``DiskStore.__init__`` and ``DiskStreamWriter.__init__`` for the
    same reason: one definition of the valid modes.

    Raises:
        ValueError: if ``durability`` is not one of ``"flush"`` or ``"fsync"``.
    """
    if durability not in _DURABILITY_MODES:
        raise ValueError(
            f"durability must be one of {_DURABILITY_MODES}, got {durability!r}"
        )


def _fsync_directory(path: Path) -> None:
    """Flush a directory's entries to stable storage, so a new file in it survives a crash.

    A no-op on Windows, where directories cannot be opened for syncing.
    """
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Per-worker file registry.
#
# Module-level => one copy per worker process (each process imports the module
# independently). Keyed by (session, output name) -> the open file. Session is
# part of the key, not just the file name, because the worker PROCESS can outlive
# a single ``run_scenarios()`` invocation (e.g. a persistent executor reused for
# a later sweep or a resume): without it, a writer reconstructed with a new
# session would see the old session's file already open under the same output
# name and silently keep appending to it instead of opening a new one.
# Populated lazily; reused across a worker's runs for the same session.
# NOT on the writer instance, which is re-pickled per job.
# ---------------------------------------------------------------------------
_FileKey = tuple[str, str]  # (session, output name)
_SINKS: dict[_FileKey, pa.OSFile | BinaryIO] = {}


# The session this worker process is currently serving. A worker serves one
# session at a time (it drains a sweep's jobs before the next sweep's arrive),
# so a writer bearing a different token signals a session transition: the prior
# session is finished on this worker and its files can be closed.
_CURRENT_SESSION: str | None = None

# pid of whichever process last legitimately wrote the registry above — i.e.
# last ran _rotate_session to completion IN that process, as opposed to
# merely inheriting these dicts via a fork's memory copy. Compared against
# os.getpid() on every write and at process exit; see _rotate_session,
# _close_all_files, and the module docstring's paragraph on the registry's
# own fork hazard.
_REGISTRY_PID: int | None = None


def _discard_inherited_registry() -> None:
    """Drop every registry entry without closing any of it.

    Used when this process's identity doesn't match whichever process last
    wrote these entries (see the pid check in ``_rotate_session`` and
    ``_close_all_files``): every entry here was inherited via a fork's
    memory copy, not opened by this process, and may still be in use by the
    parent process or a sibling. This process opens its own, independent files
    from here on, via the ordinary lazy-open path in ``_append``.
    """
    _SINKS.clear()


def _evict(keys: Iterable[_FileKey]) -> None:
    """Close and drop the registry entries for ``keys``, best-effort.

    Only called after a pid check confirms that this process opened the files
    itself (see ``_discard_inherited_registry`` for the alternative used
    otherwise). Every run handed its data to the operating system when it was
    written, so a close that fails loses nothing and is ignored.
    """
    for key in keys:
        try:  # noqa: SIM105
            _SINKS.pop(key).close()
        except Exception:  # noqa: S110
            pass


def _rotate_session(session: str) -> None:
    """Close all files not belonging to ``session`` on a session change.

    Called on every write. Two independent staleness checks run here, in
    order:

    1. Has this process's identity changed since the registry was last
       written BY this process? (``os.getpid()`` vs. ``_REGISTRY_PID``.) A
       mismatch means the registry currently reflects nothing this process
       itself opened — either this is genuinely the first call ever, or
       this process is a fork of one that already had entries open, which
       fork's memory-copy semantics would otherwise let it silently inherit
       and write into. Either way, every entry is discarded (without
       closing — see ``_discard_inherited_registry``) before anything else
       runs.
    2. Has the incoming session changed within THIS process's own writing
       history? When it has, every prior session's file is closed and
       evicted. This process owns those files, unlike in case 1.

    This bounds open file descriptors to a single session's outputs even on
    a persistent worker reused across many sweeps or resumes, without any
    root-side coordination: both transitions are detected locally, from
    process identity and the token the writer already carries.
    """
    global _CURRENT_SESSION, _REGISTRY_PID  # noqa: PLW0603
    pid = os.getpid()
    if pid != _REGISTRY_PID:
        _discard_inherited_registry()
        _CURRENT_SESSION = None
        _REGISTRY_PID = pid

    if session == _CURRENT_SESSION:
        return
    _evict([key for key in _SINKS if key[0] != session])
    _CURRENT_SESSION = session


def _close_all_files() -> None:
    """Best-effort close of this worker's files at process exit.

    Guarded by the same pid check as ``_rotate_session``: a worker that was
    forked but never actually wrote anything (e.g. an idle pool worker never
    dispatched a task) can still exit with registry entries that it inherited
    and doesn't own.
    """
    if os.getpid() != _REGISTRY_PID:
        _discard_inherited_registry()
        return
    _evict(list(_SINKS))


atexit.register(_close_all_files)


def _close_session_files(session: str) -> None:
    """Close this process's files for ``session``, as ``DiskStore.close()`` does.

    Only files this process opened itself are closed (same pid check as
    ``_close_all_files``); in a worker process this does nothing.
    """
    if os.getpid() != _REGISTRY_PID:
        return
    _evict([key for key in _SINKS if key[0] == session])


@dataclass(frozen=True)
class DiskReference:
    """Small reference to a run's persisted outcome.

    Carries only the run's identity and the number of rows it wrote to each
    output, but no path and no payload: the data lives in this worker's Arrow
    files, and ``DiskStore`` finds it there by ``run_id``.
    Pickleable and tiny, so returning the data as payload to the root is redundant.
    """

    run_id: RunId
    rows: dict[str, int] = field(default_factory=dict, hash=False)

    @property
    def payload(self) -> None:
        """No payload; the outcome is on disk, not carried by the reference."""
        return None


class DiskStreamWriter:
    """Stateless, per-job-pickleable handle that appends run outcomes to disk.

    Carries only configuration — the store directory, the session token, a
    lazily-minted uuid, and the durability mode. The open files live in the
    module-level registry, keyed per output and per worker process. Constructed
    by ``DiskStore.writer()`` and re-pickled with every job.
    """

    def __init__(
        self,
        store_dir: Path,
        session: str,
        durability: str = "flush",
    ):
        """Initialize the writer.

        Args:
            store_dir: root directory of the store. ``outputs/`` beneath it
                holds one subdirectory per named output.
            session: token of the current invocation, minted by the root and
                embedded in every file this writer opens.
            durability: ``"flush"`` (default) or ``"fsync"``; see the module
                docstring and ``DiskStore``.

        Raises:
            ValueError: if ``durability`` is not a known mode.
        """
        _validate_durability(durability)
        self.store_dir = Path(store_dir)
        self.session = session
        self.durability = durability
        # Must stay None here — never set eagerly. See the module
        # docstring's ``uuid`` bullet: an eagerly-set value would be baked
        # into every pickled copy of this writer, defeating the entire
        # point of scoping it to the instance. Minted lazily, on first use,
        # by _instance_uuid().
        self._uuid: str | None = None

    def _instance_uuid(self) -> str:
        """Return this writer instance's uuid, minting it on first call.

        Stored on the instance, not the module — see the module docstring's
        ``uuid`` bullet for why a module-level value, even a lazily-computed
        one, is not sufficient to guarantee uniqueness across forked
        workers.
        """
        if self._uuid is None:
            self._uuid = uuid.uuid4().hex
        return self._uuid

    def _file_for(self, output_name: str) -> Path:
        """Path to this worker's Arrow file for a named output."""
        filename = f"worker-{self.session}-{_HOST}-{self._instance_uuid()}.arrow"
        return self.store_dir / "outputs" / output_name / filename

    def to_reference(
        self, run_id: RunId, outcome: dict[str, pa.Table]
    ) -> DiskReference:
        """Persist a run's outcome and return a small reference.

        The names of all outputs are checked before the first one is written. A
        failure while writing (the disk filling up, say) can still leave some
        outputs with this run's data and others without. That is harmless: the run
        is recorded FAILED, and ``DiskStore`` only reads a run's data from the
        session that recorded it SUCCEEDED, so the leftover data is never served
        as a result. The worker-side ``_safe_call`` turns an exception into a
        recorded ``WRITING`` ``FailureInfo``, so one bad run never aborts the sweep.

        With ``durability="fsync"`` the data is forced to stable storage
        before this returns; the root records SUCCEEDED only afterwards.

        Args:
            run_id: identity of the run being persisted.
            outcome: mapping of output name to Arrow table, as checked by
                ``RunConfiguration``.

        Returns:
            A ``DiskReference`` keyed by ``run_id``.
        """
        _rotate_session(self.session)

        names: list[str] = []
        for name in outcome:
            check_dataset_name(name, names)
            names.append(name)

        for name, table in outcome.items():
            self._append(run_id, name, table)

        if self.durability == "fsync":
            for name in names:
                os.fsync(_SINKS[(self.session, name)].fileno())

        return DiskReference(run_id, {n: t.num_rows for n, t in outcome.items()})

    def _append(self, run_id: RunId, name: str, table: pa.Table) -> None:
        """Append one run to this worker's file for ``name``, as a stream of its own.

        A write that fails can leave part of the stream in the file, after which
        the reader can't find any later one. So the file is closed and dropped,
        and the next run for this output opens a new file.
        """
        key = (self.session, name)
        if key not in _SINKS:
            self._open_file(name)
        sink = _SINKS[key]
        ids = {column: str(getattr(run_id, column)) for column in ID_COLUMNS}
        try:
            with pa.ipc.new_stream(sink, table.schema.with_metadata(ids)) as stream:
                # A column of a recorder has one chunk per snapshot
                stream.write_table(table.combine_chunks())
            sink.flush()
        except BaseException:
            _evict([key])
            raise

    def _open_file(self, name: str) -> None:
        """Open a new file for ``name``, creating its output directory.

        If this writer's file for ``name`` already exists, it was closed earlier
        and opening it again would truncate it. A new uuid gives the writer a new
        file instead.
        """
        path = self._file_for(name)
        if path.exists():
            self._uuid = uuid.uuid4().hex
            path = self._file_for(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.durability == "flush":
            _SINKS[(self.session, name)] = pa.OSFile(str(path), "wb")
            return

        # Before PyArrow 25, OSFile.fileno() raises AttributeError.
        sink = path.open("wb")
        try:
            # make the new file's and output directory's entries durable
            # too; syncing the file's data alone would not survive a crash
            # if the directory entry pointing at it was never written.
            _fsync_directory(path.parent)
            _fsync_directory(path.parent.parent)
        except BaseException:
            # Not registered, so the next run opens and syncs a new file.
            sink.close()
            raise
        _SINKS[(self.session, name)] = sink
