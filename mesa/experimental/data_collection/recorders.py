"""Recorders, which store the history of the states of a model.

This module orchestrates data collection from the states of a model, managing
storage and conversion to analysis-ready formats.

Architecture:
    StateRegistry → Recorder → Analysis

    - StateRegistry: Pure extraction (what to collect)
    - Recorders: Storage orchestration (efficient accumulation) derived from BaseRecorder
    - Automatic collection just before model time advances (ModelSignals.TIME_ADVANCING)

Every recorder stores snapshots, which are ``pyarrow.RecordBatch`` objects with
``time`` as their first column. They only differ in where the snapshots go.
A :class:`Recorder` keeps them in memory. The others write them to files or to a
database, and treat existing output, closing and changes by others in the same way.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pathlib
import sqlite3
import uuid
import weakref
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .baserecorder import BaseRecorder, _concat_snapshots
from .snapshot import TIME_FIELD, Snapshot

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self

    from mesa.model import Model

IfExists = Literal["fail", "replace"]


def _quote_identifier(name: str) -> str:
    """Return ``name`` as a quoted SQL identifier.

    Embedded double quotes are doubled, which is how SQLite escapes them
    inside a quoted identifier, so dataset and column names containing a
    double quote still produce valid SQL.
    """
    return '"' + name.replace('"', '""') + '"'


def _check_column_names(dataset_name: str, names: list[str]) -> None:
    """Raise if SQLite can't tell two columns apart.

    SQLite ignores the case of the letters a to z, but not that of others such as é.
    """
    seen: dict[bytes, str] = {}
    for name in names:
        other = seen.setdefault(name.encode().lower(), name)
        if other != name:
            raise ValueError(
                f"Dataset '{dataset_name}' has the columns '{other}' and '{name}', "
                "which are the same column in SQLite. Rename one of them, for example "
                "with a property, or use another recorder"
            )


def _check_window_size(window_size: int | None) -> int | None:
    """Return the window size, or raise if it is not a positive number or None."""
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be > 0 or None, got {window_size}")
    return window_size


def _check_if_exists(if_exists: str) -> IfExists:
    """Return ``if_exists`` if it is a valid value, and raise otherwise.

    Args:
        if_exists: what to do with existing output, ``"fail"`` or ``"replace"``

    Raises:
        ValueError: if ``if_exists`` is not ``"fail"`` or ``"replace"``
    """
    if if_exists not in ("fail", "replace"):
        raise ValueError(
            f"if_exists must be either 'fail' or 'replace', got {if_exists!r}"
        )
    return if_exists


@dataclass
class DatasetStorage:
    """Storage container with sliding window support.

    ``blocks`` holds ``(time, snapshot)`` pairs.
    """

    blocks: deque = field(default_factory=deque)
    metadata: dict[str, Any] = field(default_factory=dict)
    total_rows: int = 0
    estimated_size_bytes: int = 0


class Recorder(BaseRecorder):
    """In-memory data recorder (default implementation).

    With ``window_size`` it only keeps the last snapshots of every dataset. The other
    recorders always keep everything, so they don't have this argument.
    """

    def __init__(
        self,
        model: Model,
        window_size: int | None = None,
    ):
        """Initialize the recorder and subscribe to model observables.

        Args:
            model: The model to observe.
            window_size: The number of snapshots to keep per dataset, or None
                to keep all of them. A snapshot without rows isn't stored and
                doesn't count.
        """
        self.window_size = _check_window_size(window_size)
        self.storage: dict[str, DatasetStorage] = {}
        super().__init__(model)

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Initialize storage with deque for efficient windowing."""
        self.storage[dataset_name] = DatasetStorage(
            blocks=deque(),
            metadata={"initialized": True, "type": type(state).__name__.lower()},
        )

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store a snapshot with automatic window management."""
        storage = self.storage[dataset_name]

        # An empty snapshot stores no block, so the last block may belong to an
        # earlier time.
        if is_overwrite and storage.blocks and storage.blocks[-1][0] == time:
            self._forget(storage, storage.blocks.pop()[1])
        if snapshot.num_rows == 0:
            return
        if self.window_size and len(storage.blocks) >= self.window_size:
            self._forget(storage, storage.blocks.popleft()[1])

        storage.blocks.append((time, snapshot))
        storage.total_rows += snapshot.num_rows
        storage.estimated_size_bytes += snapshot.get_total_buffer_size()

    @staticmethod
    def _forget(storage: DatasetStorage, snapshot: Snapshot) -> None:
        """Update the counts of a storage for a snapshot that was removed."""
        storage.total_rows -= snapshot.num_rows
        storage.estimated_size_bytes -= snapshot.get_total_buffer_size()

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data."""
        if dataset_name is None:
            names = list(self.storage)
        elif dataset_name not in self.storage:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        else:
            names = [dataset_name]

        for name in names:
            self._store_pending(name)
            storage = self.storage[name]
            storage.blocks.clear()
            storage.total_rows = 0
            storage.estimated_size_bytes = 0

    def _read_table(self, name: str) -> pa.Table:
        """Return the stored snapshots as one table."""
        blocks = self.storage[name].blocks
        return self._to_table(name, [snapshot for _, snapshot in blocks])

    def estimate_memory_usage(self) -> float:
        """Estimate current memory usage in MB."""
        total_bytes = sum(s.estimated_size_bytes for s in self.storage.values())
        return total_bytes / (1024 * 1024)

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        return {
            "datasets": len(self.storage),
            "total_rows": sum(s.total_rows for s in self.storage.values()),
            "memory_mb": self.estimate_memory_usage(),
            "datasets_detail": {
                name: {
                    "enabled": self._recordings[name].enabled,
                    "interval": self._recordings[name].policy.interval,
                    "blocks": len(storage.blocks),
                    "rows": storage.total_rows,
                    "last_recorded": self._recordings[name].last_time,
                    "type": storage.metadata.get("type", "unknown"),
                }
                for name, storage in self.storage.items()
            },
        }

    def __repr__(self) -> str:
        """String representation."""
        memory = f"{self.estimate_memory_usage():.1f}MB" if self.storage else "0MB"
        return (
            f"Recorder("
            f"datasets={len(self.storage)}, "
            f"rows={sum(s.total_rows for s in self.storage.values())}, "
            f"memory={memory})"
        )


class _OutputRecorder(BaseRecorder):
    """What the recorders that write to files or a database have in common.

    ``record`` creates the file or table right away, so that the recorder of another
    run always finds it, however late the rows are written.
    """

    def __init__(self, model: Model, if_exists: IfExists):
        """Initialize the recorder."""
        self.if_exists = _check_if_exists(if_exists)
        self._id = uuid.uuid4().hex
        self._closed = False
        super().__init__(model)

    def close(self) -> None:
        """Stop recording, write what is left, and close the output.

        The model can keep running, but nothing is recorded anymore. Call
        ``model.stop()`` first if you need the row at the end of the run, and
        close the recorder after the run has returned rather than from a step
        or signal handler. A closed recorder can't be read, so read the data
        before that, or read its file or database. Closing again does nothing.
        """
        if self._closed:
            return
        self._unsubscribe_from_model()
        self._close_output()
        self._closed = True  # so closing can be tried again if writing failed

    def __enter__(self) -> Self:
        """Return the recorder, so it can be used in a ``with`` block."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the recorder at the end of a ``with`` block."""
        self.close()

    @abstractmethod
    def _close_output(self) -> None:
        """Write what is left and close the files or the database."""

    def _check_open(self) -> None:
        """Raise if the recorder has been closed."""
        if self._closed:
            raise RuntimeError("this recorder has been closed")

    def _find_names(self, name: str | None) -> list[str]:
        """Return the given name, or the names of all datasets."""
        if name is None:
            return list(self._recordings)
        if name not in self._recordings:
            raise KeyError(f"Dataset '{name}' not found")
        return [name]

    def _get_schema(self, name: str) -> pa.Schema:
        """Return the schema of the rows of a dataset, as far as it is known."""
        return self._recordings[name].state.schema.insert(0, TIME_FIELD)


def _raise_exists(name: str, output: Any) -> NoReturn:
    """Raise because there is already output for a dataset."""
    raise ValueError(
        f"There is already data for dataset '{name}' in {output}. Give every run its "
        "own output, or use if_exists='replace' to replace the existing data"
    )


def _raise_replaced(name: str, output: Any) -> NoReturn:
    """Raise because the output of a dataset is no longer that of this recorder."""
    raise RuntimeError(
        f"The data of dataset '{name}' in {output} was replaced, changed or deleted "
        "by something else than this recorder. Give every run its own output"
    )


def _replace_when_free(source: pathlib.Path, target: pathlib.Path) -> None:
    """Replace ``target`` by ``source``, and wait up to a second if that isn't allowed.

    Windows doesn't replace a file while another program has it open, for example to
    read the data during a run.
    """
    end = monotonic() + 1
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if monotonic() >= end:
                raise
            sleep(0.01)


@contextlib.contextmanager
def _replace_file(path: pathlib.Path) -> Iterator[pathlib.Path]:
    """Give a temporary path, whose file replaces ``path`` once it is complete.

    If Python is stopped while it writes, the old file is therefore still there.
    """
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        yield temporary
        _replace_when_free(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _DataFile(ABC):
    """The file of one dataset, and the snapshots that still have to go into it.

    Attributes:
        name: the name of the dataset
        path: the path of the file
        recorder_id: the id of the recorder that the file belongs to
        buffer: ``(time, snapshot)`` pairs that are not written yet
        buffered_rows: the number of rows in the buffer
        written_rows: the number of rows in the file
        last_time: the time of the last snapshot in the file
    """

    suffix: ClassVar[str]

    def __init__(self, folder: pathlib.Path, name: str, recorder_id: str):
        """Initialize without a file, see :meth:`create`."""
        self.name = name
        self.path = folder / f"{name}{self.suffix}"
        self.recorder_id = recorder_id
        self._reset()

    def __getstate__(self):
        """Write pending rows so the checkpoint describes the file left on disk."""
        self.write()
        return super().__getstate__()

    def _reset(self) -> None:
        self.buffer: list[tuple[float, Snapshot]] = []
        self.buffered_rows = 0
        self.written_rows = 0
        self.last_time: float | None = None

    def create(self, schema: pa.Schema, if_exists: IfExists) -> None:
        """Create the file without rows.

        Raises:
            ValueError: if there is already a file and it may not be replaced
        """
        if if_exists == "replace":
            with _replace_file(self.path) as path:
                self._write_empty(path, schema)
        else:
            try:
                # Fails if there is a file, also if it was made just now by another
                # process
                self.path.touch(exist_ok=False)
            except FileExistsError:
                _raise_exists(self.name, self.path)
            try:
                self._write_empty(self.path, schema)
            except BaseException:
                self.path.unlink()
                raise
        self._claim()
        self._reset()

    def add(self, time: float, snapshot: Snapshot) -> None:
        """Add a snapshot to the buffer."""
        self.buffer.append((time, snapshot))
        self.buffered_rows += snapshot.num_rows

    def remove(self, time: float) -> None:
        """Remove the last snapshot, if it has the given time."""
        if self.buffer:
            if self.buffer[-1][0] == time:
                self.buffered_rows -= self.buffer.pop()[1].num_rows
        elif self.last_time == time:
            self.check()
            self._remove_last()
            self.last_time = None

    def choose_buffer_size(self) -> int:
        """Return after how many rows to write, if the user didn't choose."""
        return 1000

    def write(self) -> None:
        """Write the buffer to the file. If that fails, the buffer stays as it was."""
        if not self.buffer:
            return
        self.check()
        self._append([snapshot for _, snapshot in self.buffer])
        self.written_rows += self.buffered_rows
        self.last_time = self.buffer[-1][0]
        self.buffer.clear()
        self.buffered_rows = 0

    def clear(self, schema: pa.Schema) -> None:
        """Remove all rows, also from the file."""
        self.check()
        self.create(schema, "replace")

    def check(self) -> None:
        """Raise if the file is not as this recorder left it."""
        if not self._is_unchanged():
            _raise_replaced(self.name, self.path)

    def _claim(self) -> None:  # noqa: B027
        """Remember that the file belongs to this recorder."""

    @abstractmethod
    def _write_empty(self, path: pathlib.Path, schema: pa.Schema) -> None:
        """Write a file without rows."""

    @abstractmethod
    def _append(self, snapshots: list[Snapshot]) -> None:
        """Add the rows of the snapshots to the file."""

    @abstractmethod
    def _remove_last(self) -> None:
        """Remove the rows of the last snapshot from the file."""

    @abstractmethod
    def _is_unchanged(self) -> bool:
        """Return whether the file is as this recorder left it."""

    @abstractmethod
    def read(self, schema: pa.Schema) -> pa.Table:
        """Return the rows in the file."""


class _FileRecorder(_OutputRecorder):
    """What the recorders that write one file per dataset have in common.

    Snapshots are first kept in memory, and written once there are ``buffer_size``
    rows. What is left is written when a dataset is read, and when the recorder is
    closed or cleaned up, or Python exits.
    """

    _file_class: ClassVar[type[_DataFile]]

    def __init__(
        self,
        model: Model,
        output_dir: str | os.PathLike = ".",
        if_exists: IfExists = "fail",
        buffer_size: int | None = None,
    ):
        """Initialize the recorder.

        Args:
            model: the model to observe
            output_dir: the folder for the files, one for every dataset
            if_exists: what ``record`` does if there is already a file for the
                dataset. ``"fail"`` raises a ``ValueError``, ``"replace"`` replaces
                the file right away.
            buffer_size: write the rows of a dataset once there are this many. Until
                then they are only in memory, and lost if Python gets killed. ``None``
                lets the recorder decide: every 1,000 rows, and less often for a large
                Parquet file.
        """
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_size = buffer_size
        self._files: dict[str, _DataFile] = {}
        super().__init__(model, if_exists)
        # Write what is still buffered when the recorder is collected or Python exits.
        weakref.finalize(self, _write_buffers, self._files)

    def __setstate__(self, state) -> None:
        """Restore the recorder and arrange for its new buffers to be written at exit."""
        # Pickle stores a recorder subclass's slots separately from its instance dict.
        instance_state, slots = state if isinstance(state, tuple) else (state, {})
        self.__dict__.update(instance_state)
        for name, value in slots.items():
            setattr(self, name, value)
        weakref.finalize(self, _write_buffers, self._files)

    def _close_output(self) -> None:
        for file in self._files.values():
            file.write()

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Create the file for a dataset."""
        self._check_open()
        file = self._file_class(self.output_dir, dataset_name, self._id)
        file.create(state.schema.insert(0, TIME_FIELD), self.if_exists)
        self._files[dataset_name] = file

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Buffer the snapshot, and write the buffer when it is full."""
        self._check_open()
        file = self._files[dataset_name]
        if is_overwrite:
            file.remove(time)
        if snapshot.num_rows > 0:
            file.add(time, snapshot)
        buffer_size = self.buffer_size
        if buffer_size is None:
            buffer_size = file.choose_buffer_size()
        if file.buffered_rows >= buffer_size:
            file.write()

    def _read_table(self, name: str) -> pa.Table:
        """Return the rows in the file, after writing what is still buffered."""
        self._check_open()
        file = self._files[name]
        file.write()
        file.check()
        if not file.written_rows:
            return self._to_table(name, [])
        return file.read(self._get_schema(name))

    def clear(self, dataset_name: str | None = None) -> None:
        """Remove the recorded data, also from the files.

        The files stay, without rows, so recording can continue.
        """
        self._check_open()
        for name in self._find_names(dataset_name):
            self._store_pending(name)
            self._files[name].clear(self._get_schema(name))

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        self._check_open()
        summary_data = {
            "datasets": len(self._files),
            "output_dir": str(self.output_dir),
        }
        for name, file in self._files.items():
            file.check()
            recording = self._recordings[name]
            summary_data[name] = {
                "enabled": recording.enabled,
                "interval": recording.policy.interval,
                "rows": file.written_rows + file.buffered_rows,
                "size_mb": os.path.getsize(file.path) / (1024 * 1024),
                "last_recorded": recording.last_time,
            }
        return summary_data


def _write_buffers(files: dict[str, _DataFile]) -> None:
    """Write all buffers of a recorder that is cleaned up, or when Python exits."""
    for file in files.values():
        # The folder may be gone by now, or the file may belong to a newer recorder
        with contextlib.suppress(OSError, RuntimeError):
            file.write()


def _to_json(row: dict[str, Any]) -> str:
    """Write a row as JSON, with infinite floats as "Infinity" and "-Infinity"."""
    try:
        return json.dumps(row, allow_nan=False)
    except ValueError:  # JSON has no infinity
        return json.dumps(
            {
                name: ("Infinity" if value > 0 else "-Infinity")
                if isinstance(value, float) and math.isinf(value)
                else value
                for name, value in row.items()
            },
            allow_nan=False,
        )


class _JSONFile(_DataFile):
    """A JSON file with a list of rows, one per line.

    Rows are added by writing them over the end of the list, followed by a new end.
    """

    suffix = ".json"

    _END = b"\n]"

    # The id of the recorder that created each file last, as far as this process knows.
    # A list of rows has no place for it.
    _owners: ClassVar[dict[pathlib.Path, str]] = {}

    def _reset(self) -> None:
        super()._reset()
        self._size = len(b"[" + self._END)
        # Where the rows of the last snapshot start, and how many there are
        self._last_start = 0
        self._last_rows = 0

    def _claim(self) -> None:
        self._owners[self.path.resolve()] = self.recorder_id

    def _write_empty(self, path: pathlib.Path, schema: pa.Schema) -> None:
        path.write_bytes(b"[" + self._END)

    def _append(self, snapshots: list[Snapshot]) -> None:
        # Encode everything first, so an error there leaves the file alone
        separator = b",\n" if self.written_rows else b"\n"
        parts = []
        for snapshot in snapshots:
            rows = b",\n".join(_to_json(row).encode() for row in snapshot.to_pylist())
            parts.append(separator + rows)
            separator = b",\n"
        start = self._size - len(self._END)
        self._replace_end(start, b"".join(parts) + self._END)
        self._last_start = start + sum(map(len, parts[:-1]))
        self._last_rows = snapshots[-1].num_rows

    def _remove_last(self) -> None:
        self._replace_end(self._last_start, self._END)
        self.written_rows -= self._last_rows

    def _replace_end(self, start: int, data: bytes) -> None:
        """Replace the end of the file from ``start`` on, or leave it if that fails."""
        with open(self.path, "rb+", buffering=0) as f:
            f.seek(start)
            old = f.read()
            try:
                self._write_at(f, start, data)
            except BaseException:
                self._write_at(f, start, old)
                raise
        self._size = start + len(data)

    @staticmethod
    def _write_at(f, start: int, data: bytes) -> None:
        f.seek(start)
        view = memoryview(data)
        while view:  # a write to a file without a buffer can be partial
            view = view[f.write(view) :]
        f.truncate()

    def _is_unchanged(self) -> bool:
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return False
        owner = self._owners.get(self.path.resolve(), self.recorder_id)
        return size == self._size and owner == self.recorder_id

    def read(self, schema: pa.Schema) -> pa.Table:
        rows = json.loads(self.path.read_bytes())
        columns = []
        for column in schema:
            values = [row[column.name] for row in rows]
            if pa.types.is_floating(column.type):
                values = [float(v) if isinstance(v, str) else v for v in values]
            columns.append(pa.array(values, type=column.type))
        return pa.Table.from_arrays(columns, schema=schema)


class JSONRecorder(_FileRecorder):
    """Store collected data in JSON files, one for every dataset.

    A file holds a list of rows, each with its ``time``, such as
    ``{"time": 0.0, "unique_id": 1, "wealth": 5}``. Missing values are ``null``.
    JSON has no infinity, so infinite floats are the text ``"Infinity"`` and
    ``"-Infinity"``. ``to_pandas()`` turns them back into floats.

    ``pd.read_json(path)`` guesses the types of the columns, so the text ``"01"``
    becomes the number 1, and it can round the last digits of a float. To get the
    values as they were recorded, use ``pd.read_json(path, dtype=False,
    precise_float=True)``. pandas 2 also needs ``convert_dates=False``. With
    ``dtype=False``, infinite values stay text.

    ``record`` creates the file, and raises if there is already one, so give every run
    its own ``output_dir``. Rows are written in batches. After the run, call
    :meth:`close` or use the recorder in a ``with`` block to have all of them in the
    file. If something else changes the file, using the dataset raises a
    ``RuntimeError``.
    """

    _file_class = _JSONFile


class _ParquetFile(_DataFile):
    """A Parquet file, with the id of its recorder in the metadata.

    Rows can't be added to a Parquet file, so it is written again each time.
    """

    suffix = ".parquet"

    _ID_KEY = b"mesa_recorder_id"

    def _write_empty(self, path: pathlib.Path, schema: pa.Schema) -> None:
        self._write_table(schema.empty_table(), path)

    def choose_buffer_size(self) -> int:
        # The whole file is written again, so do that less often as it grows
        return max(super().choose_buffer_size(), self.written_rows // 4)

    def _append(self, snapshots: list[Snapshot]) -> None:
        table = _concat_snapshots(snapshots)
        if self.written_rows:
            table = pa.concat_tables(
                [self._read_file(), table], promote_options="default"
            )
        self._replace_table(table)

    def _remove_last(self) -> None:
        table = self._read_file()
        table = table.filter(pc.not_equal(table[TIME_FIELD.name], self.last_time))
        self._replace_table(table)
        self.written_rows = table.num_rows

    def _replace_table(self, table: pa.Table) -> None:
        with _replace_file(self.path) as path:
            self._write_table(table, path)

    def _write_table(self, table: pa.Table, path: pathlib.Path) -> None:
        table = table.replace_schema_metadata({self._ID_KEY: self.recorder_id})
        pq.write_table(table, path, compression="snappy")

    def _read_file(self) -> pa.Table:
        # Without partitioning=None, a folder such as "seed=1" becomes a column
        return pq.read_table(self.path, partitioning=None)

    def _is_unchanged(self) -> bool:
        try:
            metadata = pq.read_metadata(self.path)
        except (OSError, pa.ArrowInvalid):
            return False
        recorder_id = (metadata.metadata or {}).get(self._ID_KEY)
        return (
            recorder_id == self.recorder_id.encode()
            and metadata.num_rows == self.written_rows
        )

    def read(self, schema: pa.Schema) -> pa.Table:
        return self._read_file().replace_schema_metadata(None)


class ParquetRecorder(_FileRecorder):
    """Store collected data in Parquet files, one for every dataset.

    ``record`` creates the file, and raises if there is already one, so give every run
    its own ``output_dir``. Rows are written in batches, which get larger with the
    file: up to a fifth of the rows can still be in memory. Set ``buffer_size`` to
    write after a fixed number of rows. That makes a long run slower, because the
    whole file is written each time. After the run, call :meth:`close` or use the
    recorder in a ``with`` block to have all rows in the file. If something else
    changes the file, using the dataset raises a ``RuntimeError``.
    """

    _file_class = _ParquetFile


_SQL_TYPES = {
    pa.int64(): "INTEGER",
    pa.float64(): "REAL",
    pa.bool_(): "BOOLEAN",
    pa.string(): "TEXT",
}


class SQLRecorder(_OutputRecorder):
    """Store collected data in a SQLite database, with a table for every dataset.

    ``record`` creates the table, and raises if there is already one with that name,
    so give every run its own ``db_path``. Rows are written right away. The definition
    of a table holds the id of its recorder, as a comment. If something else replaces
    or deletes the table, using the dataset raises a ``RuntimeError``.

    Columns are declared with the type of the first stored snapshot. SQLite has
    no boolean type, so boolean columns are stored as 0 and 1 and turned back
    into booleans by :meth:`Dataset.to_arrow`, using the schema of the state.

    The names of columns can't differ only in the case of the letters a to z, because
    SQLite treats them as the same.

    A database in memory is lost when the recorder is closed.
    """

    def __init__(
        self,
        model,
        db_path: str | os.PathLike = ":memory:",
        if_exists: IfExists = "fail",
    ):
        """Initialize the recorder and open the database.

        Args:
            model: the model to observe
            db_path: the path of the database, or ``":memory:"`` for one in memory.
                The folder of the path is created if it doesn't exist yet, like
                the ``output_dir`` of the other recorders, so every run can get
                its own folder.
            if_exists: what ``record`` does if there is already a table for the
                dataset. ``"fail"`` raises a ``ValueError``, ``"replace"`` replaces
                the table right away.
        """
        _check_if_exists(if_exists)  # before a database is created
        self.db_path = db_path
        pathlib.Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # __del__ can run in any thread that triggers garbage collection
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # Finalize the connection independently of object-cycle collection;
        # newer Python versions report delayed SQLite cleanup as a warning.
        self._finalizer = weakref.finalize(self, sqlite3.Connection.close, self.conn)
        self._has_written: dict[str, bool] = {}
        super().__init__(model, if_exists)

    def _close_output(self) -> None:
        self._finalizer()

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Create the table for a dataset."""
        self._check_open()
        schema = state.schema.insert(0, TIME_FIELD)
        _check_column_names(dataset_name, schema.names)
        with self.conn:
            # Nobody else can create the table between the check and the creation
            self.conn.execute("BEGIN IMMEDIATE")
            # Names of tables in SQLite don't differ in upper and lower case only
            exists = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = ? COLLATE NOCASE",
                (dataset_name,),
            ).fetchone()
            if exists and self.if_exists == "fail":
                _raise_exists(dataset_name, self.db_path)
            self._create_table(dataset_name, schema)
        self._has_written[dataset_name] = False

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store the rows of a snapshot in the table."""
        self._check_open()
        has_written = self._has_written[dataset_name]
        if not snapshot.num_rows and not (is_overwrite and has_written):
            return
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            self._check_table(dataset_name)
            if not has_written:
                # The first rows can decide the types of the columns
                self._create_table(dataset_name, snapshot.schema)
            elif is_overwrite:
                self.conn.execute(
                    f"DELETE FROM {_quote_identifier(dataset_name)} WHERE time = ?",  # noqa: S608
                    (time,),
                )
            self._insert(dataset_name, snapshot)
        self._has_written[dataset_name] = True

    def _create_table(self, dataset_name: str, schema: pa.Schema) -> None:
        """Create an empty table for a dataset, in place of the one that is there."""
        col_defs = ", ".join(
            f"{_quote_identifier(field.name)} {_SQL_TYPES.get(field.type, '')}".rstrip()
            for field in schema
        )
        self.conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(dataset_name)}")
        self.conn.execute(
            f"CREATE TABLE {_quote_identifier(dataset_name)} "
            f"({col_defs} /* mesa_recorder_id {self._id} */)"
        )

    def _check_table(self, dataset_name: str) -> None:
        """Raise if the table of a dataset isn't the one this recorder made."""
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
            (dataset_name,),
        ).fetchone()
        if row is None or self._id not in row[0]:
            _raise_replaced(dataset_name, self.db_path)

    def _insert(self, dataset_name: str, snapshot: Snapshot) -> None:
        """Insert the rows of a snapshot."""
        names = ", ".join(_quote_identifier(name) for name in snapshot.schema.names)
        placeholders = ", ".join("?" * snapshot.num_columns)
        rows = zip(*(column.to_pylist() for column in snapshot.columns))
        self.conn.executemany(
            f"INSERT INTO {_quote_identifier(dataset_name)} ({names}) VALUES ({placeholders})",  # noqa: S608
            rows,
        )

    def _read_table(self, name: str) -> pa.Table:
        """Return the rows in the database, with the column types of the state."""
        self._check_open()
        self._check_table(name)
        if not self._has_written[name]:
            return self._to_table(name, [])

        schema = self._get_schema(name)
        names = ", ".join(_quote_identifier(column) for column in schema.names)
        rows = self.conn.execute(
            f"SELECT {names} FROM {_quote_identifier(name)}"  # noqa: S608
        ).fetchall()
        columns = list(zip(*rows)) if rows else [()] * len(schema)
        arrays = []
        for column_field, values in zip(schema, columns):
            if pa.types.is_boolean(column_field.type):
                # SQLite stores booleans as 0 and 1
                arrays.append(
                    pa.array(
                        [None if value is None else bool(value) for value in values],
                        type=column_field.type,
                    )
                )
            else:
                arrays.append(pa.array(values, type=column_field.type))
        return pa.Table.from_arrays(arrays, schema=schema)

    def query(self, sql: str) -> pd.DataFrame:
        """Execute custom SQL query."""
        for name in self._recordings:
            self._store_pending(name)
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Remove the recorded data, also from the database.

        The tables stay, without rows, so recording can continue.
        """
        self._check_open()
        names = self._find_names(dataset_name)
        for name in names:
            self._store_pending(name)
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            for name in names:
                self._check_table(name)
                self._create_table(name, self._get_schema(name))
        self._has_written.update(dict.fromkeys(names, False))

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        self._check_open()
        summary_data = {"datasets": len(self._recordings), "database": self.db_path}
        for name, recording in self._recordings.items():
            self._check_table(name)
            (rows,) = self.conn.execute(
                f"SELECT COUNT(*) FROM {_quote_identifier(name)}"  # noqa: S608
            ).fetchone()
            summary_data[name] = {
                "enabled": recording.enabled,
                "interval": recording.policy.interval,
                "rows": rows,
                "last_recorded": recording.last_time,
            }
        return summary_data

    def __del__(self):  # pragma : no cover
        """Close database connection on cleanup."""
        if hasattr(self, "conn"):
            self.conn.close()
