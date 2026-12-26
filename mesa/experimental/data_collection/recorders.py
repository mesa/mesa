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
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import sqlite3
import uuid
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .baserecorder import BaseRecorder, _concat_snapshots
from .snapshot import TIME_FIELD, Snapshot

if TYPE_CHECKING:
    from typing import Self

    from mesa.model import Model

IfExists = Literal["replace", "fail"]


def _quote_identifier(name: str) -> str:
    """Return ``name`` as a quoted SQL identifier.

    Embedded double quotes are doubled, which is how SQLite escapes them
    inside a quoted identifier, so dataset and column names containing a
    double quote still produce valid SQL.
    """
    return '"' + name.replace('"', '""') + '"'


def _check_window_size(window_size: int | None) -> int | None:
    """Return the window size, or raise if it is not a positive number or None."""
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be > 0 or None, got {window_size}")
    return window_size


def _check_if_exists(if_exists: str) -> IfExists:
    """Return ``if_exists`` if it is a valid value, and raise otherwise.

    Args:
        if_exists: what to do with existing output, ``"replace"`` or ``"fail"``

    Raises:
        ValueError: if ``if_exists`` is not ``"replace"`` or ``"fail"``
    """
    if if_exists not in ("replace", "fail"):
        raise ValueError(
            f"if_exists must be either 'replace' or 'fail', got {if_exists!r}"
        )
    return if_exists


def _raise_replaced(name: str, output: Any) -> NoReturn:
    """Raise because the data of a dataset is no longer that of this recorder."""
    raise RuntimeError(
        f"The data of dataset '{name}' in {output} was replaced by another recorder, "
        "so it belongs to another run. Give every run its own file or database"
    )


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
    """In-memory data recorder (default implementation)."""

    def __init__(
        self,
        model: Model,
        window_size: int | None = None,
    ):
        """Initialize the recorder and subscribe to model observables.

        Args:
            model: The model to observe.
            window_size: The number of snapshots to keep per dataset, or None
                to keep all of them. For a TableState each snapshot holds the
                rows added since the previous one, so the window keeps the rows
                of the last ``window_size`` recordings.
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


class JSONRecorder(BaseRecorder):
    """Store data as JSON files.

    JSON files are written only when :meth:`save_to_json` is called. Saving
    overwrites the files for the recorded datasets; creating a recorder or
    recording with it does not change existing files.

    Each file holds a list of snapshots, each as ``{"time": ..., "data": [...]}``
    with one dict per row. Missing values are written as ``null``.
    """

    def __init__(
        self,
        model,
        output_dir=".",
        if_exists: IfExists = "replace",
        window_size: int | None = None,
    ):
        """Initialize JSON Recorder.

        Args:
            model: The model to observe.
            output_dir: The directory to write the files to.
            if_exists: What to do with existing files.
            window_size: The number of snapshots to keep per dataset, or None
                to keep all of them.
        """
        self.window_size = _check_window_size(window_size)
        self.if_exists = _check_if_exists(if_exists)
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, deque] = {}
        super().__init__(model)

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Initialize an empty deque, bounded by the recorder's window_size."""
        filepath = self.output_dir / f"{dataset_name}.json"
        if self.if_exists == "fail" and filepath.exists():
            raise ValueError(f"Dataset file already exists: {filepath}")
        self.data[dataset_name] = deque(maxlen=self.window_size)

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store the snapshot, replacing the last one if it has the same time."""
        snapshots = self.data[dataset_name]
        if is_overwrite and snapshots and snapshots[-1][0] == time:
            snapshots.pop()
        snapshots.append((time, snapshot))

    def _read_table(self, name: str) -> pa.Table:
        """Return the stored snapshots as one table."""
        return self._to_table(name, [snapshot for _, snapshot in self.data[name]])

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear recorded data, keeping the datasets so recording can continue.

        Files already written by :meth:`save_to_json` are left on disk. The next
        ``save_to_json()`` overwrites them.
        """
        if dataset_name is None:
            for snapshots in self.data.values():
                snapshots.clear()
        else:
            if dataset_name not in self.data:
                raise KeyError(f"Dataset '{dataset_name}' not found")
            self.data[dataset_name].clear()

    def summary(self) -> dict[str, Any]:
        """Get summary."""
        return {
            "datasets": len(self.data),
            "output_dir": str(self.output_dir),
            "details": {
                name: {
                    "snapshots": len(snapshots),
                    "enabled": self._recordings[name].enabled,
                }
                for name, snapshots in self.data.items()
            },
        }

    def save_to_json(self):
        """Save all data to JSON files, replacing existing files."""
        for name, snapshots in self.data.items():
            filepath = self.output_dir / f"{name}.json"
            records = [
                {
                    "time": time,
                    "data": snapshot.drop_columns(TIME_FIELD.name).to_pylist(),
                }
                for time, snapshot in snapshots
            ]
            # Encode first, so a value that cannot be encoded fails before the
            # existing file is opened and truncated.
            text = json.dumps(records, indent=2)
            with open(filepath, "w") as f:
                f.write(text)


class ParquetRecorder(BaseRecorder):
    """Store collected data in Parquet files.

    For each dataset, the first non-empty flush replaces an existing file.
    Later flushes from the same recorder append to that file. Creating a
    recorder or flushing an empty buffer leaves existing files untouched.

    Give every run its own ``output_dir``. The metadata of a file holds the id of
    the recorder that wrote it. If another recorder has replaced the file, reading,
    adding to or clearing the dataset raises a ``RuntimeError``.
    """

    def __init__(
        self,
        model,
        output_dir: str = ".",
        if_exists: IfExists = "replace",
    ):
        """Initialize Parquet storage backend."""
        self.if_exists = _check_if_exists(if_exists)
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Buffers of (time, snapshot) pairs for batching writes
        self.buffers: dict[str, list] = {}
        self._buffered_rows: dict[str, int] = {}
        self._has_written: dict[str, bool] = {}
        self.buffer_size = 1000  # Write every N rows

        self._id = uuid.uuid4().hex
        # The recorder whose file was there when a dataset was made or cleared
        self._previous_ids: dict[str, str | None] = {}

        # Write what is still buffered when the recorder is collected or Python exits.
        weakref.finalize(
            self,
            _write_buffers,
            self.buffers,
            self.output_dir,
            self._has_written,
            self._id,
            self._previous_ids,
        )

        super().__init__(model)

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Initialize the buffer for a dataset."""
        filepath = self.output_dir / f"{dataset_name}.parquet"
        if self.if_exists == "fail" and filepath.exists():
            raise ValueError(f"Dataset file already exists: {filepath}")
        self.buffers[dataset_name] = []
        self._buffered_rows[dataset_name] = 0
        self._has_written[dataset_name] = False
        self._previous_ids[dataset_name] = _read_recorder_id(filepath)

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Buffer the snapshot and write to Parquet when the buffer is full."""
        buffer = self.buffers[dataset_name]

        if is_overwrite:
            removed_from_buffer = False
            while buffer and buffer[-1][0] == time:
                self._buffered_rows[dataset_name] -= buffer.pop()[1].num_rows
                removed_from_buffer = True

            # If the buffer held nothing at this time, the rows are in the file
            filepath = self.output_dir / f"{dataset_name}.parquet"
            if (
                self._has_written[dataset_name]
                and not removed_from_buffer
                and filepath.exists()
            ):
                table = _read_parquet(filepath, self._id)
                table = table.filter(pc.not_equal(table[TIME_FIELD.name], float(time)))
                _write_parquet(table, filepath, self._id)

        if snapshot.num_rows > 0:
            buffer.append((time, snapshot))
            self._buffered_rows[dataset_name] += snapshot.num_rows

        if self._buffered_rows[dataset_name] >= self.buffer_size:
            self._flush_buffer(dataset_name)

    def _flush_buffer(self, dataset_name: str):
        """Write buffer to Parquet file."""
        buffer = self.buffers[dataset_name]
        if not buffer:
            return

        _write_buffer(
            buffer,
            self.output_dir / f"{dataset_name}.parquet",
            self._id,
            append=self._has_written[dataset_name],
        )
        self._buffered_rows[dataset_name] = 0
        self._has_written[dataset_name] = True

    def _read_table(self, name: str) -> pa.Table:
        """Return the rows in the file, after writing what is still buffered."""
        # Flush any remaining buffered data first
        self._flush_buffer(name)

        filepath = self.output_dir / f"{name}.parquet"
        if not self._has_written[name] or not filepath.exists():
            return self._to_table(name, [])

        return _read_parquet(filepath, self._id)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear recorded data by deleting the Parquet file(s).

        This recorder keeps its data in the Parquet files, not in memory, so
        clearing a dataset deletes its file and empties its write buffer. A file
        that this recorder hasn't written to is left on disk.
        """
        if dataset_name is None:
            names = list(self.buffers)
        elif dataset_name not in self.buffers:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        else:
            names = [dataset_name]

        for name in names:
            filepath = self.output_dir / f"{name}.parquet"
            if self._has_written[name] and filepath.exists():
                if _read_recorder_id(filepath) != self._id:
                    _raise_replaced(name, filepath)
                filepath.unlink()
            self._previous_ids[name] = _read_recorder_id(filepath)
            self.buffers[name].clear()
            self._buffered_rows[name] = 0
            self._has_written[name] = False

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {
            "datasets": len(self.buffers),
            "output_dir": str(self.output_dir),
        }

        for name in self.buffers:
            row_count = self._buffered_rows[name]
            size_mb = 0
            filepath = self.output_dir / f"{name}.parquet"
            if self._has_written[name] and filepath.exists():
                if _read_recorder_id(filepath) != self._id:
                    _raise_replaced(name, filepath)
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                row_count += pq.read_metadata(filepath).num_rows

            summary_data[name] = {
                "enabled": self._recordings[name].enabled,
                "interval": self._recordings[name].policy.interval,
                "rows": row_count,
                "size_mb": size_mb,
                "last_recorded": self._recordings[name].last_time,
            }

        return summary_data


# Where the id of the recorder is kept in the metadata of a Parquet file
_RECORDER_ID_KEY = b"mesa_recorder_id"


def _read_recorder_id(filepath: pathlib.Path) -> str | None:
    """Return the id of the recorder that wrote a Parquet file.

    None if there is no such file, or if it wasn't written by a recorder.
    """
    try:
        metadata = pq.read_schema(filepath).metadata or {}
    except (OSError, pa.ArrowInvalid):
        return None
    recorder_id = metadata.get(_RECORDER_ID_KEY)
    return None if recorder_id is None else recorder_id.decode()


def _write_parquet(table: pa.Table, filepath: pathlib.Path, recorder_id: str) -> None:
    """Write a table to a Parquet file, with the id of the recorder."""
    table = table.replace_schema_metadata({_RECORDER_ID_KEY: recorder_id})
    pq.write_table(table, filepath, compression="snappy")


def _read_parquet(filepath: pathlib.Path, recorder_id: str) -> pa.Table:
    """Return the table in a Parquet file, and raise if another recorder wrote it."""
    table = pq.read_table(filepath, partitioning=None)
    if (table.schema.metadata or {}).get(_RECORDER_ID_KEY) != recorder_id.encode():
        _raise_replaced(filepath.stem, filepath)
    return table.replace_schema_metadata(None)


def _write_buffer(
    buffer: list, filepath: pathlib.Path, recorder_id: str, append: bool = True
) -> None:
    """Write buffered snapshots to Parquet and empty the buffer.

    When ``append`` is false, an existing file is replaced by this buffer.
    """
    if not buffer:
        return
    table = _concat_snapshots([snapshot for _, snapshot in buffer])
    if append and filepath.exists():
        table = pa.concat_tables(
            [_read_parquet(filepath, recorder_id), table],
            promote_options="default",
        )
    _write_parquet(table, filepath, recorder_id)
    buffer.clear()


def _write_buffers(
    buffers: dict[str, list],
    output_dir: pathlib.Path,
    has_written: dict[str, bool],
    recorder_id: str,
    previous_ids: dict[str, str | None],
) -> None:
    """Write all buffers of a ParquetRecorder that is collected or at exit.

    That can be long after its run has ended. If another recorder has written the
    file in the meantime, its data is newer, so the buffer is dropped.
    """
    for name, buffer in buffers.items():
        if not buffer:
            continue
        filepath = output_dir / f"{name}.parquet"
        expected_id = recorder_id if has_written[name] else previous_ids[name]
        if _read_recorder_id(filepath) not in (None, expected_id):
            continue
        # the output directory may be gone by now, or hold a file of something else
        with contextlib.suppress(OSError, RuntimeError):
            _write_buffer(buffer, filepath, recorder_id, append=has_written[name])
            has_written[name] = True


_SQL_TYPES = {
    pa.int64(): "INTEGER",
    pa.float64(): "REAL",
    pa.bool_(): "BOOLEAN",
    pa.string(): "TEXT",
}


class SQLRecorder(BaseRecorder):
    """Store collected data in SQLite database.

    For each recorded dataset, an existing table is replaced in the same
    transaction as the first non-empty snapshot written by this recorder.
    Constructing a recorder or collecting an empty snapshot leaves the table
    untouched; later snapshots append as usual.

    Columns are declared with the type of the first stored snapshot. SQLite has
    no boolean type, so boolean columns are stored as 0 and 1 and turned back
    into booleans by :meth:`Dataset.to_arrow`, using the schema of the state.

    Give every run its own ``db_path``. The definition of a table holds the id of
    the recorder that made it, as a comment. If another recorder has replaced the
    table, reading, adding to or clearing the dataset raises a ``RuntimeError``.
    """

    def __init__(
        self,
        model,
        db_path: str = ":memory:",
        if_exists: IfExists = "replace",
    ):
        """Initialize SQL storage backend."""
        self.db_path = db_path
        self.if_exists = _check_if_exists(if_exists)
        # __del__ can run in any thread that triggers garbage collection
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # Finalize the connection independently of object-cycle collection;
        # newer Python versions report delayed SQLite cleanup as a warning.
        self._finalizer = weakref.finalize(self, sqlite3.Connection.close, self.conn)
        self.metadata: dict[str, dict] = {}
        self._id = uuid.uuid4().hex
        super().__init__(model)

    def close(self) -> None:
        """Stop recording and close the database.

        The model can keep running, but nothing is recorded anymore. Call
        ``model.stop()`` first if you need the row at the end of the run, and
        close the recorder after the run has returned rather than from a step
        or signal handler. A database in memory is lost when it is closed.
        Closing again does nothing.
        """
        self._unsubscribe_from_model()
        self._finalizer()

    def __enter__(self) -> Self:
        """Return the recorder, so it can be used in a ``with`` block."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the recorder at the end of a ``with`` block."""
        self.close()

    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Initialize SQL table metadata.

        Raises:
            RuntimeError: if the recorder has been closed
        """
        if not self._finalizer.alive:
            raise RuntimeError(
                f"can't record {dataset_name!r}, because this recorder has been closed"
            )
        if self.if_exists == "fail":
            exists = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (dataset_name,),
            ).fetchone()
            if exists:
                raise ValueError(f"Dataset table already exists: {dataset_name}")
        self.metadata[dataset_name] = {
            "table_created": False,
            "columns": [],
            "has_written": False,
        }

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store a snapshot, replacing prior table contents on the first actual write."""
        metadata = self.metadata[dataset_name]
        if metadata["table_created"]:
            self._check_table(dataset_name)
        if snapshot.num_rows == 0:
            if is_overwrite and metadata["has_written"] and metadata["table_created"]:
                with self.conn:
                    self.conn.execute(
                        f"DELETE FROM {_quote_identifier(dataset_name)} WHERE time = ?",  # noqa: S608
                        (time,),
                    )
            return

        previous_metadata = metadata.copy()
        try:
            with self.conn:
                if not metadata["has_written"]:
                    # Replace only when this recorder performs its first real
                    # write, so opening a recorder never changes old output.
                    if not self.conn.in_transaction:
                        self.conn.execute("BEGIN")
                    if self.if_exists == "replace":
                        self.conn.execute(
                            f"DROP TABLE IF EXISTS {_quote_identifier(dataset_name)}"
                        )
                    metadata["table_created"] = False
                    metadata["columns"] = []
                elif is_overwrite and metadata["table_created"]:
                    self.conn.execute(
                        f"DELETE FROM {_quote_identifier(dataset_name)} WHERE time = ?",  # noqa: S608
                        (time,),
                    )

                if not metadata["table_created"]:
                    self._create_table(dataset_name, snapshot.schema)
                self._insert(dataset_name, snapshot)
        except Exception:
            metadata.update(previous_metadata)
            raise
        else:
            metadata["has_written"] = True

    def _create_table(self, dataset_name: str, schema: pa.Schema) -> None:
        """Create the table for a dataset, with column types from the schema."""
        col_defs = ", ".join(
            f"{_quote_identifier(field.name)} {_SQL_TYPES.get(field.type, '')}".rstrip()
            for field in schema
        )
        self.conn.execute(
            f"CREATE TABLE {_quote_identifier(dataset_name)} "
            f"({col_defs} /* mesa_recorder_id {self._id} */)"
        )
        self.metadata[dataset_name]["table_created"] = True
        self.metadata[dataset_name]["columns"] = schema.names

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
        if not self.metadata[name]["table_created"]:
            return self._to_table(name, [])

        self._check_table(name)
        schema = self._recordings[name].state.schema.insert(0, TIME_FIELD)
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
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data by dropping tables.

        A table that this recorder hasn't written to is left in the database.
        """
        if dataset_name is None:
            names = list(self.metadata)
        elif dataset_name not in self.metadata:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        else:
            names = [dataset_name]

        for name in names:
            if self.metadata[name]["table_created"]:
                self._check_table(name)
                self.conn.execute(f"DROP TABLE {_quote_identifier(name)}")
            self.metadata[name]["table_created"] = False
            self.metadata[name]["columns"] = []
            self.metadata[name]["has_written"] = False

        self.conn.commit()

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {"datasets": len(self.metadata), "database": self.db_path}

        for name, meta in self.metadata.items():
            if meta["table_created"]:
                self._check_table(name)
                cursor = self.conn.execute(
                    f"SELECT COUNT(*) FROM {_quote_identifier(name)}"  # noqa: S608
                )
                row_count = cursor.fetchone()[0]
            else:
                row_count = 0

            summary_data[name] = {
                "enabled": self._recordings[name].enabled,
                "interval": self._recordings[name].policy.interval,
                "rows": row_count,
                "last_recorded": self._recordings[name].last_time,
            }

        return summary_data

    def __del__(self):  # pragma : no cover
        """Close database connection on cleanup."""
        if hasattr(self, "conn"):
            self.conn.close()
