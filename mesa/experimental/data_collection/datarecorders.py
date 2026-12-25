"""DataRecorder for the DataRegistry Architecture.

This module orchestrates data collection from Mesa's DataRegistry, managing
storage and conversion to analysis-ready formats.

Architecture:
    DataRegistry → DataRecorder → Analysis

    - DataRegistry: Pure extraction (what to collect)
    - DataRecorders: Storage orchestration (efficient accumulation) derived from BaseDataRecorder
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
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .basedatarecorder import BaseDataRecorder, _concat_snapshots
from .recording_policy import RecordingPolicy
from .snapshot import TIME_FIELD, Snapshot

if TYPE_CHECKING:
    from mesa.model import Model

IfExists = Literal["replace", "fail"]


def _quote_identifier(name: str) -> str:
    """Return ``name`` as a quoted SQL identifier.

    Embedded double quotes are doubled, which is how SQLite escapes them
    inside a quoted identifier, so dataset and column names containing a
    double quote still produce valid SQL.
    """
    return '"' + name.replace('"', '""') + '"'


def _sql_name_key(name: str) -> str:
    """Return ``name`` as SQLite compares identifiers: ASCII letters ignore case."""
    return "".join(char.lower() if char.isascii() else char for char in name)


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


@dataclass
class DatasetStorage:
    """Storage container with sliding window support.

    ``blocks`` holds ``(time, snapshot)`` pairs.
    """

    blocks: deque = field(default_factory=deque)
    metadata: dict[str, Any] = field(default_factory=dict)
    total_rows: int = 0
    estimated_size_bytes: int = 0


class DataRecorder(BaseDataRecorder):
    """In-memory data recorder (default implementation)."""

    def __init__(
        self,
        model: Model,
        config: dict[str, RecordingPolicy | dict[str, Any]] | None = None,
        window_size: int | None = None,
    ):
        """Initialize the recorder and subscribe to model observables.

        Args:
            model: The model to observe.
            config: Mapping of dataset names to the policy for recording them.
            window_size: The number of snapshots to keep per dataset, or None
                to keep all of them. For a TableDataSet each snapshot holds the
                rows added since the previous one, so the window keeps the rows
                of the last ``window_size`` recordings.
        """
        self.window_size = _check_window_size(window_size)
        self.storage: dict[str, DatasetStorage] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize storage with deque for efficient windowing."""
        self.storage[dataset_name] = DatasetStorage(
            blocks=deque(),
            metadata={"initialized": True, "type": type(dataset).__name__.lower()},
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

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""
        if name not in self.storage:
            raise KeyError(f"Dataset '{name}' not found")
        blocks = self.storage[name].blocks
        return self._to_dataframe(name, [snapshot for _, snapshot in blocks])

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
            f"DataRecorder("
            f"datasets={len(self.storage)}, "
            f"rows={sum(s.total_rows for s in self.storage.values())}, "
            f"memory={memory})"
        )


class JSONDataRecorder(BaseDataRecorder):
    """Store data as JSON files.

    JSON files are written only when :meth:`save_to_json` is called. Saving
    overwrites the files for the configured datasets; constructing or collecting
    with a recorder does not change existing files.

    Each file holds a list of snapshots, each as ``{"time": ..., "data": [...]}``
    with one dict per row. Missing values are written as ``null``.
    """

    def __init__(
        self,
        model,
        config: dict[str, RecordingPolicy | dict[str, Any]] | None = None,
        output_dir=".",
        if_exists: IfExists = "replace",
        window_size: int | None = None,
    ):
        """Initialize JSON Recorder.

        Args:
            model: The model to observe.
            config: Mapping of dataset names to the policy for recording them.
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
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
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

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to DataFrame."""
        if name not in self.data:
            raise KeyError(f"Dataset '{name}' not found")
        return self._to_dataframe(name, [snapshot for _, snapshot in self.data[name]])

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


class ParquetDataRecorder(BaseDataRecorder):
    """Store collected data in Parquet files.

    For each dataset, the first non-empty flush replaces an existing file.
    Later flushes from the same recorder append to that file. Creating a
    recorder or flushing an empty buffer leaves existing files untouched.
    """

    def __init__(
        self,
        model,
        config: dict[str, RecordingPolicy | dict[str, Any]] | None = None,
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
        # Write what is still buffered when the recorder is collected or Python exits.
        weakref.finalize(
            self, _write_buffers, self.buffers, self.output_dir, self._has_written
        )

        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize buffer for dataset."""
        filepath = self.output_dir / f"{dataset_name}.parquet"
        if self.if_exists == "fail" and filepath.exists():
            raise ValueError(f"Dataset file already exists: {filepath}")
        self.buffers[dataset_name] = []
        self._buffered_rows[dataset_name] = 0
        self._has_written[dataset_name] = False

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
                table = pq.read_table(filepath, partitioning=None)
                table = table.filter(pc.not_equal(table[TIME_FIELD.name], float(time)))
                pq.write_table(table, filepath, compression="snappy")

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
            append=self._has_written[dataset_name],
        )
        self._buffered_rows[dataset_name] = 0
        self._has_written[dataset_name] = True

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Read data from Parquet file."""
        if name not in self.buffers:
            raise KeyError(f"Dataset '{name}' not found")

        # Flush any remaining buffered data first
        self._flush_buffer(name)

        filepath = self.output_dir / f"{name}.parquet"
        if not self._has_written[name] or not filepath.exists():
            return self._to_dataframe(name, [])

        return pq.read_table(filepath, partitioning=None).to_pandas()

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear recorded data by deleting the Parquet file(s).

        This recorder keeps its data in the Parquet files, not in memory, so
        clearing a dataset deletes its file and empties its write buffer.
        """
        if dataset_name is None:
            names = list(self.buffers)
        elif dataset_name not in self.buffers:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        else:
            names = [dataset_name]

        for name in names:
            filepath = self.output_dir / f"{name}.parquet"
            if filepath.exists():  # pragma: no cover
                filepath.unlink()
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


def _write_buffer(buffer: list, filepath: pathlib.Path, append: bool = True) -> None:
    """Write buffered snapshots to Parquet and empty the buffer.

    When ``append`` is false, an existing file is replaced by this buffer.
    """
    if not buffer:
        return
    table = _concat_snapshots([snapshot for _, snapshot in buffer])
    if append and filepath.exists():
        table = pa.concat_tables(
            [pq.read_table(filepath, partitioning=None), table],
            promote_options="default",
        )
    pq.write_table(table, filepath, compression="snappy")
    buffer.clear()


def _write_buffers(
    buffers: dict[str, list],
    output_dir: pathlib.Path,
    has_written: dict[str, bool],
) -> None:
    """Write all buffers of a ParquetDataRecorder that is collected or at exit."""
    for name, buffer in buffers.items():
        with contextlib.suppress(OSError):  # the output directory may be gone by now
            if buffer:
                _write_buffer(
                    buffer,
                    output_dir / f"{name}.parquet",
                    append=has_written[name],
                )
                has_written[name] = True


_SQL_TYPES = {
    pa.int64(): "INTEGER",
    pa.float64(): "REAL",
    pa.bool_(): "BOOLEAN",
    pa.string(): "TEXT",
}


class SQLDataRecorder(BaseDataRecorder):
    """Store collected data in SQLite database.

    For each configured dataset, an existing table is replaced in the same
    transaction as the first non-empty snapshot written by this recorder.
    Constructing a recorder or collecting an empty snapshot leaves the table
    untouched; later snapshots append as usual.

    Columns are declared with the type of the first stored snapshot. SQLite has
    no boolean type, so boolean columns are stored as 0 and 1 and turned back
    into booleans by :meth:`get_table_dataframe`, using the dataset's schema.
    """

    def __init__(
        self,
        model,
        config: dict[str, RecordingPolicy | dict[str, Any]] | None = None,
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
        weakref.finalize(self, sqlite3.Connection.close, self.conn)
        self.metadata: dict[str, dict] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize SQL table metadata."""
        # SQLite table names ignore case, so "sheep" and "Sheep" would share a table
        key = _sql_name_key(dataset_name)
        for other in self.metadata:
            if _sql_name_key(other) == key:
                raise ValueError(
                    f"Dataset '{dataset_name}' would be stored in the same SQLite "
                    f"table as dataset '{other}', because SQLite table names "
                    "ignore case; give one of them another name"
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
        # SQLite column names ignore case, so "wealth" and "Wealth" would clash
        seen: dict[str, str] = {}
        for column in schema.names:
            other = seen.setdefault(_sql_name_key(column), column)
            if other != column:
                raise ValueError(
                    f"Dataset '{dataset_name}' has columns '{other}' and '{column}', "
                    "which are the same column in SQLite because column names "
                    "ignore case; rename one of them"
                )
        col_defs = ", ".join(
            f"{_quote_identifier(field.name)} {_SQL_TYPES.get(field.type, '')}".rstrip()
            for field in schema
        )
        self.conn.execute(
            f"CREATE TABLE {_quote_identifier(dataset_name)} ({col_defs})"
        )
        self.metadata[dataset_name]["table_created"] = True
        self.metadata[dataset_name]["columns"] = schema.names

    def _insert(self, dataset_name: str, snapshot: Snapshot) -> None:
        """Insert the rows of a snapshot."""
        names = ", ".join(_quote_identifier(name) for name in snapshot.schema.names)
        placeholders = ", ".join("?" * snapshot.num_columns)
        rows = zip(*(column.to_pylist() for column in snapshot.columns))
        self.conn.executemany(
            f"INSERT INTO {_quote_identifier(dataset_name)} ({names}) VALUES ({placeholders})",  # noqa: S608
            rows,
        )

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame, with the dataset's column types."""
        if name not in self.metadata:
            raise KeyError(f"Dataset '{name}' not found")

        if not self.metadata[name]["table_created"]:
            return self._to_dataframe(name, [])

        schema = self.registry.datasets[name].schema.insert(0, TIME_FIELD)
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
        return pa.Table.from_arrays(arrays, schema=schema).to_pandas()

    def query(self, sql: str) -> pd.DataFrame:
        """Execute custom SQL query."""
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data by dropping tables."""
        if dataset_name is None:
            names = list(self.metadata)
        elif dataset_name not in self.metadata:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        else:
            names = [dataset_name]

        for name in names:
            self.conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(name)}")
            self.metadata[name]["table_created"] = False
            self.metadata[name]["columns"] = []
            self.metadata[name]["has_written"] = False

        self.conn.commit()

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {"datasets": len(self.metadata), "database": self.db_path}

        for name, meta in self.metadata.items():
            if meta["table_created"]:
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
