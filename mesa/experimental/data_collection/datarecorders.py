"""DataRecorder for the DataRegistry Architecture.

This module orchestrates data collection from Mesa's DataRegistry, managing
storage and conversion to analysis-ready formats.

Architecture:
    DataRegistry → DataRecorder → Analysis

    - DataRegistry: Pure extraction (what to collect)
    - DataRecorders: Storage orchestration (efficient accumulation) derived from BaseDataRecorder
    - Observable-based auto-collection - subscribes to model.time observable

"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import sqlite3
import weakref
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mesa.utils import convert_numpy_scalar

from .basedatarecorder import BaseDataRecorder, DatasetConfig
from .snapshot import Snapshot

if TYPE_CHECKING:
    from mesa.model import Model


_SQLITE_MAX_INT = 2**63 - 1  # the largest integer SQLite can store


def _to_frame(
    blocks: Iterable[tuple[int | float, Snapshot]], columns: list[str]
) -> pd.DataFrame:
    """Return (time, snapshot) blocks as one DataFrame with a time column.

    Columns are joined as arrays, so each keeps its type.
    """
    times, snapshots = zip(*blocks)
    frame = pd.DataFrame(
        {
            column: np.concatenate([s.columns[column] for s in snapshots])
            for column in columns
        }
    )
    frame["time"] = np.repeat(times, [len(s) for s in snapshots])
    return frame


@dataclass
class DatasetStorage:
    """Storage container with sliding window support."""

    blocks: deque = field(default_factory=deque)  # (time, Snapshot) pairs
    columns: list[str] = field(default_factory=list)
    total_rows: int = 0
    estimated_size_bytes: int = 0


class DataRecorder(BaseDataRecorder):
    """In-memory data recorder (default implementation)."""

    def __init__(
        self,
        model: Model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
    ):
        """Initialize the recorder and subscribe to model observables."""
        self.storage: dict[str, DatasetStorage] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize storage with deque for efficient windowing."""
        config = self.configs[dataset_name]
        maxlen = config.window_size if config.window_size else None

        self.storage[dataset_name] = DatasetStorage(blocks=deque(maxlen=maxlen))

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store a snapshot with automatic window management."""
        storage = self.storage[dataset_name]
        config = self.configs[dataset_name]
        storage.columns = list(snapshot.columns)

        removed = None
        # An empty snapshot stores no block, so the last block may belong to an
        # earlier time.
        if is_overwrite and storage.blocks and storage.blocks[-1][0] == time:
            _, removed = storage.blocks.pop()
        elif config.window_size and len(storage.blocks) >= config.window_size:
            _, removed = storage.blocks.popleft()
        if removed is not None:
            storage.total_rows -= len(removed)
            storage.estimated_size_bytes -= removed.nbytes

        if len(snapshot):
            storage.blocks.append((time, snapshot))
            storage.total_rows += len(snapshot)
            storage.estimated_size_bytes += snapshot.nbytes

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data."""
        if dataset_name is None:
            for storage in self.storage.values():
                storage.blocks.clear()
                storage.total_rows = 0
                storage.estimated_size_bytes = 0
        else:
            if dataset_name not in self.storage:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            storage = self.storage[dataset_name]
            storage.blocks.clear()
            storage.total_rows = 0
            storage.estimated_size_bytes = 0

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""
        if name not in self.storage:
            raise KeyError(f"Dataset '{name}' not found")

        storage = self.storage[name]
        if not storage.blocks:
            return pd.DataFrame(columns=[*storage.columns, "time"])

        return _to_frame(storage.blocks, storage.columns)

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
                    "enabled": self.configs[name].enabled,
                    "interval": self.configs[name].interval,
                    "blocks": len(storage.blocks),
                    "rows": storage.total_rows,
                    "next_collection": self.configs[name]._next_collection,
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


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON Encoder that handles Numpy types."""

    def default(self, obj):
        """Convert Numpy types to native Python types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        try:
            return convert_numpy_scalar(obj)
        except TypeError:
            pass
        return super().default(obj)


class JSONDataRecorder(BaseDataRecorder):
    """Store data as JSON files."""

    def __init__(
        self,
        model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
        output_dir=".",
    ):
        """Initialize JSON Recorder."""
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, deque] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize an empty deque, bounded by the dataset's window_size."""
        self.data[dataset_name] = deque(maxlen=self.configs[dataset_name].window_size)

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store the snapshot as a list of row dicts."""
        if is_overwrite and self.data[dataset_name]:
            self.data[dataset_name].pop()
        self.data[dataset_name].append({"time": time, "data": snapshot.to_records()})

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored JSON-like data to DataFrame."""
        if name not in self.data:
            raise KeyError(f"Dataset '{name}' not found")

        records = [
            {**row, "time": snapshot["time"]}
            for snapshot in self.data[name]
            for row in snapshot["data"]
        ]
        return pd.DataFrame(records) if records else pd.DataFrame(columns=["time"])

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
                    "enabled": self.configs[name].enabled,
                }
                for name, snapshots in self.data.items()
            },
        }

    def save_to_json(self):
        """Save all data to JSON files."""
        for name, snapshots in self.data.items():
            filepath = self.output_dir / f"{name}.json"
            # Encode first, so a value that cannot be encoded fails before the
            # existing file is opened and truncated.
            text = json.dumps(list(snapshots), indent=2, cls=NumpyJSONEncoder)
            with open(filepath, "w") as f:
                f.write(text)


class ParquetDataRecorder(BaseDataRecorder):
    """Store collected data in Parquet files."""

    def __init__(
        self,
        model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
        output_dir: str = ".",
    ):
        """Initialize Parquet storage backend."""
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Buffers of (time, snapshot) for batching writes. Snapshots keep each
        # column's type, so it is the same in every write to the file.
        self.buffers: dict[str, list[tuple[int | float, Snapshot]]] = {}
        self.buffer_size = 1000  # Write every N rows
        # Write what is still buffered when the recorder is collected or Python exits.
        # Import what that write needs now: at exit, pyarrow.pandas_compat can't be
        # imported if it still has to import concurrent.futures.thread, which
        # registers an atexit handler
        import pyarrow.pandas_compat  # noqa: PLC0415
        import pyarrow.parquet  # noqa: F401, PLC0415

        weakref.finalize(self, _write_buffers, self.buffers, self.output_dir)

        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize buffer for dataset."""
        self.buffers[dataset_name] = []

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Buffer data and write to Parquet when buffer is full."""
        buffer = self.buffers[dataset_name]

        # handle overwrite
        if is_overwrite:
            filepath = self.output_dir / f"{dataset_name}.parquet"
            if buffer and buffer[-1][0] == time:
                buffer.pop()
            # If the buffer was empty (flushed), we must remove it from the physical file
            elif filepath.exists():
                df = pd.read_parquet(filepath)
                df = df[df["time"] != time]  # Drop the overwritten rows
                df.to_parquet(filepath, index=False, compression="snappy")

        if len(snapshot):
            buffer.append((time, snapshot))

        # Flush to disk if buffer is full
        if self._buffered_rows(dataset_name) >= self.buffer_size:
            self._flush_buffer(dataset_name)

    def _buffered_rows(self, dataset_name: str) -> int:
        """Return the number of rows waiting to be written."""
        return sum(len(snapshot) for _, snapshot in self.buffers[dataset_name])

    def _flush_buffer(self, dataset_name: str):
        """Write buffer to Parquet file."""
        _write_buffer(
            self.buffers[dataset_name], self.output_dir / f"{dataset_name}.parquet"
        )

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Read data from Parquet file."""
        if name not in self.buffers:
            raise KeyError(f"Dataset '{name}' not found")

        # Flush any remaining buffered data first
        self._flush_buffer(name)

        filepath = self.output_dir / f"{name}.parquet"
        if not filepath.exists():
            return pd.DataFrame(columns=["time"])

        return pd.read_parquet(filepath)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear recorded data by deleting the Parquet file(s).

        This recorder keeps its data in the Parquet files, not in memory, so
        clearing a dataset deletes its file and empties its write buffer.
        """
        if dataset_name is None:
            for name in self.buffers:
                filepath = self.output_dir / f"{name}.parquet"
                if filepath.exists():  # pragma: no cover
                    filepath.unlink()
                self.buffers[name].clear()
        else:
            if dataset_name not in self.buffers:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            filepath = self.output_dir / f"{dataset_name}.parquet"
            if filepath.exists():  # pragma: no cover
                filepath.unlink()
            self.buffers[dataset_name].clear()

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {
            "datasets": len(self.buffers),
            "output_dir": str(self.output_dir),
        }

        for name in self.buffers:
            filepath = self.output_dir / f"{name}.parquet"
            if filepath.exists():
                # Get file size
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                # Get row count
                df = pd.read_parquet(filepath)
                row_count = len(df)
            else:
                size_mb = 0
                row_count = 0

            # Add buffered rows
            row_count += self._buffered_rows(name)

            summary_data[name] = {
                "enabled": self.configs[name].enabled,
                "interval": self.configs[name].interval,
                "rows": row_count,
                "size_mb": size_mb,
                "next_collection": self.configs[name]._next_collection,
            }

        return summary_data


def _write_buffer(buffer: list, filepath: pathlib.Path) -> None:
    """Append the buffered snapshots to a Parquet file and empty the buffer."""
    if not buffer:
        return
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    df = _to_frame(buffer, list(buffer[0][1].columns))
    if filepath.exists():
        df = pd.concat([pd.read_parquet(filepath), df], ignore_index=True)
    # On one thread: at exit, Python has already stopped its thread pools
    table = pa.Table.from_pandas(df, preserve_index=False, nthreads=1)
    pq.write_table(table, filepath, compression="snappy")
    buffer.clear()


def _write_buffers(buffers: dict[str, list], output_dir: pathlib.Path) -> None:
    """Write all buffers of a ParquetDataRecorder that is collected or at exit."""
    for name, buffer in buffers.items():
        with contextlib.suppress(OSError):  # the output directory may be gone by now
            _write_buffer(buffer, output_dir / f"{name}.parquet")


class SQLDataRecorder(BaseDataRecorder):
    """Store collected data in SQLite database."""

    def __init__(
        self,
        model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
        db_path: str = ":memory:",
    ):
        """Initialize SQL storage backend."""
        self.db_path = db_path
        # __del__ can run in any thread that triggers garbage collection
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.metadata: dict[str, dict] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize SQL table metadata."""
        self.metadata[dataset_name] = {"table_created": False, "columns": []}

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store data snapshot in SQL.

        Raises:
            OverflowError: if a column holds integers above 2**63 - 1, which
                SQLite can't store. Nothing is written in that case.
        """
        for name, column in snapshot.columns.items():
            if (
                column.dtype.kind == "u"
                and len(column)
                and int(column.max()) > _SQLITE_MAX_INT
            ):
                raise OverflowError(
                    f"dataset '{dataset_name}': column '{name}' holds integers "
                    "above 2**63 - 1, which SQLite can't store"
                )
        with self.conn:
            if is_overwrite and self.metadata[dataset_name]["table_created"]:
                self.conn.execute(
                    f'DELETE FROM "{dataset_name}" WHERE time = ?',  # noqa: S608
                    (time,),
                )
            if len(snapshot):
                self._store_frame(dataset_name, snapshot.to_frame(time=time))

    def _store_frame(self, dataset_name: str, frame: pd.DataFrame) -> None:
        """Append rows to the dataset's table, creating the table if needed."""
        metadata = self.metadata[dataset_name]
        if not metadata["table_created"]:
            columns = [column for column in frame.columns if column != "time"]
            # No column types, so SQLite stores each value as it is given: an
            # int stays an int and is not turned into a float.
            col_defs = ", ".join([f'"{col}"' for col in columns])
            self.conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{dataset_name}" (time REAL, {col_defs})'
            )
            metadata["table_created"] = True
            metadata["columns"] = columns

        frame.to_sql(dataset_name, self.conn, if_exists="append", index=False)

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""
        if name not in self.metadata:
            raise KeyError(f"Dataset '{name}' not found")

        if not self.metadata[name]["table_created"]:
            return pd.DataFrame(columns=["time"])

        return pd.read_sql(f'SELECT * FROM "{name}"', self.conn)  # noqa: S608

    def query(self, sql: str) -> pd.DataFrame:
        """Execute custom SQL query."""
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data by dropping tables."""
        if dataset_name is None:
            for name in self.metadata:
                self.conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                self.metadata[name]["table_created"] = False
        else:
            if dataset_name not in self.metadata:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            self.conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
            self.metadata[dataset_name]["table_created"] = False

        self.conn.commit()

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {"datasets": len(self.metadata), "database": self.db_path}

        for name, meta in self.metadata.items():
            if meta["table_created"]:
                cursor = self.conn.execute(f'SELECT COUNT(*) FROM "{name}"')  # noqa: S608
                row_count = cursor.fetchone()[0]
            else:
                row_count = 0

            summary_data[name] = {
                "enabled": self.configs[name].enabled,
                "interval": self.configs[name].interval,
                "rows": row_count,
                "next_collection": self.configs[name]._next_collection,
            }

        return summary_data

    def __del__(self):  # pragma : no cover
        """Close database connection on cleanup."""
        # super().__del__()
        if hasattr(self, "conn"):
            self.conn.close()
