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
import warnings
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mesa.utils import convert_numpy_scalar

from .basedatarecorder import BaseDataRecorder, DatasetConfig

if TYPE_CHECKING:
    from mesa.model import Model


@dataclass
class DatasetStorage:
    """Storage container with sliding window support."""

    blocks: deque = field(default_factory=deque)
    metadata: dict[str, Any] = field(default_factory=dict)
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

        self.storage[dataset_name] = DatasetStorage(
            blocks=deque(maxlen=maxlen), metadata={"initialized": True}
        )

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        data: Any,
        is_overwrite: bool = False,
    ) -> None:
        """Store data snapshot with automatic window management."""
        storage = self.storage[dataset_name]
        config = self.configs[dataset_name]

        old_data = None
        # An empty snapshot stores no block, so the last block may belong to an
        # earlier time.
        if is_overwrite and storage.blocks and storage.blocks[-1][0] == time:
            _, old_data = storage.blocks.pop()
        elif config.window_size and len(storage.blocks) >= config.window_size:
            _, old_data = storage.blocks.popleft()

        added_bytes = 0

        match data:
            case np.ndarray():
                if data.size > 0:
                    ids = None
                    dataset = self.registry.datasets[dataset_name]
                    ids = getattr(dataset, "agent_ids", None)
                    ids_col = ids.reshape(-1, 1)
                    data_to_store = np.hstack([ids_col, data])

                    data_copy = data_to_store.copy()
                    storage.blocks.append((time, data_copy))
                    storage.total_rows += len(data_copy)
                    added_bytes = data_copy.nbytes

                    if "type" not in storage.metadata:
                        storage.metadata["type"] = "numpyagentdataset"
                        storage.metadata["dtype"] = data.dtype
                        dataset = self.registry.datasets[dataset_name]
                        storage.metadata["columns"] = list(dataset._attributes)

            case list():
                if data:
                    storage.blocks.append((time, data))
                    storage.total_rows += len(data)
                    added_bytes = len(data) * 100

                    if "type" not in storage.metadata:
                        storage.metadata["type"] = "agentdataset"
                        storage.metadata["columns"] = list(data[0].keys())

            case dict():
                storage.blocks.append((time, data))
                storage.total_rows += 1
                added_bytes = 100

                if "type" not in storage.metadata:
                    storage.metadata["type"] = "modeldataset"
                    storage.metadata["columns"] = list(data.keys())

            case _:
                storage.blocks.append((time, data))
                storage.total_rows += 1
                added_bytes = 100

                if "type" not in storage.metadata:
                    storage.metadata["type"] = "custom"

        # Update bookkeeping for evicted data
        if old_data is not None:
            match old_data:
                case np.ndarray():
                    storage.total_rows -= len(old_data)
                    storage.estimated_size_bytes -= old_data.nbytes
                case list():
                    storage.total_rows -= len(old_data)
                    storage.estimated_size_bytes -= len(old_data) * 100
                case dict():
                    storage.total_rows -= 1
                    storage.estimated_size_bytes -= 100
                case _:
                    storage.total_rows -= 1
                    storage.estimated_size_bytes -= 100

        storage.estimated_size_bytes += added_bytes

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

        data_type = storage.metadata.get("type", "unknown")

        if not storage.blocks and data_type == "unknown":
            return pd.DataFrame(columns=["time"])

        # Dispatch to appropriate converter
        match data_type:
            case "numpyagentdataset":
                return self._convert_numpyAgentDataSet(storage)
            case "agentdataset":
                return self._convert_agentDataSet(storage)
            case "modeldataset":
                return self._convert_modelDataSet(storage)
            case _:
                # Fallback
                warnings.warn(
                    f"Unknown data type '{data_type}' for '{name}'",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return pd.DataFrame(storage.blocks)

    def _convert_numpyAgentDataSet(self, storage: DatasetStorage) -> pd.DataFrame:
        """Convert numpy array blocks to DataFrame."""
        columns = storage.metadata.get("columns", [])
        if not storage.blocks:
            final_cols = ["agent_id", *columns, "time"]
            return pd.DataFrame(columns=final_cols)

        arrays = []
        times = []
        for time, array in storage.blocks:
            arrays.append(array)
            times.extend([time] * len(array))

        combined_array = np.vstack(arrays)
        df_cols = ["agent_id", *columns]
        df = pd.DataFrame(combined_array, columns=df_cols)
        df["agent_id"] = df["agent_id"].astype(int)
        df["time"] = times
        return df

    def _convert_agentDataSet(self, storage: DatasetStorage) -> pd.DataFrame:
        """Convert list-of-dicts blocks to DataFrame."""
        rows = []
        for time, block in storage.blocks:
            for row in block:
                rows.append({**row, "time": time})

        if not rows:
            return pd.DataFrame(columns=[*storage.metadata.get("columns", []), "time"])

        return pd.DataFrame(rows)

    def _convert_modelDataSet(self, storage: DatasetStorage) -> pd.DataFrame:
        """Convert model dict blocks to DataFrame."""
        if not storage.blocks:
            columns = storage.metadata.get("columns", [])
            return pd.DataFrame(columns=[*columns, "time"])

        rows = [{**data, "time": time} for time, data in storage.blocks]
        return pd.DataFrame(rows)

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
        data: Any,
        is_overwrite: bool = False,
    ) -> None:
        """Store snapshot as dict."""
        # handle overwrite
        if is_overwrite and self.data[dataset_name]:
            self.data[dataset_name].pop()

        match data:
            case dict():
                self.data[dataset_name].append({"time": time, "data": data})
            case list():
                self.data[dataset_name].append({"time": time, "data": data})
            case np.ndarray():
                snapshot = data.tolist()
                dataset = self.registry.datasets[dataset_name]
                # A numpy agent dataset holds bare values. Name them and say
                # whose they are, or the rows cannot be told apart later.
                if hasattr(dataset, "agent_ids"):
                    snapshot = [
                        {"agent_id": agent_id, **dict(zip(dataset._attributes, row))}
                        for agent_id, row in zip(dataset.agent_ids.tolist(), snapshot)
                    ]
                self.data[dataset_name].append({"time": time, "data": snapshot})
            case _:
                self.data[dataset_name].append({"time": time, "data": data})

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored JSON-like data to DataFrame."""
        if name not in self.data:
            raise KeyError(f"Dataset '{name}' not found")

        records = []
        for snapshot in self.data[name]:
            time = snapshot["time"]
            data = snapshot["data"]
            if isinstance(data, list) and not data:
                continue  # a snapshot taken without agents has no rows
            if isinstance(data, list) and isinstance(data[0], dict):
                for row in data:
                    records.append({**row, "time": time})
            elif isinstance(data, dict):
                records.append({**data, "time": time})
            else:
                # Handle scalar or simple list
                records.append({"time": time, "value": data})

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

        # Buffers for batching writes
        self.buffers: dict[str, list] = {}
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
        data: Any,
        is_overwrite: bool = False,
    ) -> None:
        """Buffer data and write to Parquet when buffer is full."""
        buffer = self.buffers[dataset_name]

        # handle overwrite
        if is_overwrite:
            removed_from_buffer = False
            while buffer and buffer[-1]["time"] == time:
                buffer.pop()
                removed_from_buffer = True

            # If the buffer was empty (flushed), we must remove it from the physical file
            filepath = self.output_dir / f"{dataset_name}.parquet"
            if not removed_from_buffer and filepath.exists():
                df = pd.read_parquet(filepath)
                df = df[df["time"] != time]  # Drop the overwritten rows
                df.to_parquet(filepath, index=False, compression="snappy")

        match data:
            case np.ndarray() if data.size > 0:
                dataset = self.registry.datasets[dataset_name]
                columns = list(dataset._attributes)
                ids = dataset.agent_ids

                data_to_store = data
                ids_col = ids.reshape(-1, 1)
                data_to_store = np.hstack([ids_col, data])
                columns = ["agent_id", *columns]

                df = pd.DataFrame(data_to_store, columns=columns)
                df["agent_id"] = df["agent_id"].astype(int)
                df["time"] = time
                buffer.extend(df.to_dict("records"))

            case list() if data:
                buffer.extend([{**row, "time": time} for row in data])

            case dict():
                buffer.append({**data, "time": time})

        # Flush to disk if buffer is full
        if len(buffer) >= self.buffer_size:
            self._flush_buffer(dataset_name)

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
            row_count += len(self.buffers[name])

            summary_data[name] = {
                "enabled": self.configs[name].enabled,
                "interval": self.configs[name].interval,
                "rows": row_count,
                "size_mb": size_mb,
                "next_collection": self.configs[name]._next_collection,
            }

        return summary_data


def _write_buffer(buffer: list, filepath: pathlib.Path) -> None:
    """Append the buffered rows to a Parquet file and empty the buffer."""
    if not buffer:
        return
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    df = pd.DataFrame(buffer)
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
        self.metadata[dataset_name] = {
            "table_created": False,
            "columns": [],
            "bool_columns": set(),
        }

    @staticmethod
    def _detect_bool_columns(df: pd.DataFrame) -> set[str]:
        """Return column names in ``df`` containing boolean data."""
        bool_cols: set[str] = set()
        for col in df.columns:
            if col in ("time", "agent_id"):
                continue
            series = df[col]
            if pd.api.types.is_bool_dtype(series):
                bool_cols.add(col)
            elif series.dtype == object:
                saw_bool = False
                all_bool_or_null = True
                for val in series:
                    if isinstance(val, (bool, np.bool_)):
                        saw_bool = True
                    elif val is not None and not (
                        isinstance(val, float) and np.isnan(val)
                    ):
                        all_bool_or_null = False
                        break
                if saw_bool and all_bool_or_null:
                    bool_cols.add(col)
        return bool_cols

    def _ensure_table(
        self, dataset_name: str, columns: list[str], bool_cols: set[str]
    ) -> None:
        """Create the SQLite table on first write and record boolean columns."""
        meta = self.metadata[dataset_name]
        meta["bool_columns"].update(bool_cols)
        if not meta["table_created"]:
            col_defs = ", ".join(
                f'"{col}" BOOLEAN' if col in meta["bool_columns"] else f'"{col}"'
                for col in columns
            )
            self.conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{dataset_name}" (time REAL, {col_defs})'
            )
            meta["table_created"] = True
            meta["columns"] = columns

    def _get_bool_columns(self, dataset_name: str) -> set[str]:
        """Return known boolean columns from metadata and SQLite schema."""
        bool_cols = set(self.metadata[dataset_name].get("bool_columns", ()))
        cursor = self.conn.execute(f'PRAGMA table_info("{dataset_name}")')
        for row in cursor.fetchall():
            if isinstance(row[2], str) and row[2].upper() == "BOOLEAN":
                bool_cols.add(row[1])
        return bool_cols

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        data: Any,
        is_overwrite: bool = False,
    ) -> None:
        """Store data snapshot in SQL."""
        with self.conn:
            if is_overwrite and self.metadata[dataset_name]["table_created"]:
                self.conn.execute(
                    f'DELETE FROM "{dataset_name}" WHERE time = ?',  # noqa: S608
                    (time,),
                )

            match data:
                case np.ndarray() if data.size > 0:
                    self._store_numpy_data(dataset_name, time, data)
                case list() if data:
                    self._store_list_data(dataset_name, time, data)
                case dict():
                    self._store_dict_data(dataset_name, time, data)

    def _store_numpy_data(self, dataset_name: str, time: int | float, data: np.ndarray):
        """Store numpy array as SQL records."""
        dataset = self.registry.datasets[dataset_name]
        attr_columns = [col for col in dataset._attributes if col != "time"]
        bool_cols = set(attr_columns) if np.issubdtype(data.dtype, np.bool_) else set()
        columns = list(attr_columns)

        # Check for IDs
        if dataset is not None:
            ids = dataset.agent_ids
            ids_col = ids.reshape(-1, 1)
            data = np.hstack([ids_col, data])
            columns = ["agent_id", *columns]

        df = pd.DataFrame(data, columns=columns)
        df["agent_id"] = df["agent_id"].astype(int)
        df["time"] = time
        self._ensure_table(dataset_name, columns, bool_cols)
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)

    def _store_list_data(self, dataset_name: str, time: int | float, data: list[dict]):
        """Store list of dicts as SQL records."""
        rows = [{**row, "time": time} for row in data]
        df = pd.DataFrame(rows)
        bool_cols = self._detect_bool_columns(df)
        columns = [k for k in data[0] if k != "time"]
        self._ensure_table(dataset_name, columns, bool_cols)
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)

    def _store_dict_data(self, dataset_name: str, time: int | float, data: dict):
        """Store single dict as SQL record."""
        row = {**data, "time": time}
        df = pd.DataFrame([row])
        bool_cols = self._detect_bool_columns(df)
        columns = [k for k in data if k != "time"]
        self._ensure_table(dataset_name, columns, bool_cols)
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""
        if name not in self.metadata:
            raise KeyError(f"Dataset '{name}' not found")

        if not self.metadata[name]["table_created"]:
            return pd.DataFrame(columns=["time"])

        df = pd.read_sql(f'SELECT * FROM "{name}"', self.conn)  # noqa: S608
        for col in self._get_bool_columns(name):
            if col in df.columns:
                if df[col].isna().any():
                    df[col] = df[col].astype("boolean")
                else:
                    df[col] = df[col].astype(bool)
        return df

    def query(self, sql: str) -> pd.DataFrame:
        """Execute custom SQL query."""
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data by dropping tables."""
        if dataset_name is None:
            for name in self.metadata:
                self.conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                self.metadata[name]["table_created"] = False
                self.metadata[name]["bool_columns"].clear()
        else:
            if dataset_name not in self.metadata:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            self.conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
            self.metadata[dataset_name]["table_created"] = False
            self.metadata[dataset_name]["bool_columns"].clear()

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
