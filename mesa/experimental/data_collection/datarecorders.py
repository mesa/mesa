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
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from mesa.utils import convert_numpy_scalar

from .basedatarecorder import BaseDataRecorder, DatasetConfig

if TYPE_CHECKING:
    from mesa.model import Model

IfExists = Literal["replace", "fail"]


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
    """Store data as JSON files.

    JSON files are written only when :meth:`save_to_json` is called. Saving
    overwrites the files for the configured datasets; constructing or collecting
    with a recorder does not change existing files.
    """

    def __init__(
        self,
        model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
        output_dir=".",
        if_exists: IfExists = "replace",
    ):
        """Initialize JSON Recorder."""
        self.if_exists = _check_if_exists(if_exists)
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, deque] = {}
        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize an empty deque, bounded by the dataset's window_size."""
        filepath = self.output_dir / f"{dataset_name}.json"
        if self.if_exists == "fail" and filepath.exists():
            raise ValueError(f"Dataset file already exists: {filepath}")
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
        """Save all data to JSON files, replacing existing files."""
        for name, snapshots in self.data.items():
            filepath = self.output_dir / f"{name}.json"
            # Encode first, so a value that cannot be encoded fails before the
            # existing file is opened and truncated.
            text = json.dumps(list(snapshots), indent=2, cls=NumpyJSONEncoder)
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
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
        output_dir: str = ".",
        if_exists: IfExists = "replace",
    ):
        """Initialize Parquet storage backend."""
        self.if_exists = _check_if_exists(if_exists)
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Buffers for batching writes
        self.buffers: dict[str, list] = {}
        self._has_written: dict[str, bool] = {}
        self.buffer_size = 1000  # Write every N rows
        # Write what is still buffered when the recorder is collected or Python exits.
        # Import what that write needs now: at exit, pyarrow.pandas_compat can't be
        # imported if it still has to import concurrent.futures.thread, which
        # registers an atexit handler
        import pyarrow.pandas_compat  # noqa: PLC0415
        import pyarrow.parquet  # noqa: F401, PLC0415

        weakref.finalize(
            self, _write_buffers, self.buffers, self.output_dir, self._has_written
        )

        super().__init__(model, config)

    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize buffer for dataset."""
        self.buffers[dataset_name] = []
        self._has_written[dataset_name] = False
        filepath = self.output_dir / f"{dataset_name}.parquet"
        if self.if_exists == "fail" and filepath.exists():
            raise ValueError(f"Dataset file already exists: {filepath}")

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
            if (
                self._has_written[dataset_name]
                and not removed_from_buffer
                and filepath.exists()
            ):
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
        buffer = self.buffers[dataset_name]
        if not buffer:
            return

        _write_buffer(
            buffer,
            self.output_dir / f"{dataset_name}.parquet",
            append=self._has_written[dataset_name],
        )
        self._has_written[dataset_name] = True

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Read data from Parquet file."""
        if name not in self.buffers:
            raise KeyError(f"Dataset '{name}' not found")

        # Flush any remaining buffered data first
        self._flush_buffer(name)

        filepath = self.output_dir / f"{name}.parquet"
        if not self._has_written[name]:
            return pd.DataFrame(columns=["time"])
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
                self._has_written[name] = False
        else:
            if dataset_name not in self.buffers:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            filepath = self.output_dir / f"{dataset_name}.parquet"
            if filepath.exists():  # pragma: no cover
                filepath.unlink()
            self.buffers[dataset_name].clear()
            self._has_written[dataset_name] = False

    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""
        summary_data = {
            "datasets": len(self.buffers),
            "output_dir": str(self.output_dir),
        }

        for name in self.buffers:
            if not self._has_written[name]:
                summary_data[name] = {
                    "enabled": self.configs[name].enabled,
                    "interval": self.configs[name].interval,
                    "rows": len(self.buffers[name]),
                    "size_mb": 0,
                    "next_collection": self.configs[name]._next_collection,
                }
                continue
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


def _write_buffer(buffer: list, filepath: pathlib.Path, append: bool = True) -> None:
    """Write buffered rows to Parquet and empty the buffer.

    When ``append`` is false, an existing file is replaced by this buffer.
    """
    if not buffer:
        return
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    df = pd.DataFrame(buffer)
    if append and filepath.exists():
        df = pd.concat([pd.read_parquet(filepath), df], ignore_index=True)
    # On one thread: at exit, Python has already stopped its thread pools
    table = pa.Table.from_pandas(df, preserve_index=False, nthreads=1)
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


class SQLDataRecorder(BaseDataRecorder):
    """Store collected data in SQLite database.

    For each configured dataset, an existing table is replaced in the same
    transaction as the first non-empty snapshot written by this recorder.
    Constructing a recorder or collecting an empty snapshot leaves the table
    untouched; later snapshots append as usual.
    """

    def __init__(
        self,
        model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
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
        self.metadata[dataset_name] = {
            "table_created": False,
            "columns": [],
            "has_written": False,
        }
        if self.if_exists == "fail":
            exists = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (dataset_name,),
            ).fetchone()
            if exists:
                raise ValueError(f"Dataset table already exists: {dataset_name}")

    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        data: Any,
        is_overwrite: bool = False,
    ) -> None:
        """Store data, replacing prior table contents on the first actual write."""
        match data:
            case np.ndarray():
                has_data = data.size > 0
            case list() | dict():
                has_data = bool(data)
            case _:
                has_data = False
        metadata = self.metadata[dataset_name]
        if not has_data:
            if is_overwrite and metadata["has_written"] and metadata["table_created"]:
                with self.conn:
                    self.conn.execute(
                        f'DELETE FROM "{dataset_name}" WHERE time = ?',  # noqa: S608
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
                        self.conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
                    metadata["table_created"] = False
                    metadata["columns"] = []
                elif is_overwrite and metadata["table_created"]:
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
        except Exception:
            metadata.update(previous_metadata)
            raise
        else:
            metadata["has_written"] = True

    def _store_numpy_data(self, dataset_name: str, time: int | float, data: np.ndarray):
        """Store numpy array as SQL records."""
        dataset = self.registry.datasets[dataset_name]
        columns = [col for col in dataset._attributes if col != "time"]

        # Check for IDs
        if dataset is not None:
            ids = dataset.agent_ids
            ids_col = ids.reshape(-1, 1)
            data = np.hstack([ids_col, data])
            columns = ["agent_id", *columns]

        if not self.metadata[dataset_name]["table_created"]:
            col_defs = ", ".join([f'"{col}"' for col in columns])
            self.conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{dataset_name}" (time REAL, {col_defs})'
            )
            self.metadata[dataset_name]["table_created"] = True
            self.metadata[dataset_name]["columns"] = columns

        df = pd.DataFrame(data, columns=columns)
        df["agent_id"] = df["agent_id"].astype(int)
        df["time"] = time
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)
        self._remember_dtypes(dataset_name, df)

    def _store_list_data(self, dataset_name: str, time: int | float, data: list[dict]):
        """Store list of dicts as SQL records."""
        if not self.metadata[dataset_name]["table_created"]:
            columns = [k for k in data[0] if k != "time"]
            col_defs = ", ".join([f'"{col}"' for col in columns])
            self.conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{dataset_name}" (time REAL, {col_defs})'
            )
            self.metadata[dataset_name]["table_created"] = True
            self.metadata[dataset_name]["columns"] = columns

        rows = [{**row, "time": time} for row in data]
        df = pd.DataFrame(rows)
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)
        self._remember_dtypes(dataset_name, df)

    def _store_dict_data(self, dataset_name: str, time: int | float, data: dict):
        """Store single dict as SQL record."""
        if not self.metadata[dataset_name]["table_created"]:
            columns = [k for k in data if k != "time"]
            col_defs = ", ".join([f'"{col}"' for col in columns])
            self.conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{dataset_name}" (time REAL, {col_defs})'
            )
            self.metadata[dataset_name]["table_created"] = True
            self.metadata[dataset_name]["columns"] = columns

        row = {**data, "time": time}
        df = pd.DataFrame([row])
        df.to_sql(dataset_name, self.conn, if_exists="append", index=False)
        self._remember_dtypes(dataset_name, df)

    def _remember_dtypes(self, dataset_name: str, df: pd.DataFrame) -> None:
        """Remember column types that SQLite cannot store.

        SQLite has no boolean type, so a bool column is written as INTEGER and
        comes back from pandas.read_sql as int64. Recording the types here lets
        get_table_dataframe return what the other recorders return.
        """
        dtypes = self.metadata[dataset_name].setdefault("dtypes", {})
        for column, dtype in df.dtypes.items():
            if pd.api.types.is_bool_dtype(dtype):
                dtypes[column] = "bool"

    def _restore_dtypes(self, dataset_name: str, df: pd.DataFrame) -> pd.DataFrame:
        """Cast columns back to the types recorded when they were written."""
        dtypes = self.metadata[dataset_name].get("dtypes", {})
        for column, dtype in dtypes.items():
            if dtype != "bool" or column not in df.columns:
                continue
            if df[column].isna().any():
                # Keep missing values missing rather than folding them to True.
                df[column] = df[column].map({1: True, 0: False})
            else:
                df[column] = df[column].astype(bool)
        return df

    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""
        if name not in self.metadata:
            raise KeyError(f"Dataset '{name}' not found")

        if not self.metadata[name]["table_created"]:
            return pd.DataFrame(columns=["time"])

        df = pd.read_sql(f'SELECT * FROM "{name}"', self.conn)  # noqa: S608
        return self._restore_dtypes(name, df)

    def query(self, sql: str) -> pd.DataFrame:
        """Execute custom SQL query."""
        return pd.read_sql(sql, self.conn)

    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data by dropping tables."""
        if dataset_name is None:
            for name in self.metadata:
                self.conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                self.metadata[name]["table_created"] = False
                self.metadata[name]["columns"] = []
                self.metadata[name]["has_written"] = False
        else:
            if dataset_name not in self.metadata:
                raise KeyError(f"Dataset '{dataset_name}' not found")

            self.conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
            self.metadata[dataset_name]["table_created"] = False
            self.metadata[dataset_name]["columns"] = []
            self.metadata[dataset_name]["has_written"] = False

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
