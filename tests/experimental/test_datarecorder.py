"""Tests for DataRecorders."""

import gc
import json
import os
import pickle
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mesa.agent import Agent
from mesa.experimental.data_collection import (
    BaseDataSet,
    DataRecorder,
    DataRegistry,
    JSONDataRecorder,
    ParquetDataRecorder,
    RecordingPolicy,
    SQLDataRecorder,
    TableDataSet,
    datarecorders,
)
from mesa.model import Model


class MockAgent(Agent):
    """A simple agent for testing."""

    def __init__(self, model, value):
        """Initialize the agent."""
        super().__init__(model)
        self.value = value
        self.other_value = value * 2


class MockModel(Model):
    """A simple model for testing."""

    def __init__(self, n=10):
        """Initialize the model."""
        super().__init__()
        self.n = n
        self.model_val = 0

        self.data_registry.track_model(self, "model_data", fields=["model_val"])

        self.data_registry.track_agents_numpy(
            MockAgent, "numpy_data", fields=["value", "other_value"], n=n, dtype=float
        )
        agents = MockAgent.create_agents(self, n, list(range(n)))

        self.data_registry.track_agents(agents, "agent_data", fields=["value"])


def make_snapshot(time, **columns):
    """Return a snapshot at the given time with the given columns."""
    n_rows = len(next(iter(columns.values()))) if columns else 0
    return pa.RecordBatch.from_pydict({"time": [float(time)] * n_rows, **columns})


class CustomDataType:
    """Custom data type for testing fallback case."""

    def __init__(self, data):
        """Init."""
        self.data = data


def test_recorder_window_size_validation():
    """window_size must be positive or None."""
    model = MockModel(n=2)
    assert DataRecorder(model, window_size=100).window_size == 100
    assert DataRecorder(model, window_size=None).window_size is None

    for bad in (0, -10):
        with pytest.raises(ValueError, match="window_size"):
            DataRecorder(model, window_size=bad)


def test_base_recorder_no_registry():
    """Test that BaseDataRecorder raises error without DataRegistry."""
    model = Model()
    delattr(model, "data_registry")

    with pytest.raises(AttributeError):
        DataRecorder(model)


def test_base_recorder_config_dict_vs_dataclass():
    """Test that config can be passed as dict or RecordingPolicy."""
    model = MockModel(n=5)

    # Test with dict
    config1 = {"model_data": {"interval": 2, "start_time": 5}}
    recorder1 = DataRecorder(model, config=config1)
    assert recorder1.policies["model_data"].interval == 2
    assert recorder1.policies["model_data"].start_time == 5

    # Test with RecordingPolicy object
    config2 = {"model_data": RecordingPolicy(interval=3, start_time=10)}
    recorder2 = DataRecorder(model, config=config2)
    assert recorder2.policies["model_data"].interval == 3
    assert recorder2.policies["model_data"].start_time == 10


def test_base_recorder_enable_disable_dataset():
    """Test enabling and disabling datasets."""
    model = MockModel(n=5)
    recorder = DataRecorder(model, {"model_data": RecordingPolicy()})

    # Disable a dataset
    recorder.disable_dataset("model_data")
    assert not recorder._recordings["model_data"].enabled

    # Enable it again
    recorder.enable_dataset("model_data")
    assert recorder._recordings["model_data"].enabled

    # Test with nonexistent dataset
    with pytest.raises(KeyError):
        recorder.enable_dataset("nonexistent")

    with pytest.raises(KeyError):
        recorder.disable_dataset("nonexistent")


def test_base_recorder_manual_collect():
    """Test manual collection via collect() method."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, {"model_data": RecordingPolicy(), "agent_data": RecordingPolicy()}
    )
    recorder.clear()

    # Manually trigger collection
    recorder.collect()

    # Should have collected data
    assert len(recorder.storage["model_data"].blocks) > 0
    assert len(recorder.storage["agent_data"].blocks) > 0


def test_base_recorder_manual_collect_same_time_overwrites():
    """A second collect() at the same model.time replaces, not duplicates.

    collect()'s own docstring recommends calling it manually "for manual
    mode or testing", and the observable-driven path already treats a
    second collection at the same time as an overwrite (see
    _on_time_advancing). Manual collect() must do the same, or every repeated
    manual call silently appends a duplicate row for that time.
    """
    model = MockModel(n=5)
    recorder = DataRecorder(model, config={"agent_data": RecordingPolicy()})
    recorder.clear()

    recorder.collect()
    recorder.collect()
    recorder.collect()

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 1

    df = recorder.get_table_dataframe("agent_data")
    assert (df["time"] == model.time).sum() == 5  # 5 agents, one snapshot


def test_base_recorder_manual_collect_distinct_times_append():
    """collect() calls at genuinely different times still each append."""
    model = MockModel(n=5)
    recorder = DataRecorder(model, config={"agent_data": RecordingPolicy()})
    recorder.clear()

    recorder.collect()
    model.step()
    recorder.collect()
    model.step()
    recorder.collect()

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 3


def test_manual_collect_before_start_time_keeps_the_schedule():
    """collect() before start_time records once and leaves the schedule at start_time."""
    model = Model(rng=3)
    model.value = 4
    model.data_registry.track_model(model, "state", fields=["value"])
    recorder = DataRecorder(
        model, {"state": RecordingPolicy(start_time=10, interval=5)}
    )

    recorder.collect()
    model.run_for(12)

    assert recorder.get_table_dataframe("state")["time"].tolist() == [0.0, 10.0]


def test_base_recorder_get_all_dataframes():
    """Test get_all_dataframes method."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
    )

    model.step()

    dfs = recorder.get_all_dataframes()

    assert "model_data" in dfs
    assert "agent_data" in dfs
    assert "numpy_data" in dfs
    assert isinstance(dfs["model_data"], pd.DataFrame)
    assert isinstance(dfs["agent_data"], pd.DataFrame)
    assert isinstance(dfs["numpy_data"], pd.DataFrame)


class LayerDataSet(BaseDataSet):
    """A dataset outside Mesa that records a grid layer with one row per cell."""

    def __init__(self, name, values):
        """Init."""
        super().__init__(name, fields=["x", "y", "value"])
        self.values = values

    def _collect_columns(self):
        x, y = np.indices(self.values.shape)
        return {"x": x.ravel(), "y": y.ravel(), "value": self.values.ravel()}


class GrowingLayer(Model):
    """A model that changes its layer in place at every step."""

    def __init__(self):
        """Init."""
        super().__init__()
        self.layer = np.arange(9.0).reshape(3, 3)

    def step(self):
        """Grow every cell."""
        self.layer += 10


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_custom_dataset_is_recorded_by_every_recorder(tmp_path, recorder_class):
    """A dataset defined outside Mesa only needs to build its columns.

    The layer changes in place, so this also checks that a snapshot doesn't
    share memory with the array it was built from.
    """
    model = GrowingLayer()
    layer = LayerDataSet("layer", model.layer)
    model.data_registry.add_dataset(layer)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONDataRecorder, ParquetDataRecorder)
        else {}
    )
    recorder = recorder_class(model, {"layer": RecordingPolicy()}, **kwargs)
    model.run_for(2)
    model.stop()

    df = recorder.get_table_dataframe("layer")
    assert list(df.columns) == ["time", "x", "y", "value"]
    assert len(df) == 27
    assert df["value"].tolist() == [
        value + 10 * step for step in range(3) for value in np.arange(9.0)
    ]


def test_dataset_without_collect_columns_fails_when_created():
    """A subclass that doesn't build its columns can't be created."""

    class Incomplete(BaseDataSet):
        pass

    with pytest.raises(TypeError, match="abstract"):
        Incomplete("incomplete", fields="value")


def test_recorder_refuses_a_dataset_without_take_snapshot():
    """An object that can't give a snapshot is refused when it is recorded."""
    model = Model()
    dataset = CustomDataType("test")
    dataset.name = "custom"
    model.data_registry.add_dataset(dataset)
    with pytest.raises(TypeError, match="take_snapshot"):
        DataRecorder(model, {"custom": RecordingPolicy()})


def test_data_recorder_empty_numpy_array():
    """Test storing empty numpy array."""
    model = MockModel(n=0)  # No agents
    recorder = DataRecorder(model, {"numpy_data": RecordingPolicy()})
    recorder.clear()

    # Try to collect with empty array
    model.step()

    # Should handle gracefully
    df = recorder.get_table_dataframe("numpy_data")
    assert len(df) == 0


def test_data_recorder_empty_list():
    """Test storing empty list (no agents)."""
    model = Model()
    model.data_registry = DataRegistry()
    recorder = DataRecorder(model)
    recorder.clear()

    # Track agents but with no agents
    model.data_registry.track_agents(
        model.agents, "empty_agents", fields=["value"]
    ).record(recorder)

    model.step()

    df = recorder.get_table_dataframe("empty_agents")
    assert len(df) == 0


def test_data_recorder_window_eviction_numpy():
    """Test window eviction bookkeeping for numpy arrays."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, config={"numpy_data": RecordingPolicy()}, window_size=2
    )
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["numpy_data"]
    assert len(storage.blocks) == 2


def test_data_recorder_window_eviction_list():
    """Test window eviction bookkeeping for list data."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, config={"agent_data": RecordingPolicy()}, window_size=2
    )
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 2


def test_data_recorder_window_eviction_dict():
    """Test window eviction bookkeeping for dict data."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, config={"model_data": RecordingPolicy()}, window_size=2
    )
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["model_data"]

    assert len(storage.blocks) == 2

    df = recorder.get_table_dataframe("model_data")
    assert len(df) == 2
    assert "model_val" in df.columns
    assert "time" in df.columns

    first_block = storage.blocks[0]
    assert isinstance(first_block, tuple)
    assert len(first_block) == 2

    _time, snapshot = first_block
    assert snapshot.schema.names == ["time", "model_val"]


def test_data_recorder_clear_nonexistent_dataset():
    """Test clearing nonexistent dataset raises KeyError."""
    model = MockModel(n=5)
    recorder = DataRecorder(model)

    with pytest.raises(KeyError):
        recorder.clear("nonexistent")


def test_data_recorder_clear_single_dataset():
    """Test clearing specific dataset."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, {"model_data": RecordingPolicy(), "agent_data": RecordingPolicy()}
    )

    model.step()

    # Clear only model_data
    recorder.clear("model_data")

    assert len(recorder.storage["model_data"].blocks) == 0
    assert recorder.storage["model_data"].total_rows == 0
    assert recorder.storage["model_data"].estimated_size_bytes == 0

    # Other datasets should still have data
    assert len(recorder.storage["agent_data"].blocks) > 0


def test_data_recorder_clear_all_datasets():
    """Test clearing all datasets."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
    )

    model.step()

    # Clear all
    recorder.clear()

    for name in recorder.storage:
        assert len(recorder.storage[name].blocks) == 0
        assert recorder.storage[name].total_rows == 0
        assert recorder.storage[name].estimated_size_bytes == 0


def test_data_recorder_get_table_dataframe_nonexistent():
    """Test get_table_dataframe with nonexistent dataset."""
    model = MockModel(n=5)
    recorder = DataRecorder(model)

    with pytest.raises(KeyError):
        recorder.get_table_dataframe("nonexistent")


def test_data_recorder_get_table_dataframe_empty():
    """Test get_table_dataframe returns empty DataFrame with correct columns."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
        },
    )
    recorder.collect()
    recorder.clear()

    df = recorder.get_table_dataframe("model_data")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "model_val" in df.columns
    assert "time" in df.columns


def test_json_recorder_numpy_types():
    """Test JSONDataRecorder handles numpy types in custom encoder."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )

        model.step()
        df = recorder.get_table_dataframe("numpy_data")
        assert not df.empty

        recorder.save_to_json()

        # Verify JSON files exist and are valid
        with open(Path(temp_dir) / "numpy_data.json") as f:
            data = json.load(f)
            assert isinstance(data, list)


def test_json_recorder_replaces_existing_file_on_first_save(tmp_path):
    """Creating a JSON recorder preserves files until save, which replaces them."""
    filepath = tmp_path / "model_data.json"
    filepath.write_text('[{"time": 0, "data": {"model_val": 10}}]')

    recorder = JSONDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, output_dir=tmp_path
    )
    assert json.loads(filepath.read_text())[0]["data"]["model_val"] == 10

    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[20]))
    recorder.save_to_json()

    saved = json.loads(filepath.read_text())
    assert saved == [{"time": 1, "data": [{"model_val": 20}]}]


@pytest.mark.parametrize("recorder_class", [JSONDataRecorder, ParquetDataRecorder])
def test_file_recorders_reject_existing_output(tmp_path, recorder_class):
    """File recorders can reject an existing dataset at construction time."""
    pytest.importorskip("pyarrow") if recorder_class is ParquetDataRecorder else None
    suffix = "json" if recorder_class is JSONDataRecorder else "parquet"
    (tmp_path / f"model_data.{suffix}").touch()

    with pytest.raises(ValueError, match="already exists"):
        recorder_class(
            MockModel(n=1),
            {"model_data": RecordingPolicy()},
            output_dir=tmp_path,
            if_exists="fail",
        )


@pytest.mark.parametrize(
    ("recorder_class", "suffix", "storage_attributes"),
    [
        (JSONDataRecorder, "json", ("data",)),
        (
            ParquetDataRecorder,
            "parquet",
            ("buffers", "_buffered_rows", "_has_written"),
        ),
        (SQLDataRecorder, "sqlite", ("metadata",)),
    ],
)
def test_failed_add_dataset_preserves_existing_output(
    tmp_path, recorder_class, suffix, storage_attributes
):
    """A storage collision leaves a live recorder unchanged."""
    model = MockModel(n=1)
    model.model_val = 10
    dataset = model.data_registry.datasets["model_data"]
    path = tmp_path / f"model_data.{suffix}"
    storage_options = (
        {"db_path": str(path)}
        if recorder_class is SQLDataRecorder
        else {"output_dir": tmp_path}
    )

    original = recorder_class(
        model, {"model_data": RecordingPolicy()}, **storage_options
    )
    original.collect()
    assert original.get_table_dataframe("model_data")["model_val"].tolist() == [10]
    if recorder_class is JSONDataRecorder:
        original.save_to_json()
    before = path.read_bytes()

    recorder = recorder_class(model, if_exists="fail", **storage_options)
    model.model_val = 99
    for _ in range(2):
        with pytest.raises(ValueError, match="already exists"):
            recorder.add_dataset(dataset)

    recorder.collect()
    assert recorder.get_all_dataframes() == {}
    if recorder_class is JSONDataRecorder:
        recorder.save_to_json()
    assert path.read_bytes() == before
    assert all(not getattr(recorder, attr) for attr in storage_attributes)

    valid_dataset = model.data_registry.track_model(
        model, "other_data", fields=["model_val"]
    )
    recorder.add_dataset(valid_dataset)
    recorder.collect()
    frames = recorder.get_all_dataframes()
    assert set(frames) == {"other_data"}
    assert frames["other_data"]["model_val"].tolist() == [99]
    if recorder_class is SQLDataRecorder:
        assert original.get_table_dataframe("model_data").to_dict("records") == [
            {"time": 0.0, "model_val": 10}
        ]
    else:
        if recorder_class is JSONDataRecorder:
            recorder.save_to_json()
        assert path.read_bytes() == before


@pytest.mark.parametrize(
    "recorder_class", [JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder]
)
def test_recorders_reject_invalid_if_exists(tmp_path, recorder_class):
    """All persistent recorders validate the output policy."""
    kwargs = (
        {"db_path": str(tmp_path / "data.sqlite")}
        if recorder_class is SQLDataRecorder
        else {"output_dir": tmp_path}
    )
    with pytest.raises(ValueError, match="if_exists"):
        recorder_class(
            MockModel(n=1),
            {"model_data": RecordingPolicy()},
            if_exists="append",
            **kwargs,
        )


def test_json_recorder_numpy_dataset_keeps_agent_ids_and_field_names(tmp_path):
    """A numpy dataset is stored as named values per agent, as in the other recorders."""
    model = MockModel(n=3)
    recorder = JSONDataRecorder(
        model, {"numpy_data": RecordingPolicy()}, output_dir=tmp_path
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert list(df.columns) == ["time", "unique_id", "value", "other_value"]
    assert df["unique_id"].tolist() == [1, 2, 3]
    assert df["other_value"].tolist() == [0.0, 2.0, 4.0]

    recorder.save_to_json()
    with open(tmp_path / "numpy_data.json") as f:
        saved = json.load(f)
    assert saved[0]["data"][2] == {"unique_id": 3, "value": 2.0, "other_value": 4.0}


def test_json_recorder_numpy_dataset_ids_stay_aligned_after_removal(tmp_path):
    """Removing an agent swaps the last row in; each id must keep its own values."""
    model = MockModel(n=4)  # agent ids 1-4 hold value 0-3 (other_value is 2 * value)
    recorder = JSONDataRecorder(
        model, {"numpy_data": RecordingPolicy()}, output_dir=tmp_path
    )
    recorder.collect()

    # Removing agent 1 moves agent 4's row into row 0 (swap-with-last).
    next(agent for agent in model.agents if agent.unique_id == 1).remove()

    # Advance to a distinct time so the second collect() below isn't an
    # overwrite of the first. Auto-collection is disabled across the step so
    # it doesn't fire its own snapshot at the old time and clobber "before".
    recorder.disable_dataset("numpy_data")
    model.step()
    recorder.enable_dataset("numpy_data")
    recorder.collect()

    recorder.save_to_json()
    with open(tmp_path / "numpy_data.json") as f:
        before, after = json.load(f)
    assert {row["unique_id"]: row["value"] for row in before["data"]} == {
        1: 0.0,
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    # Row order changed, so this only passes if ids travel with their values.
    assert after["data"][0]["unique_id"] == 4
    assert {row["unique_id"]: row["value"] for row in after["data"]} == {
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    assert all(row["other_value"] == 2 * row["value"] for row in after["data"])


def test_json_recorder_clear():
    """Test JSONDataRecorder clear functionality."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )

        model.step()
        recorder.save_to_json()

        # Clear specific dataset
        recorder.clear("model_data")
        df = recorder.get_table_dataframe("model_data")
        assert df.empty

        # Clear All: the datasets stay registered and are empty, like the other recorders
        recorder.clear()
        assert recorder.get_table_dataframe("agent_data").empty


def test_json_recorder_keeps_recording_after_clear():
    """Recording continues after clear(), instead of raising on the next step."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(
            model, {"model_data": RecordingPolicy()}, output_dir=temp_dir
        )

        model.step()
        recorder.clear()
        model.step()
        model.step()

        assert not recorder.get_table_dataframe("model_data").empty


def test_json_recorder_clear_nonexistent_dataset():
    """Clearing an unknown dataset raises KeyError, like the other recorders."""
    with tempfile.TemporaryDirectory() as temp_dir:
        recorder = JSONDataRecorder(
            MockModel(n=2), {"model_data": RecordingPolicy()}, output_dir=temp_dir
        )

        with pytest.raises(KeyError, match="nonexistent"):
            recorder.clear("nonexistent")


def test_json_recorder_keeps_only_the_last_window_size_snapshots(tmp_path):
    """window_size bounds the snapshots JSONDataRecorder keeps, as in DataRecorder."""
    model = MockModel(n=2)
    config = {"model_data": RecordingPolicy()}
    recorder = JSONDataRecorder(model, config, output_dir=tmp_path, window_size=2)
    memory = DataRecorder(model, config, window_size=2)

    model.run_for(4)
    model.stop()

    assert [time for time, _ in recorder.data["model_data"]] == [3.0, 4.0]
    assert (
        list(recorder.get_table_dataframe("model_data")["time"])
        == list(memory.get_table_dataframe("model_data")["time"])
        == [3.0, 4.0]
    )

    recorder.save_to_json()
    with open(tmp_path / "model_data.json") as f:
        assert [snap["time"] for snap in json.load(f)] == [3.0, 4.0]


def test_json_recorder_summary():
    """Test JSONDataRecorder summary."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(model, output_dir=temp_dir)

        model.step()

        summary = recorder.summary()
        assert "datasets" in summary
        assert "output_dir" in summary


def test_parquet_recorder_buffer_and_flush():
    """Test ParquetDataRecorder buffer and flush mechanisms."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.buffer_size = 100
        recorder.clear("model_data")

        # Add data to buffer without flushing
        model.step()

        # Check buffer has data
        assert len(recorder.buffers["model_data"]) > 0

        # Manually flush
        recorder._flush_buffer("model_data")

        # Buffer should be cleared
        assert len(recorder.buffers["model_data"]) == 0

        # File should exist
        filepath = Path(temp_dir) / "model_data.parquet"
        assert filepath.exists()


def test_parquet_recorder_empty_buffer_flush():
    """Test flushing empty buffer does nothing."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.clear()

        # Flush empty buffer
        recorder._flush_buffer("model_data")

        # Should not create file
        filepath = Path(temp_dir) / "model_data.parquet"
        assert not filepath.exists()


def test_parquet_recorder_append_to_existing():
    """Test appending to existing parquet file."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.buffer_size = 1
        recorder.clear()

        # First write
        model.step()

        # Second write (should append)
        model.step()

        df = recorder.get_table_dataframe("model_data")
        assert len(df) >= 2


@pytest.mark.parametrize("directory", ["plain", "scenario=baseline", "model_val=1"])
def test_parquet_recorder_ignores_partition_keys_in_path(tmp_path, directory):
    """Directory names must not add or override columns on read or rewrite."""
    model = MockModel(n=1)
    output_dir = tmp_path / directory
    recorder = ParquetDataRecorder(model, {"model_data": {}}, output_dir=output_dir)

    model.step()
    recorder.collect()
    recorder.get_table_dataframe("model_data")  # Flush both times to disk.

    model.model_val = 42
    recorder.collect()  # Replace the snapshot at time 1.
    df = recorder.get_table_dataframe("model_data")

    expected = pa.table({"time": [0.0, 1.0], "model_val": [0, 42]})
    assert pq.read_schema(output_dir / "model_data.parquet") == expected.schema
    pd.testing.assert_frame_equal(df, expected.to_pandas())


def test_parquet_recorder_replaces_existing_file_on_first_write(tmp_path):
    """The first write replaces an old file, then later writes append."""
    pytest.importorskip("pyarrow")
    filepath = tmp_path / "model_data.parquet"
    pd.DataFrame([{"time": 0, "model_val": 10}]).to_parquet(filepath)

    recorder = ParquetDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, output_dir=tmp_path
    )
    recorder._flush_buffer("model_data")
    assert pd.read_parquet(filepath)["model_val"].tolist() == [10]

    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[20]))
    recorder._flush_buffer("model_data")
    recorder._store_dataset_snapshot("model_data", 2, make_snapshot(2, model_val=[21]))
    recorder._flush_buffer("model_data")

    assert pd.read_parquet(filepath)["model_val"].tolist() == [20, 21]


def test_parquet_recorder_hides_existing_output_until_first_write(tmp_path):
    """A new Parquet recorder reports no rows before its first write."""
    pytest.importorskip("pyarrow")
    pd.DataFrame([{"time": 0, "model_val": 10}]).to_parquet(
        tmp_path / "model_data.parquet"
    )
    recorder = ParquetDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, output_dir=tmp_path
    )
    assert recorder.get_table_dataframe("model_data").empty
    assert recorder.summary()["model_data"]["rows"] == 0


def test_parquet_recorder_get_nonexistent_dataset():
    """Test getting nonexistent dataset from parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(model, output_dir=temp_dir)

        with pytest.raises(KeyError):
            recorder.get_table_dataframe("nonexistent")


def test_parquet_recorder_get_nonexistent_file():
    """Test getting dataset when file doesn't exist."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.clear()

        # Didn't step, so no data written
        df = recorder.get_table_dataframe("model_data")

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


def test_parquet_recorder_clear_nonexistent():
    """Test clearing nonexistent dataset."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(model, output_dir=temp_dir)

        with pytest.raises(KeyError):
            recorder.clear("nonexistent")


def test_parquet_recorder_summary_with_files():
    """Test summary with existing parquet files."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.buffer_size = 1
        recorder.clear()

        model.step()

        summary = recorder.summary()

        assert "output_dir" in summary
        assert "model_data" in summary
        assert summary["model_data"]["rows"] > 0
        assert "size_mb" in summary["model_data"]


def test_parquet_recorder_summary_no_files():
    """Test summary when no files exist yet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.clear()

        summary = recorder.summary()

        assert summary["model_data"]["size_mb"] == 0
        assert summary["model_data"]["rows"] == 0


def test_parquet_recorder_cleanup_on_delete():
    """Test that deleting the recorder writes its buffers."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.buffer_size = 100
        recorder.clear()

        model.step()

        del recorder

        # File should exist (buffer was flushed)
        filepath = Path(temp_dir) / "model_data.parquet"
        assert filepath.exists()


def test_parquet_recorder_writes_buffers_at_exit(tmp_path):
    """Rows still buffered when a script exits are written to the file."""
    script = textwrap.dedent("""
        import sys

        from mesa import Agent, Model
        from mesa.experimental.data_collection import RecordingPolicy, ParquetDataRecorder

        # Not imported yet, as with older pandas: the write at exit must not need it
        sys.modules.pop("concurrent.futures.thread", None)

        class Walker(Agent):
            value = 1

        model = Model(rng=1)
        Walker.create_agents(model, 3)
        model.data_registry.track_agents(model.agents, "agents", fields=["value"])
        recorder = ParquetDataRecorder(model, {"agents": RecordingPolicy()})
        model.run_for(10)
        model.stop()
    """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

    df = pd.read_parquet(tmp_path / "agents.parquet")
    assert df["time"].tolist() == [t for t in range(11) for _ in range(3)]


class RunModel(Model):
    """A model that records its run number, to tell the rows of two runs apart."""

    def __init__(self, run, output_dir, buffer_size=1000):
        """Initialize the model."""
        super().__init__(rng=1)
        self.run = run
        self.data_registry.track_model(self, "runs", fields=["run"])
        self.recorder = ParquetDataRecorder(self, {"runs": {}}, output_dir=output_dir)
        self.recorder.buffer_size = buffer_size

    def recorded_runs(self):
        """Return the run numbers in the rows this model's recorder returns."""
        return self.recorder.get_table_dataframe("runs")["run"].unique().tolist()


@pytest.mark.parametrize("buffer_size", [1000, 3], ids=["unwritten", "written"])
def test_parquet_recorder_cleanup_keeps_newer_run(tmp_path, buffer_size):
    """Rows written when an old recorder is collected do not end up in a newer run."""
    for run in (1, 2):
        model = RunModel(run, tmp_path, buffer_size)
        model.run_for(5)

    assert model.recorded_runs() == [2]
    gc.collect()  # collects the first model, which still had rows in its buffer

    assert model.recorded_runs() == [2]
    assert len(model.recorder.get_table_dataframe("runs")) == 5
    assert pd.read_parquet(tmp_path / "runs.parquet")["run"].tolist() == [2] * 5


def test_parquet_recorder_cleanup_replaces_older_run(tmp_path):
    """A recorder that is collected still replaces the rows of an older one."""
    first = RunModel(1, tmp_path)
    first.run_for(5)
    assert first.recorded_runs() == [1]

    second = RunModel(2, tmp_path)
    second.run_for(5)
    del second
    gc.collect()

    assert pd.read_parquet(tmp_path / "runs.parquet")["run"].tolist() == [2] * 5
    with pytest.raises(RuntimeError, match="was replaced by another recorder"):
        first.recorded_runs()


def test_parquet_recorder_exit_keeps_newest_run(tmp_path):
    """After a script with several runs in one folder, the file holds the last run."""
    script = textwrap.dedent("""
        from mesa import Model
        from mesa.experimental.data_collection import ParquetDataRecorder

        class Run(Model):
            def __init__(self, run):
                super().__init__(rng=1)
                self.run = run
                self.data_registry.track_model(self, "runs", fields=["run"])
                self.recorder = ParquetDataRecorder(self, {"runs": {}})

        models = []
        for run in (1, 2, 3):
            models.append(Run(run))
            models[-1].run_for(5)
    """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

    assert pd.read_parquet(tmp_path / "runs.parquet")["run"].tolist() == [3] * 5


def test_parquet_recorder_raises_when_file_was_replaced(tmp_path):
    """A recorder whose file another recorder replaced raises, and changes nothing."""
    first = RunModel(1, tmp_path)
    second = RunModel(2, tmp_path)
    first.run_for(3)
    second.run_for(3)
    assert first.recorded_runs() == [1]
    assert second.recorded_runs() == [2]  # replaces the file of the first

    message = "runs.parquet was replaced by another recorder"
    with pytest.raises(RuntimeError, match=message):
        first.recorder.get_table_dataframe("runs")
    with pytest.raises(RuntimeError, match=message):
        first.recorder.summary()
    with pytest.raises(RuntimeError, match=message):
        first.recorder.clear()
    with pytest.raises(RuntimeError, match=message):
        first.run_for(1)

    assert second.recorded_runs() == [2]
    assert len(second.recorder.get_table_dataframe("runs")) == 3

    second.recorder.clear()  # the first recorder stays replaced
    with pytest.raises(RuntimeError, match=message):
        first.recorder.clear()


def test_parquet_recorder_that_starts_writing_last_replaces_the_file(tmp_path):
    """Of two recorders with one file, the one that starts writing last keeps it."""
    first = RunModel(1, tmp_path)
    second = RunModel(2, tmp_path)
    first.run_for(3)
    second.run_for(3)
    assert second.recorded_runs() == [2]
    assert first.recorded_runs() == [1]  # the first write of the older recorder

    with pytest.raises(RuntimeError, match="was replaced by another recorder"):
        second.recorded_runs()
    assert first.recorded_runs() == [1]


def test_parquet_recorder_cleanup_writes_when_newer_file_is_gone(tmp_path):
    """Rows of an older recorder are written when the newer file was removed."""
    first = RunModel(1, tmp_path)
    second = RunModel(2, tmp_path)
    second.run_for(3)
    assert second.recorded_runs() == [2]
    (tmp_path / "runs.parquet").rename(tmp_path / "second.parquet")

    first.run_for(3)
    del first
    gc.collect()

    assert pd.read_parquet(tmp_path / "runs.parquet")["run"].tolist() == [1] * 3


def test_parquet_recorder_continues_after_loading_in_another_process(
    tmp_path, monkeypatch
):
    """A pickled model that is loaded in another process keeps its rows."""
    model = RunModel(1, tmp_path)
    model.run_for(5)
    assert model.recorded_runs() == [1]  # writes the file
    saved = pickle.dumps(model)
    del model
    gc.collect()

    monkeypatch.setattr(datarecorders, "_file_owners", {})  # as in a new process
    loaded = pickle.loads(saved)  # noqa: S301
    loaded.run_for(5)

    assert loaded.recorded_runs() == [1]
    assert len(loaded.recorder.get_table_dataframe("runs")) == 10


def test_parquet_recorders_in_separate_folders_keep_their_rows(tmp_path):
    """Recorders with their own output_dir do not affect each other."""
    models = [RunModel(run, tmp_path / str(run), buffer_size=3) for run in (1, 2)]
    for _ in range(2):
        for model in models:
            model.run_for(5)

    assert [model.recorded_runs() for model in models] == [[1], [2]]
    assert [len(model.recorder.get_table_dataframe("runs")) for model in models] == [
        10,
        10,
    ]


def test_parquet_recorder_dict_data_storage():
    """Test storing dict data (model data) in parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.buffer_size = 1
        recorder.clear()

        model.step()

        # Check dict was stored correctly
        df = recorder.get_table_dataframe("model_data")
        assert "model_val" in df.columns
        assert "time" in df.columns


def test_parquet_recorder_list_data_storage():
    """Test storing list data (agent data) in parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            output_dir=temp_dir,
        )
        recorder.clear()

        model.step()
        recorder.collect()  # force collect after step

        # Check list was stored correctly
        df = recorder.get_table_dataframe("agent_data")
        assert "value" in df.columns
        assert "time" in df.columns
        assert len(df) == 10


def test_sql_recorder_store_empty_numpy():
    """Test SQL recorder with empty numpy array."""
    model = MockModel(n=0)  # No agents
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
        db_path=":memory:",
    )

    model.step()

    # Should handle gracefully
    df = recorder.get_table_dataframe("numpy_data")
    assert len(df) == 0


def test_sql_recorder_store_empty_list():
    """Test SQL recorder with empty list."""
    model = Model()
    model.data_registry = DataRegistry()

    recorder = SQLDataRecorder(model, db_path=":memory:")
    model.data_registry.track_agents(
        model.agents, "empty_agents", fields=["value"]
    ).record(recorder)

    model.step()

    # Should handle gracefully (no table created)
    df = recorder.get_table_dataframe("empty_agents")
    assert len(df) == 0


def test_sql_recorder_dataset_name_with_double_quote():
    """A dataset name containing a double quote is escaped in SQL identifiers."""
    model = Model()
    MockAgent.create_agents(model, 2, [1.0, 2.0])
    for agent in model.agents:
        setattr(agent, 'siz"e', 3)
    model.data_registry.track_agents(model.agents, 'we"ird', fields=["value", 'siz"e'])

    recorder = SQLDataRecorder(model, {'we"ird': RecordingPolicy()}, db_path=":memory:")
    recorder.collect()

    df = recorder.get_table_dataframe('we"ird')
    assert sorted(df["value"].tolist()) == [1.0, 2.0]
    assert df['siz"e'].tolist() == [3, 3]
    assert recorder.summary()['we"ird']["rows"] == 2
    recorder.clear('we"ird')
    assert len(recorder.get_table_dataframe('we"ird')) == 0


def test_sql_recorder_numpy_with_time_column():
    """Test SQL recorder with Numpy data."""
    model = MockModel(n=2)
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
        db_path=":memory:",
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert not df.empty
    assert "time" in df.columns
    assert "unique_id" in df.columns


class TypedAgent(Agent):
    """An agent with an integer, a string and a float attribute."""

    def __init__(self, model):
        """Initialize the agent."""
        super().__init__(model)
        self.age = 31
        self.zip_code = "01123"
        self.income = 1.5


def test_sql_recorder_returns_values_with_the_type_they_were_recorded_with():
    """Integers stay integers, and a string of digits stays a string."""
    model = Model()
    model.households = 7
    model.label = "007"
    TypedAgent(model)
    model.data_registry.track_model(model, "model_data", fields=["households", "label"])
    model.data_registry.track_agents(
        model.agents, "agent_data", fields=["age", "zip_code", "income"]
    )
    recorder = SQLDataRecorder(
        model,
        {"model_data": RecordingPolicy(), "agent_data": RecordingPolicy()},
        db_path=":memory:",
    )

    model.step()

    agent_df = recorder.get_table_dataframe("agent_data")
    assert agent_df["zip_code"].tolist() == ["01123"]
    assert pd.api.types.is_integer_dtype(agent_df["unique_id"])
    assert pd.api.types.is_integer_dtype(agent_df["age"])
    assert pd.api.types.is_float_dtype(agent_df["income"])

    model_df = recorder.get_table_dataframe("model_data")
    assert model_df["label"].tolist() == ["007"]
    assert pd.api.types.is_integer_dtype(model_df["households"])


def test_sql_recorder_numpy_agent_id_is_integer():
    """unique_id of a numpy dataset is an integer column, as in the other recorders."""
    model = MockModel(n=3)
    recorder = SQLDataRecorder(
        model, {"numpy_data": RecordingPolicy()}, db_path=":memory:"
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert pd.api.types.is_integer_dtype(df["unique_id"])
    assert df["unique_id"].tolist() == [1, 2, 3]


def test_sql_recorder_get_nonexistent_dataset():
    """Test getting nonexistent dataset."""
    model = MockModel(n=5)
    recorder = SQLDataRecorder(model, db_path=":memory:")

    with pytest.raises(KeyError):
        recorder.get_table_dataframe("nonexistent")


def test_sql_recorder_get_empty_dataset():
    """Test getting dataset when table not created."""
    model = MockModel(n=5)
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
        db_path=":memory:",
    )
    recorder.clear("model_data")

    df = recorder.get_table_dataframe("model_data")
    assert len(df) == 0

    model.step()
    recorder.clear()
    df = recorder.get_table_dataframe("model_data")
    assert len(df) == 0


def test_sql_recorder_clear_nonexistent():
    """Test clearing nonexistent dataset."""
    model = MockModel(n=5)
    recorder = SQLDataRecorder(model, db_path=":memory:")

    with pytest.raises(KeyError):
        recorder.clear("nonexistent")


def test_sql_recorder_summary_no_tables():
    """Test summary when tables not created."""
    model = MockModel(n=5)
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": RecordingPolicy(),
            "agent_data": RecordingPolicy(),
            "numpy_data": RecordingPolicy(),
        },
        db_path=":memory:",
    )
    recorder.collect()
    summary = recorder.summary()

    assert summary["model_data"]["rows"] == 1


def test_sql_recorder_cleanup_on_delete():
    """Test connection cleanup on __del__."""
    model = MockModel(n=5)
    recorder = SQLDataRecorder(model, db_path=":memory:")

    conn = recorder.conn

    # Delete recorder
    del recorder

    # Connection should be closed (this will raise an error)
    with pytest.raises(Exception):
        conn.execute("SELECT 1")


def test_sql_recorder_closes_from_another_thread():
    """__del__ closes the connection even when gc runs it in another thread."""
    recorder = SQLDataRecorder(MockModel(n=5))
    conn = recorder.conn

    thread = threading.Thread(target=recorder.__del__)
    thread.start()
    thread.join()

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


def test_sql_recorder_with_file_database():
    """Test SQL recorder with file database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    try:
        model = MockModel(n=5)
        recorder = SQLDataRecorder(
            model,
            {
                "model_data": RecordingPolicy(),
                "agent_data": RecordingPolicy(),
                "numpy_data": RecordingPolicy(),
            },
            db_path=db_path,
        )

        model.step()

        df = recorder.get_table_dataframe("model_data")
        assert len(df) > 0

        recorder.conn.close()

        # File should exist
        assert os.path.exists(db_path)
    finally:
        if os.path.exists(db_path):
            os.unlink(db_path)


def test_sql_recorder_replaces_existing_table_on_first_write(tmp_path):
    """The first non-empty write replaces an old table; later writes append."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[]))
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT model_val FROM "model_data"').fetchall() == [(10,)]

    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[20]))
    recorder._store_dataset_snapshot("model_data", 2, make_snapshot(2, model_val=[21]))
    assert recorder.query('SELECT model_val FROM "model_data"').iloc[:, 0].tolist() == [
        20,
        21,
    ]
    recorder.conn.close()


def test_sql_recorder_hides_existing_output_until_first_write(tmp_path):
    """A new SQL recorder reports no rows before its first write."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    assert recorder.get_table_dataframe("model_data").empty
    assert recorder.summary()["model_data"]["rows"] == 0
    recorder.conn.close()


def test_sql_recorder_rejects_existing_table(tmp_path):
    """SQL if_exists='fail' rejects an exactly-named existing table at construction."""
    db_path = tmp_path / "runs.sqlite"
    model = Model()
    model.value = 1
    model.data_registry.track_model(model, "model_data", fields=["value"])
    first = SQLDataRecorder(
        model, {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first.collect()
    first.conn.close()

    with pytest.raises(ValueError, match="Dataset table already exists: model_data"):
        SQLDataRecorder(
            MockModel(n=1),
            {"model_data": RecordingPolicy()},
            db_path=str(db_path),
            if_exists="fail",
        )


def test_sql_recorder_fail_mode_casing_variant_fails_on_first_write(tmp_path):
    """In 'fail' mode a casing-variant table is not dropped on first write.

    Like pandas' to_sql(if_exists='fail'), the exact-name check misses a
    table created under different casing, but the first write must then
    fail with OperationalError instead of silently dropping the old table.
    """
    db_path = tmp_path / "runs.sqlite"
    model = Model(rng=42)
    model.value = 10
    model.data_registry.track_model(model, "Model_Data", fields=["value"])
    first = SQLDataRecorder(
        model, {"Model_Data": RecordingPolicy()}, db_path=str(db_path), if_exists="fail"
    )
    first.collect()
    first.conn.close()

    model2 = Model(rng=42)
    model2.value = 20
    model2.data_registry.track_model(model2, "model_data", fields=["value"])
    second = SQLDataRecorder(
        model2,
        {"model_data": RecordingPolicy()},
        db_path=str(db_path),
        if_exists="fail",
    )
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        second.collect()
    second.conn.close()

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute('SELECT * FROM "Model_Data"').fetchall()
    finally:
        conn.close()
    assert rows == [(0.0, 10)]


def test_sql_recorder_allows_if_exists_fail_for_new_table(tmp_path):
    """SQL if_exists='fail' allows recorder creation when no table exists."""
    recorder = SQLDataRecorder(
        MockModel(n=1),
        {"model_data": RecordingPolicy()},
        db_path=str(tmp_path / "runs.sqlite"),
        if_exists="fail",
    )

    assert recorder.metadata["model_data"]["has_written"] is False
    recorder.conn.close()


def test_sql_recorder_ignores_empty_snapshot(tmp_path):
    """Empty snapshots preserve existing SQL output until a write."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[]))

    assert recorder.metadata["model_data"]["has_written"] is False
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT model_val FROM "model_data"').fetchall() == [(10,)]
    recorder.conn.close()


def test_sql_recorder_rolls_back_failed_first_write(tmp_path, monkeypatch):
    """A failed first write preserves the previous table and metadata."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )

    def fail_insert(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(recorder, "_insert", fail_insert)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        recorder._store_dataset_snapshot(
            "model_data", 1, make_snapshot(1, model_val=[20])
        )
    monkeypatch.undo()

    assert recorder.metadata["model_data"]["has_written"] is False
    assert (
        recorder.query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'model_data'"
        ).shape[0]
        == 1
    )
    assert recorder.query('SELECT model_val FROM "model_data"').iloc[:, 0].tolist() == [
        10
    ]
    recorder.conn.close()


def test_sql_recorder_reuses_path_through_public_collection(tmp_path):
    """Two model runs on one path replace output at the first write."""
    db_path = tmp_path / "runs.sqlite"

    first_model = MockModel(n=1)
    first = SQLDataRecorder(
        first_model, {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    first_model.step()
    first.conn.close()

    second_model = MockModel(n=1)
    second = SQLDataRecorder(
        second_model, {"model_data": RecordingPolicy()}, db_path=str(db_path)
    )
    assert second.get_table_dataframe("model_data").empty
    second_model.step()
    result = second.get_table_dataframe("model_data")
    assert len(result) > 0
    assert result["time"].min() == 0
    second.conn.close()


def test_recorder_with_disabled_dataset():
    """Test that disabled datasets are not collected."""
    model = MockModel(n=5)

    config = {
        "model_data": RecordingPolicy(),
        "agent_data": RecordingPolicy(),
    }

    recorder = DataRecorder(model, config=config)
    recorder.disable_dataset("model_data")
    recorder.clear()

    model.step()

    # Disabled dataset should have no data
    assert len(recorder.storage["model_data"].blocks) == 0

    # Enabled dataset should have data
    assert len(recorder.storage["agent_data"].blocks) > 0


def test_recorder_end_time_behavior():
    """Test that collection stops at end_time."""
    model = MockModel(n=5)

    config = {"model_data": RecordingPolicy(interval=1, start_time=0, end_time=2)}

    recorder = DataRecorder(model, config=config)
    recorder.clear()

    # Step through time
    model.step()  # t=1
    model.step()  # t=2
    model.step()  # t=3 (should not collect)

    # Should only have data from t=1 -> t=2
    df = recorder.get_table_dataframe("model_data")
    times = df["time"].unique()
    assert 1.0 in times
    assert 2.0 in times
    assert 3.0 not in times


def test_recorder_start_time_behavior():
    """Test that collection starts at start_time."""
    model = MockModel(n=5)

    config = {"model_data": RecordingPolicy(interval=1, start_time=2)}

    recorder = DataRecorder(model, config=config)

    # Initial collection should not happen (t=0 < start_time=2)
    assert len(recorder.storage["model_data"].blocks) == 0

    # Step to start_time
    model.step()  # t=1 (should not collect)
    model.step()  # t=2 (should not collect)
    model.step()  # the change to t=3 triggers a single collect for t=2

    df = recorder.get_table_dataframe("model_data")
    times = df["time"].unique()
    assert 1.0 not in times
    assert 2.0 in times


class LeavingAgent(Agent):
    """An agent that removes itself from the model at a given time."""

    def __init__(self, model, leave_at):
        """Initialize the agent."""
        super().__init__(model)
        self.value = 1.0
        model.schedule_event(self.remove, at=leave_at)


def test_data_recorder_overwrite_keeps_earlier_snapshot():
    """Recording a time again after it stored nothing keeps the earlier times."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=2.5)
    model.data_registry.track_agents(model.agents, "agents", fields=["value"])
    recorder = DataRecorder(model, {"agents": RecordingPolicy()})

    model.run_for(3)  # no agents left when the run ends at 3
    model.run_for(1)  # 3 is recorded again

    df = recorder.get_table_dataframe("agents")
    assert df["time"].tolist() == [0, 0, 1, 1, 2, 2]


def test_json_recorder_skips_empty_snapshots(tmp_path):
    """A snapshot taken without agents adds no row to the frame."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=0.5)
    model.data_registry.track_agents(model.agents, "agents", fields=["value"])
    recorder = JSONDataRecorder(
        model, {"agents": RecordingPolicy()}, output_dir=tmp_path
    )

    model.run_for(2)

    df = recorder.get_table_dataframe("agents")
    assert df["time"].tolist() == [0, 0]
    assert df["value"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_empty_recording_has_the_dataset_columns(tmp_path, recorder_class):
    """A dataset with nothing recorded gives an empty frame with its columns."""
    model = MockModel(n=2)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONDataRecorder, ParquetDataRecorder)
        else {}
    )
    recorder = recorder_class(
        model,
        {"model_data": RecordingPolicy(start_time=10), "agent_data": RecordingPolicy()},
        **kwargs,
    )
    model.remove_all_agents()

    model.run_for(2)

    df = recorder.get_table_dataframe("model_data")
    assert df.empty
    assert df.columns.tolist() == ["time", "model_val"]
    assert recorder.get_table_dataframe("agent_data").columns.tolist() == [
        "time",
        "unique_id",
        "value",
    ]
    if recorder_class is SQLDataRecorder:
        recorder.conn.close()


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_run_ended(tmp_path, recorder_class):
    """Only stop() adds the final row, and only when it fits the schedule."""
    model = MockModel()

    # Setup kwargs based on recorder type (file paths vs memory)
    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLDataRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(
        model, config={"model_data": RecordingPolicy(interval=2)}, **kwargs
    )

    model.run_for(3.0)

    df = recorder.get_table_dataframe("model_data")
    times = df["time"].tolist()

    assert times == [0.0, 2.0]
    assert 3.0 not in times

    model.run_for(1.0)

    df = recorder.get_table_dataframe("model_data")
    assert df["time"].tolist() == [0.0, 2.0]

    # stopping at 4.0 lands on a scheduled collection time
    model.stop()

    df = recorder.get_table_dataframe("model_data")
    times = df["time"].tolist()

    assert times == [0.0, 2.0, 4.0]
    assert df.loc[df["time"] == 4.0, "model_val"].iloc[0] == 0

    # Check for disabled dataset
    model = MockModel()
    recorder = DataRecorder(model, config={"model_data": RecordingPolicy(interval=2)})
    recorder.disable_dataset("model_data")
    model.run_for(3.0)
    df = recorder.get_table_dataframe("model_data")
    assert df.empty


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
@pytest.mark.parametrize(
    ("stop_time", "expected"),
    [(12, [0.0, 5.0, 10.0]), (15, [0.0, 5.0, 10.0, 15.0])],
)
def test_run_ended_respects_interval(tmp_path, recorder_class, stop_time, expected):
    """The interval holds at the end of a run; only a scheduled end time adds a row."""
    model = MockModel()

    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLDataRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(
        model, config={"model_data": RecordingPolicy(interval=5)}, **kwargs
    )

    model.run_for(stop_time)
    model.stop()

    assert recorder.get_table_dataframe("model_data")["time"].tolist() == expected


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_run_ended_records_nothing_when_user_disables_dataset(tmp_path, recorder_class):
    """A disabled dataset records nothing, run end included."""
    model = MockModel()

    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLDataRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(
        model,
        config={"model_data": RecordingPolicy(interval=5, end_time=13)},
        **kwargs,
    )
    recorder.disable_dataset("model_data")

    model.run_for(12)

    assert recorder.get_table_dataframe("model_data").empty


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
@pytest.mark.parametrize(
    ("dtype", "first_id", "value"),
    [
        (np.int64, 1, 2**53 + 1),
        (np.uint64, 1, 2**53 + 1),
        (np.float64, 2**53 + 1, 0.25),
    ],
)
def test_numpy_agent_dataset_keeps_integer_precision(
    tmp_path, recorder_class, dtype, first_id, value
):
    """Ids and values are separate columns, so neither loses digits (#4510)."""
    model = Model(rng=42)
    model.agent_id_counter = first_id
    dataset = model.data_registry.track_agents_numpy(
        MockAgent, "numpy_data", fields=["value", "other_value"], dtype=dtype
    )
    MockAgent.create_agents(model, 2, value)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONDataRecorder, ParquetDataRecorder)
        else {}
    )
    recorder = recorder_class(model, {"numpy_data": RecordingPolicy()}, **kwargs)
    try:
        recorder.collect()
        df = recorder.get_table_dataframe("numpy_data")
        assert pd.api.types.is_integer_dtype(df["unique_id"])
        assert df["unique_id"].tolist() == [first_id, first_id + 1]
        assert df["value"].tolist() == [value] * 2
        assert df["other_value"].tolist() == [value * 2] * 2
    finally:
        dataset.close()


def test_numpy_agent_dataset_refuses_unsigned_values_beyond_int64():
    """Columns hold signed 64-bit integers, so a larger uint64 raises."""
    model = Model(rng=42)
    dataset = model.data_registry.track_agents_numpy(
        MockAgent, "numpy_data", fields="value", dtype=np.uint64
    )
    agent = MockAgent(model, 0)
    recorder = DataRecorder(model, {"numpy_data": RecordingPolicy()})
    try:
        agent.value = 2**63 + 1
        with pytest.raises(TypeError, match="column 'value' of DataSet 'numpy_data'"):
            recorder.collect()
        agent.value = 2**63 - 1
        recorder.collect()
        assert recorder.get_table_dataframe("numpy_data")["value"].tolist() == [
            2**63 - 1
        ]
    finally:
        dataset.close()


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
@pytest.mark.parametrize("run_method", ["run_for", "run_until"])
@pytest.mark.parametrize("stop_time", [2, 10, 12])
def test_run_ended_respects_start_time(tmp_path, recorder_class, run_method, stop_time):
    """Skip collection before warmup, and add no row when a run ends off schedule."""
    model = Model(rng=3)
    model.value = 4
    model.data_registry.track_model(model, "state", fields=["value"])
    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    recorder = recorder_class(
        model, {"state": RecordingPolicy(start_time=10, interval=5)}, **kwargs
    )

    getattr(model, run_method)(stop_time)
    model.stop()

    data = recorder.get_table_dataframe("state")
    if stop_time < 10:
        assert data.empty
        assert recorder._recordings["state"].last_time is None
    else:
        assert data["time"].tolist() == [10]
        assert data["value"].tolist() == [4]


@pytest.mark.parametrize("run_method", ["run_for", "run_until"])
def test_run_ended_before_start_can_resume(run_method):
    """A run ending during warmup must not prevent later scheduled collection."""
    model = Model(rng=3)
    model.value = 4
    model.data_registry.track_model(model, "state", fields=["value"])
    recorder = DataRecorder(
        model, {"state": RecordingPolicy(start_time=10, interval=5)}
    )

    getattr(model, run_method)(2)
    assert recorder.get_table_dataframe("state").empty
    getattr(model, run_method)(10 if run_method == "run_for" else 12)

    assert recorder.get_table_dataframe("state")["time"].tolist() == [10]


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
@pytest.mark.parametrize(
    ("config", "attach_at", "expected_times"),
    [
        # 0.5 lies between two times, so it holds the state at 0
        ({"interval": 0.5, "end_time": 0.7}, 0, [0.0, 0.5]),
        ({"end_time": 3}, 5, []),  # recorder attached after end_time
    ],
)
def test_no_snapshot_after_end_time(
    tmp_path, recorder_class, config, attach_at, expected_times
):
    """Times after end_time are never recorded."""
    model = Model(rng=3)
    model.value = 4
    model.data_registry.track_model(model, "state", fields=["value"])
    model.run_until(attach_at)
    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    recorder = recorder_class(model, {"state": RecordingPolicy(**config)}, **kwargs)

    model.run_until(8)

    assert recorder.get_table_dataframe("state")["time"].tolist() == expected_times


class EventModel(Model):
    """A model that adds a row to a TableDataSet on selected steps."""

    def __init__(self, recorder_cls, output_dir, add_row_at=None):
        """Create the dataset and a recorder of the given class."""
        super().__init__(rng=42)
        self.add_row_at = add_row_at
        self.events = self.data_registry.create_dataset(
            TableDataSet, "events", fields=["what"]
        )
        kwargs = {
            JSONDataRecorder: {"output_dir": output_dir},
            ParquetDataRecorder: {"output_dir": output_dir},
        }.get(recorder_cls, {})
        self.recorder = recorder_cls(self, config={"events": {}}, **kwargs)

    def step(self):
        """Add a row if this step is selected."""
        if self.add_row_at is None or self.time in self.add_row_at:
            self.events.add_row({"what": self.time})


TABLE_RECORDERS = [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_rows_recorded_once(recorder_cls, tmp_path):
    """Rows of a TableDataSet are recorded once, stamped with the time they were added."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(3)
    model.stop()

    df = model.recorder.get_table_dataframe("events")
    assert len(df) == 3
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_sparse_rows_over_two_runs(recorder_cls, tmp_path):
    """Rows added on only some steps survive a run that continues from the end time."""
    model = EventModel(recorder_cls, tmp_path, add_row_at={2, 3, 5})
    model.run_for(3)
    model.run_for(3)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [2, 3, 5]
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_collect_at_recorded_time(recorder_cls, tmp_path):
    """Collecting again at an already recorded time keeps all rows."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(2)
    model.recorder.collect()
    model.run_for(1)
    model.stop()

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3]
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_overwrite_keeps_recorded_rows(recorder_cls, tmp_path):
    """An overwrite never deletes the recorded rows of an append-only dataset."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(2)
    # a second snapshot at the same time replaces the first, except for
    # appended rows
    model.recorder.collect()

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2]
    assert list(df["what"]) == list(df["time"])


class StoppingModel(Model):
    """Add a table row each step and stop at a chosen time."""

    def __init__(
        self, recorder_cls, output_dir, stop_at, policy=None, row_at_stop=True
    ):
        """Create the dataset, the recorder, and the event that stops the run."""
        super().__init__(rng=42)
        self.value = 0
        self.events = self.data_registry.create_dataset(
            TableDataSet, "events", fields=["what"]
        )
        self.data_registry.track_model(self, "state", fields=["value"])
        kwargs = {
            JSONDataRecorder: {"output_dir": output_dir},
            ParquetDataRecorder: {"output_dir": output_dir},
        }.get(recorder_cls, {})
        config = {"events": policy or {}, "state": {}}
        self.recorder = recorder_cls(self, config=config, **kwargs)
        self.row_at_stop = row_at_stop
        self.schedule_event(self._stop, at=stop_at)

    def step(self):
        """Add a row and change the tracked value."""
        self.value += 1
        self.events.add_row({"what": self.time})

    def _stop(self):
        """Add a row at the stop time, unless the test says not to, and end the run."""
        if self.row_at_stop:
            self.events.add_row({"what": self.time})
        self.stop()


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_rows_kept_when_the_run_stops_between_recording_times(
    recorder_cls, tmp_path
):
    """A row added after the last recording time is kept at the stop time."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5)
    model.run_until(3.5)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3, 3.5]
    assert list(df["time"]) == [1, 2, 3, 3.5]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_rows_kept_when_the_run_stops_before_the_run_until_time(
    recorder_cls, tmp_path
):
    """Stopping early keeps the rows at the stop time, not at the run_until time."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5)
    model.run_until(5)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3, 3.5]
    assert list(df["time"]) == [1, 2, 3, 3.5]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_rows_kept_with_an_interval_longer_than_the_run(recorder_cls, tmp_path):
    """The stop keeps the rows when no recording time comes after them."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5, policy={"interval": 5})
    model.run_until(3.5)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3, 3.5]
    assert list(df["time"]) == [3.5] * 4


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_rows_not_kept_when_the_run_stops_before_start_time(
    recorder_cls, tmp_path
):
    """Rows are not kept when the run stopped before the first recording time."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5, policy={"start_time": 5})
    model.run_until(3.5)

    assert len(model.recorder.get_table_dataframe("events")) == 0


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_rows_not_kept_when_the_run_stops_after_end_time(recorder_cls, tmp_path):
    """Rows added after end_time are not kept when the run stops past it."""
    model = StoppingModel(
        recorder_cls, tmp_path, stop_at=5, policy={"interval": 1, "end_time": 2}
    )
    model.run_until(5)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2]
    assert list(df["time"]) == [1, 2]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_keeps_no_extra_model_data(recorder_cls, tmp_path):
    """Stopping between recording times adds no row for tracked model data."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5)
    model.run_until(3.5)

    df = model.recorder.get_table_dataframe("state")
    assert list(df["time"]) == [0, 1, 2, 3]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_between_recording_times_with_no_new_rows_stores_nothing(
    recorder_cls, tmp_path
):
    """A stop that comes with no new rows adds no row of its own."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5, row_at_stop=False)
    model.run_until(3.5)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3]
    assert list(df["time"]) == [1, 2, 3]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_disabled_table_dataset_stores_nothing_at_the_stop(recorder_cls, tmp_path):
    """A dataset disabled before the run ends keeps none of its rows."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5)
    model.recorder.disable_dataset("events")
    model.run_until(3.5)

    assert len(model.recorder.get_table_dataframe("events")) == 0


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_at_a_recording_time_with_no_change_adds_no_rows(recorder_cls, tmp_path):
    """With repeat_unchanged off, a stop at a recorded time stores nothing extra."""
    model = StoppingModel(
        recorder_cls,
        tmp_path,
        stop_at=99,
        policy={"repeat_unchanged": False},
        row_at_stop=False,
    )
    model.run_until(2)
    model.stop()

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1.0, 2.0]
    assert list(df["time"]) == [1.0, 2.0]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_before_anything_ran_stores_no_rows(recorder_cls, tmp_path):
    """With repeat_unchanged off, a stop at the first advance stores nothing."""
    from mesa.experimental.mesa_signals import ModelSignals  # noqa: PLC0415

    model = StoppingModel(
        recorder_cls,
        tmp_path,
        stop_at=99,
        policy={"repeat_unchanged": False},
        row_at_stop=False,
    )

    def on_advancing(signal):
        model.stop()

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.run_until(3)

    assert model.time == 0.0
    assert len(model.recorder.get_table_dataframe("events")) == 0


@pytest.mark.parametrize("numpy_dataset", [False, True])
def test_sql_empty_overwrite_survives_reopen(tmp_path, numpy_dataset):
    """An empty overwrite stays deleted after the database connection closes."""

    class TrackedAgent(Agent):
        """Keep NumPy field descriptors local to this test."""

        def __init__(self, model):
            super().__init__(model)
            self.value = 1

    model = Model()
    if numpy_dataset:
        model.data_registry.track_agents_numpy(TrackedAgent, "agents", fields=["value"])
    else:
        model.data_registry.track_agents(model.agents, "agents", fields=["value"])
    agent = TrackedAgent(model)
    db_path = tmp_path / "snapshots.db"
    recorder = SQLDataRecorder(model, {"agents": RecordingPolicy()}, db_path=db_path)
    try:
        model.run_for(1)
        recorder.collect()  # a snapshot at time 1
        assert recorder.get_table_dataframe("agents")["time"].tolist() == [0, 1]
        agent.remove()
        recorder.collect()  # overwrite the snapshot at time 1 with no agents
        assert recorder.get_table_dataframe("agents")["time"].tolist() == [0]
    finally:
        recorder.conn.close()

    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute('SELECT time FROM "agents"').fetchall()
    assert rows == [(0.0,)]


@pytest.mark.parametrize("storage", ["agents", "model", "numpy"])
def test_sql_failed_overwrite_preserves_previous_snapshot(
    tmp_path, storage, monkeypatch
):
    """A failed replacement rolls back its delete, including after reopening."""
    model = Model()

    class TrackedAgent(Agent):
        pass

    if storage == "numpy":
        model.data_registry.track_agents_numpy(TrackedAgent, "state", fields="value")
    if storage in ("agents", "numpy"):
        agent = TrackedAgent(model)
        agent.value = 1.0
    if storage == "agents":
        model.data_registry.track_agents(model.agents, "state", fields="value")
    if storage == "model":
        model.value = 1.0
        model.data_registry.track_model(model, "state", fields="value")
    db_path = tmp_path / "snapshots.db"
    recorder = SQLDataRecorder(model, {"state": RecordingPolicy()}, db_path=db_path)
    expected = [(0.0, 1.0), (1.0, 1.0)]
    try:
        model.run_for(1)
        recorder.collect()
        assert recorder.conn.execute('SELECT time, value FROM "state"').fetchall() == (
            expected
        )

        def fail_insert(*args, **kwargs):
            raise sqlite3.OperationalError("insert failed")

        monkeypatch.setattr(recorder, "_insert", fail_insert)
        with pytest.raises(sqlite3.OperationalError):
            recorder.collect()  # replaces the snapshot at time 1
        assert not recorder.conn.in_transaction
        assert recorder.conn.execute('SELECT time, value FROM "state"').fetchall() == (
            expected
        )
    finally:
        recorder.conn.close()
        model.data_registry.close()
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute('SELECT time, value FROM "state"').fetchall() == (
            expected
        )


def test_continuous_state_recorded_at_its_own_time():
    """A ContinuousState is recorded with the value it has at the recorded time.

    The state is computed from model.time when it is read, so it must be read
    before time moves on. Recording on the change of time read it one time
    unit late.
    """
    from mesa.experimental.mesa_signals import HasEmitters  # noqa: PLC0415
    from mesa.experimental.states import ContinuousState  # noqa: PLC0415

    class Battery(Agent, HasEmitters):
        charge = ContinuousState(fallback_value=100.0, rate=-1.0)

        def __init__(self, model):
            super().__init__(model)
            self.charge = 100.0

    model = Model()
    Battery(model)
    recorder = DataRecorder(model)
    model.data_registry.track_agents(model.agents, "charge", "charge").record(recorder)
    model.run_for(3)
    model.stop()

    df = recorder.get_table_dataframe("charge")
    assert df["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert df["charge"].tolist() == [100.0, 99.0, 98.0, 97.0]


@pytest.mark.parametrize("existing_file", [False, True])
def test_value_that_cannot_be_recorded_raises_at_collection(tmp_path, existing_file):
    """A value that can't be recorded raises when collected, not when saving."""
    model = Model()
    model.value = 1
    model.data_registry.track_model(model, "state", fields=["value"])
    recorder = JSONDataRecorder(
        model, {"state": RecordingPolicy()}, output_dir=tmp_path
    )
    model.step()
    destination = tmp_path / "state.json"
    if existing_file:
        recorder.save_to_json()
        original = destination.read_bytes()
    model.value = object()

    with pytest.raises(TypeError, match="column 'value' of DataSet 'state' at time"):
        model.step()

    recorder.save_to_json()
    assert json.loads(destination.read_text()) == [
        {"time": 0.0, "data": [{"value": 1}]}
    ]
    if existing_file:
        assert destination.read_bytes() == original


class ValueAgent(Agent):
    """An agent with a value, not shared with datasets of other tests."""

    def __init__(self, model):
        """Initialize the agent."""
        super().__init__(model)
        self.value = 1


RECORDER_KINDS = ["memory", "json", "parquet", "sql"]
ENTRY_POINTS = ["add_dataset", "record", "config"]


def _recorder_for(kind, model, tmp_path, config=None):
    """Create a recorder of the given kind for the model."""
    match kind:
        case "memory":
            return DataRecorder(model, config)
        case "json":
            return JSONDataRecorder(model, config, output_dir=tmp_path)
        case "parquet":
            return ParquetDataRecorder(model, config, output_dir=tmp_path)
        case "sql":
            return SQLDataRecorder(model, config)


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_stop_before_time_advances(tmp_path, kind):
    """Discard the announced advance and record the state at the actual stop."""
    from mesa.experimental.mesa_signals import ModelSignals  # noqa: PLC0415

    model = MockModel()
    policy = RecordingPolicy(interval=0.5)
    recorder = _recorder_for(kind, model, tmp_path, {"model_data": policy})

    def on_advancing(signal):
        if model.time == 1:
            model.stop()

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.run_until(2)

    df = recorder.get_table_dataframe("model_data")
    assert df["time"].tolist() == [0, 0.5, 1]
    assert df["model_val"].tolist() == [0, 0, 0]


def _model_with_dataset():
    """Return a model with one tracked dataset called agents."""
    model = Model()
    ValueAgent(model)
    dataset = model.data_registry.track_agents(model.agents, "agents", ["value"])
    return model, dataset


def _dataset_of_another_model():
    """Return a dataset that belongs to a different model."""
    other = Model()
    ValueAgent(other)
    return other.data_registry.track_agents(other.agents, "foreign", ["value"])


def _record_through(recorder, dataset, entry):
    """Record a dataset through one of the entry points."""
    if entry == "record":
        dataset.record(recorder)
    else:
        recorder.add_dataset(dataset)


@pytest.mark.parametrize("kind", RECORDER_KINDS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_dataset_already_recorded_is_refused(kind, entry, tmp_path):
    """Every entry point refuses the same dataset twice, and keeps the data."""
    model, dataset = _model_with_dataset()
    if entry == "config":
        recorder = _recorder_for(
            kind, model, tmp_path, config={"agents": RecordingPolicy()}
        )
    else:
        recorder = _recorder_for(kind, model, tmp_path)
        _record_through(recorder, dataset, entry)
    model.step()
    before = recorder.get_table_dataframe("agents")["time"].tolist()

    with pytest.raises(ValueError, match="already being recorded"):
        _record_through(recorder, dataset, entry)

    assert recorder.get_table_dataframe("agents")["time"].tolist() == before


@pytest.mark.parametrize("kind", RECORDER_KINDS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_dataset_of_another_model_is_refused(kind, entry, tmp_path):
    """Every entry point refuses a dataset that is not this model's."""
    model, _ = _model_with_dataset()
    foreign = _dataset_of_another_model()

    if entry == "config":
        with pytest.raises(ValueError, match="not in this model's data registry"):
            _recorder_for(kind, model, tmp_path, config={"foreign": RecordingPolicy()})
        return

    recorder = _recorder_for(kind, model, tmp_path)
    with pytest.raises(ValueError, match="not in this model's data registry"):
        _record_through(recorder, foreign, entry)

    assert "foreign" not in recorder.policies
    model.step()


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_two_recorders_record_the_same_dataset(kind, tmp_path):
    """The claim is per recorder, so a second backend can record the same dataset."""
    model, dataset = _model_with_dataset()
    first = _recorder_for(kind, model, tmp_path)
    second = _recorder_for(kind, model, tmp_path / "second")

    dataset.record(first)
    dataset.record(second)
    model.step()

    assert first.get_table_dataframe("agents")["time"].tolist() == [0.0]
    assert second.get_table_dataframe("agents")["time"].tolist() == [0.0]


def test_closed_dataset_is_refused():
    """A dataset that has been closed cannot be recorded."""
    model, dataset = _model_with_dataset()
    recorder = DataRecorder(model)
    dataset.close()

    with pytest.raises(RuntimeError, match="has been closed"):
        recorder.add_dataset(dataset)


@pytest.mark.parametrize("existing_file", [False, True])
def test_parquet_summary_counts_buffered_rows(tmp_path, existing_file):
    """Summary includes buffered rows before the first flush."""
    pytest.importorskip("pyarrow")

    filepath = tmp_path / "agent_data.parquet"

    if existing_file:
        pd.DataFrame({"time": [0.0], "agent_id": [1], "value": [999]}).to_parquet(
            filepath
        )

    model = MockModel(n=100)
    recorder = ParquetDataRecorder(
        model,
        {"agent_data": RecordingPolicy()},
        output_dir=tmp_path,
    )

    assert recorder.summary()["agent_data"]["rows"] == 0

    model.run_for(2)
    recorder.collect()  # a snapshot at the run's end time

    summary = recorder.summary()["agent_data"]

    assert summary["rows"] == 300
    assert summary["size_mb"] == 0
    assert filepath.exists() == existing_file

    if existing_file:
        assert pd.read_parquet(filepath)["value"].tolist() == [999]

    df = recorder.get_table_dataframe("agent_data")

    assert len(df) == 300
    assert recorder.summary()["agent_data"]["rows"] == 300

    model.run_for(1)
    recorder.collect()

    assert recorder.summary()["agent_data"]["rows"] == 400

    recorder.clear("agent_data")

    assert recorder.summary()["agent_data"]["rows"] == 0


def test_state_first_read_by_the_recording_at_the_end():
    """The final row is stored if it is the first read of a state with a threshold.

    That read sets up the threshold, which can't schedule its event anymore.
    """
    from mesa.experimental.mesa_signals import HasEmitters  # noqa: PLC0415
    from mesa.experimental.states import ContinuousState, Threshold  # noqa: PLC0415

    class Battery(Agent, HasEmitters):
        charge = ContinuousState(fallback_value=10.0, rate=-1.0)
        empty = Threshold(charge, 0.0, "remove", "falling")

    class Fleet(Model):
        def deliver(self):
            Battery(self)
            self.stop()

    model = Fleet(rng=1)
    model.data_registry.track_agents(model.agents, "batteries", fields=["charge"])
    recorder = DataRecorder(model, {"batteries": RecordingPolicy()})
    model.schedule_event(model.deliver, at=3)
    model.run_for(10)

    data = recorder.get_table_dataframe("batteries")
    assert data["time"].tolist() == [3.0]
    assert data["charge"].tolist() == [10.0]


def test_sql_data_recorder_close_and_context_manager(tmp_path):
    """SQLDataRecorder.close() and context manager close the SQLite connection."""
    import sqlite3  # noqa: PLC0415

    db_path = str(tmp_path / "test.db")
    model = Model(rng=1)

    recorder = SQLDataRecorder(model, {}, db_path=db_path)
    recorder.close()
    recorder.close()  # idempotent
    with pytest.raises(sqlite3.ProgrammingError):
        recorder.conn.execute("SELECT 1")

    with SQLDataRecorder(model, {}, db_path=db_path) as ctx_recorder:
        assert ctx_recorder.conn.execute("SELECT 1").fetchone() == (1,)
    with pytest.raises(sqlite3.ProgrammingError):
        ctx_recorder.conn.execute("SELECT 1")

    with (
        pytest.raises(RuntimeError, match="boom"),
        SQLDataRecorder(model, {}, db_path=db_path) as err_recorder,
    ):
        raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        err_recorder.conn.execute("SELECT 1")


def test_sql_data_recorder_model_continues_after_close(tmp_path):
    """Model can keep running and stop after SQLDataRecorder.close()."""
    import sqlite3  # noqa: PLC0415

    db_path = str(tmp_path / "after_close.db")
    model = Model(rng=1)
    model.x = 1
    model.data_registry.track_model(model, "d", "x")
    recorder = SQLDataRecorder(model, {"d": RecordingPolicy()}, db_path=db_path)

    model.run_for(2)
    recorder.close()

    model.x = 99
    model.run_for(2)
    model.stop()

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT time, x FROM d ORDER BY time").fetchall()
    finally:
        conn.close()
    assert rows == [(0.0, 1), (1.0, 1)]
