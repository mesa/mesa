"""Tests for DataRecorders."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mesa.agent import Agent
from mesa.experimental.data_collection import (
    DataRecorder,
    DataRegistry,
    DataSet,
    DatasetConfig,
    JSONDataRecorder,
    ParquetDataRecorder,
    SQLDataRecorder,
    TableDataSet,
)
from mesa.experimental.data_collection.datarecorders import (
    NumpyJSONEncoder,
    _copy_value,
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


class CustomDataType:
    """Custom data type for testing fallback case."""

    def __init__(self, data):
        """Init."""
        self.data = data


def test_dataset_config_validation():
    """Test window_size validation."""
    # Valid window size
    config = DatasetConfig(window_size=100)
    assert config.window_size == 100

    # None is valid
    config = DatasetConfig(window_size=None)
    assert config.window_size is None

    # Invalid window sizes
    with pytest.raises(ValueError):
        DatasetConfig(window_size=0)

    with pytest.raises(ValueError):
        DatasetConfig(window_size=-10)


def test_dataset_config_interval_validation():
    """Test interval validation with zero and negative values."""
    with pytest.raises(ValueError):
        DatasetConfig(interval=0)

    with pytest.raises(ValueError):
        DatasetConfig(interval=-5)


def test_dataset_config_time_validation():
    """Test start_time and end_time validation."""
    with pytest.raises(ValueError):
        DatasetConfig(start_time=-1)

    with pytest.raises(ValueError):
        DatasetConfig(start_time=4, end_time=2)


def test_dataset_config_should_collect_disabled():
    """Test should_collect returns False when disabled."""
    config = DatasetConfig(enabled=False)
    assert not config.should_collect(0)
    assert not config.should_collect(100)


def test_dataset_config_should_collect_after_end_time():
    """Test should_collect returns False after end_time."""
    config = DatasetConfig(start_time=0, end_time=10)
    assert config.should_collect(5)  # Within range
    assert not config.should_collect(11)  # After end_time


def test_dataset_config_update_next_collection_auto_disable():
    """Test that updating next_collection auto-disables at end_time."""
    config = DatasetConfig(interval=5, start_time=0, end_time=20)
    assert config.enabled

    # Update to time that would schedule next collection beyond end_time
    config.update_next_collection(18)
    assert config._next_collection == 23
    assert not config.enabled  # Should auto-disable


def test_base_recorder_no_registry():
    """Test that BaseDataRecorder raises error without DataRegistry."""
    model = Model()
    delattr(model, "data_registry")

    with pytest.raises(AttributeError):
        DataRecorder(model)


def test_base_recorder_config_dict_vs_dataclass():
    """Test that config can be passed as dict or DatasetConfig."""
    model = MockModel(n=5)

    # Test with dict
    config1 = {"model_data": {"interval": 2, "start_time": 5}}
    recorder1 = DataRecorder(model, config=config1)
    assert recorder1.configs["model_data"].interval == 2
    assert recorder1.configs["model_data"].start_time == 5

    # Test with DatasetConfig object
    config2 = {"model_data": DatasetConfig(interval=3, start_time=10)}
    recorder2 = DataRecorder(model, config=config2)
    assert recorder2.configs["model_data"].interval == 3
    assert recorder2.configs["model_data"].start_time == 10


def test_base_recorder_enable_disable_dataset():
    """Test enabling and disabling datasets."""
    model = MockModel(n=5)
    recorder = DataRecorder(model, {"model_data": DatasetConfig()})

    # Disable a dataset
    recorder.disable_dataset("model_data")
    assert not recorder.configs["model_data"].enabled

    # Enable it again
    recorder.enable_dataset("model_data")
    assert recorder.configs["model_data"].enabled

    # Test with nonexistent dataset
    with pytest.raises(KeyError):
        recorder.enable_dataset("nonexistent")

    with pytest.raises(KeyError):
        recorder.disable_dataset("nonexistent")


def test_base_recorder_manual_collect():
    """Test manual collection via collect() method."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model, {"model_data": DatasetConfig(), "agent_data": DatasetConfig()}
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
    recorder = DataRecorder(model, config={"agent_data": DatasetConfig()})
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
    recorder = DataRecorder(model, config={"agent_data": DatasetConfig()})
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
    recorder = DataRecorder(model, {"state": DatasetConfig(start_time=10, interval=5)})

    recorder.collect()
    model.run_for(12)

    assert recorder.get_table_dataframe("state")["time"].tolist() == [0.0, 10.0]


def test_base_recorder_get_all_dataframes():
    """Test get_all_dataframes method."""
    model = MockModel(n=5)
    recorder = DataRecorder(
        model,
        {
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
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


def test_data_recorder_custom_data_type():
    """Test DataRecorder with custom/unknown data type (fallback case)."""
    model = Model()
    model.data_registry = DataRegistry()

    # Create a custom dataset that returns an unknown type
    custom_dataset = Mock(spec=DataSet)
    custom_dataset.name = "custom_data"
    custom_dataset.data = CustomDataType("test_data")
    model.data_registry.datasets["custom_data"] = custom_dataset

    recorder = DataRecorder(model, {"custom_data": DatasetConfig()})
    recorder.clear()

    # Manually trigger collection
    recorder.collect()

    # Should store as custom type
    storage = recorder.storage["custom_data"]
    assert storage.metadata["type"] == "custom"
    assert len(storage.blocks) > 0


def test_data_recorder_empty_numpy_array():
    """Test storing empty numpy array."""
    model = MockModel(n=0)  # No agents
    recorder = DataRecorder(model, {"numpy_data": DatasetConfig()})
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
    recorder = DataRecorder(model, config={"numpy_data": DatasetConfig(window_size=2)})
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
    recorder = DataRecorder(model, config={"agent_data": DatasetConfig(window_size=2)})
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
    recorder = DataRecorder(model, config={"model_data": DatasetConfig(window_size=2)})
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

    _time, data = first_block
    assert isinstance(data, dict)
    assert "model_val" in data


def test_data_recorder_window_eviction_custom():
    """Test window eviction bookkeeping for custom data type."""
    model = Model()
    model.data_registry = DataRegistry()

    custom_dataset = Mock()
    custom_dataset.name = "custom_data"
    custom_dataset.data = CustomDataType("test")
    model.data_registry.datasets["custom_data"] = custom_dataset

    recorder = DataRecorder(model, config={"custom_data": DatasetConfig(window_size=2)})
    recorder.clear()

    # Fill window across three distinct times, so the third collect()
    # evicts the first on genuine eviction, not a same-time overwrite.
    recorder.collect()
    model.step()
    recorder.collect()
    model.step()
    recorder.collect()  # Should evict first

    storage = recorder.storage["custom_data"]
    assert len(storage.blocks) == 2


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
        model, {"model_data": DatasetConfig(), "agent_data": DatasetConfig()}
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
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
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
            "model_data": DatasetConfig(),
        },
    )
    recorder.collect()
    recorder.clear()

    df = recorder.get_table_dataframe("model_data")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "model_val" in df.columns
    assert "time" in df.columns


def test_data_recorder_get_table_dataframe_unknown_type_warning():
    """Test that unknown data types trigger warning."""
    model = Model()
    model.data_registry = DataRegistry()

    custom_dataset = Mock(spec=DataSet)
    custom_dataset.name = "custom_data"
    custom_dataset.data = CustomDataType("test")
    model.data_registry.datasets["custom_data"] = custom_dataset

    recorder = DataRecorder(model, {"custom_data": DatasetConfig()})
    recorder.clear()
    recorder.collect()

    # Manually corrupt the metadata to trigger warning
    recorder.storage["custom_data"].metadata["type"] = "unknown_type"

    with pytest.warns(RuntimeWarning):
        _ = recorder.get_table_dataframe("custom_data")


def test_json_recorder_numpy_types():
    """Test JSONDataRecorder handles numpy types in custom encoder."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(
            model,
            {
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
        MockModel(n=1), {"model_data": DatasetConfig()}, output_dir=tmp_path
    )
    assert json.loads(filepath.read_text())[0]["data"]["model_val"] == 10

    recorder._store_dataset_snapshot("model_data", 1, {"model_val": 20})
    recorder.save_to_json()

    saved = json.loads(filepath.read_text())
    assert saved == [{"time": 1, "data": {"model_val": 20}}]


@pytest.mark.parametrize("recorder_class", [JSONDataRecorder, ParquetDataRecorder])
def test_file_recorders_reject_existing_output(tmp_path, recorder_class):
    """File recorders can reject an existing dataset at construction time."""
    pytest.importorskip("pyarrow") if recorder_class is ParquetDataRecorder else None
    suffix = "json" if recorder_class is JSONDataRecorder else "parquet"
    (tmp_path / f"model_data.{suffix}").touch()

    with pytest.raises(ValueError, match="already exists"):
        recorder_class(
            MockModel(n=1),
            {"model_data": DatasetConfig()},
            output_dir=tmp_path,
            if_exists="fail",
        )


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
            {"model_data": DatasetConfig()},
            if_exists="append",
            **kwargs,
        )


def test_json_recorder_numpy_dataset_keeps_agent_ids_and_field_names(tmp_path):
    """A numpy dataset is stored as named values per agent, as in the other recorders."""
    model = MockModel(n=3)
    recorder = JSONDataRecorder(
        model, {"numpy_data": DatasetConfig()}, output_dir=tmp_path
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert list(df.columns) == ["agent_id", "value", "other_value", "time"]
    assert df["agent_id"].tolist() == [1, 2, 3]
    assert df["other_value"].tolist() == [0.0, 2.0, 4.0]

    recorder.save_to_json()
    with open(tmp_path / "numpy_data.json") as f:
        saved = json.load(f)
    assert saved[0]["data"][2] == {"agent_id": 3, "value": 2.0, "other_value": 4.0}


def test_json_recorder_numpy_dataset_ids_stay_aligned_after_removal(tmp_path):
    """Removing an agent swaps the last row in; each id must keep its own values."""
    model = MockModel(n=4)  # agent ids 1-4 hold value 0-3 (other_value is 2 * value)
    recorder = JSONDataRecorder(
        model, {"numpy_data": DatasetConfig()}, output_dir=tmp_path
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

    before, after = recorder.data["numpy_data"]
    assert {row["agent_id"]: row["value"] for row in before["data"]} == {
        1: 0.0,
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    # Row order changed, so this only passes if ids travel with their values.
    assert after["data"][0]["agent_id"] == 4
    assert {row["agent_id"]: row["value"] for row in after["data"]} == {
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    assert all(row["other_value"] == 2 * row["value"] for row in after["data"])

    recorder.save_to_json()
    with open(tmp_path / "numpy_data.json") as f:
        saved = json.load(f)
    assert [snapshot["data"] for snapshot in saved] == [
        before["data"],
        after["data"],
    ]


def test_json_recorder_stores_a_plain_array_as_a_list(tmp_path):
    """An array from a dataset without agent ids is stored as nested lists."""
    model = MockModel(n=2)
    custom_dataset = Mock(spec=DataSet)
    custom_dataset.name = "custom_data"
    custom_dataset.data = np.array([[1.0, 2.0]])
    model.data_registry.datasets["custom_data"] = custom_dataset
    recorder = JSONDataRecorder(
        model, {"custom_data": DatasetConfig()}, output_dir=tmp_path
    )

    recorder.collect()

    assert list(recorder.data["custom_data"]) == [{"time": 0.0, "data": [[1.0, 2.0]]}]


def test_json_recorder_numpy_encoder_types():
    """Test NumpyJSONEncoder handles various numpy types."""
    encoder = NumpyJSONEncoder()

    # Test int types (all widths, signed and unsigned)
    assert encoder.default(np.int8(5)) == 5
    assert encoder.default(np.int32(5)) == 5
    assert encoder.default(np.int64(10)) == 10
    assert encoder.default(np.uint16(7)) == 7

    # Test float types (all widths, not just float64)
    assert encoder.default(np.float16(2.5)) == pytest.approx(2.5, rel=1e-3)
    assert encoder.default(np.float32(2.71)) == pytest.approx(2.71, rel=1e-3)
    assert encoder.default(np.float64(2.71)) == pytest.approx(2.71, rel=1e-6)

    # Test bool type
    assert encoder.default(np.bool_(True)) is True
    assert encoder.default(np.bool_(False)) is False

    # Test array type
    arr = np.array([1, 2, 3])
    assert encoder.default(arr) == [1, 2, 3]

    # Unsupported types fall through to the base encoder, which raises.
    with pytest.raises(TypeError):
        encoder.default(object())


def test_json_recorder_clear():
    """Test JSONDataRecorder clear functionality."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONDataRecorder(
            model,
            {
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
            model, {"model_data": DatasetConfig()}, output_dir=temp_dir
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
            MockModel(n=2), {"model_data": DatasetConfig()}, output_dir=temp_dir
        )

        with pytest.raises(KeyError, match="nonexistent"):
            recorder.clear("nonexistent")


def test_json_recorder_keeps_only_the_last_window_size_snapshots(tmp_path):
    """window_size bounds the snapshots JSONDataRecorder keeps, as in DataRecorder."""
    model = MockModel(n=2)
    config = {"model_data": DatasetConfig(window_size=2)}
    recorder = JSONDataRecorder(model, config, output_dir=tmp_path)
    memory = DataRecorder(model, config)

    model.run_for(4)

    assert [snap["time"] for snap in recorder.data["model_data"]] == [3.0, 4.0]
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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


def test_parquet_recorder_replaces_existing_file_on_first_write(tmp_path):
    """The first write replaces an old file, then later writes append."""
    pytest.importorskip("pyarrow")
    filepath = tmp_path / "model_data.parquet"
    pd.DataFrame([{"time": 0, "model_val": 10}]).to_parquet(filepath)

    recorder = ParquetDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, output_dir=tmp_path
    )
    recorder._flush_buffer("model_data")
    assert pd.read_parquet(filepath)["model_val"].tolist() == [10]

    recorder._store_dataset_snapshot("model_data", 1, {"model_val": 20})
    recorder._flush_buffer("model_data")
    recorder._store_dataset_snapshot("model_data", 2, {"model_val": 21})
    recorder._flush_buffer("model_data")

    assert pd.read_parquet(filepath)["model_val"].tolist() == [20, 21]


def test_parquet_recorder_hides_existing_output_until_first_write(tmp_path):
    """A new Parquet recorder reports no rows before its first write."""
    pytest.importorskip("pyarrow")
    pd.DataFrame([{"time": 0, "model_val": 10}]).to_parquet(
        tmp_path / "model_data.parquet"
    )
    recorder = ParquetDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, output_dir=tmp_path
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
        from mesa.experimental.data_collection import DatasetConfig, ParquetDataRecorder

        # Not imported yet, as with older pandas: the write at exit must not need it
        sys.modules.pop("concurrent.futures.thread", None)

        model = Model(rng=1)
        Agent.create_agents(model, 3)
        model.data_registry.track_agents(model.agents, "agents", fields=["unique_id"])
        recorder = ParquetDataRecorder(model, {"agents": DatasetConfig()})
        model.run_for(10)
    """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

    df = pd.read_parquet(tmp_path / "agents.parquet")
    assert df["time"].tolist() == [t for t in range(11) for _ in range(3)]


def test_parquet_recorder_dict_data_storage():
    """Test storing dict data (model data) in parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetDataRecorder(
            model,
            {
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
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


def test_sql_recorder_numpy_without_dataset():
    """Test SQL recorder stores numpy data when dataset not in registry."""
    model = MockModel(n=2)
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
        },
        db_path=":memory:",
    )

    # Manually store data
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    recorder._store_dataset_snapshot("numpy_data", 0, data)

    df = recorder.get_table_dataframe("numpy_data")
    assert len(df) == 2
    assert "value" in df.columns


def test_sql_recorder_numpy_with_time_column():
    """Test SQL recorder with Numpy data."""
    model = MockModel(n=2)
    recorder = SQLDataRecorder(
        model,
        {
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
        },
        db_path=":memory:",
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert not df.empty
    assert "time" in df.columns
    assert "agent_id" in df.columns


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
        {"model_data": DatasetConfig(), "agent_data": DatasetConfig()},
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
    """agent_id of a numpy dataset is an integer column, as in the other recorders."""
    model = MockModel(n=3)
    recorder = SQLDataRecorder(
        model, {"numpy_data": DatasetConfig()}, db_path=":memory:"
    )

    model.step()

    df = recorder.get_table_dataframe("numpy_data")
    assert pd.api.types.is_integer_dtype(df["agent_id"])
    assert df["agent_id"].tolist() == [1, 2, 3]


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
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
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
            "model_data": DatasetConfig(),
            "agent_data": DatasetConfig(),
            "numpy_data": DatasetConfig(),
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
                "model_data": DatasetConfig(),
                "agent_data": DatasetConfig(),
                "numpy_data": DatasetConfig(),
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
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, {"model_val": 10})
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    recorder._store_dataset_snapshot("model_data", 1, [])
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT model_val FROM "model_data"').fetchall() == [(10,)]

    recorder._store_dataset_snapshot("model_data", 1, {"model_val": 20})
    recorder._store_dataset_snapshot("model_data", 2, {"model_val": 21})
    assert recorder.query('SELECT model_val FROM "model_data"').iloc[:, 0].tolist() == [
        20,
        21,
    ]
    recorder.conn.close()


def test_sql_recorder_hides_existing_output_until_first_write(tmp_path):
    """A new SQL recorder reports no rows before its first write."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, {"model_val": 10})
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    assert recorder.get_table_dataframe("model_data").empty
    assert recorder.summary()["model_data"]["rows"] == 0
    recorder.conn.close()


def test_sql_recorder_rejects_existing_table(tmp_path):
    """SQL if_exists='fail' rejects an exactly-named existing table at construction."""
    db_path = tmp_path / "runs.sqlite"
    model = Model()
    model.data_registry.track_model(model, "model_data", fields=["running"])
    first = SQLDataRecorder(
        model, {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first.collect()
    first.conn.close()

    with pytest.raises(ValueError, match="Dataset table already exists: model_data"):
        SQLDataRecorder(
            MockModel(n=1),
            {"model_data": DatasetConfig()},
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
        model, {"Model_Data": DatasetConfig()}, db_path=str(db_path), if_exists="fail"
    )
    first.collect()
    first.conn.close()

    model2 = Model(rng=42)
    model2.value = 20
    model2.data_registry.track_model(model2, "model_data", fields=["value"])
    second = SQLDataRecorder(
        model2, {"model_data": DatasetConfig()}, db_path=str(db_path), if_exists="fail"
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
        {"model_data": DatasetConfig()},
        db_path=str(tmp_path / "runs.sqlite"),
        if_exists="fail",
    )

    assert recorder.metadata["model_data"]["has_written"] is False
    recorder.conn.close()


def test_sql_recorder_ignores_unsupported_empty_snapshot(tmp_path):
    """Unsupported empty snapshots preserve existing SQL output until a write."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, {"model_val": 10})
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    recorder._store_dataset_snapshot("model_data", 1, None)

    assert recorder.metadata["model_data"]["has_written"] is False
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT model_val FROM "model_data"').fetchall() == [(10,)]
    recorder.conn.close()


def test_sql_recorder_rolls_back_failed_first_write(tmp_path, monkeypatch):
    """A failed first write preserves the previous table and metadata."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first._store_dataset_snapshot("model_data", 0, {"model_val": 10})
    first.conn.close()

    recorder = SQLDataRecorder(
        MockModel(n=1), {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    original_dataframe = pd.DataFrame

    def fail_dataframe(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(pd, "DataFrame", fail_dataframe)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        recorder._store_dataset_snapshot("model_data", 1, {"model_val": 20})
    monkeypatch.setattr(pd, "DataFrame", original_dataframe)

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
        first_model, {"model_data": DatasetConfig()}, db_path=str(db_path)
    )
    first_model.step()
    first.conn.close()

    second_model = MockModel(n=1)
    second = SQLDataRecorder(
        second_model, {"model_data": DatasetConfig()}, db_path=str(db_path)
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
        "model_data": DatasetConfig(enabled=False),
        "agent_data": DatasetConfig(enabled=True),
    }

    recorder = DataRecorder(model, config=config)
    recorder.clear()

    model.step()

    # Disabled dataset should have no data
    assert len(recorder.storage["model_data"].blocks) == 0

    # Enabled dataset should have data
    assert len(recorder.storage["agent_data"].blocks) > 0


def test_recorder_end_time_behavior():
    """Test that collection stops at end_time."""
    model = MockModel(n=5)

    config = {"model_data": DatasetConfig(interval=1, start_time=0, end_time=2)}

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

    config = {"model_data": DatasetConfig(interval=1, start_time=2)}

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
    recorder = DataRecorder(model, {"agents": DatasetConfig()})

    model.run_for(3)  # no agents left when the run ends at 3
    model.run_for(1)  # 3 is recorded again

    df = recorder.get_table_dataframe("agents")
    assert df["time"].tolist() == [0, 0, 1, 1, 2, 2]


def test_json_recorder_skips_empty_snapshots(tmp_path):
    """A snapshot taken without agents adds no row to the frame."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=0.5)
    model.data_registry.track_agents(model.agents, "agents", fields=["value"])
    recorder = JSONDataRecorder(model, {"agents": DatasetConfig()}, output_dir=tmp_path)

    model.run_for(2)

    df = recorder.get_table_dataframe("agents")
    assert df["time"].tolist() == [0, 0]
    assert df["value"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "recorder_class", [JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder]
)
def test_empty_recording_has_time_column(tmp_path, recorder_class):
    """A dataset with nothing recorded gives an empty frame with a time column."""
    model = MockModel(n=2)
    kwargs = {} if recorder_class is SQLDataRecorder else {"output_dir": tmp_path}
    recorder = recorder_class(
        model, {"model_data": DatasetConfig(start_time=10)}, **kwargs
    )

    model.run_for(2)

    df = recorder.get_table_dataframe("model_data")
    assert df.empty
    assert df.columns.tolist() == ["time"]
    if recorder_class is SQLDataRecorder:
        recorder.conn.close()


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_run_ended(tmp_path, recorder_class):
    """A run ending between scheduled collections records nothing at the end time."""
    model = MockModel()

    # Setup kwargs based on recorder type (file paths vs memory)
    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLDataRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(
        model, config={"model_data": DatasetConfig(interval=2)}, **kwargs
    )

    model.run_for(3.0)

    df = recorder.get_table_dataframe("model_data")
    times = df["time"].tolist()

    assert times == [0.0, 2.0]
    assert 3.0 not in times

    model.run_for(1.0)

    df = recorder.get_table_dataframe("model_data")
    times = df["time"].tolist()

    assert times == [0.0, 2.0, 4.0]
    assert df.loc[df["time"] == 4.0, "model_val"].iloc[0] == 0

    # Check for disabled dataset
    model = MockModel()
    recorder = DataRecorder(
        model, config={"model_data": DatasetConfig(interval=2, enabled=False)}
    )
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
        model, config={"model_data": DatasetConfig(interval=5)}, **kwargs
    )

    model.run_for(stop_time)

    assert recorder.get_table_dataframe("model_data")["time"].tolist() == expected


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_run_ended_records_nothing_when_user_disables_dataset(tmp_path, recorder_class):
    """An explicit enabled=False records nothing, run end included."""
    model = MockModel()

    kwargs = {}
    if recorder_class in [JSONDataRecorder, ParquetDataRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLDataRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(
        model,
        config={"model_data": DatasetConfig(interval=5, end_time=13, enabled=False)},
        **kwargs,
    )

    model.run_for(12)

    assert recorder.get_table_dataframe("model_data").empty


def test_numpy_agent_dataset_agent_id_dtype():
    """Test that agent_id is stored as integer for numpy datasets in both recorders."""
    pytest.importorskip("pyarrow")
    model = MockModel(n=3)
    recorder = DataRecorder(model, {"numpy_data": DatasetConfig()})
    model.step()
    df = recorder.get_table_dataframe("numpy_data")
    assert pd.api.types.is_integer_dtype(df["agent_id"])
    assert list(df["agent_id"]) == [1, 2, 3]

    with tempfile.TemporaryDirectory() as temp_dir:
        model2 = MockModel(n=3)
        parquet_recorder = ParquetDataRecorder(
            model2, {"numpy_data": DatasetConfig()}, output_dir=temp_dir
        )
        model2.step()
        df_parquet = parquet_recorder.get_table_dataframe("numpy_data")
        assert pd.api.types.is_integer_dtype(df_parquet["agent_id"])
        assert list(df_parquet["agent_id"]) == [1, 2, 3]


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
        model, {"state": DatasetConfig(start_time=10, interval=5)}, **kwargs
    )

    getattr(model, run_method)(stop_time)

    data = recorder.get_table_dataframe("state")
    if stop_time < 10:
        assert data.empty
        assert recorder.configs["state"]._last_collection == -1
    else:
        assert data["time"].tolist() == [10]
        assert data["value"].tolist() == [4]


@pytest.mark.parametrize("run_method", ["run_for", "run_until"])
def test_run_ended_before_start_can_resume(run_method):
    """A run ending during warmup must not prevent later scheduled collection."""
    model = Model(rng=3)
    model.value = 4
    model.data_registry.track_model(model, "state", fields=["value"])
    recorder = DataRecorder(model, {"state": DatasetConfig(start_time=10, interval=5)})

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
        ({"interval": 0.5, "end_time": 0.7}, 0, [0.0]),  # time steps over 0.5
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
    recorder = recorder_class(model, {"state": DatasetConfig(**config)}, **kwargs)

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

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2, 3]
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_overwrite_keeps_recorded_rows(recorder_cls, tmp_path):
    """An overwrite never deletes the recorded rows of an append-only dataset."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(2)
    model.recorder._record_dataset("events", model.time, is_overwrite=True)

    df = model.recorder.get_table_dataframe("events")
    assert list(df["what"]) == [1, 2]
    assert list(df["what"]) == list(df["time"])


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
    recorder = SQLDataRecorder(model, {"agents": DatasetConfig()}, db_path=db_path)
    try:
        model.run_for(1)
        assert recorder.get_table_dataframe("agents")["time"].tolist() == [0, 1]
        agent.remove()
        model.run_for(1)  # overwrite the previous run-end snapshot with no agents
        assert recorder.get_table_dataframe("agents")["time"].tolist() == [0]
    finally:
        recorder.conn.close()

    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute('SELECT time FROM "agents"').fetchall()
    assert rows == [(0.0,)]


@pytest.mark.parametrize("storage", ["list", "dict", "numpy"])
@pytest.mark.parametrize("failure", ["conversion", "insert"])
def test_sql_failed_overwrite_preserves_previous_snapshot(
    tmp_path, storage, failure, monkeypatch
):
    """A failed replacement rolls back its delete, including after reopening."""
    model = Model()

    class TrackedAgent(Agent):
        pass

    if storage == "numpy":
        model.data_registry.track_agents_numpy(TrackedAgent, "state", fields="value")
    else:
        model.value = 1
        model.data_registry.track_model(model, "state", fields="value")
    db_path = tmp_path / "snapshots.db"
    recorder = SQLDataRecorder(model, db_path=db_path)
    recorder._initialize_dataset_storage("state", None)
    if storage == "numpy":
        agent = TrackedAgent(model)
        agent.value = 1
        original = np.array([[1.0]])
    elif storage == "list":
        original = [{"value": 1}]
    else:
        original = {"value": 1}
    recorder._store_dataset_snapshot("state", 0, original)
    recorder._store_dataset_snapshot("state", 1, original)
    bad_value = object()
    data = {
        "list": [{"value": bad_value}],
        "dict": {"value": bad_value},
        "numpy": np.array([[bad_value]], dtype=object),
    }[storage]
    try:

        def fail_conversion(*args, **kwargs):
            raise ValueError("snapshot conversion failed")

        if failure == "conversion":
            monkeypatch.setattr(pd, "DataFrame", fail_conversion)
            error = ValueError
        else:
            error = (sqlite3.Error, pd.errors.DatabaseError)
        with pytest.raises(error):
            recorder._store_dataset_snapshot("state", 1, data, is_overwrite=True)
        assert not recorder.conn.in_transaction
        assert recorder.conn.execute('SELECT time, value FROM "state"').fetchall() == [
            (0.0, 1.0),
            (1.0, 1.0),
        ]
    finally:
        recorder.conn.close()
        model.data_registry.close()
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute('SELECT time, value FROM "state"').fetchall() == [
            (0.0, 1.0),
            (1.0, 1.0),
        ]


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

    df = recorder.get_table_dataframe("charge")
    assert df["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert df["charge"].tolist() == [100.0, 99.0, 98.0, 97.0]


@pytest.mark.parametrize("recorder_first", [True, False])
def test_event_scheduled_by_time_advancing_handler_is_recorded(recorder_first):
    """An event scheduled at the current time from a TIME_ADVANCING handler is recorded.

    The event runs after the first announcement at that time, so the model
    announces again before time moves on and the recorder replaces its sample.
    This holds whichever handler subscribed first.
    """
    from mesa.experimental.mesa_signals import ModelSignals  # noqa: PLC0415

    class Counter(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.value = 0
            self.scheduled_at = set()

        def increase(self):
            self.value += 10

        def on_advancing(self, signal):
            # schedule one extra event at the current time, once per time
            if self.time not in self.scheduled_at:
                self.scheduled_at.add(self.time)
                self.schedule_event(self.increase, at=self.time)

    model = Counter()
    model.data_registry.track_model(model, "state", fields=["value"])
    if recorder_first:
        recorder = DataRecorder(model, {"state": DatasetConfig()})
        model.observe("model", ModelSignals.TIME_ADVANCING, model.on_advancing)
    else:
        model.observe("model", ModelSignals.TIME_ADVANCING, model.on_advancing)
        recorder = DataRecorder(model, {"state": DatasetConfig()})

    model.run_for(2)

    df = recorder.get_table_dataframe("state")
    # times 0 and 1 include the extra event; time 2 is the end of the run, where
    # time doesn't advance further, so no extra event is scheduled there
    assert df["time"].tolist() == [0.0, 1.0, 2.0]
    assert df["value"].tolist() == [10, 20, 20]


@pytest.mark.parametrize("existing_file", [False, True])
def test_json_save_encoding_failure_keeps_existing_file(tmp_path, existing_file):
    """A value that cannot be encoded fails before the destination is opened."""
    model = Model()
    model.value = 1
    model.data_registry.track_model(model, "state", fields=["value"])
    recorder = JSONDataRecorder(model, {"state": DatasetConfig()}, output_dir=tmp_path)
    model.step()
    destination = tmp_path / "state.json"
    if existing_file:
        recorder.save_to_json()
        original = destination.read_bytes()
    model.value = object()
    model.step()

    with pytest.raises(TypeError):
        recorder.save_to_json()

    if existing_file:
        assert destination.read_bytes() == original
    else:
        assert not destination.exists()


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
            kind, model, tmp_path, config={"agents": DatasetConfig()}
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
            _recorder_for(kind, model, tmp_path, config={"foreign": DatasetConfig()})
        return

    recorder = _recorder_for(kind, model, tmp_path)
    with pytest.raises(ValueError, match="not in this model's data registry"):
        _record_through(recorder, foreign, entry)

    assert "foreign" not in recorder.configs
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
        {"agent_data": DatasetConfig()},
        output_dir=tmp_path,
    )

    assert recorder.summary()["agent_data"]["rows"] == 0

    model.run_for(2)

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

    assert recorder.summary()["agent_data"]["rows"] == 400

    recorder.clear("agent_data")

    assert recorder.summary()["agent_data"]["rows"] == 0


def _mutables_model(recorder_cls):
    """Return a model whose mutable fields change on every step."""

    class MutableModel(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.history = [0]
            self.counts = {"n": 0}
            self.nested = {"values": [0]}
            self.arr = np.array([0.0, 0.0])
            self.scalar = 0.0
            self.label = "start"
            self.recorder = recorder_cls(self)
            for name in ("history", "counts", "nested", "arr", "scalar", "label"):
                self.data_registry.track_model(self, name, name).record(
                    self.recorder, configuration=DatasetConfig(start_time=0, interval=1)
                )

        def step(self):
            self.history.append(len(self.history))
            self.counts["n"] += 1
            self.nested["values"].append(1)
            self.arr[0] += 1
            self.scalar += 1

    return MutableModel()


@pytest.mark.parametrize("recorder_cls", [DataRecorder, JSONDataRecorder])
def test_model_level_mutables_are_recorded_by_value(recorder_cls):
    """Each row holds the mutable field as it was at that step, not at the end."""
    model = _mutables_model(recorder_cls)
    model.run_for(3)

    history = model.recorder.get_table_dataframe("history")["history"].tolist()
    assert history == [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]

    counts = model.recorder.get_table_dataframe("counts")["counts"].tolist()
    assert counts == [{"n": 0}, {"n": 1}, {"n": 2}, {"n": 3}]

    nested = model.recorder.get_table_dataframe("nested")["nested"].tolist()
    assert nested == [
        {"values": [0]},
        {"values": [0, 1]},
        {"values": [0, 1, 1]},
        {"values": [0, 1, 1, 1]},
    ]

    arrays = model.recorder.get_table_dataframe("arr")["arr"].tolist()
    assert [array.tolist() for array in arrays] == [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
    ]

    # Immutable values are stored as they are, and still change per step where
    # the model changes them.
    scalars = model.recorder.get_table_dataframe("scalar")["scalar"].tolist()
    assert scalars == [0.0, 1.0, 2.0, 3.0]
    labels = model.recorder.get_table_dataframe("label")["label"].tolist()
    assert labels == ["start"] * 4


def test_immutable_values_are_not_copied():
    """A value that cannot change later is stored as the same object."""
    assert _copy_value("text") == "text"
    assert _copy_value(3) == 3
    assert _copy_value(None) is None
    assert _copy_value((1, 2)) == (1, 2)

    value = [1, 2]
    copied = _copy_value(value)
    assert copied == value
    assert copied is not value
