"""Tests for Recorders."""

import gc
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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mesa.agent import Agent
from mesa.experimental.data_collection import (
    BaseState,
    JSONRecorder,
    ParquetRecorder,
    Recorder,
    RecordingPolicy,
    SQLRecorder,
)
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model
from mesa.time import Schedule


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

        self.states.track_model("model_data", fields=["model_val"])

        self.states.track_agents_numpy(
            MockAgent, "numpy_data", fields=["value", "other_value"], n=n, dtype=float
        )
        agents = MockAgent.create_agents(self, n, list(range(n)))

        self.states.track_agents(agents, "agent_data", fields=["value"])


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
    assert Recorder(model, window_size=100).window_size == 100
    assert Recorder(model, window_size=None).window_size is None

    for bad in (0, -10):
        with pytest.raises(ValueError, match="window_size"):
            Recorder(model, window_size=bad)


def test_record_takes_a_policy_or_its_arguments():
    """The policy of a dataset is a RecordingPolicy or built from its arguments."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    policy = RecordingPolicy(interval=3, start_time=10)

    from_policy = recorder.record(model.states["model_data"], policy=policy)
    from_arguments = recorder.record(
        model.states["agent_data"], interval=2, start_time=5
    )
    default = recorder.record(model.states["numpy_data"])

    assert from_policy.policy is policy
    assert from_arguments.policy == RecordingPolicy(interval=2, start_time=5)
    assert default.policy == RecordingPolicy()


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"policy": RecordingPolicy(), "interval": 2}, TypeError, "either a policy"),
        ({"policy": {"interval": 2}}, TypeError, "must be a RecordingPolicy"),
        ({"policy": 7}, TypeError, "must be a RecordingPolicy"),
        ({"every": 2}, TypeError, "every"),
        ({"interval": 0}, ValueError, "interval"),
    ],
)
def test_refused_policy_records_nothing(kwargs, error, match):
    """A wrong policy raises at once, and the state can still be recorded after it."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    state = model.states["model_data"]

    with pytest.raises(error, match=match):
        recorder.record(state, **kwargs)

    assert not recorder.datasets
    recorder.record(state)


def test_base_recorder_enable_disable_dataset():
    """Test enabling and disabling datasets."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorder.record(model.states["model_data"])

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
    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.clear()

    # Manually trigger collection
    recorder.record_now()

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
    recorder = Recorder(model)
    recorder.record(model.states["agent_data"])
    recorder.clear()

    recorder.record_now()
    recorder.record_now()
    recorder.record_now()

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 1

    df = recorder.datasets["agent_data"].to_pandas()
    assert (df["time"] == model.time).sum() == 5  # 5 agents, one snapshot


def test_base_recorder_manual_collect_distinct_times_append():
    """collect() calls at genuinely different times still each append."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorder.record(model.states["agent_data"])
    recorder.clear()

    recorder.record_now()
    model.step()
    recorder.record_now()
    model.step()
    recorder.record_now()

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 3


def test_manual_collect_before_start_time_keeps_the_schedule():
    """collect() before start_time records once and leaves the schedule at start_time."""
    model = Model(rng=3)
    model.value = 4
    model.states.track_model("state", fields=["value"])
    recorder = Recorder(model)
    recorder.record(model.states["state"], start_time=10, interval=5)

    recorder.record_now()
    model.run_for(12)

    assert recorder.datasets["state"].to_pandas()["time"].tolist() == [0.0, 10.0]


def test_datasets_by_name():
    """A recorder gives its datasets by name, equal to those record returned."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorded = {
        name: recorder.record(model.states[name])
        for name in ("model_data", "agent_data", "numpy_data")
    }

    model.step()

    assert recorder.datasets == recorded
    assert all(len(dataset.to_pandas()) > 0 for dataset in recorded.values())
    with pytest.raises(TypeError):
        recorder.datasets["model_data"] = recorded["agent_data"]


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_dataset_follows_the_recording(tmp_path, recorder_class):
    """A dataset can be read before, during and after a run, as Arrow and pandas."""
    model = Model(rng=1)
    model.value = 1
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONRecorder, ParquetRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    dataset = recorder.record(model.states.track_model("state", "value"), interval=2)

    assert dataset.name == "state"
    assert dataset.to_pandas().columns.tolist() == ["time", "value"]
    assert len(dataset.to_pandas()) == 0
    model.run_for(3)
    assert dataset.to_pandas()["time"].tolist() == [0.0, 2.0]
    model.run_for(1)
    model.stop()

    table = dataset.to_arrow()
    assert isinstance(table, pa.Table)
    assert table.to_pydict() == {"time": [0.0, 2.0, 4.0], "value": [1, 1, 1]}
    pd.testing.assert_frame_equal(table.to_pandas(), dataset.to_pandas())


def test_dataset_keeps_its_recorder():
    """The returned dataset is enough to keep recording."""
    model = MockModel(n=2)
    dataset = Recorder(model).record(model.states["model_data"])
    model.run_for(3)
    assert dataset.to_pandas()["time"].tolist() == [0.0, 1.0, 2.0]


class LayerState(BaseState):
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
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_custom_dataset_is_recorded_by_every_recorder(tmp_path, recorder_class):
    """A dataset defined outside Mesa only needs to build its columns.

    The layer changes in place, so this also checks that a snapshot doesn't
    share memory with the array it was built from.
    """
    model = GrowingLayer()
    layer = LayerState("layer", model.layer)
    model.states.add_state(layer)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONRecorder, ParquetRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["layer"])
    model.run_for(2)
    model.stop()

    df = recorder.datasets["layer"].to_pandas()
    assert list(df.columns) == ["time", "x", "y", "value"]
    assert len(df) == 27
    assert df["value"].tolist() == [
        value + 10 * step for step in range(3) for value in np.arange(9.0)
    ]


def test_dataset_without_collect_columns_fails_when_created():
    """A subclass that doesn't build its columns can't be created."""

    class Incomplete(BaseState):
        pass

    with pytest.raises(TypeError, match="abstract"):
        Incomplete("incomplete", fields="value")


def test_recorder_refuses_a_state_without_take_snapshot():
    """An object that can't give a snapshot is refused when it is recorded."""
    model = Model()
    state = CustomDataType("test")
    state.name = "custom"
    model.states.add_state(state)
    with pytest.raises(TypeError, match="take_snapshot"):
        Recorder(model).record(state)


def test_recorder_empty_numpy_array():
    """Test storing empty numpy array."""
    model = MockModel(n=0)  # No agents
    recorder = Recorder(model)
    recorder.record(model.states["numpy_data"])
    recorder.clear()

    # Try to collect with empty array
    model.step()

    # Should handle gracefully
    df = recorder.datasets["numpy_data"].to_pandas()
    assert len(df) == 0


def test_recorder_empty_list():
    """Test storing empty list (no agents)."""
    model = Model()
    recorder = Recorder(model)
    recorder.clear()

    # Track agents but with no agents
    recorder.record(
        model.states.track_agents(model.agents, "empty_agents", fields=["value"])
    )

    model.step()

    df = recorder.datasets["empty_agents"].to_pandas()
    assert len(df) == 0


def test_recorder_window_eviction_numpy():
    """Test window eviction bookkeeping for numpy arrays."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["numpy_data"])
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["numpy_data"]
    assert len(storage.blocks) == 2


def test_recorder_window_eviction_list():
    """Test window eviction bookkeeping for list data."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["agent_data"])
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 2


def test_recorder_window_eviction_dict():
    """Test window eviction bookkeeping for dict data."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["model_data"])
    recorder.clear()

    # Fill window
    model.step()  # 1
    model.step()  # 2
    model.step()  # 3 - should evict first

    storage = recorder.storage["model_data"]

    assert len(storage.blocks) == 2

    df = recorder.datasets["model_data"].to_pandas()
    assert len(df) == 2
    assert "model_val" in df.columns
    assert "time" in df.columns

    first_block = storage.blocks[0]
    assert isinstance(first_block, tuple)
    assert len(first_block) == 2

    _time, snapshot = first_block
    assert snapshot.schema.names == ["time", "model_val"]


def test_recorder_clear_nonexistent_dataset():
    """Test clearing nonexistent dataset raises KeyError."""
    model = MockModel(n=5)
    recorder = Recorder(model)

    with pytest.raises(KeyError):
        recorder.clear("nonexistent")


def test_recorder_clear_single_dataset():
    """Test clearing specific dataset."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])

    model.step()

    # Clear only model_data
    recorder.clear("model_data")

    assert len(recorder.storage["model_data"].blocks) == 0
    assert recorder.storage["model_data"].total_rows == 0
    assert recorder.storage["model_data"].estimated_size_bytes == 0

    # Other datasets should still have data
    assert len(recorder.storage["agent_data"].blocks) > 0


def test_recorder_clear_all_datasets():
    """Test clearing all datasets."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.record(model.states["numpy_data"])

    model.step()

    # Clear all
    recorder.clear()

    for name in recorder.storage:
        assert len(recorder.storage[name].blocks) == 0
        assert recorder.storage[name].total_rows == 0
        assert recorder.storage[name].estimated_size_bytes == 0


def test_nonexistent_dataset():
    """A name that is not recorded raises a KeyError."""
    model = MockModel(n=5)
    recorder = Recorder(model)

    with pytest.raises(KeyError):
        recorder.datasets["nonexistent"].to_pandas()


def test_empty_dataset_has_the_columns():
    """A dataset without rows still has the columns of its state."""
    model = MockModel(n=5)
    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record_now()
    recorder.clear()

    df = recorder.datasets["model_data"].to_pandas()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "model_val" in df.columns
    assert "time" in df.columns


def test_json_recorder_numpy_types():
    """Test JSONRecorder handles numpy types in custom encoder."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])

        model.step()
        df = recorder.datasets["numpy_data"].to_pandas()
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

    recorder = JSONRecorder(MockModel(n=1), output_dir=tmp_path)
    recorder.record(recorder.model.states["model_data"])
    assert json.loads(filepath.read_text())[0]["data"]["model_val"] == 10

    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[20]))
    recorder.save_to_json()

    saved = json.loads(filepath.read_text())
    assert saved == [{"time": 1, "data": [{"model_val": 20}]}]


@pytest.mark.parametrize("recorder_class", [JSONRecorder, ParquetRecorder])
def test_file_recorders_reject_existing_output(tmp_path, recorder_class):
    """File recorders can refuse to record to a file that exists."""
    pytest.importorskip("pyarrow") if recorder_class is ParquetRecorder else None
    suffix = "json" if recorder_class is JSONRecorder else "parquet"
    (tmp_path / f"model_data.{suffix}").touch()

    model = MockModel(n=1)
    recorder = recorder_class(model, output_dir=tmp_path, if_exists="fail")
    with pytest.raises(ValueError, match="already exists"):
        recorder.record(model.states["model_data"])


@pytest.mark.parametrize(
    ("recorder_class", "suffix", "storage_attributes"),
    [
        (JSONRecorder, "json", ("data",)),
        (
            ParquetRecorder,
            "parquet",
            ("buffers", "_buffered_rows", "_has_written"),
        ),
        (SQLRecorder, "sqlite", ("metadata",)),
    ],
)
def test_refused_recording_preserves_existing_output(
    tmp_path, recorder_class, suffix, storage_attributes
):
    """A storage collision leaves a live recorder unchanged."""
    model = MockModel(n=1)
    model.model_val = 10
    state = model.states["model_data"]
    path = tmp_path / f"model_data.{suffix}"
    storage_options = (
        {"db_path": str(path)}
        if recorder_class is SQLRecorder
        else {"output_dir": tmp_path}
    )

    original = recorder_class(model, **storage_options)
    original.record(model.states["model_data"])
    original.record_now()
    assert original.datasets["model_data"].to_pandas()["model_val"].tolist() == [10]
    if recorder_class is JSONRecorder:
        original.save_to_json()
    before = path.read_bytes()

    recorder = recorder_class(model, if_exists="fail", **storage_options)
    model.model_val = 99
    for _ in range(2):
        with pytest.raises(ValueError, match="already exists"):
            recorder.record(state)

    recorder.record_now()
    assert recorder.datasets == {}
    if recorder_class is JSONRecorder:
        recorder.save_to_json()
    assert path.read_bytes() == before
    assert all(not getattr(recorder, attr) for attr in storage_attributes)

    valid_dataset = model.states.track_model("other_data", fields=["model_val"])
    recorder.record(valid_dataset)
    recorder.record_now()
    assert set(recorder.datasets) == {"other_data"}
    other = recorder.datasets["other_data"].to_pandas()
    assert other["model_val"].tolist() == [99]
    if recorder_class is SQLRecorder:
        assert original.datasets["model_data"].to_pandas().to_dict("records") == [
            {"time": 0.0, "model_val": 10}
        ]
    else:
        if recorder_class is JSONRecorder:
            recorder.save_to_json()
        assert path.read_bytes() == before


@pytest.mark.parametrize("recorder_class", [JSONRecorder, ParquetRecorder, SQLRecorder])
def test_recorders_reject_invalid_if_exists(tmp_path, recorder_class):
    """All persistent recorders validate the output policy."""
    kwargs = (
        {"db_path": str(tmp_path / "data.sqlite")}
        if recorder_class is SQLRecorder
        else {"output_dir": tmp_path}
    )
    with pytest.raises(ValueError, match="if_exists"):
        recorder_class(MockModel(n=1), if_exists="append", **kwargs)


def test_json_recorder_numpy_dataset_keeps_agent_ids_and_field_names(tmp_path):
    """A numpy dataset is stored as named values per agent, as in the other recorders."""
    model = MockModel(n=3)
    recorder = JSONRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["numpy_data"])

    model.step()

    df = recorder.datasets["numpy_data"].to_pandas()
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
    recorder = JSONRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["numpy_data"])
    recorder.record_now()

    # Removing agent 1 moves agent 4's row into row 0 (swap-with-last).
    next(agent for agent in model.agents if agent.unique_id == 1).remove()

    # Advance to a distinct time so the second collect() below isn't an
    # overwrite of the first. Auto-collection is disabled across the step so
    # it doesn't fire its own snapshot at the old time and clobber "before".
    recorder.disable_dataset("numpy_data")
    model.step()
    recorder.enable_dataset("numpy_data")
    recorder.record_now()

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
    """Test JSONRecorder clear functionality."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])

        model.step()
        recorder.save_to_json()

        # Clear specific dataset
        recorder.clear("model_data")
        df = recorder.datasets["model_data"].to_pandas()
        assert df.empty

        # Clear All: the datasets stay registered and are empty, like the other recorders
        recorder.clear()
        assert recorder.datasets["agent_data"].to_pandas().empty


def test_json_recorder_keeps_recording_after_clear():
    """Recording continues after clear(), instead of raising on the next step."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])

        model.step()
        recorder.clear()
        model.step()
        model.step()

        assert not recorder.datasets["model_data"].to_pandas().empty


def test_json_recorder_clear_nonexistent_dataset():
    """Clearing an unknown dataset raises KeyError, like the other recorders."""
    with tempfile.TemporaryDirectory() as temp_dir:
        recorder = JSONRecorder(MockModel(n=2), output_dir=temp_dir)
        recorder.record(recorder.model.states["model_data"])

        with pytest.raises(KeyError, match="nonexistent"):
            recorder.clear("nonexistent")


def test_json_recorder_keeps_only_the_last_window_size_snapshots(tmp_path):
    """window_size bounds the snapshots JSONRecorder keeps, as in Recorder."""
    model = MockModel(n=2)
    recorder = JSONRecorder(model, output_dir=tmp_path, window_size=2)
    recorder.record(model.states["model_data"])
    memory = Recorder(model, window_size=2)
    memory.record(model.states["model_data"])

    model.run_for(4)
    model.stop()

    assert [time for time, _ in recorder.data["model_data"]] == [3.0, 4.0]
    assert (
        list(recorder.datasets["model_data"].to_pandas()["time"])
        == list(memory.datasets["model_data"].to_pandas()["time"])
        == [3.0, 4.0]
    )

    recorder.save_to_json()
    with open(tmp_path / "model_data.json") as f:
        assert [snap["time"] for snap in json.load(f)] == [3.0, 4.0]


def test_json_recorder_summary():
    """Test JSONRecorder summary."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)

        model.step()

        summary = recorder.summary()
        assert "datasets" in summary
        assert "output_dir" in summary


def test_parquet_recorder_buffer_and_flush():
    """Test ParquetRecorder buffer and flush mechanisms."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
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
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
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
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.buffer_size = 1
        recorder.clear()

        # First write
        model.step()

        # Second write (should append)
        model.step()

        df = recorder.datasets["model_data"].to_pandas()
        assert len(df) >= 2


@pytest.mark.parametrize("directory", ["plain", "scenario=baseline", "model_val=1"])
def test_parquet_recorder_ignores_partition_keys_in_path(tmp_path, directory):
    """Directory names must not add or override columns on read or rewrite."""
    model = MockModel(n=1)
    output_dir = tmp_path / directory
    recorder = ParquetRecorder(model, output_dir=output_dir)
    recorder.record(model.states["model_data"])

    model.step()
    recorder.record_now()
    recorder.datasets["model_data"].to_pandas()  # Flush both times to disk.

    model.model_val = 42
    recorder.record_now()  # Replace the snapshot at time 1.
    df = recorder.datasets["model_data"].to_pandas()

    expected = pa.table({"time": [0.0, 1.0], "model_val": [0, 42]})
    assert pq.read_schema(output_dir / "model_data.parquet") == expected.schema
    pd.testing.assert_frame_equal(df, expected.to_pandas())


def test_parquet_recorder_replaces_existing_file_on_first_write(tmp_path):
    """The first write replaces an old file, then later writes append."""
    pytest.importorskip("pyarrow")
    filepath = tmp_path / "model_data.parquet"
    pd.DataFrame([{"time": 0, "model_val": 10}]).to_parquet(filepath)

    recorder = ParquetRecorder(MockModel(n=1), output_dir=tmp_path)
    recorder.record(recorder.model.states["model_data"])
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
    recorder = ParquetRecorder(MockModel(n=1), output_dir=tmp_path)
    recorder.record(recorder.model.states["model_data"])
    assert recorder.datasets["model_data"].to_pandas().empty
    assert recorder.summary()["model_data"]["rows"] == 0


def test_parquet_recorder_get_nonexistent_dataset():
    """Test getting nonexistent dataset from parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)

        with pytest.raises(KeyError):
            recorder.datasets["nonexistent"].to_pandas()


def test_parquet_recorder_get_nonexistent_file():
    """Test getting dataset when file doesn't exist."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.clear()

        # Didn't step, so no data written
        df = recorder.datasets["model_data"].to_pandas()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


def test_parquet_recorder_clear_nonexistent():
    """Test clearing nonexistent dataset."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)

        with pytest.raises(KeyError):
            recorder.clear("nonexistent")


def test_parquet_recorder_summary_with_files():
    """Test summary with existing parquet files."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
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
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.clear()

        summary = recorder.summary()

        assert summary["model_data"]["size_mb"] == 0
        assert summary["model_data"]["rows"] == 0


def test_parquet_recorder_cleanup_on_delete():
    """Test that deleting the recorder writes its buffers."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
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
        from mesa.experimental.data_collection import ParquetRecorder

        # Not imported yet, as with older pandas: the write at exit must not need it
        sys.modules.pop("concurrent.futures.thread", None)

        class Walker(Agent):
            value = 1

        model = Model(rng=1)
        Walker.create_agents(model, 3)
        model.states.track_agents(model.agents, "agents", fields=["value"])
        recorder = ParquetRecorder(model)
        recorder.record(model.states["agents"])
        model.run_for(10)
        model.stop()
    """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

    df = pd.read_parquet(tmp_path / "agents.parquet")
    assert df["time"].tolist() == [t for t in range(11) for _ in range(3)]


def test_parquet_recorder_dict_data_storage():
    """Test storing dict data (model data) in parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.buffer_size = 1
        recorder.clear()

        model.step()

        # Check dict was stored correctly
        df = recorder.datasets["model_data"].to_pandas()
        assert "model_val" in df.columns
        assert "time" in df.columns


def test_parquet_recorder_list_data_storage():
    """Test storing list data (agent data) in parquet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.clear()

        model.step()
        recorder.record_now()  # force collect after step

        # Check list was stored correctly
        df = recorder.datasets["agent_data"].to_pandas()
        assert "value" in df.columns
        assert "time" in df.columns
        assert len(df) == 10


def test_sql_recorder_store_empty_numpy():
    """Test SQL recorder with empty numpy array."""
    model = MockModel(n=0)  # No agents
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.record(model.states["numpy_data"])

    model.step()

    # Should handle gracefully
    df = recorder.datasets["numpy_data"].to_pandas()
    assert len(df) == 0


def test_sql_recorder_store_empty_list():
    """Test SQL recorder with empty list."""
    model = Model()

    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(
        model.states.track_agents(model.agents, "empty_agents", fields=["value"])
    )

    model.step()

    # Should handle gracefully (no table created)
    df = recorder.datasets["empty_agents"].to_pandas()
    assert len(df) == 0


def test_sql_recorder_field_name_with_double_quote():
    """A field name containing a double quote is escaped in SQL identifiers."""
    model = Model()
    MockAgent.create_agents(model, 2, [1.0, 2.0])
    for agent in model.agents:
        setattr(agent, 'siz"e', 3)
    state = model.states.track_agents(model.agents, "weird", ["value", 'siz"e'])

    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(state)
    recorder.record_now()

    df = recorder.datasets["weird"].to_pandas()
    assert sorted(df["value"].tolist()) == [1.0, 2.0]
    assert df['siz"e'].tolist() == [3, 3]
    assert recorder.summary()["weird"]["rows"] == 2
    recorder.clear("weird")
    assert len(recorder.datasets["weird"].to_pandas()) == 0


def test_sql_recorder_numpy_with_time_column():
    """Test SQL recorder with Numpy data."""
    model = MockModel(n=2)
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.record(model.states["numpy_data"])

    model.step()

    df = recorder.datasets["numpy_data"].to_pandas()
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
    model.states.track_model("model_data", fields=["households", "label"])
    model.states.track_agents(
        model.agents, "agent_data", fields=["age", "zip_code", "income"]
    )
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])

    model.step()

    agent_df = recorder.datasets["agent_data"].to_pandas()
    assert agent_df["zip_code"].tolist() == ["01123"]
    assert pd.api.types.is_integer_dtype(agent_df["unique_id"])
    assert pd.api.types.is_integer_dtype(agent_df["age"])
    assert pd.api.types.is_float_dtype(agent_df["income"])

    model_df = recorder.datasets["model_data"].to_pandas()
    assert model_df["label"].tolist() == ["007"]
    assert pd.api.types.is_integer_dtype(model_df["households"])


def test_sql_recorder_numpy_agent_id_is_integer():
    """unique_id of a numpy dataset is an integer column, as in the other recorders."""
    model = MockModel(n=3)
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["numpy_data"])

    model.step()

    df = recorder.datasets["numpy_data"].to_pandas()
    assert pd.api.types.is_integer_dtype(df["unique_id"])
    assert df["unique_id"].tolist() == [1, 2, 3]


def test_sql_recorder_get_nonexistent_dataset():
    """Test getting nonexistent dataset."""
    model = MockModel(n=5)
    recorder = SQLRecorder(model, db_path=":memory:")

    with pytest.raises(KeyError):
        recorder.datasets["nonexistent"].to_pandas()


def test_sql_recorder_get_empty_dataset():
    """Test getting dataset when table not created."""
    model = MockModel(n=5)
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.record(model.states["numpy_data"])
    recorder.clear("model_data")

    df = recorder.datasets["model_data"].to_pandas()
    assert len(df) == 0

    model.step()
    recorder.clear()
    df = recorder.datasets["model_data"].to_pandas()
    assert len(df) == 0


def test_sql_recorder_clear_nonexistent():
    """Test clearing nonexistent dataset."""
    model = MockModel(n=5)
    recorder = SQLRecorder(model, db_path=":memory:")

    with pytest.raises(KeyError):
        recorder.clear("nonexistent")


def test_sql_recorder_summary_no_tables():
    """Test summary when tables not created."""
    model = MockModel(n=5)
    recorder = SQLRecorder(model, db_path=":memory:")
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.record(model.states["numpy_data"])
    recorder.record_now()
    summary = recorder.summary()

    assert summary["model_data"]["rows"] == 1


def test_sql_recorder_cleanup_on_delete():
    """Test connection cleanup on __del__."""
    model = MockModel(n=5)
    recorder = SQLRecorder(model, db_path=":memory:")

    conn = recorder.conn

    # Delete recorder
    del recorder

    # Connection should be closed (this will raise an error)
    with pytest.raises(Exception):
        conn.execute("SELECT 1")


def test_sql_recorder_closes_from_another_thread():
    """__del__ closes the connection even when gc runs it in another thread."""
    recorder = SQLRecorder(MockModel(n=5))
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
        recorder = SQLRecorder(model, db_path=db_path)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])

        model.step()

        df = recorder.datasets["model_data"].to_pandas()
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
    first = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    first.record(first.model.states["model_data"])
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    recorder.record(recorder.model.states["model_data"])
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
    first = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    first.record(first.model.states["model_data"])
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    recorder.record(recorder.model.states["model_data"])
    assert recorder.datasets["model_data"].to_pandas().empty
    assert recorder.summary()["model_data"]["rows"] == 0
    recorder.conn.close()


def test_sql_recorder_rejects_existing_table(tmp_path):
    """SQL if_exists='fail' refuses to record to an existing table with exactly that name."""
    db_path = tmp_path / "runs.sqlite"
    model = Model()
    model.value = 1
    model.states.track_model("model_data", fields=["value"])
    first = SQLRecorder(model, db_path=str(db_path))
    first.record(model.states["model_data"])
    first.record_now()
    first.conn.close()

    second = SQLRecorder(model, db_path=str(db_path), if_exists="fail")
    with pytest.raises(ValueError, match="Dataset table already exists: model_data"):
        second.record(model.states["model_data"])


def test_sql_recorder_fail_mode_casing_variant_fails_on_first_write(tmp_path):
    """In 'fail' mode a casing-variant table is not dropped on first write.

    Like pandas' to_sql(if_exists='fail'), the exact-name check misses a
    table created under different casing, but the first write must then
    fail with OperationalError instead of silently dropping the old table.
    """
    db_path = tmp_path / "runs.sqlite"
    model = Model(rng=42)
    model.value = 10
    model.states.track_model("Model_Data", fields=["value"])
    first = SQLRecorder(model, db_path=str(db_path), if_exists="fail")
    first.record(model.states["Model_Data"])
    first.record_now()
    first.conn.close()

    model2 = Model(rng=42)
    model2.value = 20
    model2.states.track_model("model_data", fields=["value"])
    second = SQLRecorder(model2, db_path=str(db_path), if_exists="fail")
    second.record(model2.states["model_data"])
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        second.record_now()
    second.conn.close()

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute('SELECT * FROM "Model_Data"').fetchall()
    finally:
        conn.close()
    assert rows == [(0.0, 10)]


def test_sql_recorder_allows_if_exists_fail_for_new_table(tmp_path):
    """SQL if_exists='fail' allows recorder creation when no table exists."""
    recorder = SQLRecorder(
        MockModel(n=1), db_path=str(tmp_path / "runs.sqlite"), if_exists="fail"
    )
    recorder.record(recorder.model.states["model_data"])

    assert recorder.metadata["model_data"]["has_written"] is False
    recorder.conn.close()


def test_sql_recorder_ignores_empty_snapshot(tmp_path):
    """Empty snapshots preserve existing SQL output until a write."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    first.record(first.model.states["model_data"])
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    recorder.record(recorder.model.states["model_data"])
    recorder._store_dataset_snapshot("model_data", 1, make_snapshot(1, model_val=[]))

    assert recorder.metadata["model_data"]["has_written"] is False
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT model_val FROM "model_data"').fetchall() == [(10,)]
    recorder.conn.close()


def test_sql_recorder_rolls_back_failed_first_write(tmp_path, monkeypatch):
    """A failed first write preserves the previous table and metadata."""
    db_path = tmp_path / "runs.sqlite"
    first = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    first.record(first.model.states["model_data"])
    first._store_dataset_snapshot("model_data", 0, make_snapshot(0, model_val=[10]))
    first.conn.close()

    recorder = SQLRecorder(MockModel(n=1), db_path=str(db_path))
    recorder.record(recorder.model.states["model_data"])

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
    first = SQLRecorder(first_model, db_path=str(db_path))
    first.record(first_model.states["model_data"])
    first_model.step()
    first.conn.close()

    second_model = MockModel(n=1)
    second = SQLRecorder(second_model, db_path=str(db_path))
    second.record(second_model.states["model_data"])
    assert second.datasets["model_data"].to_pandas().empty
    second_model.step()
    result = second.datasets["model_data"].to_pandas()
    assert len(result) > 0
    assert result["time"].min() == 0
    second.conn.close()


def test_recorder_with_disabled_dataset():
    """Test that disabled datasets are not collected."""
    model = MockModel(n=5)

    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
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

    recorder = Recorder(model)
    recorder.record(model.states["model_data"], interval=1, start_time=0, end_time=2)
    recorder.clear()

    # Step through time
    model.step()  # t=1
    model.step()  # t=2
    model.step()  # t=3 (should not collect)

    # Should only have data from t=1 -> t=2
    df = recorder.datasets["model_data"].to_pandas()
    times = df["time"].unique()
    assert 1.0 in times
    assert 2.0 in times
    assert 3.0 not in times


def test_recorder_start_time_behavior():
    """Test that collection starts at start_time."""
    model = MockModel(n=5)

    recorder = Recorder(model)
    recorder.record(model.states["model_data"], interval=1, start_time=2)

    # Initial collection should not happen (t=0 < start_time=2)
    assert len(recorder.storage["model_data"].blocks) == 0

    # Step to start_time
    model.step()  # t=1 (should not collect)
    model.step()  # t=2 (should not collect)
    model.step()  # the change to t=3 triggers a single collect for t=2

    df = recorder.datasets["model_data"].to_pandas()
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


def test_recorder_overwrite_keeps_earlier_snapshot():
    """Recording a time again after it stored nothing keeps the earlier times."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=2.5)
    model.states.track_agents(model.agents, "agents", fields=["value"])
    recorder = Recorder(model)
    recorder.record(model.states["agents"])

    model.run_for(3)  # no agents left when the run ends at 3
    model.run_for(1)  # 3 is recorded again

    df = recorder.datasets["agents"].to_pandas()
    assert df["time"].tolist() == [0, 0, 1, 1, 2, 2]


def test_json_recorder_skips_empty_snapshots(tmp_path):
    """A snapshot taken without agents adds no row to the frame."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=0.5)
    model.states.track_agents(model.agents, "agents", fields=["value"])
    recorder = JSONRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["agents"])

    model.run_for(2)

    df = recorder.datasets["agents"].to_pandas()
    assert df["time"].tolist() == [0, 0]
    assert df["value"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_empty_recording_has_the_dataset_columns(tmp_path, recorder_class):
    """A dataset with nothing recorded gives an empty frame with its columns."""
    model = MockModel(n=2)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONRecorder, ParquetRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["model_data"], start_time=10)
    recorder.record(model.states["agent_data"])
    model.remove_all_agents()

    model.run_for(2)

    df = recorder.datasets["model_data"].to_pandas()
    assert df.empty
    assert df.columns.tolist() == ["time", "model_val"]
    assert recorder.datasets["agent_data"].to_pandas().columns.tolist() == [
        "time",
        "unique_id",
        "value",
    ]
    if recorder_class is SQLRecorder:
        recorder.conn.close()


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_run_ended(tmp_path, recorder_class):
    """Only stop() adds the final row, and only when it fits the schedule."""
    model = MockModel()

    # Setup kwargs based on recorder type (file paths vs memory)
    kwargs = {}
    if recorder_class in [JSONRecorder, ParquetRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["model_data"], interval=2)

    model.run_for(3.0)

    df = recorder.datasets["model_data"].to_pandas()
    times = df["time"].tolist()

    assert times == [0.0, 2.0]
    assert 3.0 not in times

    model.run_for(1.0)

    df = recorder.datasets["model_data"].to_pandas()
    assert df["time"].tolist() == [0.0, 2.0]

    # stopping at 4.0 lands on a scheduled collection time
    model.stop()

    df = recorder.datasets["model_data"].to_pandas()
    times = df["time"].tolist()

    assert times == [0.0, 2.0, 4.0]
    assert df.loc[df["time"] == 4.0, "model_val"].iloc[0] == 0

    # Check for disabled dataset
    model = MockModel()
    recorder = Recorder(model)
    recorder.record(model.states["model_data"], interval=2)
    recorder.disable_dataset("model_data")
    model.run_for(3.0)
    df = recorder.datasets["model_data"].to_pandas()
    assert df.empty


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
@pytest.mark.parametrize(
    ("stop_time", "expected"),
    [(12, [0.0, 5.0, 10.0]), (15, [0.0, 5.0, 10.0, 15.0])],
)
def test_run_ended_respects_interval(tmp_path, recorder_class, stop_time, expected):
    """The interval holds at the end of a run; only a scheduled end time adds a row."""
    model = MockModel()

    kwargs = {}
    if recorder_class in [JSONRecorder, ParquetRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["model_data"], interval=5)

    model.run_for(stop_time)
    model.stop()

    assert recorder.datasets["model_data"].to_pandas()["time"].tolist() == expected


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_run_ended_records_nothing_when_user_disables_dataset(tmp_path, recorder_class):
    """A disabled dataset records nothing, run end included."""
    model = MockModel()

    kwargs = {}
    if recorder_class in [JSONRecorder, ParquetRecorder]:
        kwargs["output_dir"] = tmp_path
    elif recorder_class == SQLRecorder:
        kwargs["db_path"] = ":memory:"

    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["model_data"], interval=5, end_time=13)
    recorder.disable_dataset("model_data")

    model.run_for(12)

    assert recorder.datasets["model_data"].to_pandas().empty


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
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
    state = model.states.track_agents_numpy(
        MockAgent, "numpy_data", fields=["value", "other_value"], dtype=dtype
    )
    MockAgent.create_agents(model, 2, value)
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONRecorder, ParquetRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["numpy_data"])
    try:
        recorder.record_now()
        df = recorder.datasets["numpy_data"].to_pandas()
        assert pd.api.types.is_integer_dtype(df["unique_id"])
        assert df["unique_id"].tolist() == [first_id, first_id + 1]
        assert df["value"].tolist() == [value] * 2
        assert df["other_value"].tolist() == [value * 2] * 2
    finally:
        state.close()


def test_numpy_agent_dataset_refuses_unsigned_values_beyond_int64():
    """Columns hold signed 64-bit integers, so a larger uint64 raises."""
    model = Model(rng=42)
    state = model.states.track_agents_numpy(
        MockAgent, "numpy_data", fields="value", dtype=np.uint64
    )
    agent = MockAgent(model, 0)
    recorder = Recorder(model)
    recorder.record(model.states["numpy_data"])
    try:
        agent.value = 2**63 + 1
        with pytest.raises(TypeError, match="column 'value' of State 'numpy_data'"):
            recorder.record_now()
        agent.value = 2**63 - 1
        recorder.record_now()
        assert recorder.datasets["numpy_data"].to_pandas()["value"].tolist() == [
            2**63 - 1
        ]
    finally:
        state.close()


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
@pytest.mark.parametrize("run_method", ["run_for", "run_until"])
@pytest.mark.parametrize("stop_time", [2, 10, 12])
def test_run_ended_respects_start_time(tmp_path, recorder_class, run_method, stop_time):
    """Skip collection before warmup, and add no row when a run ends off schedule."""
    model = Model(rng=3)
    model.value = 4
    model.states.track_model("state", fields=["value"])
    kwargs = {}
    if recorder_class in [JSONRecorder, ParquetRecorder]:
        kwargs["output_dir"] = tmp_path
    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["state"], start_time=10, interval=5)

    getattr(model, run_method)(stop_time)
    model.stop()

    data = recorder.datasets["state"].to_pandas()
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
    model.states.track_model("state", fields=["value"])
    recorder = Recorder(model)
    recorder.record(model.states["state"], start_time=10, interval=5)

    getattr(model, run_method)(2)
    assert recorder.datasets["state"].to_pandas().empty
    getattr(model, run_method)(10 if run_method == "run_for" else 12)

    assert recorder.datasets["state"].to_pandas()["time"].tolist() == [10]


@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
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
    model.states.track_model("state", fields=["value"])
    model.run_until(attach_at)
    kwargs = {}
    if recorder_class in [JSONRecorder, ParquetRecorder]:
        kwargs["output_dir"] = tmp_path
    recorder = recorder_class(model, **kwargs)
    recorder.record(model.states["state"], **config)

    model.run_until(8)

    assert recorder.datasets["state"].to_pandas()["time"].tolist() == expected_times


class EventModel(Model):
    """A model that adds a row to a TableState on selected steps."""

    def __init__(self, recorder_cls, output_dir, add_row_at=None, clear_interval=1):
        """Create the state and a recorder of the given class."""
        super().__init__(rng=42)
        self.add_row_at = add_row_at
        self.events = self.states.track_table(
            "events", ["what"], clear_schedule=Schedule(interval=clear_interval)
        )
        kwargs = {
            JSONRecorder: {"output_dir": output_dir},
            ParquetRecorder: {"output_dir": output_dir},
        }.get(recorder_cls, {})
        self.recorder = recorder_cls(self, **kwargs)
        self.recorder.record(self.events)

    def step(self):
        """Add a row if this step is selected."""
        if self.add_row_at is None or self.time in self.add_row_at:
            self.events.add_row({"what": self.time})


TABLE_RECORDERS = [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_rows_recorded_once(recorder_cls, tmp_path):
    """Rows of a TableState are recorded once, stamped with the time they were added."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(3)
    model.stop()

    df = model.recorder.datasets["events"].to_pandas()
    assert len(df) == 3
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_dataset_sparse_rows_over_two_runs(recorder_cls, tmp_path):
    """Rows added on only some steps survive a run that continues from the end time."""
    model = EventModel(recorder_cls, tmp_path, add_row_at={2, 3, 5})
    model.run_for(3)
    model.run_for(3)

    df = model.recorder.datasets["events"].to_pandas()
    assert list(df["what"]) == [2, 3, 5]
    assert list(df["what"]) == list(df["time"])


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_recorded_again_at_the_same_time(recorder_cls, tmp_path):
    """A second snapshot at the same time replaces the first, as for any state."""
    model = EventModel(recorder_cls, tmp_path)
    model.run_for(2)
    model.recorder.record_now()
    model.recorder.record_now()

    df = model.recorder.datasets["events"].to_pandas()
    assert list(df["what"]) == [1, 2]

    model.run_for(1)
    model.stop()
    df = model.recorder.datasets["events"].to_pandas()
    assert list(df["what"]) == [1, 2, 3]
    assert list(df["what"]) == list(df["time"])


class StoppingModel(Model):
    """Add a table row each step, and one more when it stops at a chosen time."""

    def __init__(self, recorder_cls, output_dir, stop_at):
        """Create the states, the recorder, and the event that stops the run."""
        super().__init__(rng=42)
        self.value = 0
        self.events = self.states.track_table(
            "events", ["what"], clear_schedule=Schedule(interval=1)
        )
        state = self.states.track_model("state", fields=["value"])
        kwargs = {
            JSONRecorder: {"output_dir": output_dir},
            ParquetRecorder: {"output_dir": output_dir},
        }.get(recorder_cls, {})
        self.recorder = recorder_cls(self, **kwargs)
        self.recorder.record(self.events)
        self.recorder.record(state)
        self.record_at_stop = False
        self.schedule_event(self._stop, at=stop_at)

    def step(self):
        """Add a row and change the tracked value."""
        self.value += 1
        self.events.add_row({"what": self.time})

    def _stop(self):
        """Add a row at the stop time and end the run."""
        self.events.add_row({"what": self.time})
        if self.record_at_stop:
            self.recorder.record_now()
        self.stop()


@pytest.mark.parametrize("record_at_stop", [False, True])
@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_between_recording_times(recorder_cls, tmp_path, record_at_stop):
    """A stop records nothing between recording times, for any kind of state.

    Calling record_now before the stop does, also for every kind of state.
    """
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3.5)
    model.record_at_stop = record_at_stop
    model.run_until(5)

    last = [3.5] if record_at_stop else []
    datasets = model.recorder.datasets
    assert datasets["state"].to_pandas()["time"].tolist() == [0, 1, 2, 3, *last]
    events = datasets["events"].to_pandas()
    assert events["what"].tolist() == [1, 2, 3, *last]
    assert events["time"].tolist() == [1, 2, 3, *last]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_stop_at_a_recording_time(recorder_cls, tmp_path):
    """The final state is recorded for every kind of state."""
    model = StoppingModel(recorder_cls, tmp_path, stop_at=3)
    model.run_until(5)

    datasets = model.recorder.datasets
    assert datasets["state"].to_pandas()["time"].tolist() == [0, 1, 2, 3]
    assert datasets["events"].to_pandas()["what"].tolist() == [1, 2, 3, 3]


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
        model.states.track_agents_numpy(TrackedAgent, "agents", fields=["value"])
    else:
        model.states.track_agents(model.agents, "agents", fields=["value"])
    agent = TrackedAgent(model)
    db_path = tmp_path / "snapshots.db"
    recorder = SQLRecorder(model, db_path=db_path)
    recorder.record(model.states["agents"])
    try:
        model.run_for(1)
        recorder.record_now()  # a snapshot at time 1
        assert recorder.datasets["agents"].to_pandas()["time"].tolist() == [0, 1]
        agent.remove()
        recorder.record_now()  # overwrite the snapshot at time 1 with no agents
        assert recorder.datasets["agents"].to_pandas()["time"].tolist() == [0]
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
        model.states.track_agents_numpy(TrackedAgent, "state", fields="value")
    if storage in ("agents", "numpy"):
        agent = TrackedAgent(model)
        agent.value = 1.0
    if storage == "agents":
        model.states.track_agents(model.agents, "state", fields="value")
    if storage == "model":
        model.value = 1.0
        model.states.track_model("state", fields="value")
    db_path = tmp_path / "snapshots.db"
    recorder = SQLRecorder(model, db_path=db_path)
    recorder.record(model.states["state"])
    expected = [(0.0, 1.0), (1.0, 1.0)]
    try:
        model.run_for(1)
        recorder.record_now()
        assert recorder.conn.execute('SELECT time, value FROM "state"').fetchall() == (
            expected
        )

        def fail_insert(*args, **kwargs):
            raise sqlite3.OperationalError("insert failed")

        monkeypatch.setattr(recorder, "_insert", fail_insert)
        with pytest.raises(sqlite3.OperationalError):
            recorder.record_now()  # replaces the snapshot at time 1
        assert not recorder.conn.in_transaction
        assert recorder.conn.execute('SELECT time, value FROM "state"').fetchall() == (
            expected
        )
    finally:
        recorder.conn.close()
        model.states.close()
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
    recorder = Recorder(model)
    recorder.record(model.states.track_agents(model.agents, "charge", "charge"))
    model.run_for(3)
    model.stop()

    df = recorder.datasets["charge"].to_pandas()
    assert df["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert df["charge"].tolist() == [100.0, 99.0, 98.0, 97.0]


@pytest.mark.parametrize("existing_file", [False, True])
def test_value_that_cannot_be_recorded_raises_at_collection(tmp_path, existing_file):
    """A value that can't be recorded raises when collected, not when saving."""
    model = Model()
    model.value = 1
    model.states.track_model("state", fields=["value"])
    recorder = JSONRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["state"])
    model.step()
    destination = tmp_path / "state.json"
    if existing_file:
        recorder.save_to_json()
        original = destination.read_bytes()
    model.value = object()

    with pytest.raises(TypeError, match="column 'value' of State 'state' at time"):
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


def _recorder_for(kind, model, tmp_path):
    """Create a recorder of the given kind for the model."""
    match kind:
        case "memory":
            return Recorder(model)
        case "json":
            return JSONRecorder(model, output_dir=tmp_path)
        case "parquet":
            return ParquetRecorder(model, output_dir=tmp_path)
        case "sql":
            return SQLRecorder(model)


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_stop_before_time_advances(tmp_path, kind):
    """Discard the announced advance and record the state at the actual stop."""
    from mesa.experimental.mesa_signals import ModelSignals  # noqa: PLC0415

    model = MockModel()
    recorder = _recorder_for(kind, model, tmp_path)
    recorder.record(model.states["model_data"], interval=0.5)

    def on_advancing(signal):
        if model.time == 1:
            model.stop()

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.run_until(2)

    df = recorder.datasets["model_data"].to_pandas()
    assert df["time"].tolist() == [0, 0.5, 1]
    assert df["model_val"].tolist() == [0, 0, 0]


def _model_with_state():
    """Return a model with one state called agents."""
    model = Model()
    ValueAgent(model)
    state = model.states.track_agents(model.agents, "agents", ["value"])
    return model, state


def _state_of_another_model():
    """Return a state that belongs to a different model."""
    other = Model()
    ValueAgent(other)
    return other.states.track_agents(other.agents, "foreign", ["value"])


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_name_of_a_dataset_is_used_once(kind, tmp_path):
    """A second dataset with the same name is refused, and the first keeps its data."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    dataset = recorder.record(state)
    model.step()

    with pytest.raises(ValueError, match="already has a dataset named 'agents'"):
        recorder.record(state, interval=5)

    assert dataset.policy == RecordingPolicy()
    assert dataset.to_pandas()["time"].tolist() == [0.0]


@pytest.mark.parametrize("kind", RECORDER_KINDS)
@pytest.mark.parametrize(
    ("name", "error", "match"),
    [
        ("", ValueError, "can't be the name"),
        (" agents", ValueError, "can't be the name"),
        ("agents\n", ValueError, "can't be the name"),
        ("agents/monthly", ValueError, "can't be the name"),
        ("../agents", ValueError, "can't be the name"),
        ("agents: monthly", ValueError, "can't be the name"),
        ('"agents"', ValueError, "can't be the name"),
        ("agents.monthly", ValueError, "can't be the name"),
        ("SQLite_agents", ValueError, "can't be the name"),
        ("Agents", ValueError, "named 'agents', which only differs in case"),
        (123, TypeError, "must be a string"),
    ],
)
def test_names_are_refused_by_every_recorder(kind, name, error, match, tmp_path):
    """A name that one of the recorders can't use raises at once in all of them."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    recorder.record(state)
    with pytest.raises(error, match=match):
        recorder.record(state, name=name)
    assert list(recorder.datasets) == ["agents"]


@pytest.mark.parametrize("kind", RECORDER_KINDS)
@pytest.mark.parametrize(
    "name", ["a", "7", "_agents", "agents-per day_2", "Zürich", "羊", "sqlite"]
)
def test_names_work_in_every_recorder(kind, name, tmp_path):
    """A name that is accepted can be written and read by all recorders."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    recorder.record(state)
    dataset = recorder.record(state, name=name)
    model.run_for(2)
    if kind == "json":
        recorder.save_to_json()
        assert (tmp_path / f"{name}.json").exists()
    assert dataset.to_pandas()["time"].tolist() == [0.0, 1.0]


def test_state_with_an_unusable_name_can_be_recorded_under_another():
    """The name of a state isn't limited, only that of a dataset."""
    model = Model()
    ValueAgent(model)
    state = model.states.track_agents(model.agents, "agents/all", ["value"])
    recorder = Recorder(model)
    with pytest.raises(ValueError, match="another name with the name argument"):
        recorder.record(state)
    assert recorder.record(state, name="agents").name == "agents"


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_record_now_takes_names(kind, tmp_path):
    """record_now records one, several or all datasets, and leaves the others."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    for name in ("a", "b", "c"):
        recorder.record(state, name=name, interval=100)

    model.run_until(10)
    recorder.record_now("a")
    model.run_until(20)
    recorder.record_now(["a", "b"])
    model.run_until(30)
    recorder.record_now([])
    model.run_until(40)
    recorder.record_now()

    times = {
        name: dataset.to_pandas()["time"].tolist()
        for name, dataset in recorder.datasets.items()
    }
    assert times == {"a": [0, 10, 20, 40], "b": [0, 20, 40], "c": [0, 40]}


def test_record_now_with_an_unknown_name_records_nothing():
    """All names are checked before anything is recorded."""
    model, state = _model_with_state()
    recorder = Recorder(model)
    dataset = recorder.record(state)
    with pytest.raises(KeyError, match="monthly"):
        recorder.record_now(["agents", "monthly"])
    assert len(dataset.to_pandas()) == 0


def test_record_now_skips_a_disabled_dataset():
    """Disabled means that nothing is recorded, also if the dataset is named."""
    model, state = _model_with_state()
    recorder = Recorder(model)
    dataset = recorder.record(state)
    recorder.disable_dataset("agents")
    recorder.record_now("agents")
    assert len(dataset.to_pandas()) == 0
    recorder.enable_dataset("agents")
    recorder.record_now("agents")
    assert len(dataset.to_pandas()) == 1


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_without_an_interval_only_record_now_records(kind, tmp_path):
    """interval=None records nothing by itself, also not when the run stops."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    dataset = recorder.record(state, interval=None)
    model.run_until(31)
    assert len(dataset.to_pandas()) == 0
    recorder.record_now()
    recorder.record_now()  # replaces the one at the same time
    model.run_until(59.5)
    recorder.record_now()
    model.run_until(100)
    model.stop()
    assert dataset.to_pandas()["time"].tolist() == [31.0, 59.5]


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_without_an_interval_only_record_now_records(recorder_cls, tmp_path):
    """The rows of a table are then not recorded when the run stops either."""
    model = EventModel(recorder_cls, tmp_path)
    by_hand = model.recorder.record(model.events, name="by hand", interval=None)
    model.run_for(3)
    model.recorder.record_now("by hand")
    model.run_for(3)
    model.stop()
    df = by_hand.to_pandas()
    assert set(df["time"]) == {3.0}
    assert len(df) < len(model.recorder.datasets["events"].to_pandas())


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_one_state_recorded_at_two_intervals(kind, tmp_path):
    """Each recording of a state has its own policy and its own data."""
    model, state = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)
    daily = recorder.record(state)
    monthly = recorder.record(state, name="monthly", interval=30)
    model.run_for(65)

    assert (daily.name, monthly.name) == ("agents", "monthly")
    assert daily.state is monthly.state is state
    assert daily.to_pandas()["time"].tolist() == list(range(65))
    assert monthly.to_pandas()["time"].tolist() == [0.0, 30.0, 60.0]

    recorder.clear("monthly")
    assert len(monthly.to_pandas()) == 0
    assert monthly.to_pandas().columns.tolist() == ["time", "unique_id", "value"]
    assert len(daily.to_pandas()) == 65


@pytest.mark.parametrize(
    ("clear_interval", "fast_rows", "slow_rows"),
    [
        # the slow recording misses the rows that were cleared before it
        (1, [1, 2, 3, 4, 5, 6], [2, 4, 6]),
        # the fast recording has the rows again that were not cleared yet
        (2, [1, 1, 2, 3, 3, 4, 5, 5, 6], [1, 2, 3, 4, 5, 6]),
    ],
)
@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_is_recorded_once_at_its_own_interval(
    recorder_cls, tmp_path, clear_interval, fast_rows, slow_rows
):
    """Every row is recorded once if the table is cleared at the same interval."""
    model = EventModel(recorder_cls, tmp_path, clear_interval=clear_interval)
    slow = model.recorder.record(model.events, name="slow", interval=2)
    model.run_for(6)
    model.stop()

    fast = model.recorder.datasets["events"].to_pandas()
    assert fast["what"].tolist() == fast_rows
    assert slow.to_pandas()["what"].tolist() == slow_rows


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_table_that_the_model_fills_again(recorder_cls, tmp_path):
    """Every snapshot has the rows of that moment, also if they were replaced."""

    class Shop(EventModel):
        def step(self):
            self.table.clear()
            for region in ("north", "south"):
                self.table.add_row({"region": region, "day": int(self.time)})

    model = Shop(recorder_cls, tmp_path)
    model.table = model.states.track_table(
        "regions", ["region", "day"], clear_schedule=None
    )
    daily = model.recorder.record(model.table)
    slow = model.recorder.record(model.table, name="slow", interval=3)
    model.run_for(6)
    model.stop()

    for dataset, days in ((daily, [1, 2, 3, 4, 5, 6]), (slow, [3, 6])):
        df = dataset.to_pandas()
        assert df["day"].tolist() == [day for day in days for _ in range(2)]
        assert df["day"].tolist() == df["time"].tolist()


@pytest.mark.parametrize("interval", [1, 0.1, 0.7])
def test_events_at_any_time_are_recorded_once(interval):
    """Clearing and recording find the same times, also with rounding."""
    model = Model(rng=1)
    table = model.states.track_table(
        "events", "nr", clear_schedule=Schedule(interval=interval)
    )
    numbers = iter(range(5000))

    def add():
        table.add_row({"nr": next(numbers)})

    # half of the events are at a recording time
    count = int(200 / interval)
    times = [round(index * interval, 12) for index in range(count)]
    times += [model.random.uniform(0, 200) for _ in range(count)]
    for time in times:
        model.schedule_event(add, at=time)
    dataset = Recorder(model).record(table, interval=interval)
    end = round(count * interval, 12) + interval
    for pause in sorted(model.random.uniform(0, 200) for _ in range(5)):
        model.run_until(pause)
    model.run_until(max(end, 200 + interval))

    assert dataset.to_pandas()["nr"].tolist() == list(range(2 * count))


@pytest.mark.parametrize("handler_first", [False, True])
def test_row_added_when_time_changes_is_kept(handler_first):
    """The table is cleared before any handler of the time change is called."""
    model = Model(rng=1)

    class Handler:
        def on_time(self, signal):
            model.states["events"].add_row({"at": model.time})

    handler = Handler()
    if handler_first:
        model.observe("time", "changed", handler.on_time)
    table = model.states.track_table("events", "at", clear_schedule=Schedule())
    if not handler_first:
        model.observe("time", "changed", handler.on_time)
    dataset = Recorder(model).record(table)
    model.run_for(5)
    model.stop()

    assert dataset.to_pandas()["at"].tolist() == [1, 2, 3, 4, 5]


def test_table_is_kept_if_the_model_stops_before_time_changes():
    """A handler of TIME_ADVANCING can stop the model, and the rows are still there."""
    model = Model(rng=1)
    table = model.states.track_table("events", "at", clear_schedule=Schedule())

    class Handler:
        def on_advancing(self, signal):
            if model.time == 2:
                model.stop()

    handler = Handler()
    dataset = Recorder(model).record(table)
    model.observe("model", ModelSignals.TIME_ADVANCING, handler.on_advancing)

    def add():
        table.add_row({"at": model.time})

    for time in (1, 2, 3):
        model.schedule_event(add, at=time)
    model.run_until(5)

    assert model.time == 2
    assert dataset.to_pandas()["at"].tolist() == [1, 2]
    assert len(table.data) == 1


def test_dataset_name_is_the_name_of_the_file_and_the_table(tmp_path):
    """The name given to record is used for what is written."""
    model, state = _model_with_state()
    parquet = ParquetRecorder(model, output_dir=tmp_path)
    parquet.record(state, name="weekly", interval=7).to_pandas()
    sql = SQLRecorder(model)
    sql.record(state, name="weekly", interval=7)
    model.run_for(1)
    parquet.datasets["weekly"].to_pandas()  # writes what is buffered

    assert [path.name for path in tmp_path.iterdir()] == ["weekly.parquet"]
    assert len(sql.query("SELECT * FROM weekly")) == 1


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_state_of_another_model_is_refused(kind, tmp_path):
    """A state that is not one of the states of this model can't be recorded."""
    model, _ = _model_with_state()
    recorder = _recorder_for(kind, model, tmp_path)

    with pytest.raises(ValueError, match="not one of the states of this model"):
        recorder.record(_state_of_another_model())

    assert "foreign" not in recorder.datasets
    model.step()


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_two_recorders_record_the_same_state(kind, tmp_path):
    """A name only has to be unique within one recorder."""
    model, state = _model_with_state()
    first = _recorder_for(kind, model, tmp_path).record(state)
    second = _recorder_for(kind, model, tmp_path / "second").record(state)
    model.step()

    assert first.name == second.name
    assert first.to_pandas()["time"].tolist() == [0.0]
    assert second.to_pandas()["time"].tolist() == [0.0]


def test_closed_dataset_is_refused():
    """A dataset that has been closed cannot be recorded."""
    model, state = _model_with_state()
    recorder = Recorder(model)
    state.close()

    with pytest.raises(RuntimeError, match="has been closed"):
        recorder.record(state)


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
    recorder = ParquetRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["agent_data"])

    assert recorder.summary()["agent_data"]["rows"] == 0

    model.run_for(2)
    recorder.record_now()  # a snapshot at the run's end time

    summary = recorder.summary()["agent_data"]

    assert summary["rows"] == 300
    assert summary["size_mb"] == 0
    assert filepath.exists() == existing_file

    if existing_file:
        assert pd.read_parquet(filepath)["value"].tolist() == [999]

    df = recorder.datasets["agent_data"].to_pandas()

    assert len(df) == 300
    assert recorder.summary()["agent_data"]["rows"] == 300

    model.run_for(1)
    recorder.record_now()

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
    model.states.track_agents(model.agents, "batteries", fields=["charge"])
    recorder = Recorder(model)
    recorder.record(model.states["batteries"])
    model.schedule_event(model.deliver, at=3)
    model.run_for(10)

    data = recorder.datasets["batteries"].to_pandas()
    assert data["time"].tolist() == [3.0]
    assert data["charge"].tolist() == [10.0]


# ============================================================
# Closing a SQLRecorder
# ============================================================


def test_sql_recorder_close_and_context_manager(tmp_path):
    """close() and the end of a with block close the connection."""
    db_path = str(tmp_path / "test.db")
    model = Model(rng=1)

    recorder = SQLRecorder(model, db_path=db_path)
    recorder.close()
    recorder.close()  # closing again does nothing
    with pytest.raises(sqlite3.ProgrammingError):
        recorder.conn.execute("SELECT 1")

    with SQLRecorder(model, db_path=db_path) as recorder:
        assert recorder.conn.execute("SELECT 1").fetchone() == (1,)
    with pytest.raises(sqlite3.ProgrammingError):
        recorder.conn.execute("SELECT 1")

    with (
        pytest.raises(RuntimeError, match="boom"),
        SQLRecorder(model, db_path=db_path) as recorder,
    ):
        raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        recorder.conn.execute("SELECT 1")


def test_sql_recorder_model_continues_after_close(tmp_path):
    """The model can keep running and stop after the recorder is closed."""
    db_path = str(tmp_path / "after_close.db")
    model = Model(rng=1)
    model.x = 1
    state = model.states.track_model("d", "x")
    recorder = SQLRecorder(model, db_path=db_path)
    recorder.record(state)

    model.run_for(2)
    recorder.close()

    model.x = 99
    model.run_for(2)
    model.stop()

    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute("SELECT time, x FROM d ORDER BY time").fetchall()
    assert rows == [(0.0, 1), (1.0, 1)]


def test_sql_recorder_can_not_record_after_close():
    """A dataset of a closed recorder would never get a row."""
    model = Model(rng=1)
    model.x = 1
    state = model.states.track_model("d", "x")
    recorder = SQLRecorder(model)
    recorder.close()
    with pytest.raises(RuntimeError, match="this recorder has been closed"):
        recorder.record(state)
    assert not recorder.datasets


# ============================================================
# Several runs that write to the same output
# ============================================================


class _Run(Model):
    """A model that records its own number, to tell runs apart."""

    def __init__(self, recorder_cls, tmp_path, run):
        """Initialize the model, with a recorder for the given kind of output."""
        super().__init__(rng=42)
        self.run_number = run
        state = self.states.track_model("runs", "run_number")
        if recorder_cls is SQLRecorder:
            self.recorder = SQLRecorder(self, db_path=str(tmp_path / "runs.sqlite"))
        else:
            self.recorder = ParquetRecorder(self, output_dir=tmp_path)
        self.recorder.record(state)

    def read_runs(self):
        """Return the recorded run numbers, which also writes what is buffered."""
        return self.recorder.datasets["runs"].to_pandas()["run_number"].tolist()


SHARED_OUTPUT_RECORDERS = [ParquetRecorder, SQLRecorder]


@pytest.mark.parametrize("recorder_cls", SHARED_OUTPUT_RECORDERS)
@pytest.mark.parametrize(
    "use",
    [
        lambda model: model.read_runs(),
        lambda model: model.recorder.clear(),
        lambda model: model.recorder.summary(),
        lambda model: (model.run_for(1), model.read_runs()),
    ],
    ids=["read", "clear", "summary", "record"],
)
def test_replaced_data_raises(recorder_cls, use, tmp_path):
    """An old dataset raises after a new run, and leaves the new data alone."""
    old = _Run(recorder_cls, tmp_path, 1)
    old.run_for(2)
    assert old.read_runs() == [1, 1]

    new = _Run(recorder_cls, tmp_path, 2)
    assert old.read_runs() == [1, 1]  # nothing is replaced until the first write
    new.run_for(3)
    assert new.read_runs() == [2, 2, 2]

    with pytest.raises(RuntimeError, match=r"'runs' in .* was replaced by another"):
        use(old)
    assert new.read_runs() == [2, 2, 2]
    new.recorder.clear()
    assert new.read_runs() == []


def test_parquet_overwrite_of_replaced_data_raises(tmp_path):
    """Replacing a snapshot that is already in the file also checks the file."""
    old = _Run(ParquetRecorder, tmp_path, 1)
    old.recorder.record_now()
    old.read_runs()
    old.recorder.record_now()  # replaces the snapshot in its own file
    assert old.read_runs() == [1]
    new = _Run(ParquetRecorder, tmp_path, 2)
    new.recorder.record_now()
    new.read_runs()

    with pytest.raises(RuntimeError, match="was replaced"):
        old.recorder.record_now()


@pytest.mark.parametrize("recorder_cls", SHARED_OUTPUT_RECORDERS)
def test_clear_leaves_output_that_was_never_written_to(recorder_cls, tmp_path):
    """Clearing a new recorder doesn't delete the data of an earlier run."""
    old = _Run(recorder_cls, tmp_path, 1)
    old.run_for(2)
    old.read_runs()
    new = _Run(recorder_cls, tmp_path, 2)
    new.recorder.clear()
    assert old.read_runs() == [1, 1]
    new.run_for(1)
    assert new.read_runs() == [2]


def test_parquet_late_write_does_not_replace_a_newer_run(tmp_path):
    """Rows written when a recorder is cleaned up don't replace newer data."""
    path = tmp_path / "runs.parquet"

    def _read():
        return pq.read_table(path)["run_number"].to_pylist()

    first = _Run(ParquetRecorder, tmp_path, 1)
    first.run_for(2)  # only in the buffer
    second = _Run(ParquetRecorder, tmp_path, 2)
    second.run_for(2)
    second.read_runs()
    del first
    gc.collect()
    assert _read() == [2, 2]

    # without a newer run, the rows replace what was there before
    third = _Run(ParquetRecorder, tmp_path, 3)
    third.run_for(2)
    del third
    gc.collect()
    assert _read() == [3, 3]

    # also if the recorder was cleared, which deletes its own file
    fourth = _Run(ParquetRecorder, tmp_path, 4)
    fourth.run_for(1)
    fourth.read_runs()
    fourth.recorder.clear()
    fourth.run_for(2)
    del fourth
    gc.collect()
    assert _read() == [4, 4]


# ============================================================
# Recording every row of a table once
# ============================================================


class ArrivalModel(Model):
    """A model that adds one row with a number at every time unit."""

    def __init__(self, recorder_cls, tmp_path, clear_schedule, stop_at=None, **policy):
        """Initialize the model and record its table."""
        super().__init__(rng=42)
        self.nr = 0
        self.stop_at = stop_at
        self.arrivals = self.states.track_table(
            "arrivals", "nr", clear_schedule=clear_schedule
        )
        kwargs = {}
        if recorder_cls in (JSONRecorder, ParquetRecorder):
            kwargs["output_dir"] = tmp_path
        self.recorder = recorder_cls(self, **kwargs)
        self.recorder.record(self.arrivals, **policy)

    def step(self):
        """Add a row, and stop if it is time for that."""
        self.nr += 1
        self.arrivals.add_row({"nr": self.nr})
        if self.nr == self.stop_at:
            self.stop()

    def read_rows(self):
        """Return the recorded numbers for each recording time."""
        df = self.recorder.datasets["arrivals"].to_pandas()
        return {time: group.tolist() for time, group in df.groupby("time")["nr"]}


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_clearing_and_recording_from_the_same_start(recorder_cls, tmp_path):
    """Every row is recorded once, also those from before the start."""
    schedule = Schedule(interval=7, start=30)
    model = ArrivalModel(recorder_cls, tmp_path, schedule, interval=7, start_time=30)
    model.run_until(45)
    assert model.read_rows() == {
        30: list(range(1, 31)),
        37: list(range(31, 38)),
        44: list(range(38, 45)),
    }


def test_rows_of_a_warm_up_can_be_removed_by_hand():
    """Clearing between two runs only keeps the rows from there on."""
    schedule = Schedule(interval=7, start=30)
    model = ArrivalModel(Recorder, None, schedule, interval=7, start_time=30)
    model.run_until(30)
    model.arrivals.clear()
    model.run_until(38)
    assert model.read_rows() == {37: list(range(31, 38))}


def test_clearing_and_recording_from_another_start():
    """With the same interval but another start, rows are cleared too early."""
    model = ArrivalModel(
        Recorder, None, Schedule(interval=7), interval=7, start_time=30
    )
    model.run_until(45)
    assert model.read_rows() == {30: [29, 30], 37: [36, 37], 44: [43, 44]}


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
def test_clearing_and_recording_by_hand(recorder_cls, tmp_path):
    """Without an interval, a table can be cleared right after it was recorded."""

    class _ByHand(ArrivalModel):
        def step(self):
            super().step()
            self.recorder.record_now("arrivals")
            self.arrivals.clear()

    model = _ByHand(recorder_cls, tmp_path, None, interval=None)
    model.run_until(4)
    model.stop()
    assert model.read_rows() == {1: [1], 2: [2], 3: [3], 4: [4]}


@pytest.mark.parametrize("recorder_cls", TABLE_RECORDERS)
@pytest.mark.parametrize("stop_at", [None, 13, 15])
def test_recording_when_the_run_ends_keeps_the_last_rows(
    recorder_cls, stop_at, tmp_path
):
    """This also has the rows that are added after stop() in the same step."""

    class _RecordsAtEnd(ArrivalModel):
        def step(self):
            if self.time == self.stop_at:
                self.stop()
            super().step()

        def record_end(self, signal):
            self.recorder.record_now()

    model = _RecordsAtEnd(recorder_cls, tmp_path, Schedule(interval=5), interval=5)
    model.stop_at = stop_at
    model.observe("model", ModelSignals.RUN_ENDED, model.record_end)
    model.run_until(17)
    model.stop()
    rows = [nr for group in model.read_rows().values() for nr in group]
    assert rows == list(range(1, model.nr + 1))
    assert model.nr == (stop_at or 17)
