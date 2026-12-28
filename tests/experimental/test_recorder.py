"""Tests for Recorders."""

import copy
import gc
import json
import math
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
    AgentColumn,
    BaseState,
    JSONRecorder,
    ParquetRecorder,
    Recorder,
    RecordingPolicy,
    SQLRecorder,
)
from mesa.experimental.data_collection.recorders import _JSONFile
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model
from mesa.time import Schedule


class MockAgent(Agent):
    """A simple agent for testing."""

    value = AgentColumn(float)
    other_value = AgentColumn(float)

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
            MockAgent, "numpy_data", fields=["value", "other_value"]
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
    model.run_for(1)
    recorder.record_now()
    model.run_for(1)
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

    model.run_for(1)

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
    model.run_for(1)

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

    model.run_for(1)

    df = recorder.datasets["empty_agents"].to_pandas()
    assert len(df) == 0


def test_recorder_window_eviction_numpy():
    """Test window eviction bookkeeping for numpy arrays."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["numpy_data"])
    recorder.clear()

    # Fill window
    model.run_for(1)  # 1
    model.run_for(1)  # 2
    model.run_for(1)  # 3 - should evict first

    storage = recorder.storage["numpy_data"]
    assert len(storage.blocks) == 2


def test_recorder_window_eviction_list():
    """Test window eviction bookkeeping for list data."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["agent_data"])
    recorder.clear()

    # Fill window
    model.run_for(1)  # 1
    model.run_for(1)  # 2
    model.run_for(1)  # 3 - should evict first

    storage = recorder.storage["agent_data"]
    assert len(storage.blocks) == 2


@pytest.mark.parametrize("fields", [["R", "r"], ["Time"], ["Unique_ID"]])
def test_sql_recorder_refuses_columns_that_only_differ_in_case(fields):
    """SQLite can't tell them apart, so this raises before anything is stored."""
    model = Model()
    state = model.states.track_agents(model.agents, "people", fields)
    recorder = SQLRecorder(model)
    with pytest.raises(ValueError, match="the same column in SQLite"):
        recorder.record(state)
    assert not recorder.datasets
    assert recorder.query("SELECT name FROM sqlite_master").empty
    recorder.close()


@pytest.mark.parametrize(
    ("recorder_class", "fields"),
    [
        (Recorder, ["R", "r"]),
        (JSONRecorder, ["R", "r"]),
        (ParquetRecorder, ["R", "r"]),
        (SQLRecorder, ["É", "é"]),
    ],
)
def test_columns_that_only_differ_in_case(tmp_path, recorder_class, fields):
    """Other recorders can store them, and SQLite can too for letters such as é."""
    model = Model()
    [agent] = Agent.create_agents(model, 1)
    for value, name in enumerate(fields):
        setattr(agent, name, value)
    state = model.states.track_agents(model.agents, "people", fields)
    if recorder_class in (JSONRecorder, ParquetRecorder):
        recorder = recorder_class(model, output_dir=tmp_path)
    else:
        recorder = recorder_class(model)
    dataset = recorder.record(state, interval=None)
    recorder.record_now()
    assert dataset.to_pandas()[fields].to_numpy().tolist() == [[0, 1]]
    if isinstance(recorder, SQLRecorder):
        recorder.close()


def test_recorder_window_only_counts_snapshots_with_rows():
    """A recording without agents doesn't push out an older snapshot. See #4087."""
    model = Model()
    model.states.track_agents(model.agents, "people", fields="value")
    recorder = Recorder(model, window_size=2)
    dataset = recorder.record(model.states["people"], interval=None)

    recorded = []
    for n_agents in (1, 0, 0, 1, 0, 1):
        model.remove_all_agents()
        MockAgent.create_agents(model, n_agents, value=1)
        recorder.record_now()
        recorded.append(dataset.to_pandas()["time"].tolist())
        model.run_for(1)

    assert recorded == [[0], [0], [0], [0, 3], [0, 3], [3, 5]]


def test_recorder_window_eviction_dict():
    """Test window eviction bookkeeping for dict data."""
    model = MockModel(n=5)
    recorder = Recorder(model, window_size=2)
    recorder.record(model.states["model_data"])
    recorder.clear()

    # Fill window
    model.run_for(1)  # 1
    model.run_for(1)  # 2
    model.run_for(1)  # 3 - should evict first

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

    model.run_for(1)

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

    model.run_for(1)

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


def test_json_recorder_file_is_the_recorded_table(tmp_path):
    """The file is a list with one row per agent, which pandas reads as a table."""
    model = MockModel(n=2)
    recorder = JSONRecorder(model, output_dir=tmp_path)
    data = recorder.record(model.states["numpy_data"])
    path = tmp_path / "numpy_data.json"
    assert json.loads(path.read_text()) == []

    for _ in range(3):  # each read adds rows to the file
        model.run_for(1)
        df = data.to_pandas()
        assert json.loads(path.read_text()) == df.to_dict("records")
    assert json.loads(path.read_text())[1] == {
        "time": 0.0,
        "unique_id": 2,
        "value": 1.0,
        "other_value": 2.0,
    }
    pd.testing.assert_frame_equal(pd.read_json(path), df, check_dtype=False)


def test_json_file_gives_the_recorded_values_with_the_documented_arguments(tmp_path):
    """By default, pandas turns text into numbers and rounds floats."""
    model = Model(rng=1)
    model.code = "01102"
    model.share = 0.0
    recorder = JSONRecorder(model, output_dir=tmp_path)
    data = recorder.record(model.states.track_model("model", ["code", "share"]))
    for _ in range(200):
        model.share = model.random.random() * 1e-5
        model.run_for(1)

    df = data.to_pandas()
    read = pd.read_json(tmp_path / "model.json", dtype=False, precise_float=True)
    assert read.to_dict("records") == df.to_dict("records")


def test_json_recorder_returns_values_with_the_type_they_were_recorded_with(tmp_path):
    """Reading the file gives the same values and types as a recorder in memory."""
    model = Model()
    model.states.track_agents(
        model.agents, "agents", ["count", "share", "label", "active", "unknown"]
    )
    for count, share, label, active in [
        (1, 1.0, "a", True),
        (None, math.nan, 'Zürich \n"b"', False),
        (2**62, math.inf, None, None),
    ]:
        agent = Agent(model)
        agent.count, agent.share = count, share
        agent.label, agent.active, agent.unknown = label, active, None
    recorders = [Recorder(model), JSONRecorder(model, output_dir=tmp_path)]
    memory, file = (r.record(model.states["agents"]) for r in recorders)
    model.run_for(2)
    assert file.to_arrow() == memory.to_arrow()


def test_json_recorder_writes_infinity_as_text(tmp_path):
    """The file is valid JSON, and text that looks like infinity stays text."""
    model = Model()
    model.states.track_agents(model.agents, "agents", ["distance", "label"])
    for distance in (1.5, math.inf, -math.inf, math.nan):
        agent = Agent(model)
        agent.distance, agent.label = distance, "Infinity"
    recorder = JSONRecorder(model, output_dir=tmp_path)
    data = recorder.record(model.states["agents"])
    model.run_for(1)

    df = data.to_pandas()
    assert df["distance"].tolist()[:3] == [1.5, math.inf, -math.inf]
    assert math.isnan(df["distance"].iloc[3])
    assert df["label"].tolist() == ["Infinity"] * 4

    # parse_constant is only called for Infinity, -Infinity and NaN, which aren't JSON
    text = (tmp_path / "agents.json").read_text()
    rows = json.loads(text, parse_constant=pytest.fail)
    assert [row["distance"] for row in rows] == [1.5, "Infinity", "-Infinity", None]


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

    model.run_for(1)

    df = recorder.datasets["numpy_data"].to_pandas()
    assert list(df.columns) == ["time", "unique_id", "value", "other_value"]
    assert df["unique_id"].tolist() == [1, 2, 3]
    assert df["other_value"].tolist() == [0.0, 2.0, 4.0]

    saved = json.loads((tmp_path / "numpy_data.json").read_text())
    assert saved[2] == {"time": 0.0, "unique_id": 3, "value": 2.0, "other_value": 4.0}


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
    model.run_for(1)
    recorder.enable_dataset("numpy_data")
    recorder.record_now()

    recorder.close()
    rows = json.loads((tmp_path / "numpy_data.json").read_text())
    before, after = rows[:4], rows[4:]
    assert {row["unique_id"]: row["value"] for row in before} == {
        1: 0.0,
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    # Row order changed, so this only passes if ids travel with their values.
    assert after[0]["unique_id"] == 4
    assert {row["unique_id"]: row["value"] for row in after} == {
        2: 1.0,
        3: 2.0,
        4: 3.0,
    }
    assert all(row["other_value"] == 2 * row["value"] for row in after)


def test_json_recorder_clear():
    """Test JSONRecorder clear functionality."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])

        model.run_for(1)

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

        model.run_for(1)
        recorder.clear()
        model.run_for(1)
        model.run_for(1)

        assert not recorder.datasets["model_data"].to_pandas().empty


def test_json_recorder_clear_nonexistent_dataset():
    """Clearing an unknown dataset raises KeyError, like the other recorders."""
    with tempfile.TemporaryDirectory() as temp_dir:
        recorder = JSONRecorder(MockModel(n=2), output_dir=temp_dir)
        recorder.record(recorder.model.states["model_data"])

        with pytest.raises(KeyError, match="nonexistent"):
            recorder.clear("nonexistent")


def test_json_recorder_summary():
    """Test JSONRecorder summary."""
    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=2)
        recorder = JSONRecorder(model, output_dir=temp_dir)

        model.run_for(1)

        summary = recorder.summary()
        assert "datasets" in summary
        assert "output_dir" in summary


@pytest.mark.parametrize("recorder_class", [JSONRecorder, ParquetRecorder])
def test_file_recorders_write_in_batches(tmp_path, recorder_class):
    """Rows are written when there are enough of them, and when they are read."""
    model = MockModel(n=5)
    recorder = recorder_class(model, output_dir=tmp_path)
    recorder.buffer_size = 10
    data = recorder.record(model.states["agent_data"])
    (path,) = tmp_path.iterdir()

    model.run_for(1)
    assert len(_read_file(path)) == 0
    assert recorder.summary()["agent_data"]["rows"] == 5
    model.run_for(1)
    assert len(_read_file(path)) == 10
    model.run_for(1)
    assert len(_read_file(path)) == 10
    assert len(data.to_pandas()) == len(_read_file(path)) == 15
    assert recorder.summary()["agent_data"]["rows"] == 15

    recorder.clear("agent_data")
    assert len(_read_file(path)) == recorder.summary()["agent_data"]["rows"] == 0
    model.run_for(1)
    assert data.to_pandas()["time"].tolist() == [3.0] * 5


@pytest.mark.parametrize(
    ("recorder_class", "buffer_size", "sizes"),
    [
        (JSONRecorder, None, [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]),
        # Each write is of the whole file, so a larger file is written less often
        (ParquetRecorder, None, [1000, 2000, 3000, 4000, 5000, 6300, 7900]),
        (JSONRecorder, 2500, [2500, 5000, 7500]),
        (ParquetRecorder, 2500, [2500, 5000, 7500]),
    ],
)
def test_file_recorders_buffer_size(tmp_path, recorder_class, buffer_size, sizes):
    """The rows are written once there are ``buffer_size``, or the recorder decides."""
    model = MockModel(n=100)
    recorder = recorder_class(model, output_dir=tmp_path, buffer_size=buffer_size)
    data = recorder.record(model.states["agent_data"])
    (path,) = tmp_path.iterdir()

    rows_in_file = [0]
    for _ in range(80):
        model.run_for(1)
        rows = len(_read_file(path))
        if rows != rows_in_file[-1]:
            rows_in_file.append(rows)

    assert rows_in_file == [0, *sizes]
    assert data.to_pandas()["time"].tolist() == [
        t for t in range(80) for _ in range(100)
    ]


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
        model.run_for(1)

        # Second write (should append)
        model.run_for(1)

        df = recorder.datasets["model_data"].to_pandas()
        assert len(df) >= 2


@pytest.mark.parametrize("directory", ["plain", "scenario=baseline", "model_val=1"])
def test_parquet_recorder_ignores_partition_keys_in_path(tmp_path, directory):
    """Directory names must not add or override columns on read or rewrite."""
    model = MockModel(n=1)
    output_dir = tmp_path / directory
    recorder = ParquetRecorder(model, output_dir=output_dir)
    recorder.record(model.states["model_data"])

    model.run_for(1)
    recorder.record_now()
    recorder.datasets["model_data"].to_pandas()  # Flush both times to disk.

    model.model_val = 42
    recorder.record_now()  # Replace the snapshot at time 1.
    df = recorder.datasets["model_data"].to_pandas()

    expected = pa.table({"time": [0.0, 1.0], "model_val": [0, 42]})
    assert pq.read_schema(output_dir / "model_data.parquet") == expected.schema
    pd.testing.assert_frame_equal(df, expected.to_pandas())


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

        model.run_for(1)

        summary = recorder.summary()

        assert "output_dir" in summary
        assert "model_data" in summary
        assert summary["model_data"]["rows"] > 0
        assert "size_mb" in summary["model_data"]


def test_parquet_recorder_summary_without_rows():
    """Test summary when nothing was recorded yet."""
    pytest.importorskip("pyarrow")

    with tempfile.TemporaryDirectory() as temp_dir:
        model = MockModel(n=5)
        recorder = ParquetRecorder(model, output_dir=temp_dir)
        recorder.record(model.states["model_data"])
        recorder.record(model.states["agent_data"])
        recorder.record(model.states["numpy_data"])
        recorder.clear()

        summary = recorder.summary()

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

        model.run_for(1)

        del recorder

        # File should exist (buffer was flushed)
        filepath = Path(temp_dir) / "model_data.parquet"
        assert filepath.exists()


@pytest.mark.parametrize("recorder", ["JSONRecorder", "ParquetRecorder"])
def test_file_recorders_write_buffers_at_exit(tmp_path, recorder):
    """Rows still buffered when a script exits are written to the file."""
    script = textwrap.dedent(f"""
        import sys

        from mesa import Agent, Model
        from mesa.experimental.data_collection import {recorder}

        # Not imported yet, as with older pandas: the write at exit must not need it
        sys.modules.pop("concurrent.futures.thread", None)

        class Walker(Agent):
            value = 1

        model = Model(rng=1)
        Walker.create_agents(model, 3)
        model.states.track_agents(model.agents, "agents", fields=["value"])
        recorder = {recorder}(model)
        recorder.record(model.states["agents"])
        model.run_for(10)
        model.stop()
    """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

    (path,) = tmp_path.iterdir()
    df = _read_file(path)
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

        model.run_for(1)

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

        model.run_for(1)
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

    model.run_for(1)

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

    model.run_for(1)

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

    model.run_for(1)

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

    model.run_for(1)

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

    model.run_for(1)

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

    model.run_for(1)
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

        model.run_for(1)

        df = recorder.datasets["model_data"].to_pandas()
        assert len(df) > 0

        recorder.conn.close()

        # File should exist
        assert os.path.exists(db_path)
    finally:
        if os.path.exists(db_path):
            os.unlink(db_path)


def test_sql_recorder_rolls_back_failed_first_write(tmp_path, monkeypatch):
    """After a failed first write, the table is empty and can still be written to."""
    recorder = SQLRecorder(MockModel(n=1), db_path=str(tmp_path / "runs.sqlite"))
    data = recorder.record(recorder.model.states["model_data"])

    def fail_insert(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(recorder, "_insert", fail_insert)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        recorder.record_now()
    monkeypatch.undo()

    assert not recorder.conn.in_transaction
    assert data.to_pandas().empty
    recorder.record_now()
    assert data.to_pandas()["model_val"].tolist() == [0]
    recorder.close()


def test_recorder_with_disabled_dataset():
    """Test that disabled datasets are not collected."""
    model = MockModel(n=5)

    recorder = Recorder(model)
    recorder.record(model.states["model_data"])
    recorder.record(model.states["agent_data"])
    recorder.disable_dataset("model_data")
    recorder.clear()

    model.run_for(1)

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
    model.run_for(1)  # t=1
    model.run_for(1)  # t=2
    model.run_for(1)  # t=3 (should not collect)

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
    model.run_for(1)  # t=1 (should not collect)
    model.run_for(1)  # t=2 (should not collect)
    model.run_for(1)  # the change to t=3 triggers a single collect for t=2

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


@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize(
    "recorder_class",
    [Recorder, JSONRecorder, ParquetRecorder, SQLRecorder],
)
def test_overwrite_keeps_earlier_snapshot(tmp_path, recorder_class, read_first):
    """Recording a time again after it stored nothing keeps the earlier times."""
    model = Model()
    LeavingAgent.create_agents(model, 2, leave_at=2.5)
    model.states.track_agents(model.agents, "agents", fields=["value"])
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONRecorder, ParquetRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    dataset = recorder.record(model.states["agents"])

    model.run_for(3)  # no agents left when the run ends at 3
    recorder.record_now()
    if read_first:  # the recorders that write files then have the rows in the file
        dataset.to_pandas()
    recorder.record_now()  # 3 is recorded again

    assert dataset.to_pandas()["time"].tolist() == [0, 0, 1, 1, 2, 2]
    if isinstance(recorder, SQLRecorder):
        recorder.close()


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

    class TypedAgent(Agent):
        value = AgentColumn(dtype, default=0)
        other_value = AgentColumn(dtype, default=0)

        def __init__(self, model, value):
            super().__init__(model)
            self.value = value
            self.other_value = value * 2

    model = Model(rng=42)
    model.agent_id_counter = first_id
    state = model.states.track_agents_numpy(
        TypedAgent, "numpy_data", fields=["value", "other_value"]
    )
    TypedAgent.create_agents(model, 2, value)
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

    class UnsignedAgent(Agent):
        value = AgentColumn(np.uint64, default=0)

    model = Model(rng=42)
    state = model.states.track_agents_numpy(UnsignedAgent, "numpy_data", fields="value")
    agent = UnsignedAgent(model)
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

        value = AgentColumn(float)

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
        value = AgentColumn(float)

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


def test_continuous_value_recorded_at_its_own_time():
    """A ContinuousValue is recorded with the value it has at the recorded time.

    It is computed from model.time when it is read, so it must be read
    before time moves on. Recording on the change of time read it one time
    unit late.
    """
    from mesa.experimental.continuous_values import ContinuousValue  # noqa: PLC0415

    class Battery(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.energy = ContinuousValue(self, 100.0, rate=-1.0)

        @property
        def charge(self):
            return self.energy.value

    model = Model()
    Battery(model)
    recorder = Recorder(model)
    recorder.record(model.states.track_agents(model.agents, "charge", "charge"))
    model.run_for(3)
    model.stop()

    df = recorder.datasets["charge"].to_pandas()
    assert df["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert df["charge"].tolist() == [100.0, 99.0, 98.0, 97.0]


def test_value_that_cannot_be_recorded_raises_at_collection(tmp_path):
    """A value that can't be recorded raises when collected, not when writing."""
    model = Model()
    model.value = 1
    model.states.track_model("state", fields=["value"])
    recorder = JSONRecorder(model, output_dir=tmp_path)
    recorder.record(model.states["state"])
    model.run_for(1)
    model.value = object()

    with pytest.raises(TypeError, match="column 'value' of State 'state' at time"):
        model.run_for(1)

    recorder.close()
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved == [{"time": 0.0, "value": 1}]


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
    model.run_for(1)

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
    if kind in ("json", "parquet"):
        assert (tmp_path / f"{name}.{kind}").exists()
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
    parquet.record(state, name="weekly", interval=7)
    sql = SQLRecorder(model)
    sql.record(state, name="weekly", interval=7)
    model.run_for(1)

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
    model.run_for(1)


@pytest.mark.parametrize("kind", RECORDER_KINDS)
def test_two_recorders_record_the_same_state(kind, tmp_path):
    """A name only has to be unique within one recorder."""
    model, state = _model_with_state()
    first = _recorder_for(kind, model, tmp_path).record(state)
    second = _recorder_for(kind, model, tmp_path / "second").record(state)
    model.run_for(1)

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


# ============================================================
# Recorders that write to files or a database
# ============================================================


OUTPUT_RECORDERS = [JSONRecorder, ParquetRecorder, SQLRecorder]


def _read_file(path):
    """Read a JSON or Parquet file without its recorder."""
    if path.suffix == ".json":
        rows = json.loads(path.read_text())
        return pd.DataFrame(rows)
    return pq.read_table(path).to_pandas()


class _Run(Model):
    """A model that records its own number, to tell runs apart."""

    def __init__(self, recorder_cls, tmp_path, run, **kwargs):
        """Initialize the model, with a recorder for the given kind of output."""
        super().__init__(rng=42)
        self.run_number = run
        state = self.states.track_model("runs", "run_number")
        if recorder_cls is SQLRecorder:
            kwargs["db_path"] = str(tmp_path / "runs.sqlite")
        else:
            kwargs["output_dir"] = tmp_path
        self.recorder = recorder_cls(self, **kwargs)
        self.data = self.recorder.record(state)

    def read_runs(self):
        """Return the recorded run numbers."""
        return self.data.to_pandas()["run_number"].tolist()


def _read_output(tmp_path):
    """Return the run numbers in the output, without a recorder."""
    (path,) = tmp_path.iterdir()
    if path.suffix == ".sqlite":
        with closing(sqlite3.connect(path)) as conn:
            return [run for (run,) in conn.execute("SELECT run_number FROM runs")]
    return [] if (df := _read_file(path)).empty else df["run_number"].tolist()


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_existing_output_is_refused(recorder_cls, tmp_path):
    """By default, record raises before the run if there is already data."""
    first = _Run(recorder_cls, tmp_path, 1)  # has written nothing yet
    with pytest.raises(ValueError, match=r"already data for dataset 'runs' in .*runs"):
        _Run(recorder_cls, tmp_path, 2)

    first.run_for(2)
    first.recorder.close()
    with pytest.raises(ValueError, match="already data for dataset 'runs'"):
        _Run(recorder_cls, tmp_path, 3)
    assert _read_output(tmp_path) == [1, 1]


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_recorder_can_be_used_after_a_refusal(recorder_cls, tmp_path):
    """After a refusal, the same recorder can record under another name."""
    first = _Run(recorder_cls, tmp_path, 1)
    model = Model()
    model.run_number = 2
    state = model.states.track_model("runs", "run_number")
    recorder = (
        SQLRecorder(model, first.recorder.db_path)
        if recorder_cls is SQLRecorder
        else recorder_cls(model, tmp_path)
    )
    with pytest.raises(ValueError, match="already data"):
        recorder.record(state)
    assert not recorder.datasets
    second = recorder.record(state, name="second")

    for run in (first, model):
        run.run_for(1)
    assert first.read_runs() == [1]
    assert second.to_pandas()["run_number"].tolist() == [2]


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_output_of_something_else_is_refused(recorder_cls, tmp_path):
    """A file or table that wasn't made by a recorder is safe as well."""
    if recorder_cls is SQLRecorder:
        with closing(sqlite3.connect(tmp_path / "runs.sqlite")) as conn:
            conn.execute("CREATE TABLE Runs (x)")  # SQLite ignores the case
            conn.commit()
    else:
        for suffix in ("json", "parquet"):
            (tmp_path / f"runs.{suffix}").write_text("mine")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="already data"):
        _Run(recorder_cls, tmp_path, 1)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before

    model = _Run(recorder_cls, tmp_path, 1, if_exists="replace")
    model.run_for(1)
    assert model.read_runs() == [1]


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
@pytest.mark.parametrize(
    "use",
    [
        lambda model: model.read_runs(),
        lambda model: model.recorder.clear(),
        lambda model: model.recorder.summary(),
        lambda model: (model.run_for(1), model.read_runs()),
        lambda model: (model.run_for(1), model.recorder.close()),
    ],
    ids=["read", "clear", "summary", "record", "close"],
)
def test_replaced_data_raises(recorder_cls, use, tmp_path):
    """An old dataset raises after a new run, and leaves the new data alone."""
    old = _Run(recorder_cls, tmp_path, 1)
    old.run_for(2)
    assert old.read_runs() == [1, 1]

    new = _Run(recorder_cls, tmp_path, 2, if_exists="replace")
    with pytest.raises(RuntimeError, match=r"'runs' in .* was replaced"):
        old.read_runs()
    new.run_for(2)  # as many rows as the old run
    assert new.read_runs() == [2, 2]

    with pytest.raises(RuntimeError, match=r"'runs' in .* was replaced"):
        use(old)
    assert new.read_runs() == [2, 2]
    new.recorder.clear()
    assert new.read_runs() == []


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_newest_run_stays_whatever_the_order_of_writing(recorder_cls, tmp_path):
    """Rows of older runs that are cleaned up late don't replace the newest run."""
    runs = [_Run(recorder_cls, tmp_path, i, if_exists="replace") for i in range(3)]
    if recorder_cls is SQLRecorder:  # writes right away
        runs[2].run_for(2)
    else:
        for i in range(3):
            runs[i].run_for(2)
    for i in (1, 0, 2):  # also cleans up the newest one, which writes its rows
        runs[i] = None
        gc.collect()
    assert _read_output(tmp_path) == [2, 2]


@pytest.mark.parametrize("recorder_cls", [JSONRecorder, ParquetRecorder])
@pytest.mark.parametrize("change", ["delete", "change", "copy"])
def test_changed_file_raises(recorder_cls, change, tmp_path):
    """A recorder doesn't write to a file that something else changed."""
    model = _Run(recorder_cls, tmp_path, 1)
    model.run_for(2)
    model.read_runs()
    (path,) = tmp_path.iterdir()
    match change:
        case "delete":
            path.unlink()
        case "change":
            path.write_text("something else")
        case "copy":
            copied = copy.deepcopy(model)
            copied.run_for(1)
            assert copied.read_runs() == [1, 1, 1]
    model.run_for(1)
    with pytest.raises(RuntimeError, match="was replaced, changed or deleted"):
        model.read_runs()


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_snapshot_that_is_already_written_can_be_replaced(recorder_cls, tmp_path):
    """Only the snapshot at the same time is replaced, also in the file."""
    model = _Run(recorder_cls, tmp_path, 1)
    model.recorder.record_now()
    model.read_runs()
    model.run_number = 2
    model.recorder.record_now()  # replaces the only rows
    assert model.read_runs() == [2]
    model.run_for(1)
    model.run_number = 3
    model.recorder.record_now()
    assert model.read_runs() == [2, 3]
    model.run_number = 4
    model.recorder.record_now()
    assert model.read_runs() == _read_output(tmp_path) == [2, 4]


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_close_writes_everything_and_stops_recording(recorder_cls, tmp_path):
    """The output is complete after closing, and the model can go on."""
    model = _Run(recorder_cls, tmp_path, 1)
    model.run_for(2)
    model.recorder.close()
    model.recorder.close()  # closing again does nothing
    assert _read_output(tmp_path) == [1, 1]

    model.run_number = 99
    model.run_for(2)
    model.stop()
    assert _read_output(tmp_path) == [1, 1]


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
def test_with_block_closes_the_recorder(recorder_cls, tmp_path):
    """The recorder is closed at the end of a with block, also after an error."""
    model = _Run(recorder_cls, tmp_path, 1)
    with pytest.raises(RuntimeError, match="boom"), model.recorder as recorder:
        assert recorder is model.recorder
        model.run_for(2)
        raise RuntimeError("boom")
    assert _read_output(tmp_path) == [1, 1]
    with pytest.raises(RuntimeError, match="has been closed"):
        model.read_runs()


@pytest.mark.parametrize("recorder_cls", OUTPUT_RECORDERS)
@pytest.mark.parametrize(
    "use",
    [
        lambda model: model.read_runs(),
        lambda model: model.recorder.clear(),
        lambda model: model.recorder.summary(),
        lambda model: model.recorder.record_now(),
        lambda model: model.recorder.record(model.states["runs"], name="again"),
    ],
    ids=["read", "clear", "summary", "record_now", "record"],
)
def test_closed_recorder_raises(recorder_cls, use, tmp_path):
    """A closed recorder can't be used, whatever its kind of output."""
    model = _Run(recorder_cls, tmp_path, 1)
    model.recorder.close()
    with pytest.raises(RuntimeError, match="this recorder has been closed"):
        use(model)


@pytest.mark.parametrize("recorder_cls", [JSONRecorder, ParquetRecorder])
def test_failed_write_leaves_the_file_and_the_rows(recorder_cls, tmp_path, monkeypatch):
    """If writing fails halfway, nothing is lost and writing can be tried again."""
    model = _Run(recorder_cls, tmp_path, 1)
    model.run_for(2)
    model.read_runs()
    (path,) = tmp_path.iterdir()
    before = path.read_bytes()
    model.run_number = 2
    model.run_for(1)

    if recorder_cls is JSONRecorder:
        write_at = _JSONFile._write_at

        def fail(f, start, data):
            monkeypatch.undo()  # putting back the old end works
            write_at(f, start, data[: len(data) // 2])
            raise OSError("disk full")

        monkeypatch.setattr(_JSONFile, "_write_at", staticmethod(fail))
    else:

        def fail(table, where, **kwargs):
            Path(where).write_bytes(b"half")
            raise OSError("disk full")

        monkeypatch.setattr(pq, "write_table", fail)

    with pytest.raises(OSError, match="disk full"):
        model.recorder.close()
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before

    model.recorder.close()
    assert _read_output(tmp_path) == [1, 1, 2]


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


@pytest.mark.parametrize("attempts", [3, None])
def test_parquet_recorder_waits_for_a_file_that_is_being_read(
    tmp_path, monkeypatch, attempts
):
    """Windows can't replace an open file, so try again, and raise if it stays open."""
    model = MockModel(n=2)
    recorder = ParquetRecorder(model, output_dir=tmp_path)
    data = recorder.record(model.states["numpy_data"])
    model.run_for(1)

    replace, clock, refused = os.replace, [0.0], []

    def refuse(source, target):
        if attempts is None or len(refused) < attempts:
            refused.append(target)
            raise PermissionError("the file is open")
        replace(source, target)

    module = "mesa.experimental.data_collection.recorders"
    monkeypatch.setattr(f"{module}.os.replace", refuse)
    monkeypatch.setattr(f"{module}.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        f"{module}.sleep", lambda duration: clock.__setitem__(0, clock[0] + duration)
    )
    if attempts is None:
        with pytest.raises(PermissionError):
            data.to_pandas()
        monkeypatch.undo()  # the rows are still there once the file is free
    df = data.to_pandas()
    assert len(df) == 2
    assert os.listdir(tmp_path) == ["numpy_data.parquet"]
