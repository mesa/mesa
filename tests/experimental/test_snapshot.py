"""Tests for the value rules of snapshots, moved from the recording prototype."""

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import DataRecorder, DatasetConfig, Snapshot


class Walker(Agent):
    """An agent whose wealth grows by one each step."""

    def __init__(self, model):
        """Init."""
        super().__init__(model)
        self.wealth = 1
        self.history = []

    def step(self):
        """Grow."""
        self.wealth += 1
        self.history.append(self.wealth)


class Counter(Model):
    """A model with a counter and walkers."""

    def __init__(self, n=2):
        """Init."""
        super().__init__()
        self.count = 0
        Walker.create_agents(self, n)

    def step(self):
        """Count and step the walkers."""
        self.count += 1
        self.agents.do("step")


def test_recorded_history_does_not_change_when_agents_do():
    """Lists are copied into the history, so later changes don't affect it."""
    model = Counter(n=1)
    model.data_registry.track_agents(model.agents, "walkers", fields=["history"])
    recorder = DataRecorder(model, {"walkers": DatasetConfig()})
    model.run_for(2)
    history = recorder.get_table_dataframe("walkers")["history"]
    assert history.map(list).tolist() == [[], [2], [2, 3]]


def test_column_types_are_fixed_by_the_first_data_and_only_widen():
    """Ints widen to floats; other changes of type raise."""
    model = Counter(n=1)
    model.data_registry.track_model(model, "stats", fields=["count"])
    recorder = DataRecorder(model, {"stats": DatasetConfig()})
    model.run_for(1)
    model.count = 1.5
    recorder.collect()
    assert recorder.get_table_dataframe("stats")["count"].tolist() == [0, 1.5]
    model.count = "many"
    with pytest.raises(TypeError, match="don't fit"):
        recorder.collect()


@pytest.mark.parametrize(
    ("first", "second"),
    [(2**53 + 1, 1.5), (1.5, 2**53 + 1), ([2**53 + 1], [1.5]), ([1.5], [2**53 + 1])],
)
def test_ints_a_float_cannot_hold_are_not_mixed_with_floats(first, second):
    """Ints beyond 2**53 and floats don't go in one column, in either order."""
    model = Counter(n=0)
    model.thing = first
    model.data_registry.track_model(model, "stats", fields=["thing"])
    recorder = DataRecorder(model, {"stats": DatasetConfig()})
    recorder.collect()
    model.run_for(1)
    model.thing = second
    with pytest.raises(TypeError, match="can't hold exactly"):
        recorder.collect()
    # the rejected value changed nothing: the first one can still be recorded
    model.thing = first
    recorder.collect()
    assert recorder.get_table_dataframe("stats")["thing"].tolist() == [first, first]


def test_ints_a_float_cannot_hold_are_rejected_next_to_a_float():
    """Within one snapshot, a big int next to a float is rejected as well."""
    model = Counter(n=2)
    first, second = model.agents
    first.wealth, second.wealth = 2**53 + 1, 1.5
    model.data_registry.track_agents(model.agents, "walkers", fields=["wealth"])
    recorder = DataRecorder(model, {"walkers": DatasetConfig()})
    with pytest.raises(TypeError, match="can't record"):
        recorder.collect()


def test_ints_beyond_2_53_are_recorded_exactly():
    """A column of big ints alone keeps every digit, also after 2**53 is passed."""
    model = Counter(n=0)
    model.thing = 5
    model.data_registry.track_model(model, "stats", fields=["thing"])
    recorder = DataRecorder(model, {"stats": DatasetConfig()})
    recorder.collect()
    model.run_for(1)
    model.thing = 2**53 + 1
    recorder.collect()
    assert recorder.get_table_dataframe("stats")["thing"].tolist() == [5, 2**53 + 1]


@pytest.mark.parametrize("value", [object(), {"a": 1}, 2**70])
def test_values_that_cannot_be_stored_are_rejected(value):
    """Only numbers, bools, strings and lists of these can be recorded."""
    model = Counter(n=0)
    model.thing = value
    model.data_registry.track_model(model, "stats", fields=["thing"])
    model.recorder = DataRecorder(model, {"stats": DatasetConfig()})
    with pytest.raises(TypeError, match="can't record"):
        model.run_for(1)


def test_ints_that_go_into_a_float_column_are_recorded_as_floats():
    """An int after floats fits the column and is stored as a float."""
    model = Counter(n=0)
    model.thing = 1.5
    model.data_registry.track_model(model, "stats", fields=["thing"])
    recorder = DataRecorder(model, {"stats": DatasetConfig()})
    recorder.collect()
    model.run_for(1)
    model.thing = 2
    recorder.collect()
    _, snapshot = recorder.storage["stats"].blocks[-1]
    assert snapshot.columns["thing"].dtype == np.float64
    assert recorder.get_table_dataframe("stats")["thing"].tolist() == [1.5, 2.0]


def test_lists_of_unequal_length_are_recorded():
    """Agents can hold lists of different lengths in the same column."""
    model = Counter(n=2)
    first, second = model.agents
    first.history, second.history = [1], [1, 2]
    model.data_registry.track_agents(model.agents, "walkers", fields=["history"])
    recorder = DataRecorder(model, {"walkers": DatasetConfig()})
    recorder.collect()
    history = recorder.get_table_dataframe("walkers")["history"]
    assert history.map(list).tolist() == [[1], [1, 2]]


def test_agent_dataset_with_dirty_flag_records_the_cached_data():
    """With use_dirty_flag, what is recorded is what ``.data`` returns."""
    model = Counter(n=1)
    dataset = model.data_registry.track_agents(
        model.agents, "walkers", fields=["wealth"], use_dirty_flag=True
    )
    recorder = DataRecorder(model, {"walkers": DatasetConfig()})
    recorder.collect()
    next(iter(model.agents)).wealth = 5
    recorder.collect()  # not marked dirty, so the cached wealth is recorded again
    assert recorder.get_table_dataframe("walkers")["wealth"].tolist() == [1]
    dataset.set_dirty_flag()
    recorder.collect()
    assert recorder.get_table_dataframe("walkers")["wealth"].tolist() == [5]


def test_snapshot_from_rows_without_a_schema():
    """Without a schema the rows become columns as they are, unchecked."""
    rows = [{"point": 1, "value": 0.5}, {"point": 2, "value": 1.5}]
    snapshot = Snapshot.from_rows(["point", "value"], rows, key=("point",))
    assert len(snapshot) == 2
    assert snapshot.columns["point"].tolist() == [1, 2]
    assert snapshot.to_records(time=3) == [
        {"point": 1, "value": 0.5, "time": 3},
        {"point": 2, "value": 1.5, "time": 3},
    ]


def test_snapshot_rejects_columns_that_do_not_belong_together():
    """Columns must be equally long and contain the key columns."""
    with pytest.raises(ValueError, match="unequal lengths"):
        Snapshot({"point": np.array([1, 2]), "value": np.array([0.5])})
    with pytest.raises(ValueError, match="not in the snapshot"):
        Snapshot({"value": np.array([0.5])}, key=("point",))
