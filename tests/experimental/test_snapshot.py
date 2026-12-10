"""Tests for the value rules of snapshots, moved from the recording prototype."""

import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import DataRecorder, DatasetConfig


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


@pytest.mark.parametrize("value", [object(), {"a": 1}, 2**70])
def test_values_that_cannot_be_stored_are_rejected(value):
    """Only numbers, bools, strings and lists of these can be recorded."""
    model = Counter(n=0)
    model.thing = value
    model.data_registry.track_model(model, "stats", fields=["thing"])
    model.recorder = DataRecorder(model, {"stats": DatasetConfig()})
    with pytest.raises(TypeError, match="can't record"):
        model.run_for(1)
