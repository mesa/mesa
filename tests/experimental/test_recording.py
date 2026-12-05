"""Tests for the recording prototype."""

import numpy as np
import pandas as pd
import pytest

from mesa import Agent, Model
from mesa.experimental import recording
from mesa.experimental.recording import ModelData, ParquetSink
from mesa.time import Schedule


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
    """A model with a counter and walkers, recorded every time unit."""

    def __init__(self, n=2):
        """Init."""
        super().__init__()
        self.count = 0
        Walker.create_agents(self, n)
        self.data = ModelData(self)

    def step(self):
        """Count and step the walkers."""
        self.count += 1
        self.agents.do("step")


def test_samples_are_stored_at_the_model_time_they_were_taken():
    """A sample at time t sees model.time == t and the state after step t."""
    model = Counter()
    model.data.track_model("stats", "count", now=lambda m: m.time).record()
    model.run_for(3)
    df = model.data.to_pandas("stats")
    assert df["time"].tolist() == [0, 1, 2, 3]
    assert df["now"].tolist() == [0, 1, 2, 3]
    assert df["count"].tolist() == [0, 1, 2, 3]


def test_agent_tables_have_a_row_per_agent_keyed_by_unique_id():
    """Agent tables follow the agent set, also when agents are removed."""
    model = Counter(n=3)
    model.data.track_agents(model.agents, "walkers", "wealth").record()
    model.run_for(1)
    next(iter(model.agents)).remove()
    model.run_for(1)
    df = model.data.to_pandas("walkers")
    assert list(df.columns) == ["unique_id", "wealth", "time"]
    assert df.groupby("time").size().tolist() == [3, 3, 2]


def test_schedules_sample_at_fractional_intervals_and_between_events():
    """Samples follow the schedule, not the steps or events of the model."""
    model = Model()
    model.value = 0

    def bump():
        model.value += 1

    for t in (0.4, 1.3):
        model.schedule_event(bump, at=t)
    data = ModelData(model)
    data.track_model("state", "value").record(Schedule(interval=0.5))
    model.run_until(2)
    df = data.to_pandas("state")
    assert df["time"].tolist() == [0, 0.5, 1, 1.5, 2]
    assert df["value"].tolist() == [0, 1, 1, 2, 2]


def test_a_run_ending_between_samples_adds_a_final_sample():
    """The state at the end of a run is kept even if it is off the schedule."""
    model = Counter()
    model.data.track_model("stats", "count").record(Schedule(interval=2))
    model.run_for(3)
    assert model.data.to_pandas("stats")["time"].tolist() == [0, 2, 3]


def test_manual_tables_are_only_sampled_when_asked():
    """A manual table has no schedule and no extra sample at run end."""
    model = Counter()
    model.data.track_model("stats", "count").record(manual=True)
    model.run_for(2)
    model.data.sample("stats")
    model.run_for(1)
    assert model.data.to_pandas("stats")["time"].tolist() == [2]
    with pytest.raises(ValueError, match="not both"):
        model.data.track_model("other", "count").record(
            Schedule(interval=2), manual=True
        )


def test_recorded_history_does_not_change_when_agents_do():
    """Lists are copied into the history, so later changes don't affect it."""
    model = Counter(n=1)
    model.data.track_agents(model.agents, "walkers", "history").record()
    model.run_for(2)
    assert model.data.to_pandas("walkers")["history"].map(list).tolist() == [
        [],
        [2],
        [2, 3],
    ]


def test_column_types_are_fixed_by_the_first_data_and_only_widen():
    """Ints widen to floats; other changes of type raise."""
    model = Counter(n=1)
    model.data.track_model("stats", "count").record()
    model.run_for(1)
    model.count = 1.5
    model.data.sample("stats")
    assert model.data.to_pandas("stats")["count"].tolist() == [0, 1.5]
    model.count = "many"
    model.data.sample("stats")
    with pytest.raises(TypeError, match="don't fit"):
        model.data.history("stats")


@pytest.mark.parametrize("value", [object(), {"a": 1}, 2**70])
def test_values_that_cannot_be_stored_are_rejected(value):
    """Only numbers, bools, strings and lists of these can be recorded."""
    model = Counter(n=0)
    model.thing = value
    with pytest.raises(TypeError, match="can't record"):
        model.data.track_model("stats", "thing").record()
        model.run_for(1)


def test_table_declarations_are_checked():
    """Names are unique, columns are given, and reserved names are refused."""
    model = Counter()
    model.data.track_model("stats", "count")
    with pytest.raises(ValueError, match="already exists"):
        model.data.track_model("stats", "count")
    with pytest.raises(ValueError, match="one or more columns"):
        model.data.track_model("empty")
    with pytest.raises(ValueError, match="reserved"):
        model.data.track_model("clash", time="count")
    with pytest.raises(ValueError, match="added automatically"):
        model.data.track_agents(model.agents, "walkers", unique_id="wealth")


def test_history_since_returns_only_later_samples():
    """``since`` gives the samples from a time onward, e.g. for live plots."""
    model = Counter()
    model.data.track_model("stats", "count").record()
    model.run_for(3)
    assert model.data.to_pandas("stats", since=2)["time"].tolist() == [2, 3]


def test_history_can_be_read_as_polars():
    """Polars reads the Arrow history without copying it through pandas."""
    pl = pytest.importorskip("polars")
    model = Counter()
    model.data.track_model("stats", "count").record()
    model.run_for(2)
    df = model.data.to_polars("stats", since=1)
    assert isinstance(df, pl.DataFrame)
    assert df["count"].to_list() == [1, 2]


def test_events_keep_the_time_they_were_added_at():
    """Event rows get their own time, independent of any sampling schedule."""
    model = Counter()
    trades = model.data.events("trades", "giver", "amount").record()
    model.run_for(1)
    model.schedule_event(model.step, at=1.5)  # an event between steps
    trades.add_row(giver=1, amount=0.5)
    model.run_until(1.5)
    trades.add_row(giver=2, amount=1.5)
    df = model.data.to_pandas("trades")
    assert df.to_dict("list") == {
        "time": [1.0, 1.5],
        "giver": [1, 2],
        "amount": [0.5, 1.5],
    }


def test_events_are_only_kept_when_recorded_and_checked_for_columns():
    """Rows of a table that isn't recorded are dropped; columns must match."""
    model = Counter()
    trades = model.data.events("trades", "giver")
    trades.add_row(giver=1)
    trades.record()
    trades.add_row(giver=2)
    assert model.data.to_pandas("trades")["giver"].tolist() == [2]
    with pytest.raises(ValueError, match="expected columns"):
        trades.add_row(receiver=1)
    with pytest.raises(ValueError, match="takes no schedule"):
        model.data.events("other", "x").record(Schedule(interval=2))


def test_fields_are_recorded_whole_as_arrays():
    """A field's samples stack into an array with time as the first axis."""
    model = Counter()
    model.layer = np.zeros((2, 3))
    model.data.field("layer", lambda: model.layer).record()
    model.run_for(1)
    model.layer += 1  # changes after a sample don't change it
    model.run_for(1)
    times, arrays = model.data.history("layer")
    assert times.tolist() == [0, 1, 2]
    assert arrays.shape == (3, 2, 3)
    assert arrays[:, 0, 0].tolist() == [0, 0, 1]
    model.layer = np.zeros((3, 3))
    with pytest.raises(ValueError, match="shape changed"):
        model.run_for(1)


def test_parquet_sink_writes_rows_of_each_run(tmp_path):
    """Each run's rows are appended to the table's file."""
    for x in (0, 1):
        model = Model()
        model.x = x
        model.data = ModelData(model, sinks=(ParquetSink(tmp_path / str(model.x)),))
        model.data.track_model("stats", "x").record()
        model.run_for(1)
        model.run_for(1)  # a second run appends to the same file
        model.data.close()
    df = pd.concat(pd.read_parquet(tmp_path / f"{i}/stats.parquet") for i in (0, 1))
    assert df["time"].tolist() == [0, 1, 2, 0, 1, 2]
    assert df["x"].tolist() == [0, 0, 0, 1, 1, 1]


def test_sinks_receive_rows_during_a_run(monkeypatch):
    """Full chunks go to the sinks right away, not only when a run ends."""

    class ListSink:
        def __init__(self):
            self.rows = []

        def write(self, name, table):
            self.rows += table["giver"].to_pylist()

    monkeypatch.setattr(recording, "_CHUNK_ROWS", 2)
    sink = ListSink()
    model = Model()
    trades = ModelData(model, sinks=(sink,)).events("trades", "giver").record()
    trades.add_row(giver=1)
    assert sink.rows == []
    trades.add_row(giver=2)
    assert sink.rows == [1, 2]
