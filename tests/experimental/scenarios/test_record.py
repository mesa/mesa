"""Tests for the ``record`` argument of ``RunConfiguration``."""

import pyarrow as pa
import pytest

from mesa import Model
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenarios import (
    ModelInstantiationException,
    RunConfiguration,
)
from mesa.scenarios import Scenario
from mesa.time import Schedule


class _Market(Model):
    """Adds one trade in every step, and has no recorder."""

    def __init__(self, scenario=None, clear_schedule=3, warm_up=0, stop_at=None):
        super().__init__(scenario=scenario)
        self.n_trades = 0
        self.stop_at = stop_at
        self.states.track_model("market", fields="n_trades")
        self.trades = self.states.track_table(
            "trades", fields="nr", clear_schedule=clear_schedule
        )
        if warm_up:
            self.run_for(warm_up)

    def step(self):
        self.n_trades += 1
        self.trades.add_row({"nr": self.n_trades})
        if self.n_trades == self.stop_at:
            self.stop()


def _run(record=None, model_class=_Market, **model_kwargs):
    """Return the output of a run until time 10, as plain values."""
    config = RunConfiguration(
        model_class, until=10, record=record, model_kwargs=model_kwargs
    )
    return {name: table.to_pydict() for name, table in config(Scenario()).items()}


@pytest.mark.parametrize("when", [5, Schedule(interval=5)])
def test_records_only_what_is_asked(when):
    """A state is recorded at its times, and the others aren't recorded."""
    times = [0, 5, 10]
    assert _run({"market": when}) == {"market": {"time": times, "n_trades": times}}


@pytest.mark.parametrize(("stop_at", "end"), [(None, 10), (7, 7)])
def test_records_the_end(stop_at, end):
    """Also if the model stops itself earlier."""
    output = _run({"market": "end"}, stop_at=stop_at)
    assert output == {"market": {"time": [end], "n_trades": [end]}}


def test_without_record_all_states_are_recorded_at_the_end():
    """A table that is cleared still gives all its rows."""
    output = _run()
    assert output["market"] == {"time": [10], "n_trades": [10]}
    assert output["trades"]["nr"] == list(range(1, 11))


@pytest.mark.parametrize("stop_at", [None, 9])
def test_every_row_of_a_cleared_table_is_recorded_once(stop_at):
    """A table is recorded before each time it is cleared, and at the end."""
    output = _run({"trades": "all"}, stop_at=stop_at)
    assert output["trades"]["nr"] == list(range(1, (stop_at or 10) + 1))


@pytest.mark.parametrize("clear_schedule", [None, 3])
def test_every_row_is_recorded_if_the_model_clears_the_table(clear_schedule):
    """Also if the model clears it twice at the same time, or as its last action."""

    class ClearingModel(_Market):
        def step(self):
            for _ in range(2):
                super().step()
                self.trades.clear()
            if self.time < 10:
                super().step()

    output = _run({"trades": "all"}, ClearingModel, clear_schedule=clear_schedule)
    assert output["trades"]["nr"] == list(range(1, 30))


@pytest.mark.parametrize("record", [None, {"trades": "end"}])
def test_end_of_a_table_is_its_final_state(record):
    """A table that the model clears and fills again isn't recorded before the end."""

    class RefillingModel(_Market):
        def step(self):
            self.trades.clear()
            super().step()

    output = _run(record, RefillingModel, clear_schedule=None)
    assert output["trades"] == {"time": [10], "nr": [10]}


def test_time_of_a_scheduled_clear():
    """This is the time in the schedule, also if nothing happens at that time."""

    class EventModel(Model):
        def __init__(self, scenario=None):
            super().__init__(scenario=scenario)
            self.trades = self.states.track_table(
                "trades", fields="nr", clear_schedule=4
            )
            for time in (3, 6, 9):
                self.schedule_event(
                    self.trades.add_row, at=time, function_args=[{"nr": time}]
                )

    output = _run({"trades": "all"}, EventModel)
    assert output["trades"] == {"time": [4, 8, 10], "nr": [3, 6, 9]}


def test_recording_starts_after_a_warm_up():
    """Rows that were cleared during the warm-up are gone."""
    output = _run({"market": 5, "trades": "all"}, warm_up=5)
    assert output["market"]["time"] == [5, 10]
    assert output["trades"]["nr"] == [4, 5, 6, 7, 8, 9, 10]


def test_table_without_a_clear_schedule():
    """Every recording holds the whole table, as with a Recorder."""
    output = _run({"trades": 5}, clear_schedule=None)
    assert output["trades"]["nr"] == [*range(1, 6), *range(1, 11)]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"wealth": "end"}, "no state 'wealth' .* 'market', 'trades'"),
        ({"market": "all"}, "'market' is not a table"),
        ({"trades": 5}, "'trades' has a clear_schedule.* Use 'all'"),
    ],
)
def test_record_that_does_not_fit_the_model(record, message):
    """The run fails before the model takes its first step."""
    with pytest.raises(ModelInstantiationException) as raised:
        _run(record)
    with pytest.raises(ValueError, match=message):
        raise raised.value.__cause__


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (["market"], "must be a dict"),
        (
            {"market": None},
            r"record\['market'\] must be a number, a Schedule, 'end' or 'all'",
        ),
        ({"market": "start"}, "got 'start'"),
    ],
)
def test_record_of_a_wrong_type(record, message):
    """The configuration can't be made."""
    with pytest.raises(TypeError, match=message):
        RunConfiguration(_Market, until=10, record=record)


def test_end_is_recorded_if_run_model_does_not_stop():
    """The run is then stopped after it."""

    class NoStopConfiguration(RunConfiguration):
        def run_model(self, model):
            model.run_until(self.until)

    record = {"market": 5, "trades": "all"}
    output = NoStopConfiguration(_Market, until=10, record=record)(Scenario())
    assert output["market"]["time"].to_pylist() == [0, 5, 10]
    assert output["trades"].num_rows == 10


def test_recorder_of_the_model_is_not_in_the_output():
    """A model can have its own recorder, which keeps working."""

    class RecordingMarket(_Market):
        def __init__(self, scenario=None):
            super().__init__(scenario=scenario)
            self.recorder = Recorder(self)
            self.recorder.record(self.states["market"], name="own", schedule=5)

    class BothConfiguration(RunConfiguration):
        def extract_output(self, model):
            own = model.recorder.datasets["own"].to_arrow()
            return super().extract_output(model) | {"own": own}

    assert list(_run({"market": "end"}, RecordingMarket)) == ["market"]
    output = BothConfiguration(RecordingMarket, until=10, record={"market": "end"})(
        Scenario()
    )
    assert output["market"]["time"].to_pylist() == [10]
    assert output["own"]["time"].to_pylist() == [0, 5, 10]


def test_model_without_states():
    """It needs its own extract_output, as there is nothing to record."""

    class TimeConfiguration(RunConfiguration):
        def extract_output(self, model):
            return {"end": pa.table({"time": [model.time]})}

    with pytest.raises(ModelInstantiationException) as raised:
        RunConfiguration(Model, until=5)(Scenario())
    assert "Model has no states to record" in str(raised.value.__cause__)
    assert RunConfiguration(Model, until=5, record={})(Scenario()) == {}
    assert TimeConfiguration(Model, until=5)(Scenario())["end"].num_rows == 1
