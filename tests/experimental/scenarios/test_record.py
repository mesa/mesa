"""Tests for ``RunConfiguration.record``."""

import pyarrow as pa
import pytest

from mesa import Model
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenarios import (
    ModelInstantiationException,
    RunConfiguration,
    run_scenarios,
)
from mesa.scenarios import Scenario
from mesa.time import Schedule


class _Market(Model):
    """Adds one trade in every step, and has no recorder."""

    def __init__(self, scenario=None, warm_up=0, stop_at=None):
        super().__init__(scenario=scenario)
        self.n_trades = 0
        self.stop_at = stop_at
        self.states.track_model("market", fields="n_trades")
        self.trades = self.states.track_table(
            "trades", fields="nr", clear_schedule=None
        )
        if warm_up:
            self.run_for(warm_up)

    def step(self):
        self.n_trades += 1
        self.trades.add_row({"nr": self.n_trades})
        if self.n_trades == self.stop_at:
            self.stop()


class _Quiet(Model):
    """A model in which nothing happens."""

    def __init__(self, scenario=None):
        super().__init__(scenario=scenario)
        self._default_schedule.pause()
        self.value = 1
        self.states.track_model("state", fields="value")


def _config(model_class=_Market, config_class=RunConfiguration, **model_kwargs):
    return config_class(model_class, until=10, model_kwargs=model_kwargs)


def _run(config):
    """Return the output of a run, as plain values."""
    return {name: table.to_pydict() for name, table in config(Scenario()).items()}


@pytest.mark.parametrize("schedule", [5, Schedule(interval=5)])
def test_records_only_what_is_asked(schedule):
    """A state is recorded at its times, and the others aren't recorded."""
    config = _config()
    config.record("market", schedule=schedule)
    times = [0, 5, 10]
    assert _run(config) == {"market": {"time": times, "n_trades": times}}


@pytest.mark.parametrize(("stop_at", "end"), [(None, 10), (7, 7)])
def test_one_state_at_an_interval_and_at_the_end(stop_at, end):
    """The end is also recorded if the model stops itself earlier."""
    config = _config(stop_at=stop_at)
    config.record("market", schedule=4)
    config.record("market", name="final", schedule="end")
    output = _run(config)
    assert output["market"]["time"] == [t for t in (0, 4, 8) if t <= end]
    assert output["final"] == {"time": [end], "n_trades": [end]}


def test_every_row_of_a_table():
    """A table that is never cleared has every row at the end."""
    config = _config()
    config.record("trades", schedule="end")
    assert _run(config)["trades"]["nr"] == list(range(1, 11))


def test_recording_starts_after_a_warm_up():
    """An interval counts from the time at which the model was created."""
    config = _config(warm_up=3)
    config.record("market", schedule=5)
    assert _run(config)["market"]["time"] == [3, 8]


def test_repeat_unchanged_is_passed_on():
    """A model without events only has its first recording."""
    config = _config(_Quiet)
    config.record("state", repeat_unchanged=False)
    assert _run(config)["state"]["time"] == [0]


def test_unknown_state():
    """The run fails before the model takes its first step."""
    config = _config()
    config.record("wealth")
    with pytest.raises(ModelInstantiationException) as raised:
        _run(config)
    message = str(raised.value.__cause__)
    assert "no state 'wealth' to record. Its states are: 'market', 'trades'" in message


@pytest.mark.parametrize(
    ("state", "kwargs", "error", "match"),
    [
        (5, {}, TypeError, "name of a state"),
        ("market", {"schedule": None}, TypeError, "got None"),
        ("market", {"schedule": "start"}, TypeError, "got 'start'"),
        ("market", {"name": "a/b"}, ValueError, "a/b"),
        ("trades", {}, ValueError, "already has"),
    ],
)
def test_refused_recording(state, kwargs, error, match):
    """A mistake raises at once, and the configuration stays as it was."""
    config = _config()
    config.record("trades")
    with pytest.raises(error, match=match):
        config.record(state, **kwargs)
    assert list(config.recordings) == ["trades"]


def test_end_is_recorded_if_run_model_does_not_stop():
    """The run is then stopped after it."""

    class NoStopConfiguration(RunConfiguration):
        def run_model(self, model):
            model.run_until(self.until)

    config = _config(config_class=NoStopConfiguration)
    config.record("market", schedule="end")
    assert _run(config)["market"]["time"] == [10]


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

    config = _config(RecordingMarket)
    config.record("market", schedule="end")
    assert list(_run(config)) == ["market"]

    config = _config(RecordingMarket, BothConfiguration)
    config.record("market", schedule="end")
    output = _run(config)
    assert output["market"]["time"] == [10]
    assert output["own"]["time"] == [0, 5, 10]


def test_nothing_to_record():
    """This raises before the first run, unless there is another output."""

    class TimeConfiguration(RunConfiguration):
        def extract_output(self, model):
            return {"end": pa.table({"time": [model.time]})}

    with pytest.raises(ValueError, match="doesn't say what to record"):
        run_scenarios([Scenario()], _config(), progress=False)
    store = run_scenarios(
        [Scenario()], _config(config_class=TimeConfiguration), progress=False
    )
    assert store.to_pandas("end")["time"].to_list() == [10]
