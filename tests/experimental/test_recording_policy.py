"""Tests for RecordingPolicy and recording on its grid."""

import dataclasses

import pytest

from mesa.experimental.data_collection import (
    DataRecorder,
    RecordingPolicy,
    TableDataSet,
)
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model

# ============================================================
# RecordingPolicy
# ============================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interval": 0},
        {"interval": -5},
        {"start_time": -1},
        {"start_time": 4, "end_time": 2},
        {"start_time": 4, "end_time": 4},
    ],
)
def test_policy_rejects_invalid_arguments(kwargs):
    """Interval must be positive, start_time not negative, end_time after start_time."""
    with pytest.raises(ValueError):
        RecordingPolicy(**kwargs)


def test_policy_cannot_be_changed():
    """A policy is fixed once created, so it can be shared."""
    policy = RecordingPolicy()
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.interval = 2


@pytest.mark.parametrize(
    ("policy", "args", "expected"),
    [
        # grid times from the current time up to, not including, the new time
        (RecordingPolicy(), (None, 0, 3), [0, 1, 2]),
        (RecordingPolicy(interval=5), (None, 7, 23), [10, 15, 20]),
        # nothing after the last recorded grid time is repeated
        (RecordingPolicy(), (1, 1, 3), [2]),
        # grid times before the current time are in the past
        (RecordingPolicy(), (None, 2.5, 4), [3]),
        # start and end of the grid
        (RecordingPolicy(start_time=4, interval=2), (None, 0, 9), [4, 6, 8]),
        (RecordingPolicy(end_time=2), (None, 0, 9), [0, 1, 2]),
        # only the first of several grid times
        (RecordingPolicy(interval=5, repeat_unchanged=False), (None, 7, 23), [10]),
        # grid times are computed from start_time and rounded
        (RecordingPolicy(interval=0.1), (0.2, 0.30000000000000004, 0.4), [0.3]),
    ],
)
def test_find_due_times(policy, args, expected):
    """find_due_times gives the grid times passed when time advances."""
    assert policy.find_due_times(*args) == expected


def test_find_due_times_including_the_new_time():
    """When a run stops, the stop time itself can be due."""
    policy = RecordingPolicy(interval=2)
    assert policy.find_due_times(2, 4, 4, include_new_time=True) == [4]
    assert policy.find_due_times(2, 5, 5, include_new_time=True) == []
    assert policy.find_due_times(4, 4, 4, include_new_time=True) == []


def test_grid_times_do_not_drift():
    """Grid times are computed, not added up, so the 1000th one is exact."""
    policy = RecordingPolicy(interval=0.1)
    times = policy.find_due_times(None, 0, 100.05)
    assert len(times) == 1001
    assert times[-1] == 100.0


# ============================================================
# Recording on the grid
# ============================================================


class Stepper(Model):
    """A model that counts its steps."""

    def __init__(self):
        """Initialize the model."""
        super().__init__(rng=1)
        self.steps = 0
        self.data_registry.track_model(self, "state", fields=["steps"])

    def step(self):
        """Count a step."""
        self.steps += 1


def _rows(recorder, name="state", field="steps"):
    df = recorder.get_table_dataframe(name)
    return list(zip(df["time"].tolist(), df[field].tolist()))


@pytest.mark.parametrize("pauses", [[], [1.5], [1, 2.5, 3]])
def test_pausing_a_run_does_not_change_the_rows(pauses):
    """The rows are the same whether or not a run is split into several calls.

    The row at 1.5 holds the state after the step at 1, which is the state of
    the model at 1.5.
    """
    model = Stepper()
    recorder = DataRecorder(model, {"state": RecordingPolicy(interval=1.5)})

    for time in pauses:
        model.run_until(time)
    model.run_until(4)

    assert _rows(recorder)[:3] == [(0.0, 0), (1.5, 1), (3.0, 3)]


class Jumper(Model):
    """A model whose only events are at the given times."""

    def __init__(self, times):
        """Initialize the model."""
        super().__init__(rng=1)
        self._default_schedule.pause()  # only the events scheduled here
        self.value = 0
        self.data_registry.track_model(self, "state", fields=["value"])
        for time in times:
            self.schedule_event(self.increase, at=time)

    def increase(self):
        """Increase the value."""
        self.value += 1


@pytest.mark.parametrize(
    ("repeat_unchanged", "expected"),
    [
        (True, [(0.0, 0), (5.0, 0), (10.0, 1), (15.0, 1), (20.0, 1), (25.0, 2)]),
        (False, [(0.0, 0), (10.0, 1), (25.0, 2)]),
    ],
)
def test_several_grid_times_between_two_events(repeat_unchanged, expected):
    """Each grid time between two events holds the state since the first event.

    With repeat_unchanged=False only the first of them is recorded.
    """
    model = Jumper([7, 23])
    policy = RecordingPolicy(interval=5, repeat_unchanged=repeat_unchanged)
    recorder = DataRecorder(model, {"state": policy})

    model.run_until(26)

    assert _rows(recorder, field="value") == expected


def test_announcing_again_takes_the_snapshots_again():
    """A handler that schedules an event before the announced time is recorded.

    The first announcement from 0 is to 5. The handler then schedules an event
    at 2, so the model announces again from 0, now to 2. The snapshots taken for
    2, 3 and 4 at the first announcement are discarded and taken again once the
    event at 2 has run.
    """

    class Model2(Jumper):
        def on_advancing(self, signal):
            if self.time == 0 and signal.additional_kwargs["new_time"] == 5:
                self.schedule_event(self.increase, at=2)

    model = Model2([5])
    recorder = DataRecorder(model, {"state": RecordingPolicy()})
    model.observe("model", ModelSignals.TIME_ADVANCING, model.on_advancing)

    model.run_until(6)

    assert _rows(recorder, field="value") == [
        (0.0, 0),
        (1.0, 0),
        (2.0, 1),
        (3.0, 1),
        (4.0, 1),
        (5.0, 2),
        (6.0, 2),
    ]


def test_a_policy_can_be_shared():
    """One policy can be used for several datasets and recorders."""
    model = Stepper()
    model.data_registry.track_model(model, "copy", fields=["steps"])
    every_two = RecordingPolicy(interval=2)
    first = DataRecorder(model, {"state": every_two, "copy": every_two})
    second = DataRecorder(model, {"state": every_two})

    model.run_until(3)
    model.run_until(5)

    expected = [(0.0, 0), (2.0, 2), (4.0, 4)]
    assert _rows(first) == _rows(first, "copy") == _rows(second) == expected


def test_table_rows_are_recorded_once_over_several_grid_times():
    """Appended rows go into the first snapshot, not into every grid time."""

    class TableModel(Model):
        def __init__(self):
            super().__init__(rng=1)
            self._default_schedule.pause()
            self.table = self.data_registry.create_dataset(
                TableDataSet, "events", fields="what"
            )
            self.schedule_event(self.add, at=1)

        def add(self):
            self.table.add_row({"what": 1})

    model = TableModel()
    recorder = DataRecorder(model, {"events": RecordingPolicy()})

    model.run_until(5)

    df = recorder.get_table_dataframe("events")
    assert df["what"].tolist() == [1]
    assert df["time"].tolist() == [1.0]
