"""Tests for RecordingPolicy and recording on its grid."""

import dataclasses
import math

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
        {"interval": math.inf},
        {"interval": math.nan},
        {"start_time": math.inf},
        {"end_time": math.nan},
    ],
)
def test_policy_rejects_invalid_arguments(kwargs):
    """Interval must be finite and positive, start_time finite and not negative.

    end_time must come after start_time, and may be infinite.
    """
    with pytest.raises(ValueError):
        RecordingPolicy(**kwargs)


def test_policy_accepts_an_infinite_end_time():
    """An infinite end_time means recording never stops."""
    assert RecordingPolicy(end_time=math.inf).find_due_times(None, 0, 2) == [0, 1]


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


def test_find_due_times_with_interval_below_the_tolerance():
    """A tolerance wider than the interval must not overshoot new_time."""
    policy = RecordingPolicy(interval=1e-10, start_time=0.0)
    assert policy.find_due_times(None, 0.0, 5e-10, include_new_time=True) == [
        0.0,
        1e-10,
        2e-10,
        3e-10,
        4e-10,
        5e-10,
    ]
    assert policy.find_due_times(None, 0.0, 5e-10) == [
        0.0,
        1e-10,
        2e-10,
        3e-10,
        4e-10,
    ]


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


@pytest.mark.parametrize("pauses", [[], [5], [5.5], [2, 5, 8]])
def test_without_repeats_a_pause_adds_no_row(pauses):
    """With repeat_unchanged=False, only a recording time after an event is recorded.

    A pause between the events at 1 and 10 adds no row, and neither does stopping
    the model at 12, since no event ran after 10.
    """
    model = Jumper([1, 10])
    policy = RecordingPolicy(repeat_unchanged=False)
    recorder = DataRecorder(model, {"state": policy})

    for time in pauses:
        model.run_until(time)
    model.run_until(12)
    model.stop()

    assert _rows(recorder, field="value") == [(0.0, 0), (1.0, 1), (10.0, 2)]


def test_without_repeats_a_change_by_hand_waits_for_an_event():
    """A change made during a pause is recorded once an event has run."""
    model = Jumper([1, 10])
    recorder = DataRecorder(model, {"state": RecordingPolicy(repeat_unchanged=False)})

    model.run_until(5)
    model.value = 100
    model.run_until(12)

    assert _rows(recorder, field="value") == [(0.0, 0), (1.0, 1), (10.0, 101)]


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
    model.stop()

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


class Drifter(Model):
    """A model with an event every 0.1, whose times drift by rounding."""

    def __init__(self):
        """Initialize the model."""
        super().__init__(rng=1)
        self._default_schedule.pause()
        self.value = 0
        self.data_registry.track_model(self, "state", fields=["value"])
        self.schedule_event(self.tick, after=0.1)

    def tick(self):
        """Count and schedule the next tick."""
        self.value += 1
        self.schedule_event(self.tick, after=0.1)


def test_no_recording_time_is_missed_when_event_times_drift():
    """Event times added up from 0.1 drift above the recording times.

    Such a time still counts as the recording time it is close to, so none is
    skipped as being in the past.
    """
    model = Drifter()
    recorder = DataRecorder(model, {"state": RecordingPolicy(interval=0.1)})

    model.run_until(800)
    model.stop()

    df = recorder.get_table_dataframe("state")
    assert len(df) == 8001
    # the last tick is due just after 800, so it hasn't run yet
    assert df["value"].tolist()[:-1] == list(range(8000))


@pytest.mark.parametrize("pauses", [[], [0.3], [0.1, 0.2, 0.3]])
def test_pausing_at_a_drifted_time_does_not_change_the_rows(pauses):
    """A pause at 0.3, just before the event at 0.30000000000000004, changes nothing.

    The row at 0.3 holds the state after that event, as in a run without pauses.
    """
    model = Drifter()
    recorder = DataRecorder(model, {"state": RecordingPolicy(interval=0.1)})

    for time in pauses:
        model.run_until(time)
    model.run_until(0.45)

    df = recorder.get_table_dataframe("state")
    assert df["time"].tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert df["value"].tolist() == [0, 1, 2, 3, 4]


def test_collect_at_a_drifted_time_replaces_the_recording_time():
    """collect() at 0.30000000000000004 and the recording time 0.3 share a row."""

    class Collector(Drifter):
        def tick(self):
            super().tick()
            if self.value == 3:
                self.recorder.collect()

    model = Collector()
    model.recorder = DataRecorder(model, {"state": RecordingPolicy(interval=0.1)})

    model.run_until(0.45)

    df = model.recorder.get_table_dataframe("state")
    assert df["time"].tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert df["value"].tolist() == [0, 1, 2, 3, 4]


def test_add_dataset_checks_the_policy_at_once():
    """A policy given to add_dataset is checked when the dataset is added."""
    model = Stepper()
    recorder = DataRecorder(model)
    state = model.data_registry.datasets["state"]

    with pytest.raises(ValueError, match="interval"):
        recorder.add_dataset(state, policy={"interval": 0})
    with pytest.raises(TypeError, match="RecordingPolicy"):
        recorder.add_dataset(state, policy=7)

    recorder.add_dataset(state, policy={"interval": 2})
    assert recorder.policies["state"] == RecordingPolicy(interval=2)


def test_policies_are_read_only():
    """Assigning to recorder.policies raises instead of silently doing nothing."""
    model = Stepper()
    recorder = DataRecorder(model, {"state": RecordingPolicy()})

    with pytest.raises(TypeError):
        recorder.policies["state"] = RecordingPolicy(interval=2)
