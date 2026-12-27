"""Tests for RecordingPolicy and recording at its times."""

import dataclasses
import math

import pytest

from mesa.experimental.continuous_values import ContinuousValue
from mesa.experimental.data_collection import (
    Recorder,
    RecordingPolicy,
)
from mesa.experimental.data_collection.schedule_times import (
    ScheduleTime,
    find_first_time,
)
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model
from mesa.time import Schedule

# ============================================================
# RecordingPolicy
# ============================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interval": 0},
        {"interval": -5},
        {"start": -1},
        {"start": 4, "end": 2},
        {"count": 0},
        {"interval": math.inf},
        {"interval": math.nan},
        {"start": math.inf},
        {"end": math.nan},
        {"interval": None, "start": 5},
        {"interval": None, "end": 5},
        {"interval": None, "count": 5},
        {"interval": None, "repeat_unchanged": False},
    ],
)
def test_policy_rejects_invalid_arguments(kwargs):
    """Interval must be finite and positive, start finite and not negative.

    end can't come before start, and may be infinite. Without an interval, the other
    arguments would do nothing.
    """
    with pytest.raises(ValueError):
        RecordingPolicy(**kwargs)


def test_policy_has_the_arguments_of_a_schedule():
    """The arguments that decide the times have the same names and order."""
    names = [field.name for field in dataclasses.fields(Schedule)]
    assert [field.name for field in dataclasses.fields(RecordingPolicy)] == [
        *names,
        "repeat_unchanged",
    ]


def _find_due_times(policy, current_time, new_time, **kwargs):
    """Return the due times for a recording that is made at the current time."""
    following = find_first_time(policy, current_time)
    return policy.find_due_times(following, current_time, new_time, None, **kwargs)[0]


def test_policy_accepts_an_infinite_end():
    """An infinite end means recording never stops."""
    assert _find_due_times(RecordingPolicy(end=math.inf), 0, 2) == [0, 1]


def test_policy_without_an_interval_has_no_recording_times():
    """With interval=None nothing is due, also not at the end of a run."""
    policy = RecordingPolicy(interval=None)
    assert _find_due_times(policy, 0, 100) == []
    assert _find_due_times(policy, 100, 100, include_new_time=True) == []


def test_policy_cannot_be_changed():
    """A policy is fixed once created, so it can be shared."""
    policy = RecordingPolicy()
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.interval = 2


def find_interval(model, time):
    """Return 1 until time 3, and 5 after that."""
    return 1 if time < 3 else 5


@pytest.mark.parametrize(
    ("policy", "times", "expected"),
    [
        # from the current time up to, not including, the new time
        (RecordingPolicy(), (0, 3), [0, 1, 2]),
        (RecordingPolicy(interval=5), (7, 23), [10, 15, 20]),
        # times before the current time are in the past
        (RecordingPolicy(), (2.5, 4), [3]),
        # start, end and count
        (RecordingPolicy(start=4, interval=2), (0, 9), [4, 6, 8]),
        (RecordingPolicy(end=2), (0, 9), [0, 1, 2]),
        (RecordingPolicy(start=4, end=4), (0, 9), [4]),
        (RecordingPolicy(count=2), (0, 9), [0, 1]),
        # count includes the times before the recording was made
        (RecordingPolicy(count=3), (1.5, 9), [2]),
        (RecordingPolicy(count=3), (5, 9), []),
        # only the first of several times
        (RecordingPolicy(interval=5, repeat_unchanged=False), (7, 23), [10]),
        # times are computed from start and rounded
        (RecordingPolicy(interval=0.1), (0.30000000000000004, 0.4), [0.3]),
        # a function
        (RecordingPolicy(interval=find_interval), (0, 14), [0, 1, 2, 3, 8, 13]),
        (RecordingPolicy(interval=find_interval, start=2), (0, 9), [2, 3, 8]),
        (RecordingPolicy(interval=find_interval, end=3), (0, 9), [0, 1, 2, 3]),
        (RecordingPolicy(interval=find_interval, count=2), (0, 9), [0, 1]),
        # with a function, the times begin when the recording is made
        (RecordingPolicy(interval=find_interval), (2.5, 9), [2.5, 3.5, 8.5]),
    ],
)
def test_find_due_times(policy, times, expected):
    """find_due_times gives the recording times passed when time advances."""
    assert _find_due_times(policy, *times) == expected


@pytest.mark.parametrize("interval", [2, lambda model, time: 2])
@pytest.mark.parametrize("repeat_unchanged", [True, False])
def test_find_due_times_continues_after_the_last_ones(interval, repeat_unchanged):
    """Every time is handled once, and those in the past are skipped."""
    policy = RecordingPolicy(interval=interval, repeat_unchanged=repeat_unchanged)
    following = find_first_time(policy, 0)
    due, following = policy.find_due_times(following, 0, 5, None)
    assert due == ([0, 2, 4] if repeat_unchanged else [0])
    assert following.time == 6
    # the times 6 and 8 are in the past
    due, following = policy.find_due_times(following, 9, 11, None)
    assert due == [10]
    assert following.time == 12


@pytest.mark.parametrize("interval", [2, lambda model, time: 2])
def test_find_due_times_including_the_new_time(interval):
    """When a run stops, the stop time itself can be due, but only once."""
    policy = RecordingPolicy(interval=interval)
    following = ScheduleTime(2, 4.0)
    due, after = policy.find_due_times(following, 4, 4, None, include_new_time=True)
    assert due == [4]
    assert policy.find_due_times(after, 4, 4, None, include_new_time=True)[0] == []
    assert policy.find_due_times(after, 5, 5, None, include_new_time=True)[0] == []


@pytest.mark.parametrize("interval", [0.1, lambda model, time: 0.1])
def test_recording_times_do_not_drift(interval):
    """Rounding errors don't add up, so the 1000th time is exact."""
    times = _find_due_times(RecordingPolicy(interval=interval), 0, 100.05)
    assert len(times) == 1001
    assert times[-1] == 100.0


# ============================================================
# Recording at the times of a policy
# ============================================================


class Stepper(Model):
    """A model that counts its steps."""

    def __init__(self):
        """Initialize the model."""
        super().__init__(rng=1)
        self.steps = 0
        self.states.track_model("state", fields=["steps"])

    def step(self):
        """Count a step."""
        self.steps += 1


def _rows(recorder, name="state", field="steps"):
    df = recorder.datasets[name].to_pandas()
    return list(zip(df["time"].tolist(), df[field].tolist()))


@pytest.mark.parametrize("pauses", [[], [1.5], [1, 2.5, 3]])
def test_pausing_a_run_does_not_change_the_rows(pauses):
    """The rows are the same whether or not a run is split into several calls.

    The row at 1.5 holds the state after the step at 1, which is the state of
    the model at 1.5.
    """
    model = Stepper()
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=1.5)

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
        self.states.track_model("state", fields=["value"])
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
def test_several_recording_times_between_two_events(repeat_unchanged, expected):
    """Each recording time between two events holds the state since the first event.

    With repeat_unchanged=False only the first of them is recorded.
    """
    model = Jumper([7, 23])
    policy = RecordingPolicy(interval=5, repeat_unchanged=repeat_unchanged)
    recorder = Recorder(model)
    recorder.record(model.states["state"], policy=policy)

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
    recorder = Recorder(model)
    recorder.record(model.states["state"], policy=policy)

    for time in pauses:
        model.run_until(time)
    model.run_until(12)
    model.stop()

    assert _rows(recorder, field="value") == [(0.0, 0), (1.0, 1), (10.0, 2)]


def test_without_repeats_a_change_by_hand_waits_for_an_event():
    """A change made during a pause is recorded once an event has run."""
    model = Jumper([1, 10])
    recorder = Recorder(model)
    recorder.record(model.states["state"], repeat_unchanged=False)

    model.run_until(5)
    model.value = 100
    model.run_until(12)

    assert _rows(recorder, field="value") == [(0.0, 0), (1.0, 1), (10.0, 101)]


def test_a_run_interrupted_by_an_error_takes_the_snapshots_again():
    """An error in a TIME_ADVANCING handler doesn't leave rows from the failed advance.

    The recorder takes the snapshots for 2, 3 and 4 when time is announced
    from 2 to 5. The next handler then raises, so time doesn't move on. The
    value is then changed by hand. When the run continues, time is announced
    again from 2, and the snapshots are taken again, so they hold the value as
    it is when time actually moves on.
    """

    class Model2(Jumper):
        raised = False

        def on_advancing(self, signal):
            if self.time == 2 and not self.raised:
                self.raised = True
                raise ValueError("interrupted")

    model = Model2([2, 5])
    recorder = Recorder(model)
    recorder.record(model.states["state"])
    model.observe("model", ModelSignals.TIME_ADVANCING, model.on_advancing)

    with pytest.raises(ValueError, match="interrupted"):
        model.run_until(6)
    assert model.time == 2.0
    model.value = 10
    model.run_until(6)
    model.stop()

    assert _rows(recorder, field="value") == [
        (0.0, 0),
        (1.0, 0),
        (2.0, 10),
        (3.0, 10),
        (4.0, 10),
        (5.0, 11),
        (6.0, 11),
    ]


def test_a_policy_can_be_shared():
    """One policy can be used for several datasets and recorders."""
    model = Stepper()
    model.states.track_model("copy", fields=["steps"])
    every_two = RecordingPolicy(interval=2)
    first = Recorder(model)
    first.record(model.states["state"], policy=every_two)
    first.record(model.states["copy"], policy=every_two)
    second = Recorder(model)
    second.record(model.states["state"], policy=every_two)

    model.run_until(3)
    model.run_until(5)

    expected = [(0.0, 0), (2.0, 2), (4.0, 4)]
    assert _rows(first) == _rows(first, "copy") == _rows(second) == expected


@pytest.mark.parametrize(
    ("clear_schedule", "expected"),
    [(Schedule(interval=1), [1]), (Schedule(interval=2), [1, 2]), (None, [1, 2, 3, 4])],
)
def test_table_over_several_recording_times(clear_schedule, expected):
    """Without events in between, each snapshot has the rows of its own time.

    All snapshots are taken when time moves from 1 to 5. The rows are only in those
    for the times before the table is cleared.
    """
    model = Model(rng=1)
    model._default_schedule.pause()
    table = model.states.track_table("events", "what", clear_schedule=clear_schedule)

    def add():
        table.add_row({"what": 1})

    model.schedule_event(add, at=1)
    dataset = Recorder(model).record(table)

    model.run_until(5)

    assert dataset.to_pandas()["time"].tolist() == expected


class Drifter(Model):
    """A model with an event every 0.1, whose times drift by rounding."""

    def __init__(self):
        """Initialize the model."""
        super().__init__(rng=1)
        self._default_schedule.pause()
        self.value = 0
        self.states.track_model("state", fields=["value"])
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
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=0.1)

    model.run_until(800)
    model.stop()

    df = recorder.datasets["state"].to_pandas()
    assert len(df) == 8001
    # the last tick is due just after 800, so it hasn't run yet
    assert df["value"].tolist()[:-1] == list(range(8000))


@pytest.mark.parametrize("pauses", [[], [0.3], [0.1, 0.2, 0.3]])
def test_pausing_at_a_drifted_time_does_not_change_the_rows(pauses):
    """A pause at 0.3, just before the event at 0.30000000000000004, changes nothing.

    The row at 0.3 holds the state after that event, as in a run without pauses.
    """
    model = Drifter()
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=0.1)

    for time in pauses:
        model.run_until(time)
    model.run_until(0.45)

    df = recorder.datasets["state"].to_pandas()
    assert df["time"].tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert df["value"].tolist() == [0, 1, 2, 3, 4]


def test_collect_at_a_drifted_time_replaces_the_recording_time():
    """collect() at 0.30000000000000004 and the recording time 0.3 share a row."""

    class Collector(Drifter):
        def tick(self):
            super().tick()
            if self.value == 3:
                self.recorder.record_now()

    model = Collector()
    model.recorder = Recorder(model)
    model.recorder.record(model.states["state"], interval=0.1)

    model.run_until(0.45)

    df = model.recorder.datasets["state"].to_pandas()
    assert df["time"].tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert df["value"].tolist() == [0, 1, 2, 3, 4]


def test_policy_of_a_dataset_is_read_only():
    """Assigning to the policy raises instead of silently doing nothing."""
    model = Stepper()
    dataset = Recorder(model).record(model.states["state"])

    with pytest.raises(AttributeError):
        dataset.policy = RecordingPolicy(interval=2)


# ============================================================
# A function as interval
# ============================================================

MONTHS = [31, 28, 31, 30, 31]


def find_month_length(model, time):
    """Return the number of days of the month that starts at this time."""
    starts = [sum(MONTHS[:i]) for i in range(len(MONTHS))]
    return MONTHS[starts.index(time)]


@pytest.mark.parametrize(
    "event_times", [[], [30.5, 31.5, 89.5, 91], [31, 59], [10, 100]]
)
@pytest.mark.parametrize("pauses", [[], [31], [12.5, 60]])
def test_monthly_recording_does_not_depend_on_the_events(event_times, pauses):
    """The function gets the recording time, also if no event happens then."""
    model = Jumper(event_times)
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=find_month_length, count=5)

    for time in pauses:
        model.run_until(time)
    model.run_until(130)

    assert _rows(recorder, field="value") == [
        (start, sum(time <= start for time in event_times))
        for start in (0, 31, 59, 90, 120)
    ]


def test_interval_can_depend_on_a_continuous_value():
    """value_at gives the value at the recording time, between two events."""
    model = Jumper([20])
    level = ContinuousValue(model, 0.0, rate=1.0)
    recorder = Recorder(model)
    recorder.record(
        model.states["state"],
        interval=lambda model, time: 1 if level.value_at(time) < 3 else 5,
    )
    model.run_until(15)
    assert [time for time, _ in _rows(recorder, field="value")] == [0, 1, 2, 3, 8, 13]


@pytest.mark.parametrize("event_times", [[1, 2, 3, 4, 7, 8, 9], [2.5, 7.5]])
def test_table_with_an_interval_function_is_recorded_once(event_times):
    """The same function for clearing and recording gives every row once."""
    model = Model(rng=1)
    model._default_schedule.pause()
    table = model.states.track_table(
        "events", "at", clear_schedule=Schedule(interval=find_interval)
    )
    dataset = Recorder(model).record(table, interval=find_interval)

    def add():
        table.add_row({"at": model.time})

    for time in event_times:
        model.schedule_event(add, at=time)
    model.run_until(14)

    assert dataset.to_pandas()["at"].tolist() == event_times


def test_disabling_a_dataset_does_not_change_the_later_times():
    """The times go on while a dataset is disabled, also with a function."""
    model = Stepper()
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=lambda model, time: 1 + time)

    model.run_until(2)
    recorder.disable_dataset("state")
    model.run_until(5)
    recorder.enable_dataset("state")
    model.run_until(20)

    assert _rows(recorder) == [(0.0, 0), (1.0, 1), (7.0, 7), (15.0, 15)]


def test_an_interval_function_that_raises_loses_no_row():
    """The run stops before time moves on, and can continue after the error."""
    model = Stepper()
    recorder = Recorder(model)
    recorder.record(model.states["state"], name="other")
    intervals = [1, 0, 1, 1, 1]
    recorder.record(
        model.states["state"], interval=lambda model, time: intervals.pop(0)
    )

    with pytest.raises(ValueError, match="interval must be finite and > 0"):
        model.run_until(4)
    assert model.time == 1
    model.run_until(4)

    expected = [(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3)]
    assert _rows(recorder) == _rows(recorder, "other") == expected


@pytest.mark.parametrize("interval", [0.1, lambda model, time: 0.1])
def test_recording_by_hand_after_the_run_replaces_the_last_row(interval):
    """The model stopped at 0.30000000000000004, which is the recording time 0.3."""
    model = Drifter()
    recorder = Recorder(model)
    recorder.record(model.states["state"], interval=interval)
    model.run_until(0.1 + 0.2)
    model.stop()
    recorder.record_now()

    assert [time for time, _ in _rows(recorder, field="value")] == [0.0, 0.1, 0.2, 0.3]
