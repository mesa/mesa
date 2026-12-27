"""RecordingPolicy, which decides when a state is recorded.

A policy defines recording times. It takes the same arguments as a
:class:`~mesa.time.Schedule`, and the times are found as described in
``schedule_times``.

A recorder asks the policy which recording times are due whenever model time is
about to advance from the current time to a new time. Nothing happens between
events, so the state of the model at a recording time between those two times is the
state it has now. The recorder records that state under each due time. Where a
run pauses, for example between two ``run_until`` calls, therefore doesn't
change which times are recorded.

A policy doesn't change after it is created, so one policy can be shared by
several states and recorders. What has been recorded so far is kept by the
recorder, not by the policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mesa.experimental.data_collection.schedule_times import (
    TIME_TOLERANCE,
    ScheduleTime,
    find_next_time,
    skip_times_before,
)
from mesa.time.events import Schedule

if TYPE_CHECKING:
    from mesa.model import Model


@dataclass(frozen=True)
class RecordingPolicy:
    """When to record a state.

    The first four arguments are those of a :class:`~mesa.time.Schedule`.

    Attributes:
        interval: time between two recordings. This is a number, or a function that
            is called with the model and the time of a recording, and returns the
            time until the next one. Use None to record nothing automatically. The
            state is then only recorded when you call ``record_now()`` of the
            recorder, and the other arguments can't be used.
        start: the first time to record, or None to start at time 0. This differs
            from a recurring event, which without a start begins one interval from
            now. If the interval is a function and the recording is made after the
            start, the first time is the time at which it is made.
        end: the last time that can be recorded, or None to record until the run
            ends.
        count: the maximum number of recording times, or None for no maximum. It
            counts the times and not the rows, so a time without a row also counts.
            With a fixed interval that includes the times before the recording was
            made. So ``interval=5, count=3`` always means 0, 5 and 10.
        repeat_unchanged: what to do when several recording times fall between two
            events. The state doesn't change between events, so these times all
            have the same state. With True (the default) each of them is recorded,
            which gives a row for every recording time. With False only the
            first of them is recorded, and a row stands for the state from its
            time until the time of the next row. A recording time is then only
            recorded if an event has run since the previous recording, so a
            pause between two runs adds no row, and neither does stopping the
            model. A change made by hand while the model is paused is not
            recorded until an event has run.

    In a function for the interval, use the time that it is given and not
    ``model.time``. A recording time often lies between two events, and
    ``model.time`` is then still the time of the last event. For a ``ContinuousValue``,
    use ``value_at(time)``.

    If the run is stopped between two recording times, nothing is recorded for the
    time of the stop. To keep that state too, call ``record_now()`` on the recorder
    in a handler of the ``RUN_ENDED`` signal of the model.

    Examples:
        Record every time unit, from time 0::

            RecordingPolicy()

        Record every 5 time units, from time 100 up to and including 500::

            RecordingPolicy(interval=5, start=100, end=500)

        Record every time unit until time 10, and every 10 time units after that::

            RecordingPolicy(interval=lambda model, time: 1 if time < 10 else 10)

        Share one policy between states::

            weekly = RecordingPolicy(interval=7)

        Only record when ``recorder.record_now()`` is called::

            RecordingPolicy(interval=None)
    """

    interval: int | float | Callable[[Model, float], int | float] | None = 1
    start: int | float | None = None
    end: int | float | None = None
    count: int | None = None
    repeat_unchanged: bool = True

    def __post_init__(self):
        """Check the policy."""
        if self.interval is None:
            others = (self.start, self.end, self.count, self.repeat_unchanged)
            if others != (None, None, None, True):
                raise ValueError(
                    "with interval=None nothing is recorded automatically, so "
                    "start, end, count and repeat_unchanged can't be used"
                )
            return
        # A Schedule checks its arguments, and the same rules hold here
        Schedule(self.interval, self.start, self.end, self.count)
        if self.start is not None and self.start < 0:
            raise ValueError(f"start must be >= 0, got {self.start}")

    def find_due_times(
        self,
        following: ScheduleTime,
        current_time: float,
        new_time: float,
        model: Model,
        *,
        include_new_time: bool = False,
    ) -> tuple[list[float], ScheduleTime]:
        """Find the times to record while model time moves on to ``new_time``.

        A recording time is due when it lies from ``current_time`` up to, but not
        including, ``new_time``. Times before ``current_time`` are in the past. The
        state they had is no longer available, so they are skipped.

        Args:
            following: the first recording time that hasn't been handled yet.
            current_time: the current model time.
            new_time: the time the model is about to advance to.
            model: the model, for an interval that is a function.
            include_new_time: whether ``new_time`` itself can be due. This is
                used when a run is stopped, where ``current_time`` and
                ``new_time`` are both the time the run stopped at.

        Returns:
            The due times in order, and the first recording time after them. With
            ``repeat_unchanged=False`` there is at most one due time.
        """
        limit = new_time + 2 * TIME_TOLERANCE if include_new_time else new_time
        following = skip_times_before(self, following, current_time, model)
        due = []
        while following.is_before(limit):
            due.append(following.time)
            following = find_next_time(self, following, model)
            if not self.repeat_unchanged:
                following = skip_times_before(self, following, limit, model)
        return due, following
