"""Finding the times of a schedule, for recording states and clearing tables.

The times for recording and for clearing are found in the same way, so a table that
is cleared with the same :class:`~mesa.time.Schedule` as it is recorded with, is
cleared at the same times. If the interval is a function, it has to give the same
answer for the same time, because a table doesn't know when it is recorded and each
of them calls the function itself.

With a fixed interval the times are ``start + k * interval`` for k = 0, 1, 2, ...
Each time is computed from ``start``, so rounding errors don't build up over a long
run. If the interval is a function, each time is found from the previous one. The
function is called with the model and that previous time. No event has to happen at
that time, so ``model.time`` can be earlier.

This module is for internal use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import TYPE_CHECKING, Any

from mesa.time.events import Schedule, check_interval, check_start

if TYPE_CHECKING:
    from mesa.model import Model

# Tolerance for comparing times. To be replaced by the shared handling of floating
# point time (#4145), as is the rounding of the times.
TIME_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class ScheduleTime:
    """One of the times of a schedule.

    Attributes:
        index: the number of times of the schedule before this one.
        time: the time, or None if the schedule has ended.
    """

    index: int
    time: float | None

    def is_before(self, time: float) -> bool:
        """Return whether this time comes before the given time."""
        return self.time is not None and self.time < time - TIME_TOLERANCE

    def is_close_to(self, time: float) -> bool:
        """Return whether this time is the given time, apart from rounding."""
        return self.time is not None and abs(self.time - time) <= TIME_TOLERANCE


def convert_to_schedule(value: Any, argument: str) -> Schedule:
    """Return the value if it is a Schedule, or a Schedule with a number as interval.

    Raises:
        TypeError: if the value is something else. ``argument`` is its name.
    """
    if isinstance(value, Real):
        return Schedule(interval=value)
    if not isinstance(value, Schedule):
        raise TypeError(
            f"{argument} must be a Schedule, a number, or None, got {value!r}"
        )
    return value


def start_schedule(schedule: Schedule, now: float) -> tuple[Schedule, ScheduleTime]:
    """Return the schedule with its start filled in, and its first time.

    Without a ``start`` the schedule starts ``now``. If its ``end`` lies before
    ``now``, it has no times.

    Raises:
        ValueError: if the schedule has a ``start`` that lies before ``now``.
    """
    # Model time can be just past the start through rounding
    check_start(schedule, now, TIME_TOLERANCE)
    if schedule.start is None:
        start = round(now, 12)
        if schedule.end is not None and schedule.end < start:
            return schedule, ScheduleTime(0, None)
        schedule = replace(schedule, start=start)
    return schedule, _create_time(schedule, 0, schedule.start)


def find_next_time(
    schedule: Schedule, previous: ScheduleTime, model: Model
) -> ScheduleTime:
    """Return the time of the schedule that follows ``previous``."""
    if previous.time is None:
        return previous
    index = previous.index + 1
    if not callable(schedule.interval):
        return _find_fixed_time(schedule, index)
    # Don't call the function if no time can follow, as it may have no answer then
    if (schedule.count is not None and index >= schedule.count) or (
        schedule.end is not None and previous.time >= schedule.end - TIME_TOLERANCE
    ):
        return ScheduleTime(index, None)
    interval = check_interval(schedule.interval(model, previous.time))
    return _create_time(schedule, index, previous.time + interval)


def skip_times_before(
    schedule: Schedule,
    following: ScheduleTime,
    time: float,
    model: Model,
) -> ScheduleTime:
    """Return the first time from ``following`` on that doesn't lie before ``time``."""
    if not following.is_before(time):
        return following
    if not callable(schedule.interval):
        return _find_fixed_time(schedule, _find_first_index(schedule, time))
    while following.is_before(time):
        following = find_next_time(schedule, following, model)
    return following


def find_due_times(
    schedule: Schedule,
    following: ScheduleTime,
    current_time: float,
    new_time: float,
    model: Model,
) -> tuple[list[float], ScheduleTime]:
    """Find the times that are due while model time moves on to ``new_time``.

    A time is due when it lies from ``current_time`` up to, but not including,
    ``new_time``. Times before ``current_time`` are in the past. The state they had
    is no longer available, so they are skipped.

    Args:
        schedule: the schedule to find the times of.
        following: the first time of the schedule that hasn't been handled yet.
        current_time: the current model time.
        new_time: the time the model is about to advance to.
        model: the model, for an interval that is a function.

    Returns:
        The due times in order, and the first time of the schedule after them.
    """
    following = skip_times_before(schedule, following, current_time, model)
    due = []
    while following.is_before(new_time):
        due.append(following.time)
        following = find_next_time(schedule, following, model)
    return due, following


def _find_first_index(schedule: Schedule, time: float) -> int:
    """Return the index of the first time that doesn't lie before ``time``."""
    since_start = time - TIME_TOLERANCE - schedule.start
    return max(0, math.ceil(since_start / schedule.interval))


def _find_fixed_time(schedule: Schedule, index: int) -> ScheduleTime:
    """Return the time with the given index, for an interval that is a number."""
    return _create_time(schedule, index, schedule.start + index * schedule.interval)


def _create_time(schedule: Schedule, index: int, time: float) -> ScheduleTime:
    """Return the ScheduleTime, without a time if the schedule has ended by then.

    The time is rounded to 12 decimals, so that, for example, the time with index 3
    and interval 0.1 is 0.3 rather than 0.30000000000000004.
    """
    time = round(float(time), 12)
    if (schedule.count is not None and index >= schedule.count) or (
        schedule.end is not None and time > schedule.end + TIME_TOLERANCE
    ):
        return ScheduleTime(index, None)
    return ScheduleTime(index, time)
