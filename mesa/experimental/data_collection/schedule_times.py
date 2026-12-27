"""Finding the times of a schedule, for recording states and clearing tables.

A :class:`~mesa.time.Schedule` and a :class:`RecordingPolicy` have the same
``interval``, ``start``, ``end`` and ``count``. The functions here find their times
in the same way, so a table that is cleared with the same arguments as it is
recorded with, is cleared at the same times. If the interval is a function, it has
to give the same answer for the same time, because a table doesn't know when it is
recorded and each of them calls the function itself.

With a fixed interval the times are ``start + k * interval`` for k = 0, 1, 2, ...
Each time is computed from ``start``, so rounding errors don't build up over a long
run. If the interval is a function, each time is found from the previous one. The
function is called with the model and that previous time. No event has to happen at
that time, so ``model.time`` can be earlier.

This module is for internal use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mesa.time.events import Schedule, check_interval

if TYPE_CHECKING:
    from mesa.experimental.data_collection.recording_policy import RecordingPolicy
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


def find_first_time(schedule: Schedule | RecordingPolicy, now: float) -> ScheduleTime:
    """Return the first time of the schedule that doesn't lie before ``now``.

    Without a ``start`` the times begin at 0. If the interval is a function, the
    times that lie before ``now`` are not known, so the times then begin at ``now``.
    """
    if schedule.interval is None:
        return ScheduleTime(0, None)
    start = 0 if schedule.start is None else schedule.start
    if callable(schedule.interval):
        return _create_time(schedule, 0, max(start, now))
    return _find_fixed_time(schedule, _find_first_index(schedule, now))


def find_next_time(
    schedule: Schedule | RecordingPolicy, previous: ScheduleTime, model: Model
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
    schedule: Schedule | RecordingPolicy,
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


def _find_first_index(schedule: Schedule | RecordingPolicy, time: float) -> int:
    """Return the index of the first time that doesn't lie before ``time``."""
    start = 0 if schedule.start is None else schedule.start
    return max(0, math.ceil((time - TIME_TOLERANCE - start) / schedule.interval))


def _find_fixed_time(schedule: Schedule | RecordingPolicy, index: int) -> ScheduleTime:
    """Return the time with the given index, for an interval that is a number."""
    start = 0 if schedule.start is None else schedule.start
    return _create_time(schedule, index, start + index * schedule.interval)


def _create_time(
    schedule: Schedule | RecordingPolicy, index: int, time: float
) -> ScheduleTime:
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
