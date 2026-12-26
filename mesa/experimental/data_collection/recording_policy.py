"""RecordingPolicy, which decides when a state is recorded.

A policy defines a fixed grid of recording times, ``start_time + k * interval``
for k = 0, 1, 2, ..., up to ``end_time``. Without an interval there are none. Each time is computed from
``start_time``, so rounding errors don't build up over a long run.

A recorder asks the policy which grid times are due whenever model time is about
to advance from the current time to a new time. Nothing happens between events,
so the state of the model at a grid time between those two times is the state
it has now. The recorder records that state under each due grid time. Where a
run pauses, for example between two ``run_until`` calls, therefore doesn't
change which times are recorded.

A policy doesn't change after it is created, so one policy can be shared by
several states and recorders. What has been recorded so far is kept by the
recorder, not by the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mesa.utils import check_time

# Tolerance for comparing times with grid times. To be replaced by the shared
# handling of floating point time (#4145), as is the rounding of grid times.
TIME_TOLERANCE = 1e-9


def find_grid_time(index: int, start: float, interval: float) -> float:
    """Return ``start + index * interval``.

    Rounded to 12 decimals, so that, for example, the time with index 3 and interval
    0.1 is 0.3 rather than 0.30000000000000004.
    """
    return round(float(start + index * interval), 12)


def find_first_index(time: float, start: float, interval: float) -> int:
    """Return the index of the first grid time that doesn't lie before ``time``."""
    # Compare on the grid: subtracting a large start can put an exact hit just past it.
    index = max(0, math.floor((time - start - TIME_TOLERANCE) / interval))
    if time - find_grid_time(index, start, interval) > TIME_TOLERANCE:
        index += 1
    return index


@dataclass(frozen=True)
class RecordingPolicy:
    """When to record a state.

    Attributes:
        interval: time between two recordings, or None to record nothing
            automatically. The state is then only recorded when you call
            ``record_now()`` of the recorder, and the other arguments can't be
            used.
        start_time: the first time to record.
        end_time: the last time that can be recorded, or None to record until
            the run ends.
        repeat_unchanged: what to do when several grid times fall between two
            events. The state doesn't change between events, so these grid
            times all have the same state. With True (the default) each of them
            is recorded, which gives evenly spaced data. With False only the
            first of them is recorded, and a row stands for the state from its
            time until the time of the next row. A recording time is then only
            recorded if an event has run since the previous recording, so a
            pause between two runs adds no row, and neither does stopping the
            model. A change made by hand while the model is paused is not
            recorded until an event has run.

    If the run is stopped between two recording times, nothing is recorded for the
    time of the stop. To keep that state too, call ``record_now()`` on the recorder
    in a handler of the ``RUN_ENDED`` signal of the model.

    Examples:
        Record every time unit, from time 0::

            RecordingPolicy()

        Record every 5 time units, from time 100 up to and including 500::

            RecordingPolicy(interval=5, start_time=100, end_time=500)

        Share one policy between states::

            weekly = RecordingPolicy(interval=7)

        Only record when ``recorder.record_now()`` is called::

            RecordingPolicy(interval=None)
    """

    interval: int | float | None = 1
    start_time: int | float = 0
    end_time: int | float | None = None
    repeat_unchanged: bool = True

    def __post_init__(self):
        """Check the policy."""
        if self.interval is None:
            if (self.start_time, self.end_time, self.repeat_unchanged) != (
                0,
                None,
                True,
            ):
                raise ValueError(
                    "with interval=None nothing is recorded automatically, so "
                    "start_time, end_time and repeat_unchanged can't be used"
                )
            return
        check_time(self.interval, "interval")
        check_time(self.start_time, "start_time")
        if self.end_time is not None:
            check_time(self.end_time, "end_time", allow_inf=True)
        if not self.interval > 0:
            raise ValueError(f"interval must be > 0, got {self.interval}")
        if not self.start_time >= 0:
            raise ValueError(f"start_time must be >= 0, got {self.start_time}")
        if self.end_time is not None and not self.end_time > self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be > start_time ({self.start_time})"
            )

    def find_due_times(
        self,
        last_time: float | None,
        current_time: float,
        new_time: float,
        *,
        include_new_time: bool = False,
    ) -> list[float]:
        """Return the grid times to record while time moves on to ``new_time``.

        A grid time is due when it lies from ``current_time`` up to, but not
        including, ``new_time``, comes after ``last_time``, and doesn't lie past
        ``end_time``. Grid times before ``current_time`` are in the past: the
        state they had is no longer available, so they are skipped.

        Args:
            last_time: the last grid time that was recorded, or None if none was.
            current_time: the current model time.
            new_time: the time the model is about to advance to.
            include_new_time: whether ``new_time`` itself can be due. This is
                used when a run is stopped, where ``current_time`` and
                ``new_time`` are both the time the run stopped at.

        Returns:
            The due grid times, in order. With ``repeat_unchanged=False``, at most
            the first of them. Without an interval, there are none.
        """
        if self.interval is None:
            return []
        tolerance = TIME_TOLERANCE

        index = find_first_index(current_time, self.start_time, self.interval)
        if last_time is not None:
            index = max(index, self._find_index(last_time) + 1)

        due = []
        while True:
            time = self._find_time(index)
            if self.end_time is not None and time > self.end_time + tolerance:
                break
            if include_new_time:
                if time > new_time + tolerance:
                    break
            elif time >= new_time - tolerance:
                break
            due.append(time)
            if not self.repeat_unchanged:
                break
            index += 1
        return due

    def _find_time(self, index: int) -> float:
        """Return the grid time with the given index."""
        return find_grid_time(index, self.start_time, self.interval)

    def _align_time(self, time: float) -> float:
        """Return the grid time that ``time`` is within the tolerance of, if any.

        Otherwise ``time`` itself is returned. Used so that a snapshot taken by
        ``record_now()`` at, say, 0.30000000000000004 has the same time as the grid
        time 0.3, and replaces it or is replaced by it.
        """
        if self.interval is None:
            return time
        index = max(0, self._find_index(time))
        grid_time = self._find_time(index)
        if abs(grid_time - time) <= TIME_TOLERANCE:
            return grid_time
        return time

    def _find_index(self, time: float) -> int:
        """Return the index of the grid time closest to ``time``."""
        return round((time - self.start_time) / self.interval)
