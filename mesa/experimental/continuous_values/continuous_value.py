"""Values that change at a constant rate, and events when they reach a limit."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from mesa.time import Event
from mesa.utils import WeakRef, create_callable_reference, get_owner

if TYPE_CHECKING:
    from mesa import Agent, Model


class ContinuousValue:
    """A value that changes at a constant rate between explicit changes.

    Assign ``value`` or ``rate`` to change either one at the current model time;
    the other keeps its current value.
    """

    def __init__(self, owner: Agent | Model, value: float, rate: float = 0.0) -> None:
        """Start at the current model time.

        Args:
            owner: The agent or model it belongs to. Its thresholds stop firing
                when that agent is removed
            value: The value at the current model time
            rate: The change in value per unit of time
        """
        self.model: Model = getattr(owner, "model", owner)
        # Weak, so a pending event doesn't keep a removed agent in memory
        self._owner = WeakRef(owner)
        self._thresholds: list[Threshold] = []
        self._event: Event | None = None  # fires the thresholds reached next
        # The limit it reaches then and whether it rises, or None if a change passed one
        self._next: tuple[float, bool] | None = None
        self._set(value, rate)

    @property
    def value(self) -> float:
        """The value at the current model time."""
        return self.value_at(self.model.time)

    @value.setter
    def value(self, value: float) -> None:
        self._change(value, self.rate)

    @property
    def rate(self) -> float:
        """The change in value per unit of time."""
        return self._rate_at(self.model.time)

    @rate.setter
    def rate(self, rate: float) -> None:
        self._change(self.value, rate)

    def value_at(self, time: float) -> float:
        """Return the value at a time since the last change, if nothing else changes."""
        if time < self._since and not math.isclose(time, self._since, rel_tol=1e-12):
            raise ValueError(
                f"The value at {time} isn't known, it last changed at {self._since}"
            )
        # An equation can round, and then a value on a limit would be short of it again
        return self._value if time == self._since else self._value_at(time)

    # Only these three know that the value follows a straight line

    def _value_at(self, time: float) -> float:
        return self._value + self._rate * (time - self._since)

    def _rate_at(self, time: float) -> float:
        return self._rate

    def _delay_to(self, limit: float, *, rising: bool) -> float:
        """Return how long after the last change the value rises or falls to ``limit``.

        A value that is already at or past the limit first has to come back. Returns
        infinity if the limit isn't reached.
        """
        distance, rate = limit - self._value, self._rate
        if (distance > 0 and rate > 0) if rising else (distance < 0 and rate < 0):
            return distance / rate
        return math.inf

    def when_below(self, limit: float, callback: Callable[[], None]) -> Threshold:
        """Call ``callback`` each time the value falls to ``limit`` or below it.

        See Threshold for when the callback runs.
        """
        callback = create_callable_reference(callback)
        return Threshold(self, limit, callback, rising=False)

    def when_above(self, limit: float, callback: Callable[[], None]) -> Threshold:
        """Call ``callback`` each time the value rises to ``limit`` or above it.

        See Threshold for when the callback runs.
        """
        callback = create_callable_reference(callback)
        return Threshold(self, limit, callback, rising=True)

    def _set(self, value: float, rate: float) -> None:
        value, rate = float(value), float(rate)
        if not (math.isfinite(value) and math.isfinite(rate)):
            raise ValueError(f"value and rate must be finite, got {value} and {rate}")
        self._value, self._rate, self._since = value, rate, self.model.time

    def _change(self, value: float, rate: float) -> None:
        """Set both, and schedule one event for the thresholds reached next."""
        self.model._event_list._check_unlocked()  # before anything has changed
        old = self.value
        now = self.model.time
        if (
            value == old
            and self._event is not None
            and self._next is not None
            and math.isclose(self._event.time, now, rel_tol=1e-12)
        ):
            # The rate reaches a limit now, but rounding can leave the value just short
            value = self._reach()
        self._set(value, rate)

        if self._event is not None:
            self._event.cancel()
            self._event = None
        self._thresholds = [t for t in self._thresholds if not _is_removed(t._agent)]
        delay = math.inf
        for threshold in self._thresholds:
            short = threshold._is_short(self._value)
            threshold._armed |= short or threshold._is_short(old)
            if threshold._armed and not short:
                until, reached = 0.0, None
            else:
                reached = threshold.limit, threshold.rising
                until = self._delay_to(threshold.limit, rising=threshold.rising)
            if until < delay:
                delay, self._next = until, reached
        # On a stopped model time doesn't advance anymore, so nothing is reached
        if math.isfinite(now + delay) and not self.model.stopped:
            self._event = self.model.schedule_event(
                _fire, after=delay, function_args=[self]
            )

    def _reach(self) -> float:
        """Return the limit that is reached now, and arm its thresholds.

        A value can turn around and come back to a limit without a change in between.
        """
        for threshold in self._thresholds:
            threshold._armed |= (threshold.limit, threshold.rising) == self._next
        return self._next[0]

    def __repr__(self) -> str:
        """Show the current value and rate."""
        return f"ContinuousValue(value={self.value}, rate={self.rate})"


class Threshold:
    """Calls a function each time a ContinuousValue reaches a limit.

    Create one with ``ContinuousValue.when_below`` or ``when_above``. It fires when
    the value reaches or passes the limit, whether by its rate, by assigning a value,
    or because the limit itself moved. It then waits until the value has been back on
    the other side before it can fire again. If the value is already at or past the
    limit when the threshold is created, it fires at that time.

    The callback runs as an event at that model time, not inside the assignment. If
    the value is moved back before that event runs, the callback isn't called.
    Thresholds that are reached together all fire, whatever the first callback does.

    As with ``Model.schedule_event``, the callback is held weakly, so it can't be a
    lambda or a temporary partial, and a removed agent's method isn't called.
    """

    def __init__(
        self,
        watched: ContinuousValue,
        limit: float,
        callback: Callable[[], Callable[[], None] | None],
        *,
        rising: bool,
    ) -> None:
        """Watch a value; use ``when_below`` or ``when_above`` instead."""
        watched.model._event_list._check_unlocked()
        self.watched = watched
        self.rising = rising
        self._limit = self._check(limit)
        # A weak reference, so a callback that nothing else keeps is already gone here
        callback = callback()
        if callback is None:
            raise ValueError("callback must be kept alive, for example as a method")
        # Never queued itself: Event already handles weak callbacks, removed
        # agents and copying.
        self._callback = Event(watched.model.time, callback)
        # The value drops this threshold when the agent is removed. The model stands in
        # if the callback isn't an agent's method, as it's never removed.
        agent = get_owner(callback)[1]
        self._agent = WeakRef(agent if hasattr(agent, "_removed") else watched.model)
        self._armed = True  # False after firing, until the value is short of the limit
        watched._thresholds.append(self)
        watched._change(watched.value, watched.rate)

    @property
    def limit(self) -> float:
        """The limit. Infinity is allowed."""
        return self._limit

    @limit.setter
    def limit(self, limit: float) -> None:
        if self not in self.watched._thresholds:
            raise ValueError("Cannot change the limit of a canceled threshold")
        limit = self._check(limit)
        self.watched.model._event_list._check_unlocked()
        value = self.watched.value
        self._armed |= self._is_short(value)
        self._limit = limit
        self.watched._change(value, self.watched.rate)

    def cancel(self) -> bool:
        """Stop watching for good. Return False if already canceled."""
        if self not in self.watched._thresholds:
            return False
        self.watched.model._event_list._check_unlocked()
        self.watched._thresholds.remove(self)
        self._callback.cancel()
        self.watched._change(self.watched.value, self.watched.rate)
        return True

    @staticmethod
    def _check(limit: float) -> float:
        limit = float(limit)
        if math.isnan(limit):
            raise ValueError("limit cannot be NaN")
        return limit

    def _is_short(self, value: float) -> bool:
        """Return whether the value still has to move to reach the limit."""
        return value < self._limit if self.rising else value > self._limit


def _is_removed(reference: WeakRef) -> bool:
    """Return whether this refers to an agent that was removed."""
    agent = reference()
    return agent is None or getattr(agent, "_removed", False)


def _fire(watched: ContinuousValue) -> None:
    """Call all thresholds reached now, even if the first callback moves the value back.

    The event holds the value object, but not the agents behind the callbacks.
    """
    watched._event = None
    if watched._next is not None:
        # It got here by its rate, and rounding can leave it just short of the limit
        watched._set(watched._reach(), watched.rate)
    value = watched.value
    reached = [t for t in watched._thresholds if t._armed and not t._is_short(value)]
    for threshold in reached:
        threshold._armed = False
    watched._change(value, watched.rate)
    for threshold in reached:
        if _is_removed(watched._owner):
            return
        threshold._callback.execute()
