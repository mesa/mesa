"""Core event management functionality for Mesa's discrete event simulation system.

This module provides the foundational data structures and classes needed for event-based
simulation in Mesa. The EventList class is a priority queue implementation that maintains
simulation events in chronological order while respecting event priorities. Key features:

- Priority-based event ordering
- Weak references to prevent memory leaks from canceled events
- Efficient event insertion and removal using a heap queue
- Support for event cancellation without breaking the heap structure
- Adaptive compaction, so repeated cancellation does not grow the heap without bound

The module contains three main components:
- Priority: An enumeration defining event priority levels (HIGH, DEFAULT, LOW)
- Event: A class representing individual events with timing and execution details
- EventList: A heap-based priority queue managing the chronological ordering of events

The implementation supports both pure discrete event simulation and hybrid approaches
combining agent-based modeling with event scheduling.
"""

from __future__ import annotations

import itertools
import math
import types
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, auto
from functools import partial
from heapq import heapify, heappop, heappush, nsmallest
from types import MethodType
from typing import TYPE_CHECKING, Any
from weakref import ReferenceType, WeakMethod, ref

if TYPE_CHECKING:
    from mesa import Model


def check_time(
    value: float | int, name: str = "time", *, allow_inf: bool = False
) -> None:
    """Raise ValueError if value is NaN, or infinite unless allow_inf is True."""
    if math.isnan(value) or (not allow_inf and math.isinf(value)):
        raise ValueError(f"{name} must be a finite number, got {value}")


def _create_callable_reference(
    function: Callable[..., None],
) -> ReferenceType[Any] | WeakMethod:
    """Validate and create a weak-reference wrapper for an event callback."""
    if not callable(function):
        raise TypeError("function must be a callable")

    if isinstance(function, types.FunctionType) and function.__name__ == "<lambda>":
        raise ValueError("function must be alive at Event creation.")

    if isinstance(function, MethodType):
        function_ref = WeakMethod(function)
    else:
        try:
            function_ref = ref(function)
        except TypeError as exc:
            raise TypeError("function must be weak referenceable") from exc

    return function_ref


def _get_owner(function: Callable[..., Any]) -> tuple[Callable[..., Any], Any]:
    """Unwrap partials and return the underlying callable and its ``__self__``.

    A callable counts as owned by an agent when that ``__self__`` has ``_removed``,
    so a method of the agent itself or a partial of one. A method of an object the
    agent holds (e.g. ``self.brain.decide``) is owned by that object, not the agent.
    """
    while type(function) is partial:
        function = function.func
    return function, getattr(function, "__self__", None)


def _make_owner_ref(owner: Any) -> ReferenceType[Any] | None:
    """Return a weak reference to an agent owner (an object with ``_removed``), or None."""
    if not hasattr(owner, "_removed"):
        return None
    try:
        return ref(owner)
    except TypeError:
        return None


def _owner_is_gone(owner_ref: ReferenceType[Any] | None) -> bool:
    """Return True if the owning agent was garbage-collected or marked removed."""
    if owner_ref is None:
        return False
    owner = owner_ref()
    return owner is None or getattr(owner, "_removed", False)


def _name_of(function: Callable[..., Any]) -> str:
    """Return the name used when warning about a collected callable."""
    return getattr(function, "__qualname__", type(function).__qualname__)


def _warn_callable_collected(name: str, what: str) -> None:
    """Warn that a scheduled callable was garbage-collected unexpectedly."""
    warnings.warn(
        f"The callable {name!r} of this {what} was garbage-collected before it "
        f"could run, so the {what} did nothing. Keep a reference to the "
        "callable (or the object it belongs to) for as long as it is scheduled.",
        RuntimeWarning,
        stacklevel=2,
    )


class Priority(IntEnum):
    """Enumeration of priority levels."""

    LOW = 10
    DEFAULT = 5
    HIGH = 1


class Event:
    """A simulation event.

    The callable is wrapped using weakref, so there is no need to explicitly cancel event if e.g., an agent
    is removed from the simulation.

    Attributes:
        time (float): The simulation time of the event
        fn (Callable): The function to execute for this event
        priority (Priority): The priority of the event
        unique_id (int) the unique identifier of the event
        function_args list[Any]: Argument for the function
        function_kwargs dict[str, Any]: Keyword arguments for the function


    Notes:
        Simulation events use a weak reference to the callable.
        If a callback is collected before it runs, a RuntimeWarning is emitted
        unless its owning agent was removed or collected. A callable is owned by
        an agent when it is a method of the agent itself, or a functools.partial
        of one. Keep a reference to the partial itself while it is scheduled.
        A method of
        an object the agent holds (e.g. ``self.brain.decide``) is not: that object
        is collected with the agent, so the warning appears when the agent is
        removed. Scheduling a method of the agent that calls the component avoids
        this.
        Lambda callbacks are rejected at Event creation.

    """

    _ids = itertools.count()

    @property
    def CANCELED(self) -> bool:  # noqa: D102
        return self._canceled

    def __init__(
        self,
        time: int | float,
        function: Callable[..., None],
        priority: Priority = Priority.DEFAULT,
        function_args: list[Any] | None = None,
        function_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a simulation event.

        Args:
            time: the instant of time of the simulation event
            function: the callable to invoke
            priority: the priority of the event
            function_args: arguments for callable
            function_kwargs: keyword arguments for the callable
        """
        super().__init__()
        check_time(time)
        self.time = time
        self.priority = priority.value
        self._canceled = False

        weak_ref_fn = _create_callable_reference(function)

        self.fn = weak_ref_fn
        unwrapped, owner = _get_owner(function)
        self._owner_ref = _make_owner_ref(owner)
        self._fn_name = _name_of(unwrapped)

        self.unique_id = next(self._ids)
        self.function_args = function_args if function_args else []
        self.function_kwargs = function_kwargs if function_kwargs else {}

        # Set by EventList.add_event, so cancel() can update the list's count.
        self._owner: ReferenceType[EventList] | None = None

    def execute(self) -> None:
        """Execute this event."""
        if not self._canceled:
            fn = self.fn() if self.fn is not None else None
            if fn is None:
                # An agent that was removed is collected right away, so a dead
                # reference to its method is expected and stays silent. However,
                # if a wrapper (e.g. functools.partial) was collected while the
                # owning agent is still alive, warn so the silent drop is noticed.
                if self._fn_name is not None and not _owner_is_gone(self._owner_ref):
                    _warn_callable_collected(self._fn_name, "event")
            elif not getattr(_get_owner(fn)[1], "_removed", False):
                fn(*self.function_args, **self.function_kwargs)

    def cancel(self) -> None:
        """Cancel this event."""
        if self._canceled:
            return

        self._canceled = True
        self.fn = None
        self.function_args = []
        self.function_kwargs = {}

        if self._owner is not None:
            owner = self._owner()
            if owner is not None:
                owner._on_cancellation()

    def __lt__(self, other: Event) -> bool:
        """Define a total ordering for events to be used by the heapq."""
        if self.time != other.time:
            return self.time < other.time
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.unique_id < other.unique_id

    def __getstate__(self) -> dict[str, Any]:
        """Prepare state for pickling."""
        state = self.__dict__.copy()
        # Convert weak references back to strong references for pickling
        fn = self.fn() if self.fn is not None else None
        state["_fn_strong"] = fn
        state["fn"] = None  # Don't pickle the weak reference
        state["_owner_strong"] = (
            self._owner_ref() if self._owner_ref is not None else None
        )
        state["_owner_ref"] = None
        if _owner_is_gone(self._owner_ref):
            # Preserve expected silence if the owner is already gone when pickled.
            state["_fn_name"] = None
        state["_owner"] = None  # Weak references cannot be pickled
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state after unpickling."""
        fn = state.pop("_fn_strong")
        owner_strong = state.pop("_owner_strong", None)
        self.__dict__.update(state)
        self._owner = None
        # Older pickles store the callable but do not store its owner separately.
        if fn is not None:
            unwrapped, owner_strong = _get_owner(fn)
            self._fn_name = _name_of(unwrapped)
        self._owner_ref = _make_owner_ref(owner_strong)
        # Recreate callable reference strategy.
        if fn is not None:
            self.fn = _create_callable_reference(fn)
        else:
            self.fn = None


@dataclass(frozen=True, slots=True)
class Schedule:
    """Defines when something should happen repeatedly.

    Attributes:
        interval: Time between executions (fixed value or callable returning value).
            Must be finite and > 0.
        start: Absolute time to begin (None = use current model time + interval)
        end: Absolute time to stop (None = no end)
        count: Maximum executions (None = unlimited)
    """

    interval: float | int | Callable[[Model], float | int] = 1.0
    start: float | None = None
    end: float | None = None
    count: int | None = None

    def __post_init__(self):
        """Validate schedule parameters."""
        if not callable(self.interval):
            _check_interval(self.interval)

        if self.count is not None and self.count <= 0:
            raise ValueError(
                f"Schedule count must be > 0 if provided, got {self.count}"
            )

        if self.end is not None:
            check_time(self.end, "end", allow_inf=True)

        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(
                f"Schedule start ({self.start}) cannot be after end ({self.end})"
            )


def _check_interval(interval: float | int) -> None:
    """Raise ValueError unless the interval is finite and > 0."""
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"Schedule interval must be finite and > 0, got {interval}")


class EventGeneratorState(IntEnum):
    """Lifecycle state of an EventGenerator.

    FINISHED, CANCELED and FAILED are final: a generator never leaves them.
    """

    PENDING = auto()  # constructed, not yet started by the model
    ACTIVE = auto()  # an execution is scheduled
    PAUSED = auto()  # held; nothing scheduled
    FINISHED = auto()  # count reached, or the next time would pass schedule.end
    CANCELED = auto()  # canceled, or its callable died or its agent was removed
    FAILED = auto()  # computing the next time raised


class EventGenerator:
    """A generator that creates recurring events based on a Schedule.

    Unlike a single Event, an EventGenerator is persistent. Create one with
    ``model.schedule_recurring()``. ``pause()`` holds it and ``resume()``
    continues it; ``cancel()`` ends it for good. It also ends by itself once
    ``schedule.count`` executions have run or the next execution would pass
    ``schedule.end``.

    Attributes:
        model: The model this generator belongs to
        function: The callable to execute for each generated event
        schedule: The Schedule defining when events occur
        priority: Priority level for generated events

    Notes:
        Event generators use a weak reference to the callable. Therefore, you cannot pass a lambda function in fn.
        If the callback is collected, the generator is canceled with a RuntimeWarning unless its owning agent was removed
        or collected. Keep a reference to the partial itself while it is scheduled, for example on the agent.
        A callable is owned by an agent when it is a method of the agent itself, or a functools.partial of one. A method
        of an object the agent holds (e.g. ``self.brain.decide``) is not: that object is collected with the agent, so the
        warning appears when the agent is removed. Scheduling a method of the agent that calls the component avoids this.

        An exception from the callback or from a callable interval propagates
        to the caller. After a callback raises, the generator continues as
        if the callback had returned, and the call counts toward
        ``schedule.count``. If computing the next time raises, the generator
        becomes FAILED.

    """

    def __init__(
        self,
        model: Model,
        function: Callable[..., None],
        schedule: Schedule,
        priority: Priority = Priority.DEFAULT,
    ) -> None:
        """Initialize an EventGenerator.

        Args:
            model: The model this generator belongs to
            function: The callable to execute for each generated event.
                     Use functools.partial to bind arguments.
            schedule: The Schedule defining timing
            priority: Priority level for generated events
        """
        self.model = model
        self.function = _create_callable_reference(function)
        unwrapped, owner = _get_owner(function)
        self._owner_ref = _make_owner_ref(owner)
        self._fn_name = _name_of(unwrapped)
        self.schedule = schedule
        self.priority = priority

        self._state: EventGeneratorState = EventGeneratorState.PENDING
        self._current_event: Event | None = None
        self._execution_count: int = 0

    @property
    def state(self) -> EventGeneratorState:
        """Current lifecycle state. Read-only: use pause(), resume() and cancel()."""
        return self._state

    @property
    def is_active(self) -> bool:
        """Return whether the generator is ACTIVE or PAUSED, so not yet ended."""
        return self._state in (EventGeneratorState.ACTIVE, EventGeneratorState.PAUSED)

    @property
    def is_paused(self) -> bool:
        """Return whether the generator is paused.

        A paused generator is still active, so running is ``is_active and not is_paused``.
        """
        return self._state is EventGeneratorState.PAUSED

    @property
    def execution_count(self) -> int:
        """Return how often the callback ran, including runs that raised.

        Kept across pause() and resume().
        """
        return self._execution_count

    @property
    def next_scheduled_time(self) -> float | None:
        """Return the time of the next scheduled execution, or None if not scheduled.

        While the callback runs, this is None, unless the callback scheduled
        a replacement by pausing and resuming the generator.
        """
        if self._current_event is None:
            return None
        return self._current_event.time

    def _get_interval(self) -> float | int:
        """Get the next interval value."""
        if callable(self.schedule.interval):
            interval = self.schedule.interval(self.model)
            _check_interval(interval)
            return interval
        return self.schedule.interval

    def _count_used_up(self) -> bool:
        """Whether schedule.count executions have run."""
        return (
            self.schedule.count is not None
            and self._execution_count >= self.schedule.count
        )

    def _execute_and_reschedule(self) -> None:
        """Execute the function and schedule the next event."""
        if self._state is not EventGeneratorState.ACTIVE:
            return
        self._current_event = None  # it is executing

        # Check weakref HERE (execution time), not in property getter
        # This matches Event class behavior - weakref check during execution
        fn = self.function() if self.function is not None else None
        if fn is None or getattr(_get_owner(fn)[1], "_removed", False):
            # Cancel the generator if weakref is dead or its agent was removed.
            # An agent's partial can disappear on its own while its owner is alive.
            if (
                fn is None
                and self._fn_name is not None
                and not _owner_is_gone(self._owner_ref)
            ):
                _warn_callable_collected(self._fn_name, "event generator")
            self._end(EventGeneratorState.CANCELED)
            return

        # Use up the count before the call, so a callback that pauses and
        # resumes this generator already sees the budget spent.
        self._execution_count += 1
        try:
            fn()
        finally:
            # Also after an exception, so one failing call doesn't silently
            # end the generator (and with it model.step()).
            if self._count_used_up():
                if self.is_active:
                    self._end(EventGeneratorState.FINISHED)
            elif (
                self._state is EventGeneratorState.ACTIVE
                and self._current_event is None
            ):
                # The callback didn't pause, cancel or resume it. If both the
                # callback and the interval raise, the interval's error
                # surfaces, with the callback's as its context.
                self._schedule_following()

    def _schedule_following(self) -> bool:
        """Schedule the next execution at now + interval, not before schedule.start.

        Returns:
            True if it was scheduled. False if it would pass schedule.end;
            the generator is then FINISHED.

        Raises:
            Exception: Whatever computing the interval raised; the generator
                is then FAILED.
        """
        try:
            next_time = self.model.time + self._get_interval()
        except Exception:
            self._end(EventGeneratorState.FAILED)
            raise
        if self.schedule.start is not None:
            # Only matters for a resume before the first execution.
            next_time = max(next_time, self.schedule.start)
        if self.schedule.end is not None and next_time > self.schedule.end:
            self._end(EventGeneratorState.FINISHED)
            return False
        self._schedule_next(next_time)
        return True

    def _schedule_next(self, time: float) -> None:
        """Schedule the next event at the given time."""
        self._current_event = Event(
            time,
            self._execute_and_reschedule,
            priority=self.priority,
        )
        self.model._event_list.add_event(self._current_event)

    def _end(self, state: EventGeneratorState) -> None:
        """Move to a final state, dropping any scheduled execution."""
        if self._current_event is not None:
            self._current_event.cancel()
            self._current_event = None
        self._state = state
        self.model._event_generators.discard(self)

    def _start(self) -> EventGenerator:
        """Schedule the first execution. Called by the model.

        A schedule whose first execution would already pass schedule.end
        starts as FINISHED.

        Returns:
            Self for method chaining

        Raises:
            ValueError: If the generator was already started, or if
                schedule.start is in the past.
        """
        if self._state is not EventGeneratorState.PENDING:
            raise ValueError(
                f"Cannot start a generator in {self._state.name} state; "
                f"create a new one with model.schedule_recurring()."
            )

        if self.schedule.start is not None and self.schedule.start < self.model.time:
            raise ValueError(
                f"Cannot start recurring schedule in the past. "
                f"Start time is {self.schedule.start}, current time is {self.model.time}"
            )

        self._state = EventGeneratorState.ACTIVE
        self.model._event_generators.add(self)
        if self.schedule.start is None:
            # Default: start at next interval from now
            self._schedule_following()
        else:
            # Schedule already rejects a start after its end.
            self._schedule_next(self.schedule.start)
        return self

    def pause(self) -> bool:
        """Hold the generator (ACTIVE -> PAUSED), dropping its scheduled execution.

        Continue it later with resume().

        Returns:
            True if the generator was paused, False if it wasn't ACTIVE.
        """
        if self._state is not EventGeneratorState.ACTIVE:
            return False

        self._state = EventGeneratorState.PAUSED
        if self._current_event is not None:
            self._current_event.cancel()
            self._current_event = None
        return True

    def resume(self) -> bool:
        """Continue a paused generator (PAUSED -> ACTIVE).

        The next execution is at now + interval: a generator doesn't keep
        its phase across a pause. It is never before schedule.start.

        Returns:
            True if an execution was scheduled. False if the generator was
            already ACTIVE, or if its count is used up or the next time
            would pass schedule.end (it is then FINISHED).

        Raises:
            ValueError: If the generator is in a final state, or wasn't
                started by the model.
            Exception: Whatever a callable interval raised, or ValueError if
                it returned an invalid interval; the generator is then FAILED.
        """
        if self._state is EventGeneratorState.ACTIVE:
            return False
        if self._state is not EventGeneratorState.PAUSED:
            raise ValueError(
                f"Cannot resume a generator in {self._state.name} state; only "
                f"a PAUSED generator can be resumed."
            )
        if self._count_used_up():
            self._end(EventGeneratorState.FINISHED)
            return False
        self._state = EventGeneratorState.ACTIVE
        return self._schedule_following()

    def cancel(self) -> bool:
        """End the generator for good (-> CANCELED).

        Returns:
            True if the generator was canceled, False if it had already ended.
        """
        if self._state in (
            EventGeneratorState.FINISHED,
            EventGeneratorState.CANCELED,
            EventGeneratorState.FAILED,
        ):
            return False
        self._end(EventGeneratorState.CANCELED)
        return True

    def __getstate__(self) -> dict[str, Any]:
        """Prepare state for pickling."""
        state = self.__dict__.copy()
        fn = self.function() if self.function is not None else None
        state["_fn_strong"] = fn
        state["function"] = None
        state["_owner_strong"] = (
            self._owner_ref() if self._owner_ref is not None else None
        )
        state["_owner_ref"] = None
        if _owner_is_gone(self._owner_ref):
            # Preserve expected silence if the owner is already gone when pickled.
            state["_fn_name"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state after unpickling."""
        # Keep strong references alive during entire method
        fn = state.pop("_fn_strong")
        owner_strong = state.pop("_owner_strong", None)

        # Update state first (keeps references alive)
        self.__dict__.update(state)
        # Older pickles store the callable but do not store its owner separately.
        if fn is not None:
            unwrapped, owner_strong = _get_owner(fn)
            self._fn_name = _name_of(unwrapped)
        self._owner_ref = _make_owner_ref(owner_strong)

        # Now recreate weak reference
        if fn is not None:
            if isinstance(fn, MethodType):
                self.function = WeakMethod(fn)
            else:
                self.function = ref(fn)
        else:
            self.function = None


class EventList:
    """An event list.

    This is a heap queue sorted list of events. Events are always removed from the left, so heapq is a performant and
    appropriate data structure. Events are sorted based on their time stamp, their priority, and their unique_id
    as a tie-breaker, guaranteeing a complete ordering.

    Canceling an event leaves it on the heap so the heap invariant is not broken.
    Models that repeatedly cancel and reschedule an event would therefore grow the
    heap without bound, so the list counts the canceled events it holds and rebuilds
    itself once they dominate. That count also makes len() an O(1) operation.

    Attributes:
        COMPACTION_RATIO (float): Fraction of canceled events above which the heap is
            rebuilt, which also bounds the peak heap at L / (1 - COMPACTION_RATIO)

    Notes:
        An event belongs to one event list at a time. Adding the same event to a
        second list hands ownership over, and the first list's count goes stale.

    """

    COMPACTION_RATIO: float = 0.25

    def __init__(self):
        """Initialize an event list."""
        self._events: list[Event] = []
        self._n_canceled: int = 0
        # Built once and handed to every event, since creating it per push is costly.
        self._self_ref: ReferenceType[EventList] = ref(self)
        heapify(self._events)

    def __getstate__(self) -> dict[str, Any]:
        """Prepare state for pickling."""
        state = self.__dict__.copy()
        state["_self_ref"] = None  # Weak references cannot be pickled
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state after unpickling.

        Events drop their weak reference to this list when pickled, so it has to
        be re-established or later cancellations would go uncounted.
        """
        self.__dict__.update(state)
        self._self_ref = ref(self)
        for event in self._events:
            event._owner = self._self_ref

    def add_event(self, event: Event):
        """Add the event to the event list.

        Args:
            event (Event): The event to be added

        Raises:
            ValueError: If the event has already been canceled. Cancellation is
                terminal, so such an event could never execute.
            ValueError: If the event is already queued in this list. One event
                would then occupy several heap slots while ``cancel()`` only
                counts it once, so the canceled total, ``len()`` and
                ``is_empty()`` would all drift apart.

        """
        if event.CANCELED:
            raise ValueError(
                "Cannot add a canceled event to an event list. Cancellation is "
                "terminal, so the event would never execute."
            )

        if event._owner is not None and event._owner() is self:
            raise ValueError(
                "Event is already in this event list. Schedule a new Event "
                "instead of re-adding one that is still queued."
            )

        event._owner = self._self_ref
        heappush(self._events, event)

    def _on_cancellation(self) -> None:
        """Record a canceled event, compacting the heap once they dominate it.

        Only cancellation raises the share of canceled events, since adding an
        event grows the heap and popping one discards a tombstone. So this is
        the single place where compaction can become worthwhile.
        """
        self._n_canceled += 1

        if self._n_canceled > len(self._events) * self.COMPACTION_RATIO:
            self.compact()

    def peek_ahead(self, n: int = 1) -> list[Event]:
        """Look at the first n non-canceled event in the event list.

        Args:
            n (int): The number of events to look ahead

        Returns:
            list[Event]

        Raises:
            IndexError: If the eventlist is empty

        Notes:
            this method can return a list shorted then n if the number of non-canceled events on the event list
            is less than n.

        """
        # look n events ahead
        if self.is_empty():
            raise IndexError("event list is empty")

        # Filter out canceled events and get n smallest in correct chronological order
        return nsmallest(n, (e for e in self._events if not e.CANCELED))

    def pop_event(self) -> Event:
        """Pop the first element from the event list."""
        while self._events:
            event = heappop(self._events)

            if not event.CANCELED:
                # No longer on the heap, so a later cancel() must not be counted here.
                event._owner = None
                return event

            self._n_canceled -= 1

        raise IndexError("Event list is empty")

    def compact(self) -> None:
        """Remove all canceled events from the heap and rebuild it.

        If there are many canceled events, compaction can speed up performance substantially.
        """
        self._events = [e for e in self._events if not e.CANCELED]
        self._n_canceled = 0
        heapify(self._events)

    def is_empty(self) -> bool:
        """Return whether the event list is empty."""
        return len(self) == 0

    def __contains__(self, event: Event) -> bool:  # noqa
        if event.CANCELED:
            return False
        return event in self._events

    def __len__(self) -> int:  # noqa
        return len(self._events) - self._n_canceled

    def __repr__(self) -> str:
        """Return a string representation of the event list."""
        events_str = ", ".join(
            [
                f"Event(time={e.time}, priority={e.priority}, id={e.unique_id})"
                for e in self._events
                if not e.CANCELED
            ]
        )
        return f"EventList([{events_str}])"

    def remove(self, event: Event) -> None:
        """Remove an event from the event list.

        Args:
            event (Event): The event to be removed

        """
        # We use lazy deletion: mark the event as canceled without
        # removing it from the heap to preserve heap invariants.
        # Canceled events are skipped during pop and may trigger
        # adaptive compaction if they dominate the heap.
        if event._owner is not None and event._owner() is self:
            event.cancel()

    def clear(self) -> None:
        """Clear the event list."""
        # Detach the events, so a later cancel() is not counted against this list.
        for event in self._events:
            event._owner = None
        self._events.clear()
        self._n_canceled = 0
