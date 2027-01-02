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

import contextlib
import itertools
import logging
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import KW_ONLY, dataclass
from enum import IntEnum, auto
from heapq import heapify, heappop, heappush, nsmallest
from numbers import Real
from typing import TYPE_CHECKING, Any
from weakref import ReferenceType, ref

from mesa.mesa_logging import create_module_logger
from mesa.utils import (
    NUMPY_NUMBER_TYPES,
    WeakRef,
    check_time,
    convert_numpy_scalar,
    create_callable_reference,
    get_owner,
)

if TYPE_CHECKING:
    from mesa import Model


_mesa_logger = create_module_logger()


def _name_of(function: Callable[..., Any]) -> str:
    """Return the name used when warning about a collected callable."""
    return getattr(function, "__qualname__", type(function).__qualname__)


def _track_owner(
    function: Callable[..., Any],
) -> tuple[bool, str | None, ReferenceType[Any] | None]:
    """Return what is needed to decide on a warning once the callable is dead.

    These are whether an agent owns the callable, its name for the warning, and a
    weak reference to the agent. The last two are None when they aren't needed.
    """
    unwrapped, owner = get_owner(function)
    if not hasattr(owner, "_removed"):
        return False, _name_of(unwrapped), None
    if unwrapped is function:
        # A method of the agent only dies with the agent, so it never warns.
        return True, None, None
    # A partial of an agent's method can die while the agent is still active.
    return True, _name_of(unwrapped), WeakRef(owner)


def _describe(function: Callable[..., Any]) -> str:
    """Name a callback in a log message: its function, and the object it belongs to.

    The object is only added if its class defines ``__str__``, as agents and actions
    do. Only called once DEBUG is enabled, so building the name costs nothing otherwise.
    """
    unwrapped, owner = get_owner(function)
    name = _name_of(unwrapped)
    if type(owner).__str__ is object.__str__:
        return name
    try:
        return f"{name} ({owner})"
    except Exception:  # for example, a removed agent that shows its cell
        return f"{name} ({type(owner).__name__})"


def _log_debug(message: str, time: float, *args: Any) -> None:
    """Log at DEBUG with the model time as ``record.model_time``."""
    # stacklevel=2 so the record points at the caller, not at this helper
    _mesa_logger.debug(message, time, *args, extra={"model_time": time}, stacklevel=2)


def _is_owner_gone(agent_owned: bool, agent_ref: ReferenceType[Any] | None) -> bool:
    """Return whether the agent owning a dead callable was removed or collected.

    Without a reference to the agent, the callable was a method of the agent
    itself, which only dies with it.
    """
    if not agent_owned:
        return False
    agent = agent_ref() if agent_ref is not None else None
    return agent is None or agent._removed


def _is_owner_removed(function: Callable[..., Any]) -> bool:
    """Return whether the callable is owned by an agent that was removed."""
    return bool(getattr(get_owner(function)[1], "_removed", False))


def _warn_callable_collected(name: str, what: str) -> None:
    """Warn that a callable was garbage-collected while it was still scheduled."""
    warnings.warn(
        f"The callable {name!r} of this {what} was garbage-collected before it "
        f"could run, so the {what} did nothing. Keep a reference to the "
        "callable (or the object it belongs to) for as long as it is scheduled.",
        RuntimeWarning,
        stacklevel=2,
    )


def _raise_locked() -> None:
    """Refuse a change of a locked event list."""
    raise RuntimeError(
        "Events can't be added, canceled, popped or cleared while TIME_ADVANCING is "
        "sent. A handler of TIME_ADVANCING may read and record the state and may stop the "
        "model. To change the model, schedule an event at another moment. Create a new "
        "model after this error, because the change that caused it can be half done."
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

    The time, priority and unique_id decide the place of the event in the event list,
    so they are read-only. To move an event, cancel it and schedule a new one.

    Attributes:
        time (float): The simulation time of the event (read-only)
        fn (Callable): The function to execute for this event
        priority (int): The value of the priority of the event (read-only)
        unique_id (int) the unique identifier of the event (read-only)
        function_args list[Any]: Argument for the function
        function_kwargs dict[str, Any]: Keyword arguments for the function


    Notes:
        Simulation events use a weak reference to the callable.
        If the callback no longer exists at execution time (e.g., because an agent
        has been removed), execution will fail silently.
        If a callable that no agent owns is garbage-collected before it runs, a
        RuntimeWarning is emitted instead. A callable is owned by an agent when it
        is a method of the agent itself, or a functools.partial of one. Such a
        partial can be collected while its agent is still in the model, which also
        emits the warning. To pass arguments, use ``function_args`` and
        ``function_kwargs`` instead of a partial. A method of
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

    @property
    def time(self) -> int | float:  # noqa: D102
        return self._time

    @property
    def priority(self) -> int:  # noqa: D102
        return self._priority

    @property
    def unique_id(self) -> int:  # noqa: D102
        return self._unique_id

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
        self._time = time
        self._priority = priority.value
        self._canceled = False

        weak_ref_fn = create_callable_reference(function)

        self.fn = weak_ref_fn
        self._agent_owned, self._fn_name, self._agent_ref = _track_owner(function)

        self._unique_id = next(self._ids)
        self.function_args = function_args if function_args else []
        self.function_kwargs = function_kwargs if function_kwargs else {}

        # Set by EventList.add_event, so cancel() can update the list's count.
        self._owner: ReferenceType[EventList] | None = None

    def execute(self) -> None:
        """Execute this event."""
        if not self._canceled:
            fn = self.fn() if self.fn is not None else None
            debug = _mesa_logger.isEnabledFor(logging.DEBUG)
            if fn is None:
                # An agent that was removed is collected right away, so a dead
                # reference to its method is expected and stays silent.
                if not _is_owner_gone(self._agent_owned, self._agent_ref):
                    _warn_callable_collected(self._fn_name, "event")
                elif debug:
                    _log_debug(
                        "t=%s dropped event %s: its agent is gone",
                        self.time,
                        self.unique_id,
                    )
            elif not _is_owner_removed(fn):
                # A generator's event logs the call itself, once it knows the call
                # happens: its function may belong to an agent removed meanwhile.
                if debug and not isinstance(get_owner(fn)[1], EventGenerator):
                    _log_debug("t=%s executing %s", self.time, _describe(fn))
                fn(*self.function_args, **self.function_kwargs)
            elif debug:
                _log_debug(
                    "t=%s dropped %s: its agent was removed", self.time, _describe(fn)
                )

    def cancel(self) -> None:
        """Cancel this event.

        Raises:
            RuntimeError: If the event is in an event list that is locked.
        """
        if self._canceled:
            return

        owner = self._owner() if self._owner is not None else None
        if owner is not None and owner._locked:
            _raise_locked()

        self._canceled = True
        self.fn = None
        self.function_args = []
        self.function_kwargs = {}

        if owner is not None:
            owner._on_cancellation()

    def __lt__(self, other: Event) -> bool:
        """Define a total ordering for events to be used by the heapq."""
        if self._time != other._time:
            return self._time < other._time
        if self._priority != other._priority:
            return self._priority < other._priority
        return self._unique_id < other._unique_id

    def __getstate__(self) -> dict[str, Any]:
        """Prepare state for pickling."""
        state = self.__dict__.copy()
        # Convert weak reference back to strong reference for pickling
        fn = self.fn() if self.fn is not None else None
        # Before the callable: if deepcopy reaches the object of a method through its
        # partial, it makes a second copy of that partial there, and this one is lost.
        state["_method_strong"] = get_owner(fn)[0]
        state["_fn_strong"] = fn
        state["fn"] = None  # Don't pickle the weak reference
        state["_owner"] = None  # Weak references cannot be pickled
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state after unpickling."""
        state.pop("_method_strong", None)
        fn = state.pop("_fn_strong")
        # In a cycle, EventList.__setstate__ may already have restored the owner.
        owner = getattr(self, "_owner", None)
        self.__dict__.update(state)
        self._owner = owner

        # Keep new event IDs ahead of restored IDs to preserve tie-breaking.
        Event._ids = itertools.count(max(next(Event._ids), self.unique_id + 1))

        # Recreate callable reference strategy.
        if fn is not None:
            self.fn = create_callable_reference(fn)
        else:
            self.fn = None


@dataclass(frozen=True, slots=True)
class Schedule:
    """Defines when something should happen repeatedly.

    A schedule can be used for a recurring event, for recording a state, and for
    clearing a table. A schedule can't be changed once created, so it can be used
    more than once. If you only need an interval, you can give the number instead, so
    ``schedule=5`` is the same as ``schedule=Schedule(interval=5)``.

    Without a ``start``, a schedule counts from the moment you use it. Recording a
    state and clearing a table begin right away, so that you also have the state at
    that moment. A recurring event begins one interval later. So if you use
    ``interval=5`` at time 7, a state is recorded at 7, 12, 17, and so on, and a
    recurring event runs at 12, 17, 22, and so on.

    Attributes:
        interval: Time between executions, which must be finite and > 0. This is a
            number, or a callable that is called with the model and the time of an
            execution, and returns the time until the next one. For a recurring
            event that time is ``model.time``. When a schedule is used to record or
            clear data it can be later, so use the time and not ``model.time``.
        start: Absolute time to begin (None = see above). It can't be in the past
            when the schedule is used.
        end: Absolute time to stop (None = no end)
        count: Maximum number of times (None = unlimited)
    """

    interval: float | int | Callable[[Model, float], float | int] = 1.0
    _: KW_ONLY
    start: float | None = None
    end: float | None = None
    count: int | None = None

    def __post_init__(self):
        """Validate schedule parameters."""
        if not callable(self.interval):
            object.__setattr__(self, "interval", check_interval(self.interval))

        # A time may fit in a NumPy dtype even when a later time does not.
        for name in ("start", "end"):
            value = getattr(self, name)
            if isinstance(value, NUMPY_NUMBER_TYPES):
                object.__setattr__(self, name, convert_numpy_scalar(value))

        if self.count is not None and self.count <= 0:
            raise ValueError(
                f"Schedule count must be > 0 if provided, got {self.count}"
            )

        if self.end is not None:
            check_time(self.end, "end", allow_inf=True)

        if self.start is not None:
            check_time(self.start, "start")

        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(
                f"Schedule start ({self.start}) cannot be after end ({self.end})"
            )


def convert_to_schedule(value: Any, argument: str = "schedule") -> Schedule:
    """Return a Schedule as it is, and a number as a Schedule with that interval.

    Raises:
        TypeError: if the value is something else. ``argument`` is its name.
    """
    if isinstance(value, Schedule):
        return value
    if isinstance(value, Real):
        return Schedule(interval=value)
    raise TypeError(f"{argument} must be a Schedule or a number, got {value!r}")


def check_start(schedule: Schedule, now: float, tolerance: float = 0) -> None:
    """Raise ValueError if the schedule has a start that lies before ``now``.

    A schedule doesn't know the model, so this is checked when it is used. A start
    that is at most ``tolerance`` before ``now`` is accepted.
    """
    if schedule.start is not None and schedule.start < now - tolerance:
        raise ValueError(
            f"Cannot start a schedule in the past. "
            f"Start time is {schedule.start}, current time is {now}"
        )


def check_interval(interval: float | int) -> float | int:
    """Return the interval, or raise an error unless it is a finite number > 0."""
    if isinstance(interval, bool) or not isinstance(interval, Real):
        raise TypeError(
            f"Schedule interval must be a number, or a function that returns one, "
            f"got {interval!r}"
        )
    if isinstance(interval, NUMPY_NUMBER_TYPES):
        interval = convert_numpy_scalar(interval)
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"Schedule interval must be finite and > 0, got {interval}")
    return interval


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
        A simulation event where the callable no longer exists (e.g., because the agent has been removed from the model)
        cancels the generator silently. To pass arguments, use ``function_args`` and ``function_kwargs`` of
        ``model.schedule_recurring()``: the generator holds them and passes them to every call.
        If a callable that no agent owns is garbage-collected, the generator is canceled with a RuntimeWarning instead.
        The same happens if a partial of an agent's method is collected while the agent is still in the model.
        A callable is owned by an agent when it is a method of the agent itself, or a functools.partial of one. A method
        of an object the agent holds (e.g. ``self.brain.decide``) is not: that object is collected with the agent, so the
        warning appears when the agent is removed. Scheduling a method of the agent that calls the component avoids this.

        An exception from the callback or from a callable interval propagates
        to the caller. After a callback raises, the generator continues as
        if the callback had returned, and the call counts toward
        ``schedule.count``. If computing the next time raises, the generator
        becomes FAILED unless the interval callable paused, canceled, or
        rescheduled it.

    """

    def __init__(
        self,
        model: Model,
        function: Callable[..., None],
        schedule: Schedule | float,
        priority: Priority = Priority.DEFAULT,
        function_args: list[Any] | None = None,
        function_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize an EventGenerator.

        Args:
            model: The model this generator belongs to
            function: The callable to execute for each generated event
            schedule: The Schedule defining timing, or a number for its interval
            priority: Priority level for generated events
            function_args: Positional arguments passed to every call
            function_kwargs: Keyword arguments passed to every call
        """
        self.model = model
        self.function = create_callable_reference(function)
        self._agent_owned, self._fn_name, self._agent_ref = _track_owner(function)
        self.schedule = convert_to_schedule(schedule)
        self.priority = priority
        self.function_args = function_args if function_args else []
        self.function_kwargs = function_kwargs if function_kwargs else {}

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
            return check_interval(self.schedule.interval(self.model, self.model.time))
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
        debug = _mesa_logger.isEnabledFor(logging.DEBUG)
        if fn is None or _is_owner_removed(fn):
            if debug and fn is not None:
                _log_debug(
                    "t=%s dropped %s: its agent was removed",
                    self.model.time,
                    _describe(fn),
                )
            elif debug and _is_owner_gone(self._agent_owned, self._agent_ref):
                _log_debug(
                    "t=%s dropped %s: its agent is gone",
                    self.model.time,
                    self._fn_name or "a collected callable",
                )
            # Cancel the generator if weakref is dead or its agent was removed.
            self._end(EventGeneratorState.CANCELED)
            # A dead callable is only worth a warning if its agent isn't gone: a
            # removed agent is collected right away, so it also shows up as dead.
            if fn is None and not _is_owner_gone(self._agent_owned, self._agent_ref):
                _warn_callable_collected(self._fn_name, "event generator")
            return

        if debug:
            _log_debug("t=%s executing %s", self.model.time, _describe(fn))
        # Use up the count before the call, so a callback that pauses and
        # resumes this generator already sees the budget spent.
        self._execution_count += 1
        try:
            fn(*self.function_args, **self.function_kwargs)
        finally:
            # Also after an exception, so one failing call doesn't silently
            # end the generator (and with it model.step()).
            if self._count_used_up():
                if self.is_active:
                    self._end(EventGeneratorState.FINISHED)
            elif _is_owner_removed(fn):
                if self.is_active:
                    self._end(EventGeneratorState.CANCELED)
            elif (
                self._state is EventGeneratorState.ACTIVE
                and self._current_event is None
            ):
                # The callback didn't pause, cancel or resume it. If both the
                # callback and the interval raise, the interval's error
                # surfaces, with the callback's as its context.
                self._schedule_following()

    def _continue_in_copy(self) -> None:
        """Schedule the next execution if the model was copied during this one.

        That normally happens once the callback has returned, but a copy doesn't
        have the call that is running, so there it never returns.
        """
        if self._state is EventGeneratorState.ACTIVE and self._current_event is None:
            fn = self.function() if self.function is not None else None
            if self._count_used_up():
                self._end(EventGeneratorState.FINISHED)
            elif (
                _is_owner_gone(self._agent_owned, self._agent_ref)
                if fn is None  # nothing else in the copy refers to a removed agent
                else _is_owner_removed(fn)
            ):
                self._end(EventGeneratorState.CANCELED)
            else:
                self._schedule_following()

    def _schedule_following(self) -> bool:
        """Schedule the next execution at now + interval, not before schedule.start.

        Returns:
            True if scheduled. False if the interval callable paused, canceled
            or rescheduled the generator, or if passing schedule.end finished it.

        Raises:
            Exception: Whatever computing the interval raised; the generator
                is then FAILED unless the interval callable paused, canceled,
                or rescheduled it.
        """
        if self.schedule.end is not None and self.model.time >= self.schedule.end:
            self._end(EventGeneratorState.FINISHED)
            return False
        try:
            next_time = self.model.time + self._get_interval()
        except Exception:
            if (
                self._state is EventGeneratorState.ACTIVE
                and self._current_event is None
            ):
                self._end(EventGeneratorState.FAILED)
            raise
        if (
            self._state is not EventGeneratorState.ACTIVE
            or self._current_event is not None
        ):
            return False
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
        self.function_args = []
        self.function_kwargs = {}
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
            RuntimeError: If the model has been stopped.
        """
        if self._state is not EventGeneratorState.PENDING:
            raise ValueError(
                f"Cannot start a generator in {self._state.name} state; "
                f"create a new one with model.schedule_recurring()."
            )

        check_start(self.schedule, self.model.time)

        self.model._check_not_stopped()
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

        Continue it later with resume(). The caller must retain a reference
        to the generator if it is to be resumed.

        Returns:
            True if the generator was paused, False if it wasn't ACTIVE.
        """
        if self._state is not EventGeneratorState.ACTIVE:
            return False

        self._state = EventGeneratorState.PAUSED
        if self._current_event is not None:
            self._current_event.cancel()
            self._current_event = None
        self.model._event_generators.discard(self)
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
            RuntimeError: If the model has been stopped.
            Exception: Whatever a callable interval raised, or ValueError if
                it returned an invalid interval; the generator is then FAILED
                unless the interval callable paused, canceled, or rescheduled
                it.
        """
        if self._state is EventGeneratorState.ACTIVE:
            return False
        if self._state is not EventGeneratorState.PAUSED:
            raise ValueError(
                f"Cannot resume a generator in {self._state.name} state; only "
                f"a PAUSED generator can be resumed."
            )
        self.model._check_not_stopped()
        if self._count_used_up():
            self._end(EventGeneratorState.FINISHED)
            return False
        self._state = EventGeneratorState.ACTIVE
        self.model._event_generators.add(self)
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
        state["_method_strong"] = get_owner(fn)[0]  # see Event.__getstate__
        state["_fn_strong"] = fn
        state["function"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state after unpickling."""
        # Keep strong references alive during entire method
        state.pop("_method_strong", None)
        fn = state.pop("_fn_strong")
        # Generators pickled before arguments were supported have none
        state.setdefault("function_args", [])
        state.setdefault("function_kwargs", {})

        # Update state first (keeps references alive)
        self.__dict__.update(state)

        # Now recreate weak references
        self.function = create_callable_reference(fn) if fn is not None else None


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

    _locked: bool = False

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
        # A copy made while TIME_ADVANCING is sent is not itself sending it
        state.pop("_locked", None)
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
            RuntimeError: If the event list is locked.

        """
        if self._locked:
            _raise_locked()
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

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Refuse to add, cancel, pop or clear events inside the ``with`` block.

        Only the event list checks this. Something that changes its own state before
        it changes an event, such as an EventGenerator, can be left halfway.
        """
        self._locked = True
        try:
            yield
        finally:
            self._locked = False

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
        """Look at the first n non-canceled events in the event list.

        Args:
            n (int): The number of events to look ahead

        Returns:
            list[Event]

        Raises:
            IndexError: If the eventlist is empty

        Notes:
            This method can return a list shorter than n if the number of
            non-canceled events on the event list is less than n. Canceled
            events at the front of the list are dropped on the way, so looking
            at the next event only costs O(1) on average.

        """
        events = self._events
        while events and events[0].CANCELED:
            heappop(events)
            self._n_canceled -= 1

        if not events:
            raise IndexError("event list is empty")
        if n == 1:
            return [events[0]]

        # Filter out canceled events and get n smallest in correct chronological order
        return nsmallest(n, (e for e in events if not e.CANCELED))

    def pop_event(self) -> Event:
        """Pop the first element from the event list.

        Raises:
            RuntimeError: If the event list is locked.
        """
        if self._locked:
            _raise_locked()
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
        """Clear the event list.

        Raises:
            RuntimeError: If the event list is locked.
        """
        if self._locked:
            _raise_locked()
        # Detach the events, so a later cancel() is not counted against this list.
        for event in self._events:
            event._owner = None
        self._events.clear()
        self._n_canceled = 0
