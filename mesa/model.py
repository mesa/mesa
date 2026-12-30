"""The model class for Mesa framework.

Core Objects: Model
"""

# Postpone annotation evaluation to avoid NameError from forward references (PEP 563). Remove once Python 3.14+ is required.
from __future__ import annotations

import copy
import logging
import random
import warnings
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from mesa.agent import Agent
from mesa.agentset import _HardKeyAgentSet
from mesa.experimental.data_collection.agent_columns import AgentTables
from mesa.experimental.data_collection.state import StateRegistry
from mesa.experimental.mesa_signals import (
    HasEmitters,
    ModelSignals,
    Observable,
    emit,
)
from mesa.experimental.scenarios import Scenario
from mesa.mesa_logging import create_module_logger, method_logger
from mesa.time import (
    Event,
    EventGenerator,
    EventList,
    Priority,
    Schedule,
)
from mesa.utils import RNGLike, SeedLike, check_time, create_callable_reference

_mesa_logger = create_module_logger()


_TIME_ADVANCING_LOCK_MESSAGE = (
    "Events can't be scheduled or canceled, and the model can't be run, while "
    "TIME_ADVANCING is sent. A handler of TIME_ADVANCING may read and record the "
    "state and may stop the model, but may not change what happens before the "
    "new time."
)


_STATES_MESSAGE = (
    "Mesa uses model.states for the states that can be recorded. If your model "
    "keeps states of its own, use another name for them, such as agent_states."
)


class _ModelTime(Observable):
    """The time of a model, which can be read and observed but not assigned.

    Assigning it would move the clock without the events that are scheduled, so
    only the model itself sets it, while it runs.
    """

    def __set__(self, instance: Model, value: float) -> None:
        """Reject the assignment."""
        raise AttributeError(
            f"{self.public_name} of a model can't be set, it only moves when the "
            "model runs. If your model keeps its own time, use another name for it, "
            "such as hours. To start at another moment, such as a year, keep that in "
            "an attribute of your own."
        )


# TODO: We can add `= Scenario` default type when Python 3.13+ is required
class Model[A: Agent, S: Scenario](HasEmitters):
    """Base class for models in the Mesa ABM library.

    This class serves as a foundational structure for creating agent-based models.
    It includes the basic attributes and methods necessary for initializing and
    running a simulation model.

    Type Parameters:
        A: The agent type used in this model
        S: The scenario type used in this model

    Attributes:
        stopped: Whether the run has been ended with ``stop()``.
        time: the current simulation time. It only moves when the model runs, and can't
            be set.
        random: a seeded python.random number generator.
        rng: a seeded numpy.random.Generator
        scenario: the scenario instance containing model parameters
        agent_tables: the NumPy columns of agent classes that declare
            ``AgentColumn`` attributes (experimental);
            ``model.agent_tables[MoneyAgent]`` is the table of a class

    Signals:
        The model sends these signals, which can be observed with ``observe``.

        - ``("agents", ModelSignals.AGENT_ADDED)`` after an agent is registered.
        - ``("agents", ModelSignals.AGENT_REMOVED)`` after an agent is removed.
        - ``("model", ModelSignals.TIME_ADVANCING)`` when all events at the
          current time have run and time is about to move on. The message
          carries ``new_time``, the time the model moves to next, while
          ``model.time`` still has its current value, so a handler reads the
          state at the current time. The signal is not sent at the end of a
          run, since time doesn't move on then. A handler may read and record
          the state, and may call ``stop()``, which ends the run at the
          current time. It may not schedule or cancel events or run the
          model, since that would change what happens before ``new_time``.
          Doing so raises a ``RuntimeError``.
        - ``("time", ObservableSignals.CHANGED)`` when time has moved, before the
          event at the new time runs. Use it to react to the new time, and avoid
          scheduling or canceling events in a handler. An event scheduled at the
          current time runs after the one that is about to run, whatever its
          priority. At the end of a run, it waits until the model is run again.
        - ``("model", ModelSignals.RUN_ENDED)`` when ``stop()`` ends the run,
          sent after the event that stopped it has finished. Together with
          ``TIME_ADVANCING`` it gives the state at the last time of a run.
          ``run_for`` and ``run_until`` do not send it: a call that returns is
          a pause, and the run is over only once it has been stopped. The
          model can't run anymore at that point, so scheduling an event in a
          handler raises a ``RuntimeError``.

        A model that is running can't be run again from an event or from a
        handler of one of these signals. ``run_for`` and ``run_until`` then raise
        a ``RuntimeError``.

    Notes:
        Model.agents returns the AgentSet containing all agents registered with the model. Changing
        the content of the AgentSet directly can result in strange behavior. If you want change the
        composition of this AgentSet, ensure you operate on a copy.

    """

    # Signals the model sends with notify() rather than through @emit
    emitted_signals: ClassVar[dict[str, set[ModelSignals]]] = {
        "model": {ModelSignals.TIME_ADVANCING, ModelSignals.RUN_ENDED}
    }

    # fixme how can we declare that "agents" is observable?
    time = _ModelTime(fallback_value=0.0)

    def __init_subclass__(cls, **kwargs):
        """Refuse a model class with a time or states of its own.

        Its runs would never end, and its agents could not be created.
        """
        super().__init_subclass__(**kwargs)
        if cls.time is not Model.time:
            raise TypeError(
                f"{cls.__name__} can't define its own time, because Mesa uses it for "
                "the time of the model. Use another name, such as date or year."
            )
        if cls.states is not Model.states:
            raise TypeError(
                f"{cls.__name__} can't define its own states. {_STATES_MESSAGE}"
            )

    @property
    def scenario(self) -> S:
        """Return scenario instance."""
        return self._scenario

    @scenario.setter
    def scenario(self, scenario: S) -> None:
        """Set scenario instance."""
        self._scenario = scenario

    @method_logger(__name__)
    def __init__(
        self,
        *args: Any,
        rng: RNGLike | SeedLike | None = None,
        scenario: S | type[S] = Scenario,
        **kwargs: Any,
    ) -> None:
        """Create a new model.

        Overload this method with the actual code to initialize the model. Always start with super().__init__()
        to initialize the model object properly.

        Args:
            args: arguments to pass onto super
            rng: Seed for the random number generator. Accepts any value accepted by
                numpy.random.default_rng(). ``model.rng`` is a copy of that
                generator and ``model.random`` is seeded from its seed sequence,
                so models given the same generator or Scenario get identical
                streams, and the generator itself doesn't advance. If a Scenario instance is passed,
                rng must be None. If a Scenario class is passed, rng is used
                to instantiate it.
            scenario: A Scenario instance or subclass to use for this model. If a class
                is passed it is instantiated with rng. If an instance is passed, rng
                must not be set.
            kwargs: keyword arguments to pass onto super

        Notes:
            Pass either rng or a Scenario instance, not both. Passing rng alongside
            a Scenario class is valid — rng is forwarded to the class constructor.

        """
        if "seed" in kwargs:
            raise TypeError(
                "Model has no parameter 'seed' anymore. Use rng, for example "
                "super().__init__(rng=42)."
            )
        super().__init__(*args, **kwargs)
        self._stopped: bool = False
        self._stop_requested: bool = False
        self._run_active: bool = False
        # whether this is a copy, or comes from a pickle, and has not run yet
        self._restored: bool = False
        # number of events run so far, so a recorder can tell whether anything
        # happened between two recordings
        self._events_run: int = 0
        self._time: float = 0.0  # the value of time, set directly to send no signal
        self.agent_id_counter: int = 1
        # Set by close(); once closed the model cannot run again
        self._closed: bool = False

        # Event list for event-based execution
        self._event_list: EventList = EventList()
        # Strong references to active EventGenerators (prevent GC)
        self._event_generators: set[EventGenerator] = set()

        if isinstance(scenario, Scenario) and rng is not None:
            raise ValueError("Pass either rng or scenario, not both.")
        if not isinstance(scenario, Scenario):
            scenario = scenario(rng=rng)  # type: ignore[assignment]

        self.scenario = scenario
        # A copy, so running a model leaves the generator it was given untouched
        self.rng: np.random.Generator = copy.deepcopy(scenario.rng)
        self.random = random.Random(scenario._stdlib_seed)

        # Store user's step method and create the default step schedule.
        # Uses EventGenerator to schedule _do_step every 1.0 time units.
        self._user_step = self.step
        self._default_schedule: EventGenerator = EventGenerator(
            self,
            self._user_step,
            Schedule(interval=1.0, start=1.0),
            priority=Priority.HIGH,
        )._start()
        # Without this, `for _ in range(100): model.step()` would run without an error,
        # but time wouldn't move and no other events would run
        self.step = self._called_step

        # setup agent registration data structures
        self._agents_by_type: dict[
            type[A], _HardKeyAgentSet[A]
        ] = {}  # a dict with an agentset for each class of agents
        self._all_agents: _HardKeyAgentSet[A] = _HardKeyAgentSet(
            [], random=self.random
        )  # an agenset with all agents

        # Employ this callback if you need to be notified of agent_removal regardless of signal state.
        self._agent_removal_callbacks: list[Callable[[A], None]] = []

        # the NumPy columns of agent classes that declare AgentColumn attributes
        self._agent_tables = AgentTables()

        self._states = StateRegistry(self)

    def __getstate__(self):
        """Return the state for pickle and deepcopy.

        A copy made by an event or a signal handler is not itself running, so it
        can be run and stopped.
        """
        state = super().__getstate__()
        instance_state = state[0] if isinstance(state, tuple) else state
        instance_state["_run_active"] = False
        return state

    def __setstate__(self, state) -> None:
        """Restore the model in a copy, or from a pickle."""
        super().__setstate__(state)
        self._restored = True

    def _called_step(self) -> None:
        """Run the model's own step, or raise if it's called to advance the model.

        Raises:
            RuntimeError: If the model isn't running, or has been closed.
        """
        self._check_open()
        if not self._run_active:
            raise RuntimeError(
                "Calling model.step() doesn't advance the model anymore. Use "
                "model.run_for(1) instead. See: https://mesa.readthedocs.io/latest/"
                "migration_guide.html#calling-model-step-raises-an-error"
            )
        self._user_step()

    def _advance_time(self, until: float) -> None:
        """Advance time to the given point, processing events along the way.

        Logs an INFO message before and after the run, unless the run is refused.

        Args:
            until: The time to advance to

        Raises:
            ValueError: If until is not a finite number.
            RuntimeError: If the model has been stopped, or is already running.
        """
        check_time(until, "until")
        # Two runs would share one event list and one clock, so events could run
        # late, twice or not at all, and time could go backwards
        if self._run_active:
            raise RuntimeError(
                "The model is already running, so an event or a signal handler "
                "can't run it. To let something happen later, schedule an event."
            )
        if self._stopped:
            raise RuntimeError(
                "Cannot advance a stopped model. model.stop() ends the run for "
                "good; create a new model to run again."
            )
        if until < self.time:
            warnings.warn(
                f"end time {until} is earlier than current time {self.time}",
                RuntimeWarning,
                stacklevel=3,  # the line that calls run_for or run_until
            )
            return

        _mesa_logger.info(
            "t=%s running until t=%s",
            self.time,
            until,
            extra={"model_time": self.time},
        )

        if self._restored:
            # Not in __setstate__, because the generators may not be restored yet then
            self._restored = False
            for generator in list(self._event_generators):
                generator._continue_in_copy()

        event_list = self._event_list
        signal = ModelSignals.TIME_ADVANCING

        self._run_active = True
        try:
            while True:
                if self._stop_requested:
                    break
                try:
                    event = event_list.peek_ahead()[0]
                except IndexError:
                    event = None
                due = event is not None and event.time <= until
                target = event.time if due else until

                # self._time is where the Observable model.time keeps its value;
                # reading it directly keeps this loop cheap
                if target != self._time and self._has_subscribers("model", signal):
                    # Tell observers that time is about to move to target. All events
                    # at the current time have run and model.time still has its
                    # current value, so observers read the state at that time. The
                    # event list is locked meanwhile, so target stays correct.
                    event_list._lock_message = _TIME_ADVANCING_LOCK_MESSAGE
                    try:
                        self.notify("model", signal, new_time=target)
                    finally:
                        event_list._lock_message = None
                    if self._stop_requested:
                        break

                if not due:
                    break

                event_list.pop_event()
                self._set_time(event.time)
                if self._stop_requested:
                    break
                self._events_run += 1
                event.execute()
                # a stop ends the run after the event that asked for it, so
                # nothing still due at this time runs
                if self._stop_requested:
                    break

            # Still part of the run, as handlers of the time change are called
            if not self._stop_requested:
                self._set_time(until)
        finally:
            self._run_active = False
            # A requested stop is finished here whether the loop ran to its end,
            # broke out of it, or an exception is on its way out: an event that
            # asks for a stop and then raises would leave the model half stopped.
            if self._stop_requested:
                self._finish_stop()

        # Returning is a pause: only stop() ends the run, and logs that itself
        _mesa_logger.info(
            "t=%s returned from running until t=%s",
            self.time,
            until,
            extra={"model_time": self.time},
        )

    def _set_time(self, time: float) -> None:
        """Move the clock to the given time and signal the change."""
        # Recorders have copied the state at the current time by now, and nothing has
        # happened yet at the new time
        if self._states._scheduled_tables:
            self._states._move_time(time)
        # Model.time refuses assignment, so set it the way Observable does
        Observable.__set__(Model.time, self, float(time))

    @property
    def states(self) -> StateRegistry:
        """The states of the model that a recorder can record."""
        return self._states

    @states.setter
    def states(self, states: Any) -> None:
        raise AttributeError(_STATES_MESSAGE)

    @property
    def agents(self) -> _HardKeyAgentSet[A]:
        """Provides a _HardKeyAgentSet of all agents in the model, combining agents from all types.

        Returns:
            _HardKeyAgentSet: The agent set containing all agents with strong references.

        Warning:
            This returns the actual internal _HardKeyAgentSet used by Mesa for agent registration
            and tracking. It uses strong references to prevent premature garbage collection and reduce performance overhead
            caused by weak reference management.

            **Do not modify this AgentSet directly** (e.g., by adding or removing agents manually).
            Direct modifications can break the model's agent tracking system and cause unexpected
            behavior. Instead:

            - Use ``Agent()`` to create new agents (automatically registers them)
            - Use ``agent.remove()`` to remove agents (automatically deregisters them)
            - For read-only operations or transformations, work on a copy: ``model.agents.copy()``

        Notes:
            This is Mesa's core agent registration system. All agents created via ``Agent.__init__``
            are automatically registered here.
        """
        return self._all_agents

    @agents.setter
    def agents(self, agents: Any) -> None:
        raise AttributeError(
            "You are trying to set model.agents. In Mesa 3.0 and higher, this attribute is "
            "used by Mesa itself, so you cannot use it directly anymore."
            "Please adjust your code to use a different attribute name for custom agent storage."
        )

    @property
    def agent_tables(self) -> AgentTables:
        """The NumPy columns of agent classes that declare ``AgentColumn`` attributes.

        ``model.agent_tables[MoneyAgent]`` is the table of the agents of a class
        and of its subclasses, to read and write a column for all of them at
        once. Experimental.
        """
        return self._agent_tables

    @agent_tables.setter
    def agent_tables(self, tables: Any) -> None:
        raise AttributeError(
            "You are trying to set model.agent_tables. This attribute is used by "
            "Mesa itself for agents that declare AgentColumn attributes. Please "
            "use a different attribute name."
        )

    @property
    def agent_types(self) -> list[type]:
        """Return a list of all unique agent types registered with the model."""
        return list(self._agents_by_type.keys())

    @property
    def agents_by_type(self) -> dict[type[A], _HardKeyAgentSet[A]]:
        """A dictionary where keys are agent types and values are the corresponding _HardKeyAgentSets.

        Returns:
            dict[type[A], _HardKeyAgentSet[A]]: Dictionary mapping agent types to their AgentSets.

        Warning:
            Each AgentSet in this dictionary is a _HardKeyAgentSet with strong references,
            forming part of Mesa's core agent registration system.

            **Do not modify these AgentSets directly**. Direct modifications can break agent
            tracking and cause unexpected behavior. Instead:

            - Use ``Agent()`` to create new agents (automatically registers them)
            - Use ``agent.remove()`` to remove agents (automatically deregisters them)
            - For read-only operations, work on copies: ``model.agents_by_type[AgentType].copy()``

        Notes:
            This is part of Mesa's core agent registration system. All agents are automatically
            registered in the appropriate type-specific AgentSet when created via ``Agent.__init__``.
        """
        return self._agents_by_type

    def _register_agent_removal_callback(self, callback: Callable[[A], None]) -> None:
        """Register a callback to run whenever an agent is deregistered.

        Callbacks are invoked eagerly by ``deregister_agent``, independently of
        the suppressible ``AGENT_REMOVED`` signal. Registering the same callback
        twice has no effect.
        """
        if callback not in self._agent_removal_callbacks:
            self._agent_removal_callbacks.append(callback)

    @emit("agents", ModelSignals.AGENT_ADDED)
    def register_agent(self, agent: A):
        """Register the agent with the model.

        Args:
            agent: The agent to register.

        Notes:
            This method is called automatically by ``Agent.__init__``, so there
            is no need to use this if you are subclassing Agent and calling its
            super in the ``__init__`` method.
        """
        # Set the id before storing the agent: an agent may hash by unique_id
        agent.unique_id = self.agent_id_counter
        self.agent_id_counter += 1
        self._all_agents.add(agent)

        # because AgentSet requires model, we cannot use defaultdict
        # tricks with a function won't work because model then cannot be pickled
        try:
            self._agents_by_type[type(agent)].add(agent)
        except KeyError:
            self._agents_by_type[type(agent)] = _HardKeyAgentSet(
                [agent],
                random=self.random,
            )

        if _mesa_logger.isEnabledFor(logging.DEBUG):
            _mesa_logger.debug(
                "t=%s registered %s with agent_id %s",
                self.time,
                type(agent).__name__,
                agent.unique_id,
                extra={"model_time": self.time},
            )

    @emit("agents", ModelSignals.AGENT_REMOVED)
    def deregister_agent(self, agent: A):
        """Deregister the agent with the model.

        Args:
            agent: The agent to deregister.

        Notes:
            This method is called automatically by ``Agent.remove``

        """
        self._agents_by_type[type(agent)].remove(agent)
        self._all_agents.remove(agent)

        if _mesa_logger.isEnabledFor(logging.DEBUG):
            _mesa_logger.debug(
                "t=%s deregistered agent with agent_id %s",
                self.time,
                agent.unique_id,
                extra={"model_time": self.time},
            )

        # Run cleanup callbacks even when the AGENT_REMOVED signal is suppressed
        # or batched. Iterate a snapshot so registration during a callback does not affect this pass.
        if self._agent_removal_callbacks:
            for callback in tuple(self._agent_removal_callbacks):
                callback(agent)

    def step(self) -> None:
        """A single step. Fill in here."""

    def stop(self) -> None:
        """End the run for good and leave the model readable.

        After a stop, ``run_for`` and ``run_until`` raise, so the
        state and the recorded data stay as the run left them. Scheduling an
        event or starting an action raises as well, since it would never run. A
        run that is active when ``stop()`` is called returns after the current
        event, and ``RUN_ENDED`` is sent then, so the recorded state is the one
        the run ended in. Until then the current event can still schedule events,
        but they never run. If that event raises an exception, the run still ends
        and ``RUN_ENDED`` is sent, so the last recorded state can be that of an
        event that did not finish. Calling ``stop()`` again does nothing.
        """
        if self._stopped:
            return
        if self._run_active:
            self._stop_requested = True
        else:
            self._finish_stop()

    @property
    def stopped(self) -> bool:
        """Whether ``stop()`` has ended the run."""
        return self._stopped

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has released the model."""
        return self._closed

    # TODO: remove in Mesa 4.1. Only here because assigning to a removed attribute
    # gives no error by itself.
    @property
    def running(self) -> bool:
        """Removed in Mesa 4.0, use ``stop()`` and ``stopped`` instead."""
        raise AttributeError(
            "model.running was removed in Mesa 4.0. Check model.stopped instead."
        )

    @running.setter
    def running(self, value: bool) -> None:
        # True was set by many Mesa 3 models and never ended a run, so ignore it
        if not value:
            raise AttributeError(
                "model.running was removed in Mesa 4.0, so setting it to False "
                "doesn't end the run. Call model.stop() instead."
            )

    def _finish_stop(self) -> None:
        """Mark the model stopped and tell its observers the run is over."""
        self._stop_requested = False
        self._stopped = True
        _mesa_logger.info(
            "t=%s stop() ended the run", self.time, extra={"model_time": self.time}
        )
        self.notify("model", ModelSignals.RUN_ENDED)

    def _check_not_stopped(self) -> None:
        """Raise if the model is stopped, so anything scheduled now would never run."""
        if self._stopped:
            raise RuntimeError(
                "Cannot schedule events or start actions on a stopped model. "
                "model.stop() ends the run for good; create a new model to run again."
            )

    def remove_all_agents(self):
        """Remove all agents from the model.

        Notes:
            This method calls agent.remove for all agents in the model. If you need to remove agents from
            e.g., a SingleGrid, you can either explicitly implement your own agent.remove method or clean this up
            near where you are calling this method.

            States stay open, so a model can replace its whole population and keep
            recording. Use ``model.states.close()`` to close them.

        Raises:
            RuntimeError: If called by a handler of TIME_ADVANCING.

        """
        # Removing an agent can cancel events, so refuse this before any agent is
        # removed rather than halfway
        self._event_list._check_unlocked()
        # we need to wrap keys in a list to avoid a RunTimeError: dictionary changed size during iteration
        for agent in list(self._all_agents):
            agent.remove()

    def _check_open(self, action: str = "advance") -> None:
        """Raise if the model has been closed.

        Args:
            action: What the caller was about to do, used in the message.

        """
        if self._closed:
            raise RuntimeError(
                f"Cannot {action} a closed model. close() cancels its events "
                "and removes its agents; the recorded data stays readable. "
                "Build a new model instead."
            )

    def close(self) -> None:
        """End the run if it hasn't ended, then release the events and agents.

        Ends the run first, the way ``stop()`` does, so the observers of
        ``RUN_ENDED`` still see the final state with all its agents and a
        recorder stores the state the model was closed in. A closed model is
        therefore always a stopped one.

        Then it removes the agents, cancels every event generator and drops the
        pending events, so nothing is left to run. The agents go first, because
        removing one can make another schedule an event, and those events are
        dropped with the rest. A closed model cannot be advanced or given new
        events. Calling it a second time does nothing.

        Datasets stay open. A recorder subscribes to the model itself and keeps
        writing into its datasets, so closing them here would make the recorded
        data unreadable and raise from inside a later run instead of at the
        call. Once the model knows its recorders, close() can close them first
        and then the datasets.

        Raises:
            RuntimeError: If the model is advancing time, so closing it would
                pull the events and agents out from under the run.

        """
        if self._run_active:
            raise RuntimeError(
                "Cannot close a model while it is running. The run is still "
                "using its events and agents; let it return, then close the "
                "model."
            )
        if self._closed:
            return

        self.stop()
        self.remove_all_agents()
        for generator in list(self._event_generators):
            generator.cancel()
        self._event_generators.clear()
        self._event_list.clear()
        self._closed = True

    ### Event scheduling and time progression methods ###
    def schedule_event(
        self,
        function: Callable,
        *,
        at: float | None = None,
        after: float | None = None,
        priority: Priority = Priority.DEFAULT,
        function_args: list[Any] | None = None,
        function_kwargs: dict[str, Any] | None = None,
    ) -> Event:
        """Schedule a one-off event.

        Args:
            function: The callable to execute
            at: Absolute time to execute (mutually exclusive with after)
            after: Relative time from now to execute (mutually exclusive with at)
            priority: Priority level for the event
            function_args: Positional arguments for the callable
            function_kwargs: Keyword arguments for the callable

        The event holds the arguments, but only a weak reference to the callable,
        so an event of a removed agent still does nothing.

        Returns:
            The scheduled Event (can be used to cancel)

        Raises:
            ValueError: If both or neither of at/after are specified, if the scheduled
                time is in the past or not finite, or if function is not alive at Event creation.
            RuntimeError: If the model has been closed or stopped.
        """
        self._check_open("schedule an event on")
        self._check_not_stopped()
        if (at is None) == (after is None):
            raise ValueError("Specify exactly one of 'at' or 'after'")

        now = self.time
        time = at if at is not None else now + after

        # Enforce monotonic time progression
        if time < now:
            raise ValueError(
                f"Cannot schedule event in the past. "
                f"Scheduled time is {time}, but current time is {now}"
            )

        event = Event(
            time,
            function,
            priority=priority,
            function_args=function_args,
            function_kwargs=function_kwargs,
        )
        # The event only holds a weak reference. Without this argument, a function
        # that nothing else keeps alive, such as an inline partial, is gone.
        del function
        if event.fn() is None:
            raise ValueError("function must be alive at Event creation.")
        self._event_list.add_event(event)
        return event

    def schedule_recurring(
        self,
        function: Callable,
        schedule: Schedule,
        priority: Priority = Priority.DEFAULT,
        *,
        function_args: list[Any] | None = None,
        function_kwargs: dict[str, Any] | None = None,
    ) -> EventGenerator:
        """Schedule a recurring event based on a Schedule.

        Args:
            function: The callable to execute repeatedly
            schedule: The Schedule defining when events occur
            priority: Priority level for generated events
            function_args: Positional arguments passed to every call
            function_kwargs: Keyword arguments passed to every call

        Returns:
            The EventGenerator, which can be paused, resumed or canceled.

        Raises:
            ValueError: If the schedule start time is in the past, or if nothing
                else keeps the function alive (e.g., an inline functools.partial).
            RuntimeError: If the model has been closed or stopped.
        """
        self._check_open("schedule a recurring event on")
        self._check_not_stopped()

        callback_ref = create_callable_reference(function)
        function = None
        function = callback_ref()
        if function is None:
            raise ValueError("function must be alive at Event creation.")

        generator = EventGenerator(
            self,
            function,
            schedule,
            priority,
            function_args=function_args,
            function_kwargs=function_kwargs,
        )
        return generator._start()

    def run_for(self, duration: float | int) -> None:
        """Run the model for the specified duration.

        Returning is a pause, not the end of the run: only ``stop()`` ends it.

        If an event or a signal handler raises an exception, create a new model
        instead of running this one again. The exception can leave the model
        halfway through a change, and Mesa can't undo that.

        Args:
            duration: Time units to advance

        Raises:
            ValueError: If duration or resulting target time is not finite.
            RuntimeError: If the model has been stopped or closed, or is already
                running.
        """
        self._check_open()
        self._advance_time(self.time + duration)

    def run_until(self, end_time: float | int) -> None:
        """Run the model until the specified time.

        Returning is a pause, not the end of the run: only ``stop()`` ends it.

        If an event or a signal handler raises an exception, create a new model
        instead of running this one again. The exception can leave the model
        halfway through a change, and Mesa can't undo that.

        Args:
            end_time: Absolute time to run until

        Raises:
            ValueError: If end_time is not finite.
            RuntimeError: If the model has been stopped or closed, or is already
                running.

        If model.time is larger than end_time, the method warns and returns directly.

        """
        self._check_open()
        self._advance_time(end_time)
