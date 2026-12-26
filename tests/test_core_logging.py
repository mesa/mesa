"""What the core logs, at which level, and that nothing is built while logging is off."""

import logging
from functools import partial
from unittest import mock

import pytest

from mesa import Agent, Model
from mesa.experimental.actions import Action, HasActions
from mesa.time import events
from mesa.time.events import Schedule

LOGGER = "MESA"


class Walker(Agent):
    """An agent with one method to schedule."""

    def walk(self, distance=1):
        """Do nothing; only the call matters."""


class Clock(Model):
    """A model whose step counts how often it ran."""

    def __init__(self):
        """Start with zero ticks."""
        super().__init__(rng=1)
        self.ticks = 0

    def step(self):
        """Count one tick."""
        self.ticks += 1


class Captured(logging.Handler):
    """Keep every record that reaches the MESA logger."""

    def __init__(self):
        """Start with no records."""
        super().__init__()
        self.records = []

    def emit(self, record):
        """Keep the record."""
        self.records.append(record)


def messages(captured, level=logging.DEBUG):
    """The formatted messages logged at one level."""
    return [r.getMessage() for r in captured.records if r.levelno == level]


def _capture(level):
    """Attach a handler to the MESA logger itself.

    caplog listens on the root logger, so it misses MESA records once something has
    called log_to_stderr(), which turns propagation off (#3935). pytest 9.1+ also
    attaches to loggers that are already non-propagating when a test starts, but not
    to one that becomes so during the test.
    """
    logger = logging.getLogger(LOGGER)
    handler = Captured()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(level)
    return logger, handler, old_level


@pytest.fixture
def debug():
    """Capture everything the MESA loggers emit at DEBUG and above."""
    logger, handler, old_level = _capture(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(old_level)


@pytest.fixture
def info():
    """Capture what the MESA loggers emit at INFO and above."""
    logger, handler, old_level = _capture(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(old_level)


def test_executed_events_name_the_function_its_agent_and_the_time(debug):
    """An executed event names its function, its agent and the model time."""
    model = Model(rng=1)
    walker = Walker(model)
    model.schedule_event(walker.walk, at=2)
    walker.walk_far = partial(walker.walk, 3)  # kept on the agent, so it stays alive
    model.schedule_event(walker.walk_far, at=3)
    model.run_until(4)
    executed = [m for m in messages(debug) if "executing Walker" in m]
    assert executed == [
        f"t=2 executing Walker.walk (Walker, agent_id = {walker.unique_id})",
        f"t=3 executing Walker.walk (Walker, agent_id = {walker.unique_id})",
    ]
    times = [
        r.model_time for r in debug.records if "executing Walker" in r.getMessage()
    ]
    assert times == [2, 3]


class Sheep(HasActions, Agent):
    """An agent that can start actions."""


class Graze(Action):
    """An action that also schedules a method of its own."""

    def on_start(self):
        """Look around while grazing."""
        self.model.schedule_event(self.look_around, after=1)

    def look_around(self):
        """Do nothing; only the call matters."""


def test_an_event_of_an_action_names_the_action_and_its_agent(debug):
    """Actions that end at the same time can be told apart in the log."""
    model = Model(rng=1)
    first, second = Sheep(model), Sheep(model)
    first.start_action(Graze(first, duration=3))
    second.start_action(Action(second, duration=3, name="move to food"))
    model.run_until(3)
    assert [m for m in messages(debug) if " of agent " in m] == [
        f"t=1.0 executing Graze.look_around (Graze of agent {first.unique_id})",
        f"t=3.0 executing Action._do_complete (Graze of agent {first.unique_id})",
        f"t=3.0 executing Action._do_complete (move to food of agent {second.unique_id})",
    ]


def test_a_step_names_the_model_step_not_the_generator(debug):
    """The step event names the model's step, not the generator that runs it."""
    model = Clock()
    model.run_until(2)
    executed = [m for m in messages(debug) if "executing" in m]
    assert executed == ["t=1.0 executing Clock.step", "t=2.0 executing Clock.step"]
    assert model.ticks == 2


def test_a_run_logs_one_info_line_at_its_start_and_one_at_its_end(debug):
    """run_until and run_for each log one INFO line before and one after."""
    model = Clock()
    model.run_until(3)
    model.run_for(2)
    assert messages(debug, logging.INFO) == [
        "t=0.0 running until t=3",
        "t=3.0 returned from running until t=3",
        "t=3.0 running until t=5.0",
        "t=5.0 returned from running until t=5.0",
    ]


def test_stop_during_a_run_is_logged_once_before_the_run_returns(debug):
    """The run ends after the event that called stop(), at the time of that event."""
    model = Clock()
    model.schedule_event(model.stop, at=2.5)
    model.run_until(5)
    model.stop()
    assert messages(debug, logging.INFO) == [
        "t=0.0 running until t=5",
        "t=2.5 stop() ended the run",
        "t=2.5 returned from running until t=5",
    ]
    assert [r.model_time for r in debug.records if r.levelno == logging.INFO] == [
        0.0,
        2.5,
        2.5,
    ]


def test_stop_between_runs_is_logged(debug):
    """stop() logs that it ended the run, also when no run is active."""
    model = Clock()
    model.run_until(1)
    model.stop()
    assert messages(debug, logging.INFO)[-1] == "t=1.0 stop() ended the run"


def test_a_refused_run_logs_nothing(info):
    """A run that doesn't start is not logged as if it did."""
    model = Clock()
    model.run_until(2)
    info.records.clear()
    with pytest.warns(RuntimeWarning, match="earlier than current time"):
        model.run_until(1)
    assert info.records == []

    model.stop()
    info.records.clear()
    with pytest.raises(RuntimeError, match="stopped model"):
        model.run_until(5)
    with pytest.raises(RuntimeError, match="stopped model"):
        model.run_for(1)
    assert info.records == []


def test_stepping_by_hand_logs_nothing_at_info(info):
    """Calling step() in a loop stays silent at INFO."""
    model = Clock()
    for _ in range(5):
        model.step()
    assert model.ticks == 5
    assert info.records == []


def test_an_event_of_a_removed_agent_is_logged_as_dropped(debug):
    """An event whose agent was removed is dropped, and the log says so."""
    model = Model(rng=1)
    walker = Walker(model)
    model.schedule_event(walker.walk, at=1)
    walker.remove()  # still referenced here, so its method is alive
    model.run_until(2)
    dropped = [m for m in messages(debug) if "dropped" in m]
    assert dropped == [f"t=1 dropped Walker.walk ({walker}): its agent was removed"]


class Located(Walker):
    """An agent that shows its cell, which it no longer has once it is removed."""

    cell = None

    def __str__(self):
        """Return the coordinate of the cell."""
        return f"at {self.cell.coordinate}"


def test_a_str_that_fails_does_not_stop_the_run(debug):
    """The log names the class of the agent instead."""
    model = Model(rng=1)
    located = Located(model)
    model.schedule_event(located.walk, at=1)
    located.remove()
    model.run_until(2)
    assert model.time == 2
    dropped = [m for m in messages(debug) if "dropped" in m]
    assert dropped == ["t=1 dropped Walker.walk (Located): its agent was removed"]


def test_an_event_of_a_collected_agent_is_logged_as_dropped(debug):
    """An event whose agent was collected is dropped, and the log says so."""
    model = Model(rng=1)
    walker = Walker(model)
    event = model.schedule_event(walker.walk, at=1)
    walker.remove()
    del walker  # nothing holds the agent now, so its method is collected
    model.run_until(2)
    dropped = [m for m in messages(debug) if "dropped" in m]
    assert dropped == [f"t=1 dropped event {event.unique_id}: its agent is gone"]


class Counter(Agent):
    """An agent that counts the calls of its scheduled method."""

    def __init__(self, model):
        """Start with zero calls."""
        super().__init__(model)
        self.calls = 0

    def count(self):
        """Count one call."""
        self.calls += 1


def test_a_generator_of_a_removed_agent_is_logged_as_dropped(debug):
    """A recurring call skipped because its agent was removed is logged as dropped."""
    model = Model(rng=1)
    counter = Counter(model)
    generator = model.schedule_recurring(counter.count, Schedule(interval=1, start=1))
    model.run_until(1)
    counter.remove()
    model.run_until(3)
    assert counter.calls == generator.execution_count == 1
    name = f"Counter.count ({counter})"
    assert [m for m in messages(debug) if "Counter.count" in m] == [
        f"t=1.0 executing {name}",
        f"t=2.0 dropped {name}: its agent was removed",
    ]


def test_a_generator_of_a_collected_agent_is_logged_as_dropped(debug):
    """The same for an agent that was collected, and the name of its method with it."""
    model = Model(rng=1)
    walker = Walker(model)
    model.schedule_recurring(walker.walk, Schedule(interval=1, start=1))
    walker.remove()
    del walker  # nothing holds the agent now, so its method is collected
    model.run_until(3)
    assert [m for m in messages(debug) if "dropped" in m] == [
        "t=1.0 dropped a collected callable: its agent is gone"
    ]


def test_one_record_per_executed_event(debug):
    """There is exactly one record per executed event."""
    model = Model(rng=1)
    walkers = [Walker(model) for _ in range(5)]
    for i, w in enumerate(walkers):
        model.schedule_event(w.walk, at=i + 1)
    model.schedule_event(walkers[0].walk, at=10).cancel()
    model.run_until(20)
    assert sum("executing Walker" in m for m in messages(debug)) == 5


def test_nothing_is_described_while_debug_is_off(info):
    """With DEBUG off, no message is built anywhere in a run."""
    with mock.patch.object(events, "_describe", side_effect=AssertionError):
        model = Clock()
        walker = Walker(model)
        model.schedule_event(walker.walk, at=1)
        model.schedule_event(walker.walk, at=2).cancel()
        generator = model.schedule_recurring(walker.walk, Schedule(interval=1))
        generator.pause()
        generator.resume()
        removed = Walker(model)  # kept alive here, the one below is collected
        for agent in (removed, Walker(model)):
            model.schedule_event(agent.walk, at=1)
            agent.remove()
        del agent
        model.run_until(3)
    assert model.ticks == 3


def test_records_point_at_the_code_that_logged_them(debug):
    """Each record names the real call site, not the logging helper."""
    model = Clock()
    model.run_until(1)
    walker = Walker(model)
    model.schedule_event(walker.walk, at=2)
    model.run_until(2)
    executing = [r for r in debug.records if "executing" in r.getMessage()]
    # the step is logged by its generator, the walk by its event
    assert [(r.getMessage(), r.funcName) for r in executing] == [
        ("t=1.0 executing Clock.step", "_execute_and_reschedule"),
        ("t=2.0 executing Clock.step", "_execute_and_reschedule"),
        (f"t=2 executing Walker.walk ({walker})", "execute"),
    ]
    assert {r.filename for r in executing} == {"events.py"}
