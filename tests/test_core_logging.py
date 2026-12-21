"""What the core logs, at which level, and that nothing is built while logging is off."""

import logging
from functools import partial
from unittest import mock

import pytest

from mesa import Agent, Model
from mesa.mesa_logging import log_to_stderr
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
        f"t=2 executing Walker.walk of agent {walker.unique_id}",
        f"t=3 executing Walker.walk of agent {walker.unique_id}",
    ]
    times = [
        r.model_time for r in debug.records if "executing Walker" in r.getMessage()
    ]
    assert times == [2, 3]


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
    assert dropped == [
        f"t=1 dropped Walker.walk of agent {walker.unique_id}: its agent was removed"
    ]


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


def test_cancel_is_logged_at_the_time_it_happens(debug):
    """Cancelling logs the event once, at the current time, with the time it was for."""
    model = Model(rng=1)
    walker = Walker(model)
    event = model.schedule_event(walker.walk, at=10)
    model.run_until(2)
    event.cancel()
    event.cancel()  # a second cancel does nothing and logs nothing
    records = [r for r in debug.records if "canceled" in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        f"t=2.0 canceled Walker.walk of agent {walker.unique_id} scheduled for t=10"
    ]
    assert [r.model_time for r in records] == [2.0]


class Counter(Agent):
    """An agent that counts the calls of its scheduled method."""

    def __init__(self, model):
        """Start with zero calls."""
        super().__init__(model)
        self.calls = 0

    def count(self):
        """Count one call."""
        self.calls += 1


def test_a_generator_of_a_removed_agent_logs_no_execution(debug):
    """A recurring call skipped because its agent is gone is logged as dropped."""
    model = Model(rng=1)
    counter = Counter(model)
    generator = model.schedule_recurring(counter.count, Schedule(interval=1, start=3))
    counter.remove()
    model.run_until(3)
    assert counter.calls == 0
    assert generator.execution_count == 0
    lines = [m for m in messages(debug) if "Counter.count" in m]
    name = f"Counter.count of agent {counter.unique_id}"
    assert lines == [
        f"t=0.0 generator of {name} is ACTIVE",
        f"t=3.0 dropped {name}: its agent was removed",
        f"t=3.0 generator of {name} is CANCELED",
    ]


def walk_anywhere():
    """A plain function, which belongs to no model."""


def test_cancel_of_a_plain_function_has_no_model_time(debug):
    """With no model to ask, the cancel says so instead of borrowing another time."""
    model = Model(rng=1)
    model.run_until(2)
    model.schedule_event(walk_anywhere, at=10).cancel()
    records = [r for r in debug.records if "canceled" in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        "t=None canceled walk_anywhere scheduled for t=10"
    ]
    assert [r.model_time for r in records] == [None]


def test_agent_registration_is_logged_with_the_model_time(debug):
    """Adding and removing an agent both log the time it happened."""
    model = Model(rng=1)
    model.run_until(3)
    walker = Walker(model)
    walker.remove()
    records = [r for r in debug.records if "registered" in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        f"t=3.0 registered Walker with agent_id {walker.unique_id}",
        f"t=3.0 deregistered agent with agent_id {walker.unique_id}",
    ]
    assert [r.model_time for r in records] == [3.0, 3.0]


def test_generator_state_changes_are_logged(debug):
    """Every state change of a generator is logged."""
    model = Model(rng=1)
    walker = Walker(model)
    generator = model.schedule_recurring(walker.walk, Schedule(interval=1, start=1))
    model.run_until(1)
    generator.pause()
    generator.resume()
    generator.cancel()
    states = [m for m in messages(debug) if "generator of Walker" in m]
    name = f"Walker.walk of agent {walker.unique_id}"
    assert states == [
        f"t=0.0 generator of {name} is ACTIVE",
        f"t=1.0 generator of {name} is PAUSED",
        f"t=1.0 generator of {name} is ACTIVE",
        f"t=1.0 generator of {name} is CANCELED",
    ]


def test_a_generator_that_runs_out_is_logged_as_finished(debug):
    """A generator that uses up its count is logged as FINISHED."""
    model = Model(rng=1)
    walker = Walker(model)
    model.schedule_recurring(walker.walk, Schedule(interval=1, start=1, count=2))
    model.run_until(5)
    assert (
        f"t=2.0 generator of Walker.walk of agent {walker.unique_id} is FINISHED"
        in messages(debug)
    )


def test_one_record_per_executed_event(debug):
    """There is exactly one record per executed event."""
    model = Model(rng=1)
    walkers = [Walker(model) for _ in range(5)]
    for i, w in enumerate(walkers):
        model.schedule_event(w.walk, at=i + 1)
    model.schedule_event(walkers[0].walk, at=10).cancel()
    model.run_until(20)
    assert sum("executing Walker" in m for m in messages(debug)) == 5


def test_nothing_is_described_while_debug_is_off():
    """With DEBUG off, no message is built anywhere in a run."""
    assert not logging.getLogger(LOGGER).isEnabledFor(logging.DEBUG)
    with mock.patch.object(events, "_describe", side_effect=AssertionError):
        model = Clock()
        walker = Walker(model)
        model.schedule_event(walker.walk, at=1)
        model.schedule_event(walker.walk, at=2).cancel()
        generator = model.schedule_recurring(walker.walk, Schedule(interval=1))
        generator.pause()
        generator.resume()
        model.run_until(3)
    assert model.ticks == 3


def test_messages_still_arrive_after_log_to_stderr(debug):
    """log_to_stderr() turns propagation off; a handler on MESA still gets records."""
    logger = logging.getLogger(LOGGER)
    handlers, propagate = list(logger.handlers), logger.propagate
    try:
        log_to_stderr(logging.DEBUG)
        assert logger.propagate is False
        model = Clock()
        model.run_until(1)
        assert "t=1.0 executing Clock.step" in messages(debug)
    finally:
        logger.handlers[:] = handlers
        logger.propagate = propagate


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
        (f"t=2 executing Walker.walk of agent {walker.unique_id}", "execute"),
    ]
    assert {r.filename for r in executing} == {"events.py"}
