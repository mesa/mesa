"""Tests for model.py."""

from functools import partial

import numpy as np
import pytest

from mesa.agent import Agent, AgentSet
from mesa.experimental.mesa_signals import ObservableSignals
from mesa.model import Model
from mesa.time import EventGenerator, EventGeneratorState, Schedule


def test_model_set_up():
    """Test Model initialization."""
    model = Model()
    assert model.running is True
    assert model.time == 0.0

    model.step()
    assert model.time == 1.0


def test_model_time_increment():
    """Test that time increments correctly with steps."""
    model = Model()

    for i in range(5):
        model.step()
        assert model.time == float(i + 1)


def test_running():
    """Test Model is running."""

    class TestModel(Model):
        def step(self):
            """Stop at step 10."""
            if self.time == 10:
                self.running = False

    model = TestModel()
    model.run_model()
    assert model.time == 10.0


def test_step_continues_after_exception():
    """An exception in step() reaches the caller, and later steps still run."""

    class FailOnce(Model):
        def __init__(self):
            super().__init__()
            self.steps_run = 0

        def step(self):
            self.steps_run += 1
            if self.steps_run == 2:
                raise RuntimeError("boom")

    model = FailOnce()
    model.step()
    with pytest.raises(RuntimeError, match="boom"):
        model.step()
    for _ in range(3):
        model.step()

    assert model.steps_run == 5
    assert model.time == 5.0


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_events_survive_time_observer_exception(error_type):
    """Recovery keeps pending events in order without repeating notifications."""
    model = Model(rng=42)
    calls, notifications = [], []
    callbacks = [partial(calls.append, label) for label in "ABC"]
    events = [model.schedule_event(callback, at=0.5) for callback in callbacks]
    error = error_type("observer failed")

    def observer(message):
        notifications.append(model.time)
        if model.time == 0.5:
            raise error

    model.observe("time", ObservableSignals.CHANGED, observer)
    with pytest.raises(error_type, match="observer failed") as exc:
        model.run_until(1)
    assert exc.value is error
    assert model.time == 0.5
    assert not calls
    assert events[0] in model._event_list

    model.run_until(1)
    assert calls == ["A", "B", "C"]
    assert notifications == [0.5, 1.0]


def test_recurring_event_survives_time_observer_exception():
    """A pending generator keeps its execution budget and finishes on recovery."""
    model = Model(rng=42)
    calls = []

    def callback():
        calls.append(model.time)

    def observer(message):
        if model.time == 0.5:
            raise RuntimeError("observer failed")

    generator = model.schedule_recurring(callback, Schedule(interval=0.5, count=2))
    model.observe("time", ObservableSignals.CHANGED, observer)
    with pytest.raises(RuntimeError, match="observer failed"):
        model.run_until(1)
    assert generator.state is EventGeneratorState.ACTIVE
    assert generator.execution_count == 0
    assert generator.next_scheduled_time == 0.5

    model.run_until(1)
    assert calls == [0.5, 1.0]
    assert generator.state is EventGeneratorState.FINISHED
    assert generator.execution_count == 2
    assert generator.next_scheduled_time is None


def test_one_off_callback_exception_does_not_reschedule():
    """A failing callback is consumed, unlike a failing time notification."""
    model = Model(rng=42)
    calls = []

    def callback():
        calls.append(model.time)
        raise RuntimeError("callback failed")

    event = model.schedule_event(callback, at=0.5)
    with pytest.raises(RuntimeError, match="callback failed"):
        model.run_until(1)
    assert event not in model._event_list
    model.run_until(1)
    assert calls == [0.5]


def test_step_survives_time_observer_exception():
    """A time observer failure does not silently end the default step schedule."""

    class Counter(Model):
        def __init__(self):
            super().__init__(rng=42)
            self.calls = []

        def step(self):
            self.calls.append(self.time)

    model = Counter()

    def observer(message):
        if model.time == 1:
            raise RuntimeError("observer failed")

    model.observe("time", ObservableSignals.CHANGED, observer)
    with pytest.raises(RuntimeError, match="observer failed"):
        model.run_until(2)
    model.run_until(2)
    assert model.calls == [1.0, 2.0]


@pytest.mark.parametrize(
    ("stop", "state"),
    [
        (EventGenerator.cancel, EventGeneratorState.CANCELED),
        (EventGenerator.pause, EventGeneratorState.PAUSED),
    ],
)
def test_stopped_generator_preserves_time_observer_exception(stop, state):
    """Canceled work stays canceled and does not mask the observer's exception."""
    model = Model(rng=42)
    calls = []
    callback = partial(calls.append, "called")
    generator = model.schedule_recurring(callback, Schedule(interval=0.5))
    error = RuntimeError("observer failed")

    def observer(message):
        if model.time == 0.5:
            stop(generator)
            raise error

    model.observe("time", ObservableSignals.CHANGED, observer)
    with pytest.raises(RuntimeError, match="observer failed") as exc:
        model.run_until(1)
    assert exc.value is error
    model.run_until(1)
    assert not calls
    assert generator.state is state
    assert generator.execution_count == 0
    assert generator.next_scheduled_time is None


def test_rng(rng=23):
    """Test initialization of model with specific seed."""
    model = Model(rng=rng)
    assert model.scenario.seed_sequence.entropy == rng
    model2 = Model(rng=rng + 1)
    assert model2.scenario.seed_sequence.entropy == rng + 1
    assert model.scenario.seed_sequence.entropy == rng

    assert Model(rng=42).random.random() == Model(rng=42).random.random()
    assert np.all(
        Model(rng=42).rng.random(
            10,
        )
        == Model(rng=42).rng.random(
            10,
        )
    )


def test_agent_types():
    """Test Model.agent_types property."""

    class TestAgent(Agent):
        pass

    model = Model()
    test_agent = TestAgent(model)
    assert test_agent in model.agents
    assert type(test_agent) in model.agent_types


def test_agents_by_type():
    """Test getting agents by type from Model."""

    class Wolf(Agent):
        pass

    class Sheep(Agent):
        pass

    model = Model()
    wolf = Wolf(model)
    sheep = Sheep(model)

    assert model.agents_by_type[Wolf] == AgentSet([wolf], random=model.random)
    assert model.agents_by_type[Sheep] == AgentSet([sheep], random=model.random)
    assert len(model.agents_by_type) == 2


def test_agent_remove():
    """Test removing all agents from the model."""

    class TestAgent(Agent):
        pass

    model = Model()
    for _ in range(100):
        TestAgent(model)
    assert len(model.agents) == 100

    model.remove_all_agents()
    assert len(model.agents) == 0


def test_remove_all_agents_keeps_datasets_open():
    """A model can replace its whole population each step and keep recording."""

    class Creature(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.fitness = 1.0

    class Cell(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.energy = 1.0

    model = Model(rng=42)
    registry = model.data_registry
    registry.track_model(model, "stats", fields=["time"])
    Creature.create_agents(model, 5)
    registry.track_agents(
        model.agents_by_type[Creature], "creatures", fields=["fitness"]
    )
    registry.track_agents_numpy(Cell, "cells", fields=["energy"])
    Cell.create_agents(model, 5)

    for _ in range(3):
        model.remove_all_agents()
        Creature.create_agents(model, 5)
        Cell.create_agents(model, 5)

    assert len(model.agents) == 10
    assert registry["stats"].data == {"time": 0.0}
    assert len(registry["creatures"].data) == 5
    assert len(registry["cells"].data) == 5


def test_agents_hashed_by_unique_id():
    """Agents that hash by unique_id are found, stepped and removed like any other."""

    class Building(Agent):
        def __eq__(self, other):
            return isinstance(other, Building) and self.unique_id == other.unique_id

        def __hash__(self):
            return hash(self.unique_id)

        def step(self):
            self.model.stepped += 1

    model = Model(rng=42)
    model.stepped = 0
    buildings = Building.create_agents(model, 10).to_list()
    assert buildings[0] != buildings[1]  # each agent has its own id
    assert all(building in model.agents for building in buildings)

    model.agents.shuffle_do("step")
    assert model.stepped == 10

    buildings[0].remove()
    assert buildings[0] not in model.agents
    assert len(model.agents) == len(model.agents_by_type[Building]) == 9


def test_agents_by_type_keeps_empty_bucket():
    """Removing all agents of a type keeps its empty bucket in agents_by_type.

    The per-type AgentSet is retained (as an empty set) after the last agent of
    that type is removed, and the type stays listed in agent_types. Models such
    as WolfSheep rely on this: they index agents_by_type[SomeType] every step and
    expect an empty set rather than a KeyError once that type goes extinct.
    """

    class Predator(Agent):
        pass

    class Prey(Agent):
        pass

    model = Model()
    for _ in range(3):
        Predator(model)
    for _ in range(2):
        Prey(model)

    for agent in list(model.agents_by_type[Prey]):
        agent.remove()

    assert Prey in model.agent_types
    assert len(model.agents_by_type[Prey]) == 0
    assert len(model.agents_by_type[Predator]) == 3
