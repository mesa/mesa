"""Tests for model.py."""

from unittest.mock import Mock

import numpy as np
import pytest

from mesa.agent import Agent, AgentSet
from mesa.experimental.mesa_signals import ModelSignals, ObservableSignals
from mesa.experimental.scenarios import Scenario
from mesa.model import Model
from mesa.time import EventGeneratorState, Priority


def test_model_set_up():
    """Test Model initialization."""
    model = Model()
    assert model.stopped is False
    assert model.time == 0.0

    model.step()
    assert model.time == 1.0


def test_model_time_increment():
    """Test that time increments correctly with steps."""
    model = Model()

    for i in range(5):
        model.step()
        assert model.time == float(i + 1)


def test_stop_ends_the_run():
    """A stop inside a step returns from the run and blocks any later one."""

    class TestModel(Model):
        def step(self):
            """Stop at step 10."""
            if self.time == 10:
                self.stop()

    model = TestModel()
    model.run_for(20)
    assert model.time == 10.0
    assert model.stopped

    with pytest.raises(RuntimeError, match="stopped"):
        model.run_for(1)
    with pytest.raises(RuntimeError, match="stopped"):
        model.run_until(20)
    with pytest.raises(RuntimeError, match="stopped"):
        model.step()


def test_run_ended_is_only_sent_by_stop():
    """A run method that returns is a pause; only stop() ends the run."""
    model = Model()
    ended = []

    def on_ended(signal):
        ended.append(1)

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)

    model.run_for(3)
    model.run_until(5)
    assert ended == []
    assert model.stopped is False

    model.stop()
    assert ended == [1]
    model.stop()
    assert ended == [1]


def test_stop_outside_a_run_ends_it_immediately():
    """Stopping a model that is not running ends the run at the current time."""
    model = Model()
    ended = []

    def on_ended(signal):
        ended.append(1)

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)
    model.run_for(4)

    model.stop()

    assert model.time == 4.0
    assert model.stopped
    assert ended == [1]


def test_stop_skips_the_rest_of_the_current_time():
    """An event still due at the stopping time does not run."""
    model = Model()
    other_event = Mock()

    model.schedule_event(model.stop, at=5, priority=Priority.HIGH)
    model.schedule_event(other_event, at=5)

    model.run_for(10)

    assert model.time == 5.0
    assert model.stopped
    other_event.assert_not_called()


def test_stop_from_a_time_advancing_handler():
    """A stop announced before time moves ends the run where it stands."""
    model = Model()

    def on_advancing(signal):
        model.stop()
        model.stop()  # a second stop while one is pending does nothing

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)

    model.run_for(5)

    assert model.time == 0.0
    assert model.stopped


def test_stopped_model_stays_readable():
    """A stopped model keeps its agents and its time."""
    model = Model(rng=1)
    Agent.create_agents(model, 3)

    model.run_for(2)
    model.stop()

    assert model.time == 2.0
    assert len(model.agents) == 3
    assert model.agents[0].model is model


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


def test_reusing_a_generator_or_scenario_gives_the_same_draws():
    """A model draws from a copy of its generator, so it doesn't advance it."""
    scenario = Scenario(rng=42)
    first, second = Model(scenario=scenario), Model(scenario=scenario)
    assert first.rng.random() == second.rng.random()

    generator = np.random.default_rng(42)
    first, second = Model(rng=generator), Model(rng=generator)
    assert first.rng.random() == second.rng.random()
    assert generator.random() == np.random.default_rng(42).random()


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
    model.count = 0
    registry = model.data_registry
    registry.track_model(model, "stats", fields=["count"])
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
    assert registry["stats"].data == {"count": 0}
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


def test_creating_a_model_sends_no_time_signal():
    """A class-level observer of time first hears from a model when time moves."""
    calls = []

    def on_time(message):
        calls.append((message.additional_kwargs, len(message.owner.agents)))

    class Pasture(Model):
        def __init__(self):
            super().__init__(rng=42)
            Agent(self)

    Pasture.observe_class("time", ObservableSignals.CHANGED, on_time)
    model = Pasture()
    assert model.time == 0.0
    model.step()

    assert calls == [({"old": 0.0, "new": 1.0}, 1)]


def test_time_advancing_is_sent_before_time_changes():
    """TIME_ADVANCING is sent once per change of time, while model.time is unchanged."""
    model = Model()
    seen = []
    ran = []

    def on_advancing(signal):
        seen.append((model.time, signal.additional_kwargs["new_time"]))

    def record_time():
        ran.append(model.time)

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    for t in (0.5, 0.5, 2.0):  # two events at 0.5 give one announcement
        model.schedule_event(record_time, at=t)
    model.run_until(3.0)

    # the default step adds events at 1, 2 and 3
    assert seen == [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert ran == [0.5, 0.5, 2.0]
    assert model.time == 3.0


def test_time_advancing_runs_events_scheduled_by_observers():
    """An event scheduled by an observer before the announced time runs in order."""
    model = Model()
    model._default_schedule.cancel()  # only the events scheduled here
    order = []

    def observer_event():
        order.append(("observer", model.time))

    def model_event():
        order.append(("model", model.time))

    def on_advancing(signal):
        if signal.additional_kwargs["new_time"] == 5.0 and not order:
            model.schedule_event(observer_event, at=2)

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.schedule_event(model_event, at=5)
    model.run_until(10)

    assert order == [("observer", 2.0), ("model", 5.0)]


def test_time_advancing_to_end_of_run():
    """Moving to the end of a run is announced, and events scheduled then still run."""
    model = Model()
    model._default_schedule.cancel()
    seen, ran = [], []

    def late_event():
        ran.append(model.time)

    def on_advancing(signal):
        new_time = signal.additional_kwargs["new_time"]
        seen.append(new_time)
        if new_time == 4.0 and not ran:
            model.schedule_event(late_event, at=3)

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.run_until(4)

    assert ran == [3.0]
    assert seen == [4.0, 3.0, 4.0]
    assert model.time == 4.0

    seen.clear()
    model.run_until(4)  # time doesn't change, so nothing is announced
    assert seen == []


def test_the_default_step_schedule_is_started_in_init():
    """The default step schedule is scheduled in __init__, before anything else."""
    model = Model()

    assert model._default_schedule.state is EventGeneratorState.ACTIVE
    assert model._default_schedule.next_scheduled_time == 1.0


def test_a_user_event_that_ties_the_first_step_runs_after_it():
    """An event at the first step's time and priority runs after the step.

    The default step schedule is started in __init__, so it keeps its place in
    the event order when the model or an agent schedules an event at the same
    time and priority before the run starts.
    """

    class Patch(Model):
        def __init__(self, advance_first):
            super().__init__()
            self.order = []
            if advance_first:
                self.run_for(0)
            self.schedule_event(self.refill, after=1, priority=Priority.HIGH)

        def step(self):
            self.order.append(("step", self.time))

        def refill(self):
            self.order.append(("refill", self.time))

    for advance_first in (False, True):
        model = Patch(advance_first)
        model.run_for(1)
        assert model.order == [("step", 1.0), ("refill", 1.0)]


def test_a_start_time_anchors_the_default_step_schedule():
    """A start time set in __init__ moves the first step to that time plus one."""

    class ClockModel(Model):
        def __init__(self):
            super().__init__()
            self.time = 100.0
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = ClockModel()
    model.run_for(1)

    assert model.steps == [101.0]
    assert model.time == 101.0


def test_a_start_time_with_run_until():
    """A start time set in __init__ runs one step per time unit from there."""

    class ClockModel(Model):
        def __init__(self):
            super().__init__()
            self.time = 100.0
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = ClockModel()
    model.run_until(105)

    assert model.steps == [101.0, 102.0, 103.0, 104.0, 105.0]
    assert model.time == 105.0


def test_a_plain_model_still_takes_one_step_per_time_unit():
    """A model that never touches the clock steps at 1, 2, ... as before."""

    class PlainModel(Model):
        def __init__(self):
            super().__init__()
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = PlainModel()
    model.run_for(5)

    assert model.steps == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_a_step_loop_still_takes_one_step_per_call():
    """Calling step() directly still advances one unit and runs the user step."""

    class PlainModel(Model):
        def __init__(self):
            super().__init__()
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = PlainModel()
    for _ in range(3):
        model.step()

    assert model.steps == [1.0, 2.0, 3.0]
    assert model.time == 3.0


def test_a_start_time_with_no_time_to_advance_runs_no_steps():
    """run_until at the start time runs nothing, where it used to replay every step."""

    class ClockModel(Model):
        def __init__(self):
            super().__init__()
            self.time = 100.0
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = ClockModel()
    model.run_until(100)

    assert model.steps == []
    assert model.time == 100.0


def test_setting_the_clock_back_mid_run_still_runs_nothing():
    """A clock reset after the run started does not re-anchor the schedule."""

    class PlainModel(Model):
        def __init__(self):
            super().__init__()
            self.steps = []

        def step(self):
            self.steps.append(self.time)

    model = PlainModel()
    model.run_for(5)
    model.time = 0.0
    model.run_for(5)

    assert model.steps == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert model.time == 5.0
