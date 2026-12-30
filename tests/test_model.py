"""Tests for model.py."""

import numpy as np
import pytest

from mesa.agent import Agent, AgentSet
from mesa.experimental.devs.simulator import DEVSimulator
from mesa.model import Model


def test_model_set_up():
    """Test Model initialization."""
    model = Model()
    assert model.running is True
    assert model.steps == 0
    assert model.time == 0.0
    assert model._simulator is None

    model.run_for(1)
    assert model.steps == 1
    assert model.time == 1.0


def test_model_time_increment():
    """Test that time increments correctly with steps."""
    model = Model()

    for i in range(5):
        model.run_for(1)
        assert model.steps == i + 1
        assert model.time == float(i + 1)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_model_time_with_simulator():
    """Test that simulator controls time when attached."""
    model = Model()
    simulator = DEVSimulator()
    simulator.setup(model)

    # Simulator is now attached
    assert model._simulator is simulator

    # Time should not auto-increment when simulator is attached
    # (In practice, the simulator controls stepping, but we can test the flag)
    model._user_step()  # Call user step directly to avoid wrapped_step
    # Time unchanged because simulator controls it


def test_setting_time_warns():
    """A model that counts its own time in model.time is told to rename it."""

    class OwnClock(Model):
        def __init__(self):
            super().__init__()
            self.time = 0

        def step(self):
            self.time += 1

    with pytest.warns(FutureWarning, match="Mesa's own clock") as record:
        model = OwnClock()
    assert record[0].filename == __file__

    with pytest.warns(FutureWarning, match="Mesa's own clock") as record:
        model.run_for(1)
    assert record[0].filename == __file__


def test_class_with_its_own_time():
    """A subclass can still replace time, and Mesa keeps moving it."""

    class PlainTime(Model):
        time = 8

    model = PlainTime()
    model.run_for(3)
    assert model.time == 3.0


def test_running():
    """Test Model is running."""

    class TestModel(Model):
        def step(self):
            """Stop at step 10."""
            if self.steps == 10:
                self.running = False

    model = TestModel()
    model.run_model()
    assert model.steps == 10
    assert model.time == 10.0


def test_calling_step_deprecated():
    """Calling model.step() warns at the caller and still advances the model."""

    class Base(Model):
        def step(self):
            self.seen = self.time

    class MyModel(Base):
        def step(self):
            super().step()

    model = MyModel()
    with pytest.warns(FutureWarning, match=r"model\.run_for\(1\)") as record:
        model.step()
    assert [w.filename for w in record] == [__file__]
    assert model.time == model.seen == 1.0

    # Mesa running step(), and super().step() inside it, don't warn
    model.run_for(1)
    assert model.time == model.seen == 2.0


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
    model.run_for(1)
    with pytest.raises(RuntimeError, match="boom"):
        model.run_for(1)
    for _ in range(3):
        model.run_for(1)

    assert model.steps_run == 5
    assert model.time == 5.0


def test_rng(rng=23):
    """Test initialization of model with specific seed."""
    model = Model(rng=rng)
    assert model._rng == np.random.default_rng(rng).bit_generator.state
    model2 = Model(rng=rng + 1)
    assert model2._rng == np.random.default_rng(rng + 1).bit_generator.state
    assert model._rng == np.random.default_rng(rng).bit_generator.state

    assert Model(rng=42).random.random() == Model(rng=42).random.random()
    assert np.all(
        Model(rng=42).rng.random(
            10,
        )
        == Model(rng=42).rng.random(
            10,
        )
    )


def test_seed():
    """Test seed persistence and generation for various rng inputs."""
    # Case 1: Explicit Integer
    model_explicit = Model(rng=42)
    assert model_explicit._seed == 42
    assert model_explicit.scenario.rng == 42
    assert model_explicit._seed == 42

    # Case 2: None
    # The model should generate a integer seed
    model_none = Model()
    assert model_none._seed is not None
    assert isinstance(model_none._seed, (int, np.integer))
    assert model_none.scenario.rng == model_none._seed

    # Case 3: Numpy Generator
    # The model should derive a integer seed from the generator state.
    gen = np.random.default_rng(42)
    model_gen = Model(rng=gen)
    assert model_gen._seed is not None
    assert isinstance(model_gen._seed, (int, np.integer))
    assert model_gen.scenario.rng == model_gen._seed


def test_reset_randomizer(newseed=42):
    """Test resetting the random seed on the model."""
    with pytest.warns(FutureWarning):
        model = Model()
        oldseed = model._seed
        model.reset_randomizer()
        assert model._seed == oldseed
        model.reset_randomizer(seed=newseed)
        assert model._seed == newseed


def test_reset_rng(newseed=42):
    """Test resetting the random seed on the model."""
    model = Model(rng=5)
    old_rng = model._rng

    model.reset_rng(rng=6)
    new_rng = model._rng

    assert old_rng != new_rng

    old_rng = new_rng
    model.reset_rng()
    new_rng = model.rng.bit_generator.state

    assert old_rng == new_rng

    model = Model(rng=np.random.MT19937(42))
    old_rng = model._rng
    model.reset_rng()
    new_rng = model.rng.bit_generator.state

    assert np.all(old_rng["state"]["key"] == new_rng["state"]["key"])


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
