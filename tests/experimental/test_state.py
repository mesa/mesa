"""Tests for experimental states."""

import copy
import pickle

import numpy as np
import pyarrow as pa
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentState,
    ModelState,
    NumpyAgentState,
    StateRegistry,
    TableState,
)
from mesa.experimental.data_collection.state import State
from mesa.time import Schedule


def test_state_registry():
    """Test StateRegistry."""
    registry = StateRegistry(Model())
    state = TableState("test", fields="field", clear_schedule=None)

    registry.add_state(state)

    assert "test" in registry
    assert "nonexistent" not in registry
    assert registry["test"] is state
    assert registry.get("test") is state
    assert registry.get("nonexistent") is None
    assert registry["test"] is state

    with pytest.raises(KeyError):
        _ = registry["nonexistent"]

    with pytest.raises(RuntimeError, match=f"State '{state.name}' already registered"):
        registry.add_state(state)


def test_state_registry_create_state():
    """Test StateRegistry.create_state."""
    registry = StateRegistry(Model())
    state = registry.track_table("table", fields=["a", "b"], clear_schedule=None)

    assert "table" in registry
    assert registry["table"] is state
    assert state.fields == ["a", "b"]


@pytest.mark.parametrize(
    "method",
    [
        "create_state",
        "track_table",
        "track_agents",
        "track_model",
        "track_agents_numpy",
    ],
)
def test_state_registry_rejects_duplicate_names(method):
    """Every creation path preserves a state already registered under the name."""
    model = Model()
    model.value = 3
    registry = StateRegistry(model)
    original = registry.track_table("state", "value", clear_schedule=None)
    original.add_row({"value": 7})

    class TrackedAgent(Agent):
        pass

    calls = {
        "create_state": lambda: registry.create_state(
            TableState, "state", fields="value", clear_schedule=None
        ),
        "track_table": lambda: registry.track_table(
            "state", "value", clear_schedule=None
        ),
        "track_agents": lambda: registry.track_agents(
            model.agents, "state", fields="value"
        ),
        "track_model": lambda: registry.track_model("state", fields="value"),
        "track_agents_numpy": lambda: registry.track_agents_numpy(
            TrackedAgent, "state", fields="value"
        ),
    }
    with pytest.raises(RuntimeError, match="State 'state' already registered"):
        calls[method]()

    assert registry["state"] is original
    assert original.data == [{"value": 7}]
    assert "value" not in TrackedAgent.__dict__
    assert TrackedAgent not in registry._agent_states


def test_state_registry_duplicate_does_not_construct_state():
    """Reject a duplicate before its constructor can have any side effects."""
    registry = StateRegistry(Model())
    original = registry.track_table("state", "value", clear_schedule=None)

    def unexpected_constructor(*args, **kwargs):
        pytest.fail("a duplicate state must not be constructed")

    with pytest.raises(RuntimeError, match="State 'state' already registered"):
        registry.create_state(unexpected_constructor, "state", fields="value")
    assert registry["state"] is original


def test_state_registry_duplicate_preserves_numpy_storage():
    """Rejected NumPy tracking must not replace properties on the agent class."""

    class TrackedAgent(Agent):
        pass

    model = Model()
    registry = model.states
    original = registry.track_agents_numpy(
        TrackedAgent, "state", fields="value", n=2, dtype=np.int64
    )
    assert original._agent_data.shape == (2, 1)
    assert original.dtype == np.int64
    agent = TrackedAgent(model)
    agent.value = 7
    original_property = TrackedAgent.value
    original_data = original.data_copy
    original_ids = original.agent_ids.copy()
    try:
        with pytest.raises(RuntimeError, match="State 'state' already registered"):
            registry.track_agents_numpy(
                TrackedAgent, "state", fields="value", n=5, dtype=np.float32
            )
        assert registry["state"] is original
        assert TrackedAgent.value is original_property
        assert agent.value == 7
        np.testing.assert_array_equal(original.data, original_data)
        np.testing.assert_array_equal(original.agent_ids, original_ids)
        assert original.active_agents == [agent]
        agent.value = 9
        assert original.data[0, 0] == 9
    finally:
        original.close()


def test_state_registry_iteration():
    """Test StateRegistry __iter__."""
    registry = StateRegistry(Model())
    ds1 = TableState("a", fields="f1", clear_schedule=None)
    ds2 = TableState("b", fields="f2", clear_schedule=None)
    registry.add_state(ds1)
    registry.add_state(ds2)

    states = list(registry)
    assert len(states) == 2
    assert ds1 in states
    assert ds2 in states


def test_state_registry_track():
    """Test StateRegistry.track_agents convenience method."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.wealth = value

    class MyModel(Model):
        @property
        def summed_wealth(self):
            return self.agents.agg("wealth", sum)

        def __init__(self, rng=42):
            super().__init__(rng=rng)
            MyAgent.create_agents(
                self,
                10,
                self.rng.random(
                    10,
                )
                * 100,
            )

    model = MyModel()
    registry = StateRegistry(model)
    agent_state = registry.track_agents(model.agents, "agent_data", fields="wealth")
    model_state = registry.track_model("model_data", fields="summed_wealth")

    assert "agent_data" in registry
    assert "model_data" in registry

    assert len(agent_state.data) == 10
    assert len(model_state.data) == 1


def test_state_registry_track_empty_fields():
    """An empty fields list is rejected at registration, like fields=None."""
    model = Model(rng=42)
    Agent(model)
    registry = StateRegistry(model)

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_agents(model.agents, "agent_data", fields=[])
    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_model("model_data", fields=[])

    assert "agent_data" not in registry
    assert "model_data" not in registry


def test_state_registry_close_all():
    """Test StateRegistry.close() closes all states."""
    registry = StateRegistry(Model())
    ds1 = TableState("a", fields="f1", clear_schedule=None)
    ds2 = TableState("b", fields="f2", clear_schedule=None)
    registry.add_state(ds1)
    registry.add_state(ds2)

    registry.close()

    assert ds1.rows is None
    assert ds2.rows is None


def test_agent_state():
    """Test AgentState."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.test = value
            self.second_attribute = value * self.random.random()

    class MyModel(Model):
        def __init__(self, rng=42, n=100):
            super().__init__(rng=rng)

            MyAgent.create_agents(
                self,
                n,
                self.rng.random(
                    size=n,
                ),
            )

    n = 100
    model = MyModel(n=n)
    state = AgentState("test", model.agents, fields="test")
    assert isinstance(state, State)

    values = state.data
    assert len(values) == n

    single_agent = values[0]
    assert "unique_id" in single_agent
    assert "test" in single_agent

    state.close()
    assert state._closed
    with pytest.raises(RuntimeError):
        _ = state.data
    state.close()

    state = AgentState("test", model.agents, fields=["test", "second_attribute"])
    values = state.data
    assert len(values) == n

    single_agent = values[0]
    assert "unique_id" in single_agent
    assert "test" in single_agent
    assert "second_attribute" in single_agent

    state.close()
    with pytest.raises(RuntimeError):
        _ = state.data
    assert state.agents is None


def test_numpy_agent_state():
    """Test NumpyAgentState."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.test = value
            self.first_attribute = value * self.random.random()
            self.second_attribute = value * self.random.random()

    class MyModel(Model):
        def __init__(self, rng=42, n=100):
            super().__init__(rng=rng)
            self.states.track_agents_numpy(
                MyAgent, "my_data", fields=["first_attribute", "second_attribute"]
            )
            self.state = NumpyAgentState("test", MyAgent, fields="test", dtype=int)
            self.states.add_state(self.state)
            MyAgent.create_agents(
                self,
                n,
                self.rng.integers(
                    0,
                    10,
                    size=n,
                ),
            )

    n = 150
    model = MyModel(n=n)
    agents = model.agents.to_list()
    state = model.state

    assert isinstance(state, State)

    values = state.data
    assert values.shape == (n, 1)

    for agent in agents:
        index = agent.__dict__[state._index_in_table]
        assert state._agent_ids[index] == agent.unique_id
        assert state.data[index, 0] == agent.test

    my_data = model.states.get("my_data")
    values = my_data.data
    assert values.shape == (n, 2)

    active = state.active_agents
    assert len(active) == len(agents)
    assert set(active) == set(agents)

    # let's get a copy of the data and mutate it to ensure it's truly a copy
    a = my_data.data_copy
    a[:, 0] = -1.0
    assert np.all(my_data.data[:, 0] != -1)

    state.close()
    assert state._closed
    with pytest.raises(RuntimeError):
        _ = state.data

    with pytest.raises(RuntimeError):
        _ = state.active_agents

    with pytest.raises(RuntimeError):
        _ = state.add_agent(MyAgent(model, 2))

    with pytest.raises(RuntimeError):
        state.remove_agent(MyAgent(model, 2))

    state.close()

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        NumpyAgentState("test", MyAgent)


def test_numpy_agent_state_remove_agent():
    """Test NumpyAgentState.remove_agent with swap-with-last semantics."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.state = NumpyAgentState("test", MyAgent, fields="value", dtype=float)
            self.states.add_state(self.state)

            MyAgent.create_agents(self, 5, [0.0, 1.0, 2.0, 3.0, 4.0])

    model = MyModel()
    state = model.state
    agents = model.agents.to_list()

    assert len(state) == 5

    # Remove agent at index 1 (value=1.0)
    # The last agent (value=4.0) should be swapped into its position
    agent_to_remove = agents[1]
    last_agent = agents[4]

    state.remove_agent(agent_to_remove)

    for agent in agents:
        if agent is agent_to_remove:
            continue
        index = agent.__dict__[state._index_in_table]
        assert state._agent_ids[index] == agent.unique_id
        assert state.data[index, 0] == agent.value

    assert len(state) == 4
    # The last agent should now be at index 1
    assert state.data[1, 0] == 4.0
    # Verify the agent's internal index was updated
    assert last_agent.__dict__[state._index_in_table] == 1

    with pytest.raises(ValueError):
        state.remove_agent(agent_to_remove)

    model = MyModel()
    state = model.state
    agents = model.agents.to_list()

    # Remove the last agent
    state.remove_agent(agents[4])

    assert len(state) == 4
    assert state.data[0, 0] == 0.0
    assert state.data[1, 0] == 1.0


def test_numpy_agent_state_expand_storage():
    """Test NumpyAgentState auto-expansion when exceeding initial capacity."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            # Start with small capacity
            self.state = NumpyAgentState(
                "test", MyAgent, fields="value", n=5, dtype=float
            )
            self.states.add_state(self.state)
            # Add more agents than initial capacity
            for i in range(20):
                MyAgent(self, value=float(i))

    model = MyModel()
    state = model.state

    assert len(state) == 20
    assert state._agent_data.shape[0] >= 20
    # Verify all data is correct after expansion
    for i in range(20):
        assert state.data[i, 0] == float(i)

    # Agent ids must stay integer-typed after expansion, independent of the data
    # dtype. Regression: expansion previously recreated _agent_ids with the data
    # dtype (here float), silently turning agent ids into floats.
    assert np.issubdtype(state._agent_ids.dtype, np.integer)
    assert list(state.agent_ids) == [agent.unique_id for agent in state.active_agents]


def test_numpy_agent_state_property_cleanup_on_close():
    """Test that properties are removed from agent class on close."""

    class MyAgent(Agent):
        pass

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.state = NumpyAgentState("test", MyAgent, fields="value", dtype=float)
            self.states.add_state(self.state)

    model = MyModel()

    # Property should exist
    assert hasattr(MyAgent, "value")
    assert isinstance(getattr(MyAgent.__class__, "value", None), property) or hasattr(
        MyAgent, "value"
    )

    model.state.close()

    # Property should be removed
    assert not hasattr(MyAgent, "value")


def test_numpy_agent_state_is_isolated_per_model():
    """Agents of different models never share NumpyAgentState storage."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    def make_model(seed, value):
        model = Model(rng=seed)
        model.states.track_agents_numpy(MyAgent, "test", "value", n=2)
        for _ in range(3):
            MyAgent(model, value)
        return model

    # a second model must not redirect the first model's agents
    model_1 = make_model(1, 10.0)
    model_2 = make_model(2, 99.0)
    assert [agent.value for agent in model_1.agents] == [10.0, 10.0, 10.0]

    for agent in model_1.agents:
        agent.value = 0.0
    assert [agent.value for agent in model_2.agents] == [99.0, 99.0, 99.0]

    # a copy must not write into the original
    clone = copy.deepcopy(model_2)
    for agent in clone.agents:
        agent.value = -1.0
    assert [agent.value for agent in clone.agents] == [-1.0, -1.0, -1.0]
    assert [agent.value for agent in model_2.agents] == [99.0, 99.0, 99.0]

    # closing one model's states must not detach the accessors of another
    model_1.states.close()
    next(iter(model_2.agents)).value = 3.0
    assert sorted(model_2.states["test"].data[:, 0].tolist()) == [
        3.0,
        99.0,
        99.0,
    ]


def test_numpy_agent_state_field_order_per_model():
    """Models that track the same fields in a different order keep their own columns.

    Regression test for #4415: a second model tracking the fields in reverse
    order made the first model's agents read and write the wrong columns.
    """

    class Forager(Agent):
        def __init__(self, model, energy, wealth):
            super().__init__(model)
            self.energy = energy
            self.wealth = wealth

    def make_model(fields, energy, wealth):
        model = Model(rng=7)
        model.states.track_agents_numpy(Forager, "state", fields=fields)
        Forager(model, energy, wealth)
        return model

    first = make_model(["energy", "wealth"], 10.0, 20.0)
    second = make_model(["wealth", "energy"], 30.0, 40.0)
    forager_1 = next(iter(first.agents))
    forager_2 = next(iter(second.agents))

    # reading goes to each model's own columns
    assert (forager_1.energy, forager_1.wealth) == (10.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 40.0)

    # and so does writing
    forager_1.energy = 11.0
    forager_2.wealth = 41.0
    assert first.states["state"].data.tolist() == [[11.0, 20.0]]
    assert second.states["state"].data.tolist() == [[41.0, 30.0]]
    assert (forager_1.energy, forager_1.wealth) == (11.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 41.0)


def test_numpy_agent_state_in_a_model_that_does_not_track_the_class():
    """A model that does not track an agent class is unaffected by one that does."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    tracking = Model(rng=1)
    state = tracking.states.track_agents_numpy(Cow, "cows", "energy")
    Cow(tracking, 4.0)

    # the class has the accessor, but these agents are in no state
    other = Model(rng=2)
    cow = Cow(other, 7.0)
    assert cow.energy == 7.0
    cow.energy = 8.0
    assert cow.energy == 8.0
    cow.remove()

    # a model tracking the class under another name has its own state
    renamed = Model(rng=3)
    herd = renamed.states.track_agents_numpy(Cow, "herd", "energy")
    Cow(renamed, 5.0)
    assert herd.data[:, 0].tolist() == [5.0]

    # the first model is unaffected
    Cow(tracking, 6.0)
    assert state.data[:, 0].tolist() == [4.0, 6.0]


def test_numpy_agent_state_refuses_agents_that_already_exist():
    """A state is refused if the model already has agents of its class."""

    class Sheep(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    class Lamb(Sheep):
        pass

    for existing in (Sheep, Lamb):
        model = Model(rng=1)
        flock = [existing(model, 4.0) for _ in range(3)]
        with pytest.raises(RuntimeError, match="already has"):
            model.states.track_agents_numpy(Sheep, "sheep", "energy")

        # nothing changed: no state, no accessor, and the agents still work
        assert "sheep" not in model.states
        assert "energy" not in Sheep.__dict__
        assert flock[0].energy == 4.0
        flock[0].remove()
        assert len(model.agents) == 2


def test_numpy_agent_state_refuses_a_subclass_of_the_tracked_class():
    """An instance of a subclass is refused, since it would be missing from the state."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    class Calf(Cow):
        pass

    model = Model(rng=1)
    state = model.states.track_agents_numpy(Cow, "cows", "energy")
    Cow(model, 4.0)
    with pytest.raises(RuntimeError, match="subclass of Cow"):
        Calf(model, 1.0)

    # the refused agent is not left behind in the model
    assert len(model.agents) == 1
    assert state.data[:, 0].tolist() == [4.0]

    # refused again on a second attempt
    with pytest.raises(RuntimeError, match="subclass of Cow"):
        Calf(model, 1.0)

    # tracking the subclass as well makes it work
    calves = model.states.track_agents_numpy(Calf, "calves", "energy")
    Calf(model, 1.0)
    assert calves.data[:, 0].tolist() == [1.0]


def test_numpy_agent_state_checks_classes_again_after_a_new_state():
    """A class checked before is checked again when a base class becomes tracked."""

    class Animal(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    class Dog(Animal):
        pass

    class Plant(Agent):
        pass

    model = Model(rng=1)
    model.states.track_agents_numpy(Plant, "plants", "size")
    Dog(model, 1.0).remove()  # checked: Dog is not a subclass of Plant

    model.states.track_agents_numpy(Animal, "animals", "energy")
    with pytest.raises(RuntimeError, match="subclass of Animal"):
        Dog(model, 1.0)


def test_numpy_agent_state_value_set_before_the_agent_joins():
    """A tracked value set before super().__init__() ends up in the state."""

    class Cow(Agent):
        def __init__(self, model, energy):
            self.energy = energy
            super().__init__(model)

    model = Model(rng=1)
    state = model.states.track_agents_numpy(Cow, "cows", "energy")
    cow = Cow(model, 4.0)
    assert state.data[:, 0].tolist() == [4.0]
    assert "energy" not in cow.__dict__
    cow.energy = 5.0
    assert state.data[:, 0].tolist() == [5.0]


def test_numpy_agent_state_other_attributes_of_a_tracked_class():
    """A model tracking one attribute leaves another model's tracked attribute alone."""

    class Cow(Agent):
        def __init__(self, model, energy, weight):
            super().__init__(model)
            self.energy = energy
            self.weight = weight

    model_a = Model(rng=1)
    energy = model_a.states.track_agents_numpy(Cow, "energy", "energy")
    model_b = Model(rng=2)
    weight = model_b.states.track_agents_numpy(Cow, "weight", "weight")

    cow_a = Cow(model_a, 4.0, 400.0)
    cow_b = Cow(model_b, 5.0, 500.0)
    assert (cow_a.energy, cow_a.weight) == (4.0, 400.0)
    assert (cow_b.energy, cow_b.weight) == (5.0, 500.0)
    assert energy.data[:, 0].tolist() == [4.0]
    assert weight.data[:, 0].tolist() == [500.0]


def test_agent_with_a_numpy_state_can_be_removed_twice():
    """Removing a tracked agent twice works, as it does for any agent."""

    class Sheep(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    model = Model(rng=1)
    state = model.states.track_agents_numpy(Sheep, "sheep", "energy")
    sheep = Sheep(model, 4.0)
    sheep.remove()
    sheep.remove()
    assert len(state) == 0


def test_state_registry_remove_agent_skips_states_without_the_agent():
    """Removing an agent that is not in a state of its class works."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    model = Model(rng=1)
    state = model.states.track_agents_numpy(Cow, "cows", "energy")
    cow = Cow(model, 4.0)
    state.remove_agent(cow)
    cow.remove()
    assert len(model.agents) == 0


def test_state_registry_keeps_its_model_after_copying():
    """A copied or unpickled registry refers to the copied model."""
    model = Model(rng=42)
    model.states.track_agents_numpy(_RestoredAgent, "test", "value")
    _RestoredAgent(model, 4.0)
    assert model.states.model is model

    clone = copy.deepcopy(model)
    assert clone.states.model is clone

    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert restored.states.model is restored

    # leave no accessor behind on the shared agent class
    for registry in (model.states, clone.states, restored.states):
        registry.close()
    assert not hasattr(_RestoredAgent, "value")


class _RestoredAgent(Agent):
    """Module-level agent so models using it can be pickled."""

    def __init__(self, model, value):
        super().__init__(model)
        self.value = value


def test_numpy_agent_state_unpickle_reinstalls_accessors():
    """Unpickling a model restores the accessors, as needed in a fresh process."""
    model = Model(rng=42)
    model.states.track_agents_numpy(_RestoredAgent, "test", "value")
    _RestoredAgent(model, 4.0)
    state = pickle.dumps(model)

    # closing the only state removes the accessor, like a fresh interpreter
    model.states.close()
    assert not hasattr(_RestoredAgent, "value")

    restored = pickle.loads(state)  # noqa: S301
    assert [agent.value for agent in restored.agents] == [4.0]

    # agents created after loading are added to the restored state
    _RestoredAgent(restored, 7.0)
    assert sorted(agent.value for agent in restored.agents) == [4.0, 7.0]
    assert sorted(restored.states["test"].data[:, 0].tolist()) == [4.0, 7.0]


def test_model_state():
    """Test ModelState."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.test = value

    class MyModel(Model):
        @property
        def mean_value(self):
            data = self.agents.get("test")
            return np.mean(data)

        @property
        def std_value(self):
            data = self.agents.get("test")
            return np.std(data)

        def __init__(self, rng=42, n=100):
            super().__init__(rng=rng)
            self.states.track_model(
                "model_data",
                fields="mean_value",
            )
            MyAgent.create_agents(
                self,
                n,
                self.rng.random(
                    size=n,
                ),
            )

    model = MyModel(n=100)
    data = model.states["model_data"].data
    assert isinstance(model.states["model_data"], State)

    assert len(data) == 1

    model.states.close()
    assert model.states["model_data"]._closed
    with pytest.raises(RuntimeError):
        _ = model.states["model_data"].data

    state = ModelState("test", model, fields=["mean_value", "std_value"])
    data = state.data
    assert len(data) == 2
    state.close()
    assert state.model is None


def test_table_state():
    """Test TableState."""
    state = TableState("test", fields="test", clear_schedule=None)
    assert isinstance(state, State)
    assert state.fields == ["test"]

    state = TableState("test", fields=["a", "b", "c"], clear_schedule=None)
    assert state.fields == ["a", "b", "c"]

    state.add_row({"a": 1, "b": 2, "c": 99})
    state.add_row({"a": 3, "b": 4, "c": 5})

    with pytest.raises(ValueError):
        state.add_row({"a": 3, "b": 4, "c": 5, "extra": "value"})

    with pytest.raises(ValueError):
        state.add_row({"a": 3, "b": 4})

    assert len(state.data) == 2
    assert state.data[0] == {"a": 1, "b": 2, "c": 99}
    assert state.data[1] == {"a": 3, "b": 4, "c": 5}

    state.close()

    with pytest.raises(RuntimeError, match="has been closed"):
        state.add_row({"field": 2})

    with pytest.raises(RuntimeError, match="has been closed"):
        _ = state.data

    state = TableState("new", fields=["a", "b", "c"], clear_schedule=None)
    with pytest.raises(ValueError, match="row is empty"):
        state.add_row({})


def test_table_state_remove_and_clear():
    """Rows can be removed one kind at a time, or all at once."""
    table = TableState("stock", ["item", "amount"], clear_schedule=None)
    for item, amount in [("apple", 3), ("pear", 0), ("plum", 5)]:
        table.add_row({"item": item, "amount": amount})
    rows = table.data

    table.remove_rows(lambda row: row["amount"] == 0)
    assert [row["item"] for row in table.data] == ["apple", "plum"]
    table.clear()
    assert table.data == []
    assert table.data is rows  # it is still the same list

    table.close()
    for method in (table.clear, lambda: table.remove_rows(lambda row: True)):
        with pytest.raises(RuntimeError, match="has been closed"):
            method()


def test_table_state_needs_a_choice_about_clearing():
    """A user always has to say when a table is cleared."""
    model = Model(rng=1)
    with pytest.raises(TypeError, match="clear_schedule"):
        TableState("table", "value")
    with pytest.raises(TypeError, match="clear_schedule"):
        model.states.track_table("table", "value")
    with pytest.raises(TypeError, match="must be a Schedule or None, got 1"):
        model.states.track_table("table", "value", clear_schedule=1)
    assert "table" not in model.states


def _run_clock(schedule, times, until):
    """Return which rows are in a table at each time at which one is added."""
    model = Model(rng=1)
    model._default_schedule.pause()
    seen = []
    table = model.states.track_table("table", "added", clear_schedule=schedule)

    def add():
        table.add_row({"added": model.time})
        seen.append([row["added"] for row in table.data])

    for time in times:
        model.schedule_event(add, at=time)
    model.run_until(until)
    return seen, [row["added"] for row in table.data]


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        (None, [[0], [0, 1], [0, 1, 1.5], [0, 1, 1.5, 2], [0, 1, 1.5, 2, 4.5]]),
        (Schedule(interval=1), [[0], [1], [1.5], [1.5, 2], [4.5]]),
        (Schedule(interval=2), [[0], [1], [1, 1.5], [1, 1.5, 2], [4.5]]),
        # from 1 on
        (Schedule(interval=1, start=1), [[0], [0, 1], [1.5], [1.5, 2], [4.5]]),
        # at 0 and 1 only
        (Schedule(interval=1, count=2), [[0], [1], [1.5], [1.5, 2], [1.5, 2, 4.5]]),
        (Schedule(interval=1, end=1), [[0], [1], [1.5], [1.5, 2], [1.5, 2, 4.5]]),
        # at 0, 1 and 3
        (
            Schedule(interval=lambda model: 1 if model.time < 1 else 2),
            [[0], [1], [1.5], [1.5, 2], [4.5]],
        ),
    ],
)
def test_table_is_cleared_after_a_time_of_its_schedule(schedule, expected):
    """A row added at a time of the schedule still belongs to the rows before it."""
    seen, _ = _run_clock(schedule, [0, 1, 1.5, 2, 4.5], until=4.5)
    assert seen == expected


def test_table_is_not_cleared_at_the_end_of_a_run():
    """Time doesn't move past the end of the run, so its rows stay."""
    assert _run_clock(Schedule(interval=1), [2.5, 3], until=3)[1] == [2.5, 3]
    assert _run_clock(Schedule(interval=1), [2.5, 3], until=3.5)[1] == []


@pytest.mark.parametrize("interval", [2, lambda model: 2])
def test_schedule_of_a_table_that_is_made_later(interval):
    """Times that are already past are skipped."""
    model = Model(rng=1)
    model.run_until(5)
    table = model.states.track_table(
        "table", "added", clear_schedule=Schedule(interval=interval)
    )
    table.add_row({"added": 5})
    # a fixed interval has times 6, 8, ..., a function starts now and gives 5, 7, ...
    first = 5 if callable(interval) else 6
    model.run_until(first)
    assert len(table.data) == 1
    model.run_until(first + 1)
    assert table.data == []


@pytest.mark.parametrize(
    "copier",
    [copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))],  # noqa: S301
)
def test_schedule_of_a_table_continues_in_a_copy(copier):
    """A copied model clears its own table, at the same times."""
    model = Model(rng=1)
    model.states.track_table("table", "added", clear_schedule=Schedule(interval=3))
    model.run_until(4)
    model.states["table"].add_row({"added": 4})
    clone = copier(model)

    clone.run_until(6)
    assert len(clone.states["table"].data) == 1
    clone.run_until(7)
    assert clone.states["table"].data == []
    assert len(model.states["table"].data) == 1


def test_no_table_loses_rows_if_a_clear_interval_raises():
    """The rows are still there after the error, and are cleared once it is fixed."""
    model = Model(rng=1)
    intervals = [0, 1, 1]
    tables = [
        model.states.track_table(
            "good", "value", clear_schedule=Schedule(interval=lambda model: 1)
        ),
        model.states.track_table(
            "bad",
            "value",
            clear_schedule=Schedule(interval=lambda model: intervals.pop(0)),
        ),
    ]
    for table in tables:
        table.add_row({"value": 1})

    with pytest.raises(ValueError, match="interval must be finite and > 0"):
        model.run_until(1)
    assert model.time == 0
    assert [len(table.data) for table in tables] == [1, 1]

    model.run_until(1)
    assert [len(table.data) for table in tables] == [0, 0]


def test_clear_interval_is_not_called_after_the_last_time():
    """A function isn't asked for a next time if count says there is none."""
    model = Model(rng=1)
    calls = []

    def find_interval(model):
        calls.append(model.time)
        return 1

    model.states.track_table(
        "table", "value", clear_schedule=Schedule(interval=find_interval, count=3)
    )
    model.run_until(10)
    assert len(calls) == 2


def test_clear_interval_from_a_function_does_not_drift():
    """Adding 0.1 many times gives the same times as a fixed interval."""
    model = Model(rng=1)
    table = model.states.track_table(
        "table", "value", clear_schedule=Schedule(interval=lambda model: 0.1)
    )
    model.run_until(100)
    assert table._next_clear_time == 100


def test_closed_table_is_not_cleared():
    """A run can go on after its table, or all states, have been closed."""
    model = Model(rng=1)
    for name in ("first", "second"):
        model.states.track_table(name, "value", clear_schedule=Schedule())
    model.states["first"].close()
    model.run_for(2)
    model.states.close()
    model.run_for(2)
    assert model.time == 4


def test_add_row_does_not_mutate_input():
    """add_row should not mutate the user's input."""
    state = TableState("test", fields=["a", "b", "c"], clear_schedule=None)
    row = {"a": 1, "b": 2, "c": 3}
    original = row.copy()
    state.add_row(row)
    assert row == original


def test_add_row_reuse_same_dict():
    """Tests for resuablity of add_row."""
    state = TableState("t", fields=["a", "b"], clear_schedule=None)

    row = {"a": 1, "b": 2}

    for i in range(1, 11):
        row["a"] = row["a"] * i
        row["b"] = row["b"] * i
        state.add_row(row)  # should not raise any error

    assert len(state.rows) == 10


class _ProtocolState:
    """A state that implements the State protocol without BaseState."""

    name = "custom"

    def take_snapshot(self, time):
        return None

    def close(self):
        pass

    def record(self, recorder, policy=None):
        return self


class _ProtocolStateWithSchema(_ProtocolState):
    """The same state, with the schema a recorder needs."""

    @property
    def schema(self):
        return pa.schema([pa.field("x", pa.float64())])


def test_state_protocol_requires_a_schema():
    """A recorder reads the schema, so the protocol includes it."""
    assert not isinstance(_ProtocolState(), State)
    assert isinstance(_ProtocolStateWithSchema(), State)
