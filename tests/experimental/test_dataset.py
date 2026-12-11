"""Tests for experimental datasets."""

import copy
import pickle

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentDataSet,
    DataRegistry,
    ModelDataSet,
    NumpyAgentDataSet,
    TableDataSet,
)
from mesa.experimental.data_collection.dataset import DataSet


def test_data_registry():
    """Test DataRegistry."""
    registry = DataRegistry()
    dataset = TableDataSet("test", fields="field")

    registry.add_dataset(dataset)

    assert "test" in registry
    assert "nonexistent" not in registry
    assert registry["test"] is dataset
    assert registry.get("test") is dataset
    assert registry.get("nonexistent") is None
    assert registry["test"] is dataset

    with pytest.raises(KeyError):
        _ = registry["nonexistent"]

    with pytest.raises(
        RuntimeError, match=f"Dataset '{dataset.name}' already registered"
    ):
        registry.add_dataset(dataset)


def test_data_registry_create_dataset():
    """Test DataRegistry.create_dataset."""
    registry = DataRegistry()
    dataset = registry.create_dataset(TableDataSet, "table", fields=["a", "b"])

    assert "table" in registry
    assert registry["table"] is dataset
    assert dataset.fields == ["a", "b"]


@pytest.mark.parametrize(
    "method", ["create_dataset", "track_agents", "track_model", "track_agents_numpy"]
)
def test_data_registry_rejects_duplicate_names(method):
    """Every creation path preserves a dataset already registered under the name."""
    registry = DataRegistry()
    original = registry.create_dataset(TableDataSet, "state", fields="value")
    original.add_row({"value": 7})
    model = Model()
    model.value = 3

    class TrackedAgent(Agent):
        pass

    calls = {
        "create_dataset": lambda: registry.create_dataset(
            TableDataSet, "state", fields="value"
        ),
        "track_agents": lambda: registry.track_agents(
            model.agents, "state", fields="value"
        ),
        "track_model": lambda: registry.track_model(model, "state", fields="value"),
        "track_agents_numpy": lambda: registry.track_agents_numpy(
            TrackedAgent, "state", fields="value"
        ),
    }
    with pytest.raises(RuntimeError, match="Dataset 'state' already registered"):
        calls[method]()

    assert registry["state"] is original
    assert original.data == [{"value": 7}]
    assert "value" not in TrackedAgent.__dict__
    assert TrackedAgent not in registry._agent_datasets


def test_data_registry_duplicate_does_not_construct_dataset():
    """Reject a duplicate before its constructor can have any side effects."""
    registry = DataRegistry()
    original = registry.create_dataset(TableDataSet, "state", fields="value")

    def unexpected_constructor(*args, **kwargs):
        pytest.fail("a duplicate dataset must not be constructed")

    with pytest.raises(RuntimeError, match="Dataset 'state' already registered"):
        registry.create_dataset(unexpected_constructor, "state", fields="value")
    assert registry["state"] is original


def test_data_registry_duplicate_preserves_numpy_storage():
    """Rejected NumPy tracking must not replace properties on the agent class."""

    class TrackedAgent(Agent):
        pass

    model = Model()
    registry = model.data_registry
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
        with pytest.raises(RuntimeError, match="Dataset 'state' already registered"):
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


def test_data_registry_iteration():
    """Test DataRegistry __iter__."""
    registry = DataRegistry()
    ds1 = TableDataSet("a", fields="f1")
    ds2 = TableDataSet("b", fields="f2")
    registry.add_dataset(ds1)
    registry.add_dataset(ds2)

    datasets = list(registry)
    assert len(datasets) == 2
    assert ds1 in datasets
    assert ds2 in datasets


def test_data_registry_track():
    """Test DataRegistry.track_agents convenience method."""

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
    registry = DataRegistry()
    agent_dataset = registry.track_agents(model.agents, "agent_data", fields="wealth")
    model_dataset = registry.track_model(model, "model_data", fields="summed_wealth")

    assert "agent_data" in registry
    assert "model_data" in registry

    assert len(agent_dataset.data) == 10
    assert len(model_dataset.data) == 1


def test_data_registry_close_all():
    """Test DataRegistry.close() closes all datasets."""
    registry = DataRegistry()
    ds1 = TableDataSet("a", fields="f1")
    ds2 = TableDataSet("b", fields="f2")
    registry.add_dataset(ds1)
    registry.add_dataset(ds2)

    registry.close()

    assert ds1.rows is None
    assert ds2.rows is None


def test_agent_dataset():
    """Test AgentDataSet."""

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
    dataset = AgentDataSet("test", model.agents, fields="test")
    assert isinstance(dataset, DataSet)

    values = dataset.data
    assert len(values) == n

    single_agent = values[0]
    assert "unique_id" in single_agent
    assert "test" in single_agent

    dataset.close()
    assert dataset._closed
    with pytest.raises(RuntimeError):
        _ = dataset.data
    dataset.close()

    dataset = AgentDataSet("test", model.agents, fields=["test", "second_attribute"])
    values = dataset.data
    assert len(values) == n

    single_agent = values[0]
    assert "unique_id" in single_agent
    assert "test" in single_agent
    assert "second_attribute" in single_agent

    dataset.close()
    with pytest.raises(RuntimeError):
        _ = dataset.data
    assert dataset.agents is None


def test_numpy_agent_dataset():
    """Test NumpyAgentDataSet."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.test = value
            self.first_attribute = value * self.random.random()
            self.second_attribute = value * self.random.random()

    class MyModel(Model):
        def __init__(self, rng=42, n=100):
            super().__init__(rng=rng)
            self.data_registry.track_agents_numpy(
                MyAgent, "my_data", fields=["first_attribute", "second_attribute"]
            )
            self.dataset = NumpyAgentDataSet("test", MyAgent, fields="test", dtype=int)
            self.data_registry.add_dataset(self.dataset)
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
    dataset = model.dataset

    assert isinstance(dataset, DataSet)

    values = dataset.data
    assert values.shape == (n, 1)

    for agent in agents:
        index = agent.__dict__[dataset._index_in_table]
        assert dataset._agent_ids[index] == agent.unique_id
        assert dataset.data[index, 0] == agent.test

    my_data = model.data_registry.get("my_data")
    values = my_data.data
    assert values.shape == (n, 2)

    active = dataset.active_agents
    assert len(active) == len(agents)
    assert set(active) == set(agents)

    # let's get a copy of the data and mutate it to ensure it's truly a copy
    a = my_data.data_copy
    a[:, 0] = -1.0
    assert np.all(my_data.data[:, 0] != -1)

    dataset.close()
    assert dataset._closed
    with pytest.raises(RuntimeError):
        _ = dataset.data

    with pytest.raises(RuntimeError):
        _ = dataset.active_agents

    with pytest.raises(RuntimeError):
        _ = dataset.add_agent(MyAgent(model, 2))

    with pytest.raises(RuntimeError):
        dataset.remove_agent(MyAgent(model, 2))

    dataset.close()

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        NumpyAgentDataSet("test", MyAgent)


def test_numpy_agent_dataset_remove_agent():
    """Test NumpyAgentDataSet.remove_agent with swap-with-last semantics."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.dataset = NumpyAgentDataSet(
                "test", MyAgent, fields="value", dtype=float
            )
            self.data_registry.add_dataset(self.dataset)

            MyAgent.create_agents(self, 5, [0.0, 1.0, 2.0, 3.0, 4.0])

    model = MyModel()
    dataset = model.dataset
    agents = model.agents.to_list()

    assert len(dataset) == 5

    # Remove agent at index 1 (value=1.0)
    # The last agent (value=4.0) should be swapped into its position
    agent_to_remove = agents[1]
    last_agent = agents[4]

    dataset.remove_agent(agent_to_remove)

    for agent in agents:
        if agent is agent_to_remove:
            continue
        index = agent.__dict__[dataset._index_in_table]
        assert dataset._agent_ids[index] == agent.unique_id
        assert dataset.data[index, 0] == agent.value

    assert len(dataset) == 4
    # The last agent should now be at index 1
    assert dataset.data[1, 0] == 4.0
    # Verify the agent's internal index was updated
    assert last_agent.__dict__[dataset._index_in_table] == 1

    with pytest.raises(ValueError):
        dataset.remove_agent(agent_to_remove)

    model = MyModel()
    dataset = model.dataset
    agents = model.agents.to_list()

    # Remove the last agent
    dataset.remove_agent(agents[4])

    assert len(dataset) == 4
    assert dataset.data[0, 0] == 0.0
    assert dataset.data[1, 0] == 1.0


def test_numpy_agent_dataset_expand_storage():
    """Test NumpyAgentDataSet auto-expansion when exceeding initial capacity."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            # Start with small capacity
            self.dataset = NumpyAgentDataSet(
                "test", MyAgent, fields="value", n=5, dtype=float
            )
            self.data_registry.add_dataset(self.dataset)
            # Add more agents than initial capacity
            for i in range(20):
                MyAgent(self, value=float(i))

    model = MyModel()
    dataset = model.dataset

    assert len(dataset) == 20
    assert dataset._agent_data.shape[0] >= 20
    # Verify all data is correct after expansion
    for i in range(20):
        assert dataset.data[i, 0] == float(i)

    # Agent ids must stay integer-typed after expansion, independent of the data
    # dtype. Regression: expansion previously recreated _agent_ids with the data
    # dtype (here float), silently turning agent ids into floats.
    assert np.issubdtype(dataset._agent_ids.dtype, np.integer)
    assert list(dataset.agent_ids) == [
        agent.unique_id for agent in dataset.active_agents
    ]


def test_numpy_agent_dataset_property_cleanup_on_close():
    """Test that properties are removed from agent class on close."""

    class MyAgent(Agent):
        pass

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.dataset = NumpyAgentDataSet(
                "test", MyAgent, fields="value", dtype=float
            )
            self.data_registry.add_dataset(self.dataset)

    model = MyModel()

    # Property should exist
    assert hasattr(MyAgent, "value")
    assert isinstance(getattr(MyAgent.__class__, "value", None), property) or hasattr(
        MyAgent, "value"
    )

    model.dataset.close()

    # Property should be removed
    assert not hasattr(MyAgent, "value")


def test_numpy_agent_dataset_is_isolated_per_model():
    """Agents of different models never share NumpyAgentDataSet storage."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    def make_model(seed, value):
        model = Model(rng=seed)
        model.data_registry.track_agents_numpy(MyAgent, "test", "value", n=2)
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

    # closing one model's datasets must not detach the accessors of another
    model_1.data_registry.close()
    next(iter(model_2.agents)).value = 3.0
    assert sorted(model_2.data_registry["test"].data[:, 0].tolist()) == [
        3.0,
        99.0,
        99.0,
    ]


def test_numpy_agent_dataset_field_order_per_model():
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
        model.data_registry.track_agents_numpy(Forager, "state", fields=fields)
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
    assert first.data_registry["state"].data.tolist() == [[11.0, 20.0]]
    assert second.data_registry["state"].data.tolist() == [[41.0, 30.0]]
    assert (forager_1.energy, forager_1.wealth) == (11.0, 20.0)
    assert (forager_2.energy, forager_2.wealth) == (30.0, 41.0)


def test_numpy_agent_dataset_in_a_model_that_does_not_track_the_class():
    """A model that does not track an agent class is unaffected by one that does."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    tracking = Model(rng=1)
    dataset = tracking.data_registry.track_agents_numpy(Cow, "cows", "energy")
    Cow(tracking, 4.0)

    # the class has the accessor, but these agents are in no dataset
    other = Model(rng=2)
    cow = Cow(other, 7.0)
    assert cow.energy == 7.0
    cow.energy = 8.0
    assert cow.energy == 8.0
    cow.remove()

    # a model tracking the class under another name has its own dataset
    renamed = Model(rng=3)
    herd = renamed.data_registry.track_agents_numpy(Cow, "herd", "energy")
    Cow(renamed, 5.0)
    assert herd.data[:, 0].tolist() == [5.0]

    # the first model is unaffected
    Cow(tracking, 6.0)
    assert dataset.data[:, 0].tolist() == [4.0, 6.0]


def test_numpy_agent_dataset_refuses_agents_that_already_exist():
    """A dataset is refused if the model already has agents of its class."""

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
            model.data_registry.track_agents_numpy(Sheep, "sheep", "energy")

        # nothing changed: no dataset, no accessor, and the agents still work
        assert "sheep" not in model.data_registry
        assert "energy" not in Sheep.__dict__
        assert flock[0].energy == 4.0
        flock[0].remove()
        assert len(model.agents) == 2


def test_numpy_agent_dataset_refuses_a_subclass_of_the_tracked_class():
    """An instance of a subclass is refused, since it would be missing from the dataset."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    class Calf(Cow):
        pass

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows", "energy")
    Cow(model, 4.0)
    with pytest.raises(RuntimeError, match="subclass of Cow"):
        Calf(model, 1.0)

    # the refused agent is not left behind in the model
    assert len(model.agents) == 1
    assert dataset.data[:, 0].tolist() == [4.0]

    # refused again on a second attempt
    with pytest.raises(RuntimeError, match="subclass of Cow"):
        Calf(model, 1.0)

    # tracking the subclass as well makes it work
    calves = model.data_registry.track_agents_numpy(Calf, "calves", "energy")
    Calf(model, 1.0)
    assert calves.data[:, 0].tolist() == [1.0]


def test_numpy_agent_dataset_checks_classes_again_after_a_new_dataset():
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
    model.data_registry.track_agents_numpy(Plant, "plants", "size")
    Dog(model, 1.0).remove()  # checked: Dog is not a subclass of Plant

    model.data_registry.track_agents_numpy(Animal, "animals", "energy")
    with pytest.raises(RuntimeError, match="subclass of Animal"):
        Dog(model, 1.0)


def test_numpy_agent_dataset_value_set_before_the_agent_joins():
    """A tracked value set before super().__init__() ends up in the dataset."""

    class Cow(Agent):
        def __init__(self, model, energy):
            self.energy = energy
            super().__init__(model)

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows", "energy")
    cow = Cow(model, 4.0)
    assert dataset.data[:, 0].tolist() == [4.0]
    assert "energy" not in cow.__dict__
    cow.energy = 5.0
    assert dataset.data[:, 0].tolist() == [5.0]


def test_numpy_agent_dataset_other_attributes_of_a_tracked_class():
    """A model tracking one attribute leaves another model's tracked attribute alone."""

    class Cow(Agent):
        def __init__(self, model, energy, weight):
            super().__init__(model)
            self.energy = energy
            self.weight = weight

    model_a = Model(rng=1)
    energy = model_a.data_registry.track_agents_numpy(Cow, "energy", "energy")
    model_b = Model(rng=2)
    weight = model_b.data_registry.track_agents_numpy(Cow, "weight", "weight")

    cow_a = Cow(model_a, 4.0, 400.0)
    cow_b = Cow(model_b, 5.0, 500.0)
    assert (cow_a.energy, cow_a.weight) == (4.0, 400.0)
    assert (cow_b.energy, cow_b.weight) == (5.0, 500.0)
    assert energy.data[:, 0].tolist() == [4.0]
    assert weight.data[:, 0].tolist() == [500.0]


def test_agent_with_a_numpy_dataset_can_be_removed_twice():
    """Removing a tracked agent twice works, as it does for any agent."""

    class Sheep(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Sheep, "sheep", "energy")
    sheep = Sheep(model, 4.0)
    sheep.remove()
    sheep.remove()
    assert len(dataset) == 0


def test_data_registry_remove_agent_skips_datasets_without_the_agent():
    """Removing an agent that is not in a dataset of its class works."""

    class Cow(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    model = Model(rng=1)
    dataset = model.data_registry.track_agents_numpy(Cow, "cows", "energy")
    cow = Cow(model, 4.0)
    dataset.remove_agent(cow)
    cow.remove()
    assert len(model.agents) == 0


def test_data_registry_keeps_its_model_after_copying():
    """A copied or unpickled registry refers to the copied model."""
    model = Model(rng=42)
    model.data_registry.track_agents_numpy(_RestoredAgent, "test", "value")
    _RestoredAgent(model, 4.0)
    assert model.data_registry.model is model

    clone = copy.deepcopy(model)
    assert clone.data_registry.model is clone

    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert restored.data_registry.model is restored

    # leave no accessor behind on the shared agent class
    for registry in (model.data_registry, clone.data_registry, restored.data_registry):
        registry.close()
    assert not hasattr(_RestoredAgent, "value")


class _RestoredAgent(Agent):
    """Module-level agent so models using it can be pickled."""

    def __init__(self, model, value):
        super().__init__(model)
        self.value = value


def test_numpy_agent_dataset_unpickle_reinstalls_accessors():
    """Unpickling a model restores the accessors, as needed in a fresh process."""
    model = Model(rng=42)
    model.data_registry.track_agents_numpy(_RestoredAgent, "test", "value")
    _RestoredAgent(model, 4.0)
    state = pickle.dumps(model)

    # closing the only dataset removes the accessor, like a fresh interpreter
    model.data_registry.close()
    assert not hasattr(_RestoredAgent, "value")

    restored = pickle.loads(state)  # noqa: S301
    assert [agent.value for agent in restored.agents] == [4.0]

    # agents created after loading are added to the restored dataset
    _RestoredAgent(restored, 7.0)
    assert sorted(agent.value for agent in restored.agents) == [4.0, 7.0]
    assert sorted(restored.data_registry["test"].data[:, 0].tolist()) == [4.0, 7.0]


def test_model_dataset():
    """Test ModelDataSet."""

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
            self.data_registry.track_model(
                self,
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
    data = model.data_registry["model_data"].data
    assert isinstance(model.data_registry["model_data"], DataSet)

    assert len(data) == 1

    model.data_registry.close()
    assert model.data_registry["model_data"]._closed
    with pytest.raises(RuntimeError):
        _ = model.data_registry["model_data"].data

    dataset = ModelDataSet("test", model, fields=["mean_value", "std_value"])
    data = dataset.data
    assert len(data) == 2
    dataset.close()
    assert dataset.model is None


def test_table_dataset():
    """Test TableDataSet."""
    dataset = TableDataSet("test", fields="test")
    assert isinstance(dataset, DataSet)
    assert dataset.fields == ["test"]

    dataset = TableDataSet("test", fields=["a", "b", "c"])
    assert dataset.fields == ["a", "b", "c"]

    dataset.add_row({"a": 1, "b": 2, "c": 99})
    dataset.add_row({"a": 3, "b": 4, "c": 5})

    with pytest.raises(ValueError):
        dataset.add_row({"a": 3, "b": 4, "c": 5, "extra": "value"})

    with pytest.raises(ValueError):
        dataset.add_row({"a": 3, "b": 4})

    assert len(dataset.data) == 2
    assert dataset.data[0] == {"a": 1, "b": 2, "c": 99}
    assert dataset.data[1] == {"a": 3, "b": 4, "c": 5}

    dataset.close()

    with pytest.raises(RuntimeError, match="has been closed"):
        dataset.add_row({"field": 2})

    with pytest.raises(RuntimeError, match="has been closed"):
        _ = dataset.data

    dataset = TableDataSet("new", fields=["a", "b", "c"])
    with pytest.raises(ValueError, match="row is empty"):
        dataset.add_row({})


def test_add_row_does_not_mutate_input():
    """add_row should not mutate the user's input."""
    dataset = TableDataSet("test", fields=["a", "b", "c"])
    row = {"a": 1, "b": 2, "c": 3}
    original = row.copy()
    dataset.add_row(row)
    assert row == original


def test_add_row_reuse_same_dict():
    """Tests for resuablity of add_row."""
    dataset = TableDataSet("t", fields=["a", "b"])

    row = {"a": 1, "b": 2}

    for i in range(1, 11):
        row["a"] = row["a"] * i
        row["b"] = row["b"] * i
        dataset.add_row(row)  # should not raise any error

    assert len(dataset.rows) == 10


def test_agent_dataset_dirty_flag():
    """Test optional manual dirty flag caching behavior in AgentDataSet."""

    class MyAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self.wealth = value

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            MyAgent.create_agents(self, 5, [1, 2, 3, 4, 5])

    model = MyModel()

    # Default behavior (no cache)
    dataset = AgentDataSet("wealth", model.agents, fields="wealth")

    first = dataset.data
    second = dataset.data

    assert first is not second
    agent = model.agents.to_list()[0]
    agent.wealth = 999

    third = dataset.data
    assert third[0]["wealth"] == 999

    dataset.close()

    # Opt-in dirty flag caching behavior
    dataset = AgentDataSet(
        "wealth_cached",
        model.agents,
        fields="wealth",
        use_dirty_flag=True,
    )

    first = dataset.data
    second = dataset.data
    assert first is second

    agent.wealth = 1234

    third = dataset.data
    assert third is first
    assert third[0]["wealth"] != 1234

    dataset.set_dirty_flag()
    fourth = dataset.data

    assert fourth is not first
    assert fourth[0]["wealth"] == 1234

    dataset.close()
    with pytest.raises(RuntimeError):
        dataset.set_dirty_flag()


@pytest.mark.parametrize(
    "method",
    ["track_agents_numpy", "create_dataset"],
)
def test_numpy_dataset_rejects_overlapping_fields(method):
    """Reject overlapping fields before constructing another dataset."""

    class Household(Agent):
        pass

    model = Model(rng=42)
    registry = model.data_registry

    financial = registry.track_agents_numpy(
        Household,
        "financial",
        fields=["wealth", "income"],
    )

    original_property = Household.wealth

    try:
        with pytest.raises(RuntimeError, match="wealth"):
            if method == "track_agents_numpy":
                registry.track_agents_numpy(
                    Household,
                    "welfare",
                    fields=["wealth", "health"],
                )
            else:
                registry.create_dataset(
                    NumpyAgentDataSet,
                    "welfare",
                    Household,
                    fields=["wealth", "health"],
                )

        assert "welfare" not in registry
        assert registry["financial"] is financial
        assert Household.wealth is original_property
        assert not hasattr(Household, "health")

        household = Household(model)
        household.wealth = 100
        household.income = 50

        household.wealth += household.income

        np.testing.assert_array_equal(financial.data, [[150, 50]])
    finally:
        registry.close()


def test_numpy_dataset_add_rejects_overlapping_fields():
    """Direct registration must also reject conflicting field ownership."""

    class Household(Agent):
        pass

    registry = DataRegistry()

    registry.track_agents_numpy(Household, "financial", fields="wealth")

    conflicting = NumpyAgentDataSet("welfare", Household, fields="wealth")

    try:
        with pytest.raises(RuntimeError, match="wealth"):
            registry.add_dataset(conflicting)

        assert "welfare" not in registry
    finally:
        conflicting.close()
        registry.close()


def test_numpy_datasets_allow_distinct_fields():
    """Separate datasets may track different fields of the same class."""

    class Household(Agent):
        pass

    model = Model(rng=42)
    registry = model.data_registry

    financial = registry.track_agents_numpy(Household, "financial", fields="wealth")

    welfare = registry.track_agents_numpy(Household, "welfare", fields="health")

    try:
        household = Household(model)
        household.wealth = 150
        household.health = 80

        np.testing.assert_array_equal(financial.data, [[150]])
        np.testing.assert_array_equal(welfare.data, [[80]])
    finally:
        registry.close()


def test_numpy_dataset_registration_requires_fields():
    """Registration without fields preserves constructor validation."""

    class Household(Agent):
        pass

    registry = DataRegistry()

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.create_dataset(
            NumpyAgentDataSet,
            "financial",
            agent_type=Household,
        )

    assert "financial" not in registry
