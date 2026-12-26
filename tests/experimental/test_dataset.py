"""Tests for experimental datasets."""

import copy
import pickle

import numpy as np
import pyarrow as pa
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentColumn,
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
    model = Model()
    model.value = 3
    registry = model.data_registry
    original = registry.create_dataset(TableDataSet, "state", fields="value")
    original.add_row({"value": 7})

    class TrackedAgent(Agent):
        value = AgentColumn(float)

    declared = TrackedAgent.__dict__["value"]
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
    assert TrackedAgent.__dict__["value"] is declared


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
    """A rejected duplicate leaves the existing NumPy dataset and columns alone."""

    class TrackedAgent(Agent):
        value = AgentColumn(int, default=0)
        other = AgentColumn(float)

    model = Model()
    registry = model.data_registry
    original = registry.track_agents_numpy(TrackedAgent, "state", fields="value")
    agent = TrackedAgent(model)
    agent.value = 7
    table = model.agent_tables[TrackedAgent]
    rows = model.agent_tables._by_class[TrackedAgent]
    original_data = table["value"]
    original_ids = original.agent_ids.copy()
    with pytest.raises(RuntimeError, match="Dataset 'state' already registered"):
        registry.track_agents_numpy(TrackedAgent, "state", fields="other")
    assert registry["state"] is original
    assert model.agent_tables[TrackedAgent] is table
    assert model.agent_tables._by_class[TrackedAgent] is rows
    assert agent.value == 7
    np.testing.assert_array_equal(table["value"], original_data)
    np.testing.assert_array_equal(original.agent_ids, original_ids)
    assert original.active_agents == [agent]
    agent.value = 9
    assert table["value"][0] == 9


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


def test_data_registry_track_empty_fields():
    """An empty fields list is rejected at registration, like fields=None."""
    model = Model(rng=42)
    Agent(model)
    registry = DataRegistry()

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_agents(model.agents, "agent_data", fields=[])
    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_model(model, "model_data", fields=[])

    assert "agent_data" not in registry
    assert "model_data" not in registry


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
    """Test NumpyAgentDataSet over declared columns."""

    class MyAgent(Agent):
        test = AgentColumn(int, default=0)
        first_attribute = AgentColumn(float)
        second_attribute = AgentColumn(float)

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
            self.dataset = NumpyAgentDataSet(
                "test", MyAgent, fields="test", tables=self.agent_tables
            )
            self.data_registry.add_dataset(self.dataset)
            MyAgent.create_agents(self, n, self.rng.integers(0, 10, size=n))

    n = 150
    model = MyModel(n=n)
    agents = model.agents.to_list()
    dataset = model.dataset

    assert isinstance(dataset, DataSet)

    table = model.agent_tables[MyAgent]
    values = table["test"]
    assert values.dtype == np.int64
    assert values.shape == (n,)
    assert dataset.active_agents == agents
    assert dataset.agent_ids.tolist() == [agent.unique_id for agent in agents]
    assert values.tolist() == [agent.test for agent in agents]

    my_data = model.data_registry.get("my_data")
    assert len(my_data) == n

    # the table gives a new array each time
    a = table["first_attribute"]
    a[:] = -1.0
    assert np.all(table["first_attribute"] != -1)

    # all declared columns when no fields are given, in declaration order
    everything = model.data_registry.track_agents_numpy(MyAgent, "everything")
    assert everything._attributes == ["test", "first_attribute", "second_attribute"]

    dataset.close()
    assert dataset._closed
    with pytest.raises(RuntimeError, match="DataSet 'test' has been closed"):
        _ = dataset.agent_ids
    with pytest.raises(RuntimeError, match="DataSet 'test' has been closed"):
        _ = dataset.active_agents
    with pytest.raises(RuntimeError, match="DataSet 'test' has been closed"):
        dataset.take_snapshot(0)
    dataset.close()

    # closing a dataset leaves the agents' columns in place
    assert agents[0].test == values[0]
    assert len(my_data) == n

    with pytest.raises(ValueError, match="'other' not declared as AgentColumn"):
        NumpyAgentDataSet("test", MyAgent, fields="other", tables=model.agent_tables)


def test_numpy_agent_dataset_remove_agent():
    """Removing an agent fills its row with the last row (swap-with-last)."""

    class MyAgent(Agent):
        value = AgentColumn(float)

        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    def make_model():
        model = Model()
        model.data_registry.track_agents_numpy(MyAgent, "test", "value")
        MyAgent.create_agents(model, 5, [0.0, 1.0, 2.0, 3.0, 4.0])
        return model, model.data_registry["test"], model.agents.to_list()

    model, dataset, agents = make_model()
    assert len(dataset) == 5

    agent_to_remove = agents[1]
    last_agent = agents[4]
    agent_to_remove.remove()

    assert len(dataset) == 4
    assert model.agent_tables[MyAgent]["value"].tolist() == [0.0, 4.0, 2.0, 3.0]
    assert dataset.active_agents == [agents[0], last_agent, agents[2], agents[3]]
    assert dataset.agent_ids.tolist() == [
        agent.unique_id for agent in dataset.active_agents
    ]
    assert last_agent.value == 4.0

    with pytest.raises(ValueError, match="has no row in _ClassTable"):
        model.agent_tables._by_class[MyAgent].remove(agent_to_remove)

    # removing the last agent leaves the other rows in place
    model, dataset, agents = make_model()
    agents[4].remove()
    assert model.agent_tables[MyAgent]["value"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_numpy_agent_dataset_closing_leaves_the_class_unchanged():
    """Closing a dataset or a registry never changes the agent class."""

    class MyAgent(Agent):
        value = AgentColumn(float)

    declared = MyAgent.__dict__["value"]
    model = Model()
    dataset = model.data_registry.track_agents_numpy(MyAgent, "test", "value")
    agent = MyAgent(model)
    agent.value = 2.0

    dataset.close()
    assert MyAgent.__dict__["value"] is declared
    assert agent.value == 2.0

    model.data_registry.close()
    assert MyAgent.__dict__["value"] is declared
    assert agent.value == 2.0


def test_numpy_agent_dataset_is_isolated_per_model():
    """Agents of different models never share column storage."""

    class MyAgent(Agent):
        value = AgentColumn(float)

        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    def make_model(seed, value):
        model = Model(rng=seed)
        model.data_registry.track_agents_numpy(MyAgent, "test", "value")
        for _ in range(3):
            MyAgent(model, value)
        return model

    model_1 = make_model(1, 10.0)
    model_2 = make_model(2, 99.0)
    assert [agent.value for agent in model_1.agents] == [10.0, 10.0, 10.0]

    for agent in model_1.agents:
        agent.value = 0.0
    assert [agent.value for agent in model_2.agents] == [99.0, 99.0, 99.0]

    # closing one model's registry does not affect another model
    model_1.data_registry.close()
    next(iter(model_2.agents)).value = 3.0
    assert sorted(model_2.agent_tables[MyAgent]["value"].tolist()) == [
        3.0,
        99.0,
        99.0,
    ]


def test_numpy_agent_dataset_in_a_model_without_a_dataset():
    """Agents with declared columns work in a model that tracks nothing."""

    class Cow(Agent):
        energy = AgentColumn(float)

        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    tracking = Model(rng=1)
    dataset = tracking.data_registry.track_agents_numpy(Cow, "cows", "energy")
    Cow(tracking, 4.0)

    other = Model(rng=2)
    cow = Cow(other, 7.0)
    assert cow.energy == 7.0
    cow.energy = 8.0
    assert cow.energy == 8.0
    cow.remove()
    assert cow.energy == 8.0

    # a model tracking the class under another name has its own dataset
    renamed = Model(rng=3)
    herd = renamed.data_registry.track_agents_numpy(Cow, "herd", "energy")
    Cow(renamed, 5.0)
    assert renamed.agent_tables[Cow]["energy"].tolist() == [5.0]
    assert herd.take_snapshot(0).column("energy").to_pylist() == [5.0]

    # the first model is unaffected
    Cow(tracking, 6.0)
    assert tracking.agent_tables[Cow]["energy"].tolist() == [4.0, 6.0]
    assert dataset.agent_ids.tolist() == [1, 2]


def test_numpy_agent_dataset_other_attributes_of_a_tracked_class():
    """Models selecting different columns of a class each see their own selection."""

    class Cow(Agent):
        energy = AgentColumn(float)
        weight = AgentColumn(float)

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
    assert energy.take_snapshot(0).column("energy").to_pylist() == [4.0]
    assert weight.take_snapshot(0).column("weight").to_pylist() == [500.0]
    assert energy.columns == ["unique_id", "energy"]
    assert weight.columns == ["unique_id", "weight"]


def test_agent_tables_remove_of_an_agent_without_a_row():
    """The model's tables ignore an agent that no longer has a row."""

    class Cow(Agent):
        energy = AgentColumn(float)

    model = Model(rng=1)
    cow = Cow(model)
    model.agent_tables._remove(cow)
    assert len(model.agent_tables[Cow]) == 0
    model.agent_tables._remove(cow)  # no row any more: nothing to do
    cow.remove()
    assert len(model.agents) == 0


def test_track_agents_numpy_needs_the_registry_of_a_model():
    """The columns are stored on the model, so a registry on its own can't give them."""

    class Cow(Agent):
        energy = AgentColumn(float)

    with pytest.raises(
        ValueError, match=r"track_agents_numpy\(\) needs the registry of a model"
    ):
        DataRegistry().track_agents_numpy(Cow, "cows")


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
    assert [agent.value for agent in restored.agents] == [4.0]


class _RestoredAgent(Agent):
    """Module-level agent so models using it can be pickled."""

    value = AgentColumn(float)

    def __init__(self, model, value):
        super().__init__(model)
        self.value = value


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


class _ProtocolDataSet:
    """A dataset that implements the DataSet protocol without BaseDataSet."""

    name = "custom"

    def take_snapshot(self, time):
        return None

    def close(self):
        pass

    def record(self, recorder, policy=None):
        return self


class _ProtocolDataSetWithSchema(_ProtocolDataSet):
    """The same dataset, with the schema a recorder needs."""

    @property
    def schema(self):
        return pa.schema([pa.field("x", pa.float64())])


def test_dataset_protocol_requires_a_schema():
    """A recorder reads the schema, so the protocol includes it."""
    assert not isinstance(_ProtocolDataSet(), DataSet)
    assert isinstance(_ProtocolDataSetWithSchema(), DataSet)
