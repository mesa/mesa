"""Tests for experimental states."""

import copy
import pickle

import numpy as np
import pyarrow as pa
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentColumn,
    AgentState,
    ModelState,
    NumpyAgentState,
    Recorder,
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
    registry = model.states
    original = registry.track_table("state", fields="value", clear_schedule=None)
    original.add_row({"value": 7})

    class TrackedAgent(Agent):
        value = AgentColumn(float)

    declared = TrackedAgent.__dict__["value"]
    calls = {
        "create_state": lambda: registry.create_state(
            TableState, "state", fields="value", clear_schedule=None
        ),
        "track_table": lambda: registry.track_table(
            "state", fields="value", clear_schedule=None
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
    assert TrackedAgent.__dict__["value"] is declared


def test_state_registry_duplicate_does_not_construct_state():
    """Reject a duplicate before its constructor can have any side effects."""
    registry = StateRegistry(Model())
    original = registry.track_table("state", fields="value", clear_schedule=None)

    def unexpected_constructor(*args, **kwargs):
        pytest.fail("a duplicate state must not be constructed")

    with pytest.raises(RuntimeError, match="State 'state' already registered"):
        registry.create_state(unexpected_constructor, "state", fields="value")
    assert registry["state"] is original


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
    """An empty fields list is rejected at registration."""
    model = Model(rng=42)
    Agent(model)
    registry = StateRegistry(model)

    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_agents(model.agents, "agent_data", fields=[])
    with pytest.raises(ValueError, match="please pass one or more fields to collect"):
        registry.track_model("model_data", fields=[])

    assert "agent_data" not in registry
    assert "model_data" not in registry


def test_state_registry_fields_is_keyword_only():
    """Fields needs a keyword, and only track_agents_numpy can do without it."""
    model = Model(rng=42)
    calls = [
        (model.states.track_agents, (model.agents, "state"), {}),
        (model.states.track_model, ("state",), {}),
        (model.states.track_table, ("state",), {"clear_schedule": None}),
    ]
    for track, args, kwargs in calls:
        with pytest.raises(TypeError, match="positional argument"):
            track(*args, "value", **kwargs)
        with pytest.raises(TypeError, match="'fields'"):
            track(*args, **kwargs)
    with pytest.raises(TypeError, match="positional argument"):
        model.states.track_agents_numpy(Agent, "state", "value")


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


@pytest.mark.parametrize("case", ["one class", "subclass", "no columns", "other dtype"])
def test_agent_state_with_agent_columns(case):
    """Fields in an AgentColumn are recorded with the values of the agents."""

    class Animal(Agent):
        energy = AgentColumn(float)
        age = AgentColumn(int, default=0)

        def __init__(self, model):
            super().__init__(model)
            self.energy = self.random.choice([1.5, 2.5, np.nan])
            self.age = self.random.randrange(9)
            self.name = f"animal {self.unique_id}"

    class Wolf(Animal):
        pack = AgentColumn(int, default=1)

    class Tree(Agent):
        energy, age, name = 0.5, 3, "tree"

    class Robot(Agent):
        energy = AgentColumn(np.float32, default=0.1)
        age = AgentColumn(np.int8, default=1)
        name = "robot"

    model = Model(rng=42)
    Animal.create_agents(model, 10)
    second = {"subclass": Wolf, "no columns": Tree, "other dtype": Robot}
    second.get(case, Animal).create_agents(model, 10)
    agents = model.agents.shuffle().select(lambda agent: agent.unique_id % 3)
    state = AgentState("agents", agents, fields=["energy", "name", "age"])

    removed = agents.to_list()[0]  # it stays in the set, without a row
    for _ in range(2):
        snapshot = state.take_snapshot(model.time).to_pydict()
        for field in state.columns:
            values = [getattr(agent, field) for agent in agents]
            assert snapshot[field] == [None if v != v else v for v in values]
        removed.remove()


def test_numpy_agent_state():
    """Test NumpyAgentState over declared columns."""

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
            self.states.track_agents_numpy(
                MyAgent, "my_data", fields=["first_attribute", "second_attribute"]
            )
            self.state = NumpyAgentState(
                "test", MyAgent, fields="test", tables=self.agent_tables
            )
            self.states.add_state(self.state)
            MyAgent.create_agents(self, n, self.rng.integers(0, 10, size=n))

    n = 150
    model = MyModel(n=n)
    agents = model.agents.to_list()
    state = model.state

    assert isinstance(state, State)

    table = model.agent_tables[MyAgent]
    values = table["test"]
    assert values.dtype == np.int64
    assert values.shape == (n,)
    assert state.active_agents == agents
    assert state.agent_ids.tolist() == [agent.unique_id for agent in agents]
    assert values.tolist() == [agent.test for agent in agents]

    my_data = model.states.get("my_data")
    assert len(my_data) == n

    # the table gives a new array each time
    a = table["first_attribute"]
    a[:] = -1.0
    assert np.all(table["first_attribute"] != -1)

    # all declared columns when no fields are given, in declaration order
    everything = model.states.track_agents_numpy(MyAgent, "everything")
    assert everything._attributes == ["test", "first_attribute", "second_attribute"]

    state.close()
    assert state._closed
    with pytest.raises(RuntimeError, match="State 'test' has been closed"):
        _ = state.agent_ids
    with pytest.raises(RuntimeError, match="State 'test' has been closed"):
        _ = state.active_agents
    with pytest.raises(RuntimeError, match="State 'test' has been closed"):
        state.take_snapshot(0)
    state.close()

    # closing a state leaves the agents' columns in place
    assert agents[0].test == values[0]
    assert len(my_data) == n

    with pytest.raises(ValueError, match="'other' not declared as AgentColumn"):
        NumpyAgentState("test", MyAgent, fields="other", tables=model.agent_tables)


def test_numpy_agent_state_remove_agent():
    """Removing an agent fills its row with the last row (swap-with-last)."""

    class MyAgent(Agent):
        value = AgentColumn(float)

        def __init__(self, model, value):
            super().__init__(model)
            self.value = value

    def make_model():
        model = Model()
        model.states.track_agents_numpy(MyAgent, "test", fields="value")
        MyAgent.create_agents(model, 5, [0.0, 1.0, 2.0, 3.0, 4.0])
        return model, model.states["test"], model.agents.to_list()

    model, state, agents = make_model()
    assert len(state) == 5

    agent_to_remove = agents[1]
    last_agent = agents[4]
    agent_to_remove.remove()

    assert len(state) == 4
    assert model.agent_tables[MyAgent]["value"].tolist() == [0.0, 4.0, 2.0, 3.0]
    assert state.active_agents == [agents[0], last_agent, agents[2], agents[3]]
    assert state.agent_ids.tolist() == [
        agent.unique_id for agent in state.active_agents
    ]
    assert last_agent.value == 4.0

    with pytest.raises(ValueError, match="has no row in _ClassTable"):
        model.agent_tables._by_class[MyAgent].remove(agent_to_remove)

    # removing the last agent leaves the other rows in place
    model, state, agents = make_model()
    agents[4].remove()
    assert model.agent_tables[MyAgent]["value"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_numpy_agent_state_in_a_model_without_a_state():
    """Agents with declared columns work in a model that tracks nothing."""

    class Cow(Agent):
        energy = AgentColumn(float)

        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    tracking = Model(rng=1)
    state = tracking.states.track_agents_numpy(Cow, "cows", fields="energy")
    Cow(tracking, 4.0)

    other = Model(rng=2)
    cow = Cow(other, 7.0)
    assert cow.energy == 7.0
    cow.energy = 8.0
    assert cow.energy == 8.0
    cow.remove()
    assert cow.energy == 8.0

    # a model tracking the class under another name has its own state
    renamed = Model(rng=3)
    herd = renamed.states.track_agents_numpy(Cow, "herd", fields="energy")
    Cow(renamed, 5.0)
    assert renamed.agent_tables[Cow]["energy"].tolist() == [5.0]
    assert herd.take_snapshot(0).column("energy").to_pylist() == [5.0]

    # the first model is unaffected
    Cow(tracking, 6.0)
    assert tracking.agent_tables[Cow]["energy"].tolist() == [4.0, 6.0]
    assert state.agent_ids.tolist() == [1, 2]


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


def test_state_registry_keeps_its_model_after_copying():
    """A copied or unpickled registry refers to the copied model."""
    model = Model(rng=42)
    model.states.track_agents_numpy(_RestoredAgent, "test", fields="value")
    _RestoredAgent(model, 4.0)
    assert model.states.model is model

    clone = copy.deepcopy(model)
    assert clone.states.model is clone

    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert restored.states.model is restored
    assert [agent.value for agent in restored.agents] == [4.0]


class _RestoredAgent(Agent):
    """Module-level agent so models using it can be pickled."""

    value = AgentColumn(float)

    def __init__(self, model, value):
        super().__init__(model)
        self.value = value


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
    table = TableState("stock", fields=["item", "amount"], clear_schedule=None)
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
        TableState("table", fields="value")
    with pytest.raises(TypeError, match="clear_schedule"):
        model.states.track_table("table", fields="value")
    with pytest.raises(TypeError, match="clear_schedule must be a Schedule"):
        model.states.track_table("table", fields="value", clear_schedule="weekly")
    assert "table" not in model.states


def test_table_cannot_be_cleared_from_a_time_in_the_past():
    """The start is checked when the table is made, and its name is then still free."""
    model = Model()
    model.run_until(2)
    with pytest.raises(ValueError, match="in the past"):
        model.states.track_table(
            "table", fields="value", clear_schedule=Schedule(start=1)
        )
    model.states.track_table("table", fields="value", clear_schedule=Schedule())


def _run_clock(schedule, times, until):
    """Return which rows are in a table at each time at which one is added."""
    model = Model(rng=1)
    model._default_schedule.pause()
    seen = []
    table = model.states.track_table("table", fields="added", clear_schedule=schedule)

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
            Schedule(interval=lambda model, time: 1 if time < 1 else 2),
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


def test_table_that_is_made_later_is_cleared_when_it_is_recorded():
    """Without a start, clearing and recording both begin at the current time."""

    class Counter(Model):
        def step(self):
            if "table" in self.states:
                self.states["table"].add_row({"added": self.time})

    model = Counter(rng=1)
    model.run_until(7)
    table = model.states.track_table("table", fields="added", clear_schedule=5)
    dataset = Recorder(model).record(table, schedule=5)
    model.run_until(20)

    rows = dataset.to_pandas()
    assert rows["time"].tolist() == [12] * 5 + [17] * 5
    assert rows["added"].tolist() == list(range(8, 18))


@pytest.mark.parametrize(
    "copier",
    [copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj))],  # noqa: S301
)
def test_schedule_of_a_table_continues_in_a_copy(copier):
    """A copied model clears its own table, at the same times."""
    model = Model(rng=1)
    model.states.track_table(
        "table", fields="added", clear_schedule=Schedule(interval=3)
    )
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
            "good",
            fields="value",
            clear_schedule=Schedule(interval=lambda model, time: 1),
        ),
        model.states.track_table(
            "bad",
            fields="value",
            clear_schedule=Schedule(interval=lambda model, time: intervals.pop(0)),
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

    def find_interval(model, time):
        calls.append(time)
        return 1

    model.states.track_table(
        "table",
        fields="value",
        clear_schedule=Schedule(interval=find_interval, count=3),
    )
    model.run_until(10)
    assert calls == [0, 1]


def test_clear_interval_from_a_function_does_not_drift():
    """Adding 0.1 many times gives the same times as a fixed interval."""
    model = Model(rng=1)
    table = model.states.track_table(
        "table",
        fields="value",
        clear_schedule=Schedule(interval=lambda model, time: 0.1),
    )
    model.run_until(100)
    assert table._next_clear.time == 100


def test_closed_table_is_not_cleared():
    """A run can go on after its table, or all states, have been closed."""
    model = Model(rng=1)
    for name in ("first", "second"):
        model.states.track_table(name, fields="value", clear_schedule=Schedule())
    model.states["first"].close()
    model.run_for(2)
    model.states.close()
    model.run_for(2)
    assert model.time == 4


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
