"""Agent.py related tests."""

import array
import collections
import collections.abc
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from mesa.agent import Agent
from mesa.agentset import AgentSet
from mesa.discrete_space import CellAgent, FixedAgent, OrthogonalMooreGrid
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent
from mesa.experimental.data_collection import AgentColumn
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model


class AgentTest(Agent):
    """Agent class for testing."""

    def get_unique_identifier(self):
        """Return unique identifier for this agent."""
        return self.unique_id


def test_agent_removal():
    """Test agent removal."""
    model = Model()
    agent = AgentTest(model)
    # Check if the agent is added
    assert agent in model.agents

    agent.remove()
    # Check if the agent is removed
    assert agent not in model.agents


def test_agent_rng():
    """Test whether agent.random and agent.rng are equal to model.random and model.rng."""
    model = Model(rng=42)
    agent = Agent(model)
    assert agent.random is model.random
    assert agent.rng is model.rng


def test_agent_create():
    """Test create agent factory method."""
    # Fast Path (No args/kwargs)
    model = Model()
    n = 10
    fast_agents = Agent.create_agents(model, n)

    assert len(fast_agents) == n
    assert all(isinstance(a, Agent) for a in fast_agents)
    assert all(a.model is model for a in fast_agents)

    # Standard Path (With args/kwargs)
    class TestAgent(Agent):
        def __init__(self, model, attr, def_attr, a=0, b=0):
            super().__init__(model)
            self.some_attribute = attr
            self.some_default_value = def_attr
            self.a = a
            self.b = b

    model = Model(rng=42)
    n = 10
    some_attribute = model.rng.random(n)
    a = tuple([model.random.random() for _ in range(n)])
    TestAgent.create_agents(model, n, some_attribute, 5, a=a, b=7)

    for agent, value, a_i in zip(model.agents, some_attribute, a):
        assert agent.some_attribute == value
        assert agent.some_default_value == 5
        assert agent.a == a_i
        assert agent.b == 7


class _ValueAgent(Agent):
    """Agent that just records the values it was created with."""

    def __init__(self, model, value=None, name=None):
        """Store the per-agent values."""
        super().__init__(model)
        self.value = value
        self.name = name


@pytest.mark.parametrize(
    "make_sequence",
    [
        pytest.param(lambda n: list(range(n)), id="list"),
        pytest.param(lambda n: tuple(range(n)), id="tuple"),
        pytest.param(range, id="range"),
        pytest.param(lambda n: collections.deque(range(n)), id="deque"),
        pytest.param(lambda n: array.array("i", range(n)), id="array"),
        pytest.param(np.arange, id="ndarray"),
        pytest.param(lambda n: pd.Series(range(n)), id="series"),
        pytest.param(lambda n: pd.Index(range(n)), id="index"),
        pytest.param(lambda n: pd.array(range(n)), id="pandas-array"),
        pytest.param(lambda n: pd.Categorical(range(n)), id="categorical"),
    ],
)
def test_create_agents_spreads_any_sized_sequence(make_sequence):
    """Any sized, ordered sequence of length n is one value per agent."""
    model = Model(rng=42)
    n = 4

    _ValueAgent.create_agents(model, n, value=make_sequence(n))

    values = [agent.value for agent in model.agents]
    # One element each, not the whole sequence (pandas arrays compare truthy)
    assert all(np.ndim(value) == 0 for value in values)
    assert values == list(range(n))


@pytest.mark.parametrize(
    "make_sequence",
    [
        pytest.param(range, id="range"),
        pytest.param(lambda n: collections.deque(range(n)), id="deque"),
        pytest.param(lambda n: array.array("i", range(n)), id="array"),
        pytest.param(lambda n: pd.Index(range(n)), id="index"),
        pytest.param(lambda n: pd.array(range(n)), id="pandas-array"),
    ],
)
def test_create_agents_rejects_any_wrong_length_sequence(make_sequence):
    """A length mismatch must raise whatever sequence type carries it."""
    model = Model(rng=42)

    with pytest.raises(ValueError, match="does not match the number of agents"):
        _ValueAgent.create_agents(model, 4, value=make_sequence(3))


def test_create_agents_spreads_a_string_column():
    """A string column's values give each agent its own string, as in pandas 3."""
    model = Model(rng=42)
    names = pd.array(["Ann", "Bob", "Cy"], dtype="string")

    _ValueAgent.create_agents(model, 3, value=names)

    assert [str(agent.value) for agent in model.agents] == ["Ann", "Bob", "Cy"]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("abcd", id="str"),
        pytest.param(b"abcd", id="bytes"),
        pytest.param(collections.UserString("abcd"), id="userstring"),
        pytest.param({0, 1, 2, 3}, id="set"),
        pytest.param({"a": 1}, id="dict"),
        pytest.param(7, id="int"),
    ],
)
def test_create_agents_broadcasts_scalars_and_unordered_values(value):
    """Strings, bytes and unordered containers are one value for everyone."""
    model = Model(rng=42)
    n = 4

    _ValueAgent.create_agents(model, n, value=value)

    values = [agent.value for agent in model.agents]
    assert values == [value] * n
    assert len({id(v) for v in values}) == 1


class _OrderedSet(collections.abc.Set, collections.abc.Sequence):
    """A container that is both a Set and a Sequence, as AgentSet is."""

    def __init__(self, items):
        self._items = list(items)

    def __contains__(self, item):
        return item in self._items

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def test_create_agents_broadcasts_an_ordered_set():
    """A Set is shared with every agent even when it is also a Sequence.

    A set is a group to hand over whole, not a row of per-agent values, so it
    is broadcast whatever order it carries.
    """
    ordered = _OrderedSet([0, 1, 2])
    assert isinstance(ordered, collections.abc.Sequence)
    assert isinstance(ordered, collections.abc.Set)

    for n in (3, 5):
        model = Model(rng=42)
        _ValueAgent.create_agents(model, n, value=ordered)
        values = [agent.value for agent in model.agents]
        assert values == [ordered] * n


def test_create_agents_broadcasts_an_agentset():
    """An AgentSet is a Set, and lists Sequence among its own bases.

    Passing a team or a set of neighbours to every agent must keep working, at
    any length, rather than handing out one member each or raising.
    """
    model = Model(rng=42)
    members = [AgentTest(model) for _ in range(3)]
    team = AgentSet(members, random=model.random)
    assert isinstance(team, collections.abc.Sequence)
    assert isinstance(team, collections.abc.Set)

    for n in (3, 5):
        inner = Model(rng=42)
        _ValueAgent.create_agents(inner, n, value=team)
        values = [agent.value for agent in inner.agents]
        assert values == [team] * n
        assert len({id(v) for v in values}) == 1


def test_agentset_set_broadcasts_an_agentset():
    """AgentSet.set must share a group too, not spread its members."""
    model = Model(rng=42)
    _ValueAgent.create_agents(model, 4)
    team = AgentSet([AgentTest(model) for _ in range(3)], random=model.random)

    model.agents_by_type[_ValueAgent].set("value", team)

    values = [agent.value for agent in model.agents_by_type[_ValueAgent]]
    assert len({id(v) for v in values}) == 1


def test_agent_create_with_pandas():
    """Test create_agents with pandas Series to improve coverage."""

    class TestAgent(Agent):
        def __init__(self, model, series_attr=None, kw_series_attr=None):
            super().__init__(model)
            self.series_attr = series_attr
            self.kw_series_attr = kw_series_attr

    model = Model()
    n = 5

    # Test pandas Series as positional argument (should hit pandas detection logic)
    series_data = pd.Series([10, 20, 30, 40, 50])
    agents = TestAgent.create_agents(model, n, series_data)
    for i, agent in enumerate(agents):
        assert agent.series_attr == series_data.iloc[i]

    # Test pandas Series as keyword argument
    kw_series_data = pd.Series([100, 200, 300, 400, 500])
    agents = TestAgent.create_agents(model, n, kw_series_attr=kw_series_data)
    for i, agent in enumerate(agents):
        assert agent.kw_series_attr == kw_series_data.iloc[i]

    # A sequence whose length does not match n now raises instead of
    # broadcasting the whole sequence to every agent.
    short_series = pd.Series([1, 2])  # length 2, but n=5
    with pytest.raises(ValueError, match="does not match the number of agents"):
        TestAgent.create_agents(model, n, short_series)


def test_agent_from_dataframe():
    """Test create_agents from a pandas DataFrame."""

    class TestAgent(Agent):
        def __init__(
            self,
            model,
            value=None,
            list_attr=None,
            tuple_attr=None,
            df_value=None,
            extra_attr=None,
        ):
            super().__init__(model)
            self.value = value
            self.list_attr = list_attr
            self.tuple_attr = tuple_attr
            self.df_value = df_value
            self.extra_attr = extra_attr

    model = Model()
    n = 5
    data = {
        "value": range(n),
        "list_attr": [[i] for i in range(n)],
        "df_value": [f"df_{i}" for i in range(n)],
        "tuple_attr": [(1, 2)] * n,
    }
    df = pd.DataFrame(data)

    # Test with constant (non-sequence) override via **kwargs
    agents = TestAgent.from_dataframe(model, df, extra_attr=5)

    assert len(agents) == n
    for i, agent in enumerate(agents):
        assert agent.value == i
        assert agent.list_attr == [i]
        assert agent.df_value == f"df_{i}"
        assert agent.tuple_attr == (1, 2)
        assert agent.extra_attr == 5

    # kwargs should override DataFrame columns on key collision
    agents = TestAgent.from_dataframe(model, df, value=999)
    assert all(a.value == 999 for a in agents)

    # empty DataFrame should create an empty AgentSet
    empty_df = pd.DataFrame(columns=list(df.columns))
    agents = TestAgent.from_dataframe(model, empty_df, extra_attr=5)
    assert len(agents) == 0

    # DataFrame index should be ignored
    df_with_index = df.copy()
    df_with_index.index = range(100, 100 + n)
    agents = TestAgent.from_dataframe(model, df_with_index, extra_attr=5)
    assert [a.value for a in agents] == list(range(n))


@pytest.mark.parametrize(
    "sequence",
    [
        pytest.param([1, 2, 3], id="list"),
        pytest.param((1, 2, 3), id="tuple"),
        pytest.param(range(3), id="range"),
        pytest.param(collections.deque([1, 2, 3]), id="deque"),
        pytest.param(array.array("i", [1, 2, 3]), id="array"),
        pytest.param(np.array([1, 2, 3]), id="ndarray"),
        pytest.param(pd.Series([1, 2, 3]), id="series"),
        pytest.param(pd.Index([1, 2, 3]), id="index"),
        pytest.param(pd.array([1, 2, 3]), id="pandas-array"),
        pytest.param(pd.Categorical([1, 2, 3]), id="categorical"),
    ],
)
def test_from_dataframe_rejects_sequence_kwargs(sequence):
    """Per-agent values belong in the DataFrame, whatever sequence type holds them."""
    df = pd.DataFrame({"name": ["Ann", "Bob", "Cy"]})

    with pytest.raises(TypeError, match="does not support sequence data in kwargs"):
        _ValueAgent.from_dataframe(Model(rng=42), df, value=sequence)


@pytest.mark.parametrize(
    "make_value",
    [
        pytest.param(lambda model: "abc", id="str"),
        pytest.param(lambda model: {1, 2, 3}, id="set"),
        pytest.param(lambda model: AgentSet([], random=model.random), id="agentset"),
    ],
)
def test_from_dataframe_shares_non_sequence_kwargs(make_value):
    """Strings and sets, including an AgentSet, are one value for every agent."""
    model = Model(rng=42)
    value = make_value(model)

    agents = _ValueAgent.from_dataframe(
        model, pd.DataFrame({"name": ["Ann", "Bob", "Cy"]}), value=value
    )

    assert len(agents) == 3
    assert all(agent.value is value for agent in agents)


def test_from_dataframe_shares_zero_dimensional_array_value():
    """An array without dimensions holds one value, so every agent gets that value."""
    df = pd.DataFrame({"name": ["Ann", "Bob", "Cy"]})

    agents = _ValueAgent.from_dataframe(Model(rng=42), df, value=np.array(5))

    assert [agent.value for agent in agents] == [5, 5, 5]
    assert not any(isinstance(agent.value, np.ndarray) for agent in agents)


class _ReservedNameAgent(Agent):
    """Stores every keyword argument, so a unique_id would replace Mesa's."""

    def __init__(self, model, **kwargs):
        super().__init__(model)
        for key, value in kwargs.items():
            setattr(self, key, value)


@pytest.mark.parametrize("name", ["model", "unique_id"])
def test_from_dataframe_rejects_reserved_column(name):
    """A column Mesa manages is refused before any agent is created."""
    model = Model(rng=42)
    df = pd.DataFrame({"value": [1, 2], name: [7, 7]})

    with pytest.raises(TypeError, match=f"does not accept '{name}'"):
        _ReservedNameAgent.from_dataframe(model, df)

    assert len(model.agents) == 0


@pytest.mark.parametrize(
    "unique_id", [pytest.param(7, id="scalar"), pytest.param([7, 8], id="sequence")]
)
def test_from_dataframe_rejects_reserved_kwarg(unique_id):
    """The reserved-name error comes first, even when the value is a sequence."""
    model = Model(rng=42)
    df = pd.DataFrame({"value": [1, 2]})

    with pytest.raises(TypeError, match="does not accept 'unique_id'"):
        _ReservedNameAgent.from_dataframe(model, df, unique_id=unique_id)

    assert len(model.agents) == 0


def test_from_dataframe_accepts_own_id_column():
    """An id under another name is kept, and Mesa still assigns unique_id."""
    df = pd.DataFrame({"person_id": [7, 7]})

    agents = _ReservedNameAgent.from_dataframe(Model(rng=42), df)

    assert [agent.person_id for agent in agents] == [7, 7]
    assert [agent.unique_id for agent in agents] == [1, 2]


def test_agent_str():
    """Test __str__ returns human-readable string."""
    model = Model()
    agent = AgentTest(model)
    assert str(agent) == f"AgentTest, agent_id = {agent.unique_id}"


def test_agent_repr():
    """Test __repr__ returns unambiguous string with agent state."""

    class Wolf(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 100
            self.energy = 50

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "Wolf" in r
    assert "id=0" in r or "id=" in r
    assert "wealth=100" in r
    assert "energy=50" in r
    assert "object at 0x" not in r


def test_agent_repr_basic():
    """Test __repr__ on basic Agent with no custom attributes."""
    model = Model()
    agent = Agent(model)

    r = repr(agent)

    assert "Agent" in r
    assert "id=" in r
    assert "model=" not in r
    assert "current_action=" not in r


def test_agent_repr_subclass():
    """Test __repr__ uses subclass name, not base Agent name."""

    class Wolf(Agent):
        pass

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "Wolf" in r
    assert str(wolf.unique_id) in r
    assert "Agent" not in r


def test_agent_repr_extensible():
    """Test that subclasses can exclude additional fields from __repr__."""

    class Wolf(Agent):
        _repr_excluded_fields: ClassVar[set[str]] = {
            "model",
            "current_action",
            "internal_cache",
        }

        def __init__(self, model):
            super().__init__(model)
            self.wealth = 100
            self.internal_cache = "secret_data"

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "wealth=100" in r
    assert "internal_cache" not in r
    assert "secret_data" not in r


def test_agent_repr_filters_mesa_fields():
    """Test that Mesa internal fields are filtered from __repr__."""

    class Wolf(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 100
            self.model = model
            self.current_action = None

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "wealth=100" in r
    assert "model=" not in r
    assert "current_action=" not in r


def test_agent_repr_filters_private_attributes():
    """Test that private attributes (starting with _) are filtered from __repr__."""

    class Wolf(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 100
            self._internal_state = "processing"
            self._cache = {"data": "sensitive"}

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "wealth=100" in r
    assert "_internal_state" not in r
    assert "_cache" not in r
    assert "processing" not in r


def test_agent_repr_with_various_types():
    """Test __repr__ with different attribute types (strings, numbers, None, lists)."""

    class Wolf(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.name = "Alpha"
            self.count = 42
            self.status = None
            self.items = [1, 2, 3]

    model = Model()
    wolf = Wolf(model)

    r = repr(wolf)

    assert "name='Alpha'" in r or 'name="Alpha"' in r
    assert "count=42" in r
    assert "status=None" in r
    assert "items=[1, 2, 3]" in r


def test_agent_remove_raises_a_keyerror_from_a_removal_handler():
    """A KeyError in an AGENT_REMOVED handler reaches the caller."""
    model = Model(rng=42)
    counts = {}

    def on_removed(message):
        agent = message.additional_kwargs["args"][0]
        counts[agent.unique_id] -= 1  # the agent was never counted

    model.observe("agents", ModelSignals.AGENT_REMOVED, on_removed)
    agent = Agent(model)

    with pytest.raises(KeyError):
        agent.remove()
    assert agent not in model.agents

    agent.remove()  # removing again is still a no-op


def test_agent_remove_cleans_up_datasets():
    """Test that remove() removes the agent from every dataset it belongs to."""

    class DatasetAgent(AgentTest):
        x = AgentColumn(float)

    model = Model()
    dataset = model.states.track_agents_numpy(DatasetAgent, "my_dataset", fields="x")

    agent = DatasetAgent(model)
    agent.x = 3.0
    assert agent in dataset.active_agents

    agent.remove()

    assert agent not in dataset.active_agents
    assert len(dataset) == 0
    assert agent.x == 3.0  # the removed agent keeps its value


def test_agent_advance_is_noop():
    """Test that advance() is a no-op."""
    model = Model()
    agent = AgentTest(model)
    assert agent.advance() is None


def test_agent_repr_self_reference():
    """Agent repr handles references to itself."""
    model = Model(rng=42)
    agent = Agent(model)
    agent.friend = agent

    assert repr(agent) == "<Agent id=1 friend=...>"


def test_agent_repr_mutual_reference():
    """Agent repr handles circular references between agents."""
    model = Model(rng=42)
    first = Agent(model)
    second = Agent(model)

    first.friend = second
    second.friend = first

    assert repr(first) == "<Agent id=1 friend=<Agent id=2>>"
    assert repr(second) == "<Agent id=2 friend=<Agent id=1>>"


def test_agent_repr_agents_holding_their_neighbors():
    """Agents inside another agent's repr are shown by id only."""
    model = Model(rng=42)
    agents = [Agent(model) for _ in range(6)]
    for agent in agents:
        agent.neighbors = [other for other in agents if other is not agent]

    assert repr(agents[0]) == (
        "<Agent id=1 neighbors=[<Agent id=2>, <Agent id=3>, <Agent id=4>, "
        "<Agent id=5>, <Agent id=6>]>"
    )


def test_agent_repr_non_recursive_reference():
    """Agent repr preserves ordinary references."""
    model = Model(rng=42)
    first = Agent(model)
    second = Agent(model)
    first.friend = second

    assert repr(first) == "<Agent id=1 friend=<Agent id=2>>"


@pytest.mark.parametrize(
    "agent_cls", [Agent, CellAgent, FixedAgent, ContinuousSpaceAgent]
)
def test_remove_cleans_up_when_removal_handler_raises(agent_cls):
    """Removal handler failures must not strand deregistered agents."""

    class TestAgent(agent_cls):
        x = AgentColumn(float)

    model = Model(rng=42)
    dataset = model.states.track_agents_numpy(TestAgent, "tracked_agents", fields="x")
    space = None

    if agent_cls is ContinuousSpaceAgent:
        space = ContinuousSpace([[0, 1], [0, 1]], random=model.random)
        agent = TestAgent(model, space, position=(0.5, 0.5))
    else:
        agent = TestAgent(model)
        if agent_cls is not Agent:
            space = OrthogonalMooreGrid((2, 2), random=model.random)
            agent.cell = space[0, 0]

    def on_removed(message):
        raise KeyError("missing cache entry")

    model.observe("agents", ModelSignals.AGENT_REMOVED, on_removed)

    with pytest.raises(KeyError, match="missing cache entry"):
        agent.remove()

    assert agent not in model.agents
    assert agent not in dataset.active_agents
    assert agent._removed

    if space is not None:
        assert agent not in space.agents

    agent.remove()


@pytest.mark.parametrize(
    "agent_cls", [Agent, CellAgent, FixedAgent, ContinuousSpaceAgent]
)
@pytest.mark.parametrize("raises", [True, False])
def test_remove_preserves_membership_when_deregistration_fails(
    agent_cls, monkeypatch, raises
):
    """An incomplete deregistration must leave the agent and its memberships intact."""

    class TestAgent(agent_cls):
        x = AgentColumn(float)

    model = Model(rng=42)
    dataset = model.states.track_agents_numpy(TestAgent, "tracked_agents", fields="x")
    space = None

    if agent_cls is ContinuousSpaceAgent:
        space = ContinuousSpace([[0, 1], [0, 1]], random=model.random)
        agent = TestAgent(model, space, position=(0.5, 0.5))
    else:
        agent = TestAgent(model)
        if agent_cls is not Agent:
            space = OrthogonalMooreGrid((2, 2), random=model.random)
            agent.cell = space[0, 0]

    def fail_deregistration(_agent):
        if raises:
            raise KeyError("deregistration failed")

    with monkeypatch.context() as patch:
        patch.setattr(model, "deregister_agent", fail_deregistration)
        if raises:
            with pytest.raises(KeyError, match="deregistration failed"):
                agent.remove()
        else:
            agent.remove()

    assert agent in model.agents
    assert agent in dataset.active_agents
    assert not agent._removed

    if space is not None:
        assert agent in space.agents

    agent.remove()

    assert agent not in model.agents
    assert agent not in dataset.active_agents

    if space is not None:
        assert agent not in space.agents


@pytest.mark.parametrize("kind", ["cell", "fixed", "continuous"])
def test_remove_again_from_a_removal_handler(kind):
    """A handler may remove everyone in a household, also the agent just removed."""
    model = Model(rng=42)
    if kind == "continuous":
        space = ContinuousSpace([[0, 5], [0, 5]], random=model.random)
        members = [
            ContinuousSpaceAgent(model, space, position=[i, i]) for i in range(3)
        ]
    else:
        space = OrthogonalMooreGrid((3, 3), random=model.random)
        members = [{"cell": CellAgent, "fixed": FixedAgent}[kind](model) for _ in "abc"]
        for i, member in enumerate(members):
            member.cell = space[i, i]

    def dissolve(message):
        for member in members:
            member.remove()

    model.observe("agents", ModelSignals.AGENT_REMOVED, dissolve)
    members[1].remove()
    assert len(model.agents) == len(space.agents) == 0
