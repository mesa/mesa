"""Agent.py related tests."""

import array
import collections
import collections.abc
import contextlib
import dataclasses
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from mesa.agent import Agent
from mesa.agentset import AgentSet
from mesa.discrete_space import CellAgent, FixedAgent, OrthogonalMooreGrid
from mesa.exceptions import CellFullException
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
    """Agent that just records the value it was created with."""

    def __init__(self, model, value=None):
        """Store the per-agent value."""
        super().__init__(model)
        self.value = value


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
    ],
)
def test_create_agents_spreads_any_sized_sequence(make_sequence):
    """Any sized, ordered sequence of length n is one value per agent."""
    model = Model(rng=42)
    n = 4

    _ValueAgent.create_agents(model, n, value=make_sequence(n))

    assert [agent.value for agent in model.agents] == list(range(n))


@pytest.mark.parametrize(
    "make_sequence",
    [
        pytest.param(range, id="range"),
        pytest.param(lambda n: collections.deque(range(n)), id="deque"),
        pytest.param(lambda n: array.array("i", range(n)), id="array"),
        pytest.param(lambda n: pd.Index(range(n)), id="index"),
    ],
)
def test_create_agents_rejects_any_wrong_length_sequence(make_sequence):
    """A length mismatch must raise whatever sequence type carries it."""
    model = Model(rng=42)

    with pytest.raises(ValueError, match="does not match the number of agents"):
        _ValueAgent.create_agents(model, 4, value=make_sequence(3))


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

    # Test that passing a sequence in kwargs raises TypeError
    for bad in ([1, 2, 3], (1, 2, 3), np.array([1, 2, 3]), pd.Series([1, 2, 3])):
        with pytest.raises(TypeError, match="does not support sequence data in kwargs"):
            TestAgent.from_dataframe(model, df, list_attr=bad)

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


def test_agent_remove_cleans_up_datasets():
    """Test that remove() removes the agent from every dataset it belongs to."""

    class DatasetAgent(AgentTest):
        pass

    model = Model()
    dataset = model.data_registry.track_agents_numpy(
        DatasetAgent, "my_dataset", fields="x"
    )

    agent = DatasetAgent(model)
    assert agent in dataset.active_agents

    agent.remove()

    assert agent not in dataset.active_agents
    assert len(dataset) == 0


def test_agent_advance_is_noop():
    """Test that advance() is a no-op."""
    model = Model()
    agent = AgentTest(model)
    assert agent.advance() is None


def test_failed_agent_init_rolls_back_registration():
    """A failed subclass __init__ leaves no ghost agent in model or datasets."""

    class FailingAgent(Agent):
        def __init__(self, model, fail=False):
            super().__init__(model)
            if fail:
                raise ValueError("boom")

    model = Model()
    dataset = model.data_registry.track_agents_numpy(
        FailingAgent, "failing_ds", fields="x"
    )

    with pytest.raises(ValueError, match="boom"):
        FailingAgent(model, fail=True)

    assert len(model.agents) == 0
    assert len(model.agents_by_type[FailingAgent]) == 0
    assert len(dataset) == 0

    good = FailingAgent(model, fail=False)
    assert good.unique_id == 2
    assert list(model.agents) == [good]
    assert len(dataset) == 1


def test_failed_cell_agent_init_on_full_cell():
    """Reproducer for #4546: CellFullException leaves no ghost agent."""

    class Sheep(CellAgent):
        def __init__(self, model, cell=None):
            super().__init__(model)
            self.cell = cell

        def reproduce(self):
            with contextlib.suppress(CellFullException):
                Sheep(self.model, cell=self.cell)

    model = Model(rng=1)
    grid = OrthogonalMooreGrid((3, 3), capacity=1, random=model.random)
    cell = next(iter(grid.all_cells))
    mom = Sheep(model, cell=cell)
    mom.reproduce()

    assert list(model.agents) == [mom]
    assert list(model.agents_by_type[Sheep]) == [mom]
    assert list(cell.agents) == [mom]


def test_failed_subclass_init_rolls_back_parent_placement():
    """If a child __init__ raises after parent placed self in a cell, both are rolled back."""

    class Animal(CellAgent):
        def __init__(self, model, cell):
            super().__init__(model)
            self.cell = cell

    class Sheep(Animal):
        def __init__(self, model, cell, energy):
            super().__init__(model, cell)
            if energy < 0:
                raise ValueError("negative energy")

    model = Model(rng=1)
    grid = OrthogonalMooreGrid((3, 3), capacity=2, random=model.random)
    cell = next(iter(grid.all_cells))

    with pytest.raises(ValueError, match="negative energy"):
        Sheep(model, cell, energy=-1)

    assert len(model.agents) == 0
    assert len(cell.agents) == 0


def test_subclass_catching_super_init_error_stays_registered():
    """Only the outermost __init__ rolls back, so catching super().__init__ works."""

    class Parent(Agent):
        def __init__(self, model):
            super().__init__(model)
            raise ValueError("parent error")

    class Child(Parent):
        def __init__(self, model):
            with contextlib.suppress(ValueError):
                super().__init__(model)

    model = Model()
    child = Child(model)
    assert list(model.agents) == [child]


def test_failed_init_before_super_is_noop():
    """Raising before super().__init__(model) does not interfere with rollback."""

    class EarlyFailAgent(Agent):
        def __init__(self, model):
            raise RuntimeError("before super")
            super().__init__(model)

    model = Model()
    with pytest.raises(RuntimeError, match="before super"):
        EarlyFailAgent(model)
    assert len(model.agents) == 0


def test_failed_fixed_agent_init_rolls_back_unplaced():
    """Unplaced FixedAgent falls back to Agent.remove() and re-raises original error."""

    class Patch(FixedAgent):
        def __init__(self, model, cell):
            super().__init__(model)
            self.cell = cell

    model = Model(rng=1)
    grid = OrthogonalMooreGrid((2, 2), capacity=1, random=model.random)
    cell = next(iter(grid.all_cells))
    first = Patch(model, cell)

    with pytest.raises(CellFullException):
        Patch(model, cell)

    assert list(model.agents) == [first]
    assert list(cell.agents) == [first]


def test_failed_create_agents_keeps_earlier_agents():
    """create_agents rolls back only the failing instance."""

    class CheckedAgent(Agent):
        def __init__(self, model, value):
            super().__init__(model)
            if value < 0:
                raise ValueError("bad value")
            self.value = value

    model = Model()
    with pytest.raises(ValueError, match="bad value"):
        CheckedAgent.create_agents(model, 3, [1, 2, -1])

    assert [a.value for a in model.agents] == [1, 2]


def test_failed_slotted_agent_init_rolls_back():
    """Rollback tracking does not require __dict__ on agent subclasses."""

    class SlottedAgent(Agent):
        __slots__ = ("value",)

        def __init__(self, model, value):
            super().__init__(model)
            if value < 0:
                raise ValueError("negative")
            self.value = value

    model = Model()
    with pytest.raises(ValueError, match="negative"):
        SlottedAgent(model, -1)
    assert len(model.agents) == 0


def test_failed_dataclass_agent_init_rolls_back():
    """@dataclass(eq=False) subclasses also roll back when __post_init__ fails."""

    @dataclasses.dataclass(eq=False)
    class DataAgent(Agent):
        model: Model
        value: int

        def __post_init__(self):
            super().__init__(self.model)
            if self.value < 0:
                raise ValueError("bad dataclass value")

    model = Model()
    with pytest.raises(ValueError, match="bad dataclass value"):
        DataAgent(model, value=-1)

    assert len(model.agents) == 0
    assert len(model.agents_by_type[DataAgent]) == 0


def test_agent_meta_skips_init_for_non_instance_new():
    """Match type.__call__: skip __init__ and rollback when __new__ returns another type."""
    sentinel = object()

    class RedirectingAgent(Agent):
        def __new__(cls, model):
            return sentinel

        def __init__(self, model):
            raise AssertionError("__init__ must not run for non-instance")

    model = Model()
    assert RedirectingAgent(model) is sentinel
    assert len(model.agents) == 0
