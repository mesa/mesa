"""AgentSet.py related tests."""

import copy
import gc
import operator
import pickle
import warnings
import weakref
from random import Random

import numpy as np
import pandas as pd
import pytest

from mesa.agent import Agent
from mesa.agentset import AgentSet, _HardKeyAgentSet
from mesa.model import Model


class AgentTest(Agent):
    """Agent class for testing."""

    def get_unique_identifier(self):
        """Return unique identifier for this agent."""
        return self.unique_id


class AgentDoTest(Agent):
    """Agent class for testing."""

    def __init__(
        self,
        model,
    ):
        """Initialize an Agent.

        Args:
            model (Model): the model to which the agent belongs

        """
        super().__init__(model)
        self.agent_set = None

    def get_unique_identifier(self):  # noqa: D102
        return self.unique_id

    def do_add(self):  # noqa: D102
        agent = AgentDoTest(self.model)
        self.agent_set.add(agent)


class OtherAgentType(Agent):
    """Another Agent class for testing."""

    def get_unique_identifier(self):
        """Return unique identifier."""
        return self.unique_id


def _make_set(set_class, n=10):
    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(n)]
    return model, agents, set_class(agents, model.random)


both_sets = pytest.mark.parametrize("set_class", [AgentSet, _HardKeyAgentSet])


@both_sets
def test_container(set_class):
    """A set keeps the order in which agents are added."""
    model, agents, agentset = _make_set(set_class)
    assert list(agentset) == agentset.to_list() == agents
    assert len(agentset) == 10
    assert agentset.random is model.random
    assert AgentTest(model) not in agentset
    agentset.to_list().pop()  # a copy
    assert len(agentset) == 10


def test_agentset_add_and_remove():
    """An agent that is added again comes last."""
    _, agents, agentset = _make_set(AgentSet)
    agentset.remove(agents[0])
    agentset.discard(agents[0])  # no error if it's not there
    assert agents[0] not in agentset
    with pytest.raises(KeyError):
        agentset.remove(agents[0])
    agentset.add(agents[0])
    assert list(agentset) == [*agents[1:], agents[0]]


@both_sets
def test_random_generator_is_optional(set_class):
    """Without one, a set uses that of its agents. An empty set warns."""
    with pytest.warns(UserWarning):
        set_class([], None)
    model, agents, _ = _make_set(set_class)
    assert set_class(agents, None).random is model.random


def test_agentset_pickle():
    """The agents of a restored set are in the same order."""
    _, agents, agentset = _make_set(AgentSet)
    # AgentSet has weak references, so the agents are needed as well
    restored, restored_set = pickle.loads(pickle.dumps([agents, agentset]))  # noqa: S301
    assert list(restored_set) == restored
    assert restored_set.get("unique_id") == agentset.get("unique_id")


def test_agentset_select():
    """Agents are selected by a function, their type and a number or fraction."""
    model, agents, agentset = _make_set(AgentSet)
    others = [OtherAgentType(model) for _ in range(2)]
    for at_most, n in ((0.2, 2), (0.549, 5), (0.09, 0), (1.0, 10), (1, 1), (5, 5)):
        assert list(agentset.select(at_most=at_most)) == agents[:n]
    for bad in (float("nan"), 0.0, -0.5, 1.5, -1, -5):
        with pytest.raises(ValueError):
            agentset.select(at_most=bad)
    for bad in (False, True, "1", [1], None):
        with pytest.raises(TypeError, match="must be an integer or float"):
            agentset.select(at_most=bad)

    assert list(agentset.select(lambda a: a.unique_id > 5)) == agents[5:]
    assert list(agentset.select(lambda a: a.unique_id > 5, at_most=2)) == agents[5:7]
    mixed = AgentSet([*agents, *others], random=model.random)
    assert list(mixed.select(agent_type=OtherAgentType)) == others
    assert list(mixed.select()) == [*agents, *others]

    assert agentset.select(lambda a: a.unique_id > 5, inplace=True) is agentset
    assert list(agentset) == agents[5:]


@both_sets
@pytest.mark.parametrize("key", ["unique_id", lambda agent: agent.unique_id])
def test_agentset_sort(set_class, key):
    """Agents are sorted by an attribute or a function."""
    _, agents, agentset = _make_set(set_class)
    assert list(agentset.sort(key, ascending=False)) == agents[::-1]
    assert list(agentset.shuffle().sort(key, ascending=True)) == agents


@pytest.mark.parametrize(
    ("at_most", "expected"),
    [
        (np.int8(2), 2),
        (np.int64(2), 2),
        (np.uint8(2), 2),
        (np.uint64(0), 0),
        (np.float16(0.5), 5),
        (np.float32(0.5), 5),
        (np.float64(0.5), 5),
        (np.float32(1.0), 10),
        (np.float32("inf"), 10),
    ],
)
def test_agentset_select_accepts_numpy_numbers(at_most, expected):
    """Test that numpy integer and float scalars are accepted for at_most."""
    model = Model(rng=42)
    agentset = AgentSet([AgentTest(model) for _ in range(10)], random=model.random)

    assert len(agentset.select(lambda a: True, at_most=at_most)) == expected


@pytest.mark.parametrize(
    "at_most",
    [
        np.int64(-1),
        np.float32(0.0),
        np.float32(-0.5),
        np.float32(1.5),
        np.float32("nan"),
    ],
)
def test_agentset_select_rejects_invalid_numpy_values(at_most):
    """Test that out-of-range numpy values raise a ValueError."""
    model = Model(rng=42)
    agentset = AgentSet([AgentTest(model) for _ in range(10)], random=model.random)

    with pytest.raises(ValueError):
        agentset.select(at_most=at_most)


def test_agentset_select_rejects_numpy_bool():
    """Test that numpy booleans are rejected like Python booleans."""
    model = Model(rng=42)
    agentset = AgentSet([AgentTest(model) for _ in range(3)], random=model.random)

    with pytest.raises(TypeError, match="at_most must be an integer or float"):
        agentset.select(at_most=np.True_)


@both_sets
def test_indexing(set_class):
    """A set can be used as a sequence, as in a random choice."""
    model, agents, agentset = _make_set(set_class)
    assert agentset[0] is agents[0]
    assert agentset[-1] is agents[-1]
    assert agentset[1:3] == agents[1:3]
    assert agentset.index(agents[4]) == 4
    assert model.random.choice(agentset) in agents
    assert len(model.random.sample(agentset, 3)) == 3
    with pytest.raises(IndexError):
        agentset[10]


def test_indexing_after_a_change():
    """An index gives the agent that is at that position now."""
    _, agents, agentset = _make_set(AgentSet)
    extra = agents.pop()
    changes = [
        lambda: agentset.remove(extra),
        lambda: agentset.add(extra),
        lambda: agentset.discard(extra),
        lambda: agentset.shuffle(inplace=True),
        lambda: agentset.sort("unique_id", inplace=True),
        lambda: agentset.select(lambda a: a.unique_id > 3, inplace=True),
    ]
    for change in changes:
        agentset[0]
        change()
        assert agentset[:] == list(agentset)


def test_indexing_model_agents_after_a_change():
    """The sets of the model follow new, removed and reordered agents."""
    model = Model(rng=42)
    AgentTest.create_agents(model, 10)
    changes = [
        lambda: AgentTest(model),
        model.agents[2].remove,
        lambda: model.agents.shuffle(inplace=True),
        lambda: model.agents.sort("unique_id", inplace=True),
    ]
    for change in changes:
        model.agents[0]
        change()
        assert model.agents[:] == list(model.agents)


def test_indexing_keeps_no_agents_alive():
    """A removed agent is freed, also if the set was indexed before."""
    model = Model(rng=42)
    AgentTest.create_agents(model, 3)
    agentset = model.agents.copy()
    agent = weakref.ref(agentset[0])
    model.agents[0].remove()
    assert agent() is None
    assert agentset[:] == model.agents[:]


def by_name_or_function(name):
    """Run a test with the name of a method, and with a function that calls it."""
    return pytest.mark.parametrize("method", [name, lambda a: getattr(a, name)()])


@by_name_or_function("do_add")
def test_do_can_add_agents(method):
    """A set can grow while it is iterated over (#1595)."""
    model = Model()
    agents = [AgentDoTest(model) for _ in range(10)]
    agentset = AgentSet(agents)
    for agent in agents:
        agent.agent_set = agentset
    agentset.do(method)
    assert len(agentset) == 20


def test_agentset_get():
    """One attribute gives a list of values, and several give a list per agent."""
    _, agents, agentset = _make_set(AgentSet, n=3)
    agents[0].c = 8
    assert agentset.get("unique_id") == [1, 2, 3]
    with pytest.raises(AttributeError):
        agentset.get("c")
    with pytest.raises(ValueError):
        agentset.get("c", handle_missing="some nonsense value")

    default = {"handle_missing": "default", "default_value": -1}
    assert agentset.get("c", **default) == [8, -1, -1]
    assert agentset.get(["unique_id", "c"], **default) == [[1, 8], [2, -1], [3, -1]]


def test_agentset_agg():
    """One function gives one value, and several give a list."""
    _, _, agentset = _make_set(AgentSet)
    assert agentset.agg("unique_id", max) == 10
    assert agentset.agg("unique_id", np.mean) == 5.5
    assert agentset.agg("unique_id", [min, max]) == [1, 10]
    assert agentset.agg("unique_id", (min, max, sum)) == [1, 10, 55]


def test_agentset_set_method():
    """New and existing attributes can be set, one call after another."""
    _, agents, agentset = _make_set(AgentSet)
    agents[0].age = 7
    agentset.set("health", 100).set("age", 50)
    assert agentset.get(["health", "age"]) == [[100, 50]] * 10


def test_agentset_set_element_wise():
    """Test AgentSet.set element-wise vs broadcast, derived from the value."""

    class TestAgent(Agent):
        pass

    model = Model()
    agentset = AgentSet([TestAgent(model) for _ in range(5)])

    # a sequence whose length matches the AgentSet is assigned element-wise,
    # in the same order get uses
    values = [10, 20, 30, 40, 50]
    agentset.set("energy", values)
    assert agentset.get("energy") == values

    # a get -> transform -> set round-trip stays consistent
    doubled = [e * 2 for e in agentset.get("energy")]
    agentset.set("energy", doubled)
    assert agentset.get("energy") == doubled

    # numpy arrays and tuples of matching length are also element-wise
    agentset.set("energy", np.arange(5))
    assert agentset.get("energy") == list(range(5))
    agentset.set("energy", (100, 200, 300, 400, 500))
    assert agentset.get("energy") == [100, 200, 300, 400, 500]

    # a pandas array, such as the Categorical from pd.cut, is element-wise too
    agentset.set("energy", [5, 15, 25, 35, 45])
    groups = pd.cut(agentset.get("energy"), bins=[0, 20, 50], labels=["low", "high"])
    agentset.set("group", groups)
    assert [str(group) for group in agentset.get("group")] == [
        "low",
        "low",
        "high",
        "high",
        "high",
    ]

    # a scalar is broadcast to every agent
    agentset.set("energy", 7)
    assert agentset.get("energy") == [7] * len(agentset)

    # a string is a scalar, not a per-character sequence
    agentset.set("label", "abcde")
    assert agentset.get("label") == ["abcde"] * len(agentset)

    # a 0-D numpy array has no length and broadcasts the NumPy scalar it holds
    for scalar in (np.int64(42), np.float32(0.1), np.datetime64("2024-01-01", "ns")):
        agentset.set("energy", np.array(scalar))
        assert all(
            val == scalar and type(val) is type(scalar)
            for val in agentset.get("energy")
        )

    class EnergyAgent(Agent):
        def __init__(self, model, energy):
            super().__init__(model)
            self.energy = energy

    created = EnergyAgent.create_agents(model, 3, energy=np.array(9))
    assert [a.energy for a in created] == [9, 9, 9]
    assert not any(isinstance(a.energy, np.ndarray) for a in created)

    # a sequence whose length does not match raises
    with pytest.raises(ValueError, match="does not match the number of agents"):
        agentset.set("energy", [1, 2, 3])


def test_set_warns_when_one_mutable_object_is_shared_by_agents():
    """A per-agent sequence that repeats one mutable object warns, other shapes do not."""

    class TestAgent(Agent):
        pass

    model = Model()
    agentset = AgentSet([TestAgent(model) for _ in range(5)])
    shared = [1, 2, 3]

    with pytest.warns(UserWarning, match="same object"):
        agentset.set("dna", [shared] * 5)

    # the warning is about sharing, so the value is still stored by reference
    assert agentset.get("dna")[0] is shared

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # distinct objects are fine
        agentset.set("dna", [[1, 2, 3] for _ in range(5)])
        # repeated immutables are fine
        agentset.set("energy", [0.5] * 5)
        agentset.set("label", ["a", "a", "a", "a", "a"])
        # a broadcast scalar or dict is not a per-agent sequence
        agentset.set("config", {"mode": "fast"})
        # agents sharing a non-container object (e.g. a location) is intended
        location = TestAgent(model)
        agentset.set("cell", [location] * 5)


@pytest.mark.parametrize("agentset_class", [AgentSet, _HardKeyAgentSet])
def test_agentset_select_checks_agent_type_before_filter_func(agentset_class):
    """filter_func must not run on agents excluded by agent_type."""
    model = Model()
    typed_agents = [AgentTest(model) for _ in range(3)]
    for idx, agent in enumerate(typed_agents):
        agent.energy = idx
    other_agents = [OtherAgentType(model) for _ in range(2)]
    interleaved = [
        other_agents[0],
        typed_agents[0],
        other_agents[1],
        typed_agents[1],
        typed_agents[2],
    ]
    agentset = agentset_class(interleaved, random=model.random)

    seen = []

    def high_energy(agent):
        seen.append(agent)
        return agent.energy >= 1

    filtered = agentset.select(high_energy, agent_type=AgentTest)
    assert list(filtered) == typed_agents[1:]
    assert seen == typed_agents


def test_agentset_shuffle():
    """Test AgentSet.shuffle."""
    model = Model()
    test_agents = [AgentTest(model) for _ in range(12)]

    agentset = AgentSet(test_agents, random=model.random)
    agentset = agentset.shuffle()
    assert not all(a1 == a2 for a1, a2 in zip(test_agents, agentset))

    agentset = AgentSet(test_agents, random=model.random)
    agentset.shuffle(inplace=True)
    assert not all(a1 == a2 for a1, a2 in zip(test_agents, agentset))


@pytest.mark.parametrize("by", ["even", lambda agent: agent.even])
@pytest.mark.parametrize("result_type", ["agentset", "list"])
def test_agentset_groupby(by, result_type):
    """Groups can be looked up, iterated over, counted, aggregated and mapped."""
    model, agents, agentset = _make_set(AgentSet)
    for agent in agents:
        agent.even = agent.unique_id % 2 == 0
    groups = agentset.groupby(by, result_type=result_type)

    assert len(groups) == 2
    assert {name: list(group) for name, group in groups} == {
        False: agents[::2],
        True: agents[1::2],
    }
    assert list(groups.get_group(True)) == agents[1::2]
    assert groups.count() == groups.map(len) == {True: 5, False: 5}
    assert groups.agg("unique_id", sum) == {True: 30, False: 25}

    with pytest.raises(KeyError, match="No group found with name: missing"):
        groups.get_group("missing")
    assert groups.get_group("missing", default=None) is None
    fallback = AgentSet([], random=model.random)
    assert groups.get_group("missing", default=fallback) is fallback
    assert "missing" not in groups.groups

    if result_type == "agentset":
        assert groups.map("get", "even") == {True: [True] * 5, False: [False] * 5}
        assert groups.do("do", "step") is groups
        assert groups.do(lambda group: group.do("step")) is groups


@pytest.mark.parametrize("agentset_class", [AgentSet, _HardKeyAgentSet])
def test_agentset_groupby_rejects_invalid_result_type(agentset_class):
    """Reject unsupported group result types for both AgentSet implementations."""
    model = Model()
    agents = [AgentTest(model)]
    agentset = agentset_class(agents, random=model.random)

    with pytest.raises(
        ValueError,
        match="result_type must be 'agentset' or 'list', got 'agset'",
    ):
        agentset.groupby("unique_id", result_type="agset")


def test_agentset_repr_and_str():
    """AgentSet and its subclasses have informative repr/str showing the count."""
    model = Model()
    agents = [AgentTest(model) for _ in range(5)]

    agentset = AgentSet(agents, random=model.random)
    assert repr(agentset) == "<AgentSet (5 agents)>"
    assert str(agentset) == "AgentSet with 5 agents"

    # _HardKeyAgentSet uses its own class name (repr is programmer-facing).
    hard_set = _HardKeyAgentSet(agents, random=model.random)
    assert repr(hard_set) == "<_HardKeyAgentSet (5 agents)>"
    assert str(hard_set) == "_HardKeyAgentSet with 5 agents"

    # Count reflects the actual size, including empty sets.
    empty = AgentSet([], random=model.random)
    assert repr(empty) == "<AgentSet (0 agents)>"


def test_groupby_repr():
    """GroupBy repr shows the number of groups and each group's identifier and size."""
    model = Model()
    agents = [AgentTest(model) for _ in range(6)]
    grouped = AgentSet(agents, random=model.random).groupby(lambda a: a.unique_id % 3)
    sizes = {name: len(group) for name, group in grouped.groups.items()}
    assert repr(grouped) == f"GroupBy(3 groups: {sizes})"


@pytest.mark.parametrize(
    "make_view",
    [
        lambda agents: agents.select(at_most=5),
        lambda agents: agents.shuffle(),
        lambda agents: agents.sort("unique_id"),
        lambda agents: agents.select_random(5),
        lambda agents: agents.copy(),
        copy.copy,
        lambda agents: agents.groupby(lambda a: 0).get_group(0),
    ],
)
def test_hardkeyagentset_views_are_weak(make_view):
    """What is made from it is an ordinary AgentSet, to prevent memory leaks."""
    _, agents, hard_set = _make_set(_HardKeyAgentSet)
    view = make_view(hard_set)
    assert type(view) is AgentSet
    assert set(view) <= set(agents)


def test_hardkeyagentset_order_can_change_in_place():
    """Sorting and shuffling in place keep the set itself and its agents."""
    _, agents, hard_set = _make_set(_HardKeyAgentSet)
    assert hard_set.sort("unique_id", ascending=False, inplace=True) is hard_set
    assert list(hard_set) == agents[::-1]
    assert hard_set.shuffle(inplace=True) is hard_set
    assert set(hard_set) == set(agents)


@pytest.mark.parametrize(
    "change",
    [
        lambda agents, agent: agents.add(agent),
        lambda agents, agent: agents.discard(agent),
        lambda agents, agent: agents.remove(agent),
        lambda agents, agent: agents.pop(),
        lambda agents, agent: agents.clear(),
        lambda agents, agent: operator.isub(agents, {agent}),
        lambda agents, agent: agents.select(lambda a: a is agent, inplace=True),
        lambda agents, agent: agents.select_random(1, inplace=True),
    ],
)
def test_model_agents_cannot_be_changed_directly(change):
    """Otherwise model.agents and model.agents_by_type could hold different agents."""
    model, agents, _ = _make_set(AgentSet)
    for agentset in (model.agents, model.agents_by_type[AgentTest]):
        with pytest.raises(TypeError, match=r"agent\.remove\(\)"):
            change(agentset, agents[0])
        assert list(agentset) == agents


def test_hardkeyagentset_views_garbage_collection():
    """Derived AgentSets must not prevent removed agents from being collected."""
    model = Model()
    agent = AgentTest(model)
    agent_ref = weakref.ref(agent)

    views = [
        model.agents.select(),
        model.agents.select(at_most=1),
        model.agents.groupby("unique_id").groups[agent.unique_id],
        model.agents.select_random(1),
    ]

    for view in views:
        assert type(view) is AgentSet
        assert view.random is model.random
        assert len(view) == 1

    agent.remove()
    del agent
    gc.collect()

    assert agent_ref() is None


@both_sets
@by_name_or_function("get_unique_identifier")
def test_do_map_and_shuffle_do(set_class, method):
    """They call a method of every agent, by name or with a function."""
    _, agents, agentset = _make_set(set_class)
    called = []

    class Caller(AgentTest):
        def get_unique_identifier(self):
            called.append(self)
            return self.unique_id

    for agent in agents:
        agent.__class__ = Caller

    assert agentset.do(method) is agentset
    assert called == agents
    assert agentset.map(method) == [agent.unique_id for agent in agents]
    called.clear()
    assert agentset.shuffle_do(method) is agentset
    assert called != agents
    assert set(called) == set(agents)
    assert list(agentset) == agents

    for call in (agentset.do, agentset.map, agentset.shuffle_do):
        for missing in ("missing", lambda agent: agent.missing()):
            with pytest.raises(AttributeError):
                call(missing)


@pytest.mark.parametrize(
    ("own_set", "call"),
    [(True, "do"), (True, "map"), (True, "shuffle_do"), (False, "shuffle_do")],
)
@by_name_or_function("remove_other")
def test_agent_removed_during_the_iteration_is_skipped(own_set, call, method):
    """Of two agents that remove each other, only the first one acts."""
    acted = []

    class Rival(Agent):
        def remove_other(self):
            acted.append(self)
            for other in list(agentset):
                if other is not self:
                    if own_set:
                        agentset.discard(other)
                    other.remove()

    model = Model(rng=42)
    agents = [Rival(model) for _ in range(5)]
    agentset = AgentSet(agents, model.random) if own_set else model.agents
    getattr(agentset, call)(method)
    assert acted == list(agentset)
    assert len(acted) == 1


def test_select_random():
    """It selects a number or a fraction of the agents, each at most once."""
    _model, _, agentset = _make_set(AgentSet, n=20)
    selected = agentset.select_random(5)
    assert isinstance(selected, AgentSet)
    assert len(selected) == 5
    assert selected != list(agentset)[:5]
    assert len(agentset.select_random(0.25)) == 5
    with pytest.raises(ValueError, match=r"Sample size .* cannot exceed AgentSet size"):
        agentset.select_random(50)

    _, _, same = _make_set(AgentSet, n=20)
    ids = selected.get("unique_id")
    assert same.select_random(5).get("unique_id") == ids  # the same seed

    assert agentset.select_random(5, inplace=True) is agentset
    assert len(agentset) == 5


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [(0.29, 29), (0.57, 57), (0.58, 58), (0.295, 29), (1 / 3, 33), (1.0, 100)],
)
def test_fractions_round_down_without_floating_point_loss(fraction, expected):
    """A fraction that is a whole number of agents selects that many (#4732).

    100 * 0.29 is 28.999999999999996 in floating point, which used to give 28.
    Fractions between whole numbers still round down.
    """
    model = Model(rng=42)
    agentset = AgentSet([AgentTest(model) for _ in range(100)], random=model.random)

    assert len(agentset.select(at_most=fraction)) == expected
    assert len(agentset.select_random(fraction)) == expected


def test_select_random_weighted_attribute():
    """Test weighted selection using agent attribute name."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(4)]
    # Set fitnesses: [1, 1, 1, 100]
    agents[0].fitness = 1.0
    agents[1].fitness = 1.0
    agents[2].fitness = 1.0
    agents[3].fitness = 100.0

    agentset = AgentSet(agents, random=model.random)

    # Draw 500 single samples
    draws = [
        agentset.select_random(1, weights="fitness").to_list()[0] for _ in range(500)
    ]
    # Agent 3 (fitness=100) should be drawn roughly 100/103 ~ 97% of the time
    count_top = sum(1 for a in draws if a == agents[3])
    assert count_top > 450


def test_select_random_weighted_callable():
    """Test weighted selection using a callable."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(3)]
    agents[0].energy = 2
    agents[1].energy = 4
    agents[2].energy = 8

    agentset = AgentSet(agents, random=model.random)

    sampled = agentset.select_random(2, weights=lambda a: a.energy**2)
    assert len(sampled) == 2
    assert all(a in agentset for a in sampled)


def test_select_random_weighted_sequence():
    """Test weighted selection using a numerical sequence."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=model.random)

    weights = [0.1, 0.1, 0.8]
    sampled = agentset.select_random(2, weights=weights)
    assert len(sampled) == 2
    assert all(a in agentset for a in sampled)


@pytest.mark.parametrize("array_type", ["ndarray", "series"])
def test_select_random_weighted_array_like(array_type):
    """Weighted selection accepts numpy arrays and pandas Series, like set()."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=model.random)

    values = [0.1, 0.1, 0.8]
    if array_type == "ndarray":
        weights = np.array(values)
    else:
        pd = pytest.importorskip("pandas")
        weights = pd.Series(values)

    sampled = agentset.select_random(2, weights=weights)
    assert len(sampled) == 2
    assert all(a in agentset for a in sampled)


def test_select_random_weighted_array_length_mismatch():
    """An array-like of the wrong length still raises ValueError."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=model.random)

    with pytest.raises(ValueError, match="does not match"):
        agentset.select_random(2, weights=np.array([1.0, 2.0]))


@pytest.mark.parametrize("invalid_weight", [np.nan, np.inf])
def test_select_random_rejects_nonfinite_weights(invalid_weight):
    """Weighted sampling rejects values that cannot define probabilities."""
    model = Model()
    agents = [AgentTest(model) for _ in range(2)]
    agentset = AgentSet(agents, random=model.random)

    with pytest.raises(ValueError, match="All weights must be finite"):
        agentset.select_random(1, weights=[invalid_weight, 1.0])


def test_select_random_weighted_without_replacement():
    """Test weighted selection without replacement using Efraimidis-Spirakis."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(5)]
    for i, a in enumerate(agents):
        a.weight = float(i + 1)

    agentset = AgentSet(agents, random=model.random)
    sampled = agentset.select_random(3, weights="weight")
    assert len(sampled) == 3
    assert len(set(sampled)) == 3  # Distinct agents


def test_select_random_weighted_without_replacement_rejects_zero_weight_fill():
    """Zero-weight agents cannot fill a weighted sample."""
    model = Model()
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=model.random)

    with pytest.raises(
        ValueError, match="cannot exceed the number of agents with positive weights"
    ):
        agentset.select_random(2, weights=[1.0, 0.0, 0.0])


def test_select_random_weighted_without_replacement_excludes_zero_weights():
    """Zero-weight agents are excluded when enough positive weights exist."""
    model = Model()
    agents = [AgentTest(model) for _ in range(4)]
    agentset = AgentSet(agents, random=model.random)

    sampled = agentset.select_random(3, weights=[1.0, 2.0, 3.0, 0.0])

    assert len(sampled) == 3
    assert agents[3] not in sampled


@pytest.mark.parametrize("sample_size", [1, 2, 3, 200])
@pytest.mark.parametrize("draw", [0.0, 0.5])
def test_select_random_weighted_without_replacement_stable_ties(
    monkeypatch, sample_size, draw
):
    """Partial selection and sorting preserve insertion order for tied keys."""
    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(240)]
    agentset = AgentSet(agents, random=model.random)

    weights = [0.0 if i % 6 == 0 else 1.0 for i in range(240)]
    expected = [a for a, w in zip(agents, weights) if w > 0]

    draws = iter([draw] * 200)
    monkeypatch.setattr(agentset.random, "random", lambda: next(draws))

    sampled = agentset.select_random(sample_size, weights=weights)

    assert list(sampled) == expected[:sample_size]
    assert next(draws, None) is None


def test_select_random_weighted_without_replacement_handles_tiny_weights():
    """Tiny positive weights retain their relative ordering."""
    model = Model()
    agents = [AgentTest(model) for _ in range(2)]
    agentset = AgentSet(agents, random=Random(0))

    sampled = agentset.select_random(1, weights=[5e-324, 1e-320])

    assert sampled.to_list() == [agents[1]]


def test_select_random_weighted_without_replacement_orders_extreme_weights(
    monkeypatch,
):
    """Extreme weights and a zero uniform draw produce ordered keys."""
    model = Model()
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=Random(0))
    monkeypatch.setattr(agentset.random, "random", lambda: 1.0 - 2**-53)
    max_float = float.fromhex("0x1.fffffffffffffp+1023")

    sampled = agentset.select_random(1, weights=[5e-324, max_float / 2, max_float])

    assert sampled.to_list() == [agents[2]]

    draws = iter([0.0, 0.5, 0.5])
    monkeypatch.setattr(agentset.random, "random", lambda: next(draws))
    sampled = agentset.select_random(2, weights=[5e-324, max_float / 2, max_float])

    assert sampled.to_list() == [agents[2], agents[1]]


def test_select_random_weighted_without_replacement_is_scale_invariant(
    monkeypatch,
):
    """Common scaling preserves selection, even when old keys round to zero."""
    model = Model()
    agents = [AgentTest(model) for _ in range(3)]
    draw = 1.0 - 2**-53

    base_set = AgentSet(agents, random=Random(0))
    scaled_set = AgentSet(agents, random=Random(0))
    monkeypatch.setattr(base_set.random, "random", lambda: draw)
    monkeypatch.setattr(scaled_set.random, "random", lambda: draw)

    weights = [0.5, 0.75, 1.0]
    scale = 1.7e308
    scaled_weights = [weight * scale for weight in weights]

    assert all(0 < weight < float("inf") for weight in scaled_weights)

    base_sample = base_set.select_random(1, weights=weights)
    scaled_sample = scaled_set.select_random(1, weights=scaled_weights)

    assert base_sample.to_list() == [agents[2]]
    assert scaled_sample.to_list() == base_sample.to_list()


def test_select_random_weighted_without_replacement_with_probabilities():
    """Weights normalized to probabilities select the same agents as the raw weights."""
    model = Model()
    agents = [AgentTest(model) for _ in range(2000)]
    fitness = [float(1 + i % 5) for i in range(2000)]
    total = sum(fitness)
    # Common scaling should preserve the seeded sample ordering.
    probabilities = [f / total for f in fitness]

    expected = AgentSet(agents, random=Random(42)).select_random(1000, weights=fitness)
    sampled = AgentSet(agents, random=Random(42)).select_random(
        1000, weights=probabilities
    )

    assert set(sampled) == set(expected)


def test_select_random_edge_cases_and_errors():
    """Test edge cases and error handling."""
    model = Model()
    model.random = Random(42)
    agents = [AgentTest(model) for _ in range(3)]
    agentset = AgentSet(agents, random=model.random)

    # Empty agentset
    empty_set = AgentSet([], random=model.random)
    with pytest.raises(ValueError, match="Cannot sample from an empty AgentSet"):
        empty_set.select_random(5)

    # n <= 0
    with pytest.raises(ValueError, match="n must be a positive integer"):
        agentset.select_random(0)
    with pytest.raises(ValueError, match="n must be a positive integer"):
        agentset.select_random(-1)

    # Invalid fractional n
    with pytest.raises(ValueError, match="Fractional sample size"):
        agentset.select_random(0.0)
    with pytest.raises(ValueError, match="Fractional sample size"):
        agentset.select_random(-0.5)
    with pytest.raises(ValueError, match="Fractional sample size"):
        agentset.select_random(1.5)

    # Invalid type for n
    with pytest.raises(TypeError, match="n must be an integer or float"):
        agentset.select_random("five")
    with pytest.raises(TypeError, match="n must be an integer or float"):
        agentset.select_random(True)

    # n > len(agentset)
    with pytest.raises(ValueError, match="cannot exceed AgentSet size"):
        agentset.select_random(10)

    # Negative weights
    agents[0].w = -5
    agents[1].w = 10
    agents[2].w = 10
    with pytest.raises(ValueError, match="non-negative"):
        agentset.select_random(2, weights="w")

    # Sum of weights <= 0
    agents[0].w = 0
    agents[1].w = 0
    agents[2].w = 0
    with pytest.raises(ValueError, match="strictly positive"):
        agentset.select_random(2, weights="w")

    # Sequence length mismatch
    with pytest.raises(ValueError, match="Length of weights"):
        agentset.select_random(2, weights=[1.0, 2.0])

    # Unsupported weights type
    with pytest.raises(TypeError, match="Unsupported weights type"):
        agentset.select_random(2, weights=12345)


@pytest.mark.parametrize(
    "n", [np.int64(2), np.int32(2), np.uint8(2), np.float64(0.5), np.float32(0.5)]
)
def test_select_random_accepts_numpy_numbers(n):
    """Test that numpy integer and float scalars are accepted for n."""
    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(4)]
    agentset = AgentSet(agents, random=model.random)

    assert len(agentset.select_random(n)) == 2


def test_select_random_rejects_numpy_bool():
    """Test that numpy booleans are rejected like Python booleans."""
    model = Model(rng=42)
    agentset = AgentSet([AgentTest(model) for _ in range(3)], random=model.random)

    with pytest.raises(TypeError, match="n must be an integer or float"):
        agentset.select_random(np.True_)


def test_agentset_set_operations_preserve_random_and_suppress_empty_warning():
    """Binary set operations on AgentSet must preserve random and not warn on empty results."""
    model = Model(rng=42)
    a1 = AgentTest(model)
    a2 = AgentTest(model)

    aset1 = AgentSet([a1, a2], random=model.random)
    aset2 = AgentSet([a1, a2], random=model.random)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        diff = aset1 - aset2
        assert len(diff) == 0
        assert type(diff) is AgentSet
        assert diff.random is model.random
        assert len(recorded_warnings) == 0

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        xor_diff = aset1 ^ aset2
        assert len(xor_diff) == 0
        assert type(xor_diff) is AgentSet
        assert xor_diff.random is model.random
        assert len(recorded_warnings) == 0


def test_model_agents_set_operations_return_weak_agentset():
    """Set operations on model.agents must return weak AgentSet to prevent strong ref leaks."""
    model = Model(rng=42)
    a1 = AgentTest(model)
    a2 = AgentTest(model)
    a3 = AgentTest(model)

    assert len(model.agents) == 3
    subset = AgentSet([a1], random=model.random)

    inter = model.agents & subset
    assert type(inter) is AgentSet
    assert not isinstance(inter, _HardKeyAgentSet)
    assert inter.random is model.random
    assert list(inter) == [a1]

    diff = model.agents - subset
    assert type(diff) is AgentSet
    assert not isinstance(diff, _HardKeyAgentSet)
    assert diff.random is model.random
    assert set(diff) == {a2, a3}

    union = model.agents | subset
    assert type(union) is AgentSet
    assert not isinstance(union, _HardKeyAgentSet)
    assert union.random is model.random
    assert len(union) == 3

    sym_diff = model.agents ^ subset
    assert type(sym_diff) is AgentSet
    assert not isinstance(sym_diff, _HardKeyAgentSet)
    assert sym_diff.random is model.random
    assert set(sym_diff) == {a2, a3}


def test_agentset_set_operations_with_python_set():
    """Binary set operations with built-in set must return AgentSet preserving random."""
    model = Model(rng=42)
    a1 = AgentTest(model)
    a2 = AgentTest(model)
    a3 = AgentTest(model)

    aset = AgentSet([a1, a2], random=model.random)
    builtin_set = {a1, a3}

    inter = aset & builtin_set
    assert type(inter) is AgentSet
    assert inter.random is model.random
    assert list(inter) == [a1]

    diff = aset - builtin_set
    assert type(diff) is AgentSet
    assert diff.random is model.random
    assert list(diff) == [a2]


def test_agentset_subclass_set_operations():
    """Derived AgentSets preserve subclasses with keyword-only random constructors."""

    class CustomAgentSet(AgentSet):
        def __init__(self, agents, *, random):
            super().__init__(agents, random=random)

    model = Model(rng=42)
    a1 = AgentTest(model)
    a2 = AgentTest(model)

    cset = CustomAgentSet([a1, a2], random=model.random)

    selected = cset.select(at_most=1)
    assert type(selected) is CustomAgentSet
    assert selected.random is model.random
    assert list(selected) == [a1]

    groups = cset.groupby(lambda a: a.unique_id)

    for agent in (a1, a2):
        group = groups.groups[agent.unique_id]
        assert type(group) is CustomAgentSet
        assert group.random is model.random
        assert list(group) == [agent]

    for n, sample_size in ((0.1, 0), (1, 1)):
        sampled = cset.select_random(n)
        assert type(sampled) is CustomAgentSet
        assert sampled.random is model.random
        assert len(sampled) == sample_size
        assert set(sampled).issubset(cset)

    diff = cset - {a1}
    assert type(diff) is CustomAgentSet
    assert diff.random is model.random
    assert list(diff) == [a2]


def test_model_agents_set_operations_no_leak_on_remove():
    """Agents removed from model should be garbage collected even if referenced by set operation results."""
    model = Model(rng=42)
    a1 = AgentTest(model)
    a2 = AgentTest(model)
    a3 = AgentTest(model)

    subset = AgentSet([a1], random=model.random)
    diff = model.agents - subset
    assert set(diff) == {a2, a3}

    ref2 = weakref.ref(a2)
    a2.remove()
    del a2
    gc.collect()

    assert ref2() is None
    assert set(diff) == {a3}


@pytest.mark.parametrize(
    "weights",
    [
        [1e308, 1e308],
        [8e307, 1e308],
        np.array([1e308, 1e308]),
    ],
)
def test_select_random_weighted_overflow(weights):
    """Weighted sampling should accept large finite weights."""
    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(2)]
    agentset = AgentSet(agents, random=model.random)

    selected = agentset.select_random(
        1,
        weights=weights,
    )

    assert len(selected) == 1
    assert selected.to_list()[0] in agents


def test_weighted_overflow_preserves_selection():
    """Scaling large weights preserves seeded selections."""
    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(3)]

    large_weights = [8e307, 1e308, 9e307]
    normalized = [w / max(large_weights) for w in large_weights]

    large_set = AgentSet(agents, random=Random(42))
    normalized_set = AgentSet(agents, random=Random(42))

    large_draws = [
        large_set.select_random(1, weights=large_weights).to_list()[0]
        for _ in range(100)
    ]

    normalized_draws = [
        normalized_set.select_random(1, weights=normalized).to_list()[0]
        for _ in range(100)
    ]

    assert large_draws == normalized_draws


@pytest.mark.parametrize("agentset_class", [AgentSet, _HardKeyAgentSet])
def test_agentset_select_falsey_callable(agentset_class):
    """A callable filter must be evaluated even when it is falsey."""

    class EligibilityFilter:
        def __init__(self, eligible_ids):
            self.eligible_ids = set(eligible_ids)

        def __len__(self):
            return len(self.eligible_ids)

        def __call__(self, agent):
            return agent.unique_id in self.eligible_ids

    model = Model(rng=42)
    agents = [AgentTest(model) for _ in range(10)]
    agentset = agentset_class(agents, random=model.random)

    eligible = EligibilityFilter([])

    assert not eligible
    assert len(agentset.select(eligible)) == 0
    assert len(agentset.select()) == 10
