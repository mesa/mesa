"""Tests for meta-agent creation, discovery helpers, and group reuse."""

import copy
import pickle
from threading import Lock
from types import MethodType

import pytest

from mesa import Agent, Model
from mesa.discrete_space.cell_agent import CellAgent
from mesa.discrete_space.grid import OrthogonalMooreGrid
from mesa.experimental.mesa_signals import HasEmitters, Observable, ObservableSignals
from mesa.experimental.meta_agents import MetaAgents
from mesa.experimental.meta_agents.meta_agent import extract_class
from mesa.utils import _SerializableMethod


class CustomAgent(Agent):
    """A custom agent with additional attributes and methods."""

    def __init__(self, model):
        """A custom agent constructor."""
        super().__init__(model)
        self.custom_attribute = "custom_value"

    def custom_method(self):
        """A custom agent method."""
        return "custom_method_value"


class Listener(Agent):
    """Base agent whose method name collides with an injected callable."""

    def receive(self):
        """Identify the inherited implementation."""
        return "listener"


class Other:
    """Provide a distinct callable with the same method name."""

    def receive(self):
        """Identify the injected implementation."""
        return "other"


@pytest.fixture
def setup_agents():
    """Set up the model, membership manager, and agents for testing."""
    model = Model()
    MetaAgents(model)
    agent1 = CustomAgent(model)
    agent2 = Agent(model)
    agent3 = Agent(model)
    agent4 = Agent(model)
    agent4.custom_attribute = "custom_value"
    agents = [agent1, agent2, agent3, agent4]
    return model, agents


def test_create_records_attributes_and_methods(setup_agents):
    """Create a group with explicit attributes and methods."""
    model, agents = setup_agents

    def apply(team, /, **values):
        return values

    meta_agent = model.meta_agents.create(
        "MetaAgentClass",
        agents,
        meta_attributes={"attribute1": "value1"},
        meta_methods={"function1": lambda self: "function1", "apply": apply},
    )
    assert meta_agent.attribute1 == "value1"
    assert meta_agent.function1() == "function1"
    assert meta_agent.apply(self=42) == {"self": 42}
    assert set(model.meta_agents.members_of(meta_agent)) == set(agents)


@pytest.mark.parametrize("name", ["MetaAgentClass", "NewMetaAgentClass"])
def test_create_rejects_noncallable_methods(setup_agents, name):
    """Invalid methods fail immediately and leave existing bindings intact."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "MetaAgentClass", agents, meta_methods={"record": _record_power}
    )
    previous = team.record

    with pytest.raises(TypeError, match="first argument must be callable"):
        model.meta_agents.create(name, agents, meta_methods={"record": None})

    assert team.record is previous


def test_create_reuses_existing_class_for_new_instance(setup_agents):
    """Same class name with disjoint members creates a second instance."""
    model, agents = setup_agents
    meta_agent = model.meta_agents.create(
        "MetaAgentClass",
        [agents[0], agents[2]],
        meta_attributes={"attribute1": "value1"},
        meta_methods={"function1": lambda self: "function1"},
    )
    meta_agent2 = model.meta_agents.create(
        "MetaAgentClass",
        [agents[1], agents[3]],
        meta_attributes={"attribute2": "value2"},
        meta_methods={"function2": lambda self: "function2"},
    )
    assert meta_agent is not meta_agent2
    assert meta_agent.function1() == "function1"
    assert set(model.meta_agents.members_of(meta_agent)) == {agents[2], agents[0]}
    assert meta_agent2.function2() == "function2"
    assert set(model.meta_agents.members_of(meta_agent2)) == {agents[1], agents[3]}


def test_create_reuses_a_name_after_the_last_group_is_dissolved(setup_agents):
    """``create`` reuses a group name whose groups have all been dissolved.

    The rebuilt group gets the class already registered under that name
    rather than a newly defined one, and takes its members as usual.
    """
    model, agents = setup_agents

    team = model.meta_agents.create("TaskForce", [agents[0], agents[1]])
    original_class = type(team)
    model.meta_agents.dissolve(team)

    rebuilt = model.meta_agents.create("TaskForce", [agents[0], agents[1]])

    assert type(rebuilt) is original_class
    assert set(model.meta_agents.members_of(rebuilt)) == {agents[0], agents[1]}


def test_extract_class_does_not_depend_on_live_instances(setup_agents):
    """The class lookup answers from the dict key, not from a surviving agent.

    ``agents_by_type`` is keyed by the class, so the lookup must give the same
    answer whether or not any instance of that class is still alive.
    """
    model, agents = setup_agents

    team = model.meta_agents.create("Squad", [agents[0], agents[1]])
    group_class = type(team)
    while_alive = extract_class(model.agents_by_type, "Squad")

    model.meta_agents.dissolve(team)
    assert not model.agents_by_type[group_class], "bucket should be empty but kept"

    while_extinct = extract_class(model.agents_by_type, "Squad")

    assert while_alive is group_class
    assert while_extinct is group_class


def test_extract_class_returns_none_for_an_unknown_name(setup_agents):
    """A name no agent class carries still resolves to None."""
    model, _ = setup_agents

    assert extract_class(model.agents_by_type, "NoSuchClass") is None


def test_create_adds_to_existing_group_of_same_class(setup_agents):
    """Reusing a class name with an overlapping member extends that group."""
    model, agents = setup_agents
    meta_agent1 = model.meta_agents.create(
        "MetaAgentClass",
        [agents[0], agents[3]],
        meta_attributes={"attribute1": "value1"},
        meta_methods={"function1": lambda self: "function1"},
    )
    reused = model.meta_agents.create(
        "MetaAgentClass",
        [agents[1], agents[0], agents[2]],
    )
    assert reused is meta_agent1
    assert set(model.meta_agents.members_of(meta_agent1)) == {
        agents[0],
        agents[1],
        agents[2],
        agents[3],
    }
    assert meta_agent1.function1() == "function1"
    assert meta_agent1.attribute1 == "value1"


def test_create_registers_group_on_model(setup_agents):
    """Created groups are registered model agents."""
    model, agents = setup_agents
    meta_agent = model.meta_agents.create(
        "MetaAgentClass",
        agents,
        meta_attributes={"attribute1": "value1"},
        meta_methods={"function1": lambda self: "function1"},
    )
    model.step()
    assert meta_agent in model.agents
    assert meta_agent.function1() == "function1"
    assert meta_agent.attribute1 == "value1"


def test_evaluate_combination(setup_agents):
    """evaluate_combination returns the group and its score."""
    model, agents = setup_agents

    def evaluation_func(agent_set):
        return len(agent_set)

    result = MetaAgents.evaluate_combination(tuple(agents), evaluation_func)
    assert result is not None
    assert result[1] == len(agents)

    instance_result = model.meta_agents.evaluate_combination(
        tuple(agents), evaluation_func
    )
    assert instance_result == result


def test_find_combinations(setup_agents):
    """find_combinations scores and filters candidate groups."""
    model, agents = setup_agents

    def evaluation_func(agent_set):
        return len(agent_set)

    def filter_func(combinations):
        return [combo for combo in combinations if combo[1] > 2]

    combinations = model.meta_agents.find_combinations(
        set(agents),
        size=(2, 4),
        evaluation_func=evaluation_func,
        filter_func=filter_func,
    )
    assert len(combinations) > 0
    for combo in combinations:
        assert combo[1] > 2


def test_find_combinations_allows_zero_value(setup_agents):
    """Zero-valued evaluation results are preserved."""
    model, agents = setup_agents

    def evaluation_func(agent_group):
        return 0.0

    combinations = model.meta_agents.find_combinations(
        agents,
        size=2,
        evaluation_func=evaluation_func,
    )
    assert len(combinations) > 0
    assert combinations[0][1] == 0.0


def test_find_combinations_inclusive_tuple_size_bounds(setup_agents):
    """Tuple size bounds are inclusive and support equal bounds."""
    _model, agents = setup_agents

    def evaluation_func(agent_group):
        return len(agent_group)

    combinations = MetaAgents.find_combinations(
        agents,
        size=(2, 2),
        evaluation_func=evaluation_func,
    )
    assert len(combinations) == 6
    assert all(value == 2 for _, value in combinations)


def test_find_combinations_without_evaluation_func(setup_agents):
    """No evaluation function yields no combinations."""
    model, _agents = setup_agents
    result = model.meta_agents.find_combinations(
        model.agents, size=2, evaluation_func=None
    )
    assert result == []


def test_create_repeated_instances_with_descriptor_parent():
    """Multiple instances of the same class work with a descriptor parent."""
    model = Model()
    MetaAgents(model)
    grid = OrthogonalMooreGrid((10, 10), random=model.random)

    class Robot(CellAgent):
        """Simple Robot agent for testing."""

    agent1 = Robot(model)
    swarm1 = model.meta_agents.create(
        "Swarm",
        [agent1],
        CellAgent,
        meta_attributes={"cell": grid[2, 2]},
    )
    assert isinstance(swarm1, Agent)
    assert isinstance(swarm1, CellAgent)
    assert swarm1.cell == grid[2, 2]

    agent3 = Robot(model)
    agent4 = Robot(model)
    swarm2 = model.meta_agents.create(
        "Swarm",
        [agent3, agent4],
        CellAgent,
        meta_attributes={"cell": grid[5, 5]},
    )
    assert swarm2 is not swarm1
    assert isinstance(swarm2, Agent)
    assert isinstance(swarm2, CellAgent)
    assert swarm2.cell == grid[5, 5]
    assert swarm1.cell == grid[2, 2]


def _record_power(self):
    self.recorded_power = sum(
        agent.power for agent in self.model.meta_agents.members_of(self)
    )


def test_serializable_method_equality_and_hash():
    """Bindings retain native equality and stable hashes for unhashable owners."""
    first_owner, second_owner = [], []
    first = _SerializableMethod(_record_power, first_owner)
    second = _SerializableMethod(_record_power, second_owner)

    assert first_owner == second_owner
    assert first != second
    assert first == _SerializableMethod(_record_power, first_owner)
    assert first.__eq__(object()) is NotImplemented
    native = MethodType(_record_power, first_owner)
    assert first == native
    assert native == first
    assert hash(first) == hash(native)

    priorities = {first: 1}
    for name, replacement in (("__func__", len), ("__self__", second_owner)):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(first, name, replacement)
        with pytest.raises(AttributeError, match="immutable"):
            delattr(first, name)
        assert priorities[first] == 1
        assert priorities[native] == 1

    with pytest.raises(AttributeError, match="immutable"):
        first.__init__(_record_power, second_owner)
    assert priorities[first] == 1


def test_pickle_preserves_alias_of_inherited_method(setup_agents):
    """Pickle preserves the injected function despite an inherited name clash."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "AliasedListener", agents, Listener, meta_methods={"alias": Other.receive}
    )
    restored = pickle.loads(pickle.dumps(team))  # noqa: S301

    assert restored.alias() == "other"
    assert restored.receive() == "listener"
    assert team.alias() == "other"
    assert team.receive() == "listener"


def test_injected_alias_can_unsubscribe_native_method(setup_agents):
    """Equivalent injected and inherited methods identify the same subscriber."""
    model, agents = setup_agents
    received = []

    class Listener(Agent):
        def receive(self, signal):
            received.append(signal.additional_kwargs["new"])

    class Emitter(HasEmitters):
        value = Observable()

    team = model.meta_agents.create(
        "ListeningTeam", agents, Listener, meta_methods={"alias": Listener.receive}
    )
    emitter = Emitter()
    emitter.observe("value", ObservableSignals.CHANGED, team.alias)
    emitter.value = 1
    assert received == [1]

    emitter.unobserve("value", ObservableSignals.CHANGED, team.receive)
    emitter.value = 2
    assert received == [1]


def test_deepcopy_preserves_injected_callable(setup_agents):
    """Copy the team without copying the original callable's unpicklable owner."""
    model, agents = setup_agents

    class Recorder:
        def __init__(self):
            self.lock = Lock()

        def record(self, team):
            return team

    recorder = Recorder()
    team = model.meta_agents.create(
        "RecordedTeam", agents, meta_methods={"record": recorder.record}
    )
    copied = copy.deepcopy(team)

    assert copied is not team
    assert copied.record() is copied
    assert copied.record.__func__ is team.record.__func__


@pytest.mark.parametrize("copy_model", ["pickle", "deepcopy"])
def test_model_with_meta_agents_can_be_copied(setup_agents, copy_model):
    """A model with meta-agents survives pickling and deep-copying."""
    model, agents = setup_agents
    agents[0].power, agents[1].power = 2, 3
    original_team = model.meta_agents.create(
        "Team",
        agents[:2],
        meta_attributes={"size": 2},
        meta_methods={"record_power": _record_power},
    )
    model.meta_agents.create("Team", agents[2:], meta_attributes={"size": 2})
    model.schedule_event(original_team.record_power, at=1)
    agents[0].on_tick = original_team.record_power
    original_team.priorities = {original_team.record_power: 1}

    # Serialize the callback first to exercise reconstruction through a cycle.
    root = (original_team.record_power, model)
    if copy_model == "pickle":
        copied_method, copied = pickle.loads(pickle.dumps(root))  # noqa: S301
    else:
        copied_method, copied = copy.deepcopy(root)

    teams = [a for a in copied.agents if type(a).__name__ == "Team"]
    assert len(teams) == 2
    assert type(teams[0]) is type(teams[1])
    for team in teams:
        assert team.size == 2
        assert len(set(copied.meta_agents.members_of(team))) == 2

    copied.run_for(1)
    assert teams[0].recorded_power == 5
    assert teams[0].record_power.__self__ is teams[0]
    assert teams[0].record_power.__func__ is _record_power
    assert teams[0].priorities[teams[0].record_power] == 1
    assert next(iter(teams[0].priorities)) is teams[0].record_power
    assert copied_method is teams[0].record_power
    member = next(a for a in copied.agents if hasattr(a, "on_tick"))
    assert member.on_tick is teams[0].record_power
    assert not hasattr(teams[1], "record_power")
    assert not hasattr(original_team, "recorded_power")
