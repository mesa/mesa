"""Tests for meta-agent creation, discovery helpers, and group reuse."""

import copy
import gc
import pickle
from threading import Lock

import pytest

from mesa import Agent, Model
from mesa.agentset import AgentSet
from mesa.discrete_space.cell_agent import CellAgent
from mesa.discrete_space.grid import OrthogonalMooreGrid
from mesa.experimental.mesa_signals import HasEmitters, Observable, ObservableSignals
from mesa.experimental.meta_agents import MetaAgents
from mesa.experimental.meta_agents.meta_agent import (
    _build_meta_agent_class,
    extract_class,
)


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


class Slotted(Agent):
    """Agent that stores its handler in a slot."""

    __slots__ = ("receive",)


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


def test_replacing_a_meta_method_only_changes_that_group(setup_agents):
    """An injected override is local to the group, even when the class is shared."""
    model, agents = setup_agents
    groups = model.meta_agents
    team = groups.create(
        "Team", agents[:1], Listener, meta_methods={"receive": Other.receive}
    )
    peer = groups.create("Team", agents[1:], Listener)
    saved = team.receive

    groups.create("Team", agents[:1], meta_methods={"receive": lambda self: "new"})

    assert team.receive() == "new"
    assert saved() == "other"
    assert peer.receive() == "listener"
    assert type(peer).receive is Listener.receive

    del team.receive
    assert team.receive() == "listener"


def test_meta_method_can_share_a_name_with_an_attribute(setup_agents):
    """An injected name remains an ordinary attribute on other instances."""
    model, agents = setup_agents
    groups = model.meta_agents
    peer = groups.create("Team", agents[:1], meta_attributes={"status": None})
    team = groups.create("Team", agents[1:], meta_methods={"status": Other.receive})

    assert peer.status is None
    peer.status = "ready"
    assert team.status() == "other"
    assert peer.status == "ready"
    del peer.status
    assert not hasattr(peer, "status")
    with pytest.raises(AttributeError):
        del peer.status


def test_meta_method_respects_an_inherited_slot(setup_agents):
    """Injecting a method must leave an existing peer's slot accessible."""
    model, agents = setup_agents
    peer = model.meta_agents.create(
        "SlottedTeam", agents[:1], Slotted, meta_attributes={"receive": "original"}
    )
    team = model.meta_agents.create(
        "SlottedTeam", agents[1:], Slotted, meta_methods={"receive": Other.receive}
    )

    assert team.receive() == "other"
    assert type(team).receive is Slotted.receive
    assert peer.receive == "original"
    del peer.receive
    assert not hasattr(peer, "receive")


def test_meta_method_passes_a_bound_method_to_property_setter(setup_agents):
    """The setter must receive a callable even after a special method override."""

    class WithHandler(Agent):
        @property
        def receive(self):
            return self.handler

        @receive.setter
        def receive(self, value):
            if not callable(value):
                raise TypeError("receive must be callable")
            self.handler = value

    model, agents = setup_agents
    team = model.meta_agents.create(
        "HandlerTeam",
        agents,
        WithHandler,
        meta_methods={"__str__": Other.receive, "receive": Other.receive},
    )

    assert team.handler is team.receive
    assert team.handler.__self__ is team
    assert team.receive() == "other"


def test_observable_meta_method_emits_only_when_the_binding_changes(setup_agents):
    """Subscribers can call the new method, and reinjecting it emits no change."""

    class WithObservable(Agent, HasEmitters):
        receive = Observable()

    model, agents = setup_agents
    groups = model.meta_agents
    team = groups.create("ObservableTeam", agents, WithObservable)
    calls = []

    def on_change(message):
        calls.append(message.additional_kwargs["new"]())

    team.observe("receive", ObservableSignals.CHANGED, on_change)
    for _ in range(2):
        groups.create("ObservableTeam", agents, meta_methods={"receive": Other.receive})

    assert calls == ["other"]


def test_injected_special_method_only_affects_explicit_lookup(setup_agents):
    """An instance override of __str__ must not change Python's implicit lookup."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "StringTeam",
        agents,
        meta_methods={"__str__": Other.receive, "step": Other.receive},
    )

    assert team.__str__() == "other"
    assert team.step() == "other"
    assert str(team) == Agent.__str__(team)


def test_injected_binding_is_immutable(setup_agents):
    """A saved method can safely be used as a dictionary key."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "Team", agents, meta_methods={"step": Other.receive}
    )
    method = team.step
    priorities = {method: 1}

    for name in ("__func__", "__self__", "__call__"):
        with pytest.raises(AttributeError):
            setattr(method, name, None)
        with pytest.raises(AttributeError):
            delattr(method, name)

    assert priorities[team.step] == 1
    assert method() == "other"


def test_meta_method_leaves_ordinary_agent_class_unchanged(setup_agents):
    """Binding a group method must leave the user's agent class unchanged."""
    model, agents = setup_agents
    agent, member = agents[:2]
    model.meta_agents.add_member(agent, member)

    group = model.meta_agents.create(
        "CustomAgent", [member], meta_methods={"receive": Other.receive}
    )

    assert group.receive() == "other"
    assert group.receive.__self__ is group
    assert "receive" not in dir(CustomAgent)


@pytest.mark.parametrize("removal", ["remove", "dissolve"])
@pytest.mark.parametrize(
    ("base", "extra_methods"),
    [(Agent, {}), (Slotted, {"receive": Other.receive, "__str__": Other.receive})],
)
def test_removed_team_stops_receiving_signals_without_gc(
    setup_agents, removal, base, extra_methods
):
    """A meta method should not keep its own team alive until cyclic GC runs."""
    model, agents = setup_agents
    calls = []

    def on_time(team, message):
        calls.append(team.name)

    team = model.meta_agents.create(
        "Team", agents, base, meta_methods={"on_time": on_time, **extra_methods}
    )
    teams = AgentSet([team], random=model.random)
    model.observe("time", ObservableSignals.CHANGED, team.on_time)
    if removal == "remove":
        team.remove()
    else:
        model.meta_agents.dissolve(team)

    # Like an ordinary agent, a removed team still reacts while we hold it.
    model.run_for(1)
    assert calls == ["Team"]

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del team
        model.run_for(1)
        assert calls == ["Team"]
        assert not teams
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("when", ["before", "after"])
def test_saved_meta_method_keeps_its_team_alive(setup_agents, when):
    """A saved method owns its team regardless of when it was retrieved."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "Team", agents, meta_methods={"get_name": lambda self: self.name}
    )
    if when == "before":
        get_name = team.get_name
        team.remove()
    else:
        team.remove()
        get_name = team.get_name
    del team
    gc.collect()

    assert get_name() == "Team"
    assert get_name.__self__.get_name is get_name


def test_create_registers_group_on_model(setup_agents):
    """Created groups are registered model agents."""
    model, agents = setup_agents
    meta_agent = model.meta_agents.create(
        "MetaAgentClass",
        agents,
        meta_attributes={"attribute1": "value1"},
        meta_methods={"function1": lambda self: "function1"},
    )
    model.run_for(1)
    assert meta_agent in model.agents
    assert meta_agent.function1() == "function1"
    assert meta_agent.attribute1 == "value1"


def test_invalid_meta_methods_do_not_register_group(setup_agents):
    """An invalid method leaves no group or class behind on a failed creation."""
    model, agents = setup_agents
    types_before = set(model.agents_by_type)

    with pytest.raises(
        TypeError, match=r"meta_methods\['record'\] must be callable, got NoneType"
    ):
        model.meta_agents.create("Team", agents, meta_methods={"record": None})

    assert set(model.agents) == set(agents)
    assert set(model.agents_by_type) == types_before

    team = model.meta_agents.create("Team", agents, meta_methods={"record": Agent.step})
    assert set(model.agents_by_type[type(team)]) == {team}


def test_invalid_meta_methods_leave_reused_group_unchanged(setup_agents):
    """A later invalid method must not partially update an existing group."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "Team",
        agents[:1],
        meta_attributes={"status": "original"},
        meta_methods={"record": _record_power, "update": Agent.step},
    )
    original_record, original_update = team.record, team.update

    with pytest.raises(
        TypeError, match=r"meta_methods\['update'\] must be callable, got int"
    ):
        model.meta_agents.create(
            "Team",
            agents,
            meta_attributes={"status": "changed"},
            meta_methods={"record": CustomAgent.custom_method, "update": 42},
        )

    assert team.status == "original"
    assert team.record is original_record
    assert team.update is original_update
    assert set(model.meta_agents.members_of(team)) == {agents[0]}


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


def test_pickle_preserves_alias_of_inherited_method(setup_agents):
    """Pickle preserves the injected function despite an inherited name clash."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "AliasedListener", agents, Listener, meta_methods={"alias": Other.receive}
    )
    data = pickle.dumps(team)
    # Rebuild the class as in a fresh process, without any installed descriptors.
    _build_meta_agent_class.cache_clear()
    restored = pickle.loads(data)  # noqa: S301

    assert type(restored) is not type(team)
    assert restored.alias() == "other"
    assert restored.receive() == "listener"
    assert team.alias() == "other"
    assert team.receive() == "listener"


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


def test_shallow_copy_has_its_own_method_binding(setup_agents):
    """Looking up a method on a copy must not evict a saved method on the original."""
    model, agents = setup_agents
    team = model.meta_agents.create(
        "Team", agents, meta_methods={"record": _record_power}
    )
    saved = team.record
    copied = copy.copy(team)
    other = copied.record

    assert other.__self__ is copied
    assert team.record is saved
    assert copied.record is other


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
