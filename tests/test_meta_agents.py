"""Tests for meta-agent creation, discovery helpers, and group reuse."""

import copy
import pickle
from threading import Lock

import pytest

from mesa import Agent, Model
from mesa.discrete_space.cell_agent import FixedAgent, FixedCell
from mesa.discrete_space.grid import OrthogonalMooreGrid
from mesa.experimental.meta_agents import MetaAgents
from mesa.experimental.meta_agents.meta_agent import extract_class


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
    _model, agents = setup_agents
    group = tuple(agents)
    assert MetaAgents.evaluate_combination(group, len) == (group, 4)
    assert MetaAgents.evaluate_combination(group, None) is None


def test_find_combinations(setup_agents):
    """Groups without a score are left out, and a filter can leave out more."""
    model, agents = setup_agents
    find = model.meta_agents.find_combinations

    def score(group):
        """Score 0 for each group with the first agent, and nothing for others."""
        return 0.0 if agents[0] in group else None

    assert [value for _, value in find(agents, 3, score)] == [0.0] * 3
    assert len(find(agents, (2, 3), score, lambda found: found[:1])) == 1
    assert find(agents, 2) == []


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


def test_create_defers_membership_getter(setup_agents):
    """Setting a property must not read it before membership is recorded."""
    model, agents = setup_agents
    api = model.meta_agents

    class TeamAgent(Agent):
        """A team whose budget is readable only once it has members."""

        @property
        def budget(self):
            """Return the team's budget."""
            assert api.members_of(self)
            return self._budget

        @budget.setter
        def budget(self, value):
            self._budget = value

    group = api.create("Team", agents, TeamAgent, meta_attributes={"budget": 100})
    assert group.budget == 100


def test_create_calls_setattr_hook(setup_agents):
    """Reapply initial attributes through the custom assignment hook."""
    model, agents = setup_agents
    assignments = []

    class TrackingAgent(Agent):
        """Record attribute assignments."""

        def __setattr__(self, key, value):
            assignments.append((key, value))
            super().__setattr__(key, value)

    model.meta_agents.create("Team", agents, TrackingAgent, meta_attributes={"size": 4})
    assert ("size", 4) in assignments


def test_create_fixed_agent_with_cell():
    """Creating a fixed group assigns its cell exactly once."""
    model = Model(rng=42)
    api = MetaAgents(model)
    member = Agent(model)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cell = grid[1, 1]

    group = api.create("Depot", [member], FixedAgent, meta_attributes={"cell": cell})

    assert group in model.agents
    assert group.cell is cell
    assert cell.agents == [group]
    assert len(api.query_memberships(group)) == 1
    assert list(api.members_of(group)) == [member]
    assert list(api.groups_of(member)) == [group]


def test_create_fixed_agent_custom_cell_property():
    """Custom cell setters that allow repeated writes must not trigger the getter."""
    model = Model(rng=42)
    api = MetaAgents(model)
    member = Agent(model)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cell = grid[1, 1]

    class CustomCellFixedAgent(FixedAgent):
        """A FixedAgent whose cell getter requires recorded membership."""

        @property
        def cell(self):
            assert api.members_of(self)
            return self._mesa_cell

        @cell.setter
        def cell(self, value):
            if self._mesa_cell is value:
                return
            FixedCell.cell.fset(self, value)

    group = api.create(
        "Depot", [member], CustomCellFixedAgent, meta_attributes={"cell": cell}
    )

    assert group.cell is cell
    assert cell.agents == [group]
    assert list(api.members_of(group)) == [member]


def test_create_fixed_agent_custom_cell_getter_with_builtin_setter():
    """Overriding only FixedCell.cell's getter still skips the duplicate write."""
    model = Model(rng=42)
    api = MetaAgents(model)
    member = Agent(model)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cell = grid[1, 1]

    class CustomGetterFixedAgent(FixedAgent):
        """A FixedAgent that keeps FixedCell's setter but gates reads on membership."""

        @FixedCell.cell.getter
        def cell(self):
            assert api.members_of(self)
            return self._mesa_cell

    group = api.create(
        "Depot", [member], CustomGetterFixedAgent, meta_attributes={"cell": cell}
    )

    assert group.cell is cell
    assert cell.agents == [group]
    assert list(api.members_of(group)) == [member]


def test_create_fixed_agent_none_cell_calls_setattr():
    """Setting cell=None still runs a subclass __setattr__ hook."""
    model = Model(rng=42)
    api = MetaAgents(model)
    member = Agent(model)
    assignments = []

    class TrackingFixedAgent(FixedAgent):
        """Record attribute assignments."""

        def __setattr__(self, key, value):
            assignments.append((key, value))
            super().__setattr__(key, value)

    group = api.create(
        "Depot", [member], TrackingFixedAgent, meta_attributes={"cell": None}
    )

    assert ("cell", None) in assignments
    assert group.cell is None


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
    restored = pickle.loads(pickle.dumps(team))  # noqa: S301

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
