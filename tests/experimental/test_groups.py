"""Tests for groups of agents."""

import copy
import gc
import pickle
import random
import weakref

import pytest

from mesa import Agent, Model
from mesa.agent import AgentSet
from mesa.experimental.groups import Members, groups_of


class Team(Agent):
    """A group with two sets of members."""

    def __init__(self, model):
        """Create a team without members."""
        super().__init__(model)
        self.people = Members(self)
        self.leaders = Members(self)


@pytest.fixture
def model():
    """Create an empty model."""
    return Model(rng=42)


def test_groups_overlap_and_nest(model):
    """An agent can be in several groups, and a group can be in a group."""
    team, club, company = Team(model), Team(model), Team(model)
    alice, bob = Agent(model), Agent(model)
    assert groups_of(alice) == []
    team.people.add(bob)
    team.people.add(alice)
    club.people.add(alice)
    company.people.add(team)

    assert list(team.people) == [bob, alice]
    assert groups_of(alice) == [team, club]
    assert groups_of(team) == [company]

    team.people.remove(alice)
    assert list(team.people) == [bob]
    assert groups_of(alice) == [club]
    with pytest.raises(KeyError):
        team.people.remove(alice)
    team.people.discard(alice)


def test_sets_of_one_group_are_separate(model):
    """Two sets with the same members are equal, but not the same."""
    team, alice = Team(model), Agent(model)
    team.people.add(alice)
    team.leaders.add(alice)
    assert groups_of(alice) == [team]

    team.leaders.remove(alice)
    assert alice in team.people
    assert groups_of(alice) == [team]
    alice.remove()
    assert len(team.people) == 0


def test_data(model):
    """Data belongs to one membership, and goes when the member leaves."""
    team, club, alice, bob = Team(model), Team(model), Agent(model), Agent(model)
    team.people.add(alice, 8)
    club.people.add(alice, 2)
    team.people.add(bob)
    assert [team.people.data(a) for a in (alice, bob)] == [8, None]
    assert club.people.data(alice) == 2

    team.people.add(alice)
    assert team.people.data(alice) == 8
    team.people.add(alice, 16)
    assert team.people.data(alice) == 16

    team.people.discard(alice)
    with pytest.raises(KeyError):
        team.people.data(alice)
    team.people.add(alice)
    assert team.people.data(alice) is None


def test_works_as_agentset(model):
    """Changes in place keep the links and the data, and other sets are separate."""
    team = Team(model)
    agents = [Agent(model) for _ in range(6)]
    for agent in agents:
        team.people.add(agent, agent.unique_id)

    team.people.sort(lambda agent: -agent.unique_id, inplace=True)
    assert list(team.people) == agents[::-1]
    team.people.shuffle(inplace=True)
    team.people.select(lambda agent: agent in agents[:4], inplace=True)
    team.people -= {agents[3]}
    assert set(team.people) == set(agents[:3])
    assert [team.people.data(a) for a in agents[:3]] == [
        a.unique_id for a in agents[:3]
    ]
    assert [groups_of(a) for a in agents] == [[team]] * 3 + [[]] * 3

    for other in (
        team.people.select(),
        team.people.select(at_most=3),
        team.people.shuffle(),
        team.people | team.leaders,
        copy.copy(team.people),
    ):
        assert type(other) is AgentSet
        other.remove(agents[0])
    assert agents[0] in team.people

    team.people.clear()
    assert groups_of(agents[0]) == []


def test_add_rejects_what_is_not_in_the_model(model):
    """Nothing changes if the agent or the group isn't in the model."""
    team, gone, alice = Team(model), Team(model), Agent(model)
    gone.remove()

    with pytest.raises(TypeError, match="must be an Agent, got str"):
        team.people.add("Alice")
    with pytest.raises(ValueError, match=r"member .* is not registered"):
        team.people.add(gone)
    with pytest.raises(ValueError, match=r"member .* is not registered"):
        team.people.add(copy.deepcopy(alice))
    with pytest.raises(ValueError, match=r"group .* is not registered"):
        gone.people.add(alice)
    assert len(team.people) == len(gone.people) == 0
    assert groups_of(alice) == []


@pytest.mark.parametrize("context", ["suppress", "batch"])
def test_removal_does_not_wait_for_signals(model, context):
    """A removed agent leaves and a removed group is empty at once. Both can be freed."""
    team, club, alice, bob = Team(model), Team(model), Agent(model), Agent(model)
    for group in (team, club):
        group.people.add(alice, 8)
        group.people.add(bob)

    with getattr(model, context)():
        alice.remove()
        club.remove()
        assert list(team.people) == [bob]
        assert len(club.people) == 0
        assert groups_of(bob) == [team]

    references = [weakref.ref(alice), weakref.ref(club)]
    del alice, club, group
    gc.collect()
    assert [reference() for reference in references] == [None, None]


def assert_same(model, expected):
    """Compare a model with a plain dict of {(group id, set, member id): data}."""
    for agent in model.agents:
        i = agent.unique_id
        groups = [group.unique_id for group in groups_of(agent)]
        assert sorted(groups) == sorted({g for g, _, m in expected if m == i})
        for name in ("people", "leaders"):
            members = getattr(agent, name)
            assert {m.unique_id: members.data(m) for m in members} == {
                m: data for (g, n, m), data in expected.items() if (g, n) == (i, name)
            }


@pytest.mark.parametrize("seed", range(5))
def test_random_changes(model, seed):
    """Many changes give the same groups as a plain dict, also in a copied model."""
    rand = random.Random(seed)
    teams = [Team(model) for _ in range(10)]
    expected = {}

    for data in range(300):
        group, member = rand.choices(teams, k=2)
        name = rand.choice(["people", "leaders"])
        key = (group.unique_id, name, member.unique_id)
        action = rand.random()
        if action < 0.6:
            getattr(group, name).add(member, data)
            expected[key] = data
        elif action < 0.95:
            getattr(group, name).discard(member)
            expected.pop(key, None)
        else:
            teams.remove(group)
            group.remove()
            i = group.unique_id
            expected = {k: v for k, v in expected.items() if i not in (k[0], k[2])}
            teams.append(Team(model))
        assert_same(model, expected)

    for copied in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):  # noqa: S301
        assert_same(copied, expected)
        # The copy still cleans up, and doesn't change the original
        i = teams[0].unique_id
        next(agent for agent in copied.agents if agent.unique_id == i).remove()
        rest = {k: v for k, v in expected.items() if i not in (k[0], k[2])}
        assert_same(copied, rest)
        assert_same(model, expected)
