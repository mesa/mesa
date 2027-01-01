"""Tests for tracking which agents belong to which groups."""

import copy
import gc
import pickle
import random
import weakref

import pytest

from mesa import Agent, Model
from mesa.experimental.memberships import MembershipEdge, Memberships


@pytest.fixture
def memberships():
    """Memberships of a new model."""
    return Memberships(Model(rng=42))


def add_agents(memberships, n):
    """Create agents in the model of these memberships."""
    return [Agent(memberships.model) for _ in range(n)]


def test_groups_overlap_and_nest(memberships):
    """An agent can be in several groups, and a group can be in a group."""
    firm, union, holding, alice, bob = add_agents(memberships, 5)
    memberships.add_member(group=firm, member=bob)
    memberships.add_member(group=firm, member=alice)
    memberships.add_member(group=union, member=alice)
    memberships.add_member(group=holding, member=firm)

    # In the order of their unique_id, not of joining
    assert list(memberships.members_of(firm)) == [alice, bob]
    assert list(memberships.groups_of(alice)) == [firm, union]
    assert list(memberships.members_of(holding)) == [firm]
    assert memberships.query_memberships(firm) == [
        MembershipEdge(firm, holding, "member"),
        MembershipEdge(alice, firm, "member"),
        MembershipEdge(bob, firm, "member"),
    ]

    memberships.remove_member(group=firm, member=alice)
    assert list(memberships.members_of(firm)) == [bob]
    assert list(memberships.groups_of(alice)) == [union]


class Job:
    """Data that belongs to one membership."""

    hours = 8


def test_relations(memberships):
    """Relations filter, keep the order in which they were added, and can hold data."""
    team, alice, bob = add_agents(memberships, 3)
    jobs = [Job(), Job()]
    for relation in ("member", "leader", *jobs, "member"):
        memberships.add_member(group=team, member=alice, relation=relation)
    memberships.add_member(group=team, member=bob)

    assert list(memberships.members_of(team, "leader")) == [alice]
    assert list(memberships.groups_of(bob, "leader")) == []
    relations = [edge.relation for edge in memberships.query_memberships(alice)]
    assert relations == ["member", "leader", *jobs]
    (edge,) = memberships.query_memberships(team, jobs[0])
    assert edge.relation is jobs[0]

    memberships.remove_member(group=team, member=alice, relation="leader")
    memberships.remove_member(group=team, member=alice, relation="unknown")
    assert len(memberships.query_memberships(alice)) == 3
    memberships.remove_member(group=team, member=alice)
    assert list(memberships.members_of(team)) == [bob]


def test_agent_in_itself_is_one_membership(memberships):
    """An agent that is its own member has one membership, not two."""
    (agent,) = add_agents(memberships, 1)
    memberships.add_member(group=agent, member=agent)
    assert len(memberships.query_memberships(agent)) == 1
    agent.remove()
    assert memberships.query_memberships(agent) == []


@pytest.mark.parametrize("name", ["members_of", "groups_of", "query_memberships"])
def test_queries_reject_what_is_not_in_the_model(memberships, name):
    """Names, ids and agents of another model, such as a copy, raise an error."""
    (team,) = add_agents(memberships, 1)
    query = getattr(memberships, name)

    with pytest.raises(TypeError, match="must be an Agent, got str"):
        query("Team")
    with pytest.raises(ValueError, match="in another one"):
        query(copy.deepcopy(team))


@pytest.mark.parametrize("name", ["add_member", "remove_member"])
@pytest.mark.parametrize("role", ["group", "member"])
def test_changes_reject_what_is_not_in_the_model(memberships, name, role):
    """Both arguments are checked, and have to be given by name."""
    team, alice = add_agents(memberships, 2)
    change = getattr(memberships, name)
    agents = {"group": team, "member": alice}

    with pytest.raises(TypeError, match=f"{role} must be an Agent, got str"):
        change(**agents | {role: "Team"})
    with pytest.raises(ValueError, match=f"{role} .* in another one"):
        change(**agents | {role: copy.deepcopy(team)})
    with pytest.raises(TypeError, match="positional"):
        change(team, alice)


def test_failed_add_changes_nothing(memberships):
    """A removed agent or a relation that can't be hashed leaves no trace."""
    team, alice, bob = add_agents(memberships, 3)
    bob.remove()

    with pytest.raises(ValueError, match=r"member .* is not registered"):
        memberships.add_member(group=team, member=bob)
    with pytest.raises(ValueError, match=r"group .* is not registered"):
        memberships.add_member(group=bob, member=team)
    with pytest.raises(TypeError, match="unhashable"):
        memberships.add_member(group=team, member=alice, relation=["leader"])

    assert len(memberships.members_of(team)) == 0
    assert len(memberships.groups_of(alice)) == 0


@pytest.mark.parametrize("context", ["suppress", "batch"])
def test_removal_does_not_wait_for_signals(memberships, context):
    """A removed agent or group loses its memberships at once, and can be freed."""
    model = memberships.model
    team, club, alice, bob = add_agents(memberships, 4)
    for group in (team, club):
        memberships.add_member(group=group, member=alice)
        memberships.add_member(group=group, member=bob)

    with getattr(model, context)():
        alice.remove()
        club.remove()
        assert list(memberships.members_of(team)) == [bob]
        assert list(memberships.groups_of(bob)) == [team]

    references = [weakref.ref(alice), weakref.ref(club)]
    del alice, club, group
    gc.collect()
    assert [reference() for reference in references] == [None, None]


def assert_same(memberships, expected):
    """Compare every query with a plain set of (member id, group id, relation)."""
    agents = {agent.unique_id: agent for agent in memberships.model.agents}
    assert {i for edge in expected for i in edge[:2]} <= set(agents)
    for i, agent in agents.items():
        edges = [
            (edge.agent.unique_id, edge.group.unique_id, edge.relation)
            for edge in memberships.query_memberships(agent)
        ]
        assert sorted(edges) == sorted(e for e in expected if i in e[:2])
        for relation in (None, "member", "leader"):
            kept = [e for e in expected if relation in (None, e[2])]
            members = [a.unique_id for a in memberships.members_of(agent, relation)]
            assert members == sorted({m for m, g, _ in kept if g == i})
            groups = [a.unique_id for a in memberships.groups_of(agent, relation)]
            assert groups == sorted({g for m, g, _ in kept if m == i})


@pytest.mark.parametrize("seed", range(5))
def test_random_changes(memberships, seed):
    """Many changes give the same memberships as a plain set, also in a copied model."""
    rand = random.Random(seed)
    model = memberships.model
    model.memberships = memberships
    agents = add_agents(memberships, 12)
    expected = set()

    for _ in range(300):
        group, member = rand.choices(agents, k=2)
        relation = rand.choice(["member", "leader"])
        ids = (member.unique_id, group.unique_id)
        action = rand.random()
        if action < 0.6:
            memberships.add_member(group=group, member=member, relation=relation)
            expected.add((*ids, relation))
        elif action < 0.8:
            memberships.remove_member(group=group, member=member, relation=relation)
            expected.discard((*ids, relation))
        elif action < 0.95:
            memberships.remove_member(group=group, member=member)
            expected = {e for e in expected if e[:2] != ids}
        else:
            agents.remove(group)
            group.remove()
            expected = {e for e in expected if group.unique_id not in e[:2]}
            agents += add_agents(memberships, 1)
        assert_same(memberships, expected)

    for copied in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):  # noqa: S301
        assert_same(copied.memberships, expected)
        # The copy still cleans up, and doesn't change the original
        copied.agents[0].remove()
        removed = agents[0].unique_id
        assert_same(copied.memberships, {e for e in expected if removed not in e[:2]})
        assert_same(memberships, expected)
