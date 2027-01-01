"""Track which agents belong to which groups (experimental).

A group is an ordinary agent, with its own class, state and behavior. ``Memberships``
only keeps track of who is in it::

    class Firm(Agent):
        @property
        def workers(self):
            return self.model.memberships.members_of(self)

    class Economy(Model):
        def __init__(self):
            super().__init__()
            self.memberships = Memberships(self)
            firm = Firm(self)
            self.memberships.add_member(group=firm, member=Agent(self))

An agent can be in several groups, and a group can be a member of another group. An
agent or group that is removed from the model also loses its memberships.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mesa.agent import Agent, AgentSet

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = ["MembershipEdge", "Memberships"]


@dataclass(frozen=True, slots=True)
class MembershipEdge:
    """One membership: an agent, the group it is in, and their relation."""

    agent: Agent
    group: Agent
    relation: Hashable


class Memberships:
    """The groups of each agent in a model, and the members of each group.

    A ``relation`` tells what an agent is in a group, such as ``"member"`` or
    ``"leader"``. An agent can have several relations with one group. A relation can be
    any hashable object, so it can also hold data that belongs to the membership, such
    as the hours someone works in a team.

    Agents and groups are always returned in the order of their ``unique_id``.
    """

    def __init__(self, model: Model) -> None:
        """Create an empty set of memberships for the agents of one model."""
        self.model = model
        # agent -> group -> relations, and group -> agent -> the same relations. The
        # relations are dicts without values, because a set has no fixed order.
        self._groups: dict[Agent, dict[Agent, dict[Hashable, None]]] = {}
        self._members: dict[Agent, dict[Agent, dict[Hashable, None]]] = {}
        model._register_agent_removal_callback(self._remove_agent)

    def add_member(
        self, *, group: Agent, member: Agent, relation: Hashable = "member"
    ) -> None:
        """Add a member to a group. Does nothing if it already has this relation.

        The arguments are keyword-only: both are agents, so Mesa can't tell when they
        are swapped.

        Raises:
            TypeError: If ``group`` or ``member`` is not an agent.
            ValueError: If ``group`` or ``member`` is not registered in the model.
        """
        for role, agent in (("group", group), ("member", member)):
            self._check(agent, role)
            if agent not in self.model.agents:
                raise ValueError(f"{role} {agent!r} is not registered in the model")

        relations = self._groups.get(member, {}).get(group, {})
        relations[relation] = None  # first, since this fails if it isn't hashable
        self._groups.setdefault(member, {})[group] = relations
        self._members.setdefault(group, {})[member] = relations

    def remove_member(
        self, *, group: Agent, member: Agent, relation: Hashable | None = None
    ) -> None:
        """Remove a member from a group, or only one of its relations with the group.

        Does nothing if there is no such membership.
        """
        self._check(group, "group")
        self._check(member, "member")
        relations = self._groups.get(member, {}).get(group)
        if relations is None:
            return
        if relation is None:
            relations.clear()
        else:
            relations.pop(relation, None)
        if not relations:
            self._unlink(group, member)

    def members_of(self, group: Agent, relation: Hashable | None = None) -> AgentSet:
        """Return the members of a group, or only those with one relation."""
        self._check(group, "group")
        return self._select(self._members.get(group, {}), relation)

    def groups_of(self, agent: Agent, relation: Hashable | None = None) -> AgentSet:
        """Return the groups an agent is in, or only those with one relation."""
        self._check(agent, "agent")
        return self._select(self._groups.get(agent, {}), relation)

    def query_memberships(
        self, agent: Agent, relation: Hashable | None = None
    ) -> list[MembershipEdge]:
        """Return each membership of an agent, both in groups and as a group.

        The list is sorted by agent and then by group. Several relations between the
        same two are in the order in which they were added.
        """
        self._check(agent, "agent")
        pairs = {(agent, group): r for group, r in self._groups.get(agent, {}).items()}
        pairs |= {(m, agent): r for m, r in self._members.get(agent, {}).items()}
        return [
            MembershipEdge(member, group, rel)
            for member, group in sorted(
                pairs, key=lambda pair: (pair[0].unique_id, pair[1].unique_id)
            )
            for rel in pairs[member, group]
            if relation is None or rel == relation
        ]

    def _check(self, agent: Any, role: str) -> None:
        """Raise if this isn't an agent of this model. It may be removed already."""
        if not isinstance(agent, Agent):
            raise TypeError(f"{role} must be an Agent, got {type(agent).__name__}")
        if agent.model is not self.model:
            raise ValueError(
                f"{role} {agent!r} is not registered in the model: it is in another one"
            )

    def _select(
        self, linked: dict[Agent, dict[Hashable, None]], relation: Hashable | None
    ) -> AgentSet:
        agents = [a for a, r in linked.items() if relation is None or relation in r]
        agents.sort(key=lambda agent: agent.unique_id)
        return AgentSet(agents, random=self.model.random)

    def _unlink(self, group: Agent, member: Agent) -> None:
        """Delete a pair from both indexes, which then don't keep the agents alive."""
        for index, key, other in (
            (self._groups, member, group),
            (self._members, group, member),
        ):
            del index[key][other]
            if not index[key]:
                del index[key]

    def _remove_agent(self, agent: Agent) -> None:
        """Delete all memberships of an agent that leaves the model."""
        for group in tuple(self._groups.get(agent, ())):
            self._unlink(group, agent)
        for member in tuple(self._members.get(agent, ())):
            self._unlink(agent, member)
