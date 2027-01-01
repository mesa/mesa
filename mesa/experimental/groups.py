"""Groups of agents (experimental).

A group is an ordinary agent, with its own class, state and behavior. It keeps its
members in ``Members``, an ``AgentSet`` that agents leave when they are removed::

    class Firm(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.workers = Members(self)

    firm.workers.add(alice)
    groups_of(alice)  # [firm]
    alice.remove()  # also leaves firm.workers

An agent can be in several groups, and a group can be a member of another group.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from mesa.agent import Agent, AgentSet

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = ["Members", "groups_of"]


class _MemberSets:
    """All member sets of one model, to find the groups of an agent and to clean up."""

    def __init__(self, model: Model) -> None:
        self.with_member: dict[Agent, list[Members]] = {}
        self.of_group: dict[Agent, list[Members]] = {}
        model._register_agent_removal_callback(self._remove_agent)

    def _remove_agent(self, agent: Agent) -> None:
        for members in self.with_member.get(agent, ()):
            members.discard(agent)
        for members in self.of_group.pop(agent, ()):
            members.clear()


class Members[A: Agent](AgentSet[A]):
    """The members of a group, in the order in which they joined.

    Works like any other ``AgentSet``, and also:

    - An agent that is removed from the model leaves the set. If the group is removed,
      all members leave.
    - ``groups_of`` finds the group of each member.
    - It can keep data about each member, such as the hours someone works in a team.

    Create the set once, in the ``__init__`` of the group. A group can have several, such
    as ``people`` and ``leaders``. Methods that make a new set, such as ``select``, return
    a normal ``AgentSet``.
    """

    def __init__(self, group: Agent) -> None:
        """Create an empty set of members for a group."""
        super().__init__([], random=group.model.random)
        self.group = group
        self._data: dict[A, Any] = {}
        if not hasattr(group.model, "_member_sets"):
            group.model._member_sets = _MemberSets(group.model)
        group.model._member_sets.of_group.setdefault(group, []).append(self)

    def add(self, agent: A, data: Any = None) -> None:
        """Add an agent, optionally with data about its membership.

        If the agent is a member already, only the data changes, if you give any.

        Raises:
            TypeError: If it isn't an agent.
            ValueError: If the agent or the group is not registered in the model.
        """
        if not isinstance(agent, Agent):
            raise TypeError(f"a member must be an Agent, got {type(agent).__name__}")
        model = self.group.model
        for role, entity in (("member", agent), ("group", self.group)):
            if entity not in model.agents:
                raise ValueError(f"{role} {entity!r} is not registered in the model")

        if agent not in self:
            super().add(agent)
            model._member_sets.with_member.setdefault(agent, []).append(self)
        if data is not None:
            self._data[agent] = data

    def discard(self, agent: A) -> None:
        """Remove an agent and its data, if it is a member."""
        if agent not in self:
            return
        super().discard(agent)
        self._data.pop(agent, None)
        # By identity: sets with the same members are equal
        with_member = self.group.model._member_sets.with_member
        others = [members for members in with_member[agent] if members is not self]
        if others:
            with_member[agent] = others
        else:
            del with_member[agent]

    def remove(self, agent: A) -> None:
        """Remove an agent and its data, or raise a KeyError if it isn't a member."""
        if agent not in self:
            raise KeyError(agent)
        self.discard(agent)

    def data(self, agent: A) -> Any:
        """Return the data of a member, or None if it was added without.

        Raises:
            KeyError: If the agent isn't a member.
        """
        if agent not in self:
            raise KeyError(agent)
        return self._data.get(agent)

    def _update(self, agents: Iterable[A]) -> Members[A]:
        """Keep only these members, in this order."""
        kept = dict.fromkeys(agents)
        for agent in list(self):
            if agent not in kept:
                self.discard(agent)
        return super()._update(kept)

    def _from_iterable(self, it: Iterable[A]) -> AgentSet[A]:
        return AgentSet(it, self.random)

    def __copy__(self) -> AgentSet[A]:
        """Return a normal AgentSet, as the group has only one of this set."""
        return AgentSet(self, self.random)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for pickle and deepcopy."""
        return self.__dict__ | {"_agents": list(self)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the state."""
        self.__dict__.update(state)
        self._agents = weakref.WeakKeyDictionary(dict.fromkeys(state["_agents"]))


def groups_of(agent: Agent) -> list[Agent]:
    """Return the groups an agent is in, in the order in which it joined them.

    A group is in the list once, also if the agent is in several of its member sets.
    """
    member_sets = getattr(agent.model, "_member_sets", None)
    if member_sets is None:
        return []
    found = member_sets.with_member.get(agent, ())
    return list(dict.fromkeys(members.group for members in found))
