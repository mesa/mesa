"""Membership manager for meta-agents."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

from mesa.agent import Agent, AgentSet
from mesa.experimental.mesa_signals import ModelSignals
from mesa.experimental.mesa_signals.signals_util import Message

from .backend import MembershipBackend, RelationKey, Triplet
from .meta_agent import (
    MetaAgent,
    _create_meta_agent_instance,
    _deduplicate_preserving_order,
    _unique_id_sort_key,
)


def _triplet_sort(triplet: Triplet) -> tuple[int, int, str]:
    """Return a sort key based on agent ID, group ID, and relation."""
    return (
        _unique_id_sort_key(triplet[0]),
        _unique_id_sort_key(triplet[1]),
        repr(triplet[2]),
    )


@dataclass(frozen=True, slots=True)
class MembershipEdge:
    """A membership edge with live agent and group objects."""

    agent: Any
    group: Any
    relation: RelationKey


@dataclass(frozen=True, slots=True)
class MembershipView:
    """Read-only snapshot of memberships for one entity."""

    subject: Any
    memberships: tuple[MembershipEdge, ...]

    def __iter__(self):
        """Iterate over the resolved memberships."""
        return iter(self.memberships)

    def __len__(self) -> int:
        """Return the number of resolved memberships."""
        return len(self.memberships)

    def as_triplets(self) -> set[tuple[Any, Any, RelationKey]]:
        """Return the memberships as live-object triplets."""
        return {(edge.agent, edge.group, edge.relation) for edge in self.memberships}

    @property
    def agents(self) -> set[Any]:
        """Return all unique agents referenced by the view."""
        return {edge.agent for edge in self.memberships}

    @property
    def groups(self) -> set[Any]:
        """Return all unique groups referenced by the view."""
        return {edge.group for edge in self.memberships}

    @property
    def relations(self) -> set[RelationKey]:
        """Return all unique relation labels referenced by the view."""
        return {edge.relation for edge in self.memberships}


class MetaAgents:
    """Membership manager for agents composed of other agents.

    Tracks who belongs to which group. Change memberships with ``create``,
    ``add_member``, ``remove_member``, ``deactivate``, and ``dissolve``.
    Removing an agent from the model also removes its memberships.
    """

    def __init__(self, model: Any, backend: MembershipBackend | None = None) -> None:
        """Create a membership manager bound to one model."""
        existing_api = getattr(model, "meta_agents", None)
        if existing_api is not None and existing_api is not self:
            raise RuntimeError("Model already has a different membership manager")
        self.model = model
        self.backend = backend or MembershipBackend()
        model.meta_agents = self
        self.model.observe("agents", ModelSignals.AGENT_REMOVED, self._on_agent_removed)

    def _on_agent_removed(self, signal: Message | Any) -> None:
        """Deactivate memberships when a live agent leaves the model."""
        if hasattr(signal, "additional_kwargs"):
            args = signal.additional_kwargs.get("args")
            agent = args[0] if args else signal.additional_kwargs.get("agent")
        else:
            agent = signal
        if agent is not None:
            self.deactivate(agent)

    def _validate_agent(
        self, entity: Any, *, role: str, require_live: bool = True
    ) -> None:
        """Validate that an entity is an agent and optionally still registered."""
        if not isinstance(entity, Agent):
            raise TypeError(f"{role} must be an Agent, got {type(entity).__name__}")
        if require_live and entity not in self.model.agents:
            raise ValueError(f"{role} {entity!r} is not registered in the model")

    def _resolve_group(self, group: Hashable) -> Any:
        """Resolve a group from a live object or group name."""
        if group in self.model.agents:
            return group
        # Try string name resolution.
        if isinstance(group, str):
            matches = list(
                dict.fromkeys(
                    entity
                    for entity in self.model.agents
                    if getattr(entity, "name", None) == group
                    or entity.__class__.__name__ == group
                )
            )
            if len(matches) == 1:
                return matches[0]
            if not matches:
                raise ValueError(f"No group named {group!r}")
            raise ValueError(f"Ambiguous group name {group!r}")
        return group

    def _resolve_view(self, entity: Any, triplets: Iterable[Triplet]) -> MembershipView:
        """Convert backend triplets into a user-facing snapshot."""
        resolved_edges: list[MembershipEdge] = []
        for agent, group, relation in sorted(triplets, key=_triplet_sort):
            resolved_edges.append(
                MembershipEdge(
                    agent=agent,
                    group=group,
                    relation=relation,
                )
            )

        return MembershipView(
            subject=entity,
            memberships=tuple(resolved_edges),
        )

    def _detach_entity(self, entity: Hashable) -> MembershipView:
        """Remove all incident memberships for one entity."""
        snapshot = self.query_memberships(entity)
        self.backend.remove_agent(entity)
        self.backend.remove_group(entity)
        return snapshot

    def create(
        self,
        new_agent_class: str,
        agents: Iterable[Any],
        mesa_agent_type: type[Agent] | None = Agent,
        meta_attributes: dict[str, Any] | None = None,
        meta_methods: dict[str, Callable] | None = None,
        relation: RelationKey = "member",
        memberships: Iterable[tuple[Any, RelationKey]] | None = None,
    ) -> MetaAgent:
        """Create a meta-agent group and record its memberships.

        A group is identified by its class name, ``new_agent_class``. When at
        least one of the given agents already belongs to an existing group
        whose class name matches ``new_agent_class``, that group is reused:
        the given agents are added to it and the existing group object is
        returned. Otherwise a new group is created and registered as an agent
        on the model. Note that calling ``create`` with the same class name
        but no overlapping members therefore creates a second, distinct group
        with the same name; name-based lookups (e.g. ``members_of("Team")``)
        then raise because the name is ambiguous. To force a new group, use a
        unique class name (e.g., append a timestamp or UUID). For an example
        see the alliance_formation model.

        Duplicate members are removed, preserving the order of first
        appearance.

        Args:
            new_agent_class: The group's class name. A group with this name is
                reused if any of ``agents`` already belongs to it; otherwise a
                new group with this name is created.
            agents: Initial members of the group. Each must be an ``Agent``
                registered in the model.
            mesa_agent_type: Mesa ``Agent`` class used as the base class of the
                group agent. Defaults to ``Agent`` when omitted. Ignored when
                an existing group is reused. Pass a custom ``Agent`` subclass
                to give the group its own behavior.
            meta_attributes: Attributes to set on the group. When a group is
                reused, these are set on the existing group.
            meta_methods: Methods to bind to the group. When a group is
                reused, these are bound to the existing group. Injected methods
                are callable bindings exposing ``__func__`` and ``__self__``,
                not native ``types.MethodType`` instances. This experimental
                representation may be revisited when meta-agents are promoted
                to the stable API.
            relation: Membership relation label for ``agents`` (default
                ``"member"``). Ignored when ``memberships`` is given.
            memberships: Alternative to ``agents``; a list of
                ``(member, relation)`` tuples so each member can get its own
                relation label. Each member must be an ``Agent`` registered in
                the model. When given, ``agents`` and ``relation`` are ignored.

        Returns:
            The group agent (newly created or existing).

        Raises:
            TypeError: If an initial member is not an ``Agent`` or a value in
                ``meta_methods`` is not callable. Both checks happen before
                creating or updating a group.
            ValueError: If an initial member is not registered in the model.

        Examples:
            Install the membership manager on a model and create a few agents:

            >>> from mesa import Agent, Model
            >>> from mesa.experimental.meta_agents import MetaAgents
            >>> model = Model()
            >>> model.meta_agents = MetaAgents(model)
            >>> alice, bob, carol, dave = (Agent(model) for _ in range(4))

            Create a new team with two members (the group agent defaults to a
            plain ``Agent`` subclass):

            >>> team = model.meta_agents.create("Team", [alice, bob])

            Add carol to the same team. Reuse requires at least one given
            agent to already be in the group, so include an existing member:

            >>> team2 = model.meta_agents.create("Team", [carol, alice])
            >>> assert team is team2

            This is the same as adding carol using ``add_member`` (more
            explicit):

            >>> _ = model.meta_agents.add_member("Team", carol)
            >>> assert carol in model.meta_agents.members_of("Team")

            With the same class name but no overlapping members, a second,
            distinct group is created:

            >>> other_team = model.meta_agents.create("Team", [dave])
            >>> assert other_team is not team

            Force new groups by using unique names:

            >>> team_a = model.meta_agents.create("Team_2026_A", [alice])
            >>> team_b = model.meta_agents.create("Team_2026_B", [dave])
            >>> assert team_a is not team_b
        """
        member_relations = list(memberships) if memberships is not None else None
        if member_relations is not None:
            agents = _deduplicate_preserving_order(
                member for member, _ in member_relations
            )
        else:
            agents = _deduplicate_preserving_order(agents)

        for agent in agents:
            self._validate_agent(agent, role="member")

        for name, method in (meta_methods or {}).items():
            if not callable(method):
                raise TypeError(
                    f"Cannot bind meta_methods[{name!r}]: first argument must be callable"
                )

        meta_agent = _create_meta_agent_instance(
            self.model,
            new_agent_class,
            agents,
            mesa_agent_type,
            meta_attributes=meta_attributes,
            meta_methods=meta_methods,
            _membership_api=self,
        )

        if member_relations is None:
            member_relations = [(agent, relation) for agent in agents]

        self.backend.bulk_add(
            [(member, meta_agent, rel) for member, rel in member_relations]
        )

        return meta_agent

    def add_member(
        self,
        group: Hashable,
        member: Hashable,
        relation: RelationKey = "member",
    ) -> MembershipView:
        """Add one member to one group.

        ``group`` must be a registered group agent or the name of one;
        ``member`` must be a registered ``Agent``.

        Raises:
            TypeError: If ``group`` is not an ``Agent`` or group name, or
                ``member`` is not an ``Agent``.
            ValueError: If ``group`` or ``member`` is not registered in the
                model, or the group name is missing or ambiguous.
        """
        self._validate_agent(member, role="member")

        group = self._resolve_group(group)
        self._validate_agent(group, role="group")

        self.backend.add_membership(member, group, relation)
        return self.query_memberships(member)

    def remove_member(
        self,
        group: Hashable,
        member: Hashable,
        relation: RelationKey = "member",
    ) -> MembershipView:
        """Remove one member from one group.

        ``group`` may be a live group object or the name of a live group.
        ``member`` must be an ``Agent``, and may already be removed. A removed
        group can only be passed as an object; name lookup only searches live
        agents. Removing an already-removed member is a no-op.

        Raises:
            TypeError: If ``group`` is not an ``Agent`` or group name, or
                ``member`` is not an ``Agent``.
            ValueError: If a group name is missing or ambiguous.
        """
        self._validate_agent(member, role="member", require_live=False)

        group = self._resolve_group(group)
        self._validate_agent(group, role="group", require_live=False)

        self.backend.remove_membership(member, group, relation)
        return self.query_memberships(member)

    def members_of(
        self, group: Hashable, relation: RelationKey | None = None
    ) -> AgentSet:
        """Return the live members of one group as an AgentSet."""
        group = self._resolve_group(group)
        members = sorted(
            self.backend.agents_of(group, relation=relation),
            key=_unique_id_sort_key,
        )
        return AgentSet(members, random=self.model.random)

    def groups_of(
        self, agent: Hashable, relation: RelationKey | None = None
    ) -> AgentSet:
        """Return the live groups that contain one agent as an AgentSet."""
        groups = sorted(
            self.backend.groups_of(agent, relation=relation),
            key=_unique_id_sort_key,
        )
        return AgentSet(groups, random=self.model.random)

    def query_memberships(
        self, entity: Hashable, relation: RelationKey | None = None
    ) -> MembershipView:
        """Return a resolved, read-only snapshot of one entity's memberships."""
        triplets = (
            triplet
            for triplet in self.backend.as_triplets()
            if (triplet[0] == entity or triplet[1] == entity)
            and (relation is None or triplet[2] == relation)
        )
        return self._resolve_view(entity, triplets)

    def dissolve(self, entity: Hashable) -> MembershipView:
        """Remove an entity's memberships and delete it from the model when possible."""
        snapshot = self._detach_entity(entity)
        if hasattr(entity, "_remove_from_model"):
            entity._remove_from_model()
        elif hasattr(entity, "remove"):
            entity.remove()
        return snapshot

    def deactivate(self, entity: Hashable) -> MembershipView:
        """Remove an entity from all memberships without deleting the object."""
        return self._detach_entity(entity)

    def at_level(
        self,
        level: int,
        *,
        root: Hashable,
        relation: RelationKey | None = "member",
    ) -> AgentSet:
        """Return agents at a containment depth below ``root``.

        Levels are structural shortest-path distances through membership edges,
        not a persistent ``agent.level`` property. ``root`` is level ``0``; its
        direct members are level ``1``. When an agent is reachable by more than
        one path, it appears only at its shallowest depth from ``root``.

        Parameters
        ----------
        level : int
            Non-negative containment depth relative to ``root``.
        root : Agent
            Live agent object registered with this model to use as the
            hierarchy root.
        relation : RelationKey or None, default ``"member"``
            Membership relation to traverse. ``None`` includes all relations.

        Returns:
        -------
        AgentSet
            Live agents at the requested level (empty if none).

        Raises:
        ------
        ValueError
            If ``level`` is negative or ``root`` is not a registered agent
            in this model. Passing a ``unique_id`` as ``root`` raises this error.

        Examples:
        --------
        A two-level hierarchy: ``team`` contains ``squad`` and ``carol``, and
        ``squad`` contains ``alice`` and ``bob``:

        >>> from mesa import Agent, Model
        >>> from mesa.experimental.meta_agents import MetaAgents
        >>> model = Model()
        >>> model.meta_agents = MetaAgents(model)
        >>> alice, bob, carol = (Agent(model) for _ in range(3))
        >>> squad = model.meta_agents.create("Squad", [alice, bob])
        >>> team = model.meta_agents.create("Team", [squad, carol])
        >>> set(model.meta_agents.at_level(1, root=team)) == {squad, carol}
        True
        >>> set(model.meta_agents.at_level(2, root=team)) == {alice, bob}
        True
        >>> len(model.meta_agents.at_level(3, root=team))
        0
        """
        if level < 0:
            raise ValueError(f"level must be non-negative, got {level}")

        if root not in self.model.agents:
            raise ValueError(f"root {root!r} is not registered in the model")

        if level == 0:
            return AgentSet([root], random=self.model.random)

        # BFS downward: group -> members. First visit is nearest depth.
        visited: set[Hashable] = {root}
        queue: deque[tuple[Hashable, int]] = deque([(root, 0)])
        at_depth: list[Any] = []

        while queue:
            group, depth = queue.popleft()
            if depth >= level:
                continue
            members = sorted(
                self.backend.agents_of(group, relation=relation),
                key=_unique_id_sort_key,
            )
            for member in members:
                if member in visited:
                    continue
                visited.add(member)
                next_depth = depth + 1
                if next_depth == level:
                    at_depth.append(member)
                elif next_depth < level:
                    queue.append((member, next_depth))

        return AgentSet(at_depth, random=self.model.random)

    # TODO(perf): Add a cache_build staticmethod so models that constantly
    # reference the same sets of meta-agents can cache them instead of
    # constantly rebuilding the lookup. More involved, so a future iteration.
    @staticmethod
    def evaluate_combination(
        candidate_group: tuple[Agent, ...],
        evaluation_func: Callable[[tuple[Agent, ...]], float] | None,
    ) -> tuple[tuple[Agent, ...], float] | None:
        """Evaluate a candidate meta-agent group with a user-supplied function."""
        if evaluation_func is None:
            return None
        return candidate_group, evaluation_func(candidate_group)

    @staticmethod
    def find_combinations(
        group: Iterable,
        size: int | tuple[int, int] = (2, 5),
        evaluation_func: Callable[[tuple[Agent, ...]], float] | None = None,
        filter_func: Callable[
            [list[tuple[tuple[Agent, ...], float]]],
            list[tuple[tuple[Agent, ...], float]],
        ]
        | None = None,
    ) -> list[tuple[tuple[Agent, ...], float]]:
        """Find candidate agent groups and score them with ``evaluation_func``.

        The helper discovers potential meta-agents before creating them. It
        deliberately does not mutate model or membership state.

        Args:
            group: The set of agents to find combinations in.
            size: The size or range of sizes for combinations. Defaults to (2, 5).
            evaluation_func: The function to evaluate combinations. Defaults to None.
            filter_func: Allows the user to specify how agents are filtered to form groups.
              Defaults to None.

        Returns:
            List: The list of valuable combinations, in a tuple first agentset of valuable combination  and then the value of
            the combination.
        """
        if isinstance(size, int):
            size_range = range(size, size + 1)
        else:
            min_size, max_size = size
            size_range = range(min_size, max_size + 1)

        group = tuple(group)
        combinations = []
        for candidate_group in itertools.chain.from_iterable(
            itertools.combinations(group, combination_size)
            for combination_size in size_range
        ):
            evaluation_result = MetaAgents.evaluate_combination(
                candidate_group, evaluation_func
            )
            if evaluation_result is not None:
                _evaluated_group, result = evaluation_result
                if result is not None:
                    combinations.append(evaluation_result)

        if combinations and filter_func is not None:
            return filter_func(combinations)
        return combinations


__all__ = [
    "MembershipEdge",
    "MembershipView",
    "MetaAgents",
]
