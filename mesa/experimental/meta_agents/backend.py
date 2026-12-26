"""Storage for overlapping meta-agent memberships.

- Membership edges (agent, group, relation)
- Safe update operations
- Invariant checks
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable

RelationKey = Hashable
Triplet = tuple[Hashable, Hashable, RelationKey]


class MembershipBackend:
    """Store of overlapping memberships."""

    def __init__(self) -> None:
        """Initialize empty triplet storage and bidirectional indexes."""
        self._triplets: set[Triplet] = set()
        self._stored_entities: dict[Hashable, Hashable] = {}
        self._by_agent: dict[Hashable, set[tuple[Hashable, RelationKey]]] = defaultdict(
            set
        )
        self._by_group: dict[Hashable, set[tuple[Hashable, RelationKey]]] = defaultdict(
            set
        )

    def add_membership(
        self, agent: Hashable, group: Hashable, relation: RelationKey
    ) -> None:
        """Add one membership edge if it does not already exist."""
        triplet = (agent, group, relation)
        if triplet in self._triplets:
            return
        self._triplets.add(triplet)
        self._stored_entities.setdefault(agent, agent)
        self._stored_entities.setdefault(group, group)
        self._by_agent[agent].add((group, relation))
        self._by_group[group].add((agent, relation))

    def bulk_add(self, memberships: Iterable[Triplet]) -> None:
        """Add many membership edges."""
        for agent, group, relation in memberships:
            self.add_membership(agent, group, relation)

    def remove_membership(
        self, agent: Hashable, group: Hashable, relation: RelationKey
    ) -> None:
        """Remove one membership edge if present."""
        triplet = (agent, group, relation)
        if triplet not in self._triplets:
            return
        self._triplets.remove(triplet)

        self._by_agent[agent].discard((group, relation))
        if not self._by_agent[agent]:
            del self._by_agent[agent]
            if agent not in self._by_group:
                self._stored_entities.pop(agent, None)

        self._by_group[group].discard((agent, relation))
        if not self._by_group[group]:
            del self._by_group[group]
            if group not in self._by_agent:
                self._stored_entities.pop(group, None)

    def replace_relation(
        self,
        agent: Hashable,
        group: Hashable,
        old_relation: RelationKey,
        new_relation: RelationKey,
    ) -> None:
        """Replace one relation label for one agent-group pair."""
        self.remove_membership(agent, group, old_relation)
        self.add_membership(agent, group, new_relation)

    def remove_agent(self, agent: Hashable) -> None:
        """Remove an agent and all incident memberships."""
        # TODO(perf): Current removal is O(degree(agent)) with per-edge updates.
        # Revisit with bulk/index-aware deletion once benchmark baselines are in place.
        edges = list(self._by_agent.get(agent, set()))
        for group, relation in edges:
            self.remove_membership(agent, group, relation)

    def remove_group(self, group: Hashable) -> None:
        """Remove a group and all incident memberships."""
        # TODO(perf): Current removal is O(degree(agent)) with per-edge updates.
        # Revisit with bulk/index-aware deletion once benchmark baselines are in place.
        edges = list(self._by_group.get(group, set()))
        for agent, relation in edges:
            self.remove_membership(agent, group, relation)

    def groups_of(
        self, agent: Hashable, relation: RelationKey | None = None
    ) -> set[Hashable]:
        """Return groups for an agent, optionally filtered by relation."""
        entries = self._by_agent.get(agent, set())
        if relation is None:
            return {group for group, _ in entries}
        return {group for group, rel in entries if rel == relation}

    def agents_of(
        self, group: Hashable, relation: RelationKey | None = None
    ) -> set[Hashable]:
        """Return agents for a group, optionally filtered relation."""
        entries = self._by_group.get(group, set())
        if relation is None:
            return {agent for agent, _ in entries}
        return {agent for agent, rel in entries if rel == relation}

    def relations_between(self, agent: Hashable, group: Hashable) -> set[RelationKey]:
        """Return all relation types between one agent and one group."""
        return {
            relation
            for linked_group, relation in self._by_agent.get(agent, set())
            if linked_group == group
        }

    def triplets_of(
        self, entity: Hashable, relation: RelationKey | None = None
    ) -> Iterable[Triplet]:
        """Yield triplets incident to an entity, using the existing indexes.

        Preserves the exact stored object references so querying with an equal
        but distinct object (such as across a deepcopy) still returns the
        backend's own endpoints. An entity can appear as both agent and group,
        so both indexes are consulted with self-membership yielded once.
        """
        stored = self._stored_entities.get(entity)
        if stored is None:
            return
        for group, rel in self._by_agent.get(entity, ()):
            if relation is None or rel == relation:
                yield (stored, group, rel)
        for agent, rel in self._by_group.get(entity, ()):
            if agent != stored and (relation is None or rel == relation):
                yield (agent, stored, rel)

    def as_triplets(self) -> set[Triplet]:
        """Return all memberships as canonical triplets."""
        return set(self._triplets)

    def assert_invariants(self) -> None:
        """Assert internal consistency between triplets and indexes."""
        # Triplets must match both indexes.
        for agent, group, relation in self._triplets:
            assert (group, relation) in self._by_agent.get(agent, set())
            assert (agent, relation) in self._by_group.get(group, set())

        # Agent index must match triplets
        for agent, edges in self._by_agent.items():
            for group, relation in edges:
                assert (agent, group, relation) in self._triplets

        # Group index must match triplets
        for group, edges in self._by_group.items():
            for agent, relation in edges:
                assert (agent, group, relation) in self._triplets

        assert self._stored_entities.keys() == (
            self._by_agent.keys() | self._by_group.keys()
        )
