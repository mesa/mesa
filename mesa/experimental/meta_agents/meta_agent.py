"""Internal meta-agent group object.

Meta-agents are agents composed of other agents. Memberships are tracked by
the model's membership manager (``model.meta_agents``). This module holds the
internal group ``Agent`` subclass.
"""

from __future__ import annotations

import copyreg
import functools
from collections.abc import Callable, Iterable
from types import MethodType, prepare_class
from typing import Any, cast

from mesa.agent import Agent
from mesa.discrete_space.cell_agent import FixedCell


def _unique_id_sort_key(agent: Agent) -> tuple[bool, str]:
    """Return a deterministic, type-stable key for ordering agents by ID."""
    unique_id = getattr(agent, "unique_id", None)
    return (unique_id is not None, "" if unique_id is None else str(unique_id))


def _deduplicate_preserving_order(agents: Iterable[Any]) -> list[Any]:
    """Return unique agents while preserving caller order."""
    return list(dict.fromkeys(agents))


def _normalize_agent_bases(
    mesa_agent_type: type[Agent] | tuple[type[Agent], ...] | None,
) -> tuple[type[Agent], ...]:
    """Normalize user-provided Mesa base classes for dynamic meta-agent classes."""
    if mesa_agent_type is None:
        return (Agent,)
    if isinstance(mesa_agent_type, tuple):
        return mesa_agent_type
    return (mesa_agent_type,)


def extract_class(agents_by_type: dict, new_agent_class: object) -> type[Agent] | None:
    """Look up a registered agent class by its name.

    ``agents_by_type`` is keyed by the agent class itself, so the class is
    read from the key. The result therefore depends only on which types are
    registered, not on how many agents of a type currently exist.

    Args:
        agents_by_type: The model's agent registry, keyed by agent class.
        new_agent_class: Name of the class to look up.

    Returns:
        The registered class with that name, or ``None`` if no registered
        type has it.
    """
    agent_type_names = {
        agent_type.__name__: agent_type for agent_type in agents_by_type
    }
    return agent_type_names.get(new_agent_class)


def _apply_meta_attributes(
    meta_agent: MetaAgent,
    meta_attributes: dict[str, Any] | None,
    *,
    after_init: bool = False,
) -> None:
    """Set resolved meta-agent attributes on an instance."""
    for key, value in (meta_attributes or {}).items():
        if (
            after_init
            and key == "cell"
            and value is not None
            and isinstance(meta_agent, FixedCell)
            and isinstance(
                cell_descriptor := getattr(type(meta_agent), "cell", None), property
            )
            and cell_descriptor.fset is FixedCell.cell.fset
            and meta_agent._mesa_cell is value
        ):
            continue
        setattr(meta_agent, key, value)


def _apply_meta_methods(
    meta_agent: MetaAgent,
    meta_methods: dict[str, Callable] | None,
) -> None:
    """Bind resolved meta-agent methods to an instance."""
    for name, method in (meta_methods or {}).items():
        setattr(meta_agent, name, MethodType(method, meta_agent))


def _find_existing_meta_agent(
    agents: Iterable[Agent],
    new_agent_class: str,
    membership_api: Any,
) -> MetaAgent | None:
    """Find a compatible existing meta-agent among an agent's current groups."""
    existing_meta_agents: list[MetaAgent] = []
    for agent in agents:
        for meta_agent in sorted(
            membership_api.groups_of(agent), key=_unique_id_sort_key
        ):
            if (
                meta_agent.__class__.__name__ == new_agent_class
                and meta_agent not in existing_meta_agents
            ):
                existing_meta_agents.append(meta_agent)

    if not existing_meta_agents:
        return None
    return sorted(existing_meta_agents, key=_unique_id_sort_key)[0]


def _reduce_meta_agent_class(cls: type[MetaAgent]):
    """Pickle a dynamic meta-agent class as the call that builds it."""
    return _build_meta_agent_class, (cls.__name__, cls.__bases__[1:])


@functools.cache
def _picklable_metaclass(metaclass: type) -> type:
    """Return a subclass of ``metaclass`` whose classes can be pickled.

    Dynamic meta-agent classes cannot be looked up by name, which is how pickle
    normally stores a class. Registering a reducer for their metaclass makes
    pickle rebuild them instead, wherever they appear (as an agent's class or as
    a key of ``model.agents_by_type``).
    """
    picklable = type(f"_Picklable{metaclass.__name__}", (metaclass,), {})
    copyreg.pickle(picklable, _reduce_meta_agent_class)
    return picklable


@functools.cache
def _build_meta_agent_class(
    new_agent_class: str,
    mesa_agent_type: tuple[type[Agent], ...],
) -> type[MetaAgent]:
    """Create a dynamic meta-agent class with the requested Mesa base types.

    Cached so that a name and base types always map to the same class: members
    of one group keep sharing one class after unpickling or deep-copying.
    """
    bases = (MetaAgent, *mesa_agent_type)
    metaclass = prepare_class(new_agent_class, bases)[0]
    return _picklable_metaclass(metaclass)(
        new_agent_class,
        bases,
        {
            "unique_id": None,
        },
    )


def _create_meta_agent_instance(
    model: Any,
    new_agent_class: str,
    agents: Iterable[Agent],
    mesa_agent_type: type[Agent] | tuple[type[Agent], ...] | None,
    meta_attributes: dict[str, Any] | None = None,
    meta_methods: dict[str, Callable] | None = None,
    _membership_api: Any | None = None,
) -> MetaAgent:
    """Create or reuse a meta-agent instance without recording backend edges."""
    if _membership_api is None:
        raise RuntimeError("Use model.meta_agents.create() to create a meta-agent")

    agents = _deduplicate_preserving_order(agents)
    agent_bases = _normalize_agent_bases(mesa_agent_type)

    meta_agent = _find_existing_meta_agent(agents, new_agent_class, _membership_api)
    if meta_agent is not None:
        existing_api = getattr(meta_agent, "_membership_api", None)
        if existing_api not in (None, _membership_api):
            raise RuntimeError("Meta-agent is bound to a different membership manager")
        meta_agent._membership_api = _membership_api
        _apply_meta_attributes(meta_agent, meta_attributes)
        _apply_meta_methods(meta_agent, meta_methods)
        return meta_agent

    agent_class = cast(
        type[MetaAgent] | None,
        extract_class(model.agents_by_type, new_agent_class),
    )
    if agent_class is None:
        agent_class = _build_meta_agent_class(new_agent_class, agent_bases)

    meta_agent = agent_class(
        model,
        name=new_agent_class,
        initial_attributes=meta_attributes,
        _membership_api=_membership_api,
    )
    _apply_meta_attributes(meta_agent, meta_attributes, after_init=True)
    _apply_meta_methods(meta_agent, meta_methods)
    return meta_agent


class MetaAgent(Agent):
    """Internal agent subclass used as a live group object.

    Construct instances through ``model.meta_agents.create``. Membership
    reads and writes go through the membership manager, not this class.
    """

    def __init__(
        self,
        model,
        name: str = "MetaAgent",
        initial_attributes: dict[str, Any] | None = None,
        _membership_api: Any | None = None,
    ):
        """Create a meta-agent group bound to the model's membership manager."""
        if _membership_api is None:
            raise RuntimeError("Use model.meta_agents.create() to create a meta-agent")
        installed_api = getattr(model, "meta_agents", None)
        if installed_api is not _membership_api:
            raise RuntimeError(
                "Meta-agent must be created by its model's membership manager"
            )
        if initial_attributes:
            for key, value in initial_attributes.items():
                object.__setattr__(self, key, value)

        super().__init__(model)
        self._membership_api = _membership_api
        self.name = name

    def _remove_from_model(self) -> None:
        """Deregister this group without going through dissolve again."""
        super().remove()

    def remove(self) -> None:
        """Dissolve this group through the membership manager."""
        self._membership_api.dissolve(self)

    def step(self) -> None:
        """Default meta-agent behavior."""


__all__ = ["MetaAgent", "extract_class"]
