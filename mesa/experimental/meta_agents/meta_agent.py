"""Internal meta-agent group object.

Meta-agents are agents composed of other agents. Memberships are tracked by
the model's membership manager (``model.meta_agents``). This module holds the
internal group ``Agent`` subclass.
"""

from __future__ import annotations

import copyreg
import functools
from collections.abc import Callable, Iterable
from copy import deepcopy
from inspect import isdatadescriptor, ismemberdescriptor
from operator import attrgetter
from types import MethodType, prepare_class
from typing import Any, cast

from mesa.agent import Agent
from mesa.utils import WeakRef, _SerializableMethod


def _unique_id_sort_key(entity: Agent) -> int:
    """Return the agent's ``unique_id`` for numeric ordering."""
    return entity.unique_id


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
) -> None:
    """Set resolved meta-agent attributes on an instance."""
    for key, value in (meta_attributes or {}).items():
        setattr(meta_agent, key, value)


class _MethodSlot:
    """Look up one injected name on a shared group class.

    The class only knows the name. Each group can have its own method, an
    ordinary attribute, or neither, in which case inherited lookup still works.
    """

    __slots__ = ("group_type", "name")

    def __init__(self, group_type: type[MetaAgent], name: str) -> None:
        self.group_type = group_type
        self.name = name

    def __get__(self, group: MetaAgent | None, cls: type[MetaAgent]) -> Any:
        if group is not None:
            state = group.__dict__
            if self.name in state:
                value = state[self.name]
                return value.bind(group) if type(value) is _MetaMethod else value
        parent = super(self.group_type, cls if group is None else group)
        return getattr(parent, self.name)

    def __set__(self, group: MetaAgent, value: Any) -> None:
        group.__dict__[self.name] = value

    def __delete__(self, group: MetaAgent) -> None:
        try:
            del group.__dict__[self.name]
        except KeyError:
            raise AttributeError(self.name) from None

    def __reduce__(self):
        """Reinstall the slot when pickle rebuilds the group class."""
        return _method_slot, (self.group_type, self.name)


def _method_slot(cls: type[MetaAgent], name: str) -> _MethodSlot | None:
    """Return the shared lookup slot, or None if a setter needs the binding."""
    # Only descriptors in the instance's MRO participate in assignment.
    existing = None
    for base in cls.__mro__:
        attrs = vars(base)
        if name in attrs:
            existing = attrs[name]
            break

    if isinstance(existing, _MethodSlot):
        return existing
    # Plain __slots__ store the value unchanged. Other setters can validate
    # it or pass it on to observers before the first attribute lookup.
    slotted = ismemberdescriptor(existing)
    if isdatadescriptor(existing) and not slotted:
        return None

    namespace = vars(cls)
    slot = _MethodSlot(cls, name)
    if namespace.get("__getattribute__") is MetaAgent._get_meta_attribute:
        return slot
    if name in namespace or name.startswith("__") or slotted:
        # Replacing a Python special method or a base descriptor on the class
        # would change its behavior even for groups without this injection.
        cls.__getattribute__ = MetaAgent._get_meta_attribute
    else:
        setattr(cls, name, slot)
    return slot


class _BoundMetaMethod(_SerializableMethod):
    """Delegate calls to a native method while retaining Mesa's copy and pickle rules.

    Most lookups create a short-lived binding. A single native method stores
    both the callable and its owner and forwards arguments directly.
    """

    __slots__ = ("__call__",)
    __func__ = property(attrgetter("__call__.__func__"))
    __self__ = property(attrgetter("__call__.__self__"))
    # The native method already holds these two fields. Skip the base
    # initializer, which would try to assign each of them again.
    __init__ = object.__init__

    def __new__(cls, function: Callable, owner: Agent):
        """Initialize the immutable binding before exposing it to callers."""
        method = object.__new__(cls)
        object.__setattr__(method, "__call__", MethodType(function, owner))
        return method


class _MetaMethod:
    """Store an injected callable without a group → method → group cycle.

    A saved method keeps its group alive, like an ordinary bound method. A
    weak reference to the binding lets subsequent lookups return that same
    object, even after copying a model that holds the method elsewhere.
    """

    __slots__ = ("_function", "_method_ref", "_slot")

    def __init__(self, slot: _MethodSlot, function: Callable) -> None:
        self._slot = slot
        self._function = function
        self._method_ref: Callable[[], _SerializableMethod | None] | None = None

    def bind(self, owner: MetaAgent) -> _SerializableMethod:
        """Reuse the binding as long as another object holds it."""
        ref = self._method_ref
        if ref is not None and (method := ref()) is not None:
            if method.__self__ is owner:
                return method
            # A shallow copy initially shares the original's cache.
            copied = type(self)(self._slot, self._function)
            setattr(owner, self._slot.name, copied)
            return copied.bind(owner)
        method = _BoundMetaMethod(self._function, owner)
        self._method_ref = WeakRef(method)
        return method

    def __deepcopy__(self, memo: dict[int, Any]) -> _MetaMethod:
        """Share the callable but follow any saved binding to the copied group."""
        copied = type(self)(self._slot, self._function)
        memo[id(self)] = copied
        copied._method_ref = deepcopy(self._method_ref, memo)
        return copied


def _apply_meta_methods(
    meta_agent: Agent,
    meta_methods: dict[str, Callable] | None,
) -> None:
    """Bind on access unless a setter or a reused ordinary agent needs a binding."""
    for name, method in (meta_methods or {}).items():
        # Until #4525 limits reuse to meta-agents, create() can reuse an
        # ordinary agent passed to add_member(). Leave its class unchanged.
        if (
            isinstance(meta_agent, MetaAgent)
            and isinstance(name, str)
            and (slot := _method_slot(type(meta_agent), name)) is not None
        ):
            setattr(meta_agent, name, _MetaMethod(slot, method))
        else:
            setattr(meta_agent, name, _SerializableMethod(method, meta_agent))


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
    _apply_meta_attributes(meta_agent, meta_attributes)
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

    def _get_meta_attribute(self, name: str) -> Any:
        """Bind methods on classes where a method slot would interfere with Python."""
        value = super().__getattribute__(name)
        if type(value) is _MetaMethod:
            return value.bind(self)
        return value

    def _remove_from_model(self) -> None:
        """Deregister this group without going through dissolve again."""
        super().remove()

    def remove(self) -> None:
        """Dissolve this group through the membership manager."""
        self._membership_api.dissolve(self)

    def step(self) -> None:
        """Default meta-agent behavior."""


__all__ = ["MetaAgent", "extract_class"]
