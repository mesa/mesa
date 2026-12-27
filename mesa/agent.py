"""Agent related classes.

Core Objects: Agent.
"""

# Postpone annotation evaluation to avoid NameError from forward references (PEP 563). Remove once Python 3.14+ is required.
from __future__ import annotations

import itertools
from contextvars import ContextVar
from random import Random
from reprlib import recursive_repr
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from mesa.model import Model

from mesa.agentset import (
    AgentSet,
    _is_per_agent_sequence,
    _resolve_per_agent_values,
)


def _collect_locations(cls: type) -> tuple:
    """Return the locations of a class, declared on it or any of its bases.

    Each class records the locations it declares itself in
    ``_mesa_declared_locations`` (see mesa.experimental.locations). For each name,
    the class first in the MRO wins, as in attribute lookup.
    """
    locations = {}
    for klass in reversed(cls.__mro__):
        for location in klass.__dict__.get("_mesa_declared_locations", ()):
            locations[location.name] = location
    return tuple(locations.values())


# Set while an agent's repr is built, so agents inside it are shown by id only
_IN_AGENT_REPR: ContextVar[bool] = ContextVar("_IN_AGENT_REPR", default=False)


class Agent[M: Model]:
    """Base class for a model agent in Mesa.

    Attributes:
        model (Model): A reference to the model instance.
        unique_id (int): The number Mesa gives this agent, starting from 1 in each
            model. Mesa uses it to identify the agent in recorded data, so don't
            change it. Store your own id under another name, such as ``person_id``.

    Notes:
        Agents must be hashable to be used in an AgentSet.
        In Python 3, defining `__eq__` without `__hash__` makes an object unhashable,
        which will break AgentSet usage.

    """

    _removed: bool = False
    _repr_excluded_fields: ClassVar[set[str]] = {"model", "current_action", "unique_id"}
    # Locations declared on the class, see mesa.experimental.locations
    _mesa_locations: ClassVar[tuple] = ()
    # True for a class that declares NumPy columns with AgentColumn
    _mesa_has_columns: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        """Called when Agent is subclassed, collecting its declared locations."""
        super().__init_subclass__(**kwargs)
        # AgentColumn marks the class that declares it. Look at every base: a
        # mixin listed after Agent would otherwise be hidden by Agent's False.
        cls._mesa_has_columns = any(
            vars(base).get("_mesa_has_columns", False) for base in cls.__mro__
        )
        cls._mesa_locations = _collect_locations(cls)
        for location in cls._mesa_locations:
            location._check_declaration(cls)

    def __init__(self, model: M, *args, **kwargs) -> None:
        """Create a new agent.

        Args:
            model (Model): The model instance in which the agent exists.
            args: Passed on to super.
            kwargs: Passed on to super.

        Notes:
            to make proper use of python's super, in each class remove the arguments and
            keyword arguments you need and pass on the rest to super
        """
        super().__init__(*args, **kwargs)

        self.model: M = model
        self.unique_id = None
        self.model.register_agent(self)

        # Only agents whose class declares AgentColumn attributes get a row
        if self._mesa_has_columns:
            try:
                self.model._agent_tables._add(self)
            except Exception:
                # leave no half-registered agent behind
                self.model.deregister_agent(self)
                raise

    def remove(self) -> None:
        """Remove and delete the agent from the model.

        Deregisters the agent from ``model.agents`` and ``model.agents_by_type``,
        and takes it out of its locations. It does not touch any other reference
        to the agent. As long as something still refers to it, such as another
        agent's attribute, a list or a dict, Python cannot free the agent. It then
        also stays in every ``AgentSet`` you created yourself, and ``do`` and
        ``shuffle_do`` on such a set still call it.

        Cleaning up those references when an agent is removed is part of
        implementing the model, for example::

            def remove(self):
                if self.partner is not None:
                    self.partner.partner = None
                self.model.herd.discard(self)
                super().remove()

        Handlers the agent subscribed with ``observe`` are not unsubscribed. They
        keep running for as long as anything still holds the agent, so an agent
        that observes something should stop observing it when it is removed::

            def remove(self):
                self.model.unobserve("time", ObservableSignals.CHANGED, self.on_time)
                super().remove()
        """
        try:
            if self in self.model.agents:
                self.model.deregister_agent(self)
        finally:
            # A removal handler may raise after deregistration has succeeded.
            # Finish cleanup without suppressing that exception.
            if self not in self.model.agents:
                # the agent leaves its class's columns and keeps its values
                if self._mesa_has_columns and "_mesa_column_row" in self.__dict__:
                    self.model._agent_tables._remove(self)

                for location in self._mesa_locations:
                    location._remove(self)

                self._removed = True

    def step(self) -> None:
        """A single step of the agent."""

    def advance(self) -> None:  # noqa: D102
        pass

    @classmethod
    def create_agents[T: Agent](
        cls: type[T], model: Model, n: int, *args, **kwargs
    ) -> AgentSet[T]:
        """Create N agents.

        Args:
            model: the model to which the agents belong
            args: arguments to pass onto agent instances
                  each arg is either a single object or a sequence of length n
            n: the number of agents to create
            kwargs: keyword arguments to pass onto agent instances
                   each keyword arg is either a single object or a sequence of length n

        Returns:
            AgentSet containing the agents created.

        Warning:
            A ``collections.abc.Sequence`` (such as a list, tuple or range),
            a NumPy array with a length, a pandas Series, Index or array (such as
            the ``.values`` of a string column) is treated as one value per agent and must have length n; a length
            mismatch raises ValueError. Strings, bytes, bytearrays,
            ``collections.UserString``, dictionaries and sets (including
            AgentSet) are broadcast instead.

            The per-agent rule is especially easy to hit with coordinate tuples:
            create_agents(model, 2, pos=(10, 20)) does NOT give both agents
            pos=(10, 20); it gives agent 0 pos=10 and agent 1 pos=20, since the
            tuple's length (2) matches n (2).

            To assign the same sequence value to every agent, broadcast it
            explicitly as a length-n list of that value, e.g.:
            create_agents(model, 2, pos=[(10, 20)] * 2)

        Raises:
            ValueError: If a sequence argument's length does not match n.

        """
        agents = []

        if not args and not kwargs:
            for _ in range(n):
                agents.append(cls(model))
            return AgentSet(agents, random=model.random)

        # Prepare positional argument iterators. A sequence must have length n
        # (assigned per agent); a length mismatch raises. Anything else is broadcast.
        arg_iters = [_resolve_per_agent_values(arg, n) for arg in args]

        # Prepare keyword argument iterators
        kw_keys = list(kwargs.keys())
        kw_val_iters = [_resolve_per_agent_values(v, n) for v in kwargs.values()]

        # If arg_iters is empty, zip(*[]) returns nothing, so we use repeat(())
        pos_iter = zip(*arg_iters) if arg_iters else itertools.repeat(())

        kw_iter = zip(*kw_val_iters) if kw_val_iters else itertools.repeat(())

        # We rely on range(n) to drive the loop length
        if kwargs:
            for _, p_args, k_vals in zip(range(n), pos_iter, kw_iter):
                agents.append(cls(model, *p_args, **dict(zip(kw_keys, k_vals))))
        else:
            for _, p_args in zip(range(n), pos_iter):
                agents.append(cls(model, *p_args))

        return AgentSet(agents, random=model.random)

    @classmethod
    def from_dataframe[T: Agent](
        cls: type[T], model: Model, df: pd.DataFrame, **kwargs
    ) -> AgentSet[T]:
        """Create agents from a pandas DataFrame.

        Each row of the DataFrame represents one agent. The DataFrame columns are
        mapped to the agent's constructor as keyword arguments. Additional keyword
        arguments (`**kwargs`) can be used to set constant attributes for all agents.

        Args:
            model: The model instance.
            df: The pandas DataFrame. Each row represents an agent.
            **kwargs: Constant values to pass to every agent's constructor.
                Only non-sequence data is allowed in kwargs to avoid ambiguity
                with DataFrame columns.

        Returns:
            AgentSet containing the agents created.

        Note:
            If you need to pass variable data or sequences, add them as columns
            to the DataFrame before calling this method.

        Raises:
            TypeError: If a DataFrame column or keyword argument is named ``model``
                or ``unique_id``, or if a keyword argument holds sequence data.
        """
        for name in [*df.columns, *kwargs]:
            if name in ("model", "unique_id"):
                raise TypeError(
                    f"from_dataframe does not accept '{name}' as a DataFrame column or "
                    "keyword argument, because Mesa sets it on every agent. "
                    "Please rename it before calling from_dataframe."
                )

        for key, value in kwargs.items():
            if isinstance(value, np.ndarray) and value.ndim == 0:
                # It has no length, so share the NumPy scalar it holds
                kwargs[key] = value[()]
            elif _is_per_agent_sequence(value):
                raise TypeError(
                    f"from_dataframe does not support sequence data in kwargs ('{key}'). "
                    "Please add this data to the DataFrame before calling from_dataframe."
                )

        agents = [
            cls(model, **{**record, **kwargs})
            for record in df.to_dict(orient="records")
        ]

        return AgentSet(agents, random=model.random)

    def __str__(self) -> str:
        """Return a human-readable string representation of the agent."""
        return f"{self.__class__.__name__}, agent_id = {self.unique_id}"

    @recursive_repr()
    def __repr__(self) -> str:
        """Return an unambiguous string representation including agent state."""
        # Get excluded fields (allows subclasses to override)
        excluded = self._repr_excluded_fields

        # Get user-defined attributes (exclude private and Mesa fields)
        user_attrs = {
            k: v
            for k, v in self.__dict__.items()
            if not k.startswith("_") and k not in excluded
        }

        if user_attrs and not _IN_AGENT_REPR.get():
            token = _IN_AGENT_REPR.set(True)
            try:
                attr_str = ", ".join(f"{k}={v!r}" for k, v in user_attrs.items())
            finally:
                _IN_AGENT_REPR.reset(token)
            return f"<{self.__class__.__name__} id={self.unique_id} {attr_str}>"
        else:
            return f"<{self.__class__.__name__} id={self.unique_id}>"

    @property
    def random(self) -> Random:
        """Return a seeded stdlib rng."""
        return self.model.random

    @property
    def rng(self) -> np.random.Generator:
        """Return a seeded np.random rng."""
        return self.model.rng

    @property
    def scenario(self):
        """Return the scenario associated with the model."""
        return self.model.scenario
