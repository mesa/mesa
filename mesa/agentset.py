"""AgentSet related classes.

Core Objects: AgentSet, AbstractAgentSet, _HardKeyAgentSet, GroupBy.
"""

# Postpone annotation evaluation to avoid NameError from forward references (PEP 563). Remove once Python 3.14+ is required.
from __future__ import annotations

import contextlib
import copy
import heapq
import itertools
import math
import operator
import warnings
import weakref
from abc import ABC, abstractmethod
from collections import UserString, defaultdict
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    MutableSet,
    Sequence,
)
from collections.abc import Set as AbstractSet
from random import Random
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import pandas as pd

from mesa.utils import (
    fraction_to_count,
    normalize_count,
    resolve_at_most,
)

if TYPE_CHECKING:
    from mesa.agent import Agent


_MISSING = object()

# Partial selection is faster for small samples; use a conservative 1% cutoff.
_WEIGHTED_SAMPLE_SORT_RATIO = 100


def _resolve_weights(
    agents: Sequence[Agent],
    weights: str | Callable[[Agent], float] | Sequence[float],
) -> list[float]:
    """Extract and validate numerical weights for a sequence of agents.

    Args:
        agents: The sequence of agents to extract weights for.
        weights: Agent attribute name (str), weight callable, or array-like of
            floats (list, tuple, numpy.ndarray, or pandas.Series).

    Returns:
        list[float]: Validated list of non-negative weights with positive sum.

    Raises:
        TypeError: If weights is of an unsupported type.
        ValueError: If sequence length does not match, if any weight is negative, or if total sum <= 0.
    """
    if isinstance(weights, str):
        w = [getattr(agent, weights) for agent in agents]
    elif callable(weights):
        w = [weights(agent) for agent in agents]
    elif isinstance(weights, (Sequence, np.ndarray, pd.Series)):
        if len(weights) != len(agents):
            raise ValueError(
                f"Length of weights ({len(weights)}) does not match AgentSet length ({len(agents)})"
            )
        w = list(weights)
    else:
        raise TypeError(
            f"Unsupported weights type: {type(weights).__name__}. "
            "Expected str, Callable, an array-like of floats "
            "(list, tuple, numpy.ndarray, pandas.Series), or None."
        )

    if not all(map(math.isfinite, w)):
        raise ValueError("All weights must be finite.")
    if any(x < 0 for x in w):
        raise ValueError("All weights must be non-negative.")
    if all(weight == 0 for weight in w):
        raise ValueError("Sum of weights must be strictly positive.")

    return w


def _unpack_arrow_column(value: Any) -> Any:
    """Return a column from an Arrow library, such as Polars, as a list.

    Anything else is returned unchanged. That includes tables, which support the
    same protocol but have ``columns`` or, like a ``Dataset``, can't be turned into
    a list, and pandas objects, which are handled as sequences.
    """
    if isinstance(value, (pd.Series, pd.Index)) or hasattr(value, "columns"):
        return value
    if hasattr(value, "__arrow_c_stream__") or hasattr(value, "__arrow_c_array__"):
        # Not through PyArrow, which turns a Polars Series of objects into bytes
        if hasattr(value, "to_pylist"):
            return value.to_pylist()
        if hasattr(value, "to_list"):
            return value.to_list()
    return value


def _is_per_agent_sequence(value: Any) -> bool:
    """Return whether ``value`` holds one value per agent, rather than one to share.

    See ``_resolve_per_agent_values`` for the reasoning behind the rule.
    Handle a zero-dimensional array first: it holds one value, but counts as a
    sequence here.
    """
    return isinstance(
        value,
        (Sequence, np.ndarray, pd.Series, pd.Index, pd.api.extensions.ExtensionArray),
    ) and not isinstance(value, (str, bytes, bytearray, UserString, AbstractSet))


def _resolve_per_agent_values(value: Any, n: int, *, strict: bool = True) -> Iterable:
    """Resolve ``value`` into an iterable of ``n`` per-agent values.

    A sequence of length ``n`` is treated as one value per agent. This covers
    any ``collections.abc.Sequence`` -- ``list``, ``tuple``, ``range``,
    ``collections.deque``, ``array.array`` -- as well as ``numpy.ndarray``,
    ``pandas.Series``, ``pandas.Index`` and pandas arrays such as a
    ``Categorical`` or the ``.values`` of a string column, which are sized and
    ordered but do not register as ``Sequence``. A column from an Arrow library,
    such as a Polars Series or a PyArrow array, gives its values as Python objects.

    Strings and bytes are sequences, but treating them element-wise is almost
    never what a caller means, so they are broadcast like any other scalar, as
    is ``collections.UserString``.

    Every ``collections.abc.Set`` is broadcast, ordered or not, and so is
    ``dict``. A set is a group to share rather than a row of per-agent values,
    and an unordered one has no defined order to hand elements out in anyway.
    That rule is what keeps ``AgentSet`` broadcast: it lists ``Sequence`` among
    its own bases, so it satisfies the sequence check, but passing one means
    "give every agent this group" -- a team, a set of neighbours -- rather than
    one member each.

    Per-agent values are assigned by reference, not copied. If the same mutable
    object (a list, dict, or similar) appears at more than one position, every
    agent that receives it shares that one object, and a warning is issued; wrap
    it yourself (e.g. with ``copy.deepcopy``) if each agent needs an independent
    copy.

    Args:
        value: The value(s) to assign, either one per agent or broadcast.
        n: The number of agents to produce values for.
        strict: If True (the default), a sequence whose length is not ``n`` raises
            ValueError. If False, such a sequence is broadcast to every agent (the
            whole sequence becomes each agent's value).

    Returns:
        An iterable yielding exactly ``n`` values.

    Raises:
        ValueError: If ``strict`` and ``value`` is a sequence whose length is
            not ``n``.
    """
    value = _unpack_arrow_column(value)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        # It has no length, so broadcast the NumPy scalar it holds
        return itertools.repeat(value[()], n)
    if _is_per_agent_sequence(value):
        if len(value) == n:
            _warn_if_object_shared_between_agents(value)
            return value
        if strict:
            raise ValueError(
                f"sequence of length {len(value)} does not match the number "
                f"of agents ({n})"
            )
    return itertools.repeat(value, n)


_MUTABLE_CONTAINERS = (list, dict, set, bytearray)


def _warn_if_object_shared_between_agents(values: Iterable) -> None:
    """Warn once if a per-agent sequence gives the same mutable container to several agents.

    Only builtin containers are checked. Other shared objects, such as a cell or
    any other location or model reference, are often meant to be shared, so they
    are left alone. Scalars and numpy scalars are skipped too: their identities
    are not caller data.
    """
    seen_ids = set()
    for item in values:
        if not isinstance(item, _MUTABLE_CONTAINERS):
            continue
        if id(item) in seen_ids:
            warnings.warn(
                "The same object was assigned to more than one agent. Mutating "
                "it on one agent will change it for every agent that shares it; "
                "pass a separate copy per agent if that is not what you want.",
                UserWarning,
                stacklevel=4,
            )
            return
        seen_ids.add(id(item))


class AbstractAgentSet[A: Agent](ABC, MutableSet[A], Sequence[A]):
    """An abstract base collection class that represents an ordered set of agents within an agent-based model (ABM).

    This class defines the minimal interface that all AgentSet implementations must follow.
    Subclasses are free to override methods with optimized implementations based on their
    storage mechanism (weak references vs strong references).
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of agents in the AbstractAgentSet."""
        ...

    @abstractmethod
    def __iter__(self) -> Iterator[A]:
        """Provide an iterator over the agents in the AbstractAgentSet."""
        ...

    @abstractmethod
    def __contains__(self, agent: A) -> bool:
        """Check if an agent is in the AgentSet."""
        ...

    @overload
    def __getitem__(self, item: int) -> A: ...

    @overload
    def __getitem__(self, item: slice) -> list[A]: ...

    @abstractmethod
    def __getitem__(self, item):
        """Return the agent at a position, or a list of agents for a slice.

        An index is a position and not the ``unique_id`` of an agent. After agents
        are removed or reordered, another agent can have that position, so keep a
        reference to an agent that you need again later.
        """
        ...

    @abstractmethod
    def _update(self, agents: Iterable[A]) -> AbstractAgentSet[A]:
        """Update the AbstractAgentSet A with new set of agents."""
        ...

    def _from_iterable(self, it: Iterable[A]) -> AbstractAgentSet[A]:
        """Build a new AgentSet result, keeping self.random."""
        return type(self)(it, random=self.random)

    def __repr__(self) -> str:
        """Return a concise, programmer-facing representation of the AbstractAgentSet."""
        return f"<{type(self).__name__} ({len(self)} agents)>"

    def __str__(self) -> str:
        """Return a user-facing description of the AbstractAgentSet."""
        return f"{type(self).__name__} with {len(self)} agents"

    def select(
        self,
        filter_func: Callable[[A], bool] | None = None,
        *,
        at_most: int | float | np.integer | np.floating = float("inf"),
        inplace: bool = False,
        agent_type: type[A] | None = None,
    ) -> AbstractAgentSet[A]:
        """Select a subset of agents from the AbstractAgentSet based on a filter function and/or quantity limit.

        Args:
            filter_func (Callable[[Agent], bool], optional): A function that takes an Agent and returns True if the
                agent should be included in the result. Defaults to None, meaning no filtering is applied.
            at_most (int | float, optional): The maximum amount of agents to select (numpy integers and floats are accepted). Defaults to infinity.
              - If an integer, at most the first number of matching agents are selected.
              - If a float between 0 and 1, at most that fraction of original the agents are selected.
            inplace (bool, optional): If True, modifies the current AbstractAgentSet; otherwise, returns a new AbstractAgentSet. Defaults to False.
            agent_type (type[Agent], optional): The class type of the agents to select, including its subclasses. Defaults to None, meaning no type filtering is applied.

        Returns:
            AbstractAgentSet: A new AbstractAgentSet containing the selected agents, unless inplace is True, in which case the current AbstractAgentSet is updated.

        Raises:
            TypeError: If at_most is not an integer or float, or is a boolean.
            ValueError: If at_most is a negative integer, or a float not in the range (0.0, 1.0].

        Notes:
            - at_most just return the first n or fraction of agents. To take a random sample, shuffle() beforehand.
            - at_most is an upper limit. When specifying other criteria, the number of agents returned can be smaller.
        """
        inf = float("inf")
        if filter_func is None and agent_type is None and at_most == inf:
            return self if inplace else copy.copy(self)

        at_most = resolve_at_most(at_most, len(self))

        def agent_generator(
            filter_func: Callable[[A], bool] | None,
            agent_type: type[A] | None,
            at_most: int,
        ) -> Iterator[A]:
            count = 0
            for agent in self:
                if count >= at_most:
                    break
                if (agent_type is None or isinstance(agent, agent_type)) and (
                    filter_func is None or filter_func(agent)
                ):
                    yield agent
                    count += 1

        agents = agent_generator(filter_func, agent_type, at_most)

        # Use the result factory to preserve the appropriate AgentSet type.
        return self._update(agents) if inplace else self._from_iterable(agents)

    def select_random(
        self,
        n: int | float | np.integer | np.floating = 1,
        *,
        weights: str | Callable[[A], float] | Sequence[float] | None = None,
        inplace: bool = False,
    ) -> AbstractAgentSet[A]:
        """Select a random or weighted sample of agents from the AbstractAgentSet.

        Args:
            n (int | float, optional): The number or fraction of agents to select (numpy integers and floats are accepted). Defaults to 1.
                - If an integer >= 1, the number of agents to select.
                - If a float in (0, 1], the fraction of agents to select.
            weights (str | Callable[[Agent], float] | Sequence[float] | None, optional): Weights for selection.
                - If a str: uses the specified agent attribute name.
                - If a Callable: calls the function on each agent to compute its weight.
                - If a Sequence: a sequence of numerical weights of the same length as the AgentSet.
                - If None: uniform random selection. Defaults to None.
            inplace (bool, optional): If True, modifies the current AbstractAgentSet; otherwise, returns a new AbstractAgentSet. Defaults to False.

        Returns:
            AbstractAgentSet: A new or updated AbstractAgentSet containing the sampled agents.

        Raises:
            ValueError: If the AgentSet is empty, n <= 0, n > len(self), n exceeds the number of positive weights, weights are negative, total weight <= 0, or length of weights sequence does not match the AgentSet.
            TypeError: If n or weights is of an unsupported type.

        Notes:
            - Agents are sampled without replacement, since an AgentSet holds each agent once. To draw with
              replacement, use ``model.random.choices(agents, weights=..., k=n)``, which returns a list.
        """
        if len(self) == 0:
            raise ValueError("Cannot sample from an empty AgentSet.")

        n = normalize_count(n, "n")

        if isinstance(n, int):
            if n <= 0:
                raise ValueError(f"n must be a positive integer, got {n}.")
            sample_size = n
        else:  # float
            if not (0.0 < n <= 1.0):
                raise ValueError(
                    f"Fractional sample size n must be in the range (0.0, 1.0], got {n}."
                )
            sample_size = fraction_to_count(n, len(self))

        if sample_size > len(self):
            raise ValueError(
                f"Sample size ({sample_size}) cannot exceed AgentSet size ({len(self)})."
            )

        if sample_size == 0:
            return self._update([]) if inplace else self._from_iterable([])

        items = list(self)

        if weights is None:
            chosen = self.random.sample(items, k=sample_size)
        else:
            w = _resolve_weights(items, weights)

            # Efraimidis-Spirakis (A-Res) as an exponential race in log space:
            keys = []
            # key = log(E) - log(wi), where E = -log(u); the smallest key wins.
            # This avoids overflow for positive finite weights when 0 < u < 1;
            # u == 0 is handled as +inf below.
            for agent, wi in zip(items, w):
                if wi > 0:
                    u = self.random.random()
                    key = math.log(-math.log(u)) - math.log(wi) if u > 0.0 else math.inf
                    keys.append((key, agent))

            positive_weight_count = len(keys)
            if sample_size > positive_weight_count:
                raise ValueError(
                    f"Sample size ({sample_size}) cannot exceed the number of "
                    f"agents with positive weights ({positive_weight_count})."
                )

            if (
                sample_size == 1
                or sample_size * _WEIGHTED_SAMPLE_SORT_RATIO <= positive_weight_count
            ):
                selected = heapq.nsmallest(sample_size, keys, key=lambda x: x[0])
            else:
                keys.sort(key=lambda x: x[0])
                selected = keys[:sample_size]

            chosen = [agent for _, agent in selected]

        return self._update(chosen) if inplace else self._from_iterable(chosen)

    def agg(
        self, attribute: str, func: Callable | Iterable[Callable]
    ) -> Any | list[Any]:
        """Aggregate an attribute of all agents in the AgentSet using one or more functions.

        Args:
            attribute (str): The name of the attribute to aggregate.
            func (Callable | Iterable[Callable]):
                - If Callable: A single function to apply to the attribute values (e.g., min, max, sum, np.mean)
                - If Iterable: Multiple functions to apply to the attribute values

        Returns:
            Any | [Any, ...]: Result of applying the function(s) to the attribute values.

        Examples:
            # Single function
            avg_energy = model.agents.agg("energy", np.mean)

            # Multiple functions
            min_wealth, max_wealth, total_wealth = model.agents.agg("wealth", [min, max, sum])
        """
        values = self.get(attribute)

        if isinstance(func, Callable):
            return func(values)
        else:
            return [f(values) for f in func]

    @overload
    def get(
        self,
        attr_names: str,
        *,
        handle_missing: Literal["error", "default"] = "error",
        default_value: Any = None,
    ) -> list[Any]: ...

    @overload
    def get(
        self,
        attr_names: list[str],
        *,
        handle_missing: Literal["error", "default"] = "error",
        default_value: Any = None,
    ) -> list[list[Any]]: ...

    def get(
        self,
        attr_names,
        *,
        handle_missing="error",
        default_value=None,
    ):
        """Retrieve the specified attribute(s) from each agent in the AgentSet.

        Args:
            attr_names (str | list[str]): The name(s) of the attribute(s) to retrieve from each agent.
            handle_missing (str, optional): How to handle missing attributes. Can be:
                                            - 'error' (default): raises an AttributeError if attribute is missing.
                                            - 'default': returns the specified default_value.
            default_value (Any, optional): The default value to return if 'handle_missing' is set to 'default'
                                           and the agent does not have the attribute.

        Returns:
            list[Any]: A list with the attribute value for each agent if attr_names is a str.
            list[list[Any]]: A list with a lists of attribute values for each agent if attr_names is a list of str.

        Raises:
            AttributeError: If 'handle_missing' is 'error' and the agent does not have the specified attribute(s).
            ValueError: If an unknown 'handle_missing' option is provided.
        """
        is_single_attr = isinstance(attr_names, str)

        if handle_missing == "error":
            if is_single_attr:
                return [getattr(agent, attr_names) for agent in self._agents]
            else:
                return [
                    [getattr(agent, attr) for attr in attr_names]
                    for agent in self._agents
                ]

        elif handle_missing == "default":
            if is_single_attr:
                return [
                    getattr(agent, attr_names, default_value) for agent in self._agents
                ]
            else:
                return [
                    [getattr(agent, attr, default_value) for attr in attr_names]
                    for agent in self._agents
                ]

        else:
            raise ValueError(
                f"Unknown handle_missing option: {handle_missing}, "
                "should be one of 'error' or 'default'"
            )

    def set(self, attr_name: str, value: Any) -> AgentSet[A]:
        """Set a specified attribute for the agents in the AgentSet.

        The behavior is derived from ``value`` (the same value-based rule pandas
        uses for column assignment):

        - A ``collections.abc.Sequence`` (such as a list, tuple or range),
          a NumPy array with a length, a pandas Series, Index or array (such as
          a ``Categorical``), a Polars Series or a PyArrow array is treated as one value per agent and is assigned element-wise, in iteration order
          (the same order ``get`` uses), so a ``get -> transform -> set``
          round-trip stays consistent. It must have the same length as the
          AgentSet; a length mismatch raises ``ValueError``.
        - Strings, bytes, bytearrays, ``collections.UserString``, dictionaries,
          sets (including AgentSet) and other non-sequence values are broadcast:
          every agent receives the same value.

        Args:
            attr_name (str): The name of the attribute to set.
            value (Any): The value(s) to assign. See above for how the shape of
                ``value`` selects element-wise vs broadcast assignment.

        Returns:
            AgentSet: The AgentSet instance itself, after setting the attribute.

        Raises:
            ValueError: If ``value`` is a sequence whose length does not match the
                number of agents in the AgentSet.

        Notes:
            To assign a single sequence value to every agent, broadcast it
            explicitly, e.g. ``[value] * len(agentset)``. Elements are assigned
            by reference, so a mutable element repeated this way is shared by all
            those agents and triggers a warning; give each agent its own copy if
            that is not intended.
        """
        for agent, agent_value in zip(
            self, _resolve_per_agent_values(value, len(self))
        ):
            setattr(agent, attr_name, agent_value)
        return self

    @abstractmethod
    def add(self, agent: A):
        """Add an agent to the AbstractAgentSet.

        Args:
            agent (Agent): The agent to add to the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        ...

    @abstractmethod
    def discard(self, agent: A):
        """Remove an agent from the AbstractAgentSet if it exists.

        This method does not raise an error if the agent is not present.

        Args:
            agent (Agent): The agent to remove from the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        ...

    @abstractmethod
    def remove(self, agent: A):
        """Remove an agent from the AbstractAgentSet.

        Raises:
            An Exception if the agent is not present.

        Args:
            agent (Agent): The agent to remove from the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        ...

    def groupby(
        self,
        by: Callable | str,
        *,
        result_type: Literal["agentset", "list"] = "agentset",
    ) -> GroupBy:
        """Group agents by the specified attribute or return from the callable.

        Args:
            by (Callable, str): used to determine what to group agents by

                                * if ``by`` is a callable, it will be called for each agent and the return is used
                                  for grouping
                                * if ``by`` is a str, it should refer to an attribute on the agent and the value
                                  of this attribute will be used for grouping

            result_type (str, optional): The datatype for the resulting groups {"agentset", "list"}

        Returns:
            GroupBy


        Notes:
            There might be performance benefits to using `result_type='list'` if you don't need the advanced functionality
            of an AbstractAgentSet.
        """
        if result_type not in ("agentset", "list"):
            raise ValueError(
                f"result_type must be 'agentset' or 'list', got {result_type!r}"
            )

        groups = defaultdict(list)

        if isinstance(by, Callable):
            for agent in self:
                groups[by(agent)].append(agent)
        else:
            for agent in self:
                groups[getattr(agent, by)].append(agent)

        if result_type == "agentset":
            return GroupBy({k: self._from_iterable(v) for k, v in groups.items()})
        else:
            return GroupBy(groups)

    # Performance-critical methods are left abstract

    @abstractmethod
    def shuffle(self, *, inplace: bool = False) -> AbstractAgentSet[A]:
        """Randomly shuffle the order of agents in the AbstractAgentSet."""
        ...

    @abstractmethod
    def sort(
        self,
        key: Callable[[A], Any] | str,
        *,
        ascending: bool = True,
        inplace: bool = False,
    ) -> AbstractAgentSet[A]:
        """Sort the agents in the AbstractAgentSet based on a specified attribute or custom function."""
        ...

    @abstractmethod
    def do(self, method: str | Callable, *args, **kwargs) -> AbstractAgentSet[A]:
        """Invoke a method or function on each agent in the AbstractAgentSet."""
        ...

    @abstractmethod
    def shuffle_do(
        self, method: str | Callable, *args, **kwargs
    ) -> AbstractAgentSet[A]:
        """Shuffle the agents in the AbstractAgentSet and then invoke a method or function on each agent."""
        ...

    @abstractmethod
    def map(self, method: str | Callable, *args, **kwargs) -> list[Any]:
        """Invoke a method or function on each agent in the AbstractAgentSet and return the results."""
        ...


class AgentSet[A: Agent](AbstractAgentSet[A]):
    """A collection class that represents an ordered set of agents using weak references.

    This implementation uses weak references to agents, allowing for efficient management
    of agent lifecycles without preventing garbage collection.

    Attributes:
        random (Random): The random number generator for this agent set.

    Notes:
        Random operations, such as selecting random agents or shuffling, use the
        generator stored in ``random`` and advance its state. If this generator
        is shared with ``model.random``, these operations can affect later random
        choices in the model, even when used only for inspection or visualization.

        The AgentSet holds weak references to its agents. An agent is automatically
        removed from the set once Python frees it, but Python cannot free an object
        while any strong (normal) reference to it exists anywhere in the program.

        Performance-critical methods are optimized to work directly with weak references,
        avoiding the overhead of creating strong references during iteration.
    """

    # The weak references in order, for indexing. None after a change.
    _ordered: list[weakref.ref[A]] | None = None

    def __init__(
        self,
        agents: Iterable[A],
        *,
        random: Random | None = None,
    ):
        """Initialize the AgentSet with weak references to agents.

        Args:
            agents (Iterable[Agent]): An iterable of Agent objects to be included in the set.
            random (Random | None): The random number generator for this agent set.
        """
        self._agents = weakref.WeakKeyDictionary(dict.fromkeys(agents))
        if (len(self._agents) == 0) and random is None:
            warnings.warn(
                "No Agents specified in creation of AgentSet and no random number generator specified. "
                "This can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()

        if random is not None:
            self.random = random
        else:
            # all agents in an AgentSet should share the same model, just take it from first
            self.random = self._agents.keys().__next__().model.random

    def __len__(self) -> int:
        """Return the number of agents in the AgentSet."""
        return len(self._agents)

    def __iter__(self) -> Iterator[A]:
        """Provide an iterator over the agents in the AgentSet."""
        return self._agents.keys()

    def __contains__(self, agent: A) -> bool:
        """Check if an agent is in the AgentSet. Can be used like `agent in agentset`."""
        return agent in self._agents

    def shuffle(self, *, inplace: bool = False) -> AgentSet[A]:
        """Randomly shuffle the order of agents in the AgentSet.

        Args:
            inplace (bool, optional): If True, shuffles the agents in the current AgentSet; otherwise, returns a new shuffled AgentSet. Defaults to False.

        Returns:
            AgentSet: A shuffled AgentSet. Returns the current AgentSet if inplace is True.

        Note:
            Using inplace = True is more performant

        """
        weakrefs = list(self._agents.keyrefs())
        self.random.shuffle(weakrefs)

        if inplace:
            self._agents.data = dict.fromkeys(weakrefs)
            self._ordered = None
            return self
        else:
            return AgentSet(
                (agent for ref in weakrefs if (agent := ref()) is not None),
                random=self.random,
            )

    def sort(
        self,
        key: Callable[[A], Any] | str,
        *,
        ascending: bool = True,
        inplace: bool = False,
    ) -> AgentSet[A]:
        """Sort the agents in the AgentSet based on a specified attribute or custom function.

        Args:
            key (Callable[[Agent], Any] | str): A function or attribute name based on which the agents are sorted.
            ascending (bool, optional): If True, the agents are sorted from low to high, otherwise from high to low. Defaults to True.
            inplace (bool, optional): If True, sorts the agents in the current AgentSet; otherwise, returns a new sorted AgentSet. Defaults to False.

        Returns:
            AgentSet: A sorted AgentSet. Returns the current AgentSet if inplace is True.
        """
        if isinstance(key, str):
            key = operator.attrgetter(key)

        sorted_agents = sorted(self._agents.keys(), key=key, reverse=not ascending)

        return (
            AgentSet(sorted_agents, random=self.random)
            if not inplace
            else self._update(sorted_agents)
        )

    def _update(self, agents: Iterable[A]):
        """Update the AgentSet with a new set of agents.

        This is a private method primarily used internally by other methods like select, shuffle, and sort.
        """
        self._agents = weakref.WeakKeyDictionary(dict.fromkeys(agents))
        self._ordered = None
        return self

    def do(self, method: str | Callable, *args, **kwargs) -> AgentSet[A]:
        """Invoke a method or function on each agent in the AgentSet.

        The agents act one by one, so each agent sees the changes made by the agents before it.

        Args:
            method (str, callable): the callable to do on each agent

                                        * in case of str, the name of the method to call on each agent.
                                        * in case of callable, the function to be called with each agent as first argument

            *args: Variable length argument list passed to the callable being called.
            **kwargs: Arbitrary keyword arguments passed to the callable being called.

        Returns:
            AgentSet: The AgentSet instance itself.
        """
        # Snapshot keyrefs so we can safely iterate while agents may be removed.
        # Re-check membership: an earlier agent's call may have removed this agent
        # from the set before we reach it (mirrors _HardKeyAgentSet behaviour).
        if isinstance(method, str):
            for agentref in self._agents.keyrefs():
                if agentref in self._agents.data and (agent := agentref()) is not None:
                    getattr(agent, method)(*args, **kwargs)
        else:
            for agentref in self._agents.keyrefs():
                if agentref in self._agents.data and (agent := agentref()) is not None:
                    method(agent, *args, **kwargs)

        return self

    def shuffle_do(self, method: str | Callable, *args, **kwargs) -> AgentSet[A]:
        """Shuffle the agents in the AgentSet and then invoke a method or function on each agent.

        It's a fast, optimized version of calling shuffle() followed by do(). As with do(),
        each agent sees the changes made by the agents before it.
        """
        weakrefs = list(self._agents.keyrefs())
        self.random.shuffle(weakrefs)

        if isinstance(method, str):
            for ref in weakrefs:
                if ref in self._agents.data and (agent := ref()) is not None:
                    getattr(agent, method)(*args, **kwargs)
        else:
            for ref in weakrefs:
                if ref in self._agents.data and (agent := ref()) is not None:
                    method(agent, *args, **kwargs)

        return self

    def map(self, method: str | Callable, *args, **kwargs) -> list[Any]:
        """Invoke a method or function on each agent in the AgentSet and return the results.

        Args:
            method (str, callable): the callable to apply on each agent

                                        * in case of str, the name of the method to call on each agent.
                                        * in case of callable, the function to be called with each agent as first argument

            *args: Variable length argument list passed to the callable being called.
            **kwargs: Arbitrary keyword arguments passed to the callable being called.

        Returns:
           list[Any]: The results of the callable calls
        """
        # Re-check membership after resolving the weakref: an earlier agent's
        # call may have removed this agent from the set (mirrors _HardKeyAgentSet).
        if isinstance(method, str):
            res = [
                getattr(agent, method)(*args, **kwargs)
                for agentref in self._agents.keyrefs()
                if agentref in self._agents.data and (agent := agentref()) is not None
            ]
        else:
            res = [
                method(agent, *args, **kwargs)
                for agentref in self._agents.keyrefs()
                if agentref in self._agents.data and (agent := agentref()) is not None
            ]

        return res

    def __getitem__(self, item):
        """Return the agent at a position, or a list of agents for a slice."""
        refs = self._ordered
        # An agent that Python has freed is gone from _agents, so the length differs
        if refs is None or len(refs) != len(self._agents):
            refs = [ref for ref in self._agents.data if ref() is not None]
            self._ordered = refs
        if isinstance(item, slice):
            return [agent for ref in refs[item] if (agent := ref()) is not None]
        return refs[item]()

    def add(self, agent: A):
        """Add an agent to the AgentSet.

        Args:
            agent (Agent): The agent to add to the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        self._agents[agent] = None
        self._ordered = None

    def discard(self, agent: A):
        """Remove an agent from the AgentSet if it exists.

        This method does not raise an error if the agent is not present.

        Args:
            agent (Agent): The agent to remove from the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        with contextlib.suppress(KeyError):
            self.remove(agent)

    def remove(self, agent: A):
        """Remove an agent from the AgentSet.

        This method raises an error if the agent is not present.

        Args:
            agent (Agent): The agent to remove from the set.

        Note:
            This method is an implementation of the abstract method from MutableSet.
        """
        del self._agents[agent]
        self._ordered = None

    def __getstate__(self):
        """Retrieve the state of the AgentSet for serialization.

        Returns:
            dict: A dictionary representing the state of the AgentSet.
        """
        return {"agents": list(self._agents.keys()), "random": self.random}

    def __setstate__(self, state):
        """Set the state of the AgentSet during deserialization.

        Args:
            state (dict): A dictionary representing the state to restore.
        """
        self.random = state["random"]
        self._update(state["agents"])


class _HardKeyAgentSet[A: Agent](AbstractAgentSet[A]):
    """A collection class that represents an ordered set of agents using strong references.

    This implementation uses strong references (hard keys) to agents, preventing them
    from being garbage collected as long as they remain in the set. This eliminates WeakKeyDictionary overhead for Model-managed collections where lifecycle is explicitly controlled.

    CRITICAL SAFETY FEATURE:
        To prevent "Zombie Agents" (memory leaks), any operation that creates a
        subset, view, or copy of this set (like select, shuffle(inplace=False),
        or groupby) will automatically 'downgrade' the result to a standard
        AgentSet (weak references).

    Only the model adds and removes agents, with ``_add`` and ``_remove``, so that
    its sets always hold the same agents.
    """

    # The agents in order, for indexing. None after a change.
    _ordered: list[A] | None = None

    def __init__(
        self,
        agents: Iterable[A],
        *,
        random: Random | None = None,
    ):
        """Initialize the _HardKeyAgentSet with strong references to agents.

        Args:
            agents (Iterable[Agent]): An iterable of Agent objects to be included in the set.
            random (Random | None): The random number generator for this agent set.
        """
        self._agents: dict[A, None] = dict.fromkeys(agents)

        # Handle empty sets and random number generation
        if (len(self._agents) == 0) and random is None:
            warnings.warn(
                "No Agents specified in creation of AgentSet and no random number generator specified. "
                "This can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()

        if random is not None:
            self.random = random
        else:
            # Take random from the first agent if available
            if len(self._agents) > 0:
                self.random = next(iter(self._agents)).model.random
            else:
                self.random = Random()

    def __len__(self) -> int:
        """Return the number of agents in the _HardKeyAgentSet."""
        return len(self._agents)

    def __iter__(self) -> Iterator[A]:
        """Provide an iterator over the agents in the _HardKeyAgentSet."""
        return iter(self._agents.keys())

    def __contains__(self, agent: A) -> bool:
        """Check if an agent is in the _HardKeyAgentSet. Can be used like `agent in agentset`."""
        return agent in self._agents

    def _add(self, agent: A) -> None:
        """Add an agent. Only for the model."""
        self._agents[agent] = None
        self._ordered = None

    def _remove(self, agent: A) -> None:
        """Remove an agent, or raise a KeyError if it's not there. Only for the model."""
        del self._agents[agent]
        self._ordered = None

    def _refuse_change(self, *args) -> None:
        """Raise, because the other sets of the model would still have the old agents."""
        raise TypeError(
            "You can't add or remove agents in model.agents or model.agents_by_type "
            "directly. Creating an agent adds it, and agent.remove() removes it. To "
            "make a selection, use select() without inplace, or change a copy, such "
            "as model.agents.copy()."
        )

    # Every other method that changes which agents are in the set uses one of these
    add = discard = remove = _update = _refuse_change

    def __getitem__(self, item):
        """Return the agent at a position, or a list of agents for a slice."""
        if self._ordered is None:
            self._ordered = list(self._agents)
        return self._ordered[item]

    # These methods ensure that views returned to the user do not hold strong refs.

    def _from_iterable(self, it: Iterable[A]) -> AgentSet[A]:
        """Build a new result as a standard AgentSet (Weak Refs)."""
        return AgentSet(it, random=self.random)

    def copy(self) -> AgentSet[A]:
        """Return a shallow copy as a standard AgentSet (Weak Refs)."""
        return AgentSet(self._agents, random=self.random)

    def __copy__(self):
        """Support for copy.copy(). Returns a standard AgentSet."""
        return self.copy()

    def do(self, method: str | Callable, *args, **kwargs) -> _HardKeyAgentSet[A]:
        """Invoke a method on each agent."""
        # Snapshot keys to avoid RuntimeError if agents are removed during iteration
        agents = list(self._agents)

        if isinstance(method, str):
            for agent in agents:
                # Check if agent is still in the set (wasn't removed by previous steps)
                if agent in self._agents:
                    getattr(agent, method)(*args, **kwargs)
        else:
            for agent in agents:
                if agent in self._agents:
                    method(agent, *args, **kwargs)
        return self

    def shuffle_do(
        self, method: str | Callable, *args, **kwargs
    ) -> _HardKeyAgentSet[A]:
        """Shuffle and invoke a method on each agent."""
        agents = list(self._agents)
        self.random.shuffle(agents)

        if isinstance(method, str):
            for agent in agents:
                if agent in self._agents:
                    getattr(agent, method)(*args, **kwargs)
        else:
            for agent in agents:
                if agent in self._agents:
                    method(agent, *args, **kwargs)
        return self

    def map(self, method: str | Callable, *args, **kwargs) -> list[Any]:
        """Invoke a method and return results."""
        agents = list(self._agents)

        if isinstance(method, str):
            return [
                getattr(agent, method)(*args, **kwargs)
                for agent in agents
                if agent in self._agents
            ]
        else:
            return [
                method(agent, *args, **kwargs)
                for agent in agents
                if agent in self._agents
            ]

    def shuffle(self, *, inplace: bool = False) -> AbstractAgentSet[A]:
        """Shuffle agents. Returns a standard AgentSet (Weak) if inplace=False."""
        agents = list(self._agents)
        self.random.shuffle(agents)

        if inplace:
            self._agents = dict.fromkeys(agents)
            self._ordered = None
            return self
        else:
            # Downgrade to standard AgentSet
            return AgentSet(agents, random=self.random)

    def sort(
        self,
        key: Callable[[A], Any] | str,
        *,
        ascending: bool = True,
        inplace: bool = False,
    ) -> AbstractAgentSet[A]:
        """Sort agents. Returns a standard AgentSet (Weak) if inplace=False."""
        if isinstance(key, str):
            key = operator.attrgetter(key)

        sorted_agents = sorted(self._agents.keys(), key=key, reverse=not ascending)

        if inplace:
            self._agents = dict.fromkeys(sorted_agents)
            self._ordered = None
            return self
        else:
            # Downgrade to standard AgentSet
            return AgentSet(sorted_agents, random=self.random)


class GroupBy:
    """Helper class for AgentSet.groupby.

    Attributes:
        groups (dict): A dictionary with the group_name as key and group as values

    """

    def __init__(self, groups: dict[Any, list | AbstractAgentSet]):
        """Initialize a GroupBy instance.

        Args:
            groups (dict): A dictionary with the group_name as key and group as values

        """
        self.groups: dict[Any, list | AbstractAgentSet] = dict(groups)

    def get_group(
        self, name: Hashable, default: Any = _MISSING
    ) -> list | AbstractAgentSet | Any:
        """Return the group for the given name.

        Args:
            name (Hashable): The group name to retrieve.
            default (Any, optional): Value to return when the group is missing.

        Raises:
            KeyError: If the group does not exist and no default is provided.
        """
        try:
            return self.groups[name]
        except KeyError as err:
            if default is not _MISSING:
                return default
            raise KeyError(f"No group found with name: {name}") from err

    def map(self, method: Callable | str, *args, **kwargs) -> dict[Any, Any]:
        """Apply the specified callable to each group and return the results.

        Args:
            method (Callable, str): The callable to apply to each group,

                                    * if ``method`` is a callable, it will be called it will be called with the group as first argument
                                    * if ``method`` is a str, it should refer to a method on the group

                                    Additional arguments and keyword arguments will be passed on to the callable.
            args: arguments to pass to the callable
            kwargs: keyword arguments to pass to the callable

        Returns:
            dict with group_name as key and the return of the method as value

        Notes:
            this method is useful for methods or functions that do return something. It
            will break method chaining. For that, use ``do`` instead.

        """
        if isinstance(method, str):
            return {
                k: getattr(v, method)(*args, **kwargs) for k, v in self.groups.items()
            }
        else:
            return {k: method(v, *args, **kwargs) for k, v in self.groups.items()}

    def do(self, method: Callable | str, *args, **kwargs) -> GroupBy:
        """Apply the specified callable to each group.

        Args:
            method (Callable, str): The callable to apply to each group,

                                    * if ``method`` is a callable, it will be called it will be called with the group as first argument
                                    * if ``method`` is a str, it should refer to a method on the group

                                    Additional arguments and keyword arguments will be passed on to the callable.
            args: arguments to pass to the callable
            kwargs: keyword arguments to pass to the callable

        Returns:
            the original GroupBy instance

        Notes:
            this method is useful for methods or functions that don't return anything and/or
            if you want to chain multiple do calls

        """
        if isinstance(method, str):
            for v in self.groups.values():
                getattr(v, method)(*args, **kwargs)
        else:
            for v in self.groups.values():
                method(v, *args, **kwargs)

        return self

    def count(self) -> dict[Any, int]:
        """Return the count of agents in each group.

        Returns:
            dict: A dictionary mapping group names to the number of agents in each group.
        """
        return {k: len(v) for k, v in self.groups.items()}

    def agg(self, attr_name: str, func: Callable) -> dict[Hashable, Any]:
        """Aggregate the values of a specific attribute across each group using the provided function.

        Args:
            attr_name (str): The name of the attribute to aggregate.
            func (Callable): The function to apply (e.g., sum, min, max, mean).

        Returns:
            dict[Hashable, Any]: A dictionary mapping group names to the result of applying the aggregation function.
        """
        return {
            group_name: func([getattr(agent, attr_name) for agent in group])
            for group_name, group in self.groups.items()
        }

    def __iter__(self):  # noqa: D105
        return iter(self.groups.items())

    def __contains__(self, name: Hashable) -> bool:
        """Check if there is a group with this name."""
        return name in self.groups

    def __len__(self):  # noqa: D105
        return len(self.groups)

    def __repr__(self) -> str:
        """Return a representation showing each group's identifier and size."""
        sizes = {name: len(group) for name, group in self.groups.items()}
        return f"{type(self).__name__}({len(self)} groups: {sizes})"
