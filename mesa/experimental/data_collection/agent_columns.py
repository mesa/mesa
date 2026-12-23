"""Agent attributes declared on the agent class and stored in NumPy columns.

An agent class declares which of its attributes live in a column::

    class MoneyAgent(CellAgent):
        wealth = AgentColumn(int, default=1)

Every model then keeps one table per agent class, with one NumPy array per
declared attribute and one row per agent. The tables belong to the model, so
two models that use the same agent class never share storage, and agents are
added to the table when they are created. The tables are the state the model
runs on: they exist whether or not the model has a dataset for them, and
closing the data registry leaves them as they are.

``agent.wealth`` reads and writes the agent's cell in that array, and
``model.data_registry.track_agents_numpy(MoneyAgent, "wealth", "wealth")`` gives
a dataset over the columns, to record them and to read and write them for all
agents at once.

Nothing is installed on or removed from the agent class at run time: the class
body is the single place that says which attributes are columns.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mesa.agent import Agent

__all__ = ["AgentColumn", "AgentTable", "AgentTables", "declared_columns"]

# Key in an agent's __dict__ for its row: (the table's columns, row index).
_ROW = "_mesa_column_row"

_NO_DEFAULT = object()


class AgentColumn:
    """Declare an agent attribute that is stored in a NumPy column.

    Args:
        dtype: NumPy dtype of the column, such as ``float``, ``int`` or ``bool``.
        default: value of the attribute until the agent assigns it. Defaults
            to NaN for floating point columns; other columns must give one, so
            a row never holds a value nobody wrote.

    Raises:
        TypeError: if a column that is not floating point has no default.
        ValueError: if the default cannot be stored in the column's dtype.

    Reading the attribute gives a Python scalar (``float``, ``int``, ``bool``),
    as a plain attribute would. An ``int`` column takes integers and floats
    with an integral value (3.0); a ``bool`` column takes only booleans. Any
    other value raises ``TypeError`` instead of being truncated (2.9 would
    otherwise be stored as 2, and "no" as True). So does a value NumPy cannot
    store in the column at all, such as a string in a ``float`` column.

    An agent that is not in a model's table, for example after
    ``agent.remove()``, keeps the value as a plain attribute, so it can still be
    read.
    """

    def __init__(self, dtype: Any = float, *, default: Any = _NO_DEFAULT):
        """Initialize the column declaration."""
        self.dtype = np.dtype(dtype)
        # values of this exact type are stored without a check
        self._exact_type = {"b": bool, "i": int, "u": int}.get(self.dtype.kind)
        self.name: str | None = None
        spelled = getattr(dtype, "__name__", repr(dtype))
        if default is _NO_DEFAULT:
            if self.dtype.kind != "f":
                raise TypeError(
                    f"an AgentColumn of dtype {spelled} needs a default, "
                    f"for example AgentColumn({spelled}, default=0)"
                )
            default = math.nan
        try:
            if self._exact_type is not None:
                default = self._checked(default)
            default = np.array(default, dtype=self.dtype).item()
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"default {default!r} cannot be stored in an AgentColumn of "
                f"dtype {spelled}"
            ) from e
        self.default = default

    def __set_name__(self, owner: type, name: str) -> None:
        """Remember the attribute name and mark the class as having columns."""
        self.name = name
        # Agent.__init__ reads this flag (inherited by subclasses) to decide
        # whether a new agent needs a row
        type.__setattr__(owner, "_mesa_has_columns", True)

    def __get__(self, agent: Agent | None, owner: type | None = None) -> Any:
        """Return the agent's value from its row, or the plain attribute."""
        if agent is None:
            return self
        state = agent.__dict__
        row = state.get(_ROW)
        if row is not None:
            columns, index = row
            return columns[self.name].item(index)
        return state.get(self.name, self.default)

    def __set__(self, agent: Agent, value: Any) -> None:
        """Write the value into the agent's row, or keep it as a plain attribute.

        Raises:
            TypeError: if the value cannot be stored in the column
        """
        state = agent.__dict__
        row = state.get(_ROW)
        if row is not None:
            if (exact := self._exact_type) is not None and value.__class__ is not exact:
                value = self._checked(value)
            columns, index = row
            try:
                columns[self.name][index] = value
            except (TypeError, ValueError) as e:
                raise self._cannot_store(value) from e
        else:
            state[self.name] = value

    def _cannot_store(self, value: Any) -> TypeError:
        """Return the error for a value NumPy cannot store in the column."""
        return TypeError(
            f"{value!r} cannot be stored in the {self.dtype.name} AgentColumn "
            f"{self.name!r}"
        )

    def _checked(self, value: Any) -> Any:
        """Return the value for an int or bool column, or raise if it would change.

        Raises:
            TypeError: if the value is not a boolean for a bool column, or not an
                integer or an integral float for an int column
        """
        if self.dtype.kind == "b":
            if isinstance(value, bool | np.bool_):
                return bool(value)
        elif isinstance(value, int | np.integer):
            return value
        elif isinstance(value, float | np.floating) and float(value).is_integer():
            return int(value)
        raise TypeError(
            f"{value!r} does not fit the {self.dtype.name} AgentColumn "
            f"{self.name!r} without changing; declare the column with the dtype of "
            "these values, or convert the value"
        )

    def _checked_array(self, values: Any) -> np.ndarray:
        """Return values for many agents in the column's dtype, or raise.

        The rules are those for a single value: an int column takes integers
        and floats with an integral value, a bool column only booleans.

        Raises:
            TypeError: if a value would change when stored, or can't be stored
        """
        array = np.asarray(values)
        given = array.dtype.kind
        kind = self.dtype.kind
        if kind == "b":
            fits = given == "b"
        elif kind in "iu":
            # NaN and infinity are not integral, so they are refused as well
            fits = given in "iub" or (
                given == "f" and bool(np.all(np.mod(array, 1) == 0))
            )
        else:
            fits = True
        if not fits:
            raise TypeError(
                f"values of dtype {array.dtype.name} do not fit the "
                f"{self.dtype.name} AgentColumn {self.name!r} without changing; "
                "declare the column with the dtype of these values, or convert "
                "the values"
            )
        try:
            # no copy when the values already have the column's dtype
            return array.astype(self.dtype, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(
                f"values of dtype {array.dtype.name} cannot be stored in the "
                f"{self.dtype.name} AgentColumn {self.name!r}"
            ) from e

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"AgentColumn({self.dtype.name}, name={self.name!r})"


def declared_columns(agent_class: type) -> dict[str, AgentColumn]:
    """Return the columns declared on an agent class and its base classes.

    Columns come in declaration order, those of base classes first. A
    subclass inherits the columns of its bases and can declare more.

    Raises:
        TypeError: if a subclass redefines a column of a base class as
            something else, since datasets over the base class would then miss
            the attribute for the subclass's agents.
    """
    try:
        return agent_class.__dict__["_mesa_declared_columns"]
    except KeyError:
        pass
    # walk the bases first, so columns come in declaration order (as in a
    # dataclass), base class columns before those a subclass adds
    columns = {}
    for klass in reversed(agent_class.__mro__):
        for name, attribute in vars(klass).items():
            if isinstance(attribute, AgentColumn):
                columns[name] = attribute
            elif name in columns:
                raise TypeError(
                    f"{klass.__name__}.{name} redefines the AgentColumn "
                    f"{name!r} of a base class; declare it as an AgentColumn "
                    "or give the attribute another name"
                )
    # cached on the class itself, so subclasses compute their own
    type.__setattr__(agent_class, "_mesa_declared_columns", columns)
    return columns


class AgentTable:
    """The columns of one agent class in one model.

    Rows are kept contiguous from 0 to ``len(table) - 1``: a removed agent's row
    is filled with the last row. Use the columns through a dataset rather than
    directly.

    Args:
        agent_class: the exact class of the agents in the table
        capacity: number of rows to allocate up front
    """

    _GROWTH_FACTOR = 2.0
    _MIN_GROWTH = 100

    def __init__(self, agent_class: type[Agent], capacity: int = 100):
        """Initialize an empty table."""
        self.agent_class = agent_class
        self.declarations = declared_columns(agent_class)
        capacity = max(capacity, 1)
        self.columns: dict[str, np.ndarray] = {
            name: np.empty(capacity, dtype=column.dtype)
            for name, column in self.declarations.items()
        }
        self.unique_ids = np.zeros(capacity, dtype=np.int64)
        self.agents: list[Agent] = []

    def __len__(self) -> int:
        """Return the number of agents in the table."""
        return len(self.agents)

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"AgentTable({self.agent_class.__name__}, rows={len(self)}, "
            f"columns={list(self.columns)})"
        )

    @property
    def capacity(self) -> int:
        """Number of rows allocated."""
        return len(self.unique_ids)

    def _grow(self) -> None:
        old = self.capacity
        new = old + max(int(old * (self._GROWTH_FACTOR - 1)), self._MIN_GROWTH)
        for name, array in self.columns.items():
            grown = np.empty(new, dtype=array.dtype)
            grown[:old] = array
            self.columns[name] = grown
        ids = np.zeros(new, dtype=np.int64)
        ids[:old] = self.unique_ids
        self.unique_ids = ids

    def add(self, agent: Agent) -> None:
        """Give the agent a row and move its column values into it.

        A value assigned before the agent joined (for example before
        ``super().__init__()``) is moved from the agent into its row. A column
        the agent has not assigned gets the column's default.

        Raises:
            TypeError: if a value cannot be stored in its column. The agent
                and the table are then left as they were.
        """
        index = len(self.agents)
        if index >= self.capacity:
            self._grow()
        state = agent.__dict__
        # check every value first, so a bad one leaves agent and table unchanged
        values = {}
        for name, column in self.declarations.items():
            value = state.get(name, column.default)
            if (
                column._exact_type is not None
                and value.__class__ is not column._exact_type
            ):
                value = column._checked(value)
            values[name] = value
        # fill the row before taking anything from the agent: row `index` is
        # not in use yet, so a value NumPy refuses leaves both unchanged
        for name, value in values.items():
            try:
                self.columns[name][index] = value
            except (TypeError, ValueError) as e:
                raise self.declarations[name]._cannot_store(value) from e
        for name in values:
            state.pop(name, None)
        self.unique_ids[index] = agent.unique_id
        self.agents.append(agent)
        state[_ROW] = (self.columns, index)

    def remove(self, agent: Agent) -> None:
        """Remove the agent's row; the agent keeps its values as plain attributes.

        Raises:
            ValueError: if the agent is not in this table
        """
        state = agent.__dict__
        row = state.get(_ROW)
        if row is None or row[0] is not self.columns:
            raise ValueError(f"{agent!r} is not in this table")
        index = row[1]
        for name, array in self.columns.items():
            state[name] = array[index].item()
        del state[_ROW]

        last = len(self.agents) - 1
        if index != last:
            moved = self.agents[last]
            for array in self.columns.values():
                array[index] = array[last]
            self.unique_ids[index] = self.unique_ids[last]
            self.agents[index] = moved
            moved.__dict__[_ROW] = (self.columns, index)
        self.agents.pop()

    def view(self, name: str) -> np.ndarray:
        """Return the live column of an attribute, one entry per agent (no copy)."""
        return self.columns[name][: len(self.agents)]

    def __getstate__(self) -> dict[str, Any]:
        """Return state for pickling and copying."""
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state, re-linking every agent's row to the restored columns."""
        self.__dict__.update(state)
        for index, agent in enumerate(self.agents):
            agent.__dict__[_ROW] = (self.columns, index)


class AgentTables(dict):
    """The tables of one model: its ``AgentTable`` per agent class.

    A model has one, and ``Agent`` adds and removes the agents whose class
    declares columns. A table is created when the first agent of a class is.
    """

    def add(self, agent: Agent) -> None:
        """Give a new agent a row in the table of its class.

        Raises:
            TypeError: if a value the agent already has cannot be stored
        """
        agent_class = type(agent)
        table = self.get(agent_class)
        if table is None:
            table = self[agent_class] = AgentTable(agent_class)
        table.add(agent)

    def remove(self, agent: Agent) -> None:
        """Remove an agent from the table of its class; it keeps its values."""
        table = self.get(type(agent))
        if table is not None and _ROW in agent.__dict__:
            table.remove(agent)
