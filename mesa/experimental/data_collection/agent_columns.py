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

# The kinds of NumPy dtype a column can have: the ones a dataset can record.
_KINDS = "biufU"
_EXAMPLE_DEFAULTS = {"b": "False", "i": "0", "u": "0", "U": "''"}
_BOOLS = (bool, np.bool_)
_INTS = (int, np.integer, np.bool_)
_FLOATS = (float, np.floating)


class _AlwaysChecked:
    """Stands in for the exact type of a column whose every value is checked."""


def _dtype_name(dtype: np.dtype) -> str:
    """Return the name of a dtype for a message: U8 instead of str256."""
    return f"U{dtype.itemsize // 4}" if dtype.kind == "U" else dtype.name


def _as_strings(values: Any, array: np.ndarray) -> np.ndarray | None:
    """Return values as a NumPy array of strings, or None if one is not a string.

    NumPy would store ``str()`` of a str subclass, which for a ``(str, Enum)``
    member is its name and not its characters, and pandas hands strings over
    as objects. Both are taken as the strings they are.
    """
    if isinstance(values, np.ndarray) and array.dtype.kind == "U":
        return array
    objects = np.asarray(values, dtype=object)
    if not all(isinstance(value, str) for value in objects.flat):
        return None
    strings = [str.__str__(value) for value in objects.flat]
    return np.array(strings, dtype=str).reshape(objects.shape)


class AgentColumn:
    """Declare an agent attribute that is stored in a NumPy column.

    Args:
        dtype: NumPy dtype of the column: a number (``float``, ``int``,
            ``np.uint8``, ...), ``bool``, or a string with a width such as
            ``"U16"``.
        default: value of the attribute until the agent assigns it. Defaults
            to NaN for floating point columns; other columns must give one, so
            a row never holds a value nobody wrote.

    Raises:
        TypeError: if the dtype is not one of the above, or if a column that is
            not floating point has no default.
        ValueError: if the default cannot be stored in the column's dtype.

    Reading the attribute gives a Python scalar (``float``, ``int``, ``bool``,
    ``str``), as a plain attribute would. An ``int`` column takes integers
    within its range and floats with an integral value (3.0), a ``bool`` column
    takes only booleans, and a string column takes strings up to its width.
    Any other value raises ``TypeError`` instead of being changed (2.9 would
    otherwise be stored as 2, 300 in a ``np.uint8`` column as 44, and "no" as
    True). So does a value NumPy cannot store in the column at all, such as a
    word in a ``float`` column. A ``float`` column is not checked beyond that:
    it converts as NumPy does, so ``None`` is stored as NaN and ``"1.5"`` as
    1.5.

    An agent that is not in a model's table, for example after
    ``agent.remove()``, keeps the value as a plain attribute, so it can still be
    read.

    Notes:
        A column is not an ``Observable``: writing it sends no signal, so a
        computed property that reads it is not recomputed.

        Reading or writing one agent is slower than a plain attribute. A column
        pays off when the values of all agents are read or written at once,
        through the dataset's ``column`` and ``set_column``.

        The value read is a plain Python scalar. A member of an ``IntEnum``
        kept in an ``int`` column comes back as an ``int``: compare it with
        ``==``, not with ``is``. Test the NaN default of a ``float`` column
        with ``math.isnan``.
    """

    def __init__(self, dtype: Any = float, *, default: Any = _NO_DEFAULT):
        """Initialize the column declaration."""
        self.dtype = np.dtype(dtype)
        kind = self.dtype.kind
        if (
            kind not in _KINDS
            or not self.dtype.isnative
            or (kind == "f" and self.dtype.itemsize > 8)
        ):
            raise TypeError(
                f"an AgentColumn can't have dtype {self.dtype}, which a dataset "
                "can't record; use bool, an integer or a float of up to 64 bits, "
                "or a string with a width such as 'U16'"
            )
        # number of characters of a string column
        self._width = self.dtype.itemsize // 4 if kind == "U" else 0
        if kind == "U" and not self._width:
            raise TypeError(
                "a string AgentColumn needs a width, for example "
                "AgentColumn('U16', default=''); NumPy would cut every value of "
                "a plain str column down to one character"
            )
        # the range of an integer column
        limits = np.iinfo(self.dtype) if kind in "iu" else None
        self._min = limits.min if limits else 0
        self._max = limits.max if limits else 0
        # the same range for floats: from _low up to, not including, _high
        self._low = np.float64(self._min)
        self._high = np.float64(self._max + 1)
        self._dtype_name = _dtype_name(self.dtype)
        # the dtype as it was given, for a message and as an argument in code
        if isinstance(dtype, type) and dtype.__module__ == "builtins":
            given = spelled = dtype.__name__
        else:
            given, spelled = self._dtype_name, repr(self._dtype_name)
        # values of this exact type are stored without a check; a string is
        # always checked, for its length
        self._exact_type = {"b": bool, "i": int, "u": int, "U": _AlwaysChecked}.get(
            kind
        )
        self.name: str | None = None
        if default is _NO_DEFAULT:
            if kind != "f":
                raise TypeError(
                    f"an AgentColumn of dtype {given} needs a "
                    f"default, for example AgentColumn({spelled}, "
                    f"default={_EXAMPLE_DEFAULTS[kind]})"
                )
            default = math.nan
        try:
            if self._exact_type is not None:
                default = self._checked(default)
            default = np.array(default, dtype=self.dtype).item()
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(
                f"default {default!r} cannot be stored in an AgentColumn of "
                f"dtype {given}"
            ) from e
        self.default = default

    def __set_name__(self, owner: type, name: str) -> None:
        """Remember the attribute name and mark the class as having columns.

        Raises:
            TypeError: if the column already belongs to another attribute
        """
        if self.name is not None and self.name != name:
            raise TypeError(
                f"one AgentColumn can't be both {self.name!r} and {name!r}; "
                "give each attribute its own AgentColumn"
            )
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
        if self.name is None:
            raise self._added_late()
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
            except (TypeError, ValueError, OverflowError) as e:
                raise self._cannot_store(value) from e
        elif self.name is None:
            raise self._added_late()
        else:
            state[self.name] = value

    @staticmethod
    def _added_late() -> TypeError:
        """Return the error for a column that was not declared in a class body."""
        return TypeError(
            "this AgentColumn was added to the agent class after the class was "
            "created; declare AgentColumn attributes in the class body"
        )

    def _cannot_store(self, value: Any) -> TypeError:
        """Return the error for a value NumPy cannot store in the column."""
        return TypeError(
            f"{value!r} cannot be stored in the {self._dtype_name} AgentColumn "
            f"{self.name!r}"
        )

    def _checked(self, value: Any) -> Any:
        """Return the value for an int, bool or string column, or raise.

        An integer comes back as a Python ``int``, which NumPy refuses when it
        is out of the column's range (it would wrap a NumPy integer around).

        Raises:
            TypeError: if the value is not a boolean for a bool column, not an
                integer or an integral float for an int column, or not a string
                that fits for a string column
        """
        exact = self._exact_type
        if exact is bool:
            if isinstance(value, _BOOLS):
                return bool(value)
        elif exact is int:
            if isinstance(value, _INTS) or (
                isinstance(value, _FLOATS) and float(value).is_integer()
            ):
                return int(value)
        elif isinstance(value, str):
            # the characters of the string itself: str() of a (str, Enum)
            # member is its name
            text = str.__str__(value)
            if len(text) <= self._width:
                return text
        raise TypeError(
            f"{value!r} does not fit the {self._dtype_name} AgentColumn "
            f"{self.name!r} without changing; declare the column with the dtype of "
            "these values, or convert the value"
        )

    def _checked_array(self, values: Any) -> np.ndarray:
        """Return values for many agents in the column's dtype, or raise.

        The rules are those for a single value: an int column takes integers
        within its range and floats with an integral value, a bool column only
        booleans, a string column strings up to its width.

        Raises:
            TypeError: if a value would change when stored, or can't be stored
        """
        array = np.asarray(values)
        given = array.dtype.kind
        kind = self.dtype.kind
        converted = None
        if not array.size:
            # nothing to store; NumPy makes an empty list an array of floats
            fits = True
        elif kind == "b":
            fits = given == "b"
        elif kind == "f":
            # the imaginary part of a complex number would be dropped
            fits = given != "c"
        elif kind == "U":
            strings = _as_strings(values, array)
            if strings is not None:
                array = strings
            fits = (
                strings is not None and int(np.char.str_len(array).max()) <= self._width
            )
        elif given == "b" or (given in "iu" and np.can_cast(array.dtype, self.dtype)):
            # every value of the given dtype is in the column's range
            fits = True
        elif given in "iu":
            fits = self._min <= int(array.min()) and int(array.max()) <= self._max
        elif given == "f":
            # NaN and infinity fail the comparison, so they are refused as well
            fits = bool(self._low <= array.min() and array.max() < self._high)
            if fits:
                # in range, so the cast is exact for every integral value
                converted = array.astype(self.dtype)
                fits = bool((converted == array).all())
        else:
            fits = False
        if not fits:
            raise TypeError(
                f"values of dtype {_dtype_name(array.dtype)} do not fit the "
                f"{self._dtype_name} AgentColumn {self.name!r} without changing; "
                "declare the column with the dtype of these values, or convert "
                "the values"
            )
        if converted is not None:
            return converted
        try:
            # no copy when the values already have the column's dtype
            return array.astype(self.dtype, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(
                f"values of dtype {_dtype_name(array.dtype)} cannot be stored in "
                f"the {self._dtype_name} AgentColumn {self.name!r}"
            ) from e

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"AgentColumn({self._dtype_name}, name={self.name!r})"


def declared_columns(agent_class: type) -> dict[str, AgentColumn]:
    """Return the columns declared on an agent class and its base classes.

    Columns come in declaration order, those of base classes first. A
    subclass inherits the columns of its bases and can declare more. It can
    also declare a column again to give it another default.

    Raises:
        TypeError: if a subclass redefines a column of a base class as
            something else or with another dtype, since a dataset over the base
            class has one type per column for all its agents; or if a column
            was added to a class after the class was created.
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
                if attribute.name != name:
                    raise TypeError(
                        f"{klass.__name__}.{name} is an AgentColumn that was "
                        "added after the class was created; declare AgentColumn "
                        "attributes in the class body"
                    )
                inherited = columns.get(name)
                if inherited is not None and inherited.dtype != attribute.dtype:
                    raise TypeError(
                        f"{klass.__name__}.{name} declares the "
                        f"{inherited._dtype_name} AgentColumn {name!r} of a base "
                        f"class again as {attribute._dtype_name}; a subclass can "
                        "change the default of a column, not its dtype"
                    )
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
            except (TypeError, ValueError, OverflowError) as e:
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
            state[name] = array.item(index)
        del state[_ROW]

        last = len(self.agents) - 1
        if index > last or self.agents[index] is not agent:
            # a copy.copy() of an agent: the row belongs to the original
            return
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

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state, re-linking every agent's row to the restored columns.

        An agent class that leaves private attributes out of its own pickled
        state would otherwise come back without its row.
        """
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
