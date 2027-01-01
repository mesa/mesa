"""Agent attributes declared on the agent class and stored in NumPy columns.

An agent class declares which of its attributes live in a column::

    class MoneyAgent(CellAgent):
        wealth = AgentColumn(int, default=1)

Every model then keeps one table per agent class, with one NumPy array per
declared attribute and one row per agent. The tables belong to the model, so
two models that use the same agent class never share storage, and agents are
added to the table when they are created. The tables are the state the model
runs on: they exist whether or not the model has a state for them, and
closing the registry of states leaves them as they are.

``agent.wealth`` reads and writes the agent's cell in that array.
``model.agent_tables[MoneyAgent]`` is the table of the class and its
subclasses, to read and write a column for all agents at once, and
``model.states.track_agents_numpy(MoneyAgent, "wealth", fields="wealth")`` gives a state
with the columns, which a recorder can record.

Nothing is installed on or removed from the agent class at run time: the class
body is the single place that says which attributes are columns.
"""

from __future__ import annotations

import contextlib
import math
import operator
from collections.abc import Callable, Iterable, Mapping
from itertools import repeat
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mesa.agent import Agent

__all__ = ["AgentColumn", "AgentTable", "AgentTables", "declared_columns"]

# Key in an agent's __dict__ for its row: (the table's columns, row index).
_ROW = "_mesa_column_row"

_NO_DEFAULT = object()

# The kinds of NumPy dtype a column can have: the ones a recorder can store.
_KINDS = "biufU"
_EXAMPLE_DEFAULTS = {"b": "False", "i": "0", "u": "0", "U": "''"}
_BOOLS = (bool, np.bool_)
_INTS = (int, np.integer, np.bool_)
_FLOATS = (float, np.floating)
# from here on a float64 can no longer tell neighbouring integers apart
_EXACT_FLOATS = 2.0**53
_INT64_MAX = np.iinfo(np.int64).max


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
        through the table of the class, ``model.agent_tables[MoneyAgent]``.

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
                f"an AgentColumn can't have dtype {self.dtype}, which a recorder "
                "can't store; use bool, an integer or a float of up to 64 bits, "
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
            if (
                fits
                and not isinstance(values, np.ndarray)
                and (np.abs(array).max() >= _EXACT_FLOATS)
            ):
                # NumPy made floats of a list that has integers too large for
                # a float, and rounded them: take the values one by one
                converted = self._checked_one_by_one(values)
            elif fits:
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
        except (TypeError, ValueError, OverflowError) as e:
            raise TypeError(
                f"values of dtype {_dtype_name(array.dtype)} cannot be stored in "
                f"the {self._dtype_name} AgentColumn {self.name!r}"
            ) from e

    def _checked_one_by_one(self, values: Any) -> np.ndarray:
        """Return values for an int column, each checked as a single value is.

        Raises:
            TypeError: if a value would change when stored, or can't be stored
        """
        objects = np.asarray(values, dtype=object)
        checked = [self._checked(value) for value in objects.flat]
        try:
            return np.array(checked, dtype=self.dtype).reshape(objects.shape)
        except OverflowError as e:
            raise TypeError(
                f"values do not fit the {self._dtype_name} AgentColumn "
                f"{self.name!r} without changing; declare the column with the "
                "dtype of these values, or convert the values"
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
            something else or with another dtype, since the table of the base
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
    # a built-in class such as object takes no attributes; it has no columns
    with contextlib.suppress(TypeError):
        type.__setattr__(agent_class, "_mesa_declared_columns", columns)
    return columns


def _check_rows(agent_class: type, declared: dict[str, AgentColumn]) -> None:
    """Raise if the agents of a class that declares columns would get no rows."""
    if declared and not getattr(agent_class, "_mesa_has_columns", False):
        raise TypeError(
            f"{agent_class.__name__} declares AgentColumn attributes, but "
            "Agent.__init_subclass__ did not run for it; a base class that "
            "defines __init_subclass__ has to call super().__init_subclass__()"
        )


def _read_columns(agents: list[Agent], fields: Iterable[str]) -> dict[str, np.ndarray]:
    """Return the values of the agents for each field that is in a column.

    They come straight from the arrays, which is much faster than asking the
    agents one by one. A field is left out if an agent has no column for it, or
    if the classes of the agents have it in columns of different dtypes.
    """
    try:
        tables, rows = zip(*map(operator.attrgetter(_ROW), agents))
    except (AttributeError, ValueError):  # an agent without columns, or no agents
        return {}
    rows = np.fromiter(rows, np.intp, len(rows))
    parts = [(tables[0], slice(None), rows)]
    if not all(map(operator.is_, tables, repeat(tables[0]))):
        # Each class has its own arrays
        table_ids = np.fromiter(map(id, tables), np.int64, len(tables))
        parts = []
        for table in {id(table): table for table in tables}.values():
            mine = np.flatnonzero(table_ids == id(table))
            parts.append((table, mine, rows[mine]))
    columns = {}
    for name in fields:
        dtypes = {t[name].dtype if name in t else None for t, _, _ in parts}
        if len(dtypes) > 1 or None in dtypes:
            continue
        columns[name] = np.empty(len(agents), dtypes.pop())
        for table, mine, mine_rows in parts:
            columns[name][mine] = table[name][mine_rows]
    return columns


class _ClassTable:
    """The rows of the agents of one exact class in one model.

    This is the storage behind an ``AgentTable``. Rows are kept contiguous from
    0 to ``len(rows) - 1``: a removed agent's row is filled with the last row.

    Args:
        agent_class: the exact class of the agents
        capacity: number of rows to allocate up front
    """

    _GROWTH_FACTOR = 2.0
    _MIN_GROWTH = 100

    def __init__(self, agent_class: type[Agent], capacity: int = 100):
        """Initialize without rows."""
        self.agent_class = agent_class
        self.declarations = declared_columns(agent_class)
        capacity = max(capacity, 1)
        self.columns: dict[str, np.ndarray] = {
            name: np.empty(capacity, dtype=column.dtype)
            for name, column in self.declarations.items()
        }
        self.unique_ids = np.zeros(capacity, dtype=np.int64)
        self.agents: list[Agent] = []
        # goes up whenever an agent gets or loses a row, so AgentTable.update
        # can tell that the rows are still the ones it read
        self.version = 0

    def __len__(self) -> int:
        """Return the number of agents."""
        return len(self.agents)

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"_ClassTable({self.agent_class.__name__}, rows={len(self)}, "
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
                and the rows are then left as they were.
        """
        index = len(self.agents)
        if index >= self.capacity:
            self._grow()
        state = agent.__dict__
        # check every value first, so a bad one leaves agent and rows unchanged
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
        self.version += 1

    def remove(self, agent: Agent) -> None:
        """Remove the agent's row; the agent keeps its values as plain attributes.

        Raises:
            ValueError: if the agent has no row here
        """
        state = agent.__dict__
        row = state.get(_ROW)
        if row is None or row[0] is not self.columns:
            raise ValueError(f"{agent!r} has no row in {self!r}")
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
        self.version += 1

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


class AgentTable[A: Agent]:
    """The columns of the agents of one class, and of its subclasses, in a model.

    A model has a table for every agent class that declares columns::

        table = model.agent_tables[MoneyAgent]

    ``table["wealth"]`` is a copy of the wealth of all agents as a NumPy
    array, one entry per agent in the order of :attr:`unique_ids`. That is not
    the order of ``model.agents``: the agents of each class are together, and
    a removed agent's place is taken by the last one of its class. Changing
    the array does not change the agents. To change them, pass a function to
    :meth:`update`::

        table.update(lambda t: {"wealth": t["wealth"] + 1})

    and write values that were calculated elsewhere with :meth:`set`, which
    takes the ``unique_id`` each value belongs to.

    The columns are those declared on the class of the table. The table of a
    subclass holds only the agents of that subclass, with the columns the
    subclass adds.
    """

    # without this Python would try table[0], table[1], ... for `in` and `for`
    __iter__ = None

    def __init__(self, tables: AgentTables, agent_type: type[A]):
        """Initialize the table. Use ``model.agent_tables[agent_type]`` instead."""
        self._tables = tables
        self.agent_type = agent_type
        self._declared = declared_columns(agent_type)
        # the rows of the class and its subclasses, and the number of classes
        # the model had rows for when they were looked up
        self._matched: list[_ClassTable] = []
        self._classes_seen = 0

    @property
    def fields(self) -> list[str]:
        """The names of the columns."""
        return list(self._declared)

    def __len__(self) -> int:
        """Return the number of agents."""
        return sum(map(len, self._parts()))

    def __repr__(self) -> str:
        """Return a string representation."""
        return (
            f"AgentTable({self.agent_type.__name__}, agents={len(self)}, "
            f"columns={self.fields})"
        )

    def _matching(self) -> list[_ClassTable]:
        """Return the rows of the class and of each of its subclasses."""
        by_class = self._tables._by_class
        # classes are only ever added, so their number tells if one is new
        if len(by_class) != self._classes_seen:
            self._matched = [
                part
                for agent_class, part in by_class.items()
                if issubclass(agent_class, self.agent_type)
            ]
            self._classes_seen = len(by_class)
        return self._matched

    def _parts(self) -> list[_ClassTable]:
        """Return the rows of the class and of each subclass that has agents."""
        return [part for part in self._matching() if part.agents]

    def _stamp(self) -> list[int]:
        """Return a value that changes when an agent gets or loses a row."""
        return [part.version for part in self._matching()]

    def _declaration(self, field: str) -> AgentColumn:
        try:
            return self._declared[field]
        except (KeyError, TypeError):
            raise KeyError(
                f"{field!r} is not a column of {self.agent_type.__name__}; its "
                f"columns are {', '.join(map(repr, self._declared))}"
            ) from None

    def _view(self, field: str, parts: list[_ClassTable]) -> np.ndarray:
        """Return the values of a column; the live array if there is one class."""
        if len(parts) == 1:
            return parts[0].view(field)
        if not parts:
            return np.empty(0, dtype=self._declared[field].dtype)
        return np.concatenate([part.view(field) for part in parts])

    @staticmethod
    def _ids(parts: list[_ClassTable]) -> np.ndarray:
        """Return the unique ids; the live array if there is one class."""
        if len(parts) == 1:
            return parts[0].unique_ids[: len(parts[0])]
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([part.unique_ids[: len(part)] for part in parts])

    def _snapshot_columns(self, fields: Iterable[str]) -> dict[str, np.ndarray]:
        """Return the ids and columns for a state, without copying if possible."""
        parts = self._parts()
        columns = {"unique_id": self._ids(parts)}
        for field in fields:
            columns[field] = self._view(field, parts)
        return columns

    def __getitem__(self, field: str) -> np.ndarray:
        """Return the values of one column as a new array, one entry per agent.

        The array is a copy in the column's dtype, in the order of
        :attr:`unique_ids`.

        Raises:
            KeyError: if the class of the table has no such column
        """
        self._declaration(field)
        parts = self._parts()
        values = self._view(field, parts)
        # values of several classes are already a new array
        return values.copy() if len(parts) == 1 else values

    @property
    def unique_ids(self) -> np.ndarray:
        """The unique ids of the agents, in the order of the columns' entries.

        The array is a new one on every access.
        """
        parts = self._parts()
        ids = self._ids(parts)
        return ids.copy() if len(parts) == 1 else ids

    @property
    def agents(self) -> list[A]:
        """The agents, in the order of the columns' entries, as a new list."""
        return [agent for part in self._parts() for agent in part.agents]

    def _checked(self, field: str, values: Any, count: int) -> np.ndarray:
        """Return values for ``count`` agents in the dtype of a column, or raise."""
        array = self._declaration(field)._checked_array(values)
        if array.ndim and array.shape != (count,):
            raise ValueError(
                f"{field!r} of {self.agent_type.__name__} takes one value or "
                f"{count} values, one per agent; got an array of shape {array.shape}"
            )
        return array

    def update(self, function: Callable[[AgentTable[A]], Mapping[str, Any]]) -> None:
        """Change columns with a function of the table.

        The function is called with the table and returns the new values by
        column name: one value per agent, in the order it read them, or a
        single value for every agent. It can read any column and return one or
        more::

            table.update(lambda t: {"wealth": t["wealth"] + t["income"]})

        Reading and writing in one call keeps values and agents together: the
        agents can't change in between.

        The values follow the rules of the columns: an int column takes
        integers within its range and floats with an integral value, a bool
        column only booleans, a string column strings up to its width.

        Raises:
            RuntimeError: if the function created or removed agents of the table
            TypeError: if the function does not return a mapping, or if a
                value can't be stored in its column
            KeyError: if the class of the table has no column of a name returned
            ValueError: if the number of values is not the number of agents

        Nothing is written when an error is raised.
        """
        before = self._stamp()
        new = function(self)
        self._check_unchanged(before)
        if not isinstance(new, Mapping):
            raise TypeError(
                "the function passed to update() has to return the new values "
                "by column name, for example {'wealth': t['wealth'] + 1}; got "
                f"{type(new).__name__}"
            )
        parts = self._parts()
        count = sum(map(len, parts))
        # check every column before writing any
        checked = {
            field: self._checked(field, values, count) for field, values in new.items()
        }
        # values that are only worked out when they are read may have done it
        self._check_unchanged(before)
        for field, array in checked.items():
            start = 0
            for part in parts:
                stop = start + len(part)
                part.view(field)[:] = array[start:stop] if array.ndim else array
                start = stop

    def _check_unchanged(self, before: list[int]) -> None:
        """Raise if an agent got or lost a row since the stamp was taken."""
        if self._stamp() != before:
            raise RuntimeError(
                f"the function passed to update() created or removed agents of "
                f"{self.agent_type.__name__}, so its values no longer belong to "
                "the agents; nothing was written"
            )

    def set(self, field: str, values: Any, *, unique_ids: Any) -> None:
        """Write values of one column for the agents with the given unique ids.

        Use this for values that were calculated outside :meth:`update`. Every
        value goes to the agent whose ``unique_id`` is at the same position in
        ``unique_ids``, wherever its row is by now. Agents that are not named
        keep their value.

        Args:
            field: the column to write
            values: one value per unique id, or a single value for all of them
            unique_ids: the ``unique_id`` of the agent each value belongs to,
                for example the :attr:`unique_ids` read together with the values

        Raises:
            KeyError: if the class of the table has no such column, or if the
                table has no agent with one of the unique ids, for example
                because it was removed
            ValueError: if the number of values is not the number of unique
                ids, or if a unique id is given twice
            TypeError: if a value can't be stored in the column, or if the
                unique ids are not integers

        Nothing is written when an error is raised.
        """
        ids = np.asarray(unique_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise TypeError(
                "unique_ids has to be a list or 1-D array of integers, one "
                f"unique_id per value; got {_dtype_name(ids.dtype)} values of "
                f"shape {ids.shape}"
            )
        if ids.dtype.kind == "u" and ids.size and int(ids.max()) > _INT64_MAX:
            raise self._no_agent(ids[ids > _INT64_MAX])
        ids = ids.astype(np.int64, copy=False)
        array = self._checked(field, values, len(ids))
        parts = self._parts()
        mine = self._ids(parts)
        if len(ids) == len(mine) and np.array_equal(ids, mine):
            # the rows are where they were when the ids were read
            rows = None
        else:
            rows = self._rows_of(ids, mine)
        start = 0
        for part in parts:
            stop = start + len(part)
            if rows is None:
                part.view(field)[:] = array[start:stop] if array.ndim else array
            else:
                here = (rows >= start) & (rows < stop)
                part.view(field)[rows[here] - start] = (
                    array[here] if array.ndim else array
                )
            start = stop

    def _rows_of(self, ids: np.ndarray, mine: np.ndarray) -> np.ndarray:
        """Return the position in the table of each unique id.

        Raises:
            KeyError: if the table has no agent with one of the unique ids
            ValueError: if a unique id is given twice
        """
        if len(mine):
            order = np.argsort(mine)
            found = np.searchsorted(mine, ids, sorter=order)
            found[found == len(mine)] = 0
            rows = order[found]
            missing = ids[mine[rows] != ids]
        else:
            rows = np.empty(0, dtype=np.intp)
            missing = ids
        if len(missing):
            raise self._no_agent(missing)
        if len(rows) and np.bincount(rows).max() > 1:
            raise ValueError(
                "unique_ids names an agent more than once; nothing was written"
            )
        return rows

    def _no_agent(self, missing: np.ndarray) -> KeyError:
        """Return the error for unique ids the table has no agent for."""
        shown = ", ".join(map(str, missing[:5].tolist()))
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        return KeyError(
            f"{self.agent_type.__name__} has no agent with unique_id "
            f"{shown}{more}; nothing was written"
        )


class AgentTables:
    """The agent tables of a model, by agent class: ``model.agent_tables``.

    ``model.agent_tables[MoneyAgent]`` is the :class:`AgentTable` of the
    agents of ``MoneyAgent`` and of its subclasses. The class has to declare
    ``AgentColumn`` attributes; it needs no agents yet.
    """

    # without this Python would try tables[0], tables[1], ... for `in` and `for`
    __iter__ = None

    def __init__(self):
        """Initialize without agents."""
        # the rows of each exact class, made when its first agent is
        self._by_class: dict[type, _ClassTable] = {}
        self._tables: dict[type, AgentTable] = {}

    def __getitem__[A: Agent](self, agent_class: type[A]) -> AgentTable[A]:
        """Return the table of an agent class and its subclasses.

        Raises:
            KeyError: if ``agent_class`` is not a class that declares
                ``AgentColumn`` attributes
            TypeError: if the columns of the class are declared wrongly, see
                :func:`declared_columns`
        """
        try:
            return self._tables[agent_class]
        except (KeyError, TypeError):
            pass
        if not isinstance(agent_class, type):
            raise KeyError(
                f"{agent_class!r} is not an agent class; the tables of a model "
                "are looked up by class, for example model.agent_tables[MoneyAgent]"
            )
        declared = declared_columns(agent_class)
        if not declared:
            raise KeyError(
                f"{agent_class.__name__} declares no AgentColumn attributes, for "
                "example `wealth = AgentColumn(float)` in the class body"
            )
        _check_rows(agent_class, declared)
        table = self._tables[agent_class] = AgentTable(self, agent_class)
        return table

    def __repr__(self) -> str:
        """Return a string representation."""
        classes = ", ".join(
            f"{agent_class.__name__}: {len(part)}"
            for agent_class, part in self._by_class.items()
        )
        return f"AgentTables({classes})"

    def _add(self, agent: Agent) -> None:
        """Give a new agent a row with the agents of its class.

        Raises:
            TypeError: if a value the agent already has cannot be stored
        """
        agent_class = type(agent)
        part = self._by_class.get(agent_class)
        if part is None:
            # kept only if the agent gets its row
            part = _ClassTable(agent_class)
            part.add(agent)
            self._by_class[agent_class] = part
        else:
            part.add(agent)

    def _remove(self, agent: Agent) -> None:
        """Take an agent's row away; the agent keeps its values."""
        part = self._by_class.get(type(agent))
        if part is not None and _ROW in agent.__dict__:
            part.remove(agent)
