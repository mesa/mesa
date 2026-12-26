"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection.recording_policy import (
    TIME_TOLERANCE,
    find_first_index,
    find_grid_time,
)
from mesa.experimental.data_collection.snapshot import (
    TIME_FIELD,
    ColumnTypeError,
    Snapshot,
    is_plain_value,
    to_arrow_array,
    to_arrow_schema,
    to_arrow_type,
)
from mesa.experimental.scenarios.store import ID_COLUMNS
from mesa.time.events import Schedule, check_interval

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = [
    "AgentState",
    "BaseState",
    "ModelState",
    "NumpyAgentState",
    "State",
    "StateRegistry",
    "TableState",
]

SchemaLike = pa.Schema | Mapping[str, Any]


@runtime_checkable
class State(Protocol):
    """Protocol for all data collection classes.

    All states raise RuntimeError if accessed after being closed.
    """

    name: str

    @property
    def schema(self) -> pa.Schema:
        """The types of the columns of a snapshot, without ``time``.

        A recorder uses it to build an empty table before the first snapshot.
        """
        ...

    def take_snapshot(self, time: float) -> Snapshot:
        """Return a snapshot of the state at the given time."""
        ...

    def close(self):
        """Close the state."""
        ...


def _as_list(fields: str | list[str] | None) -> list[str]:
    """Return the fields as a list, and raise if there are none."""
    fields = [fields] if isinstance(fields, str) else list(fields or [])
    if not fields:
        raise ValueError("please pass one or more fields to collect")
    return fields


class BaseState(abc.ABC):
    """Abstract base class for states.

    A state gives a snapshot of its data with :meth:`take_snapshot`. The
    snapshot is a :class:`pyarrow.RecordBatch` whose first column is ``time``.
    Subclasses only build their own columns, in :meth:`_collect_columns`.

    Args:
        name: the name of the state
        fields: the fields to collect
        schema: the types of the fields, as a mapping from field name to type or
            as a :class:`pyarrow.Schema`. A type is ``int``, ``float``, ``bool``,
            ``str``, an Enum class (an IntEnum gives an int column, any other
            Enum a string column), a NumPy dtype, or an Arrow type. Fields left
            out get their type from the first snapshot in which they have a
            value.

    The first snapshot fixes the type of every field the schema leaves out,
    also when it is taken only to look at the data. A later value that doesn't
    fit that type raises a ``TypeError``. An int fits a float column but not
    the other way around, so a field that starts at ``0`` and later holds
    ``0.5`` fails. Give such a field a type in the schema, for example
    ``schema={"wealth": float}``, or start it at ``0.0``.

    Attributes:
        reserved_names: column names a field can't have. ``time`` is the time
            of the snapshot, and the identity columns of a run are added when
            the outputs of an experiment are stored.

    Raises:
        ValueError: if a field has a reserved name, or the schema doesn't match
            the fields

    """

    reserved_names: ClassVar[frozenset[str]] = frozenset({TIME_FIELD.name, *ID_COLUMNS})
    _key_columns: ClassVar[dict[str, pa.DataType]] = {}

    def __init__(
        self,
        name: str,
        *,
        fields: str | list[str] | None = None,
        schema: SchemaLike | None = None,
    ):
        """Initialize a base state."""
        self.name = name
        fields = _as_list(fields)
        reserved = [field for field in fields if field in self.reserved_names]
        if reserved:
            raise ValueError(
                f"State '{name}' can't have fields named {reserved}; these names "
                f"are reserved: {sorted(self.reserved_names)}"
            )
        if len(set(fields)) != len(fields):
            raise ValueError(f"State '{name}' has fields with the same name")
        self._attributes = fields
        # Where the type of each typed column came from, for error messages
        self._type_origins: dict[str, str] = {}
        self._set_schema(
            to_arrow_schema(
                [*self._key_columns, *fields], schema, fixed=self._key_columns
            ),
            "the schema of the state",
        )
        self._closed = False

    @property
    def schema(self) -> pa.Schema:
        """The types of the columns, without ``time``.

        A column whose values have all been missing so far has the null type.
        """
        return self._schema

    @property
    def columns(self) -> list[str]:
        """The names of the columns of a snapshot, without ``time``."""
        return self._schema.names

    def take_snapshot(self, time: float) -> Snapshot:
        """Return a snapshot of the state at the given time.

        Args:
            time: the time of the snapshot

        Raises:
            RuntimeError: if the state has been closed
            TypeError: if a value doesn't fit the type of its column

        """
        self._check_closed()
        return self._build_snapshot(time, self._collect_columns())

    @abc.abstractmethod
    def _collect_columns(self) -> dict[str, Any]:
        """Return the values of each column, keyed by column name.

        The values of a column are a sequence, a one-dimensional NumPy array,
        or an Arrow array. Each state collects them in the way that is
        fastest for its data.
        """

    def _build_snapshot(self, time: float, columns: dict[str, Any]) -> Snapshot:
        """Turn the collected columns into a snapshot, checking them against the schema.

        The schema only changes once all columns fit, so a rejected snapshot
        leaves it as it was.
        """
        arrays, schema = self._convert_columns(columns, f"at time {time}")
        snapshot_schema = (
            self._snapshot_schema if schema is None else schema.insert(0, TIME_FIELD)
        )
        times = pa.array(np.full(len(arrays[0]), time, dtype=np.float64))
        try:
            snapshot = pa.RecordBatch.from_arrays(
                [times, *arrays], schema=snapshot_schema
            )
        except ValueError as error:  # pa.ArrowInvalid is a ValueError as well
            raise ValueError(
                f"State '{self.name}' collected columns of unequal length"
            ) from error
        if schema is not None:
            self._set_schema(schema, f"the snapshot at time {time}")
        return snapshot

    def _convert_columns(
        self, columns: dict[str, Any], when: str
    ) -> tuple[list[pa.Array], pa.Schema | None]:
        """Convert the columns to Arrow arrays of the types in the schema.

        Args:
            columns: the values of each column, keyed by column name
            when: where the values come from, for the error message

        Returns:
            the arrays, and the new schema if a column got its first type, or
            None if the schema stays the same

        Raises:
            ValueError: if the columns are not exactly the state's columns
            TypeError: if values don't fit the type of their column
        """
        if columns.keys() != self._column_names:
            raise ValueError(
                f"State '{self.name}' collected the columns "
                f"{sorted(columns)}, but its columns are {sorted(self._column_names)}"
            )
        arrays = []
        changed = False
        for name, arrow_type in self._fields:
            try:
                array = to_arrow_array(columns[name], arrow_type)
            except ColumnTypeError as error:
                raise TypeError(
                    f"Can't store column '{name}' of State '{self.name}' {when}: "
                    f"{error}. {self._explain_type(name, error)}"
                ) from None
            except TypeError as error:
                raise TypeError(
                    f"Can't store column '{name}' of State '{self.name}' {when}: "
                    f"{error}"
                ) from None
            changed = changed or array.type != arrow_type
            arrays.append(array)
        if not changed:
            return arrays, None
        names = [name for name, _ in self._fields]
        return arrays, pa.schema(
            [pa.field(name, array.type) for name, array in zip(names, arrays)]
        )

    def _explain_type(self, name: str, error: ColumnTypeError) -> str:
        """Say where the type of a column came from, and how to allow other values."""
        origin = self._type_origins.get(name)
        fractions = pa.types.is_integer(error.target) and pa.types.is_floating(
            error.source
        )
        if name in self._key_columns:
            return "This column always has this type."
        missing = ""
        if pa.types.is_floating(error.source):
            missing = " NaN is a float as well, so use None for a missing value."
        if origin == "the schema of the state":
            explanation = "Its type was given in the schema of the state."
            if fractions:
                explanation += (
                    " If it should hold fractions, give it the type float instead."
                )
            return explanation + missing
        explanation = (
            f"The schema of the state doesn't give it a type, so its type was "
            f"fixed by its first value, in {origin}."
        )
        if fractions:
            explanation += (
                f" If it should hold fractions, give it a type in the schema, such as "
                f"schema={{'{name}': float}}, or start it at 0.0 instead of 0."
            )
        else:
            explanation += (
                " A column holds values of one type, so either keep its values of "
                "that type or give it a type in the schema of the state."
            )
        return explanation + missing

    def _set_schema(self, schema: pa.Schema, origin: str) -> None:
        """Set the schema, and the schema of snapshots that follows from it.

        Args:
            schema: the new schema
            origin: what fixed the type of columns that get their first type,
                for error messages
        """
        old = getattr(self, "_schema", None)
        for field in schema:
            had_type = old is not None and not pa.types.is_null(
                old.field(field.name).type
            )
            if not had_type and not pa.types.is_null(field.type):
                self._type_origins[field.name] = origin
        self._schema = schema
        self._snapshot_schema = schema.insert(0, TIME_FIELD)
        self._fields = list(zip(schema.names, schema.types))
        self._column_names = frozenset(schema.names)

    def _check_closed(self):
        """Check to see if the state has been closed."""
        if self._closed:
            raise RuntimeError(f"State '{self.name}' has been closed")

    def close(self):
        """Cleanup and close the state."""
        self._closed = True


class _AttributeState(BaseState):
    """A state that reads its fields as attributes of objects."""

    def __init__(self, name, *, fields=None, schema=None):
        super().__init__(name, fields=fields, schema=schema)
        self._collector = operator.attrgetter(*self.columns)

    def close(self):
        """Close the state."""
        super().close()
        self._collector = None


class AgentState[A: Agent](_AttributeState):
    """State for agents data.

    A snapshot has one row per agent, with ``unique_id`` as its first column
    after ``time``.

    Args:
        name: the name of the state
        agents: the agents to collect data from
        fields: fields to collect
        schema: the types of the fields, see :class:`BaseState`
    """

    reserved_names = BaseState.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    def __init__(
        self,
        name: str,
        agents: AbstractAgentSet[A],
        *,
        fields: str | list[str] | None = None,
        schema: SchemaLike | None = None,
    ):
        """Init. of AgentState."""
        super().__init__(name, fields=fields, schema=schema)
        self.agents = agents

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the current values as one dict per agent."""
        self._check_closed()
        columns = self.columns
        return [dict(zip(columns, self._collector(agent))) for agent in self.agents]

    def _collect_columns(self) -> dict[str, Any]:
        rows = [self._collector(agent) for agent in self.agents]
        if not rows:
            return dict.fromkeys(self.columns, ())
        return dict(zip(self.columns, zip(*rows)))

    def close(self):
        """Close the state."""
        super().close()
        self.agents = None


class ModelState[M: Model](_AttributeState):
    """State for model data.

    A snapshot has a single row.

    Args:
        name: the name of the state
        model: the model to collect data from
        fields: the fields to collect.
        schema: the types of the fields, see :class:`BaseState`

    """

    def __init__(
        self,
        name,
        model: M,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ):
        """Init of ModelState."""
        super().__init__(name, fields=fields, schema=schema)
        self.model = model

    @property
    def data(self) -> dict[str, Any]:
        """Return the data of the state."""
        self._check_closed()
        values = self._collector(self.model)
        if len(self._attributes) == 1:
            return {self._attributes[0]: values}
        else:
            return dict(zip(self._attributes, values))

    def _collect_columns(self) -> dict[str, Any]:
        return {name: (value,) for name, value in self.data.items()}

    def close(self):
        """Close the state."""
        super().close()
        self.model = None


class TableState(BaseState):
    """A state that consists of rows, which the model adds and removes itself.

    A snapshot copies the rows that are in the table at that moment, and its
    ``time`` column is the time of the snapshot, not of the rows. A table that
    needs its own times uses a field such as ``event_time``.

    Rows stay in the table until they are removed. That can be done by hand with
    :meth:`remove_rows` and :meth:`clear`, or with a ``clear_schedule``. A table
    with a schedule is cleared just before model time moves past a time of the
    schedule. Recorders have copied the table by then, and nothing has happened
    yet at the new time.

    To record every row once, as for trades or deaths, clear the table at the same
    times as it is recorded. So use the same interval, and also the same start. If
    it is recorded more often, rows are recorded again. If it is recorded less
    often, or at other times, rows are cleared before they are recorded.

    The times of the schedule are found in the same way as the recording times of
    a :class:`RecordingPolicy`. ``Schedule(interval=7, start=30)`` clears the table
    at 30, 37, 44 and so on. Without a ``start`` the times begin at 0, and not one
    interval from now as for a recurring event. If the interval is a function, it
    is called with the model each time the table is cleared.

    A table that is cleared by hand should be recorded by hand as well, with
    ``interval=None``. A policy with an interval can record the same time again
    after the table was cleared, and then replaces the rows by an empty table.

    The type of each field is fixed by the schema, or else by the first row in
    which the field has a value. A row that doesn't fit raises when it is added.

    Args:
        name: the name of the state
        fields: string or list of strings specifying the columns
        clear_schedule: the :class:`~mesa.time.Schedule` for clearing the table, or
            None to keep the rows until the model removes them. It has no default,
            because either choice gives wrong data for some tables.
        schema: the types of the fields, see :class:`BaseState`

    Examples:
        Record every death once::

            deaths = model.states.track_table(
                "deaths", ["agent_id", "cause"], clear_schedule=Schedule(interval=1)
            )
            recorder.record(deaths)

        Start later, for example after a warm-up. Clearing and recording need the
        same start::

            arrivals = model.states.track_table(
                "arrivals", "nr", clear_schedule=Schedule(interval=7, start=30)
            )
            recorder.record(arrivals, interval=7, start_time=30)

        Also record the rows since the last recording when the run stops::

            class MyModel(Model):
                def __init__(self):
                    super().__init__()
                    self.recorder = Recorder(self)
                    self.observe("model", ModelSignals.RUN_ENDED, self.record_end)

                def record_end(self, signal):
                    self.recorder.record_now()

    """

    def __init__(
        self,
        name,
        fields: str | list[str] | None = None,
        *,
        clear_schedule: Schedule | None,
        schema: SchemaLike | None = None,
    ):
        """Init."""
        if clear_schedule is not None and not isinstance(clear_schedule, Schedule):
            raise TypeError(
                f"clear_schedule must be a Schedule or None, got {clear_schedule!r}"
            )
        super().__init__(name, fields=fields, schema=schema)
        self.fields = self._attributes
        self.rows = []
        self.clear_schedule = clear_schedule
        # The first time of the schedule that model time has not moved past, or
        # None if there is none. Its index counts the times of the schedule.
        self._next_clear_time: float | None = None
        self._next_clear_index = 0

    def add_row(self, row: dict[str, Any]):
        """Add a row to the table.

        Args:
            row: the row to add

        Raises:
            RuntimeError: if the state has been closed
            ValueError: if the row is empty
            ValueError: if the row is missing required fields
            ValueError: if the row contains unexpected fields
            TypeError: if a value doesn't fit the type of its field

        """
        self._check_closed()

        row_keys = set(row)
        fields_set = set(self.fields)

        # Value error if the row provided by the user is empty
        if not row:
            raise ValueError("row is empty")

        # If the row user passed miss the value for required field
        missing = fields_set - row_keys
        if missing:
            raise ValueError("row is missing fields")

        # If the row user passed includes  the unexpected fields
        unexpected = row_keys - fields_set
        if unexpected:
            raise ValueError(f"Row contains unexpected fields: {unexpected}")

        row_to_add = {k: row[k] for k in self.fields}
        # Checking the row also fixes the type of fields that get their first value.
        if not all(is_plain_value(row[name], type_) for name, type_ in self._fields):
            _, schema = self._convert_columns(
                {k: (v,) for k, v in row_to_add.items()}, "in the added row"
            )
            if schema is not None:
                self._set_schema(schema, "an added row")
        self.rows.append(row_to_add)

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the data of the state.

        This is the live list of rows, not a copy.
        """
        self._check_closed()
        return self.rows

    def remove_rows(self, condition: Callable[[dict[str, Any]], bool]) -> None:
        """Remove the rows for which the condition is true.

        Args:
            condition: a function that gets a row and returns whether to remove it

        Raises:
            RuntimeError: if the state has been closed

        """
        self._check_closed()
        self.rows[:] = [row for row in self.rows if not condition(row)]

    def clear(self) -> None:
        """Remove all rows.

        Raises:
            RuntimeError: if the state has been closed

        """
        self._check_closed()
        self.rows.clear()

    def take_snapshot(self, time: float) -> Snapshot:
        """Return a snapshot of the rows in the table at the given time.

        Args:
            time: the time of the snapshot. If the table will be cleared before
                this time, the snapshot is empty. A recorder uses this when several
                recording times come before the next event.

        Raises:
            RuntimeError: if the state has been closed

        """
        if self._is_cleared_before(time):
            self._check_closed()
            return self._build_snapshot(time, dict.fromkeys(self.fields, ()))
        return super().take_snapshot(time)

    def _collect_columns(self) -> dict[str, Any]:
        return {field: [row[field] for row in self.rows] for field in self.fields}

    def _is_cleared_before(self, time: float) -> bool:
        """Return whether a time of the schedule comes before the given time."""
        next_time = self._next_clear_time
        return next_time is not None and next_time < time - TIME_TOLERANCE

    def _start_schedule(self, model: Model) -> None:
        """Find the first time to clear the table, from the current time on."""
        schedule = self.clear_schedule
        if callable(schedule.interval):
            # There are no fixed times, so a table made later starts from there
            start = 0 if schedule.start is None else schedule.start
            self._next_clear_time = max(start, model.time)
        self._next_clear_index, self._next_clear_time = self._find_next_clear(
            model, model.time
        )

    def _find_next_clear(self, model: Model, time: float) -> tuple[int, float | None]:
        """Return the index and time of the first clearing time from ``time`` on.

        The time is None if the schedule has ended by then. This doesn't change the
        table, because an interval that is a function can raise.
        """
        schedule = self.clear_schedule
        if not callable(schedule.interval):
            start = 0 if schedule.start is None else schedule.start
            index = find_first_index(time, start, schedule.interval)
            next_time = find_grid_time(index, start, schedule.interval)
            return index, None if self._has_ended(index, next_time) else next_time

        index, next_time = self._next_clear_index, self._next_clear_time
        while next_time < time - TIME_TOLERANCE:
            index += 1
            if self._has_ended(index, next_time):  # no need to call the function
                return index, None
            interval = check_interval(schedule.interval(model))
            next_time = find_grid_time(1, next_time, interval)
        return index, None if self._has_ended(index, next_time) else next_time

    def _has_ended(self, index: int, time: float) -> bool:
        """Return whether the schedule ended before the time with this index."""
        schedule = self.clear_schedule
        return (schedule.count is not None and index >= schedule.count) or (
            schedule.end is not None and time > schedule.end + TIME_TOLERANCE
        )

    def close(self):
        """Close the state."""
        super().close()
        self.rows = None


def _attribute_key(attribute_name: str) -> str:
    """Return the key under which an agent stores the state for an attribute."""
    return f"_mesa_numpy_{attribute_name}"


class NumpyAgentState[A: Agent](BaseState):
    """A NumPy array state for storing agent data.

    Uses swap-with-last removal to keep data contiguous, allowing views. The
    types of the columns follow from ``dtype``.

    """

    reserved_names = BaseState.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    _GROWTH_FACTOR = 2.0
    _MIN_GROWTH = 100

    # (agent class, attribute) -> number of open states relying on the accessor
    # installed on that class, so closing one model's state does not strip the
    # accessor from agents of other models that are still running.
    _accessor_users: ClassVar[Counter] = Counter()

    def __init__(
        self,
        name: str,
        agent_type: type[A],
        fields: str | list[str] | None = None,
        n: int = 100,
        dtype: np.dtype | type = np.float64,
    ):
        """Initialize the state.

        Args:
            name: Name of the state
            agent_type: The agent class to install properties on
            fields: attribute names to track
            n: Initial capacity
            dtype: NumPy dtype for the array

        Raises:
            ValueError: if no attributes are specified, or one has a reserved name
            TypeError: if values of ``dtype`` can't be stored in a snapshot

        """
        fields = _as_list(fields)
        column_type = to_arrow_type(dtype)
        super().__init__(name, fields=fields, schema=dict.fromkeys(fields, column_type))
        self.dtype = dtype
        self._index_in_table = f"_index_datatable_{name}"

        # Core data storage - always contiguous from 0 to _n_active-1
        self._agent_data: np.ndarray = np.empty((n, len(self._attributes)), dtype=dtype)
        self._agent_ids: np.ndarray = np.zeros(n, dtype=int)
        self._n_active = 0

        # Mappings - index is always position in _agent_data
        self._index_to_agent: dict[int, A] = {}
        self._agent_to_index: dict[A, int] = {}
        self._attribute_to_index: dict[str, int] = {
            attr: i for i, attr in enumerate(fields)
        }
        # Each agent stores, per tracked attribute, the state that owns its row
        # and the attribute's column. The accessors on the (shared) agent class
        # resolve storage through it, so several models, a deepcopy, or states
        # with different names never read each other's arrays.
        self._agent_entries = [
            (_attribute_key(attr), (self, j))
            for attr, j in self._attribute_to_index.items()
        ]

        # Install properties on the agent class
        self.agent_type = agent_type
        self._install_properties()

    def _make_getter_setter(self, attribute_name: str):
        """Generate getter and setter for the specified attribute."""
        key = _attribute_key(attribute_name)

        # An agent of this class that is not in a state, such as one in a
        # model that does not track the class, keeps the value as a plain
        # attribute.
        def getter(agent: A):
            attributes = agent.__dict__
            try:
                state, j = attributes[key]
            except KeyError:
                try:
                    return attributes[attribute_name]
                except KeyError:
                    raise AttributeError(
                        f"{type(agent).__name__!r} object has no attribute "
                        f"{attribute_name!r}"
                    ) from None
            return state._agent_data[attributes[state._index_in_table], j]

        def setter(agent: A, value):
            attributes = agent.__dict__
            try:
                state, j = attributes[key]
            except KeyError:
                attributes[attribute_name] = value
                return
            state._agent_data[attributes[state._index_in_table], j] = value

        return getter, setter

    def _install_properties(self) -> None:
        """Install properties on the agent class for all attributes."""
        for attr in self._attributes:
            setattr(self.agent_type, attr, property(*self._make_getter_setter(attr)))
            NumpyAgentState._accessor_users[(self.agent_type, attr)] += 1

    def _expand_storage(self) -> None:
        """Expand the internal array when out of space."""
        current_size = self._agent_data.shape[0]
        growth = max(int(current_size * (self._GROWTH_FACTOR - 1)), self._MIN_GROWTH)
        new_size = current_size + growth

        new_data = np.empty((new_size, len(self._attributes)), dtype=self.dtype)
        new_data[:current_size] = self._agent_data
        self._agent_data = new_data

        new_ids = np.zeros(new_size, dtype=int)
        new_ids[:current_size] = self._agent_ids
        self._agent_ids = new_ids

    def add_agent(self, agent: A) -> int:
        """Add an agent to the state.

        Args:
            agent: The agent to add

        Returns:
            The index assigned to the agent

        Raises:
            RuntimeError if the state has been closed.

        """
        self._check_closed()
        index = self._n_active

        # Expand if necessary
        if index >= self._agent_data.shape[0]:
            self._expand_storage()

        # Store index and owning state on agent
        attributes = agent.__dict__
        attributes[self._index_in_table] = index
        for key, entry in self._agent_entries:
            attributes[key] = entry

        # A value set before the agent joined (for example before
        # super().__init__()) is kept as a plain attribute; move it into the array.
        for attr, j in self._attribute_to_index.items():
            if attr in attributes:
                self._agent_data[index, j] = attributes.pop(attr)

        # Update mappings

        self._agent_ids[index] = agent.unique_id
        self._agent_to_index[agent] = index
        self._index_to_agent[index] = agent
        self._n_active += 1

        return index

    def remove_agent(self, agent: A) -> None:
        """Remove an agent from the state using swap-with-last.

        Args:
            agent: The agent to remove

        Raises:
            ValueError if the agent is not in the state

        """
        self._check_closed()
        index = agent.__dict__.get(self._index_in_table)
        if index is None:
            raise ValueError("agent not in state")

        last_index = self._n_active - 1

        if index != last_index:
            # Swap data row with last active row
            self._agent_data[index] = self._agent_data[last_index]
            self._agent_ids[index] = self._agent_ids[last_index]

            # Update the swapped agent's index
            swapped_agent = self._index_to_agent[last_index]
            swapped_agent.__dict__[self._index_in_table] = index

            self._agent_to_index[swapped_agent] = index
            self._index_to_agent[index] = swapped_agent

        # Remove the agent
        del self._agent_to_index[agent]
        del self._index_to_agent[last_index]
        attributes = agent.__dict__
        attributes.pop(self._index_in_table, None)
        for key, _ in self._agent_entries:
            attributes.pop(key, None)
        self._n_active -= 1

    @property
    def data(self) -> np.ndarray:
        """Return active agent data as a VIEW (no copy).

        Warning:
            Modifying the returned array modifies the underlying data.

        """
        self._check_closed()
        return self._agent_data[: self._n_active]

    @property
    def data_copy(self) -> np.ndarray:
        """Return a copy of active agent data."""
        self._check_closed()
        return self._agent_data[: self._n_active].copy()

    def _collect_columns(self) -> dict[str, Any]:
        # Views are fine: the snapshot copies them.
        data = self._agent_data[: self._n_active]
        columns = {"unique_id": self._agent_ids[: self._n_active]}
        for attribute, j in self._attribute_to_index.items():
            columns[attribute] = data[:, j]
        return columns

    @property
    def agent_ids(self) -> np.ndarray:
        """Return the agent ids as a view (no copy)."""
        return self._agent_ids[: self._n_active]

    @property
    def active_agents(self) -> list[A]:
        """Return list of all active agents (order matches data rows)."""
        self._check_closed()
        return [self._index_to_agent[i] for i in range(self._n_active)]

    def _reset(self) -> None:
        """Reset the state to an empty state."""
        self._agent_to_index.clear()
        self._index_to_agent.clear()
        self._n_active = 0

    def __len__(self) -> int:
        """Return the number of active agents."""
        return self._n_active

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"NumpyAgentState(name={self.name!r}, "
            f"active={self._n_active}, "
            f"capacity={self._agent_data.shape[0]})"
        )

    def close(self) -> None:
        """Close the state and remove properties from agent class."""
        if self._closed:
            return

        self._reset()
        # Remove properties from agent class once no open state relies on them
        for attr in self._attributes:
            key = (self.agent_type, attr)
            NumpyAgentState._accessor_users[key] -= 1
            if NumpyAgentState._accessor_users[key] <= 0:
                del NumpyAgentState._accessor_users[key]
                with suppress(AttributeError):
                    delattr(self.agent_type, attr)
        self._closed = True

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and reinstall the accessors on the agent class."""
        self.__dict__.update(state)
        if not self._closed:
            self._install_properties()


class StateRegistry:
    """A registry for states."""

    def __init__(self, model: Model):
        """Initialize the registry.

        Args:
            model: the model whose states are registered. A NumpyAgentState is
                refused if the model already has agents of its class, since the
                state would not include them.
        """
        self.model = model
        self._states = {}
        # agent class -> the NumpyAgentStates that new agents of it join
        self._agent_states: dict[type[Agent], list[NumpyAgentState]] = {}
        # the TableStates that are cleared on a schedule
        self._scheduled_tables: list[TableState] = []
        # untracked agent classes already checked not to subclass a tracked one
        self._checked_classes: set[type[Agent]] = set()

    def add_state(self, state: State):
        """Add a state to the registry.

        Args:
            state: the state to register

        Raises:
            RuntimeError: if a state with the same name is already registered

        """
        self._check_name_is_free(state.name)
        if isinstance(state, NumpyAgentState):
            self._check_no_agents_of(state.agent_type)
        self._register(state)

    def create_state(
        self, state_type, name, *args, fields: str | list[str] | None = None, **kwargs
    ) -> State:
        """Create a state of the specified type and add it to the registry."""
        # Checked before construction, since a NumpyAgentState changes the
        # agent class when it is created.
        self._check_name_is_free(name)
        if isinstance(state_type, type) and issubclass(state_type, NumpyAgentState):
            self._check_no_agents_of(args[0] if args else kwargs["agent_type"])
        state = state_type(name, *args, fields=fields, **kwargs)
        self._register(state)
        return state

    def _check_name_is_free(self, name: str) -> None:
        if name in self._states:
            raise RuntimeError(f"State '{name}' already registered")

    def _check_no_agents_of(self, agent_type: type[Agent]) -> None:
        """Refuse to track a class whose agents already exist in the model.

        A NumpyAgentState only includes agents created after it, so the
        existing agents would silently be missing from it.
        """
        for agent_class, agents in self.model.agents_by_type.items():
            if issubclass(agent_class, agent_type) and len(agents) > 0:
                raise RuntimeError(
                    f"Cannot track {agent_type.__name__}: the model already has "
                    f"{agent_class.__name__} agents, which the state would not "
                    "include. Create the state before creating the agents."
                )

    def _register(self, state: State) -> None:
        self._states[state.name] = state
        if isinstance(state, TableState) and state.clear_schedule is not None:
            state._start_schedule(self.model)
            self._scheduled_tables.append(state)
        if isinstance(state, NumpyAgentState):
            self._agent_states.setdefault(state.agent_type, []).append(state)
            # a class checked before may subclass the newly tracked one
            self._checked_classes.clear()

    def _move_time(self, new_time: float) -> None:
        """Clear the tables whose schedule says so, just before time changes.

        The model calls this itself, rather than the tables listening to the change
        of time. Otherwise it would depend on the order of the handlers whether a
        row that a handler adds at the new time is cleared as well.
        """
        due = [
            table
            for table in self._scheduled_tables
            if not table._closed and table._is_cleared_before(new_time)
        ]
        # If an interval is a function that raises, no table has lost its rows yet
        next_clears = [table._find_next_clear(self.model, new_time) for table in due]
        for table, (index, time) in zip(due, next_clears, strict=True):
            table.clear()
            table._next_clear_index, table._next_clear_time = index, time

    def add_agent(self, agent: Agent) -> None:
        """Add a new agent to the states that track its class.

        Raises:
            RuntimeError: if the agent's class is not tracked but one of its
                base classes is, since states track the exact class.
        """
        agent_class = type(agent)
        states = self._agent_states.get(agent_class)
        if states is None:
            if self._agent_states and agent_class not in self._checked_classes:
                self._check_not_a_tracked_subclass(agent_class)
                self._checked_classes.add(agent_class)
            return
        for state in states:
            state.add_agent(agent)

    def _check_not_a_tracked_subclass(self, agent_class: type[Agent]) -> None:
        for tracked in self._agent_states:
            if issubclass(agent_class, tracked):
                raise RuntimeError(
                    f"{agent_class.__name__} is a subclass of {tracked.__name__}, "
                    f"which a state tracks. States track the exact class, so "
                    f"{agent_class.__name__} agents would be missing from it; "
                    f"track {agent_class.__name__} as well."
                )

    def remove_agent(self, agent: Agent) -> None:
        """Remove an agent from the states of its class that include it."""
        attributes = agent.__dict__
        for state in self._agent_states.get(type(agent), ()):
            if state._index_in_table in attributes:
                state.remove_agent(agent)

    def track_agents(
        self,
        agents: AbstractAgentSet,
        name: str,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ) -> AgentState:
        """Track the specified fields for the agents in the AgentSet.

        Args:
            agents: the agents to collect data from
            name: name of the state
            fields: attribute names to track
            schema: the types of the fields, see :class:`BaseState`
        """
        return self.create_state(AgentState, name, agents, fields=fields, schema=schema)

    def track_model(
        self,
        name: str,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ) -> ModelState:
        """Track the specified fields in the model.

        Args:
            name: name of the state
            fields: attribute names to track
            schema: the types of the fields, see :class:`BaseState`
        """
        return self.create_state(
            ModelState, name, self.model, fields=fields, schema=schema
        )

    def track_table(
        self,
        name: str,
        fields: str | list[str] | None = None,
        *,
        clear_schedule: Schedule | None,
        schema: SchemaLike | None = None,
    ) -> TableState:
        """Create a table to which the model adds rows itself.

        Args:
            name: name of the state
            fields: the names of the columns
            clear_schedule: when to clear the table, or None to keep its rows until
                the model removes them, see :class:`TableState`
            schema: the types of the fields, see :class:`BaseState`
        """
        return self.create_state(
            TableState,
            name,
            fields=fields,
            clear_schedule=clear_schedule,
            schema=schema,
        )

    def track_agents_numpy(
        self,
        agent_type: type[Agent],
        name: str,
        fields: str | list[str] | None = None,
        n: int = 100,
        dtype: np.dtype | type = np.float64,
    ) -> NumpyAgentState:
        """Track agent fields using NumPy storage.

        Args:
            agent_type: The agent class to install properties on
            name: Name of the state
            fields: Attribute names to track
            n: Initial capacity
            dtype: NumPy dtype for the array

        Returns:
            The created NumpyAgentState

        """
        return self.create_state(
            NumpyAgentState, name, agent_type, fields=fields, n=n, dtype=dtype
        )

    def close(self):
        """Close all states."""
        for state in self._states.values():
            state.close()
        # agents created after closing are no longer added to any state
        self._agent_states.clear()
        self._checked_classes.clear()
        self._scheduled_tables.clear()

    def __getitem__(self, name: str) -> State:
        """Get a state by name."""
        return self._states[name]

    def __contains__(self, name: str) -> bool:
        """Check if a state exists."""
        return name in self._states

    def get(self, name: str, default=None) -> State | None:
        """Get a state by name."""
        return self._states.get(name, default)

    def __iter__(self):
        """Iterate over states."""
        return iter(self._states.values())
