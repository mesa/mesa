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


class NumpyAgentState[A: Agent](BaseState):
    """The NumPy columns of agent attributes declared with ``AgentColumn``.

    The state records columns; it does not hold them. They belong to the
    model: every agent whose class declares columns has a row from the moment
    it is created, so it does not matter whether the state is created before
    or after the agents. The state selects the columns of ``fields`` for the
    agents of ``agent_type`` and of its subclasses. The type of each column
    follows from the dtype it was declared with.

    To read or change the values of all agents, use the table of the class,
    with or without a state::

        table = model.agent_tables[MoneyAgent]
        table.update(lambda t: {"wealth": t["wealth"] + 1})

    Args:
        name: Name of the state
        agent_type: The agent class whose columns to select
        fields: names of attributes declared with ``AgentColumn`` on the class;
            all declared attributes if None
        tables: the tables of the model that hold the columns

    Raises:
        ValueError: if a field is not declared as an ``AgentColumn`` on the
            class, or has a reserved name

    """

    reserved_names = BaseState.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    def __init__(
        self,
        name: str,
        agent_type: type[A],
        fields: str | list[str] | None = None,
        *,
        tables: AgentTables,
    ):
        """Initialize the state."""
        declared = declared_columns(agent_type)
        # its agents would get no rows, and the state would stay empty
        _check_rows(agent_type, declared)
        if fields is None:
            fields = list(declared)
            if not fields:
                raise ValueError(
                    f"{agent_type.__name__} declares no AgentColumn attributes, "
                    "for example `wealth = AgentColumn(float)` in the class body"
                )
        fields = _as_list(fields)
        # a reserved name is reported as such by the base class
        missing = [
            field
            for field in fields
            if field not in declared and field not in self.reserved_names
        ]
        if missing:
            raise ValueError(
                f"{', '.join(map(repr, missing))} not declared as AgentColumn on "
                f"{agent_type.__name__}; declare it in the class body, for example "
                f"`{missing[0]} = AgentColumn(float)`"
            )
        self._declared = {
            field: declared[field] for field in fields if field in declared
        }
        super().__init__(
            name,
            fields=fields,
            schema={
                field: to_arrow_type(column.dtype)
                for field, column in self._declared.items()
            },
        )
        self.agent_type = agent_type
        self._table = tables[agent_type]

    def _collect_columns(self) -> dict[str, Any]:
        # One array per column, so each keeps its own dtype. The live arrays
        # are fine: the snapshot copies them.
        return self._table._snapshot_columns(self._declared)

    @property
    def agent_ids(self) -> np.ndarray:
        """Return the unique ids of the agents, in the order they are recorded.

        The array is a new one on every access.
        """
        self._check_closed()
        return self._table.unique_ids

    def close(self):
        """Close the state. The columns stay with the model and its agents."""
        super().close()
        # a closed state that is kept must not keep the model alive
        self._table = None

    @property
    def active_agents(self) -> list[A]:
        """Return list of all active agents, in the order they are recorded."""
        self._check_closed()
        return self._table.agents

    def __len__(self) -> int:
        """Return the number of active agents."""
        return 0 if self._table is None else len(self._table)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"NumpyAgentState(name={self.name!r}, active={len(self)})"


class StateRegistry:
    """A registry for states."""

    def __init__(self, model: Model):
        """Initialize the registry.

        Args:
            model: the model the registry belongs to.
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
        self._states[state.name] = state

    def create_state(
        self, state_type, name, *args, fields: str | list[str] | None = None, **kwargs
    ) -> State:
        """Create a state of the specified type and add it to the registry."""
        self._check_name_is_free(name)
        state = state_type(name, *args, fields=fields, **kwargs)
        self._states[name] = state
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
        **removed: Any,
    ) -> NumpyAgentState:
        """Track agent attributes that the agent class declares as ``AgentColumn``.

        Args:
            agent_type: The agent class; its subclasses are included
            name: Name of the state
            fields: Names of declared attributes; all of them if None
            removed: ``n`` and ``dtype`` are no longer accepted

        Returns:
            The created NumpyAgentState

        Raises:
            TypeError: if ``n`` or ``dtype`` is passed: the dtype is declared
                with the column, for example ``wealth = AgentColumn(int,
                default=1)``, and tables grow as needed

        """
        for keyword in removed:
            if keyword not in ("n", "dtype"):
                raise TypeError(
                    f"track_agents_numpy() got an unexpected keyword argument "
                    f"{keyword!r}"
                )
        if removed:
            raise TypeError(
                f"track_agents_numpy() no longer takes {' and '.join(sorted(removed))}: "
                "the dtype is declared with each attribute on the agent class, "
                "for example `wealth = AgentColumn(int, default=1)`, and the "
                "tables grow as needed"
            )
        return self.create_state(
            NumpyAgentState,
            name,
            agent_type,
            fields=fields,
            tables=self.model.agent_tables,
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
