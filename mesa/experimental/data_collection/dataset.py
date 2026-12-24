"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection import BaseDataRecorder
from mesa.experimental.data_collection.recording_policy import RecordingPolicy
from mesa.experimental.data_collection.snapshot import (
    TIME_FIELD,
    ColumnTypeError,
    Snapshot,
    to_arrow_array,
    to_arrow_schema,
    to_arrow_type,
)
from mesa.experimental.scenarios.store import ID_COLUMNS

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = [
    "AgentDataSet",
    "BaseDataSet",
    "DataRegistry",
    "DataSet",
    "ModelDataSet",
    "NumpyAgentDataSet",
    "TableDataSet",
]

SchemaLike = pa.Schema | Mapping[str, Any]


@runtime_checkable
class DataSet(Protocol):
    """Protocol for all data collection classes.

    All datasets raise RuntimeError if accessed after being closed.
    """

    name: str

    @property
    def schema(self) -> pa.Schema:
        """The types of the columns of a snapshot, without ``time``.

        A recorder uses it to build an empty table before the first snapshot.
        """
        ...

    def take_snapshot(self, time: float) -> Snapshot:
        """Return a snapshot of the dataset at the given time."""
        ...

    def close(self):
        """Close the dataset."""
        ...

    def record(
        self, recorder: BaseDataRecorder, policy: RecordingPolicy | None = None
    ) -> DataSet:
        """Record the collected data."""
        ...


def _as_list(fields: str | list[str] | None) -> list[str]:
    """Return the fields as a list, and raise if there are none."""
    fields = [fields] if isinstance(fields, str) else list(fields or [])
    if not fields:
        raise ValueError("please pass one or more fields to collect")
    return fields


class BaseDataSet(abc.ABC):
    """Abstract base class for data sets.

    A dataset gives a snapshot of its data with :meth:`take_snapshot`. The
    snapshot is a :class:`pyarrow.RecordBatch` whose first column is ``time``.
    Subclasses only build their own columns, in :meth:`_collect_columns`.

    Args:
        name: the name of the data set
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
        """Initialize a base data set."""
        self.name = name
        fields = _as_list(fields)
        reserved = [field for field in fields if field in self.reserved_names]
        if reserved:
            raise ValueError(
                f"DataSet '{name}' can't have fields named {reserved}; these names "
                f"are reserved: {sorted(self.reserved_names)}"
            )
        if len(set(fields)) != len(fields):
            raise ValueError(f"DataSet '{name}' has fields with the same name")
        self._attributes = fields
        # Where the type of each typed column came from, for error messages
        self._type_origins: dict[str, str] = {}
        self._set_schema(
            to_arrow_schema(
                [*self._key_columns, *fields], schema, fixed=self._key_columns
            ),
            "the schema of the dataset",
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
        """Return a snapshot of the dataset at the given time.

        Args:
            time: the time of the snapshot

        Raises:
            RuntimeError: if the dataset has been closed
            TypeError: if a value doesn't fit the type of its column

        """
        self._check_closed()
        return self._build_snapshot(time, self._collect_columns())

    @abc.abstractmethod
    def _collect_columns(self) -> dict[str, Any]:
        """Return the values of each column, keyed by column name.

        The values of a column are a sequence, a one-dimensional NumPy array,
        or an Arrow array. Each dataset collects them in the way that is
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
                f"DataSet '{self.name}' collected columns of unequal length"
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
            ValueError: if the columns are not exactly the dataset's columns
            TypeError: if values don't fit the type of their column
        """
        if columns.keys() != self._column_names:
            raise ValueError(
                f"DataSet '{self.name}' collected the columns "
                f"{sorted(columns)}, but its columns are {sorted(self._column_names)}"
            )
        arrays = []
        changed = False
        for name, arrow_type in self._fields:
            try:
                array = to_arrow_array(columns[name], arrow_type)
            except ColumnTypeError as error:
                raise TypeError(
                    f"Can't store column '{name}' of DataSet '{self.name}' {when}: "
                    f"{error}. {self._explain_type(name, error)}"
                ) from None
            except TypeError as error:
                raise TypeError(
                    f"Can't store column '{name}' of DataSet '{self.name}' {when}: "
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
        if origin == "the schema of the dataset":
            explanation = "Its type was given in the schema of the dataset."
            if fractions:
                explanation += (
                    " If it should hold fractions, give it the type float instead."
                )
            return explanation + missing
        explanation = (
            f"The schema of the dataset doesn't give it a type, so its type was "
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
                "that type or give it a type in the schema of the dataset."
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
        """Check to see if the data set has been closed."""
        if self._closed:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")

    def close(self):
        """Cleanup and close the data set."""
        self._closed = True

    def record(
        self, recorder: BaseDataRecorder, policy: RecordingPolicy | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, policy=policy)
        return self


class _AttributeDataSet(BaseDataSet):
    """A dataset that reads its fields as attributes of objects."""

    def __init__(self, name, *, fields=None, schema=None):
        super().__init__(name, fields=fields, schema=schema)
        self._collector = operator.attrgetter(*self.columns)

    def close(self):
        """Close the data set."""
        super().close()
        self._collector = None


class AgentDataSet[A: Agent](_AttributeDataSet):
    """Data set for agents data.

    A snapshot has one row per agent, with ``unique_id`` as its first column
    after ``time``.

    Args:
        name: the name of the data set
        agents: the agents to collect data from
        fields: fields to collect
        schema: the types of the fields, see :class:`BaseDataSet`
    """

    reserved_names = BaseDataSet.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    def __init__(
        self,
        name: str,
        agents: AbstractAgentSet[A],
        *,
        fields: str | list[str] | None = None,
        schema: SchemaLike | None = None,
    ):
        """Init. of AgentDataSet."""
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
        """Close the data set."""
        super().close()
        self.agents = None


class ModelDataSet[M: Model](_AttributeDataSet):
    """Data set for model data.

    A snapshot has a single row.

    Args:
        name: the name of the data set
        model: the model to collect data from
        fields: the fields to collect.
        schema: the types of the fields, see :class:`BaseDataSet`

    """

    def __init__(
        self,
        name,
        model: M,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ):
        """Init of ModelDataSet."""
        super().__init__(name, fields=fields, schema=schema)
        self.model = model

    @property
    def data(self) -> dict[str, Any]:
        """Return the data of the dataset."""
        self._check_closed()
        values = self._collector(self.model)
        if len(self._attributes) == 1:
            return {self._attributes[0]: values}
        else:
            return dict(zip(self._attributes, values))

    def _collect_columns(self) -> dict[str, Any]:
        return {name: (value,) for name, value in self.data.items()}

    def close(self):
        """Close the data set."""
        super().close()
        self.model = None


class TableDataSet(BaseDataSet):
    """A Table DataSet.

    Rows are added with :meth:`add_row`. A snapshot holds the rows added since
    a given row, and its ``time`` column is the time of the snapshot, not of the
    rows. A table that needs its own times uses a field such as ``event_time``.

    Rows added before the run is stopped are kept even when the stop falls
    between two recording times, with the time of the stop as their ``time``.

    The type of each field is fixed by the schema, or else by the first row in
    which the field has a value. A row that doesn't fit raises when it is added.

    Args:
        name: the name of the data set
        fields: string or list of strings specifying the columns
        schema: the types of the fields, see :class:`BaseDataSet`

    """

    def __init__(
        self,
        name,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ):
        """Init."""
        super().__init__(name, fields=fields, schema=schema)
        self.fields = self._attributes
        self.rows = []

    def add_row(self, row: dict[str, Any]):
        """Add a row to the table.

        Args:
            row: the row to add

        Raises:
            RuntimeError: if the dataset has been closed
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
        _, schema = self._convert_columns(
            {k: (v,) for k, v in row_to_add.items()}, "in the added row"
        )
        if schema is not None:
            self._set_schema(schema, "an added row")
        self.rows.append(row_to_add)

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the data of the dataset.

        This is the live list of rows, not a copy.
        """
        self._check_closed()
        return self.rows

    def get_rows_since(self, index: int) -> list[dict[str, Any]]:
        """Return the rows added since the given row index.

        Rows are only ever appended, so a row index identifies a position in
        the table that stays valid. The returned list is new, but the row dicts
        are shared with the dataset.

        Args:
            index: the number of rows already seen

        Raises:
            RuntimeError: if the dataset has been closed

        """
        self._check_closed()
        return self.rows[index:]

    def take_snapshot(self, time: float, since: int = 0) -> Snapshot:
        """Return a snapshot of the rows added since the given row index.

        Args:
            time: the time of the snapshot
            since: the number of rows already seen

        Raises:
            RuntimeError: if the dataset has been closed

        """
        self._check_closed()
        return self._build_snapshot(time, self._collect_columns(since))

    def _collect_columns(self, since: int = 0) -> dict[str, Any]:
        rows = self.rows[since:]
        return {field: [row[field] for row in rows] for field in self.fields}

    def close(self):
        """Close the data set."""
        super().close()
        self.rows = None


def _attribute_key(attribute_name: str) -> str:
    """Return the key under which an agent stores the dataset for an attribute."""
    return f"_mesa_numpy_{attribute_name}"


class NumpyAgentDataSet[A: Agent](BaseDataSet):
    """A NumPy array data set for storing agent data.

    Uses swap-with-last removal to keep data contiguous, allowing views. The
    types of the columns follow from ``dtype``.

    """

    reserved_names = BaseDataSet.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    _GROWTH_FACTOR = 2.0
    _MIN_GROWTH = 100

    # (agent class, attribute) -> number of open datasets relying on the accessor
    # installed on that class, so closing one model's dataset does not strip the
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
        """Initialize the dataset.

        Args:
            name: Name of the dataset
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
        # Each agent stores, per tracked attribute, the dataset that owns its row
        # and the attribute's column. The accessors on the (shared) agent class
        # resolve storage through it, so several models, a deepcopy, or datasets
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

        # An agent of this class that is not in a dataset, such as one in a
        # model that does not track the class, keeps the value as a plain
        # attribute.
        def getter(agent: A):
            state = agent.__dict__
            try:
                dataset, j = state[key]
            except KeyError:
                try:
                    return state[attribute_name]
                except KeyError:
                    raise AttributeError(
                        f"{type(agent).__name__!r} object has no attribute "
                        f"{attribute_name!r}"
                    ) from None
            return dataset._agent_data[state[dataset._index_in_table], j]

        def setter(agent: A, value):
            state = agent.__dict__
            try:
                dataset, j = state[key]
            except KeyError:
                state[attribute_name] = value
                return
            dataset._agent_data[state[dataset._index_in_table], j] = value

        return getter, setter

    def _install_properties(self) -> None:
        """Install properties on the agent class for all attributes."""
        for attr in self._attributes:
            setattr(self.agent_type, attr, property(*self._make_getter_setter(attr)))
            NumpyAgentDataSet._accessor_users[(self.agent_type, attr)] += 1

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
        """Add an agent to the dataset.

        Args:
            agent: The agent to add

        Returns:
            The index assigned to the agent

        Raises:
            RuntimeError if the dataset has been closed.

        """
        self._check_closed()
        index = self._n_active

        # Expand if necessary
        if index >= self._agent_data.shape[0]:
            self._expand_storage()

        # Store index and owning dataset on agent
        state = agent.__dict__
        state[self._index_in_table] = index
        for key, entry in self._agent_entries:
            state[key] = entry

        # A value set before the agent joined (for example before
        # super().__init__()) is kept as a plain attribute; move it into the array.
        for attr, j in self._attribute_to_index.items():
            if attr in state:
                self._agent_data[index, j] = state.pop(attr)

        # Update mappings

        self._agent_ids[index] = agent.unique_id
        self._agent_to_index[agent] = index
        self._index_to_agent[index] = agent
        self._n_active += 1

        return index

    def remove_agent(self, agent: A) -> None:
        """Remove an agent from the dataset using swap-with-last.

        Args:
            agent: The agent to remove

        Raises:
            ValueError if the agent is not in the dataset

        """
        self._check_closed()
        index = agent.__dict__.get(self._index_in_table)
        if index is None:
            raise ValueError("agent not in dataset")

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
        state = agent.__dict__
        state.pop(self._index_in_table, None)
        for key, _ in self._agent_entries:
            state.pop(key, None)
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
        """Reset the dataset to an empty state."""
        self._agent_to_index.clear()
        self._index_to_agent.clear()
        self._n_active = 0

    def __len__(self) -> int:
        """Return the number of active agents."""
        return self._n_active

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"NumpyAgentDataSet(name={self.name!r}, "
            f"active={self._n_active}, "
            f"capacity={self._agent_data.shape[0]})"
        )

    def close(self) -> None:
        """Close the dataset and remove properties from agent class."""
        if self._closed:
            return

        self._reset()
        # Remove properties from agent class once no open dataset relies on them
        for attr in self._attributes:
            key = (self.agent_type, attr)
            NumpyAgentDataSet._accessor_users[key] -= 1
            if NumpyAgentDataSet._accessor_users[key] <= 0:
                del NumpyAgentDataSet._accessor_users[key]
                with suppress(AttributeError):
                    delattr(self.agent_type, attr)
        self._closed = True

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and reinstall the accessors on the agent class."""
        self.__dict__.update(state)
        if not self._closed:
            self._install_properties()


class DataRegistry:
    """A registry for data sets."""

    def __init__(self, model: Model | None = None):
        """Initialize the registry.

        Args:
            model: the model the registry belongs to. When given, a
                NumpyAgentDataSet is refused if the model already has agents of its
                class, since the dataset would not include them.
        """
        self.model = model
        self.datasets = {}
        # agent class -> the NumpyAgentDataSets that new agents of it join
        self._agent_datasets: dict[type[Agent], list[NumpyAgentDataSet]] = {}
        # untracked agent classes already checked not to subclass a tracked one
        self._checked_classes: set[type[Agent]] = set()

    def add_dataset(self, dataset: DataSet):
        """Add a dataset to the registry.

        Args:
            dataset: the dataset to register

        Raises:
            RuntimeError: if a dataset with the same name is already registered

        """
        self._check_name_is_free(dataset.name)
        if isinstance(dataset, NumpyAgentDataSet):
            self._check_no_agents_of(dataset.agent_type)
        self._register(dataset)

    def create_dataset(
        self, dataset_type, name, *args, fields: str | list[str] | None = None, **kwargs
    ) -> DataSet:
        """Create a dataset of the specified type and add it to the registry."""
        # Checked before construction, since a NumpyAgentDataSet changes the
        # agent class when it is created.
        self._check_name_is_free(name)
        if isinstance(dataset_type, type) and issubclass(
            dataset_type, NumpyAgentDataSet
        ):
            self._check_no_agents_of(args[0] if args else kwargs["agent_type"])
        dataset = dataset_type(name, *args, fields=fields, **kwargs)
        self._register(dataset)
        return dataset

    def _check_name_is_free(self, name: str) -> None:
        if name in self.datasets:
            raise RuntimeError(f"Dataset '{name}' already registered")

    def _check_no_agents_of(self, agent_type: type[Agent]) -> None:
        """Refuse to track a class whose agents already exist in the model.

        A NumpyAgentDataSet only includes agents created after it, so the
        existing agents would silently be missing from it.
        """
        model = self.model
        if model is None:
            return
        for agent_class, agents in model.agents_by_type.items():
            if issubclass(agent_class, agent_type) and len(agents) > 0:
                raise RuntimeError(
                    f"Cannot track {agent_type.__name__}: the model already has "
                    f"{agent_class.__name__} agents, which the dataset would not "
                    "include. Create the dataset before creating the agents."
                )

    def _register(self, dataset: DataSet) -> None:
        self.datasets[dataset.name] = dataset
        if isinstance(dataset, NumpyAgentDataSet):
            self._agent_datasets.setdefault(dataset.agent_type, []).append(dataset)
            # a class checked before may subclass the newly tracked one
            self._checked_classes.clear()

    def add_agent(self, agent: Agent) -> None:
        """Add a new agent to the datasets that track its class.

        Raises:
            RuntimeError: if the agent's class is not tracked but one of its
                base classes is, since datasets track the exact class.
        """
        agent_class = type(agent)
        datasets = self._agent_datasets.get(agent_class)
        if datasets is None:
            if self._agent_datasets and agent_class not in self._checked_classes:
                self._check_not_a_tracked_subclass(agent_class)
                self._checked_classes.add(agent_class)
            return
        for dataset in datasets:
            dataset.add_agent(agent)

    def _check_not_a_tracked_subclass(self, agent_class: type[Agent]) -> None:
        for tracked in self._agent_datasets:
            if issubclass(agent_class, tracked):
                raise RuntimeError(
                    f"{agent_class.__name__} is a subclass of {tracked.__name__}, "
                    f"which a dataset tracks. Datasets track the exact class, so "
                    f"{agent_class.__name__} agents would be missing from it; "
                    f"track {agent_class.__name__} as well."
                )

    def remove_agent(self, agent: Agent) -> None:
        """Remove an agent from the datasets of its class that include it."""
        state = agent.__dict__
        for dataset in self._agent_datasets.get(type(agent), ()):
            if dataset._index_in_table in state:
                dataset.remove_agent(agent)

    def track_agents(
        self,
        agents: AbstractAgentSet,
        name: str,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ) -> AgentDataSet:
        """Track the specified fields for the agents in the AgentSet.

        Args:
            agents: the agents to collect data from
            name: name of the dataset
            fields: attribute names to track
            schema: the types of the fields, see :class:`BaseDataSet`
        """
        return self.create_dataset(
            AgentDataSet, name, agents, fields=fields, schema=schema
        )

    def track_model(
        self,
        model: Model,
        name: str,
        fields: str | list[str] | None = None,
        *,
        schema: SchemaLike | None = None,
    ) -> ModelDataSet:
        """Track the specified fields in the model.

        Args:
            model: the model to collect data from
            name: name of the dataset
            fields: attribute names to track
            schema: the types of the fields, see :class:`BaseDataSet`
        """
        return self.create_dataset(
            ModelDataSet, name, model, fields=fields, schema=schema
        )

    def track_agents_numpy(
        self,
        agent_type: type[Agent],
        name: str,
        fields: str | list[str] | None = None,
        n: int = 100,
        dtype: np.dtype | type = np.float64,
    ) -> NumpyAgentDataSet:
        """Track agent fields using NumPy storage.

        Args:
            agent_type: The agent class to install properties on
            name: Name of the dataset
            fields: Attribute names to track
            n: Initial capacity
            dtype: NumPy dtype for the array

        Returns:
            The created NumpyAgentDataSet

        """
        return self.create_dataset(
            NumpyAgentDataSet, name, agent_type, fields=fields, n=n, dtype=dtype
        )

    def close(self):
        """Close all datasets."""
        for dataset in self.datasets.values():
            dataset.close()
        # agents created after closing are no longer added to any dataset
        self._agent_datasets.clear()
        self._checked_classes.clear()

    def __getitem__(self, name: str) -> DataSet:
        """Get a dataset by name."""
        return self.datasets[name]

    def __contains__(self, name: str) -> bool:
        """Check if a dataset exists."""
        return name in self.datasets

    def get(self, name: str, default=None) -> DataSet | None:
        """Get a dataset by name."""
        return self.datasets.get(name, default)

    def __iter__(self):
        """Iterate over datasets."""
        return iter(self.datasets.values())
