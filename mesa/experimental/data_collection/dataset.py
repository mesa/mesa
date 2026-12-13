"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection import BaseDataRecorder
from mesa.experimental.data_collection.agent_columns import (
    _ROW,
    AgentTable,
    declared_columns,
)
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
        if origin == "the schema of the dataset":
            explanation = "Its type was given in the schema of the dataset."
            if fractions:
                explanation += (
                    " If it should hold fractions, give it the type float instead."
                )
            return explanation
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
        return explanation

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


class NumpyAgentDataSet[A: Agent](BaseDataSet):
    """The NumPy columns of agent attributes declared with ``AgentColumn``.

    The columns themselves belong to the model's ``DataRegistry``: every agent
    whose class declares columns has a row from the moment it is created, so it
    does not matter whether the dataset is created before or after the agents.
    The dataset selects the columns of ``fields`` for the agents of
    ``agent_type`` and of its subclasses. The type of each column follows from
    the dtype it was declared with.

    Args:
        name: Name of the dataset
        agent_type: The agent class whose columns to select
        fields: names of attributes declared with ``AgentColumn`` on the class;
            all declared attributes if None
        registry: the registry that holds the columns

    Raises:
        ValueError: if a field is not declared as an ``AgentColumn`` on the
            class, or has a reserved name
        TypeError: if values of a column's dtype can't be stored in a snapshot

    """

    reserved_names = BaseDataSet.reserved_names | {"unique_id"}
    _key_columns: ClassVar[dict[str, pa.DataType]] = {"unique_id": pa.int64()}

    def __init__(
        self,
        name: str,
        agent_type: type[A],
        fields: str | list[str] | None = None,
        *,
        registry: DataRegistry,
    ):
        """Initialize the dataset."""
        declared = declared_columns(agent_type)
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
        self._dtypes = {
            field: declared[field].dtype for field in fields if field in declared
        }
        super().__init__(
            name,
            fields=fields,
            schema={
                field: to_arrow_type(dtype) for field, dtype in self._dtypes.items()
            },
        )
        self.agent_type = agent_type
        self.dtype = np.result_type(*self._dtypes.values())
        self._registry = registry

    def _tables(self) -> list[AgentTable]:
        return [
            table
            for agent_class, table in self._registry._tables.items()
            if issubclass(agent_class, self.agent_type) and len(table)
        ]

    def column(self, field: str) -> np.ndarray:
        """Return the live column of one field, one entry per agent.

        Writing to the returned array changes the agents' attributes. Only
        possible while all agents in the dataset have the same class; with
        subclasses, write per class through ``model.data_registry``.

        The array is valid until agents of the class are created or removed:
        fetch it again each step rather than keeping it, since writes to an
        older array may no longer reach the agents.

        Raises:
            ValueError: if the agents belong to more than one class
            KeyError: if the field is not in the dataset
        """
        self._check_closed()
        if field not in self._dtypes:
            raise KeyError(field)
        tables = self._tables()
        if not tables:
            return np.empty(0, dtype=self._dtypes[field])
        if len(tables) > 1:
            raise ValueError(
                f"agents of {len(tables)} classes are in '{self.name}'; a live "
                "column needs a single class"
            )
        return tables[0].view(field)

    @property
    def data(self) -> np.ndarray:
        """Return a 2-D array of the agents' values, one column per field.

        This is a new, read-only array: to change the agents' values in bulk,
        write to ``column(field)`` instead.
        """
        data = self._stacked()
        # writes would silently not reach the agents, so refuse them
        data.flags.writeable = False
        return data

    @property
    def data_copy(self) -> np.ndarray:
        """Return a writable copy of active agent data."""
        return self._stacked()

    def _stacked(self) -> np.ndarray:
        """Return a new 2-D array of the agents' values, one column per field."""
        self._check_closed()
        tables = self._tables()
        data = np.empty((sum(map(len, tables)), len(self._dtypes)), dtype=self.dtype)
        start = 0
        for table in tables:
            stop = start + len(table)
            for j, field in enumerate(self._dtypes):
                data[start:stop, j] = table.view(field)
            start = stop
        return data

    def _collect_columns(self) -> dict[str, Any]:
        # One array per column, so each keeps its own dtype. Views are fine:
        # the snapshot copies them.
        tables = self._tables()
        columns = {"unique_id": self.agent_ids}
        for field, dtype in self._dtypes.items():
            if len(tables) == 1:
                columns[field] = tables[0].view(field)
            elif tables:
                columns[field] = np.concatenate([t.view(field) for t in tables])
            else:
                columns[field] = np.empty(0, dtype=dtype)
        return columns

    @property
    def agent_ids(self) -> np.ndarray:
        """Return the unique ids of the agents, in the order of ``data``'s rows."""
        tables = self._tables()
        if not tables:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([t.unique_ids[: len(t)] for t in tables])

    @property
    def active_agents(self) -> list[A]:
        """Return list of all active agents (order matches data rows)."""
        self._check_closed()
        return [agent for table in self._tables() for agent in table.agents]

    def __len__(self) -> int:
        """Return the number of active agents."""
        return sum(len(table) for table in self._tables())

    def __repr__(self) -> str:
        """Return string representation."""
        return f"NumpyAgentDataSet(name={self.name!r}, active={len(self)})"


class DataRegistry:
    """A registry for data sets.

    It also holds the NumPy columns of agent attributes declared with
    ``AgentColumn``: one ``AgentTable`` per agent class.
    """

    def __init__(self, model: Model | None = None):
        """Initialize the registry.

        Args:
            model: the model the registry belongs to.
        """
        self.model = model
        self.datasets = {}
        # agent class -> the table holding its declared columns in this model
        self._tables: dict[type[Agent], AgentTable] = {}

    def add_dataset(self, dataset: DataSet):
        """Add a dataset to the registry.

        Args:
            dataset: the dataset to register

        Raises:
            RuntimeError: if a dataset with the same name is already registered

        """
        self._check_name_is_free(dataset.name)
        self.datasets[dataset.name] = dataset

    def create_dataset(
        self, dataset_type, name, *args, fields: str | list[str] | None = None, **kwargs
    ) -> DataSet:
        """Create a dataset of the specified type and add it to the registry."""
        self._check_name_is_free(name)
        dataset = dataset_type(name, *args, fields=fields, **kwargs)
        self.datasets[name] = dataset
        return dataset

    def _check_name_is_free(self, name: str) -> None:
        if name in self.datasets:
            raise RuntimeError(f"Dataset '{name}' already registered")

    def add_agent(self, agent: Agent) -> None:
        """Give a new agent a row in the table of its class.

        Only called for agents whose class declares ``AgentColumn`` attributes.
        """
        agent_class = type(agent)
        table = self._tables.get(agent_class)
        if table is None:
            table = self._tables[agent_class] = AgentTable(agent_class)
        table.add(agent)

    def remove_agent(self, agent: Agent) -> None:
        """Remove an agent from the table of its class; it keeps its values."""
        table = self._tables.get(type(agent))
        if table is not None and _ROW in agent.__dict__:
            table.remove(agent)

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
        **removed: Any,
    ) -> NumpyAgentDataSet:
        """Track agent attributes that the agent class declares as ``AgentColumn``.

        Args:
            agent_type: The agent class; its subclasses are included
            name: Name of the dataset
            fields: Names of declared attributes; all of them if None
            removed: ``n`` and ``dtype`` are no longer accepted

        Returns:
            The created NumpyAgentDataSet

        Raises:
            TypeError: if ``n`` or ``dtype`` is passed: the dtype is declared
                with the column, for example ``wealth = AgentColumn(int,
                default=1)``, and tables grow as needed

        """
        if removed:
            raise TypeError(
                f"track_agents_numpy() no longer takes {', '.join(sorted(removed))}: "
                "declare each attribute on the agent class with its dtype, for "
                "example `wealth = AgentColumn(int, default=1)`"
            )
        return self.create_dataset(
            NumpyAgentDataSet, name, agent_type, fields=fields, registry=self
        )

    def close(self):
        """Close all datasets."""
        for dataset in self.datasets.values():
            dataset.close()
        # the tables stay: they belong to the agents of the model, which keep
        # their rows until they are removed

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
