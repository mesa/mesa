"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection import BaseDataRecorder, DatasetConfig
from mesa.experimental.data_collection.agent_columns import (
    _ROW,
    AgentTable,
    declared_columns,
)

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = [
    "AgentDataSet",
    "DataRegistry",
    "DataSet",
    "ModelDataSet",
    "NumpyAgentDataSet",
    "TableDataSet",
]


@runtime_checkable
class DataSet(Protocol):
    """Protocol for all data collection classes.

    All datasets raise RuntimeError if accessed after being closed.
    """

    name: str

    @property
    def data(self) -> Any:
        """Return collected data."""
        ...

    def close(self):
        """Close the dataset."""
        ...

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        ...


class BaseDataSet(abc.ABC):
    """Abstract base class for data sets.

    Args:
       name: the name of the data set
       fields: the fields to collect

    """

    def __init__(
        self,
        name,
        *,
        fields: str | list[str] | None = None,
    ):
        """Initialize a base data set."""
        self.name = name

        if fields is not None:
            if isinstance(fields, str):
                fields = [fields]
        else:
            raise ValueError("please pass one or more fields to collect")

        self._attributes = fields
        self._collector = operator.attrgetter(*self._attributes)
        self._closed = False

    @property
    @abc.abstractmethod
    def data(self):
        """Return the data of the dataset."""
        ...

    def _check_closed(self):
        """Check to see if the data set has been closed."""
        if self._closed:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")

    def close(self):
        """Cleanup and close the data set."""
        if self._closed:
            return
        self._collector = None
        self._closed = True

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


class AgentDataSet[A: Agent](BaseDataSet):
    """Data set for agents data.

    Args:
        name: the name of the data set
        agents: the agents to collect data from
        fields: fields to collect
        use_dirty_flag: if True, enables manual dirty-flag caching optimization.
                        Default is False (always recompute snapshot).
    """

    def __init__(
        self,
        name: str,
        agents: AbstractAgentSet[A],
        *,
        use_dirty_flag: bool = False,
        fields: str | list[str] | None = None,
    ):
        """Init. of AgentDataSet."""
        if fields is None:
            raise ValueError("please pass one or more fields to collect")
        elif isinstance(fields, str):
            fields = [fields]

        super().__init__(name, fields=["unique_id", *fields])
        self.agents = agents

        # Dirty-flag behavior (opt-in only)
        self._use_dirty_flag: bool = use_dirty_flag
        self._is_dirty: bool = True
        self._cache: list[dict[str, Any]] | None = None

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the data of the dataset."""
        self._check_closed()

        if (not self._use_dirty_flag) or self._is_dirty or self._cache is None:
            snapshot = [
                dict(zip(self._attributes, self._collector(agent)))
                for agent in self.agents
            ]

            if not self._use_dirty_flag:
                return snapshot

            self._cache = snapshot
            self._is_dirty = False

        return self._cache

    def set_dirty_flag(self) -> None:
        """Mark the dataset as dirty.

        Only meaningful if `use_dirty_flag=True`.
        The next access to `.data` will recompute the snapshot.
        """
        self._check_closed()

        if self._use_dirty_flag:
            self._is_dirty = True

    def close(self):
        """Close the data set."""
        super().close()
        self.agents = None
        self._cache = None


class ModelDataSet[M: Model](BaseDataSet):
    """Data set for model data.

    Args:
        name: the name of the data set
        model: the model to collect data from
        fields: the fields to collect.

    """

    def __init__(self, name, model: M, fields: str | list[str] | None = None):
        """Init of ModelDataSet."""
        super().__init__(name, fields=fields)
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

    def close(self):
        """Close the data set."""
        super().close()
        self.model = None


class TableDataSet:
    """A Table DataSet.

    Args:
        name: the name of the data set
        fields: string or list of strings specifying the columns

    fixme: this needs a closer look
        it now follows the datacollector, so you just add
        a row.

    """

    def __init__(self, name, fields: str | list[str] | None = None):
        """Init."""
        self.name = name

        if fields is None:
            raise ValueError("please pass one or more fields to collect")

        self.fields = fields if isinstance(fields, list) else [fields]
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

        """
        if self.rows is None:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")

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

        # Adding the row to rows
        row_to_add = {k: row[k] for k in self.fields}
        self.rows.append(row_to_add)

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the data of the dataset.

        This is the live list of rows, not a copy. Rows are shared with any
        data recorder, so modifying a returned row also modifies recorded data.
        """
        if self.rows is None:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")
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
        if self.rows is None:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")
        return self.rows[index:]

    def close(self):
        """Close the data set."""
        self.rows = None

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


class NumpyAgentDataSet[A: Agent]:
    """The NumPy columns of agent attributes declared with ``AgentColumn``.

    The columns themselves belong to the model's ``DataRegistry``: every agent
    whose class declares columns has a row from the moment it is created, so it
    does not matter whether the dataset is created before or after the agents.
    The dataset selects the columns of ``fields`` for the agents of
    ``agent_type`` and of its subclasses.

    Args:
        name: Name of the dataset
        agent_type: The agent class whose columns to select
        fields: names of attributes declared with ``AgentColumn`` on the class;
            all declared attributes if None
        registry: the registry that holds the columns

    Raises:
        ValueError: if a field is not declared as an ``AgentColumn`` on the class

    """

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
        elif isinstance(fields, str):
            fields = [fields]
        if not fields:
            raise ValueError(
                f"{agent_type.__name__} declares no AgentColumn attributes, "
                "for example `wealth = AgentColumn(float)` in the class body"
            )
        missing = [field for field in fields if field not in declared]
        if missing:
            raise ValueError(
                f"{', '.join(map(repr, missing))} not declared as AgentColumn on "
                f"{agent_type.__name__}; declare it in the class body, for example "
                f"`{missing[0]} = AgentColumn(float)`"
            )
        self.name = name
        self.agent_type = agent_type
        self._attributes = list(fields)
        self.dtype = np.result_type(*(declared[field].dtype for field in fields))
        self._registry = registry
        self._closed = False

    def _check_closed(self) -> None:
        """Raise if dataset has been closed."""
        if self._closed:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")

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
        if field not in self._attributes:
            raise KeyError(field)
        tables = self._tables()
        if not tables:
            return np.empty(0, dtype=self.dtype)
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
        fields = self._attributes
        data = np.empty((sum(map(len, tables)), len(fields)), dtype=self.dtype)
        start = 0
        for table in tables:
            stop = start + len(table)
            for j, field in enumerate(fields):
                data[start:stop, j] = table.view(field)
            start = stop
        return data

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

    def close(self) -> None:
        """Close the dataset. The agents keep their columns."""
        self._closed = True

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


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
        use_dirty_flag: bool = False,
    ) -> AgentDataSet:
        """Track the specified fields for the agents in the AgentSet."""
        return self.create_dataset(
            AgentDataSet,
            name,
            agents,
            fields=fields,
            use_dirty_flag=use_dirty_flag,
        )

    def track_model(
        self,
        model: Model,
        name: str,
        fields: str | list[str] | None = None,
    ) -> ModelDataSet:
        """Track the specified fields in the model."""
        return self.create_dataset(ModelDataSet, name, model, fields=fields)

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


if __name__ == "__main__":
    from mesa.examples import BoltzmannWealth

    model = BoltzmannWealth()
    model.test = 5
    agent_data = AgentDataSet("wealth", model.agents, "wealth")
    # model_data = ModelDataSet("gini", model, "test", gini=model.compute_gini)
    data = []
    for _ in range(5):
        model.step()
        data.append(agent_data.data)
        # data.append(model_data.data)
    print("blaat")
