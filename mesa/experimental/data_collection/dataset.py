"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection import BaseDataRecorder, DatasetConfig
from mesa.experimental.mesa_signals.core import HasEmitters
from mesa.experimental.mesa_signals.signal_types import ObservableSignals

if TYPE_CHECKING:
    from mesa.model import Model

__all__ = [
    "AgentDataSet",
    "DataRegistry",
    "DataSet",
    "ModelDataSet",
    "NumpyAgentDataSet",
    "ObservableAgentDataSet",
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


class ObservableAgentDataSet[A: Agent](BaseDataSet):
    """Reactive dataset for observable agent properties.

    Subscribes to ObservableSignals.CHANGED on specified observables
    and maintains a live view of the data.
    """

    def __init__(
        self,
        name: str,
        agents: AbstractAgentSet[A],
        *,
        fields: str | list[str] | None = None,
    ):
        """Initialize an ObservableAgentDataSet."""
        if fields is None:
            raise ValueError("please pass one or more fields to collect")
        elif isinstance(fields, str):
            fields = [fields]

        super().__init__(name, fields=["unique_id", *fields])

        self.agents = agents

        self._rows_by_agent: dict[A, dict[str, Any]] = {}
        self._view: list[dict[str, Any]] = []

        # Build initial snapshot
        for agent in self.agents:
            if not isinstance(agent, HasEmitters):
                raise TypeError(
                    "ObservableAgentDataSet requires agents to inherit from HasEmitters"
                )

            row = dict(zip(self._attributes, self._collector(agent)))

            self._rows_by_agent[agent] = row
            self._view.append(row)

            # Subscribe to signals
            for field in fields:
                if field not in agent.observables:
                    raise ValueError(
                        f"{field} is not an Observable on {agent.__class__.__name__}"
                    )
                agent.observe(field, ObservableSignals.CHANGED, self._on_change)

    def _on_change(self, signal):
        """Handle observable change signals."""
        agent = signal.owner
        field = signal.name
        new_value = signal.additional_kwargs.get("new")

        row = self._rows_by_agent.get(agent)

        if row is not None:
            row[field] = new_value

    @property
    def data(self) -> list[dict[str, Any]]:
        """Return the active dataset view."""
        self._check_closed()
        return self._view

    def close(self):
        """Unsubscribe from all observables and close dataset."""
        if self._closed:
            return

        fields = self._attributes[1:]  # skip unique_id

        for agent in self.agents:
            if isinstance(agent, HasEmitters):
                for field in fields:
                    agent.unobserve(field, ObservableSignals.CHANGED, self._on_change)

        self._rows_by_agent.clear()
        self._view.clear()

        super().close()
        self.agents = None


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
    """A NumPy array data set for storing agent data.

    Uses swap-with-last removal to keep data contiguous, allowing views.

    Note:
        This class does not inherit from BaseDataSet because it doesn't
        use the attrgetter-based collection mechanism.

    """

    _GROWTH_FACTOR = 2.0
    _MIN_GROWTH = 100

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
            ValueError: if no attributes are specified

        """
        if fields is None:
            raise ValueError("please pass one or more fields to collect")
        elif isinstance(fields, str):
            fields = [fields]

        self.name = name
        self._attributes = fields
        self._closed = False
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

        # Install properties on the agent class
        self.agent_type = agent_type
        if not hasattr(agent_type, "_datasets"):
            agent_type._datasets = set()
        agent_type._datasets.add(self.name)

        self._install_properties()

    def _make_getter_setter(self, attribute_name: str):
        """Generate getter and setter for the specified attribute."""
        j = self._attribute_to_index[attribute_name]
        index_attr = self._index_in_table
        data = self._agent_data

        def getter(agent: A):
            return data[agent.__dict__[index_attr], j]

        def setter(agent: A, value):
            data[agent.__dict__[index_attr], j] = value

        return getter, setter

    def _install_properties(self) -> None:
        """Install properties on the agent class for all attributes."""
        for attr in self._attributes:
            setattr(self.agent_type, attr, property(*self._make_getter_setter(attr)))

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

        # Reinstall properties to capture new array reference
        self._install_properties()

    def _check_closed(self) -> None:
        """Raise if dataset has been closed."""
        if self._closed:
            raise RuntimeError(f"DataSet '{self.name}' has been closed")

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

        # Store index on agent
        agent.__dict__[self._index_in_table] = index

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
        agent.__dict__.pop(self._index_in_table, None)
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
        # Remove properties from agent class
        for attr in self._attributes:
            with suppress(AttributeError):
                delattr(self.agent_type, attr)
        self._closed = True

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


class DataRegistry:
    """A registry for data sets."""

    def __init__(self):
        """Initialize the registry."""
        self.datasets = {}

    def add_dataset(self, dataset: DataSet):
        """Add a dataset to the registry.

        Args:
            dataset: the dataset to register

        Raises:
            RuntimeError: if a dataset with the same name is already registered

        """
        if dataset.name not in self.datasets:
            self.datasets[dataset.name] = dataset
        else:
            raise RuntimeError(f"Dataset '{dataset.name}' already registered")

    def create_dataset(
        self, dataset_type, name, *args, fields: str | list[str] | None = None, **kwargs
    ) -> DataSet:
        """Create a dataset of the specified type and add it to the registry."""
        if name in self.datasets:
            raise RuntimeError(f"Dataset '{name}' already registered")
        dataset = dataset_type(name, *args, fields=fields, **kwargs)
        self.datasets[name] = dataset
        return dataset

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

    def track_agents_observable(
        self,
        agents: AbstractAgentSet,
        name: str,
        fields: str | list[str] | None = None,
    ) -> ObservableAgentDataSet:
        """Track observable fields on agents using reactive dataset."""
        return self.create_dataset(
            ObservableAgentDataSet,
            name,
            agents,
            fields=fields,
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
