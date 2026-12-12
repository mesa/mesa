"""Helper classes for collecting statistics."""

from __future__ import annotations

import abc
import operator
from collections import Counter
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from mesa.agent import Agent
from mesa.agentset import AbstractAgentSet
from mesa.experimental.data_collection import BaseDataRecorder, DatasetConfig
from mesa.experimental.data_collection.snapshot import Schema, Snapshot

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

    def snapshot(self) -> Snapshot:
        """Return the current data as a snapshot that a recorder can keep."""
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
        self._schema = Schema(fields)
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

    def snapshot(self) -> Snapshot:
        """Return the current agent data as a snapshot, one row per agent."""
        self._check_closed()
        key = ("unique_id",)
        if self._use_dirty_flag:  # record the cached data, as .data returns it
            return Snapshot.from_rows(self._attributes, self.data, key, self._schema)
        rows = (self._collector(agent) for agent in self.agents)
        return Snapshot.from_values(self._attributes, rows, key, self._schema)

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

    def snapshot(self) -> Snapshot:
        """Return the current model data as a snapshot with one row."""
        return Snapshot.from_rows(self._attributes, [self.data], schema=self._schema)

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
        self._schema = Schema(self.fields)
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

    def snapshot(self, start: int = 0) -> Snapshot:
        """Return the rows from row index ``start`` onward as a snapshot.

        Args:
            start: the number of rows already seen

        Raises:
            RuntimeError: if the dataset has been closed

        """
        return Snapshot.from_rows(
            self.fields, self.get_rows_since(start), schema=self._schema
        )

    def close(self):
        """Close the data set."""
        self.rows = None

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


def _attribute_key(attribute_name: str) -> str:
    """Return the key under which an agent stores the dataset for an attribute."""
    return f"_mesa_numpy_{attribute_name}"


class NumpyAgentDataSet[A: Agent]:
    """A NumPy array data set for storing agent data.

    Uses swap-with-last removal to keep data contiguous, allowing views.

    Note:
        This class does not inherit from BaseDataSet because it doesn't
        use the attrgetter-based collection mechanism.

    """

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

    def snapshot(self) -> Snapshot:
        """Return a copy of the active agent data as a snapshot, one row per agent."""
        self._check_closed()
        n = self._n_active
        columns = {"agent_id": self._agent_ids[:n].copy()}
        for attr, j in self._attribute_to_index.items():
            columns[attr] = self._agent_data[:n, j].copy()
        return Snapshot(columns, key=("agent_id",))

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

    def record(
        self, recorder: BaseDataRecorder, configuration: DatasetConfig | None = None
    ) -> DataSet:
        """Record the collected data."""
        recorder.add_dataset(self, configuration=configuration)
        return self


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
