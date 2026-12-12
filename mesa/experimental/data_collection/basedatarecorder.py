"""BaseDataRecorder for the Custom Data Recorders.

Subclasses must implement:
    - _store_dataset_snapshot: Store a single dataset snapshot
    - _get_dataset_dataframe: Retrieve stored data as DataFrame
    - clear: Clear stored data
    - summary: Return collection status summary

The base class handles:
    - Observable subscription and signal handling
    - Collection interval management
    - Dataset configuration
    - Enable/disable logic


Key Design Principles:
    1. ABC-based design for custom storage backends
    2. Separation of concerns: BaseDataRecorder(owns config) vs CustomRecorder(owns storage)
    3. Observable-based collection
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from mesa.experimental.mesa_signals import ObservableSignals

if TYPE_CHECKING:
    from mesa import Model

    from .dataset import DataRegistry, DataSet


@dataclass
class DatasetConfig:
    """Configuration for dataset collection behavior.

    Attributes:
        interval: Collection frequency in time units
        start_time: First time to begin collection
        end_time: Last time to collect (None = collect forever)
        window_size: Max snapshots to keep (None = keep all, N = sliding window)
        enabled: Whether collection is active
        _next_collection: Next scheduled collection time (internal)

    Examples:
        # Collect every step from 0 to infinity
        DatasetConfig(interval=1, start_time=0)

        # Collect every 5 steps from 100 to 500
        DatasetConfig(interval=5, start_time=100, end_time=500)

        # Collect every step, keep only last 1000 snapshots
        DatasetConfig(interval=1, start_time=0, window_size=1000)

        # Warmup phase: skip first 100 steps, collect 100-200
        DatasetConfig(interval=1, start_time=100, end_time=200)
    """

    interval: int | float = 1
    start_time: int | float = 0
    end_time: int | float | None = None
    window_size: int | None = None
    enabled: bool = True
    _next_collection: int | float = 0

    def __post_init__(self):
        """Validate configuration."""
        if self.interval <= 0:
            raise ValueError(f"interval must be > 0, got {self.interval}")
        if self.start_time < 0:
            raise ValueError(f"start_time must be >= 0, got {self.start_time}")
        if self.end_time is not None and self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be > start_time ({self.start_time})"
            )
        if self.window_size is not None and self.window_size <= 0:
            raise ValueError(f"window_size must be > 0 or None, got {self.window_size}")

        self._next_collection = self.start_time

    def should_collect(self, current_time: float) -> bool:
        """Check if we should collect at this time.

        Args:
            current_time: The current simulation time

        Returns:
            True if collection should happen, False otherwise
        """
        if not self.enabled:
            return False

        # Before start time
        if current_time < self.start_time:
            return False

        # After end time
        if self.end_time is not None and current_time > self.end_time:
            return False

        # Not at scheduled time
        return not current_time < self._next_collection

    def update_next_collection(self, current_time: float) -> None:
        """Update the next collection time.

        Args:
            current_time: The current simulation time
        """
        self._next_collection = current_time + self.interval

        # Auto-disable if we've passed end_time
        if self.end_time is not None and self._next_collection > self.end_time:
            self.enabled = False


class BaseDataRecorder(ABC):
    """Base class for data recorders."""

    def __init__(
        self,
        model: Model,
        config: dict[str, DatasetConfig | dict[str, Any]] | None = None,
    ):
        """Initialize the recorder.

        Args:
            model: The model to observe.
            config: Config mapping dataset names to configuration.
                    Values can be dicts or DatasetConfig objects.
        """
        self.model = model
        self.registry: DataRegistry = getattr(model, "data_registry", None)

        if self.registry is None:
            raise AttributeError("Model must have a DataRegistry (model.data_registry)")

        if config is None:
            config = {}

        # Parse configuration
        self.configs: dict[str, DatasetConfig] = {}
        parsed: dict[str, DatasetConfig] = {}

        # # Load defaults from registry
        # for name in self.registry.datasets:
        #     self.configs[name] = DatasetConfig()

        # Override with user config
        if config:
            for name, user_cfg in config.items():
                if isinstance(user_cfg, DatasetConfig):
                    # Copy to ensure unique state
                    parsed[name] = copy.copy(user_cfg)
                    # Note: __post_init__ was already called when user created the object
                else:
                    # Update default dataclass fields from dict
                    parsed[name] = DatasetConfig(**user_cfg)
                    # for key, value in user_cfg.items():
                    #     if hasattr(current, key):
                    #         setattr(current, key, value)
                    # Re-validate
                    # current.__post_init__()

        # Check every dataset before any storage is created for it.
        for name in parsed:
            dataset = self.registry.datasets.get(name)
            if dataset is None:
                raise ValueError(
                    f"Dataset '{name}' is not in this model's data registry; "
                    "register it before recording it"
                )
            self._check_dataset(dataset)

        self.configs = parsed

        # Initialize storage for each dataset
        for name in self.configs:
            self._initialize_dataset_storage(name, self.registry.datasets[name])

        self._subscribe_to_model()

    def _subscribe_to_model(self) -> None:
        """Subscribe to model.time for automatic collection."""
        # Subscribe to time units observable
        self.model.observe("time", ObservableSignals.CHANGED, self._on_time_change)

    def _on_time_change(self, signal) -> None:
        """Handle time change signal."""
        current_time = signal.additional_kwargs.get("old")

        for name, config in self.configs.items():
            if not config.enabled or current_time < config._next_collection:
                continue

            dataset = self.registry.datasets[name]
            data_snapshot = dataset.data

            self._store_dataset_snapshot(name, current_time, data_snapshot)

            # Update next collection time (may auto-disable)
            config.update_next_collection(current_time)

    @abstractmethod
    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize storage for a specific dataset."""

    @abstractmethod
    def _store_dataset_snapshot(
        self, dataset_name: str, time: int | float, data: Any
    ) -> None:
        """Store a single snapshot of data."""

    def collect(self) -> None:
        """Manually trigger collection (for manual mode or testing).

        Normally you don't need to call this - it's handled via observables.
        But you can call it manually if needed.
        """
        current_time = self.model.time

        for name, config in self.configs.items():
            if not config.enabled:
                continue

            dataset = self.registry.datasets[name]
            data_snapshot = dataset.data
            self._store_dataset_snapshot(name, current_time, data_snapshot)
            if (current_time - config.start_time) % config.interval == 0:
                config.update_next_collection(current_time)

    def finalise(self) -> None:
        """Capture final snapshot at the end of a simulation run.

        This method should be called when the simulation ends to ensure the final
        state is recorded. It collects data for all
        enabled datasets at the current model time.

        Notes:
            - Respects enabled/disabled status of datasets
            - Does not update collection schedules
            - Safe to call multiple times (subsequent calls just re-capture current state)
            - Does not check if we're at a scheduled collection time
        """
        # FIXME: We might want to add explicit RUN_ENDED signal handling in the future,
        # but for now we can just call this method manually at the end of the run.
        self.collect()

    @abstractmethod
    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data."""

    def enable_dataset(self, dataset_name: str) -> None:
        """Enable collection for a dataset."""
        if dataset_name not in self.configs:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        self.configs[dataset_name].enabled = True

    def disable_dataset(self, dataset_name: str) -> None:
        """Disable collection for a dataset."""
        if dataset_name not in self.configs:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        self.configs[dataset_name].enabled = False

    def add_dataset(
        self, dataset: DataSet, configuration: DatasetConfig | None = None
    ) -> None:
        """Add a dataset to the collection.

        Args:
            dataset (DataSet): Dataset to record
            configuration (DatasetConfig|None): Configuration for recording the dataset

        Raises:
            ValueError: if the dataset is not in this model's data registry, or
                this recorder already records it.

        """
        name = dataset.name
        self._check_dataset(dataset)

        if configuration is None:
            configuration = DatasetConfig()

        self.configs[name] = copy.copy(configuration)
        self._initialize_dataset_storage(name, dataset)

    def _check_dataset(self, dataset: DataSet) -> None:
        """Refuse a dataset this recorder does not record, or already records.

        Every entry point goes through here (the config passed to the
        constructor, ``add_dataset`` and ``DataSet.record``), so all recorders
        agree on what is already being recorded.

        Args:
            dataset: the dataset this recorder wants to record.

        Raises:
            ValueError: if the dataset is not in this model's data registry, or
                this recorder already records it.
            RuntimeError: if the dataset has been closed.
        """
        if self.registry.datasets.get(dataset.name) is not dataset:
            raise ValueError(
                f"Dataset '{dataset.name}' is not in this model's data registry; "
                "register it before recording it"
            )
        check_closed = getattr(dataset, "_check_closed", None)
        if check_closed is not None:
            check_closed()
        if dataset.name in self.configs:
            raise ValueError(f"Dataset '{dataset.name}' is already being recorded")

    @abstractmethod
    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""

    def get_all_dataframes(self) -> dict[str, pd.DataFrame]:
        """Get DataFrames for all datasets."""
        return {name: self.get_table_dataframe(name) for name in self.configs}

    @abstractmethod
    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""

    # def __del__(self):
    #     """Cleanup when recorder is destroyed."""
    #     with contextlib.suppress(ValueError, KeyError):
    #         self.model.unobserve("time", ObservableSignals.CHANGE, self._on_time_change)
