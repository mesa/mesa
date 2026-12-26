"""BaseDataRecorder for the Custom Data Recorders.

Subclasses must implement:
    - _initialize_dataset_storage: Prepare storage for a dataset
    - _store_dataset_snapshot: Store a single dataset snapshot
    - get_table_dataframe: Retrieve stored data as DataFrame
    - clear: Clear stored data
    - summary: Return collection status summary

The base class handles:
    - Observable subscription and signal handling
    - Recording at the times a RecordingPolicy gives
    - Enable/disable logic
    - Asking datasets for snapshots


Key Design Principles:
    1. ABC-based design for custom storage backends
    2. Separation of concerns: RecordingPolicy (when to record), BaseDataRecorder
       (what has been recorded) and CustomRecorder (storage)
    3. Observable-based collection

A snapshot is a ``pyarrow.RecordBatch`` whose first column is ``time``. All
recorders store the same snapshots, so their DataFrames agree.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa

from mesa.experimental.data_collection.recording_policy import RecordingPolicy
from mesa.experimental.data_collection.snapshot import TIME_FIELD, Snapshot
from mesa.experimental.mesa_signals import ModelSignals, ObservableSignals

if TYPE_CHECKING:
    from mesa import Model

    from .dataset import DataRegistry, DataSet


@dataclass
class _Recording:
    """What a recorder keeps for one recorded dataset.

    Attributes:
        policy: when to record the dataset.
        enabled: whether recording is switched on.
        last_grid_time: the last grid time of the policy that was recorded.
        last_time: the time of the last stored snapshot, whether it was
            recorded on the policy's grid or by ``collect()``.
        pending: snapshots taken when time was announced to advance, as
            ``(time, snapshot)`` pairs, that are stored once time has changed.
        pending_from: the model time at which ``pending`` was taken.
        last_grid_time_before_pending: ``last_grid_time`` before ``pending``
            was taken, to go back to if ``pending`` is discarded.
        events_run: the model's number of events run when the last grid time
            was recorded, or None if none was. Used with
            ``RecordingPolicy.repeat_unchanged=False``.
        events_run_before_pending: ``events_run`` before ``pending`` was taken.
    """

    policy: RecordingPolicy
    enabled: bool = True
    last_grid_time: float | None = None
    last_time: float | None = None
    pending: list[tuple[float, Snapshot]] = field(default_factory=list)
    pending_from: float | None = None
    last_grid_time_before_pending: float | None = None
    events_run: int | None = None
    events_run_before_pending: int | None = None


def _to_policy(value: RecordingPolicy | dict[str, Any] | None) -> RecordingPolicy:
    """Return a RecordingPolicy from a policy, a dict of its arguments, or None.

    Raises:
        TypeError: if ``value`` is none of these.
    """
    if value is None:
        return RecordingPolicy()
    if isinstance(value, RecordingPolicy):
        return value
    if isinstance(value, dict):
        return RecordingPolicy(**value)
    raise TypeError(
        f"a recording policy must be a RecordingPolicy or a dict, got {value!r}"
    )


class BaseDataRecorder(ABC):
    """Base class for data recorders."""

    def __init__(
        self,
        model: Model,
        config: dict[str, RecordingPolicy | dict[str, Any]] | None = None,
    ):
        """Initialize the recorder.

        Args:
            model: The model to observe.
            config: Mapping of dataset names to the policy for recording them.
                A value can be a RecordingPolicy, or a dict of the arguments of
                one.
        """
        self.model = model
        self.registry: DataRegistry = getattr(model, "data_registry", None)

        if self.registry is None:
            raise AttributeError("Model must have a DataRegistry (model.data_registry)")

        recordings: dict[str, _Recording] = {}
        for name, value in (config or {}).items():
            recordings[name] = _Recording(_to_policy(value))

        # Check every dataset before any storage is created for it.
        self._recordings: dict[str, _Recording] = {}
        for name in recordings:
            dataset = self.registry.datasets.get(name)
            if dataset is None:
                raise ValueError(
                    f"Dataset '{name}' is not in this model's data registry; "
                    "register it before recording it"
                )
            self._check_dataset(dataset)

        self._recordings = recordings

        # Initialize storage for each dataset
        for name in self._recordings:
            self._initialize_dataset_storage(name, self.registry.datasets[name])

        # Append-only datasets (TableDataSet): rows recorded so far per dataset
        self._rows_recorded: dict[str, int] = {}

        self._subscribe_to_model()

    @property
    def policies(self) -> MappingProxyType[str, RecordingPolicy]:
        """The recording policy of each recorded dataset, by dataset name.

        Read-only: a policy is set when a dataset is added to the recorder.
        """
        return MappingProxyType(
            {name: rec.policy for name, rec in self._recordings.items()}
        )

    def _subscribe_to_model(self) -> None:
        """Subscribe to the model for automatic collection."""
        self.model.observe(
            "model", ModelSignals.TIME_ADVANCING, self._on_time_advancing
        )
        self.model.observe("model", ModelSignals.RUN_ENDED, self._on_run_ended)
        self.model.observe("time", ObservableSignals.CHANGED, self._on_time_changed)

    def _unsubscribe_from_model(self) -> None:
        """Stop collecting automatically."""
        self.model.unobserve(
            "model", ModelSignals.TIME_ADVANCING, self._on_time_advancing
        )
        self.model.unobserve("model", ModelSignals.RUN_ENDED, self._on_run_ended)
        self.model.unobserve("time", ObservableSignals.CHANGED, self._on_time_changed)

    def _on_time_advancing(self, signal) -> None:
        """Take a snapshot for every grid time that time is about to pass.

        model.time still has its current value and all events at that time have
        run. No event happens before the new time, so the current state is the
        state at every grid time from now up to the new time. A snapshot is
        taken for each of them (or only the first, see
        ``RecordingPolicy.repeat_unchanged``).

        The snapshots are kept until time has actually changed, see
        ``_on_time_changed``. Another handler of this signal can still stop the
        model, and the run then ends at the current time without time moving
        on. The snapshots taken here are then discarded, see ``_on_run_ended``.
        They are also discarded if an error interrupts the run before time
        moves on, and time is later announced again from the same time.

        A state computed from model.time, such as a ContinuousState, is read at
        the current time, also for a snapshot under a later grid time.
        """
        current_time = self.model.time
        new_time = signal.additional_kwargs["new_time"]

        for name, recording in self._recordings.items():
            if not recording.enabled:
                continue
            self._resolve_pending(name, recording)
            recording.pending_from = current_time
            recording.last_grid_time_before_pending = recording.last_grid_time
            recording.events_run_before_pending = recording.events_run

            if not self._has_changed(recording):
                continue
            for time in recording.policy.find_due_times(
                recording.last_grid_time, current_time, new_time
            ):
                recording.pending.append((time, self._take_snapshot(name, time)))
                recording.last_grid_time = time
                recording.events_run = self.model._events_run

    def _on_time_changed(self, signal) -> None:
        """Store the snapshots taken before time changed."""
        for name, recording in self._recordings.items():
            self._resolve_pending(name, recording)

    def _on_run_ended(self, signal) -> None:
        """Record the final state, and any table rows that came after it.

        The state gets a snapshot when the time the run stopped at is a grid
        time. Rows added to a table dataset after the last recorded one are
        kept as well, under the time the run stopped at, see
        ``_store_remaining_rows``.
        """
        current_time = self.model.time

        for name, recording in self._recordings.items():
            self._resolve_pending(name, recording)
            if not recording.enabled:
                continue
            if self._has_changed(recording):
                for time in recording.policy.find_due_times(
                    recording.last_grid_time,
                    current_time,
                    current_time,
                    include_new_time=True,
                ):
                    self._store(name, recording, time, self._take_snapshot(name, time))
                    recording.last_grid_time = time
                    recording.events_run = self.model._events_run
            self._store_remaining_rows(name, recording, current_time)

    def _store_remaining_rows(
        self, name: str, recording: _Recording, current_time: float
    ) -> None:
        """Store the rows of a table dataset that no snapshot holds yet.

        A row is something that happened, so it isn't lost because the run
        ended between two recording times. The rows get the time the run
        stopped at, whatever the interval and ``repeat_unchanged`` say. They are
        not stored if the run stopped before ``start_time`` or after
        ``end_time``.

        Args:
            name: name of the dataset.
            recording: the recording of that dataset.
            current_time: the time the run stopped at.
        """
        if not self._is_append_only(self.registry.datasets[name]):
            return
        policy = recording.policy
        # as with collect(), a time within rounding of a recording time gets
        # that recording time
        time = policy._align_time(current_time)
        if time < policy.start_time:
            return
        if policy.end_time is not None and time > policy.end_time:
            return
        snapshot = self._take_snapshot(name, time)
        if snapshot.num_rows:
            self._store(name, recording, time, snapshot)

    def _has_changed(self, recording: _Recording) -> bool:
        """Return whether the state may have changed since the last recording.

        Only checked with ``repeat_unchanged=False``, where a recording time is
        only recorded if an event has run since the previous one. Otherwise the
        start of a run after a pause would count as a change, and add a row
        that a run without the pause doesn't have. A change made by hand during
        a pause is therefore not recorded until an event has run.
        """
        if recording.policy.repeat_unchanged or recording.events_run is None:
            return True
        return self.model._events_run != recording.events_run

    def _resolve_pending(self, name: str, recording: _Recording) -> None:
        """Keep pending snapshots only if the announced advance took place."""
        if recording.pending_from == self.model.time:
            # The advance didn't take place: the run ended at this time, or
            # an error interrupted it and time is announced again from here.
            recording.last_grid_time = recording.last_grid_time_before_pending
            recording.events_run = recording.events_run_before_pending
        else:
            for time, snapshot in recording.pending:
                self._store(name, recording, time, snapshot)
        recording.pending.clear()
        recording.pending_from = None

    def _take_snapshot(self, name: str, time: float) -> Snapshot:
        """Return a snapshot of a dataset at the given time.

        An append-only dataset (TableDataSet) only gives the rows that are not
        yet in a stored or pending snapshot.
        """
        dataset = self.registry.datasets[name]
        if self._is_append_only(dataset):
            recorded = self._rows_recorded.get(name, 0) + sum(
                snapshot.num_rows for _, snapshot in self._recordings[name].pending
            )
            return dataset.take_snapshot(time, since=recorded)
        return dataset.take_snapshot(time)

    def _store(
        self, name: str, recording: _Recording, time: float, snapshot: Snapshot
    ) -> None:
        """Store a snapshot, replacing the last one if it has the same time.

        Appended rows are never replaced: an append-only dataset only gives the
        rows that are new, so replacing would lose the rows stored before.
        """
        append_only = self._is_append_only(self.registry.datasets[name])
        is_overwrite = recording.last_time == time and not append_only
        self._store_dataset_snapshot(name, time, snapshot, is_overwrite)
        recording.last_time = time
        if append_only:
            # Only counted once stored, so rows a failed store didn't keep are
            # included again in the next snapshot.
            self._rows_recorded[name] = (
                self._rows_recorded.get(name, 0) + snapshot.num_rows
            )

    @staticmethod
    def _is_append_only(dataset: Any) -> bool:
        """Return whether rows are only ever added to the dataset.

        Such a dataset (e.g., a TableDataSet) defines ``get_rows_since``, and
        its ``take_snapshot`` takes the number of rows already recorded. The
        method is looked up on the type, so only dataset classes that define
        it qualify (not, e.g., objects with dynamic attributes such as mocks).
        """
        return getattr(type(dataset), "get_rows_since", None) is not None

    @abstractmethod
    def _initialize_dataset_storage(self, dataset_name: str, dataset: Any) -> None:
        """Initialize storage for a specific dataset."""

    @abstractmethod
    def _store_dataset_snapshot(
        self,
        dataset_name: str,
        time: int | float,
        snapshot: Snapshot,
        is_overwrite: bool = False,
    ) -> None:
        """Store a single snapshot.

        Args:
            dataset_name: Name of the dataset being stored.
            time: Simulation time of this snapshot.
            snapshot: The snapshot to store, with ``time`` as its first column.
            is_overwrite: If True, replace the most recently stored
                snapshot for this dataset instead of appending a new one.
                Every concrete recorder gets this from both collection
                paths (the observable-driven one and manual ``collect()``)
                whenever two snapshots land on the same ``time``.
        """

    def collect(self) -> None:
        """Record every enabled dataset now, whatever its policy.

        Normally you don't need to call this, because datasets are recorded at
        the times their policy gives. A snapshot taken here doesn't change those
        times. If a policy later records the same time, it replaces this
        snapshot, and a second ``collect()`` at the same time also replaces it.
        """
        for name, recording in self._recordings.items():
            if recording.enabled:
                # a time within rounding of a grid time gets that grid time, so
                # the two replace each other
                time = recording.policy._align_time(self.model.time)
                self._store(name, recording, time, self._take_snapshot(name, time))

    @abstractmethod
    def clear(self, dataset_name: str | None = None) -> None:
        """Clear stored data."""

    def enable_dataset(self, dataset_name: str) -> None:
        """Enable collection for a dataset."""
        if dataset_name not in self._recordings:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        self._recordings[dataset_name].enabled = True

    def disable_dataset(self, dataset_name: str) -> None:
        """Disable collection for a dataset."""
        if dataset_name not in self._recordings:
            raise KeyError(f"Dataset '{dataset_name}' not found")
        self._recordings[dataset_name].enabled = False

    def add_dataset(
        self,
        dataset: DataSet,
        policy: RecordingPolicy | dict[str, Any] | None = None,
    ) -> None:
        """Add a dataset to the collection.

        Args:
            dataset (DataSet): Dataset to record
            policy (RecordingPolicy|dict|None): When to record the dataset, as a
                RecordingPolicy or a dict of the arguments of one. Without one,
                the dataset is recorded every time unit from time 0.

        Raises:
            ValueError: if the dataset is not in this model's data registry, or
                this recorder already records it.

        """
        name = dataset.name
        self._check_dataset(dataset)

        recording = _Recording(_to_policy(policy))
        self._initialize_dataset_storage(name, dataset)
        self._recordings[name] = recording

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
        if not callable(getattr(dataset, "take_snapshot", None)):
            raise TypeError(
                f"Dataset '{dataset.name}' has no take_snapshot method, so it "
                "can't be recorded"
            )
        check_closed = getattr(dataset, "_check_closed", None)
        if check_closed is not None:
            check_closed()
        if dataset.name in self._recordings:
            raise ValueError(f"Dataset '{dataset.name}' is already being recorded")

    @abstractmethod
    def get_table_dataframe(self, name: str) -> pd.DataFrame:
        """Convert stored data to pandas DataFrame."""

    def get_all_dataframes(self) -> dict[str, pd.DataFrame]:
        """Get DataFrames for all datasets."""
        return {name: self.get_table_dataframe(name) for name in self._recordings}

    def _to_dataframe(self, name: str, snapshots: list[Snapshot]) -> pd.DataFrame:
        """Return the stored snapshots of a dataset as one DataFrame.

        A column that was missing in early snapshots has the null type there,
        and gets the type of the later snapshots. Without snapshots, the
        DataFrame still has the dataset's columns.
        """
        if not snapshots:
            dataset = self.registry.datasets[name]
            schema = dataset.schema.insert(0, TIME_FIELD)
            return pa.Table.from_batches([], schema=schema).to_pandas()
        return _concat_snapshots(snapshots).to_pandas()

    @abstractmethod
    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""

    # def __del__(self):
    #     """Cleanup when recorder is destroyed."""
    #     with contextlib.suppress(ValueError, KeyError):
    #         self.model.unobserve("model", ModelSignals.TIME_ADVANCING, self._on_time_advancing)


def _concat_snapshots(snapshots: list[Snapshot]) -> pa.Table:
    """Join snapshots into one table.

    Snapshots of one dataset only differ in type where a column changed from
    the null type to its real type, which ``promote_options="default"`` allows.
    """
    groups: list[list[Snapshot]] = []
    for snapshot in snapshots:
        if groups and groups[-1][-1].schema == snapshot.schema:
            groups[-1].append(snapshot)
        else:
            groups.append([snapshot])
    tables = [pa.Table.from_batches(group) for group in groups]
    if len(tables) == 1:
        return tables[0]
    return pa.concat_tables(tables, promote_options="default")
