"""BaseRecorder for the Custom Data Recorders.

Subclasses must implement:
    - _initialize_dataset_storage: Prepare storage for a dataset
    - _store_dataset_snapshot: Store a single snapshot in a dataset
    - _read_table: Return what is stored for a dataset as an Arrow table
    - clear: Clear stored data
    - summary: Return collection status summary

The base class handles:
    - Observable subscription and signal handling
    - Recording at the times a RecordingPolicy gives
    - Enable/disable logic
    - Asking states for snapshots


Key Design Principles:
    1. ABC-based design for custom storage backends
    2. Separation of concerns: RecordingPolicy (when to record), BaseRecorder
       (what has been recorded) and CustomRecorder (storage)
    3. Observable-based collection

A state describes what can be observed, and a dataset is its recorded history. A
snapshot is a ``pyarrow.RecordBatch`` whose first column is ``time``. All
recorders store the same snapshots, so their datasets agree.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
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

    from .state import State


def _check_dataset_name(name: str, used_names: Iterable[str]) -> None:
    """Raise if a recorder can't use this name for a new dataset.

    Depending on the recorder, the name of a dataset is also the name of a file, a
    folder or a table in a database, on any operating system. The rule is the same
    for every recorder, so you can switch to another recorder without having to
    change names:

    - A name consists of letters (of any language), digits, spaces, ``_`` and
      ``-``. It starts and ends with a letter, a digit or ``_``. So it can't point
      to another folder, and has no characters that Windows doesn't allow in the
      name of a file.
    - It doesn't start with ``sqlite_``, which SQLite keeps for itself.
    - It differs from the other names in more than upper and lower case, because
      SQLite, and usually Windows and macOS too, treat such names as the same.

    Args:
        name: the name to check
        used_names: the names of the datasets that the recorder already has

    Raises:
        TypeError: if the name is not a string
        ValueError: if the name breaks one of the rules, or is already used
    """
    if not isinstance(name, str):
        raise TypeError(f"the name of a dataset must be a string, got {name!r}")
    if not re.fullmatch(r"\w([\w -]*\w)?", name) or name.lower().startswith("sqlite_"):
        raise ValueError(
            f"{name!r} can't be the name of a dataset. Use letters, digits, spaces, "
            "'_' and '-', start and end with a letter, a digit or '_', and don't "
            "start with 'sqlite_'. Give the dataset another name with the name "
            "argument of record"
        )
    for used_name in used_names:
        if name.casefold() == used_name.casefold():
            reason = (
                ""
                if name == used_name
                else f", which only differs in case from {name!r}"
            )
            raise ValueError(
                f"This recorder already has a dataset named '{used_name}'{reason}. "
                "Give the new dataset another name with the name argument of record"
            )


@dataclass
class _Recording:
    """What a recorder keeps for one recorded dataset.

    Attributes:
        state: the state that is recorded.
        policy: when to record the state.
        enabled: whether recording is switched on.
        last_grid_time: the last grid time of the policy that was recorded.
        last_time: the time of the last stored snapshot, whether it was
            recorded on the policy's grid or by ``record_now()``.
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

    state: State
    policy: RecordingPolicy
    enabled: bool = True
    last_grid_time: float | None = None
    last_time: float | None = None
    pending: list[tuple[float, Snapshot]] = field(default_factory=list)
    pending_from: float | None = None
    last_grid_time_before_pending: float | None = None
    events_run: int | None = None
    events_run_before_pending: int | None = None


@dataclass(frozen=True)
class Dataset:
    """The recorded history of a state, as returned by ``recorder.record``.

    A dataset reads its data from the recorder, so it can be used during a run and
    always holds what has been recorded so far. It is empty until time first
    advances.

    A dataset keeps its recorder in memory, and with it the model and all its
    agents. If you do many runs and only need the data, keep the result of
    ``to_pandas()`` or ``to_arrow()`` instead of the dataset.

    Attributes:
        recorder: the recorder that stores the data.
        name: the name of the dataset, which is also the name of its file or table
            in a recorder that writes to files or a database.
    """

    recorder: BaseRecorder
    name: str

    @property
    def state(self) -> State:
        """The state that is recorded."""
        return self.recorder._recordings[self.name].state

    @property
    def policy(self) -> RecordingPolicy:
        """When the state is recorded."""
        return self.recorder._recordings[self.name].policy

    def to_arrow(self) -> pa.Table:
        """Return the recorded data as an Arrow table, with ``time`` as first column."""
        return self.recorder._read_table(self.name)

    def to_pandas(self) -> pd.DataFrame:
        """Return the recorded data as a DataFrame, with ``time`` as first column."""
        return self.to_arrow().to_pandas()

    def __repr__(self) -> str:
        """Return string representation."""
        return f"Dataset({self.name!r}, {self.policy})"


class BaseRecorder(ABC):
    """Base class for data recorders."""

    def __init__(self, model: Model):
        """Initialize the recorder.

        Args:
            model: The model to observe.
        """
        self.model = model
        self._recordings: dict[str, _Recording] = {}

        # Append-only states (TableState): rows recorded so far per dataset
        self._rows_recorded: dict[str, int] = {}

        self._subscribe_to_model()

    @property
    def datasets(self) -> MappingProxyType[str, Dataset]:
        """The recorded datasets by name. Read-only, use :meth:`record` to add one."""
        return MappingProxyType(
            {name: Dataset(self, name) for name in self._recordings}
        )

    def record(
        self,
        state: State,
        *,
        name: str | None = None,
        policy: RecordingPolicy | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Record a state from now on, and return the dataset with its history.

        A state can be recorded more than once, for example every day and every
        month. Each recording gives its own dataset, which needs its own name.

        The name of a dataset can have letters, digits, spaces, ``_`` and ``-``. It
        starts and ends with a letter, a digit or ``_``, and doesn't start with
        ``sqlite_``. Two names in one recorder can't differ only in upper and lower
        case. Some recorders use the name for a file or a table, but the rule is the
        same for all of them, so you can switch to another recorder without changing
        names.

        Args:
            state: the state to record
            name: the name of the dataset. Without one, it gets the name of the state.
            policy: when to record the state. A policy can be shared by several
                states.
            **kwargs: the arguments of a :class:`RecordingPolicy`, such as
                ``interval``, to use instead of ``policy``. Without a policy or
                arguments, the state is recorded every time unit from time 0.

        Returns:
            the recorded dataset

        Raises:
            TypeError: if both a policy and arguments for one are given,
                ``policy`` is not a RecordingPolicy, or the name is not a string
            ValueError: if the state is not one of the states of this model, the
                name can't be used, this recorder already has a dataset with
                this name, or there is already a file or table for it, see
                ``if_exists`` of the recorder
            RuntimeError: if the state or this recorder has been closed

        Examples:
            Record a state every 5 time units::

                wealth = recorder.record(wealth_state, interval=5)
                model.run_for(100)
                model.stop()  # also records the final state, at time 100
                wealth.to_pandas()

            Record the same state every day and every month::

                daily = recorder.record(wealth_state)
                monthly = recorder.record(wealth_state, name="monthly", interval=30)

            Share one policy::

                weekly = RecordingPolicy(interval=7)
                recorder.record(economy_state, policy=weekly)
                recorder.record(wealth_state, policy=weekly)

            Record a state only when you ask for it::

                peaks = recorder.record(wealth_state, name="peaks", interval=None)
                model.run_until(31)
                recorder.record_now("peaks")
        """
        if policy is None:
            policy = RecordingPolicy(**kwargs)
        elif kwargs:
            raise TypeError(
                f"give either a policy or arguments for one, got a policy and "
                f"{', '.join(kwargs)}"
            )
        elif not isinstance(policy, RecordingPolicy):
            raise TypeError(f"policy must be a RecordingPolicy, got {policy!r}")

        self._check_state(state)
        if name is None:
            name = state.name
        _check_dataset_name(name, self._recordings)
        self._initialize_dataset_storage(name, state)
        self._recordings[name] = _Recording(state, policy)
        return Dataset(self, name)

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
        time. Rows added to a table state after the last recorded one are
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
        """Store the rows of a table state that no snapshot holds yet.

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
        if not self._is_append_only(recording.state):
            return
        policy = recording.policy
        if policy.interval is None:  # only recorded by record_now()
            return
        # as with record_now(), a time within rounding of a recording time gets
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
        """Return a snapshot of a state at the given time.

        An append-only state (TableState) only gives the rows that are not
        yet in a stored or pending snapshot.
        """
        recording = self._recordings[name]
        state = recording.state
        if self._is_append_only(state):
            recorded = self._rows_recorded.get(name, 0) + sum(
                snapshot.num_rows for _, snapshot in recording.pending
            )
            return state.take_snapshot(time, since=recorded)
        return state.take_snapshot(time)

    def _store(
        self, name: str, recording: _Recording, time: float, snapshot: Snapshot
    ) -> None:
        """Store a snapshot, replacing the last one if it has the same time.

        Appended rows are never replaced: an append-only state only gives the
        rows that are new, so replacing would lose the rows stored before.
        """
        append_only = self._is_append_only(recording.state)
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
    def _is_append_only(state: Any) -> bool:
        """Return whether rows are only ever added to the state.

        Such a state (e.g., a TableState) defines ``get_rows_since``, and
        its ``take_snapshot`` takes the number of rows already recorded. The
        method is looked up on the type, so only state classes that define
        it qualify (not, e.g., objects with dynamic attributes such as mocks).
        """
        return getattr(type(state), "get_rows_since", None) is not None

    @abstractmethod
    def _initialize_dataset_storage(self, dataset_name: str, state: Any) -> None:
        """Initialize the storage for the dataset of a state."""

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
                paths (the observable-driven one and manual ``record_now()``)
                whenever two snapshots land on the same ``time``.
        """

    def record_now(self, names: str | Iterable[str] | None = None) -> None:
        """Record datasets now, whatever their policy.

        Normally you don't need to call this, because states are recorded at the
        times their policy gives. A snapshot taken here doesn't change those times.
        If a policy later records the same time, it replaces this snapshot, and a
        second ``record_now()`` at the same time also replaces it.

        Args:
            names: the name of the dataset to record, or several names. Without
                it, every dataset is recorded. A dataset that is disabled is
                skipped, also if you name it.

        Raises:
            KeyError: if this recorder has no dataset with one of the names.
                Nothing is recorded then.

        Examples:
            Record one, some or all datasets::

                recorder.record_now("wealth")
                recorder.record_now(["wealth", "economy"])
                recorder.record_now()
        """
        if names is None:
            names = self._recordings
        elif isinstance(names, str):
            names = [names]
        else:
            names = list(names)
        for name in names:
            if name not in self._recordings:
                raise KeyError(f"Dataset '{name}' not found")

        for name in names:
            recording = self._recordings[name]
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

    def _check_state(self, state: State) -> None:
        """Refuse a state that can't be recorded."""
        name = state.name
        if self.model.states.get(name) is not state:
            raise ValueError(
                f"State '{name}' is not one of the states of this model; add it to "
                "model.states before recording it"
            )
        if not callable(getattr(state, "take_snapshot", None)):
            raise TypeError(
                f"State '{name}' has no take_snapshot method, so it can't be recorded"
            )
        check_closed = getattr(state, "_check_closed", None)
        if check_closed is not None:
            check_closed()

    @abstractmethod
    def _read_table(self, name: str) -> pa.Table:
        """Return what is stored for a dataset."""

    def _to_table(self, name: str, snapshots: list[Snapshot]) -> pa.Table:
        """Return the stored snapshots of a dataset as one table.

        A column that was missing in early snapshots has the null type there,
        and gets the type of the later snapshots. Without snapshots, the table
        still has the columns of the state.
        """
        if not snapshots:
            schema = self._recordings[name].state.schema.insert(0, TIME_FIELD)
            return pa.Table.from_batches([], schema=schema)
        return _concat_snapshots(snapshots)

    @abstractmethod
    def summary(self) -> dict[str, Any]:
        """Get collection status summary."""

    # def __del__(self):
    #     """Cleanup when recorder is destroyed."""
    #     with contextlib.suppress(ValueError, KeyError):
    #         self.model.unobserve("model", ModelSignals.TIME_ADVANCING, self._on_time_advancing)


def _concat_snapshots(snapshots: list[Snapshot]) -> pa.Table:
    """Join snapshots into one table.

    Snapshots of one state only differ in type where a column changed from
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
