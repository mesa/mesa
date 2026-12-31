"""BaseRecorder for the Custom Data Recorders.

Subclasses must implement:
    - _initialize_dataset_storage: Prepare storage for a dataset
    - _store_dataset_snapshot: Store a single snapshot in a dataset
    - _read_table: Return what is stored for a dataset as an Arrow table
    - clear: Clear stored data
    - summary: Return collection status summary

The base class handles:
    - Observable subscription and signal handling
    - Recording at the times of a Schedule
    - Enable/disable logic
    - Asking states for snapshots


Key Design Principles:
    1. ABC-based design for custom storage backends
    2. Separation of concerns: Schedule (when to record), BaseRecorder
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

from mesa.experimental.data_collection.schedule_times import (
    TIME_TOLERANCE,
    ScheduleTime,
    find_due_times,
    start_schedule,
)
from mesa.experimental.data_collection.snapshot import TIME_FIELD, Snapshot
from mesa.experimental.mesa_signals import ModelSignals, ObservableSignals
from mesa.time.events import Schedule, convert_to_schedule
from mesa.utils import WeakRef

if TYPE_CHECKING:
    from mesa import Model

    from .state import State


def check_dataset_name(name: str, used_names: Iterable[str] = ()) -> None:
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
        state_name: the name in ``model.states`` of the state that is recorded.
        schema: the schema of the last snapshot, to read the data without the model.
        schedule: when to record the state, or None to only record it by hand.
        repeat_unchanged: whether to record a time if nothing has changed.
        following: the first time of the schedule that hasn't been handled yet.
        enabled: whether recording is switched on.
        last_time: the time of the last stored snapshot, whether it was
            recorded by the schedule or by ``record_now()``.
        pending: snapshots taken when time was announced to advance, as
            ``(time, snapshot)`` pairs, that are stored once time has changed.
        pending_from: the model time at which ``pending`` was taken.
        following_before_pending: ``following`` before ``pending`` was taken, to
            go back to if ``pending`` is discarded.
        events_run: the model's number of events run when the last recording time
            was recorded, or None if none was. Used with ``repeat_unchanged=False``.
        events_run_before_pending: ``events_run`` before ``pending`` was taken.
    """

    state_name: str
    schema: pa.Schema
    schedule: Schedule | None
    repeat_unchanged: bool
    following: ScheduleTime
    enabled: bool = True
    last_time: float | None = None
    pending: list[tuple[float, Snapshot]] = field(default_factory=list)
    pending_from: float | None = None
    following_before_pending: ScheduleTime | None = None
    events_run: int | None = None
    events_run_before_pending: int | None = None


@dataclass(frozen=True)
class Dataset:
    """The recorded history of a state, as returned by ``recorder.record``.

    A dataset reads its data from the recorder, so it can be used during a run and
    always holds what has been recorded so far. It is empty until time first
    advances.

    A dataset doesn't keep the model in memory. You can still read it after the model
    is gone.

    Attributes:
        recorder: the recorder that stores the data.
        name: the name of the dataset, which is also the name of its file or table
            in a recorder that writes to files or a database.
    """

    recorder: BaseRecorder
    name: str

    @property
    def state(self) -> State:
        """The state that is recorded.

        Raises:
            RuntimeError: if the model is gone, because nothing else refers to it.
        """
        return self.recorder._get_state(self.name)

    @property
    def schedule(self) -> Schedule | None:
        """When the state is recorded, or None if it is only recorded by hand.

        If you gave no ``start``, the schedule has the time at which you called
        ``record`` as its start.
        """
        return self.recorder._recordings[self.name].schedule

    @property
    def repeat_unchanged(self) -> bool:
        """Whether a time is recorded if nothing has changed since the previous one."""
        return self.recorder._recordings[self.name].repeat_unchanged

    def to_arrow(self) -> pa.Table:
        """Return the recorded data as an Arrow table, with ``time`` as first column."""
        self.recorder._store_pending(self.name)
        return self.recorder._read_table(self.name)

    def to_pandas(self) -> pd.DataFrame:
        """Return the recorded data as a DataFrame, with ``time`` as first column."""
        return self.to_arrow().to_pandas()

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        """Let other libraries read the dataset, for example ``pl.DataFrame(dataset)``."""
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"Dataset({self.name!r}, {self.schedule}, "
            f"repeat_unchanged={self.repeat_unchanged})"
        )


class BaseRecorder(ABC):
    """Base class for data recorders."""

    def __init__(self, model: Model):
        """Initialize the recorder.

        Args:
            model: The model to observe.
        """
        self._model = WeakRef(model)
        # Keeps the model alive while it moves time, see _on_time_advancing
        self._advancing_model: Model | None = None
        self._recordings: dict[str, _Recording] = {}

        self._subscribe_to_model()

    @property
    def model(self) -> Model:
        """The model that is recorded.

        Raises:
            RuntimeError: if the model is gone, because nothing else refers to it.
        """
        model = self._model()
        if model is None:
            raise RuntimeError(
                "The model of this recorder no longer exists. Keep a reference to the "
                "model for as long as you want to run or record it."
            )
        return model

    def _get_state(self, name: str) -> State:
        """Return the state of a dataset."""
        return self.model.states[self._recordings[name].state_name]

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
        schedule: Schedule | float | None = 1,
        repeat_unchanged: bool = True,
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

        If the run is stopped between two recording times, nothing is recorded for
        the time of the stop. To keep that state too, call ``record_now()`` in a
        handler of the ``RUN_ENDED`` signal of the model.

        Args:
            state: the state to record
            name: the name of the dataset. Without one, it gets the name of the state.
            schedule: when to record the state. If you only need an interval, give
                the number, so ``5`` is the same as ``Schedule(interval=5)``. Without
                a ``start``, the first time is the current time. The default is every
                time unit. Use None to only record the state when you call
                ``record_now()``. If the interval is a function, use the time that it
                is given and not ``model.time``, because a recording time often lies
                between two events. It should not draw from ``model.random``, because
                recording then changes the results of the model.
            repeat_unchanged: what to do when several recording times fall between
                two events. The state doesn't change between events, so these times
                all have the same state. With True (the default) each of them is
                recorded, which gives a row for every recording time. With False
                only the first of them is recorded, and a row stands for the state
                from its time until the time of the next row. A recording time is
                then only recorded if an event has run since the previous recording,
                so a pause between two runs adds no row, and neither does stopping
                the model. A change made by hand while the model is paused is not
                recorded until an event has run. A field that holds a
                ``ContinuousValue`` does change between events, so while its rate
                isn't 0, every recording time is recorded.

        Returns:
            the recorded dataset

        Raises:
            TypeError: if ``schedule`` is not a Schedule, a number, or None, or the
                name is not a string
            ValueError: if the schedule starts in the past, ``repeat_unchanged`` is
                False without a schedule, the state is not one of the states of this
                model, the name can't be used, this recorder already has a dataset
                with this name, or there is already a file or table for it, see
                ``if_exists`` of the recorder
            RuntimeError: if the state or this recorder has been closed

        Examples:
            Record a state every 5 time units::

                wealth = recorder.record(wealth_state, schedule=5)
                model.run_for(100)
                model.stop()  # records time 100 too, because it is a multiple of 5
                wealth.to_pandas()

            Record the same state every day and every month::

                daily = recorder.record(wealth_state)
                monthly = recorder.record(wealth_state, name="monthly", schedule=30)

            Record every 5 time units, from time 100 up to and including 500::

                recorder.record(
                    wealth_state, schedule=Schedule(interval=5, start=100, end=500)
                )

            Record every time unit until time 10, and every 10 time units after
            that::

                def find_interval(model, time):
                    return 1 if time < 10 else 10

                recorder.record(wealth_state, schedule=Schedule(find_interval))

            Record a state only when you ask for it::

                peaks = recorder.record(wealth_state, name="peaks", schedule=None)
                model.run_until(31)
                recorder.record_now("peaks")
        """
        if schedule is None:
            if not repeat_unchanged:
                raise ValueError(
                    "repeat_unchanged=False needs a schedule. With schedule=None the "
                    "state is only recorded by record_now(), which always records it"
                )
            following = ScheduleTime(0, None)
        else:
            schedule = convert_to_schedule(schedule)
            schedule, following = start_schedule(schedule, self.model.time)

        self._check_state(state)
        if name is None:
            name = state.name
        check_dataset_name(name, self._recordings)
        self._initialize_dataset_storage(name, state)
        self._recordings[name] = _Recording(
            state.name,
            state.schema.insert(0, TIME_FIELD),
            schedule,
            repeat_unchanged,
            following,
        )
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
        model = self._model()
        if model is None:
            return
        model.unobserve("model", ModelSignals.TIME_ADVANCING, self._on_time_advancing)
        model.unobserve("model", ModelSignals.RUN_ENDED, self._on_run_ended)
        model.unobserve("time", ObservableSignals.CHANGED, self._on_time_changed)

    def _on_time_advancing(self, signal) -> None:
        """Take a snapshot for every recording time that time is about to pass.

        model.time still has its current value and all events at that time have
        run. No event happens before the new time, so the current state is the
        state at every recording time from now up to the new time. A snapshot is
        taken for each of them (or only while the state changes, see
        ``repeat_unchanged`` of ``record``).

        The snapshots are kept until time has actually changed, see
        ``_on_time_changed``. Another handler of this signal can still stop the
        model, and the run then ends at the current time without time moving
        on. The snapshots taken here are then discarded, see ``_on_run_ended``.
        They are also discarded if an error interrupts the run before time
        moves on, and time is later announced again from the same time.

        The recorder keeps the model alive until it is told that time has changed.
        If an error in another handler prevents that, only model.time can still
        tell whether the snapshots have to be stored.

        A field that holds a ContinuousValue is read at the recording time. A
        property computed from model.time is read at the current time, also for a
        snapshot under a later recording time.
        """
        current_time = self.model.time
        new_time = signal.additional_kwargs["new_time"]

        for name, recording in self._recordings.items():
            if recording.schedule is None:
                continue
            self._resolve_pending(name, recording)
            recording.pending_from = current_time
            recording.following_before_pending = recording.following
            recording.events_run_before_pending = recording.events_run

            # Also when nothing is recorded, so that disabling a dataset for a while
            # doesn't change the later recording times
            due, recording.following = find_due_times(
                recording.schedule,
                recording.following,
                current_time,
                new_time,
                self.model,
            )
            if not recording.enabled:
                continue
            for time in due:
                if not self._has_changed(name, recording):
                    break
                recording.pending.append(
                    (time, self._get_state(name).take_snapshot(time))
                )
                recording.events_run = self.model._events_run
        self._advancing_model = self.model

    def _on_time_changed(self, signal) -> None:
        """Store the snapshots taken before time changed."""
        for name, recording in self._recordings.items():
            self._resolve_pending(name, recording)
        self._advancing_model = None

    def _on_run_ended(self, signal) -> None:
        """Record the final state, if the run stopped at a recording time."""
        current_time = self.model.time

        for name, recording in self._recordings.items():
            self._resolve_pending(name, recording)
            if not recording.enabled or not self._has_changed(name, recording):
                continue
            # Earlier times are already handled. The next one isn't looked up, because
            # the run is over and an interval function may not have an answer for it.
            if recording.following.is_close_to(current_time):
                time = recording.following.time
                self._store(
                    name, recording, time, self._get_state(name).take_snapshot(time)
                )
                recording.events_run = self.model._events_run
        self._advancing_model = None

    def _has_changed(self, name: str, recording: _Recording) -> bool:
        """Return whether the state may have changed since the last recording.

        Only checked with ``repeat_unchanged=False``, where a recording time is
        only recorded if an event has run since the previous one, or if a
        ContinuousValue in the state has a rate. Otherwise the start of a run
        after a pause would count as a change, and add a row that a run without
        the pause doesn't have. A change made by hand during a pause is therefore
        not recorded until an event has run.
        """
        if recording.repeat_unchanged or recording.events_run is None:
            return True
        if self.model._events_run != recording.events_run:
            return True
        # Only a state with attributes as its fields can hold a ContinuousValue
        changes_between_events = getattr(
            self._get_state(name), "_changes_between_events", None
        )
        return changes_between_events is not None and changes_between_events()

    def _resolve_pending(self, name: str, recording: _Recording) -> None:
        """Keep pending snapshots only if the announced advance took place."""
        if recording.pending_from == self.model.time:
            # The advance didn't take place: the run ended at this time, or
            # an error interrupted it and time is announced again from here.
            recording.following = recording.following_before_pending
            recording.events_run = recording.events_run_before_pending
        else:
            for time, snapshot in recording.pending:
                self._store(name, recording, time, snapshot)
        recording.pending.clear()
        recording.pending_from = None

    def _store_pending(self, name: str) -> None:
        """Store what was taken before time changed, if the recorder wasn't told yet."""
        recording = self._recordings[name]
        # Without a model, time hasn't changed, see _on_time_advancing
        model = self._model()
        if model is not None and recording.pending_from != model.time:
            self._resolve_pending(name, recording)

    def _store(
        self, name: str, recording: _Recording, time: float, snapshot: Snapshot
    ) -> None:
        """Store a snapshot, replacing the last one if it has the same time."""
        self._store_dataset_snapshot(name, time, snapshot, recording.last_time == time)
        recording.last_time = time
        recording.schema = snapshot.schema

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
        """Record datasets now, whatever their schedule.

        Normally you don't need to call this, because states are recorded at the
        times of their schedule. A snapshot taken here doesn't change those times.
        If the schedule later records the same time, that replaces this snapshot, and
        a second ``record_now()`` at the same time also replaces it.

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
            self._store_pending(name)
            recording = self._recordings[name]
            if recording.enabled:
                time = self._align_time(recording, self.model.time)
                self._store(
                    name, recording, time, self._get_state(name).take_snapshot(time)
                )

    def _align_time(self, recording: _Recording, time: float) -> float:
        """Return the recording time that is the given time apart from rounding, if any.

        Otherwise ``time`` itself is returned. Used so that a snapshot taken by
        ``record_now()`` at, say, 0.30000000000000004 has the same time as the
        recording time 0.3, and replaces it or is replaced by it.
        """
        if recording.following.is_close_to(time):
            return recording.following.time
        last_time = recording.last_time
        if last_time is not None and abs(last_time - time) <= TIME_TOLERANCE:
            return last_time
        return time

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

    def _get_schema(self, name: str) -> pa.Schema:
        """Return the schema of a dataset, with ``time`` as first column."""
        # Without the model, a type that only another recording has seen isn't known
        if self._model() is None:
            return self._recordings[name].schema
        return self._get_state(name).schema.insert(0, TIME_FIELD)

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
            return pa.Table.from_batches([], schema=self._get_schema(name))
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
