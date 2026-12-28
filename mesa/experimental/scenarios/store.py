"""Storage for parameter sweeps."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pandas as pd

from mesa.experimental.scenarios.exceptions import (
    ScenarioAbortedException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
)

if TYPE_CHECKING:
    from mesa.experimental.scenarios.exceptions import FailureInfo
    from mesa.experimental.scenarios.runner import RunConfiguration
    from mesa.experimental.scenarios.scenario import Scenario


class Status(Enum):
    """Enumeration for scenario run status."""

    PENDING = "PENDING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class RunId:
    """Identifier for a specific scenario replication combination."""

    scenario_id: int
    replication_id: int


ID_COLUMNS = tuple(field.name for field in fields(RunId))
"""The columns that identify a run in stored outputs."""


@dataclass
class RunRecord:
    """All state associated with a single run."""

    scenario: Scenario
    status: Status = Status.PENDING
    output: dict[str, pd.DataFrame] | None = None
    failure: FailureInfo | None = None


def _same_config_value(stored: Any, current: Any) -> bool:
    """Return whether two described config values are the same, including type.

    ``1 == 1.0`` and ``True == 1`` in Python, but a model can treat those
    values differently. Nested dicts and lists are compared the same way.
    """
    if type(stored) is not type(current):
        return False
    if isinstance(stored, dict):
        if stored.keys() != current.keys():
            return False
        return all(_same_config_value(stored[key], current[key]) for key in stored)
    if isinstance(stored, list):
        if len(stored) != len(current):
            return False
        return all(
            _same_config_value(left, right)
            for left, right in zip(stored, current, strict=True)
        )
    return stored == current


def check_same_config(stored: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise if a store with runs of one config is used with another config.

    Args:
        stored: ``RunConfiguration.describe()`` of the config of the sweep.
        current: ``RunConfiguration.describe()`` of the config to use now.

    Raises:
        ValueError: if the two differ.
    """
    differences = [
        f"{name} was {stored.get(name)!r} and is now {current.get(name)!r}"
        for name in {**stored, **current}
        if not _same_config_value(stored.get(name), current.get(name))
    ]
    if differences:
        raise ValueError(
            "a store can only hold the results of one config, but "
            + "; ".join(differences)
        )


@runtime_checkable
class Writer(Protocol):
    """Worker-side handle that produces references.

    Picklable; carries only configuration, never the store's durable record.
    This is the ONLY store capability a worker receives.
    """

    def to_reference(self, run_id: RunId, outcome: dict) -> Reference:
        """Persist a run's outcome and return a reference to it."""
        ...


@runtime_checkable
class Store(Protocol):
    """The Store interface."""

    def writer(self) -> Writer:
        """Return the pickleable, write-only handle to hand to workers."""
        ...

    def retrieve_output(self, run_id: RunId) -> dict[str, pd.DataFrame]:
        """Resolve a reference back to its outcome.

        The returned dict's keys are not guaranteed to be exactly the output
        names this run wrote: an implementation that cannot durably record
        per-run output membership (e.g., DiskStore, which infers membership
        from whichever output subdirectories exist anywhere in the store) may
        return a superset — every output name known to the store, with an
        empty frame standing in for one this run never wrote to. That empty
        frame is then indistinguishable from a run that legitimately wrote a
        valid zero-row batch to that output on purpose. A caller that needs
        to tell the two apart must not rely on this method alone.
        """
        ...

    def write_scenarios(
        self, scenarios: list[Scenario], config: RunConfiguration
    ) -> None:
        """Record the full ensemble of scenarios before dispatch.

        It is critical that this method is called prior to executing any runs, because mark_succeeded and mark_failed
        will check against the registered runs.

        ``config`` is the ``RunConfiguration`` that will actually execute these
        scenarios. Implementations that record provenance (e.g. ``DiskStore``)
        derive it from this object rather than from a separately supplied model
        class, so recorded provenance can never diverge from the config that
        actually ran.

        """
        ...

    def read_scenarios(self) -> list[Scenario]:
        """Return the recorded scenarios."""
        ...

    def start_session(self, config: RunConfiguration) -> None:
        """Prepare the store for resuming a sweep, before any run is repeated.

        Raises a ``ValueError``, without changing the store, if ``config``
        differs from the one the sweep was started with (see
        ``check_same_config``). A store that can lose the data of runs that
        succeeded should mark those runs as pending here.
        """
        ...

    def mark_pending(self, run_id: RunId) -> None:
        """Record that a run still has to be done, so it can be repeated.

        For a run to be marked, the scenario should first have been registered via write_scenarios.

        """
        ...

    def mark_succeeded(self, ref: Reference) -> None:
        """Record that a run completed and its outcome was received.

        For a run to be marked, the scenario should first have been registered via write_scenarios.

        """
        ...

    def mark_failed(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run failed, with its origin and diagnostics.

        For a run to be marked, the scenario should first have been registered via write_scenarios.

        """
        ...

    def mark_aborted(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run was aborted (e.g. because the executor pool broke).

        For a run to be marked, the scenario should first have been registered via write_scenarios.

        """
        ...

    def status(self) -> pd.DataFrame:
        """One row per scenario: pending / succeeded / failed."""
        ...

    def check_status(self, run_id: RunId) -> Status:
        """Check the status of the run id."""
        ...

    def succeeded(self) -> dict[RunId, RunRecord]:
        """Return all succeeded RunIds and their run record."""
        ...

    def failed(self) -> dict[RunId, RunRecord]:
        """Return all failed RunIds and their run record."""
        ...

    def pending(self) -> dict[RunId, RunRecord]:
        """Return all pending RunIds and their run record."""
        ...

    def aborted(self) -> dict[RunId, RunRecord]:
        """Return all aborted RunIds and their run record."""
        ...


@runtime_checkable
class Reference(Protocol):
    """A small, picklable handle to a single run's outcome."""

    @property
    def run_id(self) -> RunId:
        """Return the run_id."""
        ...

    @property
    def payload(self) -> Any:
        """Return the payload."""
        ...


@dataclass(frozen=True)
class InMemoryReference:
    """In-memory reference for scenario runs."""

    run_id: RunId
    payload: dict[str, pd.DataFrame]


class InMemoryWriter:
    """Writer for in-memory store."""

    def to_reference(self, run_id: RunId, outcome: dict) -> InMemoryReference:
        """Persist a run's outcome and return a reference to it."""
        return InMemoryReference(run_id, outcome)


class InMemoryStore:
    """Implements in-memory store following the Store protocol."""

    def __init__(self):
        """Initialize in-memory store."""
        self._runs: dict[RunId, RunRecord] = {}
        self._config: dict[str, Any] = {}

    def _get_record(self, run_id: RunId) -> RunRecord:
        """Look up a record or raise ScenarioNotFoundException."""
        try:
            return self._runs[run_id]
        except KeyError as e:
            raise ScenarioNotFoundException(run_id) from e

    def writer(self) -> InMemoryWriter:
        """Return the pickleable, write-only handle to hand to workers."""
        return InMemoryWriter()

    def retrieve_output(self, run_id: RunId) -> dict[str, pd.DataFrame]:
        """Retrieve a run's output.

        You can change the returned DataFrames without changing the stored output.
        They share their data with the store until you do, so this takes no extra
        memory. With pandas 2, changing single values, for example with ``loc``,
        does change the stored output. Make a copy first in that case.
        """
        record = self._get_record(run_id)
        if record.status == Status.PENDING:
            raise ScenarioNotReadyException(run_id)
        if record.status == Status.FAILED:
            raise ScenarioFailedException(run_id, record.failure)
        if record.status == Status.ABORTED:
            raise ScenarioAbortedException(run_id, record.failure)
        if record.status != Status.SUCCEEDED:
            raise ScenarioNotReadyException(run_id)
        return {name: df.copy(deep=False) for name, df in record.output.items()}

    def write_scenarios(
        self, scenarios: list[Scenario], config: RunConfiguration
    ) -> None:
        """Record the full ensemble of scenarios before dispatch.

        Only a description of ``config`` is kept, to check that the sweep is
        resumed with the same one.

        You can add scenarios to a store that already holds others, for example
        more replications, as long as you use the same config.

        Raises:
            ValueError: if the store already holds one of the scenarios, or
                scenarios of another config.
        """
        description = config.describe()
        if self._runs:
            check_same_config(self._config, description)
        run_ids = {RunId(s.scenario_id, s.replication_id) for s in scenarios}
        if known := run_ids & self._runs.keys():
            raise ValueError(
                f"the store already holds {len(known)} of these scenarios. Use "
                "resume_scenarios to continue a sweep, or a new store to start again"
            )
        self._config = description
        for scenario in scenarios:
            key = RunId(scenario.scenario_id, scenario.replication_id)
            self._runs[key] = RunRecord(scenario=scenario)

    def read_scenarios(self) -> list[Scenario]:
        """Return the recorded scenarios."""
        return [r.scenario for r in self._runs.values()]

    def start_session(self, config: RunConfiguration) -> None:
        """Prepare the store for resuming a sweep, before any run is repeated.

        Raises:
            ValueError: if ``config`` differs from the one the sweep was
                started with.
        """
        check_same_config(self._config, config.describe())

    def mark_pending(self, run_id: RunId) -> None:
        """Record that a run still has to be done, so it can be repeated."""
        record = self._get_record(run_id)
        record.status = Status.PENDING
        record.output = None
        record.failure = None

    def mark_succeeded(self, ref: Reference) -> None:
        """Record that a run completed and its outcome was received."""
        record = self._get_record(ref.run_id)
        record.status = Status.SUCCEEDED
        record.output = ref.payload

    def mark_failed(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run failed, with its origin and diagnostics."""
        record = self._get_record(run_id)
        record.status = Status.FAILED
        record.failure = failure

    def mark_aborted(self, run_id: RunId, failure: FailureInfo) -> None:
        """Record that a run was aborted (e.g. because the executor pool broke)."""
        record = self._get_record(run_id)
        record.status = Status.ABORTED
        record.failure = failure

    def status(self) -> pd.DataFrame:
        """One row per design point: pending / succeeded / failed."""
        idx = pd.MultiIndex.from_tuples(
            [astuple(run_id) for run_id in self._runs],
            names=[f.name for f in fields(RunId)],
        )
        return pd.DataFrame(
            [r.status.value for r in self._runs.values()],
            index=idx,
            columns=["status"],
        )

    def check_status(self, run_id: RunId) -> Status:
        """Check the status of a run."""
        return self._get_record(run_id).status

    def succeeded(self) -> dict[RunId, RunRecord]:
        """Return all succeeded runs."""
        return {rid: r for rid, r in self._runs.items() if r.status == Status.SUCCEEDED}

    def failed(self) -> dict[RunId, RunRecord]:
        """Return all failed runs."""
        return {rid: r for rid, r in self._runs.items() if r.status == Status.FAILED}

    def pending(self) -> dict[RunId, RunRecord]:
        """Return all pending runs."""
        return {rid: r for rid, r in self._runs.items() if r.status == Status.PENDING}

    def aborted(self) -> dict[RunId, RunRecord]:
        """Return all aborted runs."""
        return {rid: r for rid, r in self._runs.items() if r.status == Status.ABORTED}
