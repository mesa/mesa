"""Storage for parameter sweeps."""

from __future__ import annotations

import json
import warnings
from dataclasses import astuple, dataclass, fields
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pyarrow as pa

from mesa.experimental.scenarios.exceptions import (
    ScenarioAbortedException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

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
"""The columns that identify a run in a table with several runs."""


@dataclass
class RunRecord:
    """All state associated with a single run."""

    scenario: Scenario
    status: Status = Status.PENDING
    output: dict[str, pa.Table] | None = None
    failure: FailureInfo | None = None


def check_same_config(stored: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise if a store with runs of one config is used with another config.

    ``describe()`` returns values that fit in a JSON file, and JSON keeps
    ``1``, ``1.0`` and ``true`` apart. Nested dicts and lists are compared
    the same way.

    Args:
        stored: ``RunConfiguration.describe()`` of the config of the sweep.
        current: ``RunConfiguration.describe()`` of the config to use now.

    Raises:
        ValueError: if the two differ.
    """
    differences = [
        f"{name} was {stored.get(name)!r} and is now {current.get(name)!r}"
        for name in {**stored, **current}
        if json.dumps(stored.get(name), sort_keys=True)
        != json.dumps(current.get(name), sort_keys=True)
    ]
    if differences:
        raise ValueError(
            "a store can only hold the results of one config, but "
            + "; ".join(differences)
        )


def combine_runs(
    name: str,
    tables: dict[RunId, pa.Table],
    scenarios: dict[RunId, Scenario],
    parameters: str | Iterable[str] | None,
) -> pa.Table:
    """Put one output of several runs in one table.

    This is ``to_arrow`` of a store, which describes the result.

    Args:
        name: the name of the output, for the messages.
        tables: the output of each run that has it.
        scenarios: the scenario of each of these runs.
        parameters: which parameters to add, or None for all of them.
    """
    if not tables:
        raise ValueError(f"no run that succeeded has an output {name!r}")

    first_runs: dict[str, dict[pa.DataType, RunId]] = {}
    for run_id, table in tables.items():
        for field in table.schema:
            first_runs.setdefault(field.name, {}).setdefault(field.type, run_id)
    incomplete = [
        column
        for column in first_runs
        if any(column not in table.schema.names for table in tables.values())
    ]
    if incomplete:
        warnings.warn(
            f"some runs don't have the column(s) {', '.join(incomplete)} of output "
            f"{name!r}. These are filled with missing values",
            UserWarning,
            stacklevel=3,
        )
    try:
        combined = pa.concat_tables(tables.values(), promote_options="permissive")
    except pa.ArrowException as e:
        raise _explain_types(name, first_runs) from e

    values: dict[str, list[Any]] = {}
    run_parameters = [dict(scenarios[run_id]) for run_id in tables]
    known = dict.fromkeys(key for run in run_parameters for key in run)
    if parameters is None:
        parameters = known
    elif isinstance(parameters, str):
        parameters = [parameters]
    for parameter in parameters:
        if parameter not in known:
            raise ValueError(
                f"the scenarios have no parameter {parameter!r}. Their parameters "
                f"are {', '.join(known) or 'empty'}"
            )
        if parameter in first_runs or parameter in ID_COLUMNS:
            raise ValueError(
                f"{parameter!r} is a parameter of the scenarios and also a column of "
                f"output {name!r}. Use parameters to choose which parameters to add"
            )
        values[parameter] = [run.get(parameter) for run in run_parameters]

    # which run each row belongs to
    rows = np.repeat(np.arange(len(tables)), [t.num_rows for t in tables.values()])
    columns = {
        column: pa.array([getattr(run_id, column) for run_id in tables], pa.int64())
        for column in ID_COLUMNS
    }
    for parameter, per_run in values.items():
        try:
            columns[parameter] = pa.array(per_run)
        except (pa.ArrowException, TypeError, ValueError, OverflowError) as e:
            raise TypeError(
                f"the values of parameter {parameter!r} don't fit in one column: {e}. "
                "Use parameters to choose which parameters to add"
            ) from e
    return pa.table(
        {column: array.take(pa.array(rows)) for column, array in columns.items()}
        | {column: combined[column] for column in first_runs}
    )


def _explain_types(
    name: str, first_runs: dict[str, dict[pa.DataType, RunId]]
) -> TypeError:
    """Return an error that says which column of which runs can't be combined."""
    solution = (
        "To get them in one table, give the column a type with the schema of the "
        "state. retrieve_output still gives the output of each run"
    )
    for column, types in first_runs.items():
        try:
            pa.unify_schemas(
                [pa.schema({column: type_}) for type_ in types],
                promote_options="permissive",
            )
        except pa.ArrowException:
            found = " and ".join(f"{t} in {run_id}" for t, run_id in types.items())
            return TypeError(
                f"column {column!r} of output {name!r} has types that don't fit "
                f"together: {found}. {solution}"
            )
    return TypeError(
        f"output {name!r} has integers that are too large to be stored exactly as "
        f"decimals, which other runs have in the same column. {solution}"
    )


@runtime_checkable
class Writer(Protocol):
    """Worker-side handle that produces references.

    Picklable; carries only configuration, never the store's durable record.
    This is the ONLY store capability a worker receives.
    """

    def to_reference(self, run_id: RunId, outcome: dict[str, pa.Table]) -> Reference:
        """Persist a run's outcome and return a reference to it."""
        ...


@runtime_checkable
class Store(Protocol):
    """The Store interface."""

    def writer(self) -> Writer:
        """Return the pickleable, write-only handle to hand to workers."""
        ...

    def retrieve_output(self, run_id: RunId) -> dict[str, pd.DataFrame]:
        """Return the output of one run, with only the outputs that run made."""
        ...

    def to_arrow(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pa.Table:
        """Return one output of all runs that succeeded, as one Arrow table.

        The table starts with the columns ``scenario_id`` and ``replication_id``,
        followed by the parameters of the scenario and the columns of the output.
        The runs are in the order of the scenarios. Runs that didn't succeed are not
        in it, see ``status``.

        A column can have another type in some of the runs. A column without any
        value fits every type, and whole numbers and decimals become decimals. A
        column that some runs don't have is filled with missing values.

        Args:
            name: the name of the output.
            parameters: the parameters to add as columns. By default all of them.

        Raises:
            TypeError: if a column has types that don't fit together, such as text and
                numbers, or if the values of a parameter don't fit in one column.
            ValueError: if no run that succeeded has this output, if the scenarios
                don't have one of the parameters, or if a parameter has the same name
                as a column of the output.

        Warns:
            UserWarning: if some runs don't have all columns.
        """
        ...

    def to_pandas(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pd.DataFrame:
        """Return one output of all runs that succeeded, as one DataFrame.

        The same as ``to_arrow``, which describes the arguments. Pandas has no
        missing values for integers, so integers with missing values become decimals.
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
    payload: dict[str, pa.Table]


class InMemoryWriter:
    """Writer for in-memory store."""

    def to_reference(
        self, run_id: RunId, outcome: dict[str, pa.Table]
    ) -> InMemoryReference:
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
        """Return the output of one run.

        The DataFrames are made anew on each call, so you can change them without
        changing the stored output.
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
        return {name: table.to_pandas() for name, table in record.output.items()}

    def to_arrow(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pa.Table:
        """Return one output of all runs that succeeded. See ``Store.to_arrow``."""
        runs = {i: r for i, r in self.succeeded().items() if name in r.output}
        return combine_runs(
            name,
            {run_id: record.output[name] for run_id, record in runs.items()},
            {run_id: record.scenario for run_id, record in runs.items()},
            parameters,
        )

    def to_pandas(
        self, name: str, parameters: str | Iterable[str] | None = None
    ) -> pd.DataFrame:
        """Return one output of all runs that succeeded. See ``Store.to_pandas``."""
        return self.to_arrow(name, parameters).to_pandas()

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
