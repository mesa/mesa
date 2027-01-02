"""Classes for running parameter sweeps over scenarios."""

from __future__ import annotations

import copy
import dataclasses
import math
import random
import traceback
import warnings
from collections.abc import Iterable, Mapping
from concurrent.futures import BrokenExecutor, as_completed
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa

from mesa.experimental.scenarios.exceptions import (
    FailureInfo,
    FailureOrigin,
    ModelInstantiationException,
    ModelRunException,
    OutcomeExtractionException,
    RunStageException,
    TooManyFailuresException,
)
from mesa.experimental.scenarios.store import ID_COLUMNS, InMemoryStore, RunId
from mesa.time.events import Schedule
from mesa.utils import convert_numpy_scalar, normalize_count, resolve_at_most

if TYPE_CHECKING:
    from concurrent.futures import Executor, Future

    from mesa.experimental.scenarios.store import Reference, Store, Writer
    from mesa.model import Model
    from mesa.scenarios import Scenario


def _describe_value(value: Any) -> Any:
    """Return value as something that is the same after a round trip through JSON."""
    if isinstance(value, dict):
        return {str(k): _describe_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_describe_value(v) for v in value]
    if isinstance(value, np.generic):
        try:
            value = convert_numpy_scalar(value)
        except TypeError:
            value = str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)  # NaN isn't equal to itself
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Schedule):
        return {
            field.name: _describe_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return f"{type(value).__qualname__}.{value.name}"
    # Without the module, because that is __main__ in the script that is run
    return {"object": getattr(value, "__qualname__", type(value).__qualname__)}


class RunConfiguration:
    """Defines how a single Scenario is executed and what is recorded of it.

    The model defines its states in ``model.states``, and the configuration decides
    which of them to record, and when. The model doesn't need a recorder.

    Can be used as is for simple use cases or subclassed by overriding one or more of the following
    methods

    - ``instantiate_model`` — construct a Model from a Scenario (default:
      ``model_class(*model_args, scenario=scenario, **model_kwargs)``).
    - ``run_model`` — advance the model. Default delegates to ``model.run_until`` based on the ``until`` attribute, then stops the model.
      Override for alternative run control
    - ``extract_output`` — return a dict with outcome names as keys and Arrow tables as values
      (default: the recorded states)

    The default ``run_model`` stops the model when it reaches ``until``, so
    every run has an explicit end. A model that stops itself earlier keeps the
    time it stopped at, and the stop after it does nothing.

    Examples:
        Record the economy every 5 time units, and the agents only at the end::

            class WealthModel(Model):
                def __init__(self, scenario):
                    super().__init__(scenario=scenario)
                    ...
                    self.states.track_model("economy", fields=["gini", "total_wealth"])
                    self.states.track_agents(self.agents, "agents", fields=["wealth"])

            config = RunConfiguration(WealthModel, until=100)
            config.record("economy", schedule=5)
            config.record("agents", schedule="end")
            store = run_scenarios(scenarios, config)
            store.to_pandas("economy")

    """

    def __init__(
        self,
        model_class: type[Model],
        *,
        until: float | int | np.integer | np.floating,
        model_args: list[Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ):
        """Initialize a RunConfiguration object.

        Args:
            model_class: the model class to instantiate
            until: until which time to run the model, a positive and finite
                number (Python or NumPy), later than the time at which the model
                starts. For models with endogenous stopping conditions, use something like
                sys.maxsize or a very large float.
            model_args: any additional model arguments
            model_kwargs: any additional model keyword arguments
        """
        # we need to avoid circular imports
        from mesa.model import Model  # noqa: PLC0415

        if not (isinstance(model_class, type) and issubclass(model_class, Model)):
            raise TypeError("model_class must be a subclass of Model")
        until = normalize_count(until, "until")
        if not 0 < until < math.inf:  # also rejects NaN
            raise ValueError(f"until must be positive and finite, got {until}")

        self.model_class = model_class
        self.model_args = [] if model_args is None else model_args
        self.model_kwargs = {} if model_kwargs is None else model_kwargs
        self.until = until
        self.recordings: dict[str, dict[str, Any]] = {}

    def record(
        self,
        state: str,
        *,
        name: str | None = None,
        schedule: Schedule | float | Literal["end"] = 1,
        repeat_unchanged: bool = True,
    ) -> None:
        """Record a state of the model in every run.

        This works like ``record`` of a recorder, but takes the name of the state,
        because the model doesn't exist yet. Recording starts when the model has been
        created.

        Args:
            state: the name that the state has in ``model.states``
            name: the name of the output. Without one, it gets the name of the state.
                If you record a state more than once, each needs its own name.
            schedule: when to record the state: an interval such as ``5``, a
                ``Schedule``, or ``"end"`` for only the final state, whenever the run
                ends. The default is every time unit.
            repeat_unchanged: whether to record a time if no event has run since the
                previous one, see ``record`` of a recorder

        Raises:
            TypeError: if ``state`` or ``name`` is not a string, or ``schedule`` has a
                wrong type
            ValueError: if the name can't be used or is already used, or
                ``repeat_unchanged`` is False with ``"end"``

        Examples:
            Record the economy every 10 time units, and its final state::

                config.record("economy", schedule=10)
                config.record("economy", name="final", schedule="end")
        """
        # Recorders import the model, and the model imports the scenarios
        from mesa.experimental.data_collection.baserecorder import (  # noqa: PLC0415
            check_dataset_name,
            check_schedule,
        )

        if not isinstance(state, str):
            raise TypeError(f"state must be the name of a state, got {state!r}")
        if schedule is None:
            raise TypeError("schedule must be a number, a Schedule or 'end', got None")
        name = state if name is None else name
        check_dataset_name(name, self.recordings)
        self.recordings[name] = {
            "state": state,
            "schedule": check_schedule(schedule, repeat_unchanged),
            "repeat_unchanged": repeat_unchanged,
        }

    def describe(self) -> dict[str, Any]:
        """Describe this configuration with plain values that fit in a JSON file.

        A store keeps this description, and ``resume_scenarios`` raises if it
        differs from that of the configuration you resume with. It holds the name
        of this class and all attributes, including those a subclass adds, except
        for attributes that start with an underscore. Numbers, strings, booleans,
        lists, dicts, enum members and schedules are kept. Of anything else only the
        name is kept, or for an instance the name of its class, so changes inside such
        an object aren't noticed. Changes in the code aren't noticed either.
        """
        attributes = {
            name: _describe_value(value)
            for name, value in vars(self).items()
            if not name.startswith("_")
        }
        return {"class": type(self).__qualname__, **attributes}

    def instantiate_model(self, scenario: Scenario) -> Model:
        """Instantiate the model."""
        return self.model_class(
            *self.model_args, scenario=scenario, **self.model_kwargs
        )

    def run_model(self, model: Model) -> None:
        """Run the model and stop it, so the run has an explicit end.

        Raises:
            ValueError: If the model already starts at ``until`` or later, for
                example after a warm-up in its ``__init__``.
        """
        if model.time >= self.until:
            raise ValueError(
                f"until must be later than the time at which the model starts, "
                f"got {self.until} for a model that starts at {model.time}"
            )
        model.run_until(self.until)
        model.stop()

    def extract_output(self, model: Model) -> dict[str, pa.Table]:
        """Return the output of a run, as one Arrow table per outcome.

        By default these are the states that you record with ``record``. Override this
        to return something that you calculate from a run, such as a peak. The
        ``schema`` of a state also gives the types here.

        If you override this, ``super().extract_output(model)`` gives the recorded
        tables. Return for example ``pa.table({"peak": [12.5]})``, or
        ``pa.Table.from_pandas(df, preserve_index=False)`` for a DataFrame. Give
        ``from_pandas`` a schema if the types can differ between runs. The names
        ``scenario_id`` and ``replication_id`` can't be used for a column.
        """
        datasets = model._run_recorder.datasets
        return {name: dataset.to_arrow() for name, dataset in datasets.items()}

    def _check_has_output(self) -> None:
        """Raise if the runs would give no output."""
        own_output = type(self).extract_output is not RunConfiguration.extract_output
        if not self.recordings and not own_output:
            raise ValueError(
                "the configuration doesn't say what to record, so the runs would give "
                "no output. Use record, for example "
                "config.record('economy', schedule=10), or override extract_output"
            )

    def _start_recording(self, model: Model) -> None:
        """Give the model a recorder for this run."""
        # Recorders import the model, and the model imports the scenarios
        from mesa.experimental.data_collection import Recorder  # noqa: PLC0415

        states = {state.name: state for state in model.states}
        model._run_recorder = recorder = Recorder(model)
        for name, recording in self.recordings.items():
            options = dict(recording)
            state = options.pop("state")
            if state not in states:
                raise ValueError(
                    f"{type(model).__name__} has no state {state!r} to record. "
                    f"Its states are: {', '.join(map(repr, states)) or 'none'}"
                )
            recorder.record(states[state], name=name, **options)

    def __call__(self, scenario: Scenario) -> dict[str, pa.Table]:
        """Run the scenario and extract output."""
        try:
            model = self.instantiate_model(scenario)
            self._start_recording(model)
        except Exception as e:
            raise ModelInstantiationException(
                self.model_class, self.model_args, self.model_kwargs, scenario
            ) from e

        try:
            self.run_model(model)
            model.stop()  # an overridden run_model may not do this
        except Exception as e:
            raise ModelRunException(
                RunId(scenario.scenario_id, scenario.replication_id)
            ) from e

        run_id = RunId(scenario.scenario_id, scenario.replication_id)
        try:
            output = self.extract_output(model)
        except Exception as e:
            raise OutcomeExtractionException(run_id, None) from e
        try:
            _check_output(output)
        except (TypeError, ValueError) as e:
            names = list(output) if isinstance(output, Mapping) else None
            raise OutcomeExtractionException(run_id, names) from e

        # A column of a recorder has one chunk per snapshot, which takes a lot of time
        # and memory to send to another process. The metadata that pandas adds describes
        # the DataFrame the table came from, and could differ between runs.
        return {
            name: table.combine_chunks().replace_schema_metadata(None)
            for name, table in output.items()
        }


def _check_output(output: Any) -> None:
    """Raise if ``extract_output`` returned something that can't be stored."""
    if not isinstance(output, Mapping):
        raise TypeError(
            "extract_output must return a dict of Arrow tables, got "
            f"{type(output).__name__}"
        )
    for name, table in output.items():
        if not isinstance(table, pa.Table):
            raise TypeError(
                f"output {name!r} must be a pyarrow.Table, got {type(table).__name__}. "
                "Convert a DataFrame with "
                "pyarrow.Table.from_pandas(df, preserve_index=False)"
            )
        columns = table.column_names
        if not columns:
            raise ValueError(f"output {name!r} has no columns")
        if len(set(columns)) < len(columns):
            raise ValueError(f"output {name!r} has columns with the same name")
        if reserved := [column for column in ID_COLUMNS if column in columns]:
            raise ValueError(
                f"output {name!r} has a column {reserved[0]!r}, which a store uses for "
                "the id of the run. Give the column another name"
            )


def _copy_with_own_rng(scenario: Scenario) -> Scenario:
    """Return a copy of a scenario, with the same parameters and its own rng.

    Without an executor, and in threads, a run would otherwise get the scenario
    itself. If the model draws numbers from ``scenario.rng``, repeating the run then
    gives other results. The parameters aren't copied, as they can be large.
    """
    shared = {id(value): value for _, value in scenario}
    return copy.deepcopy(scenario, shared)


def _safe_call(
    config: RunConfiguration,
    scenario: Scenario,
    writer: Writer,
) -> tuple[Reference, None] | tuple[None, FailureInfo]:
    """Run one scenario and persist its outcome. Runs in the worker.

    Args:
        config: a RunConfiguration instance
        scenario: a Scenario instance
        writer: a Writer instance

    Returns (reference, None) on success or (None, failure_info) on a failure
    raised inside the run or the writer. Catching here means a model
    error becomes data (a FailureInfo instance) rather than an exception
    crossing the process boundary, so one failed run never aborts a parameter sweep.
    """
    run_id = RunId(scenario.scenario_id, scenario.replication_id)
    try:
        outcome = config(_copy_with_own_rng(scenario))
    except RunStageException as e:
        cause = e.__cause__ or e
        return None, FailureInfo(
            origin=e.origin,
            exception_type=type(cause).__name__,
            message=str(cause),
            traceback="".join(traceback.format_exception(e)),
        )
    try:
        ref = writer.to_reference(run_id, outcome)
    except Exception as e:
        return None, FailureInfo(
            origin=FailureOrigin.WRITING,
            exception_type=type(e).__name__,
            message=str(e),
            traceback="".join(traceback.format_exception(e)),
        )
    return ref, None


def _get_result(
    future: Future,
) -> tuple[Reference, None] | tuple[None, FailureInfo]:
    """Return what _safe_call returned in the worker, or why that didn't arrive.

    Raises:
        BrokenExecutor: if the executor can't run anything anymore
    """
    try:
        return future.result()
    except BrokenExecutor:
        raise
    except Exception as e:
        # pickling failure or CancelledError on the return trip; record as failed and continue
        return None, FailureInfo(
            origin=FailureOrigin.WRITING,
            exception_type=type(e).__name__,
            message=str(e),
            traceback="".join(traceback.format_exception(e)),
        )


def _is_mpi_executor(executor: Executor | None) -> bool:
    """Whether ``executor`` comes from mpi4py (e.g. ``MPIPoolExecutor``).

    Keyed on the executor's class rather than on environment variables: it is
    the executor that decides where runs execute and how outcomes travel back,
    and checking its module avoids importing mpi4py (an optional dependency).
    """
    if executor is None:
        return False
    return type(executor).__module__.split(".")[0] == "mpi4py"


def run_scenarios(
    scenarios: Iterable[Scenario],
    config: RunConfiguration,
    *,
    executor: Executor | None = None,
    store: Store | None = None,
    progress: bool = True,
    max_failures: int | float | None = None,
) -> Store:
    """Run the scenarios and return a Store object.

    Args:
        scenarios: an iterable of scenarios to run
            Scenarios to execute. For replications, construct these via
            ``MyScenario.from_dataframe(df, replications=n)`` — replication is
            handled at scenario construction, not here. Each scenario needs its
            own ``(scenario_id, replication_id)``: the store keeps one record per
            pair, so scenarios that share one lose or mix their results. Since
            ``from_dataframe`` numbers the scenarios of each call from 0, build
            the whole design with one call.
        config: a RunConfiguration instance
            Per-scenario execution unit. Must be picklable when using a
            distributed executor (e.g., ProcessPoolExecutor).
        executor: an executor to run the scenarios
            Execution backend. If None, scenarios run sequentially in the
            calling thread (useful for debugging and small experiments).
            Otherwise, pass a user-constructed executor; its lifetime is the
            caller's responsibility (use a ``with`` block). Do not combine a
            thread-backed executor (``ThreadPoolExecutor``) with a
            ``DiskStore``: threads share one stream writer and can silently
            corrupt the output. Use a ``ProcessPoolExecutor`` or run
            sequentially instead.
            On a cluster, pass an ``mpi4py.futures.MPIPoolExecutor`` and launch
            the script under MPI, e.g. ``mpiexec -n 8 python -m mpi4py.futures
            script.py``. Combine it with a ``DiskStore`` whose directory is on
            a filesystem every rank can reach; workers then write their own
            output and only small references travel to rank 0.
        store: the Storage backend to use
            If None, a new ``InMemoryStore`` is created, which you only get once
            this function returns. To keep the results when the sweep doesn't
            finish, because of ``max_failures`` or because you interrupt it,
            create the store yourself and pass it in. If you interrupt it,
            runs that haven't started yet are canceled and stay pending. You can
            then continue the sweep with ``resume_scenarios``.
        progress: whether to display the progress
            Display a progress bar via ``tqdm`` if installed.
        max_failures: how many runs may fail before the sweep is stopped
            An integer is a number of runs, and a float in (0.0, 1.0] is a
            fraction of all scenarios. With 0, the first failure stops the sweep.
            If None, the sweep always continues to the end. When more runs have
            failed, runs that have started are finished and recorded, and the
            others stay pending. Aborted runs don't count.

    Returns: a Store instance

    Raises:
        TooManyFailuresException: if more runs failed than max_failures allows.
            Pass your own store to keep what was recorded until then.
        TypeError: if max_failures is not an integer or float, or is a boolean.
        ValueError: if max_failures is a negative integer, or a float not in the
            range (0.0, 1.0], or if config doesn't record anything and doesn't
            override ``extract_output``.

    Warns:
        UserWarning: if any run failed or was aborted. The other runs are kept.

    Examples:
        Stop when more than 10 runs have failed, and look at what went wrong::

            store = InMemoryStore()
            try:
                run_scenarios(scenarios, config, store=store, max_failures=10)
            except TooManyFailuresException:
                print(store.failed())

    """
    is_own_store = store is None
    if is_own_store:
        store = InMemoryStore()
    _warn_if_mpi_without_disk(executor, store)

    config._check_has_output()
    scenarios = list(scenarios)
    allowed = _resolve_max_failures(max_failures, scenarios)
    store.write_scenarios(scenarios, config)
    return _run(
        scenarios, config, store, executor, progress, allowed, is_own_store=is_own_store
    )


def resume_scenarios(
    config: RunConfiguration,
    store: Store,
    *,
    executor: Executor | None = None,
    progress: bool = True,
    max_failures: int | float | None = None,
    retry: Iterable[FailureOrigin] = (FailureOrigin.ABORTED, FailureOrigin.WRITING),
) -> Store:
    """Continue a parameter sweep that didn't finish.

    Does the runs in the store that are still pending, and repeats the runs that
    failed for one of the reasons in ``retry``. Runs that succeeded are kept.
    The scenarios come from the store, with their random number generators, so
    every run gives the same results as in a sweep that was never interrupted.
    They are checked before the first run starts, because the scenario class can have
    changed. A parameter that is new in the class gets its default.

    Args:
        config: a RunConfiguration instance
            The same configuration the sweep was started with. You can change
            the code of the model, for example to fix a bug, but the runs that
            succeeded before aren't repeated.
        store: the store of the sweep to resume
            Load a store on disk with ``DiskStore.from_directory``. Don't resume
            the same store from two jobs at the same time.
        executor: an executor to run the scenarios
            See ``run_scenarios``. It doesn't have to be the same kind of
            executor, or have the same number of workers, as before. An executor
            that broke can't be used again, so create a new one.
        progress: whether to display the progress
            See ``run_scenarios``. Only counts the runs that are done now.
        max_failures: how many runs may fail before the sweep is stopped
            See ``run_scenarios``. Only counts failures of the runs that are
            done now, and a fraction is a fraction of those runs.
        retry: which failed runs to repeat, given by where they failed
            By default, runs that were aborted because the executor broke, and
            runs whose results couldn't be written, for example because the disk
            was full. After an error in the model or the configuration, a run
            usually fails again until you fix it. Add ``FailureOrigin.RUNNING``,
            ``INSTANTIATING`` or ``EXTRACTING`` to repeat those. Use
            ``FailureOrigin`` itself to repeat all failed runs, and ``()`` to
            repeat none of them.

    Returns: the store that was passed in

    Raises:
        TooManyFailuresException: if more runs failed than max_failures allows.
        TypeError: if max_failures is not an integer or float, or is a boolean, or if
            a scenario that has to run doesn't have a value for a parameter that is
            new in its class. An error from its ``__post_init__`` is raised as well.
        ValueError: if the store holds no scenarios, if config differs from the
            one the sweep was started with (see ``RunConfiguration.describe``), if
            retry holds anything but ``FailureOrigin`` members, or if max_failures
            is out of range.

    Warns:
        UserWarning: if any run failed or was aborted, or if runs that failed
            before weren't repeated because of ``retry``. For a ``DiskStore``
            also if the Mesa version or the git commit of the model has changed,
            or if data of runs that succeeded is missing. Those runs are repeated.

    Notes:
        If a run crashes the process it runs in, for example because it needs too
        much memory, all unfinished runs are recorded as aborted. Which run was
        the cause isn't known, so repeating them repeats that run as well. The
        runs are therefore done in a random order, so every time you resume, a
        different part of the others gets done. The order doesn't change the
        results, because every run has its own random number generator.

    Examples:
        Continue a sweep after the time limit of a cluster::

            with (
                DiskStore.from_directory("results", MyScenario) as store,
                ProcessPoolExecutor(8) as executor,
            ):
                resume_scenarios(config, store, executor=executor)

        Repeat all failed runs after fixing a bug::

            resume_scenarios(config, store, retry=FailureOrigin)

    """
    if isinstance(retry, FailureOrigin):
        retry = (retry,)
    retry = {FailureOrigin(origin) for origin in retry}
    scenarios = store.read_scenarios()
    if not scenarios:
        raise ValueError(
            "the store holds no scenarios to resume; load an existing store on "
            "disk with DiskStore.from_directory"
        )
    _resolve_max_failures(max_failures, scenarios)  # fail before changing the store
    _warn_if_mpi_without_disk(executor, store)

    store.start_session(config)
    for run_id, record in (store.failed() | store.aborted()).items():
        if record.failure.origin in retry:
            store.mark_pending(run_id)

    n_skipped = len(store.failed()) + len(store.aborted())
    pending = store.pending()
    todo = [
        scenario
        for scenario in scenarios
        if RunId(scenario.scenario_id, scenario.replication_id) in pending
    ]
    for scenario in todo:
        scenario._check_loaded()
    # In the same order, a run that always crashes its worker would be one of the
    # first again, and break the executor before most of the others are done
    random.Random().shuffle(todo)
    allowed = _resolve_max_failures(max_failures, todo)
    _run(todo, config, store, executor, progress, allowed)

    if n_skipped:
        warnings.warn(
            f"{n_skipped} of {len(scenarios)} runs failed before and were not "
            "repeated, so their results are still missing. Use retry to choose "
            "which failures to repeat, or retry=FailureOrigin to repeat all of them.",
            UserWarning,
            stacklevel=2,
        )
    return store


def _warn_if_mpi_without_disk(executor: Executor | None, store: Store) -> None:
    """Warn if every outcome has to travel through MPI to end up in memory."""
    if _is_mpi_executor(executor) and isinstance(store, InMemoryStore):
        warnings.warn(
            "Running on an MPI executor with an InMemoryStore: every outcome is "
            "pickled through MPI back to rank 0 and held in its memory. Pass "
            "store=DiskStore(<directory on a filesystem shared by all ranks>) "
            "so workers write their own output instead.",
            UserWarning,
            stacklevel=3,
        )


def _resolve_max_failures(
    max_failures: int | float | None, scenarios: list[Scenario]
) -> int | float:
    """Return how many of the scenarios may fail."""
    if max_failures is None:
        return math.inf
    return resolve_at_most(max_failures, len(scenarios), "max_failures")


def _run(
    scenarios: list[Scenario],
    config: RunConfiguration,
    store: Store,
    executor: Executor | None,
    progress: bool,
    allowed: int | float,
    is_own_store: bool = False,
) -> Store:
    """Run scenarios that are pending in the store, and record the results.

    Shared by ``run_scenarios`` and ``resume_scenarios``, which describe the
    arguments, the exception and the warning. ``allowed`` is the number of runs
    that may fail, and ``is_own_store`` is whether ``run_scenarios`` made the store,
    so the caller can't get to it if this raises.
    """
    writer = store.writer()
    failures: list[FailureInfo] = []
    run_ids = {RunId(s.scenario_id, s.replication_id) for s in scenarios}

    def _bar(iterable):
        if not progress:
            return iterable
        try:
            from tqdm.auto import tqdm  # noqa: PLC0415

            return tqdm(iterable, total=len(scenarios), desc="Running scenarios")
        except ImportError:
            return iterable

    def _record(
        scenario: Scenario, result: tuple[Reference, None] | tuple[None, FailureInfo]
    ):
        ref, failure = result
        if failure is None:
            store.mark_succeeded(ref)
        else:
            run_id = RunId(scenario.scenario_id, scenario.replication_id)
            store.mark_failed(run_id, failure)
            failures.append(failure)

    if executor is None:
        # Sequential: run in the loop so the bar advances per scenario.
        for scenario in _bar(scenarios):
            _record(scenario, _safe_call(config, scenario, writer))
            if len(failures) > allowed:
                break
    else:
        futures: dict[Future, Scenario] = {}
        try:
            # Inside the try, because the first runs can start, and an interrupt can
            # come, before all runs are submitted
            for scenario in scenarios:
                futures[executor.submit(_safe_call, config, scenario, writer)] = (
                    scenario
                )
            unrecorded = set(futures)
            for future in _bar(as_completed(futures)):
                unrecorded.discard(future)
                _record(futures[future], _get_result(future))
                if len(failures) > allowed:
                    # A run that has started can't be canceled, so wait for those
                    started = [f for f in unrecorded if not f.cancel()]
                    for other in as_completed(started):
                        _record(futures[other], _get_result(other))
                    break
        except BrokenExecutor as e:
            failure = FailureInfo(
                origin=FailureOrigin.ABORTED,
                exception_type=type(e).__name__,
                message=str(e),
                traceback="".join(traceback.format_exception(e)),
            )
            # Runs that were canceled above never started, so those stay pending
            canceled = {
                RunId(scenario.scenario_id, scenario.replication_id)
                for future, scenario in futures.items()
                if future.cancelled()
            }
            # The store can also have pending runs of an earlier sweep
            for run_id in (store.pending().keys() & run_ids) - canceled:
                store.mark_aborted(run_id, failure)
                failures.append(failure)
        finally:
            # After an error or an interrupt, the executor would still do the runs
            # that are waiting, and nothing would record them
            for future in futures:
                future.cancel()

    n_failed = sum(f.origin is not FailureOrigin.ABORTED for f in failures)
    if n_failed > allowed:
        raise TooManyFailuresException(
            n_failed,
            len(scenarios),
            len(store.pending().keys() & run_ids),
            failures[0],
            results_lost=is_own_store,
        )

    if failures:
        first = failures[0]
        warnings.warn(
            f"{len(failures)} of {len(scenarios)} runs did not succeed. First error "
            f"({first.origin.value}): {first.exception_type}: "
            f"{first.message.rstrip().removesuffix('.')}. "
            "See store.failed() and store.aborted() for details.",
            UserWarning,
            stacklevel=3,
        )
    return store
