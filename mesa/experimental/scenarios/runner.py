"""Classes for running parameter sweeps over scenarios."""

from __future__ import annotations

import math
import traceback
import warnings
from collections.abc import Iterable, Mapping
from concurrent.futures import BrokenExecutor, as_completed
from typing import TYPE_CHECKING, Any

import pandas as pd

from mesa.experimental.scenarios.exceptions import (
    FailureInfo,
    FailureOrigin,
    ModelInstantiationException,
    ModelRunException,
    OutcomeExtractionException,
    RunStageException,
    TooManyFailuresException,
)
from mesa.experimental.scenarios.store import InMemoryStore, RunId
from mesa.utils import normalize_count, resolve_at_most

if TYPE_CHECKING:
    from concurrent.futures import Executor, Future

    import numpy as np

    from mesa.experimental.scenarios import Scenario
    from mesa.experimental.scenarios.store import Reference, Store, Writer
    from mesa.model import Model


class RunConfiguration:
    """Defines how a single Scenario is executed and what is extracted from it.

    Can be used as is for simple use cases or subclassed by overriding one or more of the following
    methods

    - ``instantiate_model`` — construct a Model from a Scenario (default:
      ``model_class(*model_args, scenario=scenario, **model_kwargs)``).
    - ``run_model`` — advance the model. Default delegates to ``model.run_until`` based on the ``until`` attribute, then stops the model.
      Override for alternative run control
    - ``extract_output`` — return a dict with outcome names as key and dataframes as values

    The default ``run_model`` stops the model when it reaches ``until``, so
    every run has an explicit end. A model that stops itself earlier keeps the
    time it stopped at, and the stop after it does nothing.

    """

    def __init__(
        self,
        model_class: type[Model],
        until: float | int | np.integer | np.floating,
        model_args: list[Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
        outcomes: str | list[str] | None = None,
        data_recorder_attr_name="data_recorder",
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
            outcomes: the outcomes to extract. If None, extract all outcomes.
            data_recorder_attr_name : the name of the data recorder attribute to use on the model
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

        # fixme:: this code leaves it to the user to set the attribute to which the recorder is assigned
        #   this is probably a a convention that needs to be pinned down explicitly on the model class
        self.data_recorder_attr_name = data_recorder_attr_name

        if isinstance(outcomes, str):
            outcomes = [outcomes]
        self.outcomes = outcomes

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

    def extract_output(self, model: Model) -> dict[str, pd.DataFrame]:
        """Extract output from model."""
        recorder = getattr(model, self.data_recorder_attr_name)

        datasets = recorder.datasets
        outcomes = datasets if self.outcomes is None else self.outcomes
        return {name: datasets[name].to_pandas() for name in outcomes}

    def __call__(self, scenario: Scenario) -> dict[str, pd.DataFrame]:
        """Run the scenario and extract output."""
        try:
            model = self.instantiate_model(scenario)
        except Exception as e:
            raise ModelInstantiationException(
                self.model_class, self.model_args, self.model_kwargs, scenario
            ) from e

        try:
            self.run_model(model)
        except Exception as e:
            raise ModelRunException(
                RunId(scenario.scenario_id, scenario.replication_id)
            ) from e

        try:
            output = self.extract_output(model)
        except Exception as e:
            raise OutcomeExtractionException(
                RunId(scenario.scenario_id, scenario.replication_id), self.outcomes
            ) from e

        # postcondition: every named output must be describable — a frame with no
        # columns has nothing to persist. Caught here as EXTRACTING (not later as a
        # write error) because it is a statement about what extraction produced, not
        # about writing. A columned zero-row frame is valid and passes.
        if not isinstance(output, Mapping):
            raise OutcomeExtractionException(
                RunId(scenario.scenario_id, scenario.replication_id), self.outcomes
            )
        for name, frame in output.items():
            if not isinstance(frame, pd.DataFrame) or frame.shape[1] == 0:
                raise OutcomeExtractionException(
                    RunId(scenario.scenario_id, scenario.replication_id), [name]
                )

        return output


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
        outcome = config(scenario)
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
            runs that haven't started yet are canceled and stay pending.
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
            range (0.0, 1.0].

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

    if _is_mpi_executor(executor) and isinstance(store, InMemoryStore):
        warnings.warn(
            "Running on an MPI executor with an InMemoryStore: every outcome is "
            "pickled through MPI back to rank 0 and held in its memory. Pass "
            "store=DiskStore(<directory on a filesystem shared by all ranks>) "
            "so workers write their own output instead.",
            UserWarning,
            stacklevel=2,
        )

    scenarios = list(scenarios)
    allowed = (
        math.inf
        if max_failures is None
        else resolve_at_most(max_failures, len(scenarios), "max_failures")
    )
    writer = store.writer()
    store.write_scenarios(scenarios, config)
    failures: list[FailureInfo] = []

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
            for run_id in store.pending().keys() - canceled:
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
            len(store.pending()),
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
            stacklevel=2,
        )
    return store
