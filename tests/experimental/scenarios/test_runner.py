"""Tests for RunConfiguration, _safe_call, and run_scenarios."""

import pickle
import re
import threading
import warnings
from concurrent.futures import (
    BrokenExecutor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
)

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from conftest import (
    _ConditionalConfig,
    _ConditionalKillModel,
    _DummyModel,
    _ExtractionFailModel,
    _FailingWriter,
    _InstantiationFailModel,
    _RunFailModel,
    _WorkerKillModel,
)

from mesa import Model
from mesa.experimental.data_collection import Dataset, Recorder
from mesa.experimental.scenarios import (
    DiskStore,
    InMemoryStore,
    RunConfiguration,
    TooManyFailuresException,
    resume_scenarios,
    run_scenarios,
)
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.runner import _is_mpi_executor, _safe_call
from mesa.experimental.scenarios.store import InMemoryWriter, RunId
from mesa.scenarios import Scenario

# Python 3.12 and 3.13 warn on Linux when a process pool forks, and pytest.warns
# passes that warning on
pytestmark = pytest.mark.filterwarnings("ignore:.*use of fork:DeprecationWarning")


def test_run_configuration(mocker):
    """Tests for RunConfiguration."""
    dummy_recorder = mocker.Mock(spec=Recorder)

    class DummyModel(Model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.data_recorder = dummy_recorder()

            # setting up the mock
            dataset = mocker.Mock(spec=Dataset)
            dataset.to_arrow.return_value = pa.table({"a": [], "b": []})
            self.data_recorder.datasets = {"a": dataset, "b": dataset}

    until = 10
    configuration = RunConfiguration(DummyModel, until=until)
    assert configuration.model_class is DummyModel

    with pytest.raises(TypeError):
        RunConfiguration(DummyModel(), until=until)
    with pytest.raises(TypeError):
        RunConfiguration(object, until=until)
    with pytest.raises(TypeError):
        RunConfiguration(DummyModel, until="some string")
    with pytest.raises(ValueError):
        RunConfiguration(DummyModel, until=-until)

    configuration = RunConfiguration(DummyModel, until=until, outcomes="a")
    assert configuration.outcomes == ["a"]

    configuration = RunConfiguration(DummyModel, until=until)
    scenario = Scenario()
    model = configuration.instantiate_model(scenario)
    assert model.scenario == scenario

    configuration.run_model(model)
    assert model.time == until

    output = configuration.extract_output(model)
    assert "a" in output
    assert "b" in output

    configuration = RunConfiguration(DummyModel, until=until, outcomes="a")
    output = configuration(scenario)
    assert "a" in output
    assert "b" not in output


@pytest.mark.parametrize(
    ("until", "expected"),
    [(5, 5), (2.5, 2.5), (np.int64(5), 5), (np.uint8(5), 5), (np.float32(2.5), 2.5)],
)
def test_run_configuration_accepts_python_and_numpy_numbers(until, expected):
    """Until may be a Python or numpy number, and is stored as a plain Python number."""
    configuration = RunConfiguration(Model, until=until)
    assert configuration.until == expected
    assert type(configuration.until) is type(expected)


@pytest.mark.parametrize(
    ("until", "error"),
    [
        (True, TypeError),
        (np.True_, TypeError),
        ("10", TypeError),
        (0, ValueError),
        (-1.0, ValueError),
        (np.float64("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_run_configuration_rejects_invalid_until(until, error):
    """Until must be a positive, finite number, not a boolean."""
    with pytest.raises(error):
        RunConfiguration(Model, until=until)


# ============================================================
# _safe_call
# ============================================================


def test_safe_call_instantiation_failure():
    """Test the instantiation failure branch of safe call."""
    config = RunConfiguration(_InstantiationFailModel, until=5)
    ref, failure = _safe_call(config, Scenario(), InMemoryWriter())

    assert ref is None
    assert failure.origin == FailureOrigin.INSTANTIATING
    assert failure.exception_type == "RuntimeError"
    assert "cannot instantiate" in failure.message
    assert failure.traceback


def test_safe_call_run_failure():
    """Test the run failure branch of safe call."""
    config = RunConfiguration(_RunFailModel, until=5)
    ref, failure = _safe_call(config, Scenario(), InMemoryWriter())

    assert ref is None
    assert failure.origin == FailureOrigin.RUNNING
    assert failure.exception_type == "RuntimeError"
    assert "run failed" in failure.message


@pytest.mark.parametrize("until", [50, 100])
def test_safe_call_until_before_the_model_starts(until):
    """A run fails if the model starts at until or later, as nothing would run."""

    class WarmUpModel(Model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.run_for(100)
            self.data_recorder = Recorder(self)

    config = RunConfiguration(WarmUpModel, until=until)
    ref, failure = _safe_call(config, Scenario(), InMemoryWriter())

    assert ref is None
    assert failure.origin == FailureOrigin.RUNNING
    assert "starts at 100.0" in failure.message


def test_safe_call_extraction_failure():
    """Test the extraction failure branch of safe call."""
    config = RunConfiguration(_ExtractionFailModel, until=5)
    ref, failure = _safe_call(config, Scenario(), InMemoryWriter())

    assert ref is None
    assert failure.origin == FailureOrigin.EXTRACTING
    assert failure.exception_type == "RuntimeError"
    assert "extraction failed" in failure.message


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ({"gini": pd.DataFrame({"v": [1]})}, r"got DataFrame.*from_pandas"),
        ({"gini": 0.2}, "'gini' must be a pyarrow.Table, got float"),
        (None, "must return a dict of Arrow tables, got NoneType"),
        ({"gini": pa.table({})}, "'gini' has no columns"),
        ({"gini": pa.table([[1], [2]], ["v", "v"])}, "columns with the same name"),
        ({"gini": pa.table({"scenario_id": [1]})}, "'scenario_id', which a store"),
    ],
)
def test_safe_call_output_that_cannot_be_stored(output, message):
    """An output that is not a dict of usable Arrow tables fails at extraction."""

    class _Config(RunConfiguration):
        def extract_output(self, model):
            return output

    ref, failure = _safe_call(
        _Config(_DummyModel, until=5), Scenario(), InMemoryWriter()
    )

    assert ref is None
    assert failure.origin == FailureOrigin.EXTRACTING
    assert re.search(message, failure.message)


def test_columns_of_an_output_have_one_chunk():
    """A chunk for each snapshot takes much memory to send to another process."""

    class _Config(RunConfiguration):
        def extract_output(self, model):
            return {"out": pa.table({"v": pa.chunked_array([[1], [2], [3]])})}

    output = _Config(_DummyModel, until=1)(Scenario(rng=42))["out"]
    assert output["v"].num_chunks == 1
    assert output["v"].to_pylist() == [1, 2, 3]


def test_safe_call_writer_failure(basic_config):
    """Test the failure branch of safe call."""
    ref, failure = _safe_call(basic_config, Scenario(), _FailingWriter())

    assert ref is None
    assert failure.origin == FailureOrigin.WRITING
    assert failure.exception_type == "OSError"
    assert "disk full" in failure.message


# ============================================================
# run_scenarios integration
# ============================================================


def test_run_scenarios_all_succeed(maybe_executor):
    """Test the successful branch of run_scenarios."""
    scenarios = [Scenario(x=i) for i in range(4)]
    store = run_scenarios(
        scenarios,
        RunConfiguration(_DummyModel, until=3),
        progress=False,
        executor=maybe_executor,
    )

    assert len(store.succeeded()) == 4
    assert len(store.failed()) == 0
    assert len(store.pending()) == 0

    for scenario in scenarios:
        output = store.retrieve_output(
            RunId(scenario.scenario_id, scenario.replication_id)
        )
        assert "results" in output


def test_run_scenarios_partial_failure(maybe_executor):
    """A failing run becomes a recorded FailureInfo while the rest succeed.

    Parametrized over sequential and process backends: under the process pool
    this proves a worker-raised failure pickles home and attributes to the
    correct RunId, not just that the sequential path records it.
    """
    scenarios = [Scenario(x=i, should_fail=(i == 1)) for i in range(3)]
    with pytest.warns(
        UserWarning, match="1 of 3 runs did not succeed.*running.*RuntimeError"
    ):
        store = run_scenarios(
            scenarios,
            _ConditionalConfig(_DummyModel, until=3),
            progress=False,
            executor=maybe_executor,
        )

    assert len(store.succeeded()) == 2
    assert len(store.failed()) == 1

    failed_id = RunId(scenarios[1].scenario_id, scenarios[1].replication_id)
    assert failed_id in store.failed()
    assert store.failed()[failed_id].failure.origin == FailureOrigin.RUNNING


def test_run_scenarios_empty_input():
    """Test run_scenarios for empty input."""
    store = run_scenarios([], RunConfiguration(_DummyModel, until=1), progress=False)
    assert len(store.pending()) == 0
    assert len(store.succeeded()) == 0
    assert len(store.failed()) == 0


@pytest.mark.parametrize(
    ("max_failures", "n_failed"), [(0, 1), (2, 3), (0.25, 3), (np.int64(1), 2)]
)
def test_max_failures_stops_the_sweep(max_failures, n_failed):
    """The sweep stops at the first failure above the limit, and keeps the store."""
    # runs 1, 3, 5 and 7 fail
    scenarios = [Scenario(x=i, should_fail=i % 2 == 1) for i in range(8)]
    store = InMemoryStore()
    with pytest.raises(TooManyFailuresException, match=f"{n_failed} of 8 runs") as e:
        run_scenarios(
            scenarios,
            _ConditionalConfig(_DummyModel, until=3),
            store=store,
            progress=False,
            max_failures=max_failures,
        )

    assert e.value.n_failed == n_failed
    assert e.value.first.exception_type == "RuntimeError"
    assert len(store.failed()) == n_failed
    assert len(store.succeeded()) == n_failed
    assert len(store.pending()) == e.value.n_pending == 8 - 2 * n_failed


@pytest.mark.parametrize("breaks", [False, True])
def test_pending_runs_of_an_earlier_sweep_are_left_alone(breaks):
    """A second sweep in the same store only counts and records its own runs."""
    store = InMemoryStore()
    config = _ConditionalConfig(_DummyModel, until=3)
    for start in (0, 10):
        scenarios = [
            Scenario(x=i, should_fail=i == start, scenario_id=i)
            for i in range(start, start + 4)
        ]
        if start == 0 or not breaks:
            with pytest.raises(TooManyFailuresException) as e:
                run_scenarios(
                    scenarios, config, store=store, progress=False, max_failures=0
                )
            assert e.value.n_pending == 3
        else:

            class _BrokenExecutor(ThreadPoolExecutor):
                def submit(self, *args, **kwargs):
                    raise BrokenExecutor

            with (
                _BrokenExecutor() as executor,
                pytest.warns(match="4 of 4 runs did not succeed"),
            ):
                run_scenarios(
                    scenarios, config, store=store, progress=False, executor=executor
                )
            assert {run_id.scenario_id for run_id in store.aborted()} == {
                *range(10, 14)
            }

    assert {run_id.scenario_id for run_id in store.pending()} >= {1, 2, 3}


@pytest.mark.parametrize("store", [None, InMemoryStore()])
def test_max_failures_says_how_to_keep_the_results(store):
    """Without a store of your own, the message says that you need one."""
    with pytest.raises(TooManyFailuresException) as e:
        run_scenarios(
            [Scenario(x=0, should_fail=True)],
            _ConditionalConfig(_DummyModel, until=3),
            store=store,
            progress=False,
            max_failures=0,
        )

    assert ("store=InMemoryStore()" in str(e.value)) == (store is None)


@pytest.mark.parametrize("max_failures", [None, 2, 0.5, 1.0])
def test_max_failures_that_is_not_exceeded_only_warns(maybe_executor, max_failures):
    """As many failures as allowed don't stop the sweep."""
    scenarios = [Scenario(x=i, should_fail=i < 2) for i in range(4)]
    with pytest.warns(UserWarning, match="2 of 4 runs did not succeed"):
        store = run_scenarios(
            scenarios,
            _ConditionalConfig(_DummyModel, until=3),
            progress=False,
            executor=maybe_executor,
            max_failures=max_failures,
        )

    assert len(store.failed()) == 2
    assert len(store.succeeded()) == 2


def test_max_failures_finishes_started_runs_and_cancels_the_others():
    """Runs that have started are recorded, and the others never run."""
    three_started = threading.Barrier(3)
    release = threading.Event()
    executed = []

    class _Config(RunConfiguration):
        def __call__(self, scenario):
            executed.append(scenario.x)
            if scenario.x < 3:
                three_started.wait(timeout=10)
            if scenario.x == 0:
                raise ValueError("first failure")
            release.wait(timeout=10)
            return super().__call__(scenario)

    class _Store(InMemoryStore):
        def mark_failed(self, run_id, failure):
            super().mark_failed(run_id, failure)
            # let the other runs finish only after the sweep was canceled
            threading.Timer(0.2, release.set).start()

    store = _Store()
    with (
        ThreadPoolExecutor(max_workers=3) as ex,
        pytest.raises(TooManyFailuresException),
    ):
        run_scenarios(
            [Scenario(x=i) for i in range(20)],
            _Config(_DummyModel, until=3),
            executor=ex,
            store=store,
            progress=False,
            max_failures=0,
        )

    # the thread of the failed run may have started one more run before the cancel
    assert len(executed) in (3, 4)
    assert len(store.failed()) == 1
    assert len(store.succeeded()) == len(executed) - 1
    assert len(store.pending()) == 20 - len(executed)


def test_max_failures_in_a_process_pool():
    """Stopping a sweep in a process pool leaves the runs that didn't start pending."""
    store = InMemoryStore()
    with (
        ProcessPoolExecutor(max_workers=1) as ex,
        pytest.raises(TooManyFailuresException) as e,
    ):
        run_scenarios(
            [Scenario(x=i, should_fail=True) for i in range(200)],
            _ConditionalConfig(_DummyModel, until=3),
            executor=ex,
            store=store,
            progress=False,
            max_failures=0,
        )

    assert len(store.failed()) == e.value.n_failed
    assert len(store.failed()) + len(store.pending()) == 200


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_sweep_that_is_interrupted_cancels_the_waiting_runs(error):
    """Runs that nobody will record are not done after an interrupt or an error."""
    release = threading.Event()
    executed = []

    class _Config(RunConfiguration):
        def __call__(self, scenario):
            executed.append(scenario.x)
            if scenario.x > 0:
                release.wait(timeout=10)
            return super().__call__(scenario)

    class _Store(InMemoryStore):
        def mark_succeeded(self, ref):
            super().mark_succeeded(ref)
            # let the second run finish only after the sweep was interrupted
            threading.Timer(0.2, release.set).start()
            raise error

    store = _Store()
    with ThreadPoolExecutor(max_workers=1) as ex, pytest.raises(error):
        run_scenarios(
            [Scenario(x=i) for i in range(20)],
            _Config(_DummyModel, until=3),
            executor=ex,
            store=store,
            progress=False,
        )

    # the second run may have started before the interrupt
    assert len(executed) <= 2
    assert len(store.succeeded()) == 1
    assert len(store.pending()) == 19


class _FailingSubmit(ThreadPoolExecutor):
    """An executor that raises an error when the fourth run is submitted."""

    def __init__(self, error):
        super().__init__(max_workers=1)
        self.error = error
        self.release = threading.Event()
        self.n_submitted = 0

    def submit(self, fn, *args):
        self.n_submitted += 1
        if self.n_submitted == 4:
            # let the first run finish only after the sweep has ended
            threading.Timer(0.2, self.release.set).start()
            raise self.error
        return super().submit(self._wait_and_run, fn, *args)

    def _wait_and_run(self, fn, *args):
        self.release.wait(timeout=10)
        return fn(*args)


def test_interrupt_while_submitting_cancels_the_waiting_runs():
    """The runs that were submitted before the interrupt are not done either."""
    executed = []

    class _Config(RunConfiguration):
        def __call__(self, scenario):
            executed.append(scenario.x)
            return super().__call__(scenario)

    store = InMemoryStore()
    scenarios = [Scenario(x=i) for i in range(6)]
    with _FailingSubmit(KeyboardInterrupt()) as ex, pytest.raises(KeyboardInterrupt):
        run_scenarios(
            scenarios,
            _Config(_DummyModel, until=3),
            executor=ex,
            store=store,
            progress=False,
        )

    assert len(executed) <= 1  # the first run may have started
    assert len(store.pending()) == 6


def test_pool_that_breaks_while_submitting_aborts_the_runs():
    """The result doesn't depend on whether all runs were submitted by then."""
    store = InMemoryStore()
    with (
        _FailingSubmit(BrokenExecutor("worker died")) as ex,
        pytest.warns(UserWarning, match="6 of 6 runs did not succeed"),
    ):
        run_scenarios(
            [Scenario(x=i) for i in range(6)],
            RunConfiguration(_DummyModel, until=3),
            executor=ex,
            store=store,
            progress=False,
        )

    assert len(store.aborted()) == 6


def test_max_failures_keeps_canceled_runs_pending_when_the_pool_breaks():
    """Only the runs that had started are aborted if the pool breaks after the stop."""

    class _StartedRun(Future):
        """A run that can't be canceled, and whose worker dies after the attempt."""

        def cancel(self):
            if not self.done():
                self.set_exception(BrokenExecutor("worker died"))
            return False

    class _Executor:
        """The first run fails, the second has started and the others are waiting."""

        def __init__(self):
            self.n_submitted = 0

        def submit(self, fn, *args):
            self.n_submitted += 1
            if self.n_submitted == 2:
                return _StartedRun()
            future = Future()
            if self.n_submitted == 1:
                future.set_result(fn(*args))
            return future

    store = InMemoryStore()
    with pytest.raises(TooManyFailuresException, match="4 runs were not started") as e:
        run_scenarios(
            [Scenario(x=i, should_fail=True) for i in range(6)],
            _ConditionalConfig(_DummyModel, until=3),
            executor=_Executor(),
            store=store,
            progress=False,
            max_failures=0,
        )

    assert e.value.n_failed == 1
    assert len(store.failed()) == 1
    assert len(store.aborted()) == 1
    assert len(store.pending()) == e.value.n_pending == 4


def test_max_failures_does_not_count_aborted_runs():
    """Runs aborted by a broken pool give a warning, not an exception."""
    with (
        ProcessPoolExecutor(max_workers=1) as ex,
        pytest.warns(UserWarning, match="4 of 4 runs"),
    ):
        store = run_scenarios(
            [Scenario(x=i) for i in range(4)],
            RunConfiguration(_WorkerKillModel, until=3),
            executor=ex,
            progress=False,
            max_failures=0,
        )
    assert len(store.aborted()) == 4


@pytest.mark.parametrize(
    ("max_failures", "error"),
    [(-1, ValueError), (0.0, ValueError), (1.5, ValueError), (True, TypeError)],
)
def test_invalid_max_failures_raises_before_anything_runs(max_failures, error):
    """An invalid limit is refused by name, before the store is written to."""
    store = InMemoryStore()
    with pytest.raises(error, match="max_failures"):
        run_scenarios(
            [Scenario()],
            RunConfiguration(_DummyModel, until=3),
            store=store,
            max_failures=max_failures,
        )
    assert len(store.pending()) == 0


def test_run_scenarios_aborts_on_broken_pool():
    """A hard worker death aborts every unrun scenario and does not raise.

    Every _WorkerKillModel calls os._exit on run, so no run can complete: the
    pool breaks on the first future and all four runs flip PENDING -> ABORTED.
    Asserting the exact partition (4 aborted, 0 of everything else) distinguishes
    correct bulk-marking from a partial-marking bug that == 4 catches but > 0
    would not.
    """
    scenarios = [Scenario(x=i) for i in range(4)]
    with (
        ProcessPoolExecutor(max_workers=2) as ex,
        pytest.warns(
            UserWarning,
            match=r"4 of 4 runs.*\(aborted\): BrokenProcessPool: .*[^.]\. See store",
        ),
    ):
        store = run_scenarios(
            scenarios,
            RunConfiguration(_WorkerKillModel, until=3),
            executor=ex,
            progress=False,
        )

    # returns, does not raise
    assert len(store.aborted()) == 4
    assert len(store.succeeded()) == 0
    assert len(store.failed()) == 0
    assert len(store.pending()) == 0

    for rec in store.aborted().values():
        assert rec.failure.origin is FailureOrigin.ABORTED
        assert rec.failure.exception_type == "BrokenProcessPool"


def test_run_scenarios_partial_abort():
    """Runs that finish before the pool breaks are SUCCEEDED; the rest become ABORTED.

    With max_workers=1 the pool processes tasks in submission order. Scenario 0
    completes successfully before scenario 1 starts. Scenario 1 kills the worker,
    so its future surfaces as BrokenExecutor before _record can mark it — leaving
    scenarios 1, 2, and 3 all PENDING when the outer handler fires. All three
    become ABORTED.
    """
    scenarios = [
        Scenario(x=0, should_kill=False),
        Scenario(x=1, should_kill=True),
        Scenario(x=2, should_kill=False),
        Scenario(x=3, should_kill=False),
    ]
    with (
        ProcessPoolExecutor(max_workers=1) as ex,
        pytest.warns(UserWarning, match="3 of 4 runs"),
    ):
        store = run_scenarios(
            scenarios,
            RunConfiguration(_ConditionalKillModel, until=3),
            executor=ex,
            progress=False,
        )

    assert len(store.succeeded()) == 1
    assert len(store.aborted()) == 3
    assert len(store.failed()) == 0
    assert len(store.pending()) == 0

    succeeded_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    assert succeeded_id in store.succeeded()
    for rec in store.aborted().values():
        assert rec.failure.origin is FailureOrigin.ABORTED


def test_run_scenarios_handles_result_transport_error():
    """A non-BrokenExecutor error from future.result() records the run as failed and continues.

    This exercises the inner except-Exception branch in the executor path, which
    handles pickling failures or CancelledError on the return trip from a worker.
    A pre-failed Future simulates that condition without spawning real processes.
    """
    from concurrent.futures import Future  # noqa: PLC0415

    class _TransportErrorExecutor:
        def submit(self, fn, *args, **kwargs):
            f = Future()
            f.set_exception(RuntimeError("simulated transport error"))
            return f

    scenarios = [Scenario(x=i) for i in range(2)]
    with pytest.warns(UserWarning, match="2 of 2 runs"):
        store = run_scenarios(
            scenarios,
            RunConfiguration(_DummyModel, until=3),
            executor=_TransportErrorExecutor(),
            progress=False,
        )

    assert len(store.failed()) == 2
    assert len(store.succeeded()) == 0
    assert len(store.pending()) == 0
    assert len(store.aborted()) == 0
    for rec in store.failed().values():
        assert rec.failure.origin == FailureOrigin.WRITING
        assert rec.failure.exception_type == "RuntimeError"
        assert "transport error" in rec.failure.message


# ============================================================
# Picklability (needed for parallel execution)
# ============================================================
# These objects are pickled to/from workers once a process-pool executor
# lands. FailureInfo in particular is a primitives-only dataclass precisely
# so it pickles (a live exception's traceback object would not). Verifying
# the round-trip here keeps a regression visible on the named object rather
# than surfacing later as a PicklingError deep in the parallel machinery.


def test_run_configuration_is_picklable():
    """RunConfiguration round-trips through pickle (sent to workers)."""
    config = RunConfiguration(
        _DummyModel, until=5, model_kwargs={"w": 3}, outcomes=["a"]
    )
    restored = pickle.loads(pickle.dumps(config))  # noqa: S301
    assert restored.model_class is _DummyModel
    assert restored.until == 5
    assert restored.model_kwargs == {"w": 3}
    assert restored.outcomes == ["a"]


def test_failure_info_is_picklable():
    """FailureInfo crosses back from worker to root; primitives-only by design."""
    fi = FailureInfo(
        origin=FailureOrigin.RUNNING,
        exception_type="RuntimeError",
        message="boom",
        traceback="tb",
    )
    restored = pickle.loads(pickle.dumps(fi))  # noqa: S301
    assert restored.origin is FailureOrigin.RUNNING
    assert restored.exception_type == "RuntimeError"
    assert restored.message == "boom"


@pytest.mark.parametrize(
    ("store_kind", "separate"), [("memory", False), ("memory", True), ("disk", False)]
)
def test_run_spawned_batches_keep_all_results(
    separate, store_kind, disk_store, maybe_executor
):
    """Repeated spawning keeps every run, including separate experiments."""
    config = _DrawConfiguration(Model, until=1)
    parent = Scenario(rng=42, scenario_id=10)
    store = InMemoryStore() if store_kind == "memory" else disk_store
    first = parent.spawn_replications(2)
    if separate:
        run_scenarios(
            first, config, store=store, executor=maybe_executor, progress=False
        )
        old_outputs = {
            run_id: store.retrieve_output(run_id) for run_id in store.succeeded()
        }
        second = parent.spawn_replications(2)
        run_scenarios(
            second, config, store=store, executor=maybe_executor, progress=False
        )
        for run_id, output in old_outputs.items():
            for name, frame in output.items():
                pd.testing.assert_frame_equal(
                    frame, store.retrieve_output(run_id)[name]
                )
    else:
        second = parent.spawn_replications(2)
        run_scenarios(
            first + second, config, store=store, executor=maybe_executor, progress=False
        )
    assert set(store.succeeded()) == {RunId(10, i) for i in range(4)}
    assert len(store.read_scenarios()) == 4
    assert not store.failed()
    assert not store.pending()
    expected = Scenario(rng=42, scenario_id=10).spawn_replications(4)
    for child in expected:
        output = store.retrieve_output(RunId(10, child.replication_id))
        assert output["draws"]["draw"].tolist() == [child.rng.random()]


class _DrawConfiguration(RunConfiguration):
    """Record one random draw so batches can be compared across executors."""

    def extract_output(self, model):
        return {"draws": pa.table({"draw": [model.rng.random()]})}


def test_run_scenarios_twice_gives_the_same_draws(maybe_executor):
    """A run doesn't advance the rng of the scenario it was given."""
    config = _DrawConfiguration(Model, until=1)
    scenarios = Scenario(rng=42, scenario_id=0).spawn_replications(2)

    draws = []
    for _ in range(2):
        store = run_scenarios(
            scenarios, config, executor=maybe_executor, progress=False
        )
        draws.append(
            [
                store.retrieve_output(RunId(0, i))["draws"]["draw"].tolist()
                for i in range(2)
            ]
        )

    assert draws[0] == draws[1]


# ============================================================
# MPI preflight
# ============================================================


class _FakeMPIExecutor(ThreadPoolExecutor):
    """Stands in for mpi4py.futures.MPIPoolExecutor, which is keyed on its module."""


_FakeMPIExecutor.__module__ = "mpi4py.futures.pool"


def test_is_mpi_executor_keys_on_the_executor_module():
    """Only executors from mpi4py count; None and stdlib executors do not."""
    assert not _is_mpi_executor(None)
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert not _is_mpi_executor(executor)
    with _FakeMPIExecutor(max_workers=1) as executor:
        assert _is_mpi_executor(executor)


def test_mpi_executor_with_in_memory_store_warns(scenario_list, basic_config):
    """Funnelling every outcome through MPI to rank 0 is allowed but worth a warning."""
    with (
        _FakeMPIExecutor(max_workers=1) as executor,
        pytest.warns(UserWarning, match="MPI executor with an InMemoryStore"),
    ):
        store = run_scenarios(
            scenario_list, basic_config, executor=executor, progress=False
        )
    assert len(store.succeeded()) == len(scenario_list)


def test_mpi_executor_with_disk_store_does_not_warn(
    tmp_path, scenario_list, basic_config
):
    """DiskStore is the recommended pairing, so it passes the preflight silently."""
    with (
        _FakeMPIExecutor(max_workers=1) as executor,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        run_scenarios(
            scenario_list,
            basic_config,
            executor=executor,
            store=DiskStore(tmp_path / "store"),
            progress=False,
        )


def test_run_scenarios_disk_store_accepts_recorder_dataset_names(tmp_path):
    """Recorder dataset names with spaces or Unicode letters work with DiskStore.

    The recorder name rules allow these names, so switching the store to
    DiskStore should not fail every run at the writing stage.
    """
    names = ["agents-per day_2", "Zürich", "羊"]

    class WealthModel(Model):
        def __init__(self, scenario=None):
            super().__init__(scenario=scenario)
            self.wealth = 10.0
            self.data_recorder = Recorder(self)
            for name in names:
                state = self.states.track_model(name, fields="wealth")
                self.data_recorder.record(state)

    store_dir = tmp_path / "store"
    with DiskStore(store_dir) as store:
        run_scenarios(
            [Scenario(rng=1, scenario_id=0)],
            RunConfiguration(WealthModel, until=2),
            store=store,
            progress=False,
        )
        assert len(store.succeeded()) == 1
        output = store.retrieve_output(RunId(0, -1))
        for name in names:
            assert len(output[name]) == 3

    reloaded = DiskStore.from_directory(store_dir, Scenario)
    output = reloaded.retrieve_output(RunId(0, -1))
    for name in names:
        assert len(output[name]) == 3


def test_run_scenarios_without_until_fails_before_the_first_run():
    """A missing until gives one error, and nothing is written to the store."""
    store = InMemoryStore()
    config = RunConfiguration(Model)

    with pytest.raises(ValueError, match="until is needed"):
        run_scenarios([Scenario(rng=1)], config, store=store)
    assert store.read_scenarios() == []


def test_resume_scenarios_without_until_raises():
    """resume_scenarios checks until as well."""
    store = InMemoryStore()
    store.write_scenarios([Scenario(rng=1)], RunConfiguration(Model))

    with pytest.raises(ValueError, match="until is needed"):
        resume_scenarios(RunConfiguration(Model), store)


def test_default_run_model_without_until_raises():
    """Calling run_model directly gives the same message."""
    with pytest.raises(ValueError, match="until is needed"):
        RunConfiguration(Model).run_model(Model())


def test_own_run_model_does_not_need_until():
    """A configuration with its own run_model runs without until."""

    class OwnRun(RunConfiguration):
        def run_model(self, model):
            model.run_until(3)

        def extract_output(self, model):
            return {"end": pa.table({"final_time": [model.time]})}

    store = run_scenarios(
        [Scenario(rng=1)], OwnRun(Model), store=InMemoryStore(), progress=False
    )
    assert not store.failed()
    assert len(store.succeeded()) == 1
