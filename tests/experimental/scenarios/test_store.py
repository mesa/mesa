"""Tests for InMemoryStore and the store-side exceptions it raises."""

import numpy as np
import pyarrow as pa
import pytest

from mesa.experimental.scenarios import (
    RunConfiguration,
    Scenario,
    ScenarioAbortedException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
)
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import (
    InMemoryStore,
    RunId,
    Status,
)


def test_store_accepts_new_scenarios_with_the_same_config(
    populated_store, basic_config
):
    """Adding a scenario keeps the others, but one that is there already raises."""
    store, scenarios = populated_store
    new = Scenario(rng=1, scenario_id=99)
    store.write_scenarios([new], basic_config)
    assert store.read_scenarios() == [*scenarios, new]

    with pytest.raises(ValueError, match="already holds 1 of these scenarios"):
        store.write_scenarios([Scenario(rng=1, scenario_id=100), new], basic_config)
    assert store.read_scenarios() == [*scenarios, new]


def test_store_refuses_scenarios_with_another_config(populated_store, basic_config):
    """The store only keeps one config, so it couldn't resume both."""
    store, scenarios = populated_store
    other = RunConfiguration(basic_config.model_class, until=basic_config.until + 1)
    with pytest.raises(ValueError, match="results of one config, but until was"):
        store.write_scenarios([Scenario(rng=1, scenario_id=99)], other)
    assert store.read_scenarios() == scenarios


def test_store_initial_status_is_pending(populated_store):
    """Test the initial status of the store."""
    store, scenarios = populated_store
    for scenario in scenarios:
        run_id = RunId(scenario.scenario_id, scenario.replication_id)
        assert store.check_status(run_id) == Status.PENDING


def test_store_mark_succeeded(populated_store):
    """Test the marked status of the store for successes."""
    store, scenarios = populated_store
    scenario = scenarios[0]
    run_id = RunId(scenario.scenario_id, scenario.replication_id)
    writer = store.writer()
    outcome = {"results": pa.table({"x": [1]})}
    ref = writer.to_reference(run_id, outcome)
    store.mark_succeeded(ref)

    assert store.check_status(run_id) == Status.SUCCEEDED
    output = store.retrieve_output(run_id)
    assert "results" in output


def test_store_retrieve_output_returns_copy(populated_store):
    """Changing a retrieved dict, or a value in a DataFrame, doesn't change the store."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    writer = store.writer()
    outcome = {"results": pa.table({"x": [1]})}
    ref = writer.to_reference(run_id, outcome)
    store.mark_succeeded(ref)

    output = store.retrieve_output(run_id)
    output["results"].loc[0, "x"] = 999
    output["extra"] = 2

    reloaded = store.retrieve_output(run_id)
    assert list(reloaded.keys()) == ["results"]
    assert reloaded["results"]["x"].tolist() == [1]


def test_store_retrieve_output_pending_raises(populated_store):
    """Test the retrieve output of the store while status is pending."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    with pytest.raises(ScenarioNotReadyException) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id


@pytest.mark.parametrize(
    ("mark", "origin", "status", "exception"),
    [
        (
            "mark_failed",
            FailureOrigin.EXTRACTING,
            Status.FAILED,
            ScenarioFailedException,
        ),
        (
            "mark_aborted",
            FailureOrigin.ABORTED,
            Status.ABORTED,
            ScenarioAbortedException,
        ),
    ],
)
def test_store_failure(populated_store, mark, origin, status, exception):
    """Asking for the output of a run without a result raises its failure."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(origin, "KeyError", "missing key", "tb")
    getattr(store, mark)(run_id, failure)

    assert store.check_status(run_id) == status
    with pytest.raises(exception) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id
    assert exc_info.value.failure is failure
    for text in (origin.value, "KeyError", "missing key"):
        assert text in str(exc_info.value)


def test_store_unknown_run_id_raises():
    """Test the unknown run_id raises exception."""
    store = InMemoryStore()
    with pytest.raises(ScenarioNotFoundException) as exc_info:
        store.check_status(RunId(999, -1))
    assert exc_info.value.run_id == RunId(999, -1)


def test_store_status(populated_store):
    """Every run is listed under its status."""
    store, scenarios = populated_store
    run_ids = [RunId(s.scenario_id, s.replication_id) for s in scenarios]
    assert store.status()["status"].to_list() == ["PENDING"] * 3

    store.mark_succeeded(store.writer().to_reference(run_ids[0], {}))
    store.mark_failed(run_ids[1], FailureInfo(FailureOrigin.RUNNING, "E", "m", ""))

    status = store.status()
    assert list(status.columns) == ["status"]
    assert status["status"].to_list() == ["SUCCEEDED", "FAILED", "PENDING"]
    assert list(status.index) == [(r.scenario_id, r.replication_id) for r in run_ids]
    assert status.index.get_level_values("replication_id").dtype == np.int64
    assert set(store.succeeded()) == {run_ids[0]}
    assert set(store.failed()) == {run_ids[1]}
    assert set(store.pending()) == {run_ids[2]}

    aborted = FailureInfo(FailureOrigin.ABORTED, "E", "m", "")
    store.mark_aborted(run_ids[2], aborted)
    assert set(store.aborted()) == {run_ids[2]}
    assert set(store.pending()) == set()


# ============================================================
# Exception constructors
# ============================================================


@pytest.mark.parametrize(
    "exc_class, kwargs",
    [
        (ScenarioNotFoundException, {}),
        (ScenarioNotFoundException, {"run_id": RunId(1, -1)}),
        (ScenarioNotReadyException, {}),
        (ScenarioNotReadyException, {"run_id": RunId(2, 0)}),
        (ScenarioFailedException, {}),
        (ScenarioFailedException, {"run_id": RunId(3, 1)}),
        (
            ScenarioFailedException,
            {
                "run_id": RunId(4, 2),
                "failure": FailureInfo(
                    FailureOrigin.RUNNING, "RuntimeError", "boom", "tb"
                ),
            },
        ),
        (ScenarioAbortedException, {}),
        (ScenarioAbortedException, {"run_id": RunId(5, 0)}),
        (
            ScenarioAbortedException,
            {
                "run_id": RunId(6, 1),
                "failure": FailureInfo(
                    FailureOrigin.ABORTED, "BrokenProcessPool", "pool died", "tb"
                ),
            },
        ),
    ],
)
def test_exception_constructors(exc_class, kwargs):
    """Test exception constructors."""
    exc = exc_class(**kwargs)
    assert str(exc)
    assert exc.run_id == kwargs.get("run_id")


def test_scenario_failed_exception_message_includes_failure_detail():
    """Test scenario failed exception message including failure detail."""
    failure = FailureInfo(
        origin=FailureOrigin.EXTRACTING,
        exception_type="KeyError",
        message="missing key",
        traceback="...",
    )
    exc = ScenarioFailedException(run_id=RunId(5, 0), failure=failure)
    assert "extracting" in str(exc)
    assert "KeyError" in str(exc)
    assert "missing key" in str(exc)
    assert exc.failure is failure


def test_scenario_aborted_exception_message_includes_failure_detail():
    """Test scenario aborted exception message including failure detail."""
    failure = FailureInfo(
        origin=FailureOrigin.ABORTED,
        exception_type="BrokenProcessPool",
        message="worker died",
        traceback="...",
    )
    exc = ScenarioAbortedException(run_id=RunId(5, 0), failure=failure)
    assert "aborted" in str(exc)
    assert "BrokenProcessPool" in str(exc)
    assert "worker died" in str(exc)
    assert exc.failure is failure


# ============================================================
# Picklability (needed for parallel execution)
# ============================================================


def test_writer_is_picklable():
    """The writer handed to workers round-trips through pickle."""
    writer = InMemoryStore().writer()
    restored = pickle.loads(pickle.dumps(writer))  # noqa: S301
    assert isinstance(restored, InMemoryWriter)


def test_inmemory_reference_is_picklable():
    """References cross back from worker to root; they must pickle."""
    ref = InMemoryReference(RunId(1, 0), {"results": pa.table({"x": [1]})})
    restored = pickle.loads(pickle.dumps(ref))  # noqa: S301
    assert restored.run_id == RunId(1, 0)
    assert "results" in restored.payload
