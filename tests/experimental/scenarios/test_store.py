"""Tests for InMemoryStore and the store-side exceptions it raises."""

import numpy as np
import pyarrow as pa
import pytest

from mesa.experimental.scenarios import (
    RunConfiguration,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
)
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import (
    InMemoryStore,
    RunId,
    Status,
    check_same_config,
)
from mesa.scenarios import Scenario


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


@pytest.mark.parametrize(
    ("stored", "current"),
    [
        ({"coverage": 1}, {"coverage": 1.0}),
        ({"coverage": 1}, {"coverage": True}),
        ({"model_kwargs": {"a": 1}}, {"model_kwargs": {"a": 1.0}}),
        ({"until": 10}, {"until": 10.0}),
    ],
)
def test_check_same_config_rejects_equal_values_of_another_type(stored, current):
    """Values that compare equal in Python still count as another config."""
    with pytest.raises(ValueError, match="results of one config"):
        check_same_config(stored, current)
    # the order in a dict doesn't matter
    check_same_config({"a": {"b": 1, "c": 2}}, {"a": {"c": 2, "b": 1}})


def test_store_retrieve_output_returns_copy(populated_store):
    """Changing a retrieved dict doesn't change the store."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    table = pa.table({"x": [1]})
    store.mark_succeeded(store.writer().to_reference(run_id, {"results": table}))

    store.retrieve_output(run_id)["extra"] = table

    assert store.retrieve_output(run_id) == {"results": table}


def test_store_retrieve_output_pending_raises(populated_store):
    """Test the retrieve output of the store while status is pending."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    with pytest.raises(ScenarioNotReadyException) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id


@pytest.mark.parametrize("origin", [FailureOrigin.EXTRACTING, FailureOrigin.ABORTED])
def test_store_failure(populated_store, origin):
    """Asking for the output of a run without a result raises its failure."""
    store, scenarios = populated_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(origin, "KeyError", "missing key", "tb")
    store.mark_failed(run_id, failure)

    assert store.check_status(run_id) == Status.FAILED
    with pytest.raises(ScenarioFailedException) as exc_info:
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
    ],
)
def test_exception_constructors(exc_class, kwargs):
    """Test exception constructors."""
    exc = exc_class(**kwargs)
    assert str(exc)
    assert exc.run_id == kwargs.get("run_id")
