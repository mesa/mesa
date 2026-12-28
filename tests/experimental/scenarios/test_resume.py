"""Tests for resume_scenarios."""

import dataclasses
import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from conftest import _DummyModel

from mesa import Model
from mesa.experimental.scenarios import (
    DiskStore,
    FailureOrigin,
    InMemoryStore,
    RunConfiguration,
    Scenario,
    ScenarioDataMissingException,
    TooManyFailuresException,
    resume_scenarios,
    run_scenarios,
    store_metadata,
)
from mesa.experimental.scenarios.exceptions import FailureInfo
from mesa.experimental.scenarios.store import RunId


class _RandomModel(Model):
    """A model whose result depends on its random numbers."""

    def __init__(self, scenario=None):
        super().__init__(scenario=scenario)
        self.total = 0.0

    def step(self):
        self.total += self.random.random() + self.rng.random()


class _Config(RunConfiguration):
    """Returns x rows, and fails or kills the worker for some scenarios.

    Which ones isn't part of the description of the config, just like a bug in
    the code isn't.
    """

    def __init__(self, *args, fail=(), kill=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._fail = fail
        self._kill = kill

    def extract_output(self, model):
        x = model.scenario.x
        if x in self._fail:
            raise ValueError("bug")
        if x in self._kill:
            import os  # noqa: PLC0415

            os._exit(1)
        return {"out": pd.DataFrame({"total": [model.total] * x})}


def _config(**kwargs):
    return _Config(_RandomModel, until=3, **kwargs)


def _scenarios(n=8):
    return Scenario.from_dataframe(pd.DataFrame({"x": range(n)}), rng=42)


def _results(store):
    return {
        run_id: store.retrieve_output(run_id)["out"]["total"].tolist()
        for run_id in store.succeeded()
    }


def _expected(n=8):
    return _results(run_scenarios(_scenarios(n), _config(), progress=False))


@pytest.fixture(params=["memory", "disk"])
def new_store(request, tmp_path):
    """Return a function that makes a store, and one that loads it again."""
    if request.param == "memory":
        return InMemoryStore, lambda store: store

    def _reload(store):
        store.close()
        return DiskStore.from_directory(store.store_dir, Scenario)

    return lambda: DiskStore(tmp_path / "store"), _reload


@pytest.mark.filterwarnings("ignore:.*did not succeed")
def test_resume_after_broken_executor(new_store, maybe_executor):
    """The aborted runs are repeated, with the results of an unbroken sweep."""
    make, reload = new_store
    store = make()
    with ProcessPoolExecutor(2) as broken:
        run_scenarios(_scenarios(), _config(kill={5}), store=store, executor=broken)
    assert store.aborted()

    store = reload(store)
    assert resume_scenarios(_config(), store, executor=maybe_executor) is store

    assert _results(store) == _expected()
    assert _results(reload(store)) == _expected()


def test_resume_does_pending_runs_only(new_store):
    """Runs that were never started are done, and finished runs are kept."""
    make, reload = new_store
    store = make()
    with pytest.raises(TooManyFailuresException):
        run_scenarios(_scenarios(), _config(fail={3}), store=store, max_failures=0)
    store = reload(store)
    pending = set(store.pending())
    assert len(pending) == 4

    executed = []

    class _Spy(_Config):
        def __call__(self, scenario):
            executed.append(RunId(scenario.scenario_id, scenario.replication_id))
            return super().__call__(scenario)

    _Spy.__qualname__ = "_Config"
    with pytest.warns(match="1 of 8 runs failed before"):
        resume_scenarios(_Spy(_RandomModel, until=3), store)

    assert set(executed) == pending
    assert len(store.succeeded()) == 7
    # an error in the model isn't repeated by default
    (failure,) = (record.failure for record in store.failed().values())
    assert failure.origin is FailureOrigin.EXTRACTING


@pytest.mark.filterwarnings("ignore:.*failed before")
@pytest.mark.parametrize(
    ("retry", "repeated"),
    [
        (None, {"WRITING", "ABORTED"}),
        ((), set()),
        (FailureOrigin.RUNNING, {"RUNNING"}),
        ({FailureOrigin.INSTANTIATING}, {"INSTANTIATING"}),
        (FailureOrigin, {origin.name for origin in FailureOrigin}),
    ],
)
def test_retry_selects_failures(new_store, retry, repeated):
    """Only runs that failed for a reason in retry are repeated."""
    make, reload = new_store
    store = make()
    scenarios = _scenarios(len(FailureOrigin))
    store.write_scenarios(scenarios, _config())
    for scenario, origin in zip(scenarios, FailureOrigin, strict=True):
        run_id = RunId(scenario.scenario_id, scenario.replication_id)
        mark = (
            store.mark_aborted if origin is FailureOrigin.ABORTED else store.mark_failed
        )
        mark(run_id, FailureInfo(origin, "E", "m", ""))
    store = reload(store)

    kwargs = {} if retry is None else {"retry": retry}
    resume_scenarios(_config(), store, **kwargs)

    names = [origin.name for origin in FailureOrigin]
    assert {names[run_id.scenario_id] for run_id in store.succeeded()} == repeated


class _ScenarioRngModel(Model):
    """A model that draws numbers from the generator of its scenario."""

    def __init__(self, scenario=None):
        super().__init__(scenario=scenario)
        self.total = 0.0

    def step(self):
        self.total += self.scenario.rng.random()


@pytest.mark.filterwarnings("ignore:.*did not succeed")
@pytest.mark.parametrize("executor", [None, ThreadPoolExecutor, ProcessPoolExecutor])
def test_repeated_runs_draw_the_same_numbers_from_the_scenario(new_store, executor):
    """A run doesn't change the generator of the scenario in the store."""
    make, _ = new_store
    store = make()  # not loaded again, so it holds the scenarios themselves
    if executor is ThreadPoolExecutor and isinstance(store, DiskStore):
        pytest.skip("a DiskStore can't be used with threads")
    scenarios = _scenarios()
    data = [1, 2]
    scenarios.append(Scenario(rng=1, x=8, scenario_id=8, data=data))

    def config(**kwargs):
        return _Config(_ScenarioRngModel, until=3, **kwargs)

    expected = InMemoryStore()
    run_scenarios(scenarios, config(), store=expected, progress=False)

    with executor(2) if executor else nullcontext() as ex:
        run_scenarios(scenarios, config(fail=range(9)), executor=ex, store=store)
        assert len(store.failed()) == 9
        resume_scenarios(config(), store, executor=ex, retry=FailureOrigin)

    assert _results(store) == _results(expected)
    assert scenarios[-1].data is data


def test_resume_warns_about_failures_that_are_not_repeated(new_store):
    """Runs that failed before are mentioned for as long as they aren't repeated."""
    make, reload = new_store
    store = make()
    with pytest.warns(match="did not succeed"):
        run_scenarios(_scenarios(), _config(fail={3, 5}), store=store)
    store = reload(store)

    for retry in [(FailureOrigin.ABORTED,), ()]:
        with pytest.warns(match="2 of 8 runs failed before .* retry") as record:
            resume_scenarios(_config(), store, retry=retry)
        assert [warning.filename for warning in record] == [__file__]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is missing after this one
        resume_scenarios(_config(), store, retry=FailureOrigin)
    assert _results(store) == _expected()


def test_retry_rejects_other_values(new_store):
    """Something else than a FailureOrigin raises before the store changes."""
    make, _ = new_store
    store = run_scenarios(_scenarios(2), _config(), store=make())
    with pytest.raises(ValueError, match="crash"):
        resume_scenarios(_config(), store, retry=["crash"])


@pytest.mark.filterwarnings("ignore:.*did not succeed", "ignore:.*failed before")
def test_run_marked_for_retry_stays_pending(tmp_path):
    """A run that was going to be repeated is pending if the resume is cut short."""
    with DiskStore(tmp_path) as store:
        run_scenarios(_scenarios(4), _config(fail={1, 2}), store=store)

    store = DiskStore.from_directory(tmp_path, Scenario)
    with pytest.raises(TooManyFailuresException):
        resume_scenarios(
            _config(fail={1, 2}), store, retry=FailureOrigin, max_failures=0
        )
    store.close()

    # no retry needed, because the run that wasn't repeated is recorded as pending
    store = DiskStore.from_directory(tmp_path, Scenario)
    (failed,), (pending,) = store.failed(), store.pending()
    assert {failed.scenario_id, pending.scenario_id} == {1, 2}
    resume_scenarios(_config(), store)
    assert list(store.failed()) == [failed]


def test_resume_does_the_runs_in_random_order(new_store):
    """Every resume has another order, which doesn't change the results."""
    make, reload = new_store
    executed = []

    class _Spy(_Config):
        def __call__(self, scenario):
            executed.append(scenario.x)
            return super().__call__(scenario)

    config = _Spy(_RandomModel, until=3)
    store = make()
    store.write_scenarios(_scenarios(30), config)
    store = reload(store)
    resume_scenarios(config, store)

    assert executed != sorted(executed)
    assert sorted(executed) == list(range(30))
    assert _results(store) == _expected(30)
    assert [s.x for s in store.read_scenarios()] == list(range(30))


def test_max_failures_is_a_fraction_of_the_resumed_runs(new_store):
    """max_failures only looks at the runs that are done now."""
    make, reload = new_store
    store = make()
    with pytest.raises(TooManyFailuresException):
        run_scenarios(_scenarios(), _config(fail={3}), store=store, max_failures=0)

    with pytest.raises(TooManyFailuresException):  # 2 of the 4 runs, not of 8
        resume_scenarios(_config(fail={5, 6}), reload(store), max_failures=0.25)


def test_resume_finished_sweep_does_nothing(new_store):
    """Resuming a sweep that is complete keeps all results."""
    make, reload = new_store
    store = reload(run_scenarios(_scenarios(), _config(), store=make()))
    resume_scenarios(_config(), store, max_failures=0.5)
    assert _results(store) == _expected()


def test_resume_with_used_generator(new_store):
    """A scenario whose own generator was used gives the same results again."""
    make, reload = new_store

    def _used():
        rng = np.random.default_rng(1)
        rng.random(3)
        return [Scenario(x=2, rng=rng)]

    expected = list(_results(run_scenarios(_used(), _config())).values())
    with pytest.warns(match="did not succeed"):
        store = run_scenarios(_used(), _config(fail={2}), store=make())
    store = reload(store)
    resume_scenarios(_config(), store, retry=FailureOrigin)
    assert list(_results(store).values()) == expected


# ============================================================
# The config has to be the same
# ============================================================


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (_Config(_RandomModel, until=4), "until was 3 and is now 4"),
        (_Config(_RandomModel, until=3.0), "until was 3 and is now 3.0"),
        (_Config(_DummyModel, until=3), "model_class"),
        (RunConfiguration(_RandomModel, until=3), "class was '_Config'"),
        (_Config(_RandomModel, until=3, model_kwargs={"a": 1}), "model_kwargs"),
        (_Config(_RandomModel, until=3, outcomes="out"), "outcomes"),
    ],
)
def test_other_config_raises(new_store, config, match):
    """Another config raises, and leaves the store as it was."""
    make, reload = new_store
    store = make()
    with pytest.warns(match="did not succeed"):
        run_scenarios(_scenarios(3), _config(fail={1}), store=store)
    store = reload(store)
    before = store.status()

    with pytest.raises(ValueError, match=match):
        resume_scenarios(config, store, retry=FailureOrigin)

    pd.testing.assert_frame_equal(store.status(), before)
    if isinstance(store, DiskStore):
        manifest = store_metadata.read_store_manifest(store.store_dir)
        assert len(manifest["sessions"]) == 1


def test_resume_refuses_model_kwargs_that_only_change_type(new_store):
    """``1`` and ``1.0`` are different configs, even though Python sees them as equal."""

    class _CoverageModel(_RandomModel):
        def __init__(self, scenario=None, coverage=1):
            super().__init__(scenario=scenario)
            self.coverage = coverage

    make, reload = new_store
    store = make()
    run_scenarios(
        _scenarios(2),
        _Config(_CoverageModel, until=3, model_kwargs={"coverage": 1}),
        store=store,
        progress=False,
    )
    store = reload(store)
    before = store.status()

    with pytest.raises(ValueError, match="model_kwargs"):
        resume_scenarios(
            _Config(_CoverageModel, until=3, model_kwargs={"coverage": 1.0}),
            store,
        )

    pd.testing.assert_frame_equal(store.status(), before)


def test_describe_survives_json():
    """The description is the same after a round trip through JSON."""
    config = RunConfiguration(
        _DummyModel,
        until=np.int64(5),
        model_args=[(1, 2), np.float64(0.5), math.nan, _DummyModel, object()],
        model_kwargs={"n": np.int32(3), "flags": {1: True}, "array": np.zeros(2)},
    )
    config.extra = FailureOrigin.RUNNING
    config._cache = object()

    description = config.describe()

    assert json.loads(json.dumps(description, allow_nan=False)) == description
    assert description == {
        "class": "RunConfiguration",
        "model_class": {"object": "_DummyModel"},
        "model_args": [
            [1, 2],
            0.5,
            "nan",
            {"object": "_DummyModel"},
            {"object": "object"},
        ],
        "model_kwargs": {
            "n": 3,
            "flags": {"1": True},
            "array": {"object": "ndarray"},
        },
        "until": 5,
        "data_recorder_attr_name": "data_recorder",
        "outcomes": None,
        "extra": "FailureOrigin.RUNNING",
    }


# ============================================================
# DiskStore
# ============================================================


def test_resume_adds_a_session(tmp_path):
    """Every resume gets its own session, with its own provenance."""
    with DiskStore(tmp_path) as store:
        run_scenarios(_scenarios(2), _config(), store=store)
        first = store.session
        resume_scenarios(_config(), store)  # also without loading it again

        sessions = store_metadata.read_store_manifest(tmp_path)["sessions"]
        assert [s["id"] for s in sessions] == [first, store.session]
        assert first != store.session
        assert all("mesa_version" in s["provenance"] for s in sessions)


def test_resume_warns_if_the_code_changed(tmp_path, monkeypatch):
    """Another Mesa version or commit only gives a warning."""

    def _provenance(version, commit):
        monkeypatch.setattr(
            store_metadata,
            "collect_provenance",
            lambda **_: {"mesa_version": version, "git": {"commit": commit}},
        )

    _provenance("4.0", "abc")
    with DiskStore(tmp_path) as store:
        run_scenarios(_scenarios(2), _config(), store=store)

    _provenance("4.1", "def")
    with (
        pytest.warns(match="Mesa version was 4.0 .* now 4.1"),
        pytest.warns(match="git commit of the model was abc") as record,
        DiskStore.from_directory(tmp_path, Scenario) as store,
    ):
        resume_scenarios(_config(), store)
    assert {warning.filename for warning in record} == {__file__}


def test_lost_data_is_found_and_repeated(tmp_path):
    """A succeeded run whose rows are gone raises on reading, and is repeated."""
    with DiskStore(tmp_path) as store, ProcessPoolExecutor(1) as ex:
        run_scenarios(_scenarios(), _config(), store=store, executor=ex)
    (file,) = tmp_path.glob("outputs/out/*")
    content = file.read_bytes()
    file.write_bytes(content[: len(content) // 2])

    store = DiskStore.from_directory(tmp_path, Scenario)
    lost = set()
    for run_id in store.succeeded():
        try:
            store.retrieve_output(run_id)
        except ScenarioDataMissingException as e:
            assert e.outputs == ["out"]
            lost.add(run_id)
    assert 0 < len(lost) < 7
    assert set(store._find_lost_runs()) == lost

    with pytest.warns(match=f"data of {len(lost)} runs"):
        resume_scenarios(_config(), store)
    assert _results(store) == _expected()


def test_lost_file_is_found_and_repeated(tmp_path):
    """The same if a whole file is gone, except for a run without any rows."""
    with DiskStore(tmp_path) as store:
        run_scenarios(_scenarios(3), _config(), store=store)
    (file,) = tmp_path.glob("outputs/out/*")
    file.write_bytes(b"")

    store = DiskStore.from_directory(tmp_path, Scenario)
    with pytest.warns(match="data of 2 runs"):
        resume_scenarios(_config(), store)
    assert len(store.succeeded()) == 3
    for run_id in store.succeeded():
        assert len(store.retrieve_output(run_id)["out"]) == run_id.scenario_id


def test_resume_after_the_last_newline_was_lost(tmp_path):
    """A run whose line in the log lost its newline is repeated right away."""
    with DiskStore(tmp_path) as store:
        run_scenarios(_scenarios(4), _config(), store=store)
    log = tmp_path / store_metadata.STATUS_LOG
    log.write_bytes(log.read_bytes().removesuffix(b"\n"))

    with pytest.warns(match="torn"):
        store = DiskStore.from_directory(tmp_path, Scenario)
    assert [run_id.scenario_id for run_id in store.pending()] == [3]
    with store, pytest.warns(match="torn"):
        resume_scenarios(_config(), store)

    store = DiskStore.from_directory(tmp_path, Scenario)
    assert _results(store) == _expected(4)


def test_resume_keeps_the_type_of_parameters(tmp_path):
    """A resumed run gets the same tuples and dict keys as the first run."""

    class _Shares(_Config):
        def extract_output(self, model):
            if "fail" in self._fail:
                raise ValueError("bug")
            shares = model.scenario.shares
            return {"out": pd.DataFrame({"total": [shares.get((1, 2), 0.0)]})}

    with (
        DiskStore(tmp_path) as store,
        pytest.warns(match="did not succeed"),
    ):
        run_scenarios(
            [Scenario(shares={(1, 2): 0.5}, rng=1)],
            _Shares(_RandomModel, until=3, fail={"fail"}),
            store=store,
        )

    store = DiskStore.from_directory(tmp_path, Scenario)
    resume_scenarios(_Shares(_RandomModel, until=3), store, retry=FailureOrigin)
    assert list(_results(store).values()) == [[0.5]]


def test_resume_uses_the_declared_schemas(tmp_path):
    """Schemas given to the first DiskStore also apply after a resume."""
    schemas = {"out": pa.schema([pa.field("total", pa.float32())])}
    with (
        DiskStore(tmp_path, schemas=schemas) as store,
        pytest.warns(match="did not succeed"),
    ):
        run_scenarios(_scenarios(3), _config(fail={1, 2}), store=store)

    store = DiskStore.from_directory(tmp_path, Scenario)
    assert store.schemas == schemas
    resume_scenarios(_config(), store, retry=FailureOrigin)
    for run_id in store.succeeded():
        assert store.retrieve_output(run_id)["out"]["total"].dtype == np.float32


def test_resume_needs_a_loaded_store(tmp_path):
    """A new or closed DiskStore on an existing directory can't be resumed."""
    store = DiskStore(tmp_path)
    run_scenarios(_scenarios(2), _config(), store=store)
    store.close()

    with pytest.raises(RuntimeError, match="from_directory"):
        resume_scenarios(_config(), store)
    with pytest.raises(ValueError, match="from_directory"):
        resume_scenarios(_config(), DiskStore(tmp_path))


def _stop_and_change_class(store_dir, new_class):
    """Stop a sweep with 4 pending runs, and load it with another scenario class."""

    class City(Scenario):
        x: int = 1

    scenarios = City.from_dataframe(pd.DataFrame({"x": range(8)}), rng=42)
    with DiskStore(store_dir) as store, pytest.raises(TooManyFailuresException):
        run_scenarios(scenarios, _config(fail={3}), store=store, max_failures=0)
    return DiskStore.from_directory(store_dir, new_class)


@pytest.mark.parametrize("change", ["required", "check"])
def test_resume_checks_the_scenarios_first(tmp_path, change):
    """If the class became stricter, no run starts and all of them stay pending."""

    class City(Scenario):
        x: int = 1
        if change == "required":
            roads: int
        else:

            def __post_init__(self):
                if self.x > 6:
                    raise ValueError("x is too high")

    error, match = {
        "required": (TypeError, "City needs a value for 'roads'"),
        "check": (ValueError, "x is too high"),
    }[change]
    with _stop_and_change_class(tmp_path / "store", City) as store:
        pending = store.pending().keys()
        assert len(pending) == 4
        with pytest.raises(error, match=match) as e:
            resume_scenarios(_config(), store)
        assert "saved scenario" in e.value.__notes__[0]
        assert store.pending().keys() == pending
        assert len(store.succeeded()) == 3


@pytest.mark.filterwarnings("ignore:.*failed before")
def test_resume_only_checks_scenarios_that_run(tmp_path):
    """A run that is finished can't stop the others, and new defaults are added."""

    class City(Scenario):
        x: int = 1
        roads: list = dataclasses.field(default_factory=list)

        def __post_init__(self):
            if self.x < 4:
                raise ValueError("x is too low")

    with _stop_and_change_class(tmp_path / "store", City) as store:
        resume_scenarios(_config(), store)

        assert len(store.succeeded()) == 7
        for scenario in store.read_scenarios():
            finished = scenario.x < 4
            assert dict(scenario) == {"x": scenario.x} | (
                {} if finished else {"roads": []}
            )


def test_resume_keeps_a_field_without_init(tmp_path):
    """Its saved value is used, so its factory isn't called again."""
    values = [5]  # a second call fails, like a file that is gone

    class City(Scenario):
        x: int = 1
        size: int = dataclasses.field(default_factory=values.pop, init=False)

    with DiskStore(tmp_path / "store") as store:
        store.write_scenarios([City(rng=42)], _config())
    with DiskStore.from_directory(tmp_path / "store", City) as store:
        resume_scenarios(_config(), store)

        assert len(store.succeeded()) == 1
        assert [dict(item) for item in store.read_scenarios()] == [{"x": 1, "size": 5}]
