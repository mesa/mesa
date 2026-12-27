"""Tests for to_arrow and to_pandas, which put the runs of a store in one table."""

import warnings
from datetime import date

import pyarrow as pa
import pytest

from mesa import Model
from mesa.experimental.data_collection import Recorder
from mesa.experimental.scenarios import (
    DiskStore,
    InMemoryStore,
    RunConfiguration,
    Scenario,
    run_scenarios,
)
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import RunId


@pytest.fixture(params=["memory", "disk"])
def make_store(request, tmp_path):
    """Return a function that makes a store with one run for each output.

    An output is a table, or None for a run that failed.
    """

    def make(outputs, parameters=None):
        store = InMemoryStore() if request.param == "memory" else DiskStore(tmp_path)
        parameters = parameters or [{}] * len(outputs)
        scenarios = [
            Scenario(scenario_id=i, rng=1, **kwargs)
            for i, kwargs in enumerate(parameters)
        ]
        store.write_scenarios(scenarios, RunConfiguration(Model, until=1))
        writer = store.writer()
        # not in the order of the scenarios, as with several workers
        for i in reversed(range(len(outputs))):
            run_id = RunId(i, -1)
            if outputs[i] is None:
                store.mark_failed(
                    run_id, FailureInfo(FailureOrigin.RUNNING, "E", "m", "")
                )
            else:
                store.mark_succeeded(writer.to_reference(run_id, {"out": outputs[i]}))
        return store

    return make


def _values(*values, type=None):
    return pa.table({"v": pa.array(values, type)})


def test_table_has_ids_parameters_and_output(make_store):
    """The runs are in the order of the scenarios, and only those that succeeded."""
    store = make_store(
        [_values(1, 2), None, _values(), _values(3)],
        [{"n": 10}, {"n": 20}, {"n": 30}, {"n": 40}],
    )
    table = store.to_arrow("out")
    assert table.to_pydict() == {
        "scenario_id": [0, 0, 3],
        "replication_id": [-1, -1, -1],
        "n": [10, 10, 40],
        "v": [1, 2, 3],
    }
    assert store.to_pandas("out").equals(table.to_pandas())


@pytest.mark.parametrize(
    ("outputs", "expected", "values"),
    [
        ([_values(0), _values(0.5)], pa.float64(), [0.0, 0.5]),
        ([_values(0.5), _values(0)], pa.float64(), [0.5, 0.0]),
        ([_values(None), _values(1)], pa.int64(), [None, 1]),
        ([_values(1, None), _values(2)], pa.int64(), [1, None, 2]),
        ([_values("a"), _values(None)], pa.string(), ["a", None]),
        ([_values(), _values(True)], pa.bool_(), [True]),
        ([_values(None), _values(None)], pa.null(), [None, None]),
        ([_values(None), _values(date(2026, 1, 1))], pa.date32(), None),
    ],
)
def test_types_that_fit_together(make_store, outputs, expected, values):
    """An empty column fits every type, and integers and decimals become decimals."""
    store = make_store(outputs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        column = store.to_arrow("out")["v"]
    assert column.type == expected
    if values is not None:
        assert column.to_pylist() == values


@pytest.mark.parametrize(
    ("outputs", "message"),
    [
        (
            [_values(None), _values("a"), _values(1)],
            r"column 'v' of output 'out'.*string in RunId\(scenario_id=1.*int64 in",
        ),
        ([_values(True), _values(1)], "bool in .* and int64 in"),
        ([_values(2**53 + 1), _values(0.5)], "too large to be stored exactly"),
    ],
)
def test_types_that_do_not_fit_together(make_store, outputs, message):
    """The error says which column and runs, and each run can still be read."""
    store = make_store(outputs)
    with pytest.raises(TypeError, match=message):
        store.to_arrow("out")
    for i, table in enumerate(outputs):
        output = store.retrieve_output(RunId(i, -1))["out"]
        assert output.equals(table.to_pandas())


def test_column_that_some_runs_do_not_have(make_store):
    """It is filled with missing values, with a warning."""
    store = make_store([_values(1), pa.table({"v": [2], "w": ["x"]})])
    with pytest.warns(UserWarning, match=r"column\(s\) w of output 'out'"):
        table = store.to_arrow("out")
    assert table["w"].to_pylist() == [None, "x"]


def test_output_that_no_run_has(make_store):
    """An unknown name raises, and so does a sweep without any result."""
    with pytest.raises(ValueError, match="no run that succeeded has an output 'x'"):
        make_store([_values(1), None]).to_arrow("x")


def test_choosing_parameters(make_store):
    """Parameters that don't fit in the table can be left out."""
    store = make_store(
        [_values(1), _values(2)],
        [{"v": 1, "a": 0, "b": "x"}, {"v": 2, "a": 0.5, "b": 3}],
    )
    with pytest.raises(ValueError, match=r"'v' is a parameter .* also a column"):
        store.to_arrow("out")
    with pytest.raises(TypeError, match="values of parameter 'b' don't fit"):
        store.to_arrow("out", parameters=["a", "b"])
    with pytest.raises(
        ValueError, match=r"no parameter 'c'. Their parameters are v, a"
    ):
        store.to_arrow("out", parameters="c")

    assert store.to_arrow("out", parameters="a")["a"].to_pylist() == [0.0, 0.5]
    columns = store.to_arrow("out", parameters=[]).column_names
    assert columns == ["scenario_id", "replication_id", "v"]


def test_parameter_that_some_scenarios_do_not_have(make_store):
    """It is missing for the runs of the others."""
    store = make_store([_values(1), _values(2)], [{"a": 1}, {"b": 2}])
    table = store.to_pandas("out")
    assert table["a"].isna().tolist() == [False, True]
    assert table["b"].isna().tolist() == [True, False]


class _Epidemic(Model):
    """Records when it ended, which is not known in every run."""

    def __init__(self, scenario):
        super().__init__(scenario=scenario)
        self.end_time = scenario.end
        self.data_recorder = Recorder(self)
        for name, schema in (("typed", {"end_time": int}), ("untyped", None)):
            state = self.states.track_model(name, "end_time", schema=schema)
            self.data_recorder.record(state)


@pytest.mark.parametrize("kind", ["memory", "disk"])
def test_types_of_the_recorder_are_kept(tmp_path, kind):
    """The schema of a state gives the type in the store, also without any value."""
    store = InMemoryStore() if kind == "memory" else DiskStore(tmp_path)
    scenarios = [Scenario(end=end, rng=1) for end in (None, 3)]
    run_scenarios(scenarios, RunConfiguration(_Epidemic, until=1), store=store)

    assert len(store.succeeded()) == 2
    for name in ("typed", "untyped"):
        table = store.to_arrow(name)
        assert table.schema.field("end_time").type == pa.int64()
        assert table["end_time"].to_pylist() == [None, None, 3, 3]
    first = store.to_arrow("typed").slice(0, 2)
    assert first["end_time"].type == pa.int64()
