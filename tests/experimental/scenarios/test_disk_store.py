"""Tests for DiskStore: manifests, status tracking, and outcome read-back."""

import gc
import json
import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc
import pytest
from conftest import _ConditionalConfig, _DummyModel, _VariableRowsModel

from mesa.experimental.scenarios import (
    DiskStore,
    RunConfiguration,
    Scenario,
    ScenarioAbortedException,
    ScenarioDataMissingException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
    disk_writer,
    run_scenarios,
    store_metadata,
)
from mesa.experimental.scenarios.disk_writer import DiskReference, DiskStreamWriter
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import RunId, Status

# ============================================================
# Construction / validation
# ============================================================


def test_creates_store_directory_and_outputs_subdir(tmp_path):
    """Constructing a DiskStore creates store_dir and its outputs/ subdirectory."""
    store_dir = tmp_path / "nested" / "store"
    DiskStore(store_dir)

    assert store_dir.is_dir()
    assert (store_dir / "outputs").is_dir()


# ============================================================
# write_scenarios
# ============================================================


def test_write_scenarios_writes_manifests_and_records_scenarios(
    disk_store, scenario_list, basic_config
):
    """write_scenarios writes store.json and scenarios.json, and records the scenarios."""
    disk_store.write_scenarios(scenario_list, basic_config)

    assert (disk_store.store_dir / "store.json").exists()
    assert (disk_store.store_dir / "scenarios.json").exists()
    recovered = disk_store.read_scenarios()
    assert len(recovered) == len(scenario_list)
    assert {s.scenario_id for s in recovered} == {s.scenario_id for s in scenario_list}


def test_write_scenarios_fails_if_store_json_already_exists(
    disk_store, scenario_list, basic_config
):
    """A second write_scenarios call to the same store directory fails loud."""
    disk_store.write_scenarios(scenario_list, basic_config)

    with pytest.raises(FileExistsError):
        disk_store.write_scenarios(scenario_list, basic_config)


def test_write_scenarios_refuses_the_status_log_of_another_sweep(
    tmp_path, scenario_list, basic_config
):
    """Old results don't count for a new sweep if only the log was left behind."""
    with DiskStore(tmp_path) as store:
        run_scenarios(scenario_list, basic_config, store=store, progress=False)
    (tmp_path / store_metadata.STORE_MANIFEST).unlink()
    (tmp_path / store_metadata.SCENARIOS_MANIFEST).unlink()

    with (
        DiskStore(tmp_path) as store,
        pytest.raises(FileExistsError, match="resume_scenarios"),
    ):
        run_scenarios(scenario_list, basic_config, store=store, progress=False)
    assert not (tmp_path / store_metadata.SCENARIOS_MANIFEST).exists()


def test_write_scenarios_records_provenance(disk_store, scenario_list, basic_config):
    """Provenance in store.json is populated via config.model_class."""
    disk_store.write_scenarios(scenario_list, basic_config)

    manifest = store_metadata.read_store_manifest(disk_store.store_dir)
    (session,) = manifest["sessions"]
    assert session["id"] == disk_store.session
    assert "mesa_version" in session["provenance"]
    assert "created_at" in session["provenance"]
    assert manifest["config"] == basic_config.describe()


# ============================================================
# Status marking
# ============================================================


def test_initial_status_is_pending(populated_disk_store):
    """Every recorded scenario starts PENDING."""
    store, scenarios = populated_disk_store
    for scenario in scenarios:
        run_id = RunId(scenario.scenario_id, scenario.replication_id)
        assert store.check_status(run_id) == Status.PENDING


def test_mark_succeeded_writes_through_to_status_log(populated_disk_store):
    """mark_succeeded updates both the in-process record and status.log."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    ref = store.writer().to_reference(run_id, {"results": pa.table({"x": [1]})})

    store.mark_succeeded(ref)

    assert store.check_status(run_id) == Status.SUCCEEDED
    logged = store_metadata.read_status(store.store_dir)
    assert logged[run_id] == store_metadata.StatusEntry(
        Status.SUCCEEDED, None, store.session, {"results": 1}
    )


def test_mark_failed_writes_through_to_status_log(populated_disk_store):
    """mark_failed records the failure on both the record and status.log."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(FailureOrigin.RUNNING, "RuntimeError", "boom", "tb")

    store.mark_failed(run_id, failure)

    assert store.check_status(run_id) == Status.FAILED
    logged_status, logged_failure, logged_session, _ = store_metadata.read_status(
        store.store_dir
    )[run_id]
    assert logged_status == Status.FAILED
    assert logged_failure == failure
    assert logged_session == store.session


def test_mark_aborted_writes_through_to_status_log(populated_disk_store):
    """mark_aborted records the failure on both the record and status.log."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(FailureOrigin.ABORTED, "BrokenProcessPool", "pool died", "tb")

    store.mark_aborted(run_id, failure)

    assert store.check_status(run_id) == Status.ABORTED
    logged_status, logged_failure, logged_session, _ = store_metadata.read_status(
        store.store_dir
    )[run_id]
    assert logged_status == Status.ABORTED
    assert logged_failure == failure
    assert logged_session == store.session


def test_mark_succeeded_unknown_run_id_raises(disk_store):
    """Marking succeeded for a run never registered via write_scenarios raises."""
    with pytest.raises(ScenarioNotFoundException):
        disk_store.mark_succeeded(DiskReference(RunId(999, -1)))


def test_check_status_unknown_run_id_raises(disk_store):
    """check_status on an unregistered run raises."""
    with pytest.raises(ScenarioNotFoundException):
        disk_store.check_status(RunId(999, -1))


# ============================================================
# status() dataframe / filter methods
# ============================================================


def test_status_dataframe_reflects_current_state(populated_disk_store):
    """status() returns one row per run, with the current status."""
    store, scenarios = populated_disk_store
    s0, s1, s2 = scenarios
    store.mark_succeeded(
        store.writer().to_reference(RunId(s0.scenario_id, s0.replication_id), {})
    )
    store.mark_failed(
        RunId(s1.scenario_id, s1.replication_id),
        FailureInfo(FailureOrigin.RUNNING, "E", "m", ""),
    )

    df = store.status()

    assert df.loc[(s0.scenario_id, s0.replication_id), "status"] == "SUCCEEDED"
    assert df.loc[(s1.scenario_id, s1.replication_id), "status"] == "FAILED"
    assert df.loc[(s2.scenario_id, s2.replication_id), "status"] == "PENDING"


def test_filter_methods_partition_by_status(populated_disk_store):
    """succeeded/failed/pending/aborted correctly partition the run set."""
    store, scenarios = populated_disk_store
    s0, s1, s2 = scenarios
    run_id_0 = RunId(s0.scenario_id, s0.replication_id)
    run_id_1 = RunId(s1.scenario_id, s1.replication_id)
    run_id_2 = RunId(s2.scenario_id, s2.replication_id)

    store.mark_succeeded(store.writer().to_reference(run_id_0, {}))
    store.mark_failed(run_id_1, FailureInfo(FailureOrigin.RUNNING, "E", "m", ""))

    assert set(store.succeeded()) == {run_id_0}
    assert set(store.failed()) == {run_id_1}
    assert set(store.pending()) == {run_id_2}
    assert set(store.aborted()) == set()


# ============================================================
# retrieve_output: status gating and read-back correctness
# ============================================================


def test_retrieve_output_pending_raises(populated_disk_store):
    """A pending run's output is not ready yet."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    with pytest.raises(ScenarioNotReadyException) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id


def test_retrieve_output_failed_raises_with_failure_detail(populated_disk_store):
    """A failed run's output request raises with the recorded failure attached."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(FailureOrigin.RUNNING, "RuntimeError", "boom", "tb")
    store.mark_failed(run_id, failure)

    with pytest.raises(ScenarioFailedException) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id
    assert exc_info.value.failure is failure


def test_retrieve_output_aborted_raises_with_failure_detail(populated_disk_store):
    """An aborted run's output request raises with the recorded failure attached."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    failure = FailureInfo(FailureOrigin.ABORTED, "BrokenProcessPool", "pool died", "tb")
    store.mark_aborted(run_id, failure)

    with pytest.raises(ScenarioAbortedException) as exc_info:
        store.retrieve_output(run_id)
    assert exc_info.value.run_id == run_id
    assert exc_info.value.failure is failure


def test_retrieve_output_unknown_run_id_raises(disk_store):
    """Requesting output for a run never registered raises."""
    with pytest.raises(ScenarioNotFoundException):
        disk_store.retrieve_output(RunId(999, -1))


def test_retrieve_output_returns_persisted_data(populated_disk_store):
    """A succeeded run's output reads back the exact data that was written."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    writer = store.writer()
    outcome = {"results": pa.table({"value": [1.0, 2.0, 3.0]})}

    ref = writer.to_reference(run_id, outcome)
    store.mark_succeeded(ref)

    output = store.retrieve_output(run_id)
    assert list(output["results"]["value"]) == [1.0, 2.0, 3.0]


def test_retrieve_output_filters_to_the_requested_run(populated_disk_store):
    """retrieve_output returns only rows belonging to the requested run_id.

    Both runs share one worker file (same session, same process), so this
    exercises the scenario_id/replication_id filter, not just single-run
    read-back.
    """
    store, scenarios = populated_disk_store
    s0, s1, _ = scenarios
    run_id_0 = RunId(s0.scenario_id, s0.replication_id)
    run_id_1 = RunId(s1.scenario_id, s1.replication_id)
    writer = store.writer()

    store.mark_succeeded(
        writer.to_reference(run_id_0, {"results": pa.table({"value": [1.0]})})
    )
    store.mark_succeeded(
        writer.to_reference(run_id_1, {"results": pa.table({"value": [2.0]})})
    )

    assert list(store.retrieve_output(run_id_0)["results"]["value"]) == [1.0]
    assert list(store.retrieve_output(run_id_1)["results"]["value"]) == [2.0]


def test_retrieve_output_returns_only_what_the_run_made(populated_disk_store):
    """A run doesn't get the outputs of other runs, or columns it didn't have."""
    store, scenarios = populated_disk_store
    run_0, run_1 = _run_id(scenarios[0]), _run_id(scenarios[1])
    writer = store.writer()
    store.mark_succeeded(writer.to_reference(run_0, {"a": pa.table({"x": [1]})}))
    store.mark_succeeded(
        writer.to_reference(
            run_1, {"a": pa.table({"x": ["b"], "y": [2]}), "b": pa.table({"z": [3]})}
        )
    )

    output = store.retrieve_output(run_0)
    assert list(output) == ["a"]
    assert output["a"].to_dict("list") == {"x": [1]}
    output = store.retrieve_output(run_1)
    assert output["a"].to_dict("list") == {"x": ["b"], "y": [2]}
    assert output["b"].to_dict("list") == {"z": [3]}


def test_retrieve_output_finds_runs_written_after_an_earlier_read(populated_disk_store):
    """The remembered places of runs are updated when a new run is asked for."""
    store, scenarios = populated_disk_store
    writer = store.writer()
    for i, run_id in enumerate(map(_run_id, scenarios)):
        store.mark_succeeded(
            writer.to_reference(run_id, {"results": pa.table({"v": [i]})})
        )
        assert store.retrieve_output(run_id)["results"]["v"].tolist() == [i]


def test_files_are_gone_through_once(populated_disk_store, mocker):
    """After the first run, reading another one doesn't go through the files again."""
    store, scenarios = populated_disk_store
    writer = store.writer()
    for run_id in map(_run_id, scenarios):
        store.mark_succeeded(
            writer.to_reference(run_id, {"results": pa.table({"v": [1]})})
        )
    find = mocker.spy(store, "_find_locations")
    for run_id in store.succeeded():
        store.retrieve_output(run_id)
    store.to_arrow("results")
    assert find.call_count == 1


@pytest.mark.parametrize("damage", ["delete", "cut"])
def test_reading_after_a_file_changed(populated_disk_store, damage):
    """If a file is damaged after it was gone through, reading says what is missing."""
    store, scenarios = populated_disk_store
    writer = store.writer()
    run_ids = [_run_id(s) for s in scenarios]
    for run_id in run_ids:
        store.mark_succeeded(
            writer.to_reference(run_id, {"results": pa.table({"v": [1]})})
        )
    store.retrieve_output(run_ids[0])
    store.close()
    path = writer._file_for("results")
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-20])

    with pytest.raises(ScenarioDataMissingException) as exc_info:
        store.retrieve_output(run_ids[-1])
    assert exc_info.value.run_id == run_ids[-1]
    with pytest.raises(ScenarioDataMissingException):
        store.to_arrow("results")


def test_retrieve_output_zero_row_output_reads_back_empty(populated_disk_store):
    """A run that wrote a valid zero-row batch reads back as an empty (not missing) frame."""
    store, scenarios = populated_disk_store
    run_id = RunId(scenarios[0].scenario_id, scenarios[0].replication_id)
    writer = store.writer()
    empty = pa.table({"value": pd.array([], dtype="int64")})

    store.mark_succeeded(writer.to_reference(run_id, {"results": empty}))

    output = store.retrieve_output(run_id)
    assert "results" in output
    assert len(output["results"]) == 0
    assert "value" in output["results"].columns


# ============================================================
# from_directory
# ============================================================


def test_from_directory_round_trips_scenarios_and_status(
    tmp_path, scenario_list, basic_config
):
    """from_directory reconstructs the run set from the manifests and status log."""
    store = DiskStore(tmp_path)
    store.write_scenarios(scenario_list, basic_config)
    writer = store.writer()
    s0, s1, _ = scenario_list
    run_id_0 = RunId(s0.scenario_id, s0.replication_id)
    run_id_1 = RunId(s1.scenario_id, s1.replication_id)
    store.mark_succeeded(writer.to_reference(run_id_0, {}))
    store.mark_failed(run_id_1, FailureInfo(FailureOrigin.RUNNING, "E", "m", ""))

    reloaded = DiskStore.from_directory(tmp_path, Scenario)

    assert reloaded.check_status(run_id_0) == Status.SUCCEEDED
    assert reloaded.check_status(run_id_1) == Status.FAILED
    assert len(reloaded.read_scenarios()) == len(scenario_list)


def test_numpy_integer_ids_survive_reload(tmp_path, basic_config):
    """A sweep whose ids are NumPy integers is recorded and can be reloaded."""
    scenarios = [Scenario(scenario_id=i, replication_id=i) for i in np.arange(2)]
    with DiskStore(tmp_path) as store:
        run_scenarios(scenarios, basic_config, store=store, progress=False)

    reloaded = DiskStore.from_directory(tmp_path, Scenario)
    assert set(reloaded.succeeded()) == {RunId(0, 0), RunId(1, 1)}
    assert list(reloaded.retrieve_output(RunId(1, 1))["results"]["x"]) == [1]


def test_from_directory_writer_raises(tmp_path, scenario_list, basic_config):
    """writer() is unavailable on a store loaded via from_directory (read-only, no session)."""
    store = DiskStore(tmp_path)
    store.write_scenarios(scenario_list, basic_config)

    reloaded = DiskStore.from_directory(tmp_path, Scenario)

    assert reloaded.session is None
    with pytest.raises(RuntimeError, match="from_directory"):
        reloaded.writer()


def test_from_directory_rejects_mismatched_store_format_version(
    tmp_path, scenario_list, basic_config
):
    """A store.json format version different from the running code's raises."""
    store = DiskStore(tmp_path)
    store.write_scenarios(scenario_list, basic_config)

    manifest_path = tmp_path / "store.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["store_format_version"] = 999
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="format version"):
        DiskStore.from_directory(tmp_path, Scenario)


# The files of a store and the keys in them, for the current format version.
# If test_store_layout only passes after changing this, the storage format has
# changed, so raise STORE_FORMAT_VERSION (and "version" here) as well.
STORE_LAYOUT = {
    "version": 6,
    "files": {
        "store.json",
        "scenarios.json",
        "status.log",
        "outputs/results/worker-<session>-<host>-<uuid>.arrow",
    },
    "store.json": {
        "store_format_version",
        "sessions",
        "sessions.id",
        "sessions.provenance",
        "durability",
        "config",
    },
    "scenarios.json": {
        "scenario_id",
        "replication_id",
        "replications_spawned",
        "parameters",
        "parameters.should_fail",
        "rng",
        "rng.generator_class",
        "rng.seed_sequence",
        "rng.seed_sequence.entropy",
        "rng.seed_sequence.spawn_key",
        "rng.seed_sequence.pool_size",
        "rng.seed_sequence.n_children_spawned",
        "rng.generator_state",
        "rng.generator_state.bit_generator",
        "rng.generator_state.state",
        "rng.generator_state.state.state",
        "rng.generator_state.state.inc",
        "rng.generator_state.has_uint32",
        "rng.generator_state.uinteger",
    },
    "status.log": {
        "scenario_id",
        "replication_id",
        "status",
        "session",
        "rows",
        "rows.results",
        "failure",
        "failure.origin",
        "failure.exception_type",
        "failure.message",
        "failure.traceback",
    },
    "results": {
        "metadata": {b"scenario_id", b"replication_id"},
        "columns": {"x"},
    },
}


def _keys(data, prefix=""):
    """Return every key in nested dicts, as dotted paths."""
    keys = set()
    if isinstance(data, dict):
        for key, value in data.items():
            keys |= {prefix + key} | _keys(value, f"{prefix}{key}.")
    return keys


def test_store_layout(tmp_path):
    """The layout of a store only changes together with its format version."""
    used_rng = np.random.default_rng(1)
    used_rng.random()  # the state of a generator is only stored once it was used
    scenarios = [
        Scenario(rng=used_rng, should_fail=False),
        Scenario(rng=2, should_fail=True),
    ]
    config = _ConditionalConfig(_DummyModel, until=1)
    with DiskStore(tmp_path) as store, pytest.warns(match="did not succeed"):
        run_scenarios(scenarios, config, store=store)

    manifest = json.loads((tmp_path / "store.json").read_text())
    (manifest["sessions"],) = manifest["sessions"]
    # informational only, and what it holds depends on where the model lives
    manifest["sessions"]["provenance"] = None
    # depends on the attributes of the RunConfiguration
    manifest["config"] = None
    entries = json.loads((tmp_path / "scenarios.json").read_text())
    lines = (tmp_path / "status.log").read_text().splitlines()
    (worker_file,) = tmp_path.glob("outputs/results/*")

    with pa.OSFile(str(worker_file), "rb") as source:
        schema = pa.ipc.open_stream(source).schema

    files = set()
    for path in tmp_path.rglob("*"):
        if path.is_file():
            name = path.relative_to(tmp_path).as_posix()
            name = name.replace(
                f"-{store.session}-{disk_writer._HOST}-", "-<session>-<host>-"
            )
            files.add(re.sub(r"[0-9a-f]{32}", "<uuid>", name))

    assert {
        "version": store_metadata.STORE_FORMAT_VERSION,
        "files": files,
        "store.json": _keys(manifest),
        "scenarios.json": set().union(*map(_keys, entries)),
        "status.log": set().union(*(_keys(json.loads(line)) for line in lines)),
        "results": {
            "metadata": set(schema.metadata),
            "columns": set(schema.names),
        },
    } == STORE_LAYOUT


# ============================================================
# Damaged files
# ============================================================


@pytest.mark.parametrize("tail", [b"", b"\0" * 64, b"\xff" * 64], ids=len)
def test_complete_runs_are_read_wherever_a_file_was_cut_off(populated_disk_store, tail):
    """A crash can leave part of a run, zeros or other bytes at the end of a file.

    Zeros can look like the end of a run that was cut off. That run then has fewer
    rows than it wrote, so it is missing as well.
    """
    store, scenarios = populated_disk_store
    writer = store.writer()
    path = writer._file_for("results")
    run_ids, ends = [_run_id(s) for s in scenarios], []
    for run_id, values in zip(run_ids, ([0, 1], ["a"], [None]), strict=True):
        table = pa.table({"v": values})
        store.mark_succeeded(writer.to_reference(run_id, {"results": table}))
        ends.append(path.stat().st_size)
    store.close()
    content = path.read_bytes()

    for cut in range(0, len(content), 7):
        path.write_bytes(content[:cut] + tail)
        lost = store._find_lost_runs()
        complete = [i for i, end in zip(run_ids, ends, strict=True) if end <= cut]
        assert set(complete).isdisjoint(lost)
        # a run that is only missing the marker at its end is complete too
        assert run_ids[len(run_ids) - len(lost) :] == lost
        assert len(lost) >= len(run_ids) - len(complete) - 1
        for run_id in complete:
            store.retrieve_output(run_id)


# ============================================================
# Runs with different types
# ============================================================


@pytest.mark.filterwarnings("ignore:.*use of fork:DeprecationWarning")
@pytest.mark.parametrize("workers", [None, 1, 2])
def test_no_run_is_lost_because_of_its_types(tmp_path, workers):
    """An empty column has no type, and doesn't conflict with a filled one (#5099)."""
    scenarios = [Scenario(n_rows=n) for n in (0, 5, 0, 2)]
    config = RunConfiguration(_VariableRowsModel, until=1)
    with (
        DiskStore(tmp_path) as store,
        ProcessPoolExecutor(workers) if workers else nullcontext() as executor,
    ):
        run_scenarios(scenarios, config, store=store, executor=executor, progress=False)

    store = DiskStore.from_directory(tmp_path, Scenario)
    assert len(store.succeeded()) == 4
    for scenario in scenarios:
        output = store.retrieve_output(_run_id(scenario))["results"]
        assert output["value"].tolist() == list(range(scenario.n_rows))
    assert store.to_pandas("results")["value"].tolist() == [0, 1, 2, 3, 4, 0, 1]


# ============================================================
# Commit semantics: the SUCCEEDED line names the session holding the data
# ============================================================


def _write_and_commit(store, session, run_id, outcome):
    """Write a run's data under ``session`` and record it SUCCEEDED in that session."""
    ref = DiskStreamWriter(store.store_dir, session).to_reference(run_id, outcome)
    store.session = session
    store.mark_succeeded(ref)


def _run_id(scenario):
    return RunId(scenario.scenario_id, scenario.replication_id)


def test_retrieve_output_reads_only_the_committing_session(populated_disk_store):
    """Rows from an earlier, uncommitted attempt are ignored once a later session commits."""
    store, scenarios = populated_disk_store
    run_id = _run_id(scenarios[0])

    # an earlier attempt wrote its data, but the root never recorded the run
    DiskStreamWriter(store.store_dir, "attempt1").to_reference(
        run_id, {"results": pa.table({"x": [1]})}
    )
    # a later session repeats the run and commits it
    _write_and_commit(store, "attempt2", run_id, {"results": pa.table({"x": [2]})})

    assert store.retrieve_output(run_id)["results"]["x"].tolist() == [2]


def test_commit_session_survives_reload(populated_disk_store):
    """A store reattached with from_directory reads from the session on the status line."""
    store, scenarios = populated_disk_store
    run_id = _run_id(scenarios[0])
    DiskStreamWriter(store.store_dir, "attempt1").to_reference(
        run_id, {"results": pa.table({"x": [1]})}
    )
    _write_and_commit(store, "attempt2", run_id, {"results": pa.table({"x": [2]})})

    reloaded = DiskStore.from_directory(store.store_dir, Scenario)

    assert reloaded.retrieve_output(run_id)["results"]["x"].tolist() == [2]


def test_partial_write_failure_leaves_rows_that_are_never_served(
    populated_disk_store, monkeypatch
):
    """A failure between two outputs strands rows, which neither this nor a retry reads."""
    store, scenarios = populated_disk_store
    run_a, run_b = _run_id(scenarios[0]), _run_id(scenarios[1])

    def outcome(value):
        return {
            "first": pa.table({"x": [value]}),
            "second": pa.table({"y": [value]}),
        }

    original_append = DiskStreamWriter._append

    def failing_append(self, run_id, name, table):
        if name == "second":
            raise OSError("disk full")
        original_append(self, run_id, name, table)

    with monkeypatch.context() as patched:
        patched.setattr(DiskStreamWriter, "_append", failing_append)
        with pytest.raises(OSError, match="disk full"):
            store.writer().to_reference(run_a, outcome(1))
    store.mark_failed(
        run_a, FailureInfo(FailureOrigin.WRITING, "OSError", "disk full", "")
    )

    # the orphan row is really on disk ...
    ref_b = store.writer().to_reference(run_b, outcome(2))
    store.mark_succeeded(ref_b)
    found = store._find_locations(store.session)
    assert {(run_a, "first"), (run_b, "first")} <= found.keys()
    # ... but another run only ever sees its own rows, and the failed run is not served
    assert store.retrieve_output(run_b)["first"]["x"].tolist() == [2]
    assert store.to_pandas("first", parameters=[])["x"].tolist() == [2]
    with pytest.raises(ScenarioFailedException):
        store.retrieve_output(run_a)

    # a retry in a later session ignores the orphan
    _write_and_commit(store, "retry", run_a, outcome(9))
    assert store.retrieve_output(run_a)["first"]["x"].tolist() == [9]


# ============================================================
# durability
# ============================================================


def test_durability_rejects_unknown_mode(tmp_path):
    """Only 'flush' and 'fsync' are valid durability modes."""
    with pytest.raises(ValueError, match="durability"):
        DiskStore(tmp_path / "store", durability="always")


def test_durability_is_kept_when_the_store_is_reloaded(
    tmp_path, scenario_list, basic_config
):
    """store.json records the durability mode, so from_directory reports it."""
    store = DiskStore(tmp_path / "store", durability="fsync")
    store.write_scenarios(scenario_list, basic_config)

    assert DiskStore.from_directory(store.store_dir, Scenario).durability == "fsync"


def test_writer_inherits_the_stores_durability(tmp_path):
    """The writer handed to workers carries the store's durability mode."""
    assert DiskStore(tmp_path / "a").writer().durability == "flush"
    assert DiskStore(tmp_path / "b", durability="fsync").writer().durability == "fsync"


# ============================================================
# status log lifecycle
# ============================================================


def test_close_is_idempotent_and_leaves_the_store_readable(populated_disk_store):
    """close() syncs and releases the log; afterwards the store reads but can't write."""
    store, scenarios = populated_disk_store
    run_0, run_1 = _run_id(scenarios[0]), _run_id(scenarios[1])
    failure = FailureInfo(FailureOrigin.RUNNING, "E", "m", "")

    store.mark_failed(run_0, failure)
    assert store._status_log is not None
    store.close()
    store.close()
    assert store._status_log is None

    assert store.check_status(run_0) == Status.FAILED
    with pytest.raises(RuntimeError, match="closed"):
        store.mark_failed(run_1, failure)
    with pytest.raises(RuntimeError, match="closed"):
        store.writer()
    assert set(store_metadata.read_status(store.store_dir)) == {run_0}


def test_close_releases_the_output_files_without_losing_data(populated_disk_store):
    """close() closes this process's files; a writer used after it can't overwrite them."""
    store, scenarios = populated_disk_store
    run_0, run_1 = _run_id(scenarios[0]), _run_id(scenarios[1])
    writer = store.writer()
    store.mark_succeeded(
        writer.to_reference(run_0, {"results": pa.table({"v": [1, 2, 3]})})
    )

    store.close()
    assert not any(key[0] == store.session for key in disk_writer._SINKS)

    writer.to_reference(run_1, {"results": pa.table({"v": [9]})})
    assert store.retrieve_output(run_0)["results"]["v"].tolist() == [1, 2, 3]


def _write_half(sink, schema):
    """Stand in for new_stream, and fail after writing part of the data."""
    sink.write(b"half a run")
    raise OSError("disk full")


def test_a_failed_write_does_not_lose_later_runs(populated_disk_store, monkeypatch):
    """After a write fails part way, later runs go to a new file and read back."""
    store, scenarios = populated_disk_store
    run_0, run_1, run_2 = (_run_id(s) for s in scenarios[:3])
    writer = store.writer()
    store.mark_succeeded(writer.to_reference(run_0, {"results": pa.table({"v": [1]})}))

    key = (store.session, "results")
    with monkeypatch.context() as patched:
        patched.setattr(pa.ipc, "new_stream", _write_half)
        with pytest.raises(OSError, match="disk full"):
            writer.to_reference(run_1, {"results": pa.table({"v": [2]})})
    assert key not in disk_writer._SINKS

    store.mark_succeeded(writer.to_reference(run_2, {"results": pa.table({"v": [3]})}))
    store.close()

    reloaded = DiskStore.from_directory(store.store_dir, Scenario)
    assert reloaded.retrieve_output(run_0)["results"]["v"].tolist() == [1]
    assert reloaded.retrieve_output(run_2)["results"]["v"].tolist() == [3]


def test_context_manager_closes_the_status_log(tmp_path, scenario_list, basic_config):
    """Leaving the with-block closes the status log."""
    with DiskStore(tmp_path / "store") as store:
        store.write_scenarios(scenario_list, basic_config)
        store.mark_failed(
            _run_id(scenario_list[0]), FailureInfo(FailureOrigin.RUNNING, "E", "m", "")
        )
        log = store._status_log
        assert not log._file.closed
    assert log._file.closed


def test_finalizer_closes_the_status_log_when_the_store_is_collected(
    tmp_path, scenario_list, basic_config
):
    """Forgetting close() is covered: dropping the store syncs and closes the log."""
    store = DiskStore(tmp_path / "store")
    store.write_scenarios(scenario_list, basic_config)
    store.mark_failed(
        _run_id(scenario_list[0]), FailureInfo(FailureOrigin.RUNNING, "E", "m", "")
    )
    log = store._status_log

    del store
    gc.collect()

    assert log._file.closed


def test_from_directory_store_cannot_record_status(populated_disk_store):
    """A store attached read-only has no session, so it refuses to write status."""
    store, scenarios = populated_disk_store
    reloaded = DiskStore.from_directory(store.store_dir, Scenario)

    with pytest.raises(RuntimeError, match="from_directory"):
        reloaded.mark_failed(
            _run_id(scenarios[0]), FailureInfo(FailureOrigin.RUNNING, "E", "m", "")
        )
