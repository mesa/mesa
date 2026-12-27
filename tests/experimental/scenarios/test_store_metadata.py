"""Tests for mesa.experimental.scenarios.store_metadata.

These tests focus on reading and writing the metadata only. No Store class is involved.
"""

import importlib.util
import json
import os
import subprocess
import sys
from enum import Enum, IntEnum, StrEnum

import numpy as np
import pytest

from mesa.experimental.scenarios import Scenario
from mesa.experimental.scenarios.exceptions import FailureInfo, FailureOrigin
from mesa.experimental.scenarios.store import RunId, Status
from mesa.experimental.scenarios.store_metadata import (
    SCENARIOS_MANIFEST,
    STATUS_LOG,
    STORE_FORMAT_VERSION,
    STORE_MANIFEST,
    StatusEntry,
    StatusLog,
    add_session,
    collect_provenance,
    read_scenarios_manifest,
    read_status,
    read_store_manifest,
    write_scenarios_manifest,
    write_store_manifest,
)


def _git_available() -> bool:
    """Check that git actually runs, not just that something is on PATH."""
    try:
        subprocess.run(
            ["git", "--version"],  # noqa: S607
            capture_output=True,
            check=True,
            timeout=5,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


requires_git = pytest.mark.skipif(
    not _git_available(), reason="git not available on PATH"
)


def _load_module(path, name):
    """Import a standalone .py file as a real module, registered in sys.modules.

    inspect.getfile (used by _model_git_provenance) resolves a class's source
    file via sys.modules, so a module built via module_from_spec must be
    registered there, or it looks source-less regardless of where its .py
    file actually lives.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ============================================================
# store.json
# ============================================================


def test_write_and_read_store_manifest(tmp_path):
    """store.json round-trips format version, session, and provenance."""
    write_store_manifest(tmp_path, session="s1", provenance={"note": "hello"})

    assert (tmp_path / STORE_MANIFEST).exists()
    manifest = read_store_manifest(tmp_path)
    assert manifest["store_format_version"] == STORE_FORMAT_VERSION
    assert manifest["sessions"] == [{"id": "s1", "provenance": {"note": "hello"}}]


def test_write_store_manifest_defaults_provenance_to_empty_dict(tmp_path):
    """Omitting provenance records an empty dict, not null or a missing key."""
    write_store_manifest(tmp_path, session="s1")

    manifest = read_store_manifest(tmp_path)
    assert manifest["sessions"] == [{"id": "s1", "provenance": {}}]


def test_write_store_manifest_fails_if_already_exists(tmp_path):
    """A second write to the same directory fails loud rather than overwriting."""
    write_store_manifest(tmp_path, session="s1")

    with pytest.raises(FileExistsError):
        write_store_manifest(tmp_path, session="s2")

    # the original manifest is untouched
    assert [s["id"] for s in read_store_manifest(tmp_path)["sessions"]] == ["s1"]


def test_add_session_appends_and_preserves_rest_of_manifest(tmp_path):
    """add_session appends to the session list via an atomic rewrite."""
    write_store_manifest(tmp_path, session="s1", provenance={"note": "hello"})

    add_session(tmp_path, "s2")
    add_session(tmp_path, "s3", {"note": "bye"})

    manifest = read_store_manifest(tmp_path)
    assert manifest["sessions"] == [
        {"id": "s1", "provenance": {"note": "hello"}},
        {"id": "s2", "provenance": {}},
        {"id": "s3", "provenance": {"note": "bye"}},
    ]
    assert manifest["store_format_version"] == STORE_FORMAT_VERSION

    # the atomic-rewrite temp file never lingers
    assert not (tmp_path / (STORE_MANIFEST + ".tmp")).exists()


def test_add_session_syncs_before_replacing(tmp_path, mocker):
    """Otherwise a node crash could leave an empty manifest behind."""
    write_store_manifest(tmp_path, session="s1", provenance={})
    calls = mocker.Mock()
    calls.attach_mock(mocker.patch("os.fsync"), "fsync")
    calls.attach_mock(mocker.patch("os.replace", side_effect=os.replace), "replace")

    add_session(tmp_path, "s2")

    assert [call[0] for call in calls.mock_calls] == ["fsync", "replace"]
    assert len(read_store_manifest(tmp_path)["sessions"]) == 2


# ============================================================
# collect_provenance
# ============================================================


def test_collect_provenance_includes_created_at_and_mesa_version():
    """created_at and mesa_version are always present; git/extra are not, by default."""
    provenance = collect_provenance()

    assert "created_at" in provenance
    assert "mesa_version" in provenance
    assert "git" not in provenance
    assert "extra" not in provenance


def test_collect_provenance_includes_extra():
    """Extra is passed through verbatim under its own key."""
    provenance = collect_provenance(extra={"foo": "bar"})
    assert provenance["extra"] == {"foo": "bar"}


def test_collect_provenance_no_git_key_for_unlocatable_source():
    """A model class with no locatable source file (e.g. a builtin) records no git block."""
    provenance = collect_provenance(model_class=int)
    assert "git" not in provenance


class _ProvenanceDummyModel:
    """Standalone class living in this test file.

    Used only to give collect_provenance a real, git-tracked source file to
    inspect.
    """


@requires_git
def test_collect_provenance_git_key_present_for_class_in_real_checkout():
    """A model class whose source lives in this repo's checkout records a git block.

    This test file is itself part of the mesa git checkout, so a class
    defined here gives ``inspect.getfile`` a real, tracked source path
    without needing to fabricate a repository.
    """
    provenance = collect_provenance(model_class=_ProvenanceDummyModel)

    assert "git" in provenance
    assert "commit" in provenance["git"]
    assert "source_path" in provenance["git"]
    assert isinstance(provenance["git"]["dirty"], bool)


@requires_git
def test_collect_provenance_no_git_key_outside_any_repo(tmp_path):
    """No git block is recorded when the model's source isn't inside a git checkout."""
    module_path = tmp_path / "standalone_model.py"
    module_path.write_text("class Foo:\n    pass\n")
    try:
        module = _load_module(module_path, "standalone_model")
        provenance = collect_provenance(model_class=module.Foo)
    finally:
        sys.modules.pop("standalone_model", None)

    assert "git" not in provenance


@requires_git
@pytest.mark.parametrize("kind", ["tracked", "untracked", "ignored"])
def test_collect_provenance_requires_tracked_model_file(tmp_path, kind):
    """Only model files tracked by the enclosing repository get Git provenance."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", *args],  # noqa: S607
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / ".gitignore").write_text(".venv/\n")
    tracked = repo / "tracked_model.py"
    tracked.write_text("class Foo: pass\n")
    git("add", ".gitignore", tracked.name)
    git("commit", "-m", "initial")

    if kind == "tracked":
        source = tracked
    elif kind == "untracked":
        source = repo / "untracked_model.py"
    else:
        source = repo / ".venv" / "ignored_model.py"
        source.parent.mkdir()
    if kind != "tracked":
        source.write_text("class Foo: pass\n")

    try:
        module = _load_module(source, "provenance_model")
        provenance = collect_provenance(model_class=module.Foo)
    finally:
        sys.modules.pop("provenance_model", None)

    assert ("git" in provenance) == (kind == "tracked")


@requires_git
def test_collect_provenance_git_dirty_flag_toggles(tmp_path):
    """Dirty reflects the actual working-tree state of a hermetic, throwaway repo."""
    repo = tmp_path / "repo"
    repo.mkdir()
    module_path = repo / "dummy_model.py"
    module_path.write_text("class Foo:\n    pass\n")

    try:
        # Import before committing: this generates a __pycache__ entry that
        # would otherwise show up as untracked and falsely mark the tree
        # dirty. Committing it up front makes the post-commit baseline
        # genuinely clean.
        module = _load_module(module_path, "dummy_model")

        run = lambda *args: subprocess.run(  # noqa: E731
            args, cwd=repo, check=True, capture_output=True, text=True
        )
        run("git", "init")
        run("git", "config", "user.email", "test@example.com")
        run("git", "config", "user.name", "Test")
        run("git", "add", ".")
        run("git", "commit", "-m", "init")

        provenance = collect_provenance(model_class=module.Foo)
        assert provenance["git"]["dirty"] is False

        module_path.write_text("class Foo:\n    x = 1\n")

        provenance = collect_provenance(model_class=module.Foo)
        assert provenance["git"]["dirty"] is True
    finally:
        sys.modules.pop("dummy_model", None)


# ============================================================
# scenarios.json
# ============================================================


def test_write_and_read_scenarios_manifest_round_trips_parameters(tmp_path):
    """User parameters and identity fields survive a write/read round trip."""
    scenarios = [Scenario(rng=i, density=0.5, label="x") for i in range(3)]

    write_scenarios_manifest(tmp_path, scenarios)
    assert (tmp_path / SCENARIOS_MANIFEST).exists()

    recovered = read_scenarios_manifest(tmp_path, Scenario)

    assert len(recovered) == len(scenarios)
    for original, restored in zip(scenarios, recovered):
        assert restored.scenario_id == original.scenario_id
        assert restored.replication_id == original.replication_id
        assert restored.density == original.density
        assert restored.label == original.label


@pytest.mark.parametrize(
    "entropy",
    [
        pytest.param(42, id="integer"),
        pytest.param([123, 456], id="list"),
        pytest.param(
            np.random.SeedSequence(42).generate_state(4),
            id="numpy-uint32-array",
        ),
        pytest.param(
            np.array([2**40 + 1, 2**63 + 1], dtype=np.uint64),
            id="numpy-uint64-array",
        ),
    ],
)
@pytest.mark.parametrize("pool_size", [4, 8])
def test_scenarios_manifest_round_trips_rng_bit_exactly(tmp_path, pool_size, entropy):
    """The reconstructed scenario's rng produces the identical stream."""
    scenario = Scenario(
        rng=np.random.SeedSequence(entropy, pool_size=pool_size),
        scenario_id=0,
    )
    write_scenarios_manifest(tmp_path, [scenario])

    [restored] = read_scenarios_manifest(tmp_path, Scenario)

    assert restored.seed_sequence.pool_size == pool_size
    assert [scenario.rng.random() for _ in range(5)] == [
        restored.rng.random() for _ in range(5)
    ]


@pytest.mark.parametrize(
    "bit_generator",
    [
        np.random.PCG64,
        np.random.PCG64DXSM,
        np.random.Philox,
        np.random.SFC64,
        np.random.MT19937,
    ],
)
def test_scenarios_manifest_continues_a_generator_that_was_drawn_from(
    tmp_path, bit_generator
):
    """A generator used before it was passed to the scenario keeps its position."""
    rng = np.random.Generator(bit_generator(42))
    rng.random(10)
    scenario = Scenario(rng=rng, scenario_id=0)
    write_scenarios_manifest(tmp_path, [scenario])

    [restored] = read_scenarios_manifest(tmp_path, Scenario)

    assert [scenario.rng.random() for _ in range(5)] == [
        restored.rng.random() for _ in range(5)
    ]


def test_scenarios_manifest_leaves_out_the_state_of_a_fresh_generator(tmp_path):
    """A fresh or spawned generator is described by its seed sequence alone."""
    parent = Scenario(rng=np.random.Generator(np.random.MT19937(42)), scenario_id=0)
    scenarios = [parent, *parent.spawn_replications(2)]
    write_scenarios_manifest(tmp_path, scenarios)

    raw = json.loads((tmp_path / SCENARIOS_MANIFEST).read_text())
    assert all("generator_state" not in entry["rng"] for entry in raw)

    restored = read_scenarios_manifest(tmp_path, Scenario)
    for original, copy in zip(scenarios, restored):
        assert original.rng.random() == copy.rng.random()


def test_scenarios_manifest_keeps_parameters_named_like_metadata(tmp_path):
    """A parameter can have the same name as Mesa's own information."""
    scenario = Scenario(
        rng=1, entropy=0.5, generator_class="mine", rng_seed=3, pool_size=10
    )
    write_scenarios_manifest(tmp_path, [scenario])

    [restored] = read_scenarios_manifest(tmp_path, Scenario)

    assert dict(restored) == {
        "entropy": 0.5,
        "generator_class": "mine",
        "rng_seed": 3,
        "pool_size": 10,
    }


def test_scenarios_manifest_continues_spawning_replications(tmp_path):
    """A reloaded scenario spawns the same further replications as the original."""
    parent = Scenario(rng=42, scenario_id=0)
    parent.spawn_replications(2)
    # Advance NumPy's counter independently of Mesa's, so the two differ.
    parent.seed_sequence.spawn(2)
    write_scenarios_manifest(tmp_path, [parent])

    [restored] = read_scenarios_manifest(tmp_path, Scenario)
    expected = parent.spawn_replications(2)
    spawned = restored.spawn_replications(2)

    assert [s.replication_id for s in spawned] == [2, 3]
    assert [s.replication_id for s in expected] == [2, 3]
    assert [s.rng.random() for s in spawned] == [s.rng.random() for s in expected]


def test_scenarios_manifest_casts_numpy_scalars_to_python_native(tmp_path):
    """Numpy scalar parameters are stored as JSON-native types."""
    scenario = Scenario(rng=1, weight=np.float64(1.5), count=np.int64(3))
    write_scenarios_manifest(tmp_path, [scenario])

    raw = json.loads((tmp_path / SCENARIOS_MANIFEST).read_text())
    assert type(raw[0]["parameters"]["weight"]) is float
    assert type(raw[0]["parameters"]["count"]) is int

    [restored] = read_scenarios_manifest(tmp_path, Scenario)
    assert restored.weight == 1.5
    assert restored.count == 3


@pytest.mark.parametrize(
    "value",
    [
        (1, 2),
        (),
        [(1, 2), [3, (4,)]],
        {1: 0.5, 2: 0.9},
        {1: "number", "1": "text"},
        {True: 1, None: 2, 1.5: 3},
        {(0, 1): {"a": (1,)}},
        {"a": [1, 2], "b": {}},
        {"__tuple__": 1},
        {"__dict__": [[1, 2]]},
    ],
    ids=str,
)
def test_scenarios_manifest_keeps_tuples_and_dict_keys(tmp_path, value):
    """Parameters that JSON would change come back with the same types."""
    write_scenarios_manifest(tmp_path, [Scenario(rng=1, value=value)])
    [restored] = read_scenarios_manifest(tmp_path, Scenario)
    # repr also sees the difference between 1 and True, and the order of a dict
    assert repr(restored.value) == repr(value)


def test_scenarios_manifest_converts_numpy_scalars_inside_parameters(tmp_path):
    """NumPy scalars become Python numbers, also in tuples and as keys."""
    value = {np.int64(1): (np.float64(0.5), np.int32(2))}
    write_scenarios_manifest(tmp_path, [Scenario(rng=1, value=value)])
    [restored] = read_scenarios_manifest(tmp_path, Scenario)
    assert repr(restored.value) == "{1: (0.5, 2)}"


class _Policy(StrEnum):
    LOCKDOWN = "lockdown"


class _Level(IntEnum):
    HIGH = 3


class _Color(Enum):
    RED = "red"


@pytest.mark.parametrize("member", [_Policy.LOCKDOWN, _Level.HIGH, _Color.RED], ids=str)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda member: member,
        lambda member: [1, member],
        lambda member: (member,),
        lambda member: {member: 1},
        lambda member: {"a": {"b": member}},
    ],
    ids=["itself", "list", "tuple", "key", "nested"],
)
def test_scenarios_manifest_rejects_enum_members(tmp_path, member, wrap):
    """They would come back as text or a number, so the model could act differently."""
    with pytest.raises(TypeError, match="is a member of an enum"):
        write_scenarios_manifest(tmp_path, [Scenario(rng=1, value=wrap(member))])
    assert list(tmp_path.iterdir()) == []


def test_scenarios_manifest_rejects_numpy_array_parameters(tmp_path):
    """Array entropy support does not change parameter serialization."""
    scenario = Scenario(rng=42, values=np.array([1, 2]))

    with pytest.raises(TypeError, match="ndarray is not JSON-serializable"):
        write_scenarios_manifest(tmp_path, [scenario])


def test_write_scenarios_manifest_fails_if_already_exists(tmp_path):
    """A second write to the same directory fails loud rather than overwriting."""
    write_scenarios_manifest(tmp_path, [Scenario(rng=1)])

    with pytest.raises(FileExistsError):
        write_scenarios_manifest(tmp_path, [Scenario(rng=2)])


def test_read_scenarios_manifest_rejects_unsupported_generator_class(tmp_path):
    """An unrecognised generator_class mirrors Scenario.__setstate__'s NotImplementedError."""
    write_scenarios_manifest(tmp_path, [Scenario(rng=1)])

    path = tmp_path / SCENARIOS_MANIFEST
    entries = json.loads(path.read_text())
    entries[0]["rng"]["generator_class"] = "NotARealBitGenerator"
    path.write_text(json.dumps(entries))

    with pytest.raises(NotImplementedError):
        read_scenarios_manifest(tmp_path, Scenario)


# ============================================================
# status.log
# ============================================================


def append_status(store_dir, run_id, status, failure=None, session="s0"):
    """Append a single status line through a short-lived StatusLog."""
    with StatusLog(store_dir) as log:
        log.append(run_id, status, failure, session=session)


def test_append_and_read_status_basic(tmp_path):
    """Appended statuses, with and without failure detail, read back correctly."""
    run_ok = RunId(0, -1)
    run_bad = RunId(1, -1)
    failure = FailureInfo(
        origin=FailureOrigin.RUNNING,
        exception_type="RuntimeError",
        message="boom",
        traceback="tb",
    )

    append_status(tmp_path, run_ok, Status.SUCCEEDED)
    append_status(tmp_path, run_bad, Status.FAILED, failure)

    result = read_status(tmp_path)

    assert result[run_ok] == StatusEntry(Status.SUCCEEDED, None, "s0")
    status, recovered_failure, _, _ = result[run_bad]
    assert status == Status.FAILED
    assert recovered_failure == failure


def test_read_status_missing_file_returns_empty_dict(tmp_path):
    """No status.log at all is not an error; it just means nothing is recorded yet."""
    assert read_status(tmp_path) == {}


def test_read_status_last_write_wins(tmp_path):
    """Re-appending a status for the same RunId overrides the earlier entry."""
    run_id = RunId(0, -1)
    append_status(tmp_path, run_id, Status.FAILED)
    append_status(tmp_path, run_id, Status.SUCCEEDED)

    result = read_status(tmp_path)
    assert result[run_id] == StatusEntry(Status.SUCCEEDED, None, "s0")


def test_read_status_tolerates_torn_final_line(tmp_path):
    """A truncated last line (simulating a kill mid-append) is dropped with a warning."""
    append_status(tmp_path, RunId(0, -1), Status.SUCCEEDED)
    append_status(tmp_path, RunId(1, -1), Status.FAILED)

    path = tmp_path / STATUS_LOG
    with path.open("a") as f:
        f.write('{"scenario_id": 2, "replication_id": -1, "stat')  # torn, no newline

    with pytest.warns(UserWarning, match="torn"):
        result = read_status(tmp_path)

    assert result[RunId(0, -1)] == StatusEntry(Status.SUCCEEDED, None, "s0")
    assert result[RunId(1, -1)].status == Status.FAILED
    assert RunId(2, -1) not in result


def test_read_status_drops_a_last_line_without_newline(tmp_path):
    """Such a line is dropped even if it's complete, as opening the log does."""
    append_status(tmp_path, RunId(0, -1), Status.SUCCEEDED)
    append_status(tmp_path, RunId(1, -1), Status.SUCCEEDED)
    path = tmp_path / STATUS_LOG
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))

    with pytest.warns(UserWarning, match="torn"):
        assert set(read_status(tmp_path)) == {RunId(0, -1)}


def test_status_log_cuts_off_a_torn_tail_before_appending(tmp_path):
    """A line appended after a torn tail is not glued onto it."""
    append_status(tmp_path, RunId(0, -1), Status.SUCCEEDED)
    path = tmp_path / STATUS_LOG
    with path.open("a") as f:
        f.write('{"scenario_id": 1, "replication_id": -1, "stat')  # torn, no newline

    with pytest.warns(UserWarning, match="torn"):
        append_status(tmp_path, RunId(2, -1), Status.SUCCEEDED)
    append_status(tmp_path, RunId(3, -1), Status.SUCCEEDED)

    result = read_status(tmp_path)
    assert set(result) == {RunId(0, -1), RunId(2, -1), RunId(3, -1)}


def test_read_status_corrupt_line_not_at_tail_raises(tmp_path):
    """A malformed line before the last one is corruption, not a torn tail — it raises."""
    path = tmp_path / STATUS_LOG
    with path.open("w") as f:
        f.write("not valid json\n")
        f.write(
            json.dumps(
                {
                    "scenario_id": 0,
                    "replication_id": -1,
                    "status": "SUCCEEDED",
                    "session": "s0",
                }
            )
            + "\n"
        )

    with pytest.raises(ValueError, match="corrupt"):
        read_status(tmp_path)


def test_read_status_skips_blank_lines(tmp_path):
    """Blank lines interspersed in the log do not break parsing."""
    append_status(tmp_path, RunId(0, -1), Status.SUCCEEDED)
    with (tmp_path / STATUS_LOG).open("a") as f:
        f.write("\n")
    append_status(tmp_path, RunId(1, -1), Status.FAILED)

    result = read_status(tmp_path)
    assert set(result) == {RunId(0, -1), RunId(1, -1)}


def test_read_status_records_the_session_of_each_run(tmp_path):
    """Every line carries its session; the last line for a run decides which one."""
    run_id = RunId(0, -1)
    append_status(tmp_path, run_id, Status.FAILED, session="first")
    append_status(tmp_path, RunId(1, -1), Status.SUCCEEDED, session="first")
    append_status(tmp_path, run_id, Status.SUCCEEDED, session="second")

    result = read_status(tmp_path)
    assert result[run_id].session == "second"
    assert result[RunId(1, -1)].session == "first"


def test_status_log_lines_are_visible_before_close(tmp_path):
    """The handle is line-buffered, so a reader sees each line without waiting for close."""
    log = StatusLog(tmp_path)
    try:
        log.append(RunId(0, -1), Status.SUCCEEDED, session="s0")
        assert RunId(0, -1) in read_status(tmp_path)
    finally:
        log.close()


def test_status_log_syncs_on_close_but_not_every_append(tmp_path, mocker):
    """Fsync happens when the interval has elapsed and on close, not on every append."""
    fsync = mocker.patch("os.fsync")
    with StatusLog(tmp_path, sync_interval=3600) as log:
        for i in range(5):
            log.append(RunId(i, -1), Status.SUCCEEDED, session="s0")
        assert fsync.call_count == 0
    assert fsync.call_count == 1  # close syncs once


def test_status_log_syncs_when_interval_elapsed(tmp_path, mocker):
    """With a zero interval every append is followed by an fsync."""
    fsync = mocker.patch("os.fsync")
    with StatusLog(tmp_path, sync_interval=0) as log:
        log.append(RunId(0, -1), Status.SUCCEEDED, session="s0")
        log.append(RunId(1, -1), Status.SUCCEEDED, session="s0")
        assert fsync.call_count == 2


def test_status_log_close_is_idempotent(tmp_path):
    """Closing twice is harmless, and appending after close fails loudly."""
    log = StatusLog(tmp_path)
    log.append(RunId(0, -1), Status.SUCCEEDED, session="s0")
    log.close()
    log.close()
    with pytest.raises(ValueError):
        log.append(RunId(1, -1), Status.SUCCEEDED, session="s0")
