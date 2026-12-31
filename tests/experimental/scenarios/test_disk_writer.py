"""Tests for DiskStreamWriter, DiskReference, and disk_writer module helpers."""

import os
import pickle

import pyarrow as pa
import pyarrow.ipc
import pytest

from mesa.experimental.scenarios import disk_writer
from mesa.experimental.scenarios.disk_writer import (
    DiskReference,
    DiskStreamWriter,
)
from mesa.experimental.scenarios.store import RunId


def test_to_reference_rejects_unsafe_output_name(tmp_path):
    """An unsafe output name in the outcome dict is rejected before anything is written."""
    writer = DiskStreamWriter(tmp_path, session="s1")

    with pytest.raises(ValueError, match="can't be the name of a dataset"):
        writer.to_reference(RunId(0, -1), {"../escape": pa.table({"x": [1]})})

    assert not (tmp_path / "outputs").exists()


def test_to_reference_rejects_output_names_differing_only_in_case(tmp_path):
    """Two outputs differing only in case collide on Windows and macOS.

    A recorder rejects such dataset names, so the writer must too, before
    writing either of them.
    """
    writer = DiskStreamWriter(tmp_path, session="s1")
    outcome = {
        "wealth": pa.table({"v": [1.0]}),
        "Wealth": pa.table({"v": [2.0]}),
    }

    with pytest.raises(ValueError, match="only differs in case"):
        writer.to_reference(RunId(0, -1), outcome)

    assert not (tmp_path / "outputs").exists()


# ============================================================
# _file_for
# ============================================================


def test_file_for_matches_documented_pattern(tmp_path):
    """_file_for produces worker-{session}-{host}-{uuid}.arrow under outputs/{name}."""
    writer = DiskStreamWriter(tmp_path, session="sess1")

    path = writer._file_for("results")

    assert path.parent == tmp_path / "outputs" / "results"
    assert path.name.startswith("worker-sess1-")
    assert path.suffix == ".arrow"


def test_file_for_differs_by_session(tmp_path):
    """Two writers with different sessions produce different filenames for the same output.

    Host and uuid are fixed for the whole test process, so this isolates the
    session axis specifically.
    """
    writer_a = DiskStreamWriter(tmp_path, session="sess-a")
    writer_b = DiskStreamWriter(tmp_path, session="sess-b")

    assert writer_a._file_for("results") != writer_b._file_for("results")


# ============================================================
# One file with a stream for each run
# ============================================================


def _read_streams(path):
    """Return the id in the metadata, and the table, of every stream in a file."""
    streams = []
    with pa.OSFile(str(path), "rb") as source:
        while source.tell() < source.size():
            table = pa.ipc.open_stream(source).read_all()
            streams.append((int(table.schema.metadata[b"scenario_id"]), table))
    return streams


OUTPUTS = [
    pa.table({"v": [0, 1]}),
    pa.table({"v": [0.5]}),
    pa.table({"v": pa.nulls(2)}),
    pa.table({"v": pa.array([], pa.string())}),
    pa.table({"v": ["a"], "extra": [[1, 2]]}),
    pa.table({"v": pa.array(["b", "a", "b"]).dictionary_encode()}),
    pa.table({"v": pa.chunked_array([["susceptible"], ["infected", None]])}),
]


@pytest.mark.parametrize("durability", ["flush", "fsync"])
def test_runs_with_different_types_go_in_one_file(tmp_path, durability):
    """Every run keeps its own columns and types, and there is still only one file."""
    writer = DiskStreamWriter(tmp_path, session="s1", durability=durability)
    for i, table in enumerate(OUTPUTS):
        ref = writer.to_reference(RunId(i, 0), {"results": table})
        assert ref.rows == {"results": table.num_rows}

    (path,) = (tmp_path / "outputs" / "results").iterdir()
    streams = _read_streams(path)
    assert [run for run, _ in streams] == list(range(len(OUTPUTS)))
    for (_, table), expected in zip(streams, OUTPUTS, strict=True):
        assert table.equals(expected)


# ============================================================
# Session rotation
# ============================================================


def test_session_rotation_closes_prior_session_file_and_opens_new_file(tmp_path):
    """A writer constructed with a new session closes the prior session's open file.

    Simulates a worker process reused across two run_scenarios() invocations
    (or a resume): the module-level registry is per-process, so a session
    change must be detected and acted on, not just carried in the writer's
    own state.
    """
    frame = pa.table({"value": [1.0]})

    writer_a = DiskStreamWriter(tmp_path, session="sess-a")
    writer_a.to_reference(RunId(0, -1), {"results": frame})
    path_a = writer_a._file_for("results")
    assert path_a.exists()

    writer_b = DiskStreamWriter(tmp_path, session="sess-b")
    writer_b.to_reference(RunId(0, -1), {"results": frame})
    path_b = writer_b._file_for("results")

    assert path_b != path_a
    assert path_b.exists()
    # session A's registry entry was evicted (closed), not left dangling
    assert ("sess-a", "results") not in disk_writer._SINKS
    assert ("sess-b", "results") in disk_writer._SINKS

    with pa.OSFile(str(path_a), "rb") as source:
        table = pa.ipc.open_stream(source).read_all()
    assert table.num_rows == 1


# ============================================================
# Picklability (needed for parallel execution)
# ============================================================


def test_disk_stream_writer_is_picklable(tmp_path):
    """The writer handed to workers round-trips through pickle."""
    writer = DiskStreamWriter(tmp_path, session="s1")

    restored = pickle.loads(pickle.dumps(writer))  # noqa: S301

    assert restored.store_dir == writer.store_dir
    assert restored.session == writer.session


def test_disk_reference_is_picklable():
    """References cross back from worker to root; they must pickle."""
    ref = DiskReference(RunId(1, 0))
    restored = pickle.loads(pickle.dumps(ref))  # noqa: S301
    assert restored.run_id == RunId(1, 0)
    assert restored.payload is None


# ============================================================
# durability
# ============================================================


def test_writer_rejects_unknown_durability(tmp_path):
    """Only 'flush' and 'fsync' are valid durability modes."""
    with pytest.raises(ValueError, match="durability"):
        DiskStreamWriter(tmp_path, session="s1", durability="always")


def test_flush_durability_never_fsyncs(tmp_path, mocker):
    """The default mode hands data to the OS and does not fsync."""
    fsync = mocker.patch("os.fsync")
    writer = DiskStreamWriter(tmp_path, session="s1")

    writer.to_reference(RunId(0, -1), {"results": pa.table({"x": [1]})})

    assert fsync.call_count == 0


def test_fsync_durability_syncs_the_data_and_new_directory_entries(tmp_path, mocker):
    """Fsync mode syncs the new file's directories once, and the data after every run."""
    fsync = mocker.spy(os, "fsync")
    writer = DiskStreamWriter(tmp_path, session="s1", durability="fsync")
    frame = pa.table({"x": [1]})
    directory_syncs = 0 if os.name == "nt" else 2  # outputs/results and outputs

    writer.to_reference(RunId(0, -1), {"results": frame})
    assert fsync.call_count == directory_syncs + 1

    writer.to_reference(RunId(1, -1), {"results": frame})  # file already open
    assert fsync.call_count == directory_syncs + 2

    assert [run for run, _ in _read_streams(writer._file_for("results"))] == [0, 1]


def test_failed_directory_sync_leaves_no_file_open(tmp_path, mocker):
    """If syncing the directories fails, the next run opens and syncs a new file."""
    sync = mocker.patch(
        "mesa.experimental.scenarios.disk_writer._fsync_directory",
        side_effect=[OSError("sync failed"), None, None],
    )
    mocker.patch("os.fsync")
    writer = DiskStreamWriter(tmp_path, session="s1", durability="fsync")
    frame = pa.table({"x": [1]})

    with pytest.raises(OSError, match="sync failed"):
        writer.to_reference(RunId(0, -1), {"results": frame})
    assert ("s1", "results") not in disk_writer._SINKS

    writer.to_reference(RunId(1, -1), {"results": frame})
    assert sync.call_count == 3


def test_reopened_output_gets_a_new_file(tmp_path):
    """A writer whose file was closed writes on in a new one, keeping its old rows.

    Two stores writing alternately in one process close each other's files.
    """
    writer_a = DiskStreamWriter(tmp_path, session="sess-a")
    writer_b = DiskStreamWriter(tmp_path, session="sess-b")

    writer_a.to_reference(RunId(0, -1), {"results": pa.table({"value": [1.0]})})
    writer_b.to_reference(RunId(0, -1), {"results": pa.table({"value": [2.0]})})
    writer_a.to_reference(RunId(1, -1), {"results": pa.table({"value": [3.0]})})
    disk_writer._close_all_files()

    files = sorted((tmp_path / "outputs" / "results").glob("worker-sess-a-*.arrow"))
    assert len(files) == 2
    values = []
    for path in files:
        with pa.OSFile(str(path), "rb") as source:
            values += pa.ipc.open_stream(source).read_all()["value"].to_pylist()
    assert sorted(values) == [1.0, 3.0]
