"""Tests for snapshots and the schema of datasets."""

import enum
import math
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from mesa import Agent, Model
from mesa.experimental.data_collection import (
    AgentDataSet,
    BaseDataSet,
    DataRecorder,
    JSONDataRecorder,
    ModelDataSet,
    ParquetDataRecorder,
    RecordingPolicy,
    SQLDataRecorder,
    TableDataSet,
)
from mesa.experimental.data_collection.snapshot import (
    ColumnTypeError,
    to_arrow_array,
    to_arrow_type,
)


class Color(enum.Enum):
    """A plain Enum."""

    RED = 1
    BLUE = 2


class Walker(Agent):
    """An agent with a few attributes."""

    def __init__(self, model, wealth=1):
        """Init."""
        super().__init__(model)
        self.wealth = wealth
        self.happy = True
        self.color = Color.RED
        self.partner = None


@pytest.fixture
def model():
    """A model with three walkers."""
    model = Model(rng=42)
    Walker.create_agents(model, 3)
    return model


def test_agent_snapshot_has_time_and_unique_id_first(model):
    """Time is the first column, unique_id the second, then the fields."""
    dataset = AgentDataSet("walkers", model.agents, fields=["wealth", "happy"])
    snapshot = dataset.take_snapshot(2)
    assert isinstance(snapshot, pa.RecordBatch)
    assert snapshot.schema.names == ["time", "unique_id", "wealth", "happy"]
    assert snapshot.schema.types == [pa.float64(), pa.int64(), pa.int64(), pa.bool_()]
    assert snapshot.column("time").to_pylist() == [2.0] * 3
    assert snapshot.column("unique_id").to_pylist() == [1, 2, 3]


def test_model_snapshot_has_one_row(model):
    """A model snapshot has one row, with time first."""
    model.gini = 0.25
    dataset = ModelDataSet("stats", model, fields=["gini"])
    snapshot = dataset.take_snapshot(1.5)
    assert snapshot.to_pylist() == [{"time": 1.5, "gini": 0.25}]


def test_snapshot_does_not_change_with_the_model(model):
    """A snapshot is a copy, also for the NumPy agent dataset."""

    class Particle(Agent):
        pass

    dataset = model.data_registry.track_agents_numpy(Particle, "particles", "energy")
    particle = Particle(model)
    particle.energy = 1.0
    snapshot = dataset.take_snapshot(0)
    particle.energy = 5.0
    assert snapshot.column("energy").to_pylist() == [1.0]
    dataset.close()


def test_enums_are_recorded_by_name(model):
    """Enum members are stored as their names."""
    walker = next(iter(model.agents))
    walker.color = Color.BLUE
    dataset = AgentDataSet("walkers", model.agents, fields="color")
    snapshot = dataset.take_snapshot(0)
    assert snapshot.schema.field("color").type == pa.string()
    assert sorted(snapshot.column("color").to_pylist()) == ["BLUE", "RED", "RED"]


class Level(enum.IntEnum):
    """An IntEnum."""

    LOW = 1
    HIGH = 2


class Letter(enum.StrEnum):
    """A StrEnum."""

    A = "a"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([Level.LOW, Level.HIGH], [1, 2]),
        ([Level.LOW, 3], [1, 3]),
        ([3, Level.LOW], [3, 1]),
        ([None, Level.HIGH], [None, 2]),
        ([Letter.A, "x"], ["a", "x"]),
        (["x", Letter.A], ["x", "a"]),
    ],
)
def test_int_and_str_enums_are_recorded_by_value(values, expected):
    """IntEnum and StrEnum members are stored as their values, wherever they are."""
    assert to_arrow_array(values, pa.null()).to_pylist() == expected


@pytest.mark.parametrize(
    ("enum_class", "arrow_type"),
    [(Color, pa.string()), (Level, pa.int64()), (Letter, pa.string())],
)
def test_enum_class_in_schema(enum_class, arrow_type):
    """An IntEnum class gives an int column, any other Enum class a string column."""
    assert to_arrow_type(enum_class) == arrow_type


def test_enum_after_another_value_is_recorded_by_name():
    """An Enum member that isn't the first value is found as well."""
    array = to_arrow_array(["GREEN", Color.RED], pa.null())
    assert array.to_pylist() == ["GREEN", "RED"]


def test_none_and_nan_are_missing(model):
    """None and NaN both become missing values, never NaN."""
    first, second, _ = model.agents
    first.wealth = math.nan
    second.wealth = None
    dataset = AgentDataSet("walkers", model.agents, fields="wealth")
    snapshot = dataset.take_snapshot(0)
    assert snapshot.column("wealth").null_count == 2
    assert snapshot.column("wealth").to_pylist() == [None, None, 1]


def test_missing_string_requires_none(model):
    """NaN is a float and cannot stand in for a missing string."""
    first, second, third = model.agents
    first.status = "active"
    second.status = math.nan
    third.status = "inactive"
    dataset = AgentDataSet("walkers", model.agents, fields="status")

    with pytest.raises(TypeError, match="column 'status' of DataSet 'walkers'"):
        dataset.take_snapshot(0)

    second.status = None
    snapshot = dataset.take_snapshot(1)
    assert snapshot.column("status").to_pylist() == ["active", None, "inactive"]


def test_nan_in_numpy_and_arrow_columns_is_missing():
    """NaN from NumPy or from an Arrow array becomes a missing value."""
    values = np.array([1.0, np.nan])
    assert to_arrow_array(values, pa.null()).to_pylist() == [1.0, None]
    assert to_arrow_array(pa.array(values), pa.null()).to_pylist() == [1.0, None]


@pytest.mark.parametrize("target", [pa.string(), pa.int64(), pa.bool_()])
def test_nan_only_python_column_is_rejected_for_non_float_schema(target):
    """A Python column of only NaN still has float type, so non-float schemas reject it."""
    with pytest.raises(ColumnTypeError):
        to_arrow_array([math.nan], target)
    with pytest.raises(ColumnTypeError):
        to_arrow_array([None, math.nan], target)


def test_python_ints_with_nan_keep_float_type():
    """Mixing ints with NaN infers float64 instead of silently narrowing to int64."""
    array = to_arrow_array([1, math.nan], pa.null())
    assert array.type == pa.float64()
    assert array.to_pylist() == [1.0, None]

    with pytest.raises(ColumnTypeError):
        to_arrow_array([1, math.nan], pa.int64())


def test_python_float32_nan_becomes_missing():
    """A Python list with np.float32 NaN becomes a missing value instead of NaN."""
    array = to_arrow_array([np.float32("nan")], pa.null())
    assert array.type == pa.float64()
    assert array.null_count == 1
    assert array.to_pylist() == [None]


def test_int_column_turning_nan_mentions_none(model):
    """When an integer attribute becomes NaN, the error message mentions None."""
    first = next(iter(model.agents))
    first.wealth = 1
    dataset = AgentDataSet("walkers", model.agents, fields="wealth")
    dataset.take_snapshot(0)

    first.wealth = math.nan
    with pytest.raises(TypeError, match="use None for a missing value"):
        dataset.take_snapshot(1)


def test_python_ints_with_nan_allow_later_float_in_dataset(model):
    """An untyped dataset column starting with int and NaN accepts floats later."""
    first, second, third = model.agents
    first.wealth = 1
    second.wealth = math.nan
    third.wealth = None
    dataset = AgentDataSet("walkers", model.agents, fields="wealth")

    initial = dataset.take_snapshot(0)
    assert initial.schema.field("wealth").type == pa.float64()
    assert initial.column("wealth").to_pylist() == [1.0, None, None]

    first.wealth = 1.5
    later = dataset.take_snapshot(1)
    assert later.column("wealth").to_pylist() == [1.5, None, None]


def test_column_with_only_missing_values_gets_its_type_later(model):
    """A column that starts missing has the null type until its first value."""
    dataset = AgentDataSet("walkers", model.agents, fields="partner")
    first = dataset.take_snapshot(0)
    assert first.schema.field("partner").type == pa.null()
    assert dataset.schema.field("partner").type == pa.null()

    next(iter(model.agents)).partner = 7
    second = dataset.take_snapshot(1)
    assert second.schema.field("partner").type == pa.int64()
    assert dataset.schema.field("partner").type == pa.int64()

    next(iter(model.agents)).partner = "Bob"
    with pytest.raises(TypeError, match="column 'partner'"):
        dataset.take_snapshot(2)


def test_column_type_is_fixed_by_its_first_value(model):
    """Once a column has a type, values that don't fit raise."""
    model.count = 1
    dataset = ModelDataSet("stats", model, fields="count")
    dataset.take_snapshot(0)
    model.count = "many"
    with pytest.raises(
        TypeError,
        match=r"Can't store column 'count' of DataSet 'stats' at time 1: "
        r"values of type string don't fit a column of type int64\. The schema of "
        r"the dataset doesn't give it a type, so its type was fixed by its first "
        r"value, in the snapshot at time 0",
    ):
        dataset.take_snapshot(1)


def test_int_in_float_column_is_fine(model):
    """An int fits a float column and is stored as a float."""
    model.value = 1.5
    dataset = ModelDataSet("stats", model, fields="value")
    dataset.take_snapshot(0)
    model.value = 2
    snapshot = dataset.take_snapshot(1)
    assert snapshot.schema.field("value").type == pa.float64()
    assert snapshot.column("value").to_pylist() == [2.0]


def test_int_a_float_cannot_hold_exactly_raises(model):
    """An int beyond 2**53 doesn't fit a float column."""
    model.value = 1.5
    dataset = ModelDataSet("stats", model, fields="value")
    dataset.take_snapshot(0)
    model.value = 2**53 + 1
    with pytest.raises(TypeError, match="column 'value'"):
        dataset.take_snapshot(1)


@pytest.mark.parametrize("value", [1.5, 2.0, True])
def test_float_or_bool_in_int_column_raises(model, value):
    """A float, even a whole one, or a bool doesn't fit an int column."""
    model.value = 1
    dataset = ModelDataSet("stats", model, fields="value")
    dataset.take_snapshot(0)
    model.value = value
    with pytest.raises(TypeError, match="column 'value'"):
        dataset.take_snapshot(1)


def test_narrow_numpy_values_are_widened_to_64_bits(model):
    """Values of 32-bit NumPy types are stored as int64 and float64."""
    model.count = np.int32(3)
    model.share = np.float32(0.5)
    dataset = ModelDataSet("stats", model, fields=["count", "share"])
    snapshot = dataset.take_snapshot(0)
    assert snapshot.schema.types[1:] == [pa.int64(), pa.float64()]
    model.count = 4
    model.share = 0.25
    assert dataset.take_snapshot(1).column("count").to_pylist() == [4]


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {"a": 1},
        [1, 2],
        b"bytes",
        2**63,
        np.uint64(2**63 + 1),
        np.zeros((3, 3)),
    ],
    ids=["object", "dict", "list", "bytes", "int-2**63", "uint64", "array"],
)
def test_values_that_cannot_be_stored_raise(model, value):
    """A cell holds a number, a boolean, a string, or a missing value."""
    model.thing = value
    dataset = ModelDataSet("stats", model, fields="thing")
    with pytest.raises(TypeError, match="column 'thing' of DataSet 'stats'"):
        dataset.take_snapshot(0)


def test_property_layer_through_a_model_field_raises(model):
    """A grid layer as one value raises; record it with one row per cell instead."""
    model.sugar = np.ones((3, 3))
    dataset = ModelDataSet("layer", model, fields="sugar")
    recorder = DataRecorder(model)
    model.data_registry.add_dataset(dataset)
    dataset.record(recorder)
    with pytest.raises(TypeError, match="column 'sugar'"):
        model.run_for(1)


def test_rejected_snapshot_leaves_the_schema_unchanged(model):
    """If one column doesn't fit, no other column gets its type."""
    model.first = None
    model.second = 1
    dataset = ModelDataSet("stats", model, fields=["first", "second"])
    dataset.take_snapshot(0)
    model.first = 1.5
    model.second = "x"
    with pytest.raises(TypeError, match="column 'second'"):
        dataset.take_snapshot(1)
    assert dataset.schema.field("first").type == pa.null()


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (int, pa.int64()),
        (float, pa.float64()),
        (bool, pa.bool_()),
        (str, pa.string()),
        (Color, pa.string()),
        (np.int32, pa.int64()),
        (np.dtype("float32"), pa.float64()),
        (np.uint8, pa.int64()),
        (np.bool_, pa.bool_()),
        (pa.int16(), pa.int64()),
        (pa.large_string(), pa.string()),
    ],
)
def test_explicit_types(given, expected):
    """Python types, NumPy dtypes, and Arrow types are all accepted."""
    assert to_arrow_type(given) == expected


@pytest.mark.parametrize(
    "given", [list, object, np.dtype("datetime64[s]"), pa.date32()]
)
def test_explicit_types_that_cannot_be_stored_raise(given):
    """Types other than numbers, booleans, and strings are refused."""
    with pytest.raises(TypeError):
        to_arrow_type(given)


def test_explicit_schema_fixes_types_from_the_start(model):
    """With an explicit schema, a column that starts missing already has its type."""
    dataset = AgentDataSet(
        "walkers", model.agents, fields=["partner", "wealth"], schema={"partner": int}
    )
    snapshot = dataset.take_snapshot(0)
    assert snapshot.schema.field("partner").type == pa.int64()
    assert snapshot.schema.field("wealth").type == pa.int64()
    assert dataset.schema.field("unique_id").type == pa.int64()


def test_explicit_schema_as_arrow_schema(model):
    """A pa.Schema can be passed as well."""
    model.share = 1
    dataset = ModelDataSet(
        "stats", model, "share", schema=pa.schema([("share", pa.float64())])
    )
    assert dataset.take_snapshot(0).column("share").to_pylist() == [1.0]


def test_explicit_schema_must_match_the_fields(model):
    """A schema that names other columns raises when the dataset is created."""
    with pytest.raises(ValueError, match="aren't fields"):
        ModelDataSet("stats", model, "value", schema={"other": int})
    with pytest.raises(ValueError, match="unique_id"):
        AgentDataSet(
            "walkers", model.agents, fields="wealth", schema={"unique_id": float}
        )


@pytest.mark.parametrize("name", ["time", "scenario_id", "replication_id"])
def test_reserved_names_are_refused_when_created(model, name):
    """A field can't have a reserved name."""
    with pytest.raises(ValueError, match="reserved"):
        ModelDataSet("stats", model, name)
    with pytest.raises(ValueError, match="reserved"):
        TableDataSet("table", ["event", name])


def test_unique_id_is_reserved_for_agent_datasets(model):
    """Agent datasets add unique_id themselves."""

    class Particle(Agent):
        pass

    with pytest.raises(ValueError, match="reserved"):
        AgentDataSet("walkers", model.agents, fields=["unique_id", "wealth"])
    with pytest.raises(ValueError, match="reserved"):
        model.data_registry.track_agents_numpy(Particle, "particles", ["unique_id"])
    assert not hasattr(Particle, "unique_id")
    assert "unique_id" in AgentDataSet.reserved_names
    assert "unique_id" not in ModelDataSet.reserved_names


def test_numpy_dataset_types_follow_its_dtype(model):
    """The columns of a NumPy agent dataset have the type of its dtype."""

    class Particle(Agent):
        pass

    dataset = model.data_registry.track_agents_numpy(
        Particle, "particles", ["charge"], dtype=np.int32
    )
    Particle(model).charge = 3
    snapshot = dataset.take_snapshot(0)
    assert snapshot.schema.types == [pa.float64(), pa.int64(), pa.int64()]
    dataset.close()


def test_numpy_dataset_with_dtype_that_cannot_be_stored_raises(model):
    """A dtype that snapshots can't store is refused when the dataset is created."""

    class Particle(Agent):
        pass

    with pytest.raises(TypeError, match="can't be stored"):
        model.data_registry.track_agents_numpy(
            Particle, "particles", ["when"], dtype="datetime64[s]"
        )


def test_table_row_that_does_not_fit_raises_when_added():
    """The first value of a field fixes its type, and later rows must fit."""
    table = TableDataSet("events", ["kind", "size"])
    table.add_row({"kind": "birth", "size": 1})
    with pytest.raises(TypeError, match="column 'size'"):
        table.add_row({"kind": "death", "size": "big"})
    assert len(table.rows) == 1


def test_table_snapshot_holds_the_rows_since_a_given_row():
    """A table snapshot has the time of the snapshot and the requested rows."""
    table = TableDataSet("events", ["kind", "event_time"], schema={"event_time": float})
    table.add_row({"kind": "birth", "event_time": 0.5})
    table.add_row({"kind": "death", "event_time": 1.5})
    snapshot = table.take_snapshot(2, since=1)
    assert snapshot.to_pylist() == [{"time": 2.0, "kind": "death", "event_time": 1.5}]


def test_table_rows_are_recorded_again_after_a_failed_store(model):
    """Rows a recorder failed to store are included in its next snapshot."""
    table = model.data_registry.create_dataset(TableDataSet, "events", fields="kind")
    recorder = DataRecorder(model, {"events": RecordingPolicy()})
    table.add_row({"kind": "birth"})

    original = recorder._store_dataset_snapshot

    def fail(*args, **kwargs):
        raise OSError("disk full")

    recorder._store_dataset_snapshot = fail
    with pytest.raises(OSError):
        recorder.collect()
    recorder._store_dataset_snapshot = original
    model.run_for(1)
    assert recorder.get_table_dataframe("events")["kind"].tolist() == ["birth"]


class Person(Agent):
    """An agent with a boolean."""

    def __init__(self, model, vaccinated):
        """Init."""
        super().__init__(model)
        self.vaccinated = vaccinated


@pytest.mark.parametrize(
    "recorder_class",
    [DataRecorder, JSONDataRecorder, ParquetDataRecorder, SQLDataRecorder],
)
def test_every_recorder_returns_the_same_frame(recorder_class, tmp_path):
    """Booleans, missing values, strings, and enums come back the same from all recorders."""
    model = Model(rng=1)
    Person(model, True)
    Person(model, False)
    model.active = True
    model.count = 1
    model.color = Color.RED
    kwargs = (
        {"output_dir": tmp_path}
        if recorder_class in (JSONDataRecorder, ParquetDataRecorder)
        else {}
    )
    recorder = recorder_class(model, **kwargs)
    model.data_registry.track_agents(model.agents, "people", "vaccinated").record(
        recorder
    )
    model.data_registry.track_model(
        model, "summary", fields=["active", "count", "color"]
    ).record(recorder)
    model.run_for(1)
    model.active = False
    model.count = None
    model.run_for(1)
    model.stop()

    people = recorder.get_table_dataframe("people")
    assert pd.api.types.is_bool_dtype(people["vaccinated"])
    assert people["vaccinated"].tolist() == [True, False] * 3
    assert len(people[people["vaccinated"]]) == 3

    summary = recorder.get_table_dataframe("summary")
    assert list(summary.columns) == ["time", "active", "count", "color"]
    assert pd.api.types.is_bool_dtype(summary["active"])
    assert summary["active"].tolist() == [True, False, False]
    # The snapshot at time 1 is taken again when the second run starts.
    assert summary["count"].iloc[0] == 1
    assert summary["count"].iloc[1:].isna().all()
    assert summary["color"].tolist() == ["RED"] * 3
    if recorder_class is SQLDataRecorder:
        recorder.conn.close()


def test_sql_recorder_declares_column_types(tmp_path):
    """SQL columns are declared with the type of the snapshot."""
    model = Model(rng=1)
    Person(model, True)
    model.data_registry.track_agents(model.agents, "people", "vaccinated")
    recorder = SQLDataRecorder(
        model, {"people": RecordingPolicy()}, db_path=tmp_path / "people.db"
    )
    model.run_for(1)
    columns = recorder.conn.execute('PRAGMA table_info("people")').fetchall()
    assert [(column[1], column[2]) for column in columns] == [
        ("time", "REAL"),
        ("unique_id", "INTEGER"),
        ("vaccinated", "BOOLEAN"),
    ]
    recorder.conn.close()


def test_parquet_recorder_joins_snapshots_where_a_column_gets_its_type(tmp_path):
    """A column that starts missing is stored with its later type."""
    model = Model(rng=1)
    model.partner = None
    model.data_registry.track_model(model, "stats", "partner")
    recorder = ParquetDataRecorder(
        model, {"stats": RecordingPolicy()}, output_dir=tmp_path
    )
    recorder.buffer_size = 1
    model.run_for(1)
    model.partner = 3
    model.run_for(1)
    model.stop()
    df = recorder.get_table_dataframe("stats")
    assert df["partner"].tolist()[1:] == [3, 3]
    assert pd.isna(df["partner"].iloc[0])


def test_arrays_from_numpy_and_arrow_are_checked_as_well():
    """Columns can be NumPy or Arrow arrays, but only with one value per row."""
    chunked = pa.chunked_array([[1, 2], [3]])
    assert to_arrow_array(chunked, pa.float64()).to_pylist() == [1.0, 2.0, 3.0]
    assert to_arrow_array(
        np.array(["a", None], dtype=object), pa.null()
    ).to_pylist() == [
        "a",
        None,
    ]
    with pytest.raises(TypeError, match="one value"):
        to_arrow_array(np.zeros((2, 2)), pa.null())
    with pytest.raises(TypeError):
        to_arrow_type("not a type")


class Columns(BaseDataSet):
    """A dataset that returns the columns it is given."""

    def __init__(self, name, columns):
        """Init."""
        super().__init__(name, fields=list(columns))
        self.values = columns

    def _collect_columns(self):
        return self.values


def test_columns_of_unequal_length_raise():
    """All columns of a snapshot have one value per row."""
    dataset = Columns("columns", {"a": [1, 2], "b": [1]})
    with pytest.raises(ValueError, match="unequal length"):
        dataset.take_snapshot(0)
    assert dataset.schema.field("a").type == pa.null()


def test_fields_with_the_same_name_raise():
    """Each field is a column, so names can't repeat."""
    with pytest.raises(ValueError, match="same name"):
        TableDataSet("table", ["a", "a"])


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32, np.bool_])
@pytest.mark.parametrize("as_arrow", [False, True])
def test_snapshot_does_not_share_memory_with_an_array(dtype, as_arrow):
    """Changing an array in place doesn't change a snapshot built from it."""
    values = np.zeros(3, dtype=dtype)
    column = pa.array(values) if as_arrow else values
    dataset = Columns("columns", {"value": column})
    snapshot = dataset.take_snapshot(0)
    values[:] = 1
    assert snapshot.column("value").to_pylist() == [0, 0, 0]


def test_int_column_getting_floats_suggests_a_schema(model):
    """A counter that starts at 0 and later holds fractions points to the schema."""
    model.total = 0
    dataset = ModelDataSet("stats", model, fields="total")
    dataset.take_snapshot(0)
    model.total = 0.5
    with pytest.raises(
        TypeError, match=r"schema=\{'total': float\}, or start it at 0\.0 instead of 0"
    ):
        dataset.take_snapshot(1)


def test_int_column_given_in_the_schema_getting_floats(model):
    """An int column given in the schema says so, and points to float."""
    model.total = 0
    dataset = ModelDataSet("stats", model, fields="total", schema={"total": int})
    model.total = 0.5
    with pytest.raises(
        TypeError,
        match=re.escape(
            "Its type was given in the schema of the dataset. If it should hold "
            "fractions, give it the type float instead."
        ),
    ):
        dataset.take_snapshot(0)


def test_column_typed_by_an_added_row():
    """A type fixed by an added row says so."""
    table = TableDataSet("table", fields="count")
    table.add_row({"count": 1})
    with pytest.raises(TypeError, match="fixed by its first value, in an added row"):
        table.add_row({"count": "many"})


def test_inspecting_first_fixes_the_type_for_recording(model):
    """A snapshot taken only to look at the data also fixes the types."""
    model.total = 0
    dataset = ModelDataSet("stats", model, fields="total")
    dataset.take_snapshot(0)  # for example to show it in the UI
    model.total = 0.5
    with pytest.raises(TypeError, match="fixed by its first value"):
        dataset.take_snapshot(1)

    model.total = 0
    dataset = ModelDataSet("other", model, fields="total", schema={"total": float})
    dataset.take_snapshot(0)
    model.total = 0.5
    assert dataset.take_snapshot(1).column("total").to_pylist() == [0.5]


@pytest.mark.parametrize(
    ("series", "arrow_type"),
    [
        (pd.Series([1.0, 2.0]), pa.float64()),
        (pd.Series([1.0, float("nan"), 2.0]), pa.float64()),
        (pd.Series([1, 2]), pa.int64()),
        (pd.Series([1, None], dtype="Int64"), pa.int64()),
        (pd.Series(["a", "b"]), pa.string()),
    ],
    ids=["float", "float with NaN", "int", "nullable int", "str"],
)
def test_snapshot_from_a_pandas_series_doesnt_change_with_it(series, arrow_type):
    """A snapshot built from a pandas Series is a copy of its values."""
    expected = series.tolist()
    expected = [None if pd.isna(value) else value for value in expected]
    dataset = Columns("columns", {"value": series})
    snapshot = dataset.take_snapshot(0)
    series.iloc[:] = series.iloc[-1]
    column = snapshot.column("value")
    assert column.type == arrow_type
    assert column.to_pylist() == expected
    assert column.null_count == expected.count(None)


def test_snapshot_from_a_concatenated_string_series():
    """A snapshot combines all chunks of a pandas string Series."""
    series = pd.concat([pd.Series(["a"]), pd.Series(["b"])], ignore_index=True)
    snapshot = Columns("columns", {"value": series}).take_snapshot(0)

    column = snapshot.column("value")
    assert column.type == pa.string()
    assert column.to_pylist() == ["a", "b"]


def test_snapshot_replaces_nan_in_an_arrow_backed_series():
    """Arrow-backed Series distinguish NaN from an existing null."""
    values = pa.table({"value": [2.0, float("nan"), None]})
    series = values.to_pandas(types_mapper=pd.ArrowDtype)["value"]
    snapshot = Columns("columns", {"value": series}).take_snapshot(0)

    column = snapshot.column("value")
    assert column.to_pylist() == [2.0, None, None]
    assert column.null_count == 2


@pytest.mark.parametrize(
    "columns",
    [{"x": [1], "value": [2]}, {}],
    ids=["extra column", "missing column"],
)
def test_collected_columns_must_match_the_fields(columns):
    """A column that isn't a field, or a field without a column, raises."""
    dataset = Columns("columns", {"value": [2]})
    dataset.values = columns
    with pytest.raises(ValueError, match="DataSet 'columns' collected the columns"):
        dataset.take_snapshot(0)


@pytest.mark.parametrize(
    ("values", "expected", "arrow_type"),
    [
        (pd.Series(["a", "b", "a"], dtype="category"), ["a", "b", "a"], pa.string()),
        (pd.Series([1.5, None, 2.5], dtype="category"), [1.5, None, 2.5], pa.float64()),
        (
            pa.array(["x", "y", "x"]).dictionary_encode(),
            ["x", "y", "x"],
            pa.string(),
        ),
        (
            pa.chunked_array(
                [
                    pa.array(["x", "y"]).dictionary_encode(),
                    pa.array(["z"]).dictionary_encode(),
                ]
            ),
            ["x", "y", "z"],
            pa.string(),
        ),
        (
            pa.chunked_array([], type=pa.dictionary(pa.int8(), pa.string())),
            [],
            pa.string(),
        ),
    ],
    ids=["categorical str", "categorical float", "dictionary", "chunked", "empty"],
)
def test_categories_are_stored_as_their_values(values, expected, arrow_type):
    """A categorical Series or a dictionary array is stored as its values."""
    dataset = Columns("columns", {"value": values})
    snapshot = dataset.take_snapshot(0)
    assert snapshot.column("value").type == arrow_type
    assert snapshot.column("value").to_pylist() == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([np.uint8(24), np.int64(22)], [24, 22]),
        ([np.int64(22), np.uint8(24)], [22, 24]),
        ([np.uint8(24), np.int8(-5)], [24, -5]),
        ([np.int8(-5), np.uint8(24)], [-5, 24]),
        ([np.uint32(10), np.int32(-3), None], [10, -3, None]),
        ([np.uint64(5), np.int64(-1)], [5, -1]),
        ([np.int64(-1), np.uint64(5)], [-1, 5]),
    ],
    ids=[
        "uint8-int64",
        "int64-uint8",
        "uint8-int8",
        "int8-uint8",
        "uint32-int32-none",
        "uint64-int64",
        "int64-uint64",
    ],
)
def test_mixed_numpy_integer_dtypes_in_table_dataset(values, expected):
    """Compatible NumPy integer dtypes snapshot identically regardless of order."""
    table = TableDataSet("traffic", fields=["count"], schema={"count": int})
    for value in values:
        table.add_row({"count": value})

    snapshot = table.take_snapshot(0)
    assert snapshot.schema.field("count").type == pa.int64()
    assert snapshot.column("count").to_pylist() == expected


def test_mixed_numpy_integer_dtypes_with_recorder_interval():
    """Mixed NumPy integer rows work when recorded together at interval > 1."""

    class TrafficModel(Model):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.table = TableDataSet(
                "traffic", fields=["count"], schema={"count": int}
            )
            self.data_registry.add_dataset(self.table)
            self._counts = [np.uint8(24), np.int64(22)]

        def step(self):
            self.table.add_row({"count": self._counts[int(self.time) - 1]})

    model = TrafficModel(rng=42)
    recorder = DataRecorder(model)
    model.table.record(recorder, RecordingPolicy(interval=2))
    model.run_for(2)
    model.stop()

    df = recorder.get_table_dataframe("traffic")
    assert df["count"].tolist() == [24, 22]


def test_mixed_numpy_integer_dtypes_in_agent_dataset(model):
    """Agents holding different NumPy integer dtypes snapshot into one int64 column."""
    first, second, third = model.agents
    first.wealth = np.uint8(10)
    second.wealth = np.int64(20)
    third.wealth = np.int8(-5)

    dataset = AgentDataSet("walkers", model.agents, fields="wealth")
    snapshot = dataset.take_snapshot(0)
    assert snapshot.schema.field("wealth").type == pa.int64()
    assert snapshot.column("wealth").to_pylist() == [10, 20, -5]


def test_mixed_numpy_integers_and_floats_widen_to_float64():
    """Mixed NumPy integers with floats or NaN infer float64 and turn NaN into null."""
    floats = to_arrow_array([np.uint8(24), np.int64(22), np.float32(1.5)], pa.null())
    assert floats.type == pa.float64()
    assert floats.to_pylist() == [24.0, 22.0, 1.5]

    with_nan = to_arrow_array(
        [np.uint8(24), np.int64(22), np.float32("nan")], pa.null()
    )
    assert with_nan.type == pa.float64()
    assert with_nan.to_pylist() == [24.0, 22.0, None]


@pytest.mark.parametrize(
    ("values", "target", "pattern"),
    [
        ([np.uint8(24), np.bool_(True)], pa.null(), "Expected integer, got bool"),
        (
            [np.uint8(24), np.int64(22), np.bool_(True)],
            pa.null(),
            "Expected integer, got bool",
        ),
        (
            [np.int64(-1), np.uint64(2**63)],
            pa.null(),
            "too large|too big",
        ),
        (
            [np.uint8(1), np.int64(2**53 + 1), 1.5],
            pa.null(),
            "outside of the range",
        ),
        ([np.uint8(1), np.complex128(1 + 2j)], pa.null(), "Cannot mix NumPy dtypes"),
        ([np.uint8(1), np.longdouble(1.5)], pa.null(), "Cannot mix NumPy dtypes"),
        (
            [np.uint8(24), np.int64(22), np.float32(1.5)],
            pa.int64(),
            "values of type double don't fit a column of type int64",
        ),
        (
            [np.uint8(24), np.int64(22), math.nan],
            pa.int64(),
            "values of type double don't fit a column of type int64",
        ),
    ],
    ids=[
        "uint8-bool",
        "mixed-ints-bool",
        "int64-uint64-overflow",
        "mixed-ints-float-precision-loss",
        "uint8-complex128",
        "uint8-longdouble",
        "mixed-ints-float",
        "mixed-ints-nan",
    ],
)
def test_mixed_numpy_incompatible_values_still_raise(values, target, pattern):
    """Incompatible NumPy scalar combinations are still rejected with clear errors."""
    with pytest.raises(TypeError, match=pattern):
        to_arrow_array(values, target)
