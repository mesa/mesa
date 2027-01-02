"""Snapshots of states and the rules for the values in them.

A snapshot is a copy of a state at one moment, stored as a
:class:`pyarrow.RecordBatch`. Its first column is ``time``, the moment the
snapshot was taken. For agent data the next column is ``unique_id``. After that
come the fields of the state.

Each cell holds a number, a boolean, a string, or a missing value. Integers are
stored as int64 and floats as float64. Regarding missing values, ``None`` counts
as missing in any column. NaN is a float, so it only counts as missing in a float
column, where it is stored as a missing value, so a snapshot never contains NaN. In
a column of strings or other non-float values, NaN raises a ``TypeError``, so use
``None`` there for a missing value.

A snapshot never holds the members of an Enum themselves. Members of an IntEnum or
StrEnum (or any Enum that is also an int or a str) are stored as their values. These
are equal to the members, so ``value == State.INFECTED`` works on a snapshot and on
recorded data. Use ``==`` and not ``is``. Members of a plain Enum are stored by their
name, so compare those with text, such as ``"INFECTED"``. Comparing the name with
``State.INFECTED`` is always False.

The type of each column is fixed by the state's schema. A schema is either
passed when the state is created or derived from the data. A column whose
values are all missing so far has Arrow's null type, until its first real value
fixes its type. From then on, a value that doesn't fit that type raises a
``TypeError``, so the first snapshot taken decides the type of every column the
schema leaves out. This holds for any snapshot, also one taken only to look at
the data, before a recorder has started. An int can always be stored in a float
column, but not the other way around, so a column that starts at ``0`` and later
holds ``0.5`` fails. Give such a column a type in the schema, or start it with a
value of the right type, such as ``0.0``.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

__all__ = [
    "Snapshot",
    "is_plain_value",
    "to_arrow_array",
    "to_arrow_schema",
    "to_arrow_type",
]

Snapshot = pa.RecordBatch
"""A snapshot is a :class:`pyarrow.RecordBatch` with ``time`` as its first column."""

TIME_FIELD = pa.field("time", pa.float64())

_PYTHON_TYPES = {
    bool: pa.bool_(),
    int: pa.int64(),
    float: pa.float64(),
    str: pa.string(),
}
# The types of single values that Arrow stores unchanged, see is_plain_value
_PLAIN_TYPES = {**_PYTHON_TYPES, np.int64: pa.int64(), np.float64: pa.float64()}
_NUMPY_KINDS = {
    "b": pa.bool_(),
    "i": pa.int64(),
    "u": pa.int64(),
    "f": pa.float64(),
    "U": pa.string(),
}
_ARROW_ERRORS = (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError, TypeError)


def to_arrow_type(column_type: Any) -> pa.DataType:
    """Return the Arrow type a column of the given type is stored as.

    Args:
        column_type: a Python type (``int``, ``float``, ``bool``, ``str``, or an
            Enum class), a NumPy dtype or scalar type, or an Arrow type

    Raises:
        TypeError: if values of this type can't be stored in a snapshot
    """
    if isinstance(column_type, pa.DataType):
        return _widen_type(column_type)
    if isinstance(column_type, type) and issubclass(column_type, enum.Enum):
        # An IntEnum is stored as its value, a plain Enum by its name
        return pa.int64() if issubclass(column_type, int) else pa.string()
    if isinstance(column_type, type) and column_type in _PYTHON_TYPES:
        return _PYTHON_TYPES[column_type]
    try:
        dtype = np.dtype(column_type)
    except TypeError:
        raise TypeError(
            f"{column_type!r} is not a type a snapshot can store; use int, float, "
            "bool, str, an Enum, a NumPy dtype, or an Arrow type"
        ) from None
    arrow_type = _NUMPY_KINDS.get(dtype.kind)
    if arrow_type is None:
        raise TypeError(
            f"NumPy dtype {dtype} can't be stored in a snapshot; only numbers, "
            "booleans, and strings can"
        )
    return arrow_type


def to_arrow_schema(
    columns: Sequence[str],
    schema: pa.Schema | Mapping[str, Any] | None = None,
    fixed: Mapping[str, pa.DataType] | None = None,
) -> pa.Schema:
    """Return the Arrow schema for the given columns.

    Args:
        columns: the names of the columns, in order
        schema: the types given by the user, as a mapping from column name to
            type or as an Arrow schema. Columns it leaves out get the null type,
            so their type is derived from the data.
        fixed: the types of columns the user doesn't set, such as ``unique_id``

    Raises:
        ValueError: if the schema names a column that isn't in ``columns``
        TypeError: if the schema gives a type a snapshot can't store
    """
    fixed = dict(fixed or {})
    if schema is None:
        given = {}
    elif isinstance(schema, pa.Schema):
        given = {field.name: field.type for field in schema}
    else:
        given = dict(schema)

    unknown = set(given) - set(columns)
    if unknown:
        raise ValueError(
            f"the schema has columns that aren't fields of the state: {sorted(unknown)}"
        )

    fields = []
    for name in columns:
        if name in fixed:
            arrow_type = fixed[name]
            if name in given and to_arrow_type(given[name]) != arrow_type:
                raise ValueError(f"column '{name}' is always of type {arrow_type}")
        elif name in given:
            arrow_type = to_arrow_type(given[name])
        else:
            arrow_type = pa.null()
        fields.append(pa.field(name, arrow_type))
    return pa.schema(fields)


class ColumnTypeError(TypeError):
    """Values that don't fit the type of their column.

    Attributes:
        source: the Arrow type of the values
        target: the Arrow type of the column
    """

    def __init__(self, source: pa.DataType, target: pa.DataType):
        """Init."""
        super().__init__(f"values of type {source} don't fit a column of type {target}")
        self.source = source
        self.target = target


def to_arrow_array(values: Any, arrow_type: pa.DataType) -> pa.Array:
    """Return the values of one column as an Arrow array of the given type.

    Args:
        values: the values, as a sequence, a one-dimensional NumPy array, or an
            Arrow array
        arrow_type: the type of the column, or the null type if its type is not
            known yet, in which case it is derived from the values

    Raises:
        ColumnTypeError: if the values don't fit the type
        TypeError: if the values can't be stored at all

    A snapshot never shares memory with the values it is built from, so a
    NumPy array, an Arrow array, or a pandas Series is copied. Arrow would
    otherwise keep a view of its numbers, and the snapshot would change with it.

    A categorical pandas Series, or an Arrow dictionary array, is stored as its
    values, so a column of categories holds the categories themselves.
    """
    if type(values) in (list, tuple):
        array = _array_from_python(values)
    elif isinstance(values, pa.ChunkedArray | pa.Array):
        chunks = values.chunks if isinstance(values, pa.ChunkedArray) else [values]
        # Chunks can each have their own dictionary, so decode them one by one
        chunks = [_decode(chunk) for chunk in chunks]
        value_type = (
            values.type.value_type
            if pa.types.is_dictionary(values.type)
            else values.type
        )
        array = _replace_nan(
            pa.concat_arrays(chunks) if chunks else pa.array([], type=value_type)
        )
    elif isinstance(values, np.ndarray) and values.dtype.kind in "biuf":
        if values.ndim != 1:
            raise TypeError("each row holds one value, not an array")
        array = pa.array(values.copy(), from_pandas=values.dtype.kind == "f")
    elif isinstance(values, np.ndarray):
        array = _array_from_python(values.tolist())
    else:
        # A pandas Series can hold an Arrow array, so handle the result as one.
        # That also copies the numbers, of which Arrow can keep a view.
        return to_arrow_array(_array_from_python(values), arrow_type)
    return _cast(array, arrow_type)


def is_plain_value(value: Any, arrow_type: pa.DataType) -> bool:
    """Return whether a value surely fits a column of the given type as it is.

    This is much faster than building an array to check a single value. If it
    returns False, the value can still fit, and :func:`to_arrow_array` decides.
    """
    if value is None:  # a missing value fits every column
        return True
    value_type = type(value)
    if _PLAIN_TYPES.get(value_type) != arrow_type:
        return False
    if value_type is int:
        return -(2**63) <= value < 2**63
    # Other strings can have characters that Arrow refuses
    return value_type is not str or value.isascii()


def _decode(array: pa.Array) -> pa.Array:
    """Return the values of a dictionary array, and any other array unchanged.

    Arrow turns a categorical pandas Series into a dictionary array, which
    holds codes and the categories they refer to.
    """
    if pa.types.is_dictionary(array.type):
        return array.dictionary_decode()
    return array


def _array_from_python(values: Sequence) -> pa.Array:
    """Build an Arrow array, then turn NaN into nulls in floating-point arrays.

    The type is always inferred and checked against the column afterwards,
    because Arrow truncates a float such as 1.5 when asked for an int array.
    """
    try:
        array = pa.array(_name_enums(values))
    except _ARROW_ERRORS as error:
        # A plain Enum member that doesn't come first is only found when Arrow fails.
        values = [_name_enum(value) for value in values]
        try:
            array = pa.array(values)
        except _ARROW_ERRORS:
            raise TypeError(_reason(error)) from None
    if _has_nan(array):
        # Only floats can be NaN. Keep the float type instead of re-inferring
        # with from_pandas=True, which would accept NaN in non-float columns.
        array = _replace_nan(array)
    return array


def _has_nan(array: pa.Array) -> bool:
    """Return whether a float array contains NaN (or a missing value)."""
    return pa.types.is_floating(array.type) and bool(
        np.isnan(array.to_numpy(zero_copy_only=False)).any()
    )


def _is_plain_enum(value: Any) -> bool:
    """Return whether a value is a member of an Enum that isn't also an int or a str.

    Arrow can't store such a member, while it stores an IntEnum or StrEnum
    member as its value, wherever it is in a column.
    """
    return isinstance(value, enum.Enum) and not isinstance(value, int | str)


def _name_enum(value: Any) -> Any:
    """Return the name of a plain Enum member, and any other value unchanged."""
    return value.name if _is_plain_enum(value) else value


def _name_enums(values: Sequence) -> Sequence:
    """Replace plain Enum members by their names if the first real value is one."""
    for value in values:
        if value is not None:
            if _is_plain_enum(value):
                return [_name_enum(v) for v in values]
            return values
    return values


def _replace_nan(array: pa.Array) -> pa.Array:
    """Return a float array with NaN replaced by missing values."""
    if _has_nan(array):
        return pc.if_else(pc.is_nan(array), pa.scalar(None, array.type), array)
    return array


def _cast(array: pa.Array, arrow_type: pa.DataType) -> pa.Array:
    """Cast an array to the type of its column, or widen it if that is unknown."""
    if array.type == arrow_type:
        return array
    target = _widen_type(array.type) if pa.types.is_null(arrow_type) else arrow_type
    source = array.type
    if source == target:
        return array
    fits = (
        pa.types.is_null(source)
        or (pa.types.is_integer(target) and pa.types.is_integer(source))
        or (
            pa.types.is_floating(target)
            and (pa.types.is_integer(source) or pa.types.is_floating(source))
        )
        or (pa.types.is_string(target) and pa.types.is_large_string(source))
    )
    if not fits:
        raise ColumnTypeError(source, target)
    try:
        return array.cast(target, safe=True)
    except _ARROW_ERRORS as error:
        raise TypeError(_reason(error)) from None


def _widen_type(arrow_type: pa.DataType) -> pa.DataType:
    """Return the type values of the given Arrow type are stored as."""
    if pa.types.is_null(arrow_type) or pa.types.is_boolean(arrow_type):
        return arrow_type
    if pa.types.is_integer(arrow_type):
        return pa.int64()
    if pa.types.is_floating(arrow_type):
        return pa.float64()
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return pa.string()
    raise TypeError(
        f"values of type {arrow_type} can't be stored in a snapshot; a cell holds a "
        "number, a boolean, a string, or a missing value"
    )


def _reason(error: Exception) -> str:
    """Return the first line of an error message."""
    message = str(error).strip().splitlines()
    return message[0] if message else type(error).__name__
