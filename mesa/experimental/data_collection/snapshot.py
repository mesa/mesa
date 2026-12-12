"""Snapshot: the data a dataset hands to a recorder.

A snapshot is a set of named, equally long, one-dimensional columns. It carries
everything a recorder needs to store the data: the column names, the values, and
which columns identify a row. Recorders work only with snapshots, so they don't
need to know which kind of dataset produced one.

Agent, model and table datasets check their values against a ``Schema``. Values
are restricted to numbers, bools, strings, missing values and lists of these. A column's type is
fixed by its first data and can only widen from int to float. Ints that a float
can't hold exactly (beyond 2**53) are never mixed with floats in one column:
that raises, whichever of the two comes first.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

__all__ = ["Schema", "Snapshot"]


def _is_list(type_: pa.DataType) -> bool:
    return pa.types.is_list(type_) or pa.types.is_large_list(type_)


def _allowed(type_: pa.DataType) -> bool:
    """Return whether values of this Arrow type can be recorded.

    Scalars (numbers, bools, strings) and lists of scalars, e.g. positions or
    the ids of an agent's partners.
    """
    if _is_list(type_):
        type_ = type_.value_type
    return (
        pa.types.is_integer(type_)
        or pa.types.is_floating(type_)
        or pa.types.is_boolean(type_)
        or pa.types.is_string(type_)
        or pa.types.is_null(type_)
    )


def _unknown(type_: pa.DataType) -> bool:
    """Return whether a type says nothing yet: all values missing, or empty lists."""
    return pa.types.is_null(type_) or (
        _is_list(type_) and pa.types.is_null(type_.value_type)
    )


def _widens(source: pa.DataType, target: pa.DataType) -> bool:
    """Return whether values of type source fit type target without loss."""
    if pa.types.is_integer(source) and pa.types.is_floating(target):
        return True
    if _is_list(source) and _is_list(target):
        return (
            _unknown(source.value_type)
            or source.value_type == target.value_type
            or _widens(source.value_type, target.value_type)
        )
    return False


def _holds_ints(type_: pa.DataType) -> bool:
    """Return whether a type is ints, or lists of ints."""
    return pa.types.is_integer(type_.value_type if _is_list(type_) else type_)


def _fits_float(array: pa.Array) -> bool:
    """Return whether a float can hold every int in the array exactly."""
    float_ = pa.list_(pa.float64()) if _is_list(array.type) else pa.float64()
    try:
        array.cast(float_)  # a safe cast, so it raises on ints beyond 2**53
    except pa.ArrowInvalid:
        return False
    return True


def _to_array(name: str, values: list) -> pa.Array:
    """Convert a column of values to an Arrow array, inferring its type.

    Raises:
        TypeError: if the values can't be recorded
    """
    try:
        array = pa.array(values)
    except (
        pa.ArrowInvalid,
        pa.ArrowTypeError,
        TypeError,
        ValueError,
        OverflowError,
    ) as e:
        raise TypeError(f"column '{name}': can't record these values ({e})") from e
    if not _allowed(array.type):
        raise TypeError(
            f"column '{name}': can't record values of type {array.type}. Record "
            "numbers, bools, strings, or lists of these."
        )
    return array


class Schema:
    """The types of a dataset's columns, each fixed by its first data.

    Attributes:
        types: the Arrow type of each column, or None while a column has had no
            data that says what its type is
    """

    def __init__(self, names: Iterable[str]):
        """Create a schema for the given columns, with no type known yet."""
        self.types: dict[str, pa.DataType | None] = dict.fromkeys(names)
        # int columns that have held ints a float can't hold exactly
        self._inexact: set[str] = set()

    def fit(self, name: str, values: Sequence[Any]) -> np.ndarray:
        """Return a column's values as an array, fixing its type on its first data.

        A column's type can only widen from int to float, also inside lists.
        Ints that go into a numeric float column are returned as floats. Ints
        that a float can't hold exactly (beyond 2**53) don't fit a float column,
        and floats don't fit a column that has held such ints.

        Raises:
            TypeError: if values can't be recorded or don't fit the column's type
        """
        array, known = _to_array(name, values), self.types[name]
        column = _as_column(values)
        if known is None or array.type == known:
            if known is None and not _unknown(array.type):
                self.types[name] = array.type
            if (
                name not in self._inexact
                and _holds_ints(array.type)
                and not _fits_float(array)
            ):
                self._inexact.add(name)
        elif _unknown(array.type) or _widens(array.type, known):
            try:
                array.cast(known)  # a safe cast, as in #4344
            except pa.ArrowInvalid as e:
                raise TypeError(
                    f"column '{name}': ints that a float can't hold exactly "
                    f"don't fit the column's type {known} ({e})"
                ) from e
            if column.dtype != object:
                column = column.astype(known.to_pandas_dtype())
        elif _widens(known, array.type):
            if name in self._inexact:
                raise TypeError(
                    f"column '{name}': values of type {array.type} don't fit the "
                    "column, which holds ints that a float can't hold exactly"
                )
            self.types[name] = array.type
        else:
            raise TypeError(
                f"column '{name}': values of type {array.type} don't fit the "
                f"column's type {known}"
            )
        return column


def _as_column(values: Sequence[Any]) -> np.ndarray:
    """Return the values as a one-dimensional array, one element per row.

    Values that are sequences themselves (e.g. positions) would make numpy
    build a two-dimensional array, so these are kept as objects instead. They
    are copied, so later changes to a list in the model don't change the column.
    """
    try:
        column = np.asarray(values)
    except ValueError:  # sequences of unequal length
        column = None
    if column is None or column.ndim != 1:
        column = np.empty(len(values), dtype=object)
        for i, value in enumerate(values):
            column[i] = copy.copy(value)
    return column


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The data of one dataset at one moment, ready to be stored.

    Attributes:
        columns: one-dimensional arrays of equal length, by column name
        key: names of the columns that identify a row, e.g. ``("unique_id",)``
            for agent data, or ``()`` if rows have no identity

    Arrays are owned by the snapshot: they don't share memory with the model.
    ``from_values`` and ``from_rows`` also copy lists.
    """

    columns: Mapping[str, np.ndarray]
    key: tuple[str, ...] = ()

    def __post_init__(self):
        """Check that the columns have equal length and contain the key."""
        lengths = {len(column) for column in self.columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"columns have unequal lengths: {sorted(lengths)}")
        missing = set(self.key) - set(self.columns)
        if missing:
            raise ValueError(f"key columns {missing} are not in the snapshot")

    @classmethod
    def from_values(
        cls,
        names: Sequence[str],
        rows: Iterable[Sequence[Any]],
        key: tuple[str, ...] = (),
        schema: Schema | None = None,
    ) -> Snapshot:
        """Build a snapshot from rows of values, in the order of ``names``.

        Args:
            names: the column names
            rows: the values of each row, in the order of ``names``
            key: names of the columns that identify a row
            schema: the dataset's schema, which the values are checked against.
                Without one the values are not checked.

        Raises:
            TypeError: if values can't be recorded or don't fit the schema
        """
        rows = list(rows)
        if not rows:
            return cls({name: np.empty(0) for name in names}, key)
        columns = zip(names, zip(*rows))
        if schema is None:
            return cls({name: _as_column(values) for name, values in columns}, key)
        return cls({name: schema.fit(name, values) for name, values in columns}, key)

    @classmethod
    def from_rows(
        cls,
        names: Sequence[str],
        rows: Iterable[Mapping[str, Any]],
        key: tuple[str, ...] = (),
        schema: Schema | None = None,
    ) -> Snapshot:
        """Build a snapshot from rows given as dicts; see ``from_values``."""
        return cls.from_values(
            names, ([row[name] for name in names] for row in rows), key, schema
        )

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(next(iter(self.columns.values()), ()))

    @property
    def nbytes(self) -> int:
        """Return the size of the columns in bytes (object elements not included)."""
        return sum(column.nbytes for column in self.columns.values())

    def to_records(self, **extra: Any) -> list[dict[str, Any]]:
        """Return the rows as dicts of Python values, with ``extra`` added to each."""
        names = list(self.columns)
        values = zip(*(column.tolist() for column in self.columns.values()))
        return [{**dict(zip(names, row)), **extra} for row in values]

    def to_frame(self, **extra: Any) -> pd.DataFrame:
        """Return the rows as a DataFrame, with ``extra`` added as constant columns."""
        frame = pd.DataFrame(dict(self.columns))
        for name, value in extra.items():
            frame[name] = value
        return frame
