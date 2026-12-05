"""Snapshot: the data a dataset hands to a recorder.

A snapshot is a set of named, equally long, one-dimensional columns. It carries
everything a recorder needs to store the data: the column names, the values, and
which columns identify a row. Recorders work only with snapshots, so they don't
need to know which kind of dataset produced one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["Snapshot"]


def _as_column(values: Sequence[Any]) -> np.ndarray:
    """Return the values as a one-dimensional array, one element per row.

    Values that are sequences themselves (e.g. positions) would make numpy
    build a two-dimensional array, so these are kept as objects instead.
    """
    try:
        column = np.asarray(values)
    except ValueError:  # sequences of unequal length
        column = None
    if column is None or column.ndim != 1:
        column = np.empty(len(values), dtype=object)
        for i, value in enumerate(values):
            column[i] = value
    return column


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The data of one dataset at one moment, ready to be stored.

    Attributes:
        columns: one-dimensional arrays of equal length, by column name
        key: names of the columns that identify a row, e.g. ``("unique_id",)``
            for agent data, or ``()`` if rows have no identity

    Arrays are owned by the snapshot: they don't share memory with the model.
    Elements of object columns (e.g. lists) are not copied.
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
    ) -> Snapshot:
        """Build a snapshot from rows of values, in the order of ``names``."""
        rows = list(rows)
        if not rows:
            return cls({name: np.empty(0) for name in names}, key)
        return cls(
            {name: _as_column(values) for name, values in zip(names, zip(*rows))},
            key,
        )

    @classmethod
    def from_rows(
        cls,
        names: Sequence[str],
        rows: Iterable[Mapping[str, Any]],
        key: tuple[str, ...] = (),
    ) -> Snapshot:
        """Build a snapshot from rows given as dicts."""
        return cls.from_values(
            names, ([row[name] for name in names] for row in rows), key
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
