"""Collection class for managing and querying groups of cells.

The CellCollection class provides a consistent interface for operating on multiple
cells, supporting:
- Filtering and selecting cells based on conditions
- Random cell and agent selection
- Access to contained agents
- Group operations

This is useful for implementing area effects, zones, or any operation that needs
to work with multiple cells as a unit. The collection handles efficient iteration
and agent access across cells. The class is used throughout the cell space
implementation to represent neighborhoods, selections, and other cell groupings.
"""

from __future__ import annotations

import operator
import warnings
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property, reduce
from random import Random
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from mesa.utils import resolve_at_most

if TYPE_CHECKING:
    from mesa.discrete_space.cell import Cell
    from mesa.discrete_space.cell_agent import CellAgent

T = TypeVar("T", bound="Cell")

RAISES = object()


class CellCollection[T: Cell]:
    """An immutable collection of cells.

    Attributes:
        cells (tuple[Cell, ...]): The cells this collection represents
        agents (List[CellAgent]) : List of agents occupying the cells in this collection
        random (Random) : The random number generator

    Notes:
        A `UserWarning` is issued if `random=None`. You can resolve this warning by explicitly
        passing a random number generator. In most cases, this will be the seeded random number
        generator in the model. So, you would do `random=self.random` in a `Model` or `Agent` instance.


    """

    def __init__(
        self,
        cells: Mapping[T, list[CellAgent]] | Iterable[T],
        random: Random | None = None,
    ) -> None:
        """Initialize a CellCollection.

        Args:
            cells: cells to add to the collection
            random: a seeded random number generator.
        """
        if isinstance(cells, Mapping):
            self._cells = dict(cells)
        else:
            self._cells = {cell: cell._agents for cell in cells}

        # Get capacity from first cell if collection is not empty
        self._capacity: int | None = (
            next(iter(self._cells.keys())).capacity if self._cells else None
        )

        if random is None:
            warnings.warn(
                "Random number generator not specified, this can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()
        self.random = random

    @classmethod
    def _from_dict(
        cls,
        cells: dict[T, list[CellAgent]],
        random: Random,
    ) -> CellCollection[T]:
        """Create a CellCollection from an existing cells mapping without copying."""
        collection = cls.__new__(cls)
        collection._cells = cells
        collection._capacity = next(iter(cells)).capacity if cells else None
        collection.random = random
        return collection

    def __iter__(self):
        """Iterate over the cells in this collection."""
        return iter(self._cells)

    def __getitem__(self, key: T) -> list[CellAgent]:
        """Return a shallow copy of the agents associated with a cell."""
        return self._cells[key].copy()

    def __len__(self) -> int:
        """Return the number of cells in this collection."""
        return len(self._cells)

    def __repr__(self):
        """Return a string representation of this collection."""
        return f"CellCollection({self._cells})"

    @cached_property
    def cells(self) -> tuple[T, ...]:
        """The cells in this collection, as a tuple."""
        return tuple(self._cells)

    @property
    def agents(self) -> list[CellAgent]:
        """The agents in the cells of this collection, as a new list.

        It is a snapshot, so agents that move while you loop over it are still
        each visited once.
        """
        # Extending one new list is faster than iterating a chain of the live
        # lists, and leaves the cells' own lists untouched.
        return reduce(operator.iadd, self._cells.values(), [])

    def select_random_cell(self, default=RAISES) -> T | None:
        """Select a random cell from the collection.

        Args:
            default: Value to return if the collection is empty.
                     If not provided, raises LookupError.

        Returns:
            T: A random cell, or the default value if provided and collection is empty.

        Raises:
            LookupError: If collection is empty and no default is provided.
        """
        if not self._cells:
            if default is RAISES:
                raise LookupError("Cannot select random cell from empty collection")
            return default

        cells = self.cells
        random = self.random
        if type(random).choice is Random.choice:
            return cells[random._randbelow(len(cells))]
        return random.choice(cells)

    def select_random_agent(self, default=RAISES) -> CellAgent | None:
        """Select a random agent from the collection.

        Args:
            default: Value to return if the collection is empty.
                     If not provided, raises LookupError.

        Returns:
            CellAgent: A random agent, or the default value if provided and collection is empty.

        Raises:
            LookupError: If collection is empty and no default is provided.
        """
        agents = list(self.agents)

        if not agents:
            if default is RAISES:
                raise LookupError("Cannot select random agent from empty collection")
            return default

        return self.random.choice(agents)

    def select(
        self,
        filter_func: Callable[[T], bool] | None = None,
        at_most: int | float | np.integer | np.floating = float("inf"),
    ):
        """Select cells based on filter function.

        Args:
            filter_func: filter function
            at_most: The maximum amount of cells to select (numpy integers and floats are accepted). Defaults to infinity.
              - If an integer, at most the first number of matching cells is selected.
              - If a float between 0 and 1, at most that fraction of original number of cells

        Returns:
            CellCollection

        Raises:
            TypeError: If at_most is not an integer or float, or is a boolean.
            ValueError: If at_most is a negative integer, or a float not in the range (0.0, 1.0].

        """
        if filter_func is None and at_most == float("inf"):
            return self

        at_most = resolve_at_most(at_most, len(self))

        def cell_generator(filter_func, at_most):
            count = 0
            for cell, agents in self._cells.items():
                if count >= at_most:
                    break
                if not filter_func or filter_func(cell):
                    yield cell, agents
                    count += 1

        return CellCollection(
            dict(cell_generator(filter_func, at_most)),
            random=self.random,
        )
