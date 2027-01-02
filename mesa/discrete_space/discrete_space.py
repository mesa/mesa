"""Abstract Base class for building cell-based spatial environments.

DiscreteSpace provides the core functionality needed by all cell-based spaces:
- Cell creation and tracking
- Agent-cell relationship management
- Property Layer support
- Random selection capabilities
- Capacity management

This serves as the foundation for specific space implementations like grids
and networks, ensuring consistent behavior and shared functionality across
different space types. All concrete cell space implementations (grids, networks, etc.)
inherit from this class.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from random import Random
from typing import Any, ClassVar, TypeVar

import numpy as np

from mesa.agent import AgentSet
from mesa.discrete_space.cell import Cell
from mesa.discrete_space.cell_collection import CellCollection
from mesa.discrete_space.property_layers import PropertyLayersMixin
from mesa.exceptions import CellMissingException, SpaceException
from mesa.utils import INT_TYPES

T = TypeVar("T", bound=Cell)


class DiscreteSpace[T: Cell](PropertyLayersMixin, ABC):
    """Base class for all discrete spaces.

    Attributes:
        capacity (int): The capacity of the cells in the discrete space
        all_cells (CellCollection): The cells composing the discrete space
        random (Random): The random number generator
        cell_klass (Type) : the class of the cells of this space. Every space has its own, which is a subclass
            of the class that was passed.
        empties (CellCollection) : collection of all cells that are empty
        property_layers (dict[str, np.ndarray]): the property layers of the discrete space, by name. The value
            of a cell is at ``array[cell.layer_index]``.
        crs (Any): The coordinate reference system, or None

    Notes:
        A `UserWarning` is issued if `random=None`. You can resolve this warning by explicitly
        passing a random number generator. In most cases, this will be the seeded random number
        generator in the model. So, you would do `random=self.random` in a `Model` or `Agent` instance.

    """

    # The class that the cells of this kind of space have to be based on
    _cell_base: ClassVar[type[Cell]] = Cell

    @staticmethod
    def _check_capacity(capacity: int | np.integer) -> int:
        """Return capacity as a plain int, raising if it is not a valid capacity."""
        if isinstance(capacity, bool | np.bool_) or not isinstance(capacity, INT_TYPES):
            raise TypeError(
                "capacity must be an integer, or None for no limit, "
                f"got {type(capacity).__name__}."
            )
        if capacity < 0:
            raise ValueError(f"capacity must not be negative, got {capacity}.")
        return int(capacity)

    def __init__(
        self,
        *,
        capacity: int | np.integer | None = None,
        cell_klass: type[T] = Cell,
        random: Random | None = None,
        crs: Any = None,
    ):
        """Instantiate a DiscreteSpace.

        Args:
            capacity: the maximum number of agents in a cell, as a Python or NumPy
                integer, or None for no limit
            cell_klass: the class for all cells
            random: random number generator
            crs: the coordinate reference system, or None. Any object that can be
                compared, such as ``"EPSG:28992"`` or a pyproj CRS. Mesa only checks
                that a location and the one it follows have the same one, if both
                spaces have one. So set it on the followed space too.

        Raises:
            TypeError: if capacity is not an integer or None, or if cell_klass is
                not a cell class for this kind of space
            ValueError: if capacity is negative
        """
        super().__init__()
        if not issubclass(cell_klass, self._cell_base):
            raise TypeError(
                f"The cells of a {type(self).__name__} must be based on "
                f"{self._cell_base.__name__}, but {cell_klass.__name__} is not a "
                "subclass of it."
            )
        self.capacity = None if capacity is None else self._check_capacity(capacity)
        self._cells: dict[tuple[int, ...], T] = {}
        if random is None:
            warnings.warn(
                "Random number generator not specified, this can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()
        self.random = random
        self.crs = crs
        self.cell_klass = self._create_cell_class(cell_klass)
        self.property_layers: dict[str, np.ndarray] = {}
        self._read_only_layers: set[str] = set()
        self._layer_defaults: dict[str, Any] = {}

    @property
    def agents(self) -> AgentSet:
        """Return an AgentSet with the agents in the space."""
        return AgentSet(self.all_cells.agents, random=self.random)

    @abstractmethod
    def _connect_cells(self) -> None: ...

    @abstractmethod
    def find_nearest_cell(self, position: np.ndarray) -> T:
        """Find the cell at or nearest to the given position.

        Locations take a ValueError to mean that there is no cell, so an agent can
        leave the space because of it. Don't raise it for anything else.

        Raises:
            ValueError: if the space has no cell for the position
        """

    @property
    def _layer_shape(self) -> tuple[int, ...]:
        """One value per cell, for a space whose cells aren't on a grid."""
        return (len(self._cells),)

    def _register_cell(self, cell: T) -> None:
        """Make a cell part of this space, and give it the next layer index."""
        cell.layer_index = len(self._cells)
        self._cells[cell.coordinate] = cell
        self.__dict__.pop("all_cells", None)

    def _cell_of(self, agent) -> T | None:
        """Return a cell of this space that the agent is in, or None.

        Looks at ``agent.cell`` and at the agent's declared locations, so it works
        for any agent, whatever its locations are called.
        """
        cells = self._cells
        cell = getattr(agent, "cell", None)
        if isinstance(cell, Cell) and cells.get(cell.coordinate) is cell:
            return cell
        state = agent.__dict__
        for location in agent._mesa_locations:
            cell = state.get(location._key)
            if isinstance(cell, Cell) and cells.get(cell.coordinate) is cell:
                return cell
        return None

    def add_connection(self, cell1: T, cell2: T):
        """Add a connection between the two cells, in both directions.

        Note:
            This clears the direct (radius=1) cached neighborhoods of the affected
            cells and any cached multi-hop (radius > 1) neighborhoods in the space,
            and each is built again when it is next used.

        Raises:
            ValueError: If one of the cells is not in this space, or if they are the
                same cell.

        """
        self._check_can_connect(cell1, cell2)
        cell1.connect(cell2)

    def _check_can_connect(self, cell1: T, cell2: T) -> None:
        """Raise if a cell is not in this space, or if the cells are the same."""
        if cell1 is cell2:
            raise ValueError(f"{cell1} can't be connected to itself.")
        self._check_in_space(cell1, cell2)

    def _check_in_space(self, *cells: T) -> None:
        """Raise if a cell is not in this space.

        Connections are stored by coordinate, so a cell of another space would be
        taken for the cell of this space that has the same coordinate.
        """
        for cell in cells:
            if self._cells.get(cell.coordinate) is not cell:
                raise ValueError(
                    f"{cell} is not in this space, so its connections can't be "
                    "changed here."
                )

    def remove_connection(self, cell1: T, cell2: T):
        """Remove the connection between the two cells, in both directions.

        Note:
            This clears the direct (radius=1) cached neighborhoods of the affected
            cells and any cached multi-hop (radius > 1) neighborhoods in the space,
            and each is built again when it is next used.

        Raises:
            ValueError: If one of the cells is not in this space.
            ConnectionMissingException: If the cells are not connected. Nothing is
                changed in that case.

        """
        self._check_in_space(cell1, cell2)
        cell1.disconnect(cell2)

    @cached_property
    def all_cells(self):
        """Return all cells in space."""
        return CellCollection(
            {cell: cell._agents for cell in self._cells.values()}, random=self.random
        )

    def __iter__(self):  # noqa
        return iter(self._cells.values())

    def __contains__(self, item: T | tuple[int, ...]) -> bool:
        """Check if a cell, or a cell with this coordinate, is in the space."""
        if isinstance(item, Cell):
            return self._cells.get(item.coordinate) is item
        return item in self._cells

    def __getitem__(self, key: tuple[int, ...]) -> T:  # noqa: D105
        try:
            return self._cells[key]
        except KeyError as e:
            raise CellMissingException(key) from e

    @property
    def empties(self) -> CellCollection[T]:
        """Return all empty in spaces."""
        return self.all_cells.select(lambda cell: cell.is_empty)

    def select_random_empty_cell(self) -> T:
        """Select random empty cell.

        Raises:
            SpaceException: if the space holds no empty cell.

        """
        empties = list(self.empties)
        if not empties:
            raise SpaceException(
                f"{type(self).__name__} is completely full. No empty cells "
                "available. Cannot select a random empty cell."
            )
        return self.random.choice(empties)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state, with the class that the cells are based on."""
        state = dict(super().__getstate__())
        # The class of the cells is made at run time, so it can't be pickled
        state["cell_klass"] = self.cell_klass.__bases__[0]
        return state

    def __setstate__(self, state):
        """Set the state of the discrete space and rebuild the connections.

        The cells are restored as instances of the class they are based on. They
        move to a new class for this space, which gets the accessors of the
        property layers.
        """
        self.__dict__ = state

        self.cell_klass = self._create_cell_class(self.cell_klass)
        self.cell_klass._restored_cells = self._cells
        for name in self.property_layers:
            self._set_layer_accessor(name)

        for cell in self._cells.values():
            cell.__class__ = self.cell_klass
            # If the copy started at a cell, that cell has no state yet. It then
            # restores its own connections, see Cell.__setstate__.
            if hasattr(cell, "connections"):
                cell._restore_connections(self._cells)
