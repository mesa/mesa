"""Cells are positions in space that can have properties and contain agents.

A cell represents a location that can:
- Have properties (like temperature or resources)
- Track and limit the agents it contains
- Connect to neighboring cells
- Provide neighborhood information

Cells form the foundation of the cell space system, enabling rich spatial
environments where both location properties and agent behaviors matter. They're
useful for modeling things like varying terrain, infrastructure capacity, or
environmental conditions.
"""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakSet

import numpy as np

from mesa.discrete_space.cell_agent import CellAgent
from mesa.discrete_space.cell_collection import CellCollection
from mesa.exceptions import (
    AgentMissingException,
    CellFullException,
    ConnectionMissingException,
)

if TYPE_CHECKING:
    from mesa.agent import Agent
    from mesa.discrete_space.discrete_space import DiscreteSpace

Coordinate = tuple[int, ...]


class Cell:
    """The cell represents a position in a discrete space.

    Attributes:
        coordinate (Coordinate) : the logical position(or index) of the cell in the discrete space
        position (np.ndarray | None): the physical position of the cell in the discrete space
        agents (List[Agent]): the agents occupying the cell
        capacity (int): the maximum number of agents that can simultaneously occupy the cell
        random (Random): the random number generator

    """

    __slots__ = [
        "__weakref__",
        "_agents",
        "_directions",  # built on first use from connections, see directions
        "_empty",
        "_neighborhood_cache",
        "_neighborhood_radius1",
        "_position",  # physical position
        "capacity",
        "connections",
        "coordinate",  # Logical index
        "properties",
        "random",
    ]

    @property
    def empty(self) -> bool:  # noqa: D102
        return self._empty

    @empty.setter
    def empty(self, value: bool) -> None:
        self._empty = value

    # How a grid maps cell coordinates to positions. Grid sets these on the cell
    # class it creates, so cells need no reference to their space.
    _mesa_scale = None
    _mesa_offset = None

    # The relative offsets of a grid's neighbors, its dimensions and whether it
    # wraps. Grid sets these on the cell class it creates. Cells use them to work
    # out which neighbor lies in which direction. Offsets is a tuple of offset
    # lists: one list, or, for a hex grid, one list per row parity.
    _mesa_offsets = None
    _mesa_dimensions = None
    _mesa_torus = False

    @property
    def position(self) -> np.ndarray:
        """Get the physical position of the cell.

        For grid cells this is the center of the cell.

        Returns:
            np.ndarray: Physical position of the cell
        """
        if self._position is not None:
            return self._position
        position = np.asarray(self.coordinate, dtype=float)
        scale = self._mesa_scale
        if scale is not None:
            # Grid cell: computed on first use, so cellular automata never pay for it
            position = (position + 0.5) * scale + self._mesa_offset
            position.flags.writeable = False
            self._position = position
        return position

    def __init__(
        self,
        coordinate: Coordinate,
        position: np.ndarray | None = None,
        capacity: int | None = None,
        random: Random | None = None,
    ) -> None:
        """Initialise the cell.

        Args:
            coordinate: coordinates of the cell
            position: physical coordinates of the cell
            capacity (int) : the capacity of the cell. If None, the capacity is infinite
            random (Random) : the random number generator to use

        """
        super().__init__()
        self.coordinate = coordinate  # Logical index
        if position is not None:
            # Copied, so the caller's array stays writeable and can't move the cell
            position = np.array(position, dtype=float)
            position.flags.writeable = False
        self._position = position  # Physical position
        self.connections: dict[Coordinate, Cell] = {}
        self._directions: dict[Coordinate, Cell] | None = None
        self._agents: list[
            CellAgent
        ] = []  # TODO:: change to AgentSet or weakrefs? (neither is very performant, )
        self._empty: bool = True  # a freshly created cell holds no agents
        self.capacity: int | None = capacity
        self.properties: dict[
            Coordinate, object
        ] = {}  # fixme still used by voronoi mesh
        self.random = random
        self._neighborhood_cache: dict[tuple[int, bool], CellCollection[Cell]] = {}
        self._neighborhood_radius1: CellCollection[Cell] | None = None

    def connect(self, other: Cell) -> None:
        """Connects this cell to another cell.

        Connections are keyed by the coordinate of the other cell.

        Args:
            other (Cell): other cell to connect to

        """
        self._clear_cache()
        self.connections[other.coordinate] = other

    def disconnect(self, other: Cell) -> None:
        """Disconnects this cell from another cell.

        Args:
            other (Cell): other cell to remove from connections

        """
        if self.connections.get(other.coordinate) is not other:
            raise ConnectionMissingException(self, other)

        del self.connections[other.coordinate]
        self._clear_cache()

    def add_agent(self, agent: CellAgent) -> None:
        """Adds an agent to the cell.

        Args:
            agent (CellAgent): agent to add to this Cell

        """
        if self.capacity is not None and len(self._agents) >= self.capacity:
            raise CellFullException(self.coordinate)

        self._agents.append(agent)
        # Only a change between empty and occupied updates the empty layer
        if len(self._agents) == 1:
            self.empty = False

    def remove_agent(self, agent: CellAgent) -> None:
        """Removes an agent from the cell.

        Args:
            agent (CellAgent): agent to remove from this cell

        """
        try:
            self._agents.remove(agent)
        except ValueError as e:
            raise AgentMissingException(agent, self.coordinate) from e

        if not self._agents:
            self.empty = True

    @property
    def is_empty(self) -> bool:
        """Returns a bool of the contents of a cell."""
        return not self._agents

    @property
    def is_full(self) -> bool:
        """Returns a bool of the contents of a cell."""
        if self.capacity is None:
            return False
        return len(self._agents) >= self.capacity

    @property
    def agents(self) -> list[CellAgent]:
        """Returns a list of the agents occupying the cell."""
        return self._agents.copy()

    def __repr__(self):  # noqa
        return f"Cell({self.coordinate}, {self.agents})"

    @property
    def directions(self) -> dict[Coordinate, Cell]:
        """Returns the neighbors of a grid cell, keyed by their direction.

        A direction is the offset from this cell to the neighbor, such as
        ``(0, 1)``. On a torus, the neighbor across the edge is included. A
        connection that is not one of the grid's offsets has no direction.

        The mapping is built on first use and rebuilt after the connections of
        this cell change.

        Raises:
            AttributeError: if the cell is not part of a grid, so that
                ``hasattr(cell, "directions")`` is False for such a cell.
        """
        if self._directions is None:
            self._directions = self._build_directions()
        return self._directions

    def _build_directions(self) -> dict[Coordinate, Cell]:
        offsets = self._mesa_offsets
        if offsets is None:
            raise AttributeError(
                f"{type(self).__name__} has no directions: directions are only "
                "defined for cells in a grid."
            )
        coordinate = self.coordinate
        # hex grids have different offsets for even and odd rows
        offsets = (
            offsets[0] if len(offsets) == 1 else offsets[coordinate[1] % len(offsets)]
        )
        dimensions = self._mesa_dimensions
        torus = self._mesa_torus
        connections = self.connections

        directions = {}
        for offset in offsets:
            target = tuple(c + d for c, d in zip(coordinate, offset))
            if torus:
                target = tuple(t % n for t, n in zip(target, dimensions))
            neighbor = connections.get(target)
            if neighbor is not None:
                directions[offset] = neighbor
        return directions

    @property
    def neighborhood(self) -> CellCollection[Cell]:
        """Returns the direct neighborhood of the cell.

        This is equivalent to cell.get_neighborhood(radius=1).
        """
        neighborhood = self._neighborhood_radius1
        if neighborhood is None:
            neighborhood = self._create_neighborhood(1, False)
            self._neighborhood_radius1 = neighborhood
            _ACTIVE_NEIGHBORHOOD_CELLS.add(self)

        return neighborhood

    def _create_neighborhood(
        self, radius: int, include_center: bool
    ) -> CellCollection[Cell]:
        """Create a CellCollection for the requested neighborhood."""
        return CellCollection[Cell](
            self._neighborhood(radius=radius, include_center=include_center),
            random=self.random,
        )

    def get_neighborhood(
        self, radius: int = 1, include_center: bool = False
    ) -> CellCollection[Cell]:
        """Returns a CellCollection of all neighboring cells for the given radius.

        For getting the direct neighborhood (i.e., radius=1) you can also use
        the `neighborhood` property.

        Args:
            radius (int): the radius of the neighborhood
            include_center (bool): include the center of the neighborhood

        Returns:
            a CellCollection of all neighboring cells
        """
        if radius == 1 and not include_center:
            return self.neighborhood

        cache_key = (radius, include_center)
        try:
            return self._neighborhood_cache[cache_key]
        except KeyError:
            neighborhood = self._create_neighborhood(radius, include_center)
            self._neighborhood_cache[cache_key] = neighborhood
            _ACTIVE_NEIGHBORHOOD_CELLS.add(self)
            return neighborhood

    def _neighborhood(
        self, radius: int = 1, include_center: bool = False
    ) -> dict[Cell, list[Agent]]:
        """Return cells within given radius using iterative BFS.

        Note: This implementation uses iterative breadth-first search instead
        of recursion to avoid RecursionError on large radius values.
        """
        if radius < 1:
            raise ValueError("radius must be at least 1")

        # Fast path for radius=1 (most common case) - avoid BFS overhead
        if radius == 1:
            neighborhood = {
                neighbor: neighbor._agents for neighbor in self.connections.values()
            }
            if include_center:
                neighborhood[self] = self._agents
            else:
                neighborhood.pop(self, None)
            return neighborhood

        # Track discovered neighbors in the neighborhood dictionary.
        # Keep only the center in a separate set to preserve equality semantics.
        center = {self}
        neighborhood = {}
        current_layer = list(self.connections.values())

        for neighbor in current_layer:
            if neighbor not in neighborhood and neighbor not in center:
                neighborhood[neighbor] = neighbor._agents

        for _ in range(radius - 1):
            next_layer = []
            for cell in current_layer:
                for neighbor in cell.connections.values():
                    if neighbor not in neighborhood and neighbor not in center:
                        neighborhood[neighbor] = neighbor._agents
                        next_layer.append(neighbor)

            current_layer = next_layer
            if not current_layer:
                break

        if include_center:
            neighborhood[self] = self._agents

        return neighborhood

    def __getstate__(self):
        """Return state of the Cell.

        Neighbors are replaced with their coordinates to avoid deep recursion
        while preserving the connection keys.
        """
        state = super().__getstate__()
        # Neighborhoods are derived from connections and must not be serialized.
        # Store empty cache state for multiprocessing.
        state[1]["_neighborhood_cache"] = {}
        state[1]["_neighborhood_radius1"] = None
        # Replace neighbor objects with their coordinates to avoid deep recursion
        # while preserving the connection keys.
        state[1]["connections"] = {
            key: neighbor.coordinate for key, neighbor in self.connections.items()
        }
        state[1]["_directions"] = None  # rebuilt on first use
        return state

    def __setstate__(self, state):
        """Restore the state of the Cell.

        Copying and pickling make arrays writeable again, so the position is
        made read-only here, as it is when the cell is created.
        """
        dict_state, slot_state = state
        if dict_state:
            self.__dict__.update(dict_state)
        for name, value in slot_state.items():
            setattr(self, name, value)
        if self._position is not None:
            self._position.flags.writeable = False
        # A copy that starts at this cell reaches its space through the agents in
        # the cell, so the space is restored before this cell. The connections are
        # still coordinates then, and are looked up in that space here.
        space = _RESTORED_AFTER_SPACE.pop(self, None)
        if space is not None:
            self.connections = {
                key: space._cells[coord] for key, coord in self.connections.items()
            }

    def _clear_cache(self) -> None:
        """Invalidate all live neighborhood caches after a topology change.

        The weak registry tracks cells with populated caches without retaining
        them. Cached CellCollections may hold strong references to neighboring
        cells, but those references belong to the cell object graph rather than
        making the global registry a root for that graph. The directions of this
        cell are derived from its own connections, so only those are reset here.
        """
        self._directions = None

        if not _ACTIVE_NEIGHBORHOOD_CELLS:
            return

        for cell in _ACTIVE_NEIGHBORHOOD_CELLS:
            cell._neighborhood_cache.clear()
            cell._neighborhood_radius1 = None
        _ACTIVE_NEIGHBORHOOD_CELLS.clear()


# Weak references avoid making this registry a root for Cells or their models.
_ACTIVE_NEIGHBORHOOD_CELLS: WeakSet[Cell] = WeakSet()

# Cells whose space was restored before them during a copy or unpickling, with
# that space, see Cell.__setstate__ and DiscreteSpace.__setstate__.
_RESTORED_AFTER_SPACE: WeakKeyDictionary[Cell, DiscreteSpace] = WeakKeyDictionary()
