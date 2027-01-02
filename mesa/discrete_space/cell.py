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
from typing import TYPE_CHECKING, Any, ClassVar
from weakref import WeakSet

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

Coordinate = tuple[int, ...]


class Cell:
    """The cell represents a position in a discrete space.

    Attributes:
        coordinate (Coordinate) : the logical position (or index) of the cell in the discrete space. It says
            which cell this is, and ``space[cell.coordinate]`` is the cell.
        layer_index (tuple[int, ...] | int): where the values of the cell are in a property layer, so
            ``space.heat[cell.layer_index]``. The space sets it, and a cell that isn't in a space doesn't
            have it.
        position (np.ndarray | None): the physical position of the cell in the discrete space
        agents (List[Agent]): the agents occupying the cell
        capacity (int): the maximum number of agents that can simultaneously occupy the cell
        random (Random): the random number generator

    """

    __slots__ = [
        "__weakref__",
        "_agents",
        "_empty",
        "_neighborhood_cache",
        "_neighborhood_radius1",
        "_position",  # physical position
        "capacity",
        "connections",
        "coordinate",  # Logical index
        "layer_index",  # Set by the space, see DiscreteSpace._register_cell
        "random",
    ]

    # The cells of the space by coordinate. Only set on the class that a restored
    # space makes for its cells, see DiscreteSpace.__setstate__.
    _restored_cells: ClassVar[dict[Any, Cell] | None] = None

    # The cells with cached multi-hop (radius > 1) neighborhoods. Each space has
    # its own set, on the class it makes for its cells, so models in different
    # threads don't share one. The references are weak, so the set doesn't keep
    # the cells or their model alive.
    _cells_with_cache: ClassVar[WeakSet[Cell]] = WeakSet()

    def __init_subclass__(cls, **kwargs):
        """Refuse a cell class with an add_agent or remove_agent of its own."""
        super().__init_subclass__(**kwargs)
        for name in ("add_agent", "remove_agent"):
            if getattr(cls, name) is not getattr(Cell, name):
                raise TypeError(
                    f"{cls.__name__} can't define {name}, because Mesa doesn't call it. "
                    "To limit the number of agents in a cell, set its capacity. If it "
                    "depends on the agent, check it before you move the agent."
                )

    @property
    def empty(self) -> bool:  # noqa: D102
        return self._empty

    @empty.setter
    def empty(self, value: bool) -> None:
        self._empty = value

    @property
    def position(self) -> np.ndarray:
        """Get the physical position of the cell.

        Returns:
            np.ndarray: Physical position of the cell
        """
        if self._position is not None:
            return self._position
        return np.asarray(self.coordinate, dtype=float)

    def __init__(
        self,
        coordinate: Coordinate,
        *,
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
        self._agents: list[
            CellAgent
        ] = []  # TODO:: change to AgentSet or weakrefs? (neither is very performant, )
        self._empty: bool = True  # a freshly created cell holds no agents
        self.capacity: int | None = capacity
        self.random = random
        self._neighborhood_cache: dict[tuple[int, bool], CellCollection[Cell]] = {}
        self._neighborhood_radius1: CellCollection[Cell] | None = None

    def connect(self, other: Cell) -> None:
        """Connect this cell and another cell to each other.

        Connections are keyed by the coordinate of the other cell. If the cells are
        in a space, use its ``add_connection``, which also checks that they are.

        Args:
            other (Cell): other cell to connect to

        Raises:
            ValueError: If ``other`` is this cell itself, or if one of the cells is
                already connected to another cell with the same coordinate.

        """
        if other is self:
            raise ValueError(f"{self} can't be connected to itself.")
        # Replacing a neighbor would leave that one connected in one direction only
        for cell, neighbor in ((self, other), (other, self)):
            if cell.connections.get(neighbor.coordinate, neighbor) is not neighbor:
                raise ValueError(
                    f"{cell} is already connected to another cell with the coordinate "
                    f"{neighbor.coordinate}."
                )
        self._connect_one_way(other)
        other._connect_one_way(self)

    def disconnect(self, other: Cell) -> None:
        """Remove the connection between this cell and another cell.

        Args:
            other (Cell): other cell to remove from connections

        Raises:
            ConnectionMissingException: If the cells are not connected.

        """
        self._disconnect_one_way(other)
        other._disconnect_one_way(self)

    def _connect_one_way(self, other: Cell) -> None:
        """Make another cell a neighbor of this one, but not the other way around.

        For a space that connects its cells one by one, and for directed networks.
        """
        self._clear_cache()
        self.connections[other.coordinate] = other

    def _disconnect_one_way(self, other: Cell) -> None:
        """Remove another cell from the neighbors of this one only."""
        if self.connections.get(other.coordinate) is not other:
            raise ConnectionMissingException(self, other)

        del self.connections[other.coordinate]
        self._clear_cache()

    def add_agent(self, agent: CellAgent) -> None:
        """Raise, because the agent would not know that it is in this cell."""
        raise TypeError(
            "You can't add or remove an agent through its cell. Use agent.cell = cell "
            "to place or move a CellAgent, and agent.cell = None to take it out."
        )

    remove_agent = add_agent

    def _add_agent(self, agent: CellAgent) -> None:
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

    def _remove_agent(self, agent: CellAgent) -> None:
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
    def neighborhood(self) -> CellCollection[Cell]:
        """Returns the direct neighborhood of the cell.

        This is equivalent to cell.get_neighborhood(radius=1).
        """
        neighborhood = self._neighborhood_radius1
        if neighborhood is None:
            neighborhood = self._create_neighborhood(1, False)
            self._neighborhood_radius1 = neighborhood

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
        self, radius: int = 1, *, include_center: bool = False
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
            if radius > 1:
                self._cells_with_cache.add(self)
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

        # A copy that starts at this cell reaches the space through an agent in the
        # cell, so the space was restored first and couldn't connect this cell yet.
        if self._restored_cells is not None:
            self._restore_connections(self._restored_cells)

    def _restore_connections(self, cells: dict[Any, Cell]) -> None:
        """Replace the coordinates in the connections by the cells themselves."""
        self.connections = {
            key: cells[coordinate] for key, coordinate in self.connections.items()
        }

    def _clear_cache(self) -> None:
        """Clear this cell's radius-1 cache and any cached multi-hop neighborhoods.

        A cell's direct (radius=1) neighborhood depends only on its own
        connections, so untouched cells keep theirs. A neighborhood with
        radius > 1 can change by a connection between two other cells, so all
        cached multi-hop neighborhoods in the space are cleared.
        """
        self._neighborhood_radius1 = None
        if self._neighborhood_cache:
            self._neighborhood_cache.pop((1, True), None)

        cells = self._cells_with_cache
        if not cells:
            return

        for cell in cells:
            cell._neighborhood_cache.clear()
        cells.clear()
