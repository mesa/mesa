"""Network-based cell space using arbitrary connection patterns.

Creates spaces where cells connect based on network relationships rather than
spatial proximity. Built on NetworkX graphs, this enables:
- Arbitrary connectivity patterns between cells
- Graph-based neighborhood definitions
- Logical rather than physical distances
- Dynamic connectivity changes
- Integration with NetworkX's graph algorithms

Useful for modeling systems like social networks, transportation systems,
or any environment where connectivity matters more than physical location.
"""

from collections.abc import Callable, Mapping
from random import Random
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from mesa.discrete_space.cell import Cell
from mesa.discrete_space.discrete_space import DiscreteSpace
from mesa.exceptions import (
    CellMissingException,
    CellNotEmptyException,
    SpaceException,
)


class NetworkCell(Cell):
    """A cell in a network. Its coordinate is its node in the graph.

    Subclass this for a cell class of your own, and pass it to the network as
    ``cell_klass``.
    """

    __slots__ = []


class Network(DiscreteSpace[NetworkCell]):
    """A networked discrete space.

    The coordinate of a cell is its node in the graph, so ``network["home"]`` is the
    cell of the node ``"home"``. The values of a property layer are in the order of
    the cells, and ``cell.layer_index`` says where those of a cell are.
    """

    _cell_base = NetworkCell

    def __init__(
        self,
        G: Any,  # noqa: N803
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[NetworkCell] = NetworkCell,
        layout: Mapping | Callable | None = None,
    ) -> None:
        """A Networked grid.

        Args:
            G: a NetworkX Graph instance.
            capacity (int) : the capacity of the cell
            random (Random): a random number generator
            cell_klass (type[NetworkCell]): The class to use for the cells, NetworkCell
                or a subclass of it
            layout: A dictionary mapping node IDs to physical positions (x, y),
                or a callable that generates them (e.g. nx.spring_layout).
                It defaults to nx.circular_layout
                This ensures all nodes possess physical (x, y) positions for visualization and
                spatial queries without introducing performance bottlenecks on large graphs
        """
        if layout is None:
            import networkx as nx  # noqa: PLC0415

            layout = nx.circular_layout

        super().__init__(capacity=capacity, random=random, cell_klass=cell_klass)
        self.G = G

        # Resolve positions from the layout argument
        node_positions = {}
        if callable(layout):
            node_positions = layout(self.G)
        elif isinstance(layout, Mapping):
            node_positions = layout
        else:
            raise TypeError(
                "Incorrect Layout Argument.\nShould be either `Mapping` or `Callable`"
            )

        self._kdtree_cells = []
        self._kdtree_dirty = False  # True when KDTree needs a rebuild.
        positions_for_tree = []

        # Create cells and gather KD-Tree data simultaneously
        for node_id in self.G.nodes:
            try:
                pos = node_positions[node_id]
            except KeyError as e:
                raise SpaceException(
                    f"Node ID '{node_id}' is missing from the provided layout dictionary."
                ) from e

            cell = self.cell_klass(
                coordinate=node_id,
                capacity=self.capacity,
                random=self.random,
                position=pos,
            )
            self._register_cell(cell)

            self._kdtree_cells.append(cell)
            positions_for_tree.append(pos)

        if positions_for_tree:
            self._kdtree = KDTree(np.array(positions_for_tree))
        else:
            self._kdtree = None

        self._connect_cells()

    def _rebuild_kdtree(self) -> None:
        """Rebuild the KD-Tree."""
        if self._kdtree_cells:
            positions = np.array([c._position for c in self._kdtree_cells])
            self._kdtree = KDTree(positions)
        else:
            self._kdtree = None
        self._kdtree_dirty = False  # set to false after rebuilding  every time

    def _connect_cells(self) -> None:
        for cell in self.all_cells:
            self._connect_single_cell(cell)

    def _connect_single_cell(self, cell: NetworkCell):
        for node_id in self.G.neighbors(cell.coordinate):
            cell.connect(self._cells[node_id])

    def find_nearest_cell(self, position: np.ndarray) -> NetworkCell:
        """Find the network node nearest to the given position.

        Only works for spatial networks (networks with node positions).

        Note:
            The KD-Tree index is rebuilt lazily. If cells were added or removed
            since the previous spatial query, this method rebuilds the KD-Tree
            before performing the nearest-neighbor lookup.

        Args:
            position: Physical position [x, y]

        Returns:
            Cell: The node closest to the position

        Raises:
            ValueError: If network is not spatial
        """
        # build the kd-tree once if the _kdtree_dirty flag is true

        if self._kdtree_dirty:
            self._rebuild_kdtree()

        if getattr(self, "_kdtree", None) is None:
            raise ValueError("No nodes with positions found in network")

        _, index = self._kdtree.query(position)
        return self._kdtree_cells[index]

    def add_cell(self, cell: NetworkCell):
        """Add a cell to the space, and its node to the graph.

        Args:
            cell: the cell to add, made with the class that was passed to the network
                as cell_klass, for example ``NetworkCell("a", position=(0, 1))``. It
                gets the capacity and the random number generator of the network if
                it has none.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        Raises:
            TypeError: If the cell is of another class, or belongs to another space.
            ValueError: If the cell has no position, its node already has a cell,
                or its occupancy exceeds the capacity it would inherit.
            SpaceException: If the network has property layers.
        """
        base = self.cell_klass.__bases__[0]
        if type(cell) not in (base, self.cell_klass):
            raise TypeError(
                f"The cells of this space are of class {base.__name__}. Got a "
                f"{type(cell).__name__} of another class, or of another space."
            )
        if cell.coordinate in self._cells:
            raise ValueError(f"The network already has a cell for {cell.coordinate!r}.")
        if cell._position is None:
            raise ValueError(
                f"The cell for {cell.coordinate!r} has no position. A cell needs one "
                "to be drawn and to be found with find_nearest_cell, for example "
                f"{base.__name__}({cell.coordinate!r}, position=(0, 1))."
            )
        self._check_no_layers()
        if (
            cell.capacity is None
            and self.capacity is not None
            and len(cell._agents) > self.capacity
        ):
            raise ValueError(
                f"The cell for {cell.coordinate!r} has an occupancy of "
                f"{len(cell._agents)}, exceeding the network capacity of {self.capacity}."
            )

        cell.__class__ = self.cell_klass
        if cell.capacity is None:
            cell.capacity = self.capacity
        if cell.random is None:
            cell.random = self.random
        self._register_cell(cell)
        self.G.add_node(cell.coordinate)
        self._kdtree_cells.append(cell)
        self._kdtree_dirty = True

    def remove_cell(self, cell: NetworkCell):
        """Remove a cell from the space, and its node from the graph.

        On a directed graph, cells are connected to their successors only, so the
        cell is also disconnected from every predecessor that points to it. The cell
        loses its connections, and can be added again to this or another network.

        Note:
            Discrete spaces rely on caching neighborhood relations for speedups. Adding or removing cells and
            connections at runtime is possible. However, only the caches of cells directly affected will be cleared. So
            if you rely on getting neighborhoods of cells with a radius higher than 1, these might not be cleared
            correctly if you are adding or removing cells and connections at runtime.

        Raises:
            CellMissingException: If the cell does not belong to this network.
            CellNotEmptyException: If the cell contains one or more agents.
            SpaceException: If the network has property layers.
        """
        node = cell.coordinate
        if self._cells.get(node) is not cell:
            raise CellMissingException(node)
        if not cell.is_empty:
            raise CellNotEmptyException(node, len(cell.agents))
        self._check_no_layers()

        # the cells that are connected to this one
        if self.G.is_directed():
            others = [self._cells[other] for other in self.G.predecessors(node)]
        else:
            others = list(cell.connections.values())
        for other in others:
            if other is not cell:
                other.disconnect(cell)
        cell.connections.clear()
        cell._clear_cache()

        del self._cells[node]
        self.__dict__.pop("all_cells", None)
        self.G.remove_node(node)
        self._kdtree_cells.remove(cell)
        self._kdtree_dirty = True

        # A layer made later has no value for this cell, so the others move up
        for i, other in enumerate(self._cells.values()):
            other.layer_index = i
        del cell.layer_index
        cell.__class__ = self.cell_klass.__bases__[0]

    def _check_no_layers(self) -> None:
        """Raise if adding or removing a cell would need layers of another size."""
        if self.property_layers:
            raise SpaceException(
                "Cells can't be added or removed while the network has property "
                f"layers, and it has {sorted(self.property_layers)}. See "
                "https://github.com/mesa/mesa/issues/4319."
            )

    def add_connection(self, cell1: NetworkCell, cell2: NetworkCell):
        """Add a connection between the two cells.

        On a directed graph, only cell1 is connected to cell2, matching the
        single edge added to the graph.

        Raises:
            ValueError: If one of the cells is not in this network.
        """
        if self.G.is_directed():
            self._check_in_space(cell1, cell2)
            cell1.connect(cell2)
        else:
            super().add_connection(cell1, cell2)
        self.G.add_edge(cell1.coordinate, cell2.coordinate)

    def remove_connection(self, cell1: NetworkCell, cell2: NetworkCell):
        """Remove a connection between the two cells.

        On a directed graph, only the connection from cell1 to cell2 is removed.
        """
        if self.G.is_directed():
            cell1.disconnect(cell2)
        else:
            super().remove_connection(cell1, cell2)
        self.G.remove_edge(cell1.coordinate, cell2.coordinate)
