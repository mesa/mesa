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

import warnings
from collections.abc import Callable, Hashable, Iterator, Mapping
from random import Random
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from mesa.discrete_space.cell import Cell
from mesa.discrete_space.discrete_space import DiscreteSpace
from mesa.exceptions import CellMissingException, SpaceException


class NetworkCell(Cell):
    """A cell in a network.

    Subclass this for a cell class of your own, and pass it to the network as
    ``cell_klass``.

    Attributes:
        node_id (Hashable): the node of the graph that this cell stands for

    """

    __slots__ = ["node_id"]

    def __init__(
        self,
        node_id: Hashable,
        position: np.ndarray | None = None,
        capacity: int | None = None,
        random: Random | None = None,
    ) -> None:
        """Initialise the cell. The network gives it its coordinate.

        Args:
            node_id: the node of the graph that this cell stands for
            position: physical coordinates of the cell
            capacity: the capacity of the cell. If None, the capacity is infinite
            random: the random number generator to use
        """
        super().__init__(position=position, capacity=capacity, random=random)
        self.node_id = node_id

    def __repr__(self):  # noqa: D105
        return f"NetworkCell({self.node_id!r}, {self.agents})"


class _CellsByNodeId(Mapping):
    """Read-only lookup of the cells of a network by node id."""

    __slots__ = ["_cells"]

    def __init__(self, cells: dict[Hashable, NetworkCell]):
        self._cells = cells

    def __getitem__(self, node_id: Hashable) -> NetworkCell:
        try:
            return self._cells[node_id]
        except KeyError as e:
            raise CellMissingException(node_id=node_id) from e

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._cells)

    def __len__(self) -> int:
        return len(self._cells)

    def __repr__(self):
        return f"{type(self).__name__}({self._cells})"


class Network(DiscreteSpace[NetworkCell]):
    """A networked discrete space.

    The coordinate of a cell is an integer, in the order of the nodes in the graph,
    so ``network[0]`` is the cell of the first node. Use ``by_node_id`` to look up
    the cell of a node.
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
        self._cells_by_node_id: dict[Hashable, NetworkCell] = {}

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
                node_id=node_id,
                capacity=self.capacity,
                random=self.random,
                position=pos,
            )
            self._register_cell(cell)
            self._cells_by_node_id[node_id] = cell

            self._kdtree_cells.append(cell)
            positions_for_tree.append(pos)

        if positions_for_tree:
            self._kdtree = KDTree(np.array(positions_for_tree))
        else:
            self._kdtree = None

        self._connect_cells()

    @property
    def by_node_id(self) -> Mapping[Hashable, NetworkCell]:
        """The cells by node id, as a read-only mapping."""
        return _CellsByNodeId(self._cells_by_node_id)

    def __getitem__(self, key: int) -> NetworkCell:  # noqa: D105
        try:
            cell = super().__getitem__(key)
        except CellMissingException as e:
            if key in self._cells_by_node_id:
                e.add_note(
                    f"{key!r} is a node of the graph. Use by_node_id[{key!r}] to "
                    "get its cell."
                )
            raise
        # TODO: remove in Mesa 4.1. Before Mesa 4, this looked up a cell by its node.
        # With integer nodes that aren't 0 to n - 1 in order, the same code now
        # returns another cell, and nothing else tells the user.
        if cell.node_id != key and key in self._cells_by_node_id:
            # Without the numbers, because Python shows a repeated warning only once
            # if its text is the same
            warnings.warn(
                "A network looks up a cell by its coordinate since Mesa 4, and here "
                "that isn't the cell of the node with the same number. Use "
                "by_node_id if you want the cell of a node.",
                UserWarning,
                stacklevel=2,
            )
        return cell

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
        for node_id in self.G.neighbors(cell.node_id):
            cell.connect(self._cells_by_node_id[node_id])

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

        The network gives the cell its coordinate, which is the next integer.

        Args:
            cell: the cell to add. Make it with the class that was passed to the
                network as cell_klass, for example ``NetworkCell("a", position=(0, 1))``.

        Raises:
            TypeError: If the cell is of another class, or belongs to another space.
            ValueError: If the cell, or another cell with its node id, is already in
                the network.
            SpaceException: If the network has property layers.
        """
        super().add_cell(cell)
        self._cells_by_node_id[cell.node_id] = cell
        self.G.add_node(cell.node_id)

        if cell._position is not None:
            self._kdtree_cells.append(cell)
            self._kdtree_dirty = True

    def _check_new_cell(self, cell: NetworkCell) -> None:
        super()._check_new_cell(cell)
        if cell.node_id in self._cells_by_node_id:
            raise ValueError(f"The network already has a cell for {cell.node_id!r}.")

    def remove_cell(self, cell: NetworkCell):
        """Remove a cell from the space.

        On a directed graph, cells are connected to their successors only, so the
        cell is also disconnected from every predecessor that points to it.

        Raises:
            CellMissingException: If the cell does not belong to this network.
            CellNotEmptyException: If the cell contains one or more agents.
            SpaceException: If the network has property layers.
        """
        self._validate_cell_removal(cell)
        if self.G.is_directed():
            self._remove_cell_directed(cell)
        else:
            super().remove_cell(cell)
        del self._cells_by_node_id[cell.node_id]
        self.G.remove_node(cell.node_id)

        if cell._position is not None and cell in self._kdtree_cells:
            self._kdtree_cells.remove(cell)
            self._kdtree_dirty = True

    def _remove_cell_directed(self, cell: NetworkCell):
        """Remove a cell whose connections follow the edges of a directed graph."""
        node = cell.node_id
        self._cells.pop(cell.coordinate)
        self.__dict__.pop("all_cells", None)

        for predecessor in list(self.G.predecessors(node)):
            if predecessor != node:
                self._cells_by_node_id[predecessor].disconnect(cell)
        self._release_cell(cell)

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
        self.G.add_edge(cell1.node_id, cell2.node_id)

    def remove_connection(self, cell1: NetworkCell, cell2: NetworkCell):
        """Remove a connection between the two cells.

        On a directed graph, only the connection from cell1 to cell2 is removed.
        """
        if self.G.is_directed():
            cell1.disconnect(cell2)
        else:
            super().remove_connection(cell1, cell2)
        self.G.remove_edge(cell1.node_id, cell2.node_id)
