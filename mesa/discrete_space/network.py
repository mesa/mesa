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
from itertools import islice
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

    def connect(self, other: Cell) -> None:
        """Raise, because a cell can't add the edge to the graph of its network."""
        raise TypeError(
            "Use add_connection of the network to connect its cells. It also adds the "
            "edge to the graph."
        )

    def disconnect(self, other: Cell) -> None:
        """Raise, because a cell can't remove the edge from the graph of its network."""
        raise TypeError(
            "Use remove_connection of the network to disconnect its cells. It also "
            "removes the edge from the graph."
        )


class Network(DiscreteSpace[NetworkCell]):
    """A networked discrete space.

    The coordinate of a cell is its node in the graph, so ``network["home"]`` is the
    cell of the node ``"home"``. The values of a property layer are in the order of
    the cells, and ``cell.layer_index`` says where those of a cell are.

    The network makes its own copy of the graph. ``G`` is a view of that copy, which
    can be read and passed to NetworkX, but not changed. Use :meth:`add_cell`,
    :meth:`remove_cell`, :meth:`add_connection` and :meth:`remove_connection`, which
    change the graph and the cells together. The attributes of nodes and edges can
    be changed through ``G``.

    Note:
        A network can change while a model runs, but it isn't made for changing all
        the time. Changing a connection or removing a cell clears all neighborhoods
        with a radius larger than 1, because it can change which cells are within
        reach of each other. Looking them up again is usually the largest cost, and
        it grows with the size of the network. Adding or removing a cell also copies
        every property layer, and ``all_cells`` and the index of
        ``find_nearest_cell`` are built again when they are next used. If cells come
        and go in every step, consider keeping them in the network and using a
        property layer to mark which of them take part.

    See :class:`~mesa.discrete_space.discrete_space.DiscreteSpace` for the attributes that all
    discrete spaces share.
    """

    _cell_base = NetworkCell

    def __init__(
        self,
        G: Any,  # noqa: N803
        *,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[NetworkCell] = NetworkCell,
        layout: Mapping | Callable | None = None,
    ) -> None:
        """A Networked grid.

        Args:
            G: a NetworkX ``Graph`` or ``DiGraph``, without self-loops. The network
                copies it, so changing it later doesn't change the network.
            capacity (int) : the capacity of the cell
            random (Random): a random number generator
            cell_klass (type[NetworkCell]): The class to use for the cells, NetworkCell
                or a subclass of it
            layout: A dictionary mapping node IDs to physical positions (x, y),
                or a callable that generates them (e.g. nx.spring_layout).
                It defaults to nx.circular_layout
                This ensures all nodes possess physical (x, y) positions for visualization and
                spatial queries without introducing performance bottlenecks on large graphs

        Raises:
            ValueError: If the graph is a multigraph or has self-loops.
        """
        self._check_graph(G)
        if layout is None:
            import networkx as nx  # noqa: PLC0415

            layout = nx.circular_layout

        super().__init__(capacity=capacity, random=random, cell_klass=cell_klass)
        # The graph of the user until the cells are connected, see below
        self._graph = G

        # Resolve positions from the layout argument
        node_positions = {}
        if callable(layout):
            node_positions = layout(G)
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
        for node_id in G.nodes:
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
        # Copied last, because a copy can have the neighbors in another order. That
        # would change the results of a model with the same seed.
        self._graph = G.copy()
        self._graph_view = self._graph.copy(as_view=True)

    @property
    def G(self) -> Any:
        """The graph of the network, as a NetworkX graph that can't be changed.

        It follows the changes that are made with the methods of the network.
        """
        return self._graph_view

    @staticmethod
    def _check_graph(graph: Any) -> None:
        """Raise if a network can't represent the graph, and say how to solve it."""
        if graph.is_multigraph():
            simple = "DiGraph" if graph.is_directed() else "Graph"
            raise ValueError(
                "A Network has at most one connection from one cell to another, so it "
                f"can't use a multigraph. Pass networkx.{simple}(G) instead, which "
                "makes one edge of parallel edges, with a mix of their attributes."
            )
        loops = [node for node, neighbors in graph.adjacency() if node in neighbors]
        if loops:
            raise ValueError(
                "A cell can't be connected to itself, but the graph has self-loops on "
                f"{len(loops)} of its nodes, such as {loops[0]!r}. Remove them first "
                "with G.remove_edges_from(list(networkx.selfloop_edges(G)))."
            )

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
        for node_id in self._graph.neighbors(cell.coordinate):
            cell._connect_one_way(self._cells[node_id])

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

    def add_cell(self, cell: NetworkCell, **attributes: Any) -> None:
        """Add a cell to the space, and its node to the graph.

        In each property layer, the cell gets the default value of that layer.

        Args:
            cell: the cell to add, made with the class that was passed to the network
                as cell_klass, for example ``NetworkCell("a", position=(0, 1))``. It
                gets the capacity and the random number generator of the network if
                it has none.
            **attributes: attributes for the node in the graph

        Note:
            This replaces the array of every property layer, see
            :meth:`create_property_layer`. Adding an isolated cell does not clear
            cached neighborhoods of existing cells in the space.

        Raises:
            TypeError: If the cell is of another class, or belongs to another space.
            ValueError: If the cell has no position, or if the network already has a
                cell for its node.
            SpaceException: If a property layer has no default value.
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
        layers = self._layers_with_new_cell()
        self._graph.add_node(cell.coordinate, **attributes)

        # The new class doesn't know that this cell has cached neighborhoods
        cell._clear_cache()
        cell.__class__ = self.cell_klass
        if cell.capacity is None:
            cell.capacity = self.capacity
        if cell.random is None:
            cell.random = self.random
        self._register_cell(cell)
        self._replace_layers(layers)
        self._kdtree_cells.append(cell)
        self._kdtree_dirty = True

    def remove_cell(self, cell: NetworkCell):
        """Remove a cell from the space, and its node from the graph.

        On a directed graph, cells are connected to their successors only, so the
        cell is also disconnected from every predecessor that points to it. The cell
        loses its connections and its values in the property layers, and can be added
        again to this or another network.

        Note:
            The cells after this one move up in the property layers, so their
            ``layer_index`` changes. This takes longer the more cells there are.

            This replaces the array of every property layer, see
            :meth:`create_property_layer`. It also clears the direct (radius=1)
            cached neighborhoods of the affected cells and any cached multi-hop
            (radius > 1) neighborhoods in the space.

        Raises:
            CellMissingException: If the cell does not belong to this network.
            CellNotEmptyException: If the cell contains one or more agents.
        """
        node = cell.coordinate
        if self._cells.get(node) is not cell:
            raise CellMissingException(node)
        if not cell.is_empty:
            raise CellNotEmptyException(node, len(cell.agents))

        # the cells that are connected to this one
        if self._graph.is_directed():
            others = [self._cells[other] for other in self._graph.predecessors(node)]
        else:
            others = list(cell.connections.values())
        self._graph.remove_node(node)
        for other in others:
            other._disconnect_one_way(cell)
        cell.connections.clear()
        cell._clear_cache()

        del self._cells[node]
        self.__dict__.pop("all_cells", None)
        self._kdtree_cells.remove(cell)
        self._kdtree_dirty = True

        # The others move up, which keeps the layers in the order of the cells
        index = cell.layer_index
        for other in islice(self._cells.values(), index, None):
            other.layer_index -= 1
        del cell.layer_index
        cell.__class__ = self.cell_klass.__bases__[0]
        self._replace_layers(
            {
                name: np.delete(array, index)
                for name, array in self.property_layers.items()
            }
        )

    def add_connection(
        self, cell1: NetworkCell, cell2: NetworkCell, **attributes: Any
    ) -> None:
        """Add a connection between the two cells.

        On a directed graph, only cell1 is connected to cell2, matching the
        single edge added to the graph.

        Args:
            cell1: the first cell
            cell2: the second cell
            **attributes: attributes for the edge in the graph, such as ``weight``. If
                the cells are already connected, these are added to the ones it has.

        Raises:
            ValueError: If one of the cells is not in this network, or if they are the
                same cell.
        """
        self._check_can_connect(cell1, cell2)
        self._graph.add_edge(cell1.coordinate, cell2.coordinate, **attributes)
        if self._graph.is_directed():
            cell1._connect_one_way(cell2)
        else:
            Cell.connect(cell1, cell2)

    def remove_connection(self, cell1: NetworkCell, cell2: NetworkCell) -> None:
        """Remove a connection between the two cells.

        On a directed graph, only the connection from cell1 to cell2 is removed.

        Raises:
            ValueError: If one of the cells is not in this network.
            ConnectionMissingException: If the cells are not connected.
        """
        self._check_in_space(cell1, cell2)
        if self._graph.is_directed():
            cell1._disconnect_one_way(cell2)
        else:
            Cell.disconnect(cell1, cell2)
        self._graph.remove_edge(cell1.coordinate, cell2.coordinate)
