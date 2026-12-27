"""Test cell spaces."""

import copy
import gc
import itertools
import math
import pickle
import random
import random as stdlib_random
import sys
import weakref
from types import MappingProxyType

import networkx as nx
import numpy as np
import pytest

from mesa import Model
from mesa.discrete_space import (
    Cell,
    CellAgent,
    CellCollection,
    FixedAgent,
    Grid2DMovingAgent,
    GridCell,
    HexGrid,
    HexGridMovingAgent,
    Network,
    NetworkCell,
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
    VoronoiCell,
    VoronoiGrid,
)
from mesa.discrete_space.cell_agent import BasicMovement, HasCell
from mesa.discrete_space.voronoi import round_float
from mesa.exceptions import (
    AgentMissingException,
    CellFullException,
    CellMissingException,
    CellNotEmptyException,
    ConnectionMissingException,
    SpaceException,
)


def test_orthogonal_grid_neumann():
    """Test orthogonal grid with von Neumann neighborhood."""
    width = 10
    height = 10
    grid = OrthogonalVonNeumannGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )

    with pytest.raises(AttributeError):
        cell = grid.cell_klass(1)
        cell.a = 5  # because of __slots__ this should not be possible

    assert len(grid._cells) == width * height

    # von neumann neighborhood, torus false, top left corner
    assert len(grid._cells[(0, 0)].connections.values()) == 2
    for connection in grid._cells[(0, 0)].connections.values():
        assert connection.coordinate in {(0, 1), (1, 0)}

    # von neumann neighborhood, torus false, top right corner
    for connection in grid._cells[(0, width - 1)].connections.values():
        assert connection.coordinate in {(0, width - 2), (1, width - 1)}

    # von neumann neighborhood, torus false, bottom left corner
    for connection in grid._cells[(height - 1, 0)].connections.values():
        assert connection.coordinate in {(height - 1, 1), (height - 2, 0)}

    # von neumann neighborhood, torus false, bottom right corner
    for connection in grid._cells[(height - 1, width - 1)].connections.values():
        assert connection.coordinate in {
            (height - 1, width - 2),
            (height - 2, width - 1),
        }

    # von neumann neighborhood middle of grid
    assert len(grid._cells[(5, 5)].connections.values()) == 4
    for connection in grid._cells[(5, 5)].connections.values():
        assert connection.coordinate in {(4, 5), (5, 4), (5, 6), (6, 5)}

    # von neumann neighborhood, torus True, top corner
    grid = OrthogonalVonNeumannGrid(
        (width, height), torus=True, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0)].connections.values()) == 4
    for connection in grid._cells[(0, 0)].connections.values():
        assert connection.coordinate in {(0, 1), (1, 0), (0, 9), (9, 0)}

    # von neumann neighborhood, torus True, top right corner
    for connection in grid._cells[(0, width - 1)].connections.values():
        assert connection.coordinate in {(0, 8), (0, 0), (1, 9), (9, 9)}

    # von neumann neighborhood, torus True, bottom left corner
    for connection in grid._cells[(9, 0)].connections.values():
        assert connection.coordinate in {(9, 1), (9, 9), (0, 0), (8, 0)}

    # von neumann neighborhood, torus True, bottom right corner
    for connection in grid._cells[(9, 9)].connections.values():
        assert connection.coordinate in {(9, 0), (9, 8), (8, 9), (0, 9)}


def test_orthogonal_grid_neumann_3d():
    """Test 3D orthogonal grid with von Neumann neighborhood."""
    width = 10
    height = 10
    depth = 10
    grid = OrthogonalVonNeumannGrid(
        (width, height, depth), torus=False, capacity=None, random=random.Random(42)
    )

    assert len(grid._cells) == width * height * depth

    # von neumann neighborhood, torus false, top left corner
    assert len(grid._cells[(0, 0, 0)].connections.values()) == 3
    for connection in grid._cells[(0, 0, 0)].connections.values():
        assert connection.coordinate in {(0, 0, 1), (0, 1, 0), (1, 0, 0)}

    # von neumann neighborhood, torus false, top right corner
    for connection in grid._cells[(0, width - 1, 0)].connections.values():
        assert connection.coordinate in {
            (0, width - 1, 1),
            (0, width - 2, 0),
            (1, width - 1, 0),
        }

    # von neumann neighborhood, torus false, bottom left corner
    for connection in grid._cells[(height - 1, 0, 0)].connections.values():
        assert connection.coordinate in {
            (height - 1, 0, 1),
            (height - 1, 1, 0),
            (height - 2, 0, 0),
        }

    # von neumann neighborhood, torus false, bottom right corner
    for connection in grid._cells[(height - 1, width - 1, 0)].connections.values():
        assert connection.coordinate in {
            (height - 1, width - 1, 1),
            (height - 1, width - 2, 0),
            (height - 2, width - 1, 0),
        }

    # von neumann neighborhood middle of grid
    assert len(grid._cells[(5, 5, 5)].connections.values()) == 6
    for connection in grid._cells[(5, 5, 5)].connections.values():
        assert connection.coordinate in {
            (4, 5, 5),
            (5, 4, 5),
            (5, 5, 4),
            (5, 5, 6),
            (5, 6, 5),
            (6, 5, 5),
        }

    # von neumann neighborhood, torus True, top corner
    grid = OrthogonalVonNeumannGrid(
        (width, height, depth), torus=True, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0, 0)].connections.values()) == 6
    for connection in grid._cells[(0, 0, 0)].connections.values():
        assert connection.coordinate in {
            (0, 0, 1),
            (0, 1, 0),
            (1, 0, 0),
            (0, 0, 9),
            (0, 9, 0),
            (9, 0, 0),
        }


def test_orthogonal_grid_moore():
    """Test orthogonal grid with Moore neighborhood."""
    width = 10
    height = 10

    # Moore neighborhood, torus false, top corner
    grid = OrthogonalMooreGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0)].connections.values()) == 3
    for connection in grid._cells[(0, 0)].connections.values():
        assert connection.coordinate in {(0, 1), (1, 0), (1, 1)}

    # Moore neighborhood middle of grid
    assert len(grid._cells[(5, 5)].connections.values()) == 8
    for connection in grid._cells[(5, 5)].connections.values():
        # fmt: off
        assert connection.coordinate in {(4, 4), (4, 5), (4, 6),
                                         (5, 4), (5, 6),
                                         (6, 4), (6, 5), (6, 6)}
        # fmt: on

    # Moore neighborhood, torus True, top corner
    grid = OrthogonalMooreGrid(
        [10, 10], torus=True, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0)].connections.values()) == 8
    for connection in grid._cells[(0, 0)].connections.values():
        # fmt: off
        assert connection.coordinate in {(9, 9), (9, 0), (9, 1),
                                         (0, 9), (0, 1),
                                         (1, 9), (1, 0), (1, 1)}
        # fmt: on


def test_orthogonal_grid_moore_3d():
    """Test 3D orthogonal grid with Moore neighborhood."""
    width = 10
    height = 10
    depth = 10

    # Moore neighborhood, torus false, top corner
    grid = OrthogonalMooreGrid(
        (width, height, depth), torus=False, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0, 0)].connections.values()) == 7
    for connection in grid._cells[(0, 0, 0)].connections.values():
        assert connection.coordinate in {
            (0, 0, 1),
            (0, 1, 0),
            (0, 1, 1),
            (1, 0, 0),
            (1, 0, 1),
            (1, 1, 0),
            (1, 1, 1),
        }

    # Moore neighborhood middle of grid
    assert len(grid._cells[(5, 5, 5)].connections.values()) == 26
    for connection in grid._cells[(5, 5, 5)].connections.values():
        # fmt: off
        assert connection.coordinate in {(4, 4, 4), (4, 4, 5), (4, 4, 6), (4, 5, 4), (4, 5, 5), (4, 5, 6), (4, 6, 4),
                                         (4, 6, 5), (4, 6, 6),
                                         (5, 4, 4), (5, 4, 5), (5, 4, 6), (5, 5, 4), (5, 5, 6), (5, 6, 4), (5, 6, 5),
                                         (5, 6, 6),
                                         (6, 4, 4), (6, 4, 5), (6, 4, 6), (6, 5, 4), (6, 5, 5), (6, 5, 6), (6, 6, 4),
                                         (6, 6, 5), (6, 6, 6)}
        # fmt: on

    # Moore neighborhood, torus True, top corner
    grid = OrthogonalMooreGrid(
        (width, height, depth), torus=True, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0, 0, 0)].connections.values()) == 26
    for connection in grid._cells[(0, 0, 0)].connections.values():
        # fmt: off
        assert connection.coordinate in {(9, 9, 9), (9, 9, 0), (9, 9, 1), (9, 0, 9), (9, 0, 0), (9, 0, 1), (9, 1, 9),
                                         (9, 1, 0), (9, 1, 1),
                                         (0, 9, 9), (0, 9, 0), (0, 9, 1), (0, 0, 9), (0, 0, 1), (0, 1, 9), (0, 1, 0),
                                         (0, 1, 1),
                                         (1, 9, 9), (1, 9, 0), (1, 9, 1), (1, 0, 9), (1, 0, 0), (1, 0, 1), (1, 1, 9),
                                         (1, 1, 0), (1, 1, 1)}
        # fmt: on


def test_orthogonal_grid_moore_4d():
    """Test 4D orthogonal grid with Moore neighborhood."""
    width = 10
    height = 10
    depth = 10
    time = 10

    # Moore neighborhood, torus false, top corner
    grid = OrthogonalMooreGrid(
        (width, height, depth, time),
        torus=False,
        capacity=None,
        random=random.Random(42),
    )
    assert len(grid._cells[(0, 0, 0, 0)].connections.values()) == 15
    for connection in grid._cells[(0, 0, 0, 0)].connections.values():
        assert connection.coordinate in {
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 0, 1, 1),
            (0, 1, 0, 0),
            (0, 1, 0, 1),
            (0, 1, 1, 0),
            (0, 1, 1, 1),
            (1, 0, 0, 0),
            (1, 0, 0, 1),
            (1, 0, 1, 0),
            (1, 0, 1, 1),
            (1, 1, 0, 0),
            (1, 1, 0, 1),
            (1, 1, 1, 0),
            (1, 1, 1, 1),
        }

    # Moore neighborhood middle of grid
    assert len(grid._cells[(5, 5, 5, 5)].connections.values()) == 80
    for connection in grid._cells[(5, 5, 5, 5)].connections.values():
        # fmt: off
        assert connection.coordinate in {(4, 4, 4, 4), (4, 4, 4, 5), (4, 4, 4, 6), (4, 4, 5, 4), (4, 4, 5, 5),
                                         (4, 4, 5, 6), (4, 4, 6, 4), (4, 4, 6, 5), (4, 4, 6, 6),
                                         (4, 5, 4, 4), (4, 5, 4, 5), (4, 5, 4, 6), (4, 5, 5, 4), (4, 5, 5, 5),
                                         (4, 5, 5, 6), (4, 5, 6, 4), (4, 5, 6, 5), (4, 5, 6, 6),
                                         (4, 6, 4, 4), (4, 6, 4, 5), (4, 6, 4, 6), (4, 6, 5, 4), (4, 6, 5, 5),
                                         (4, 6, 5, 6), (4, 6, 6, 4), (4, 6, 6, 5), (4, 6, 6, 6),
                                         (5, 4, 4, 4), (5, 4, 4, 5), (5, 4, 4, 6), (5, 4, 5, 4), (5, 4, 5, 5),
                                         (5, 4, 5, 6), (5, 4, 6, 4), (5, 4, 6, 5), (5, 4, 6, 6),
                                         (5, 5, 4, 4), (5, 5, 4, 5), (5, 5, 4, 6), (5, 5, 5, 4), (5, 5, 5, 6),
                                         (5, 5, 6, 4), (5, 5, 6, 5), (5, 5, 6, 6),
                                         (5, 6, 4, 4), (5, 6, 4, 5), (5, 6, 4, 6), (5, 6, 5, 4), (5, 6, 5, 5),
                                         (5, 6, 5, 6), (5, 6, 6, 4), (5, 6, 6, 5), (5, 6, 6, 6),
                                         (6, 4, 4, 4), (6, 4, 4, 5), (6, 4, 4, 6), (6, 4, 5, 4), (6, 4, 5, 5),
                                         (6, 4, 5, 6), (6, 4, 6, 4), (6, 4, 6, 5), (6, 4, 6, 6),
                                         (6, 5, 4, 4), (6, 5, 4, 5), (6, 5, 4, 6), (6, 5, 5, 4), (6, 5, 5, 5),
                                         (6, 5, 5, 6), (6, 5, 6, 4), (6, 5, 6, 5), (6, 5, 6, 6),
                                         (6, 6, 4, 4), (6, 6, 4, 5), (6, 6, 4, 6), (6, 6, 5, 4), (6, 6, 5, 5),
                                         (6, 6, 5, 6), (6, 6, 6, 4), (6, 6, 6, 5), (6, 6, 6, 6)}
        # fmt: on


def test_orthogonal_grid_moore_1d():
    """Test 1D orthogonal grid with Moore neighborhood."""
    width = 10

    # Moore neighborhood, torus false, left edge
    grid = OrthogonalMooreGrid(
        (width,), torus=False, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0,)].connections.values()) == 1
    for connection in grid._cells[(0,)].connections.values():
        assert connection.coordinate in {(1,)}

    # Moore neighborhood middle of grid
    assert len(grid._cells[(5,)].connections.values()) == 2
    for connection in grid._cells[(5,)].connections.values():
        assert connection.coordinate in {(4,), (6,)}

    # Moore neighborhood, torus True, left edge
    grid = OrthogonalMooreGrid(
        (width,), torus=True, capacity=None, random=random.Random(42)
    )
    assert len(grid._cells[(0,)].connections.values()) == 2
    for connection in grid._cells[(0,)].connections.values():
        assert connection.coordinate in {(1,), (9,)}


def test_dynamic_modifications_to_space():
    """Test dynamic modifications to DiscreteSpace."""
    grid = OrthogonalMooreGrid(
        (5, 5), torus=False, capacity=1, random=random.Random(42)
    )

    cells = grid._cells

    # test remove_connection
    cell1 = cells[(2, 0)]
    cell2 = cells[(3, 0)]
    grid.remove_connection(cell1, cell2)

    assert cell2 not in cell1.neighborhood
    assert cell1 not in cell2.neighborhood

    # test add connection
    grid.add_connection(cell1, cell2)
    assert cell1 in cell2.neighborhood
    assert cell2 in cell1.neighborhood


def test_neighborhood_cache_invalidated_on_topology_change():
    """connect() and disconnect() must invalidate the cached neighborhood.

    A topology change must clear cached neighborhood results or callers keep
    seeing the old neighbourhood. See #3379.
    """
    c1 = Cell((1,), capacity=None, random=random.Random())
    c2 = Cell((2,), capacity=None, random=random.Random())
    c3 = Cell((3,), capacity=None, random=random.Random())

    c1.connect(c2)
    assert set(c1.get_neighborhood().cells) == {c2}  # warms the cache

    c1.connect(c3)
    assert set(c1.get_neighborhood().cells) == {c2, c3}

    c1.disconnect(c2)
    assert set(c1.get_neighborhood().cells) == {c3}


def test_neighborhood_cache_invalidated_for_larger_radius():
    """A connect() one hop away must invalidate a radius > 1 neighborhood.

    `cells[1].connect(cells[2])` changes a cell that `cells[0]` only reaches at
    radius 2, so `cells[0]`'s warmed entry has to be invalidated even though
    `cells[0]` itself was not touched. See #3379.
    """
    cells = [Cell((i,), capacity=None, random=random.Random()) for i in range(3)]
    cells[0].connect(cells[1])

    assert set(cells[0].get_neighborhood(radius=2).cells) == {cells[1]}  # warms

    cells[1].connect(cells[2])

    assert set(cells[0].get_neighborhood(radius=2).cells) == {cells[1], cells[2]}


def test_cell_neighborhood():
    """Test neighborhood method of cell in different GridSpaces."""
    # orthogonal grid

    ## von Neumann
    width = 10
    height = 10
    grid = OrthogonalVonNeumannGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )
    for radius, n in zip(range(1, 4), [2, 5, 9]):
        if radius == 1:
            neighborhood = grid._cells[(0, 0)].neighborhood
        else:
            neighborhood = grid._cells[(0, 0)].get_neighborhood(radius=radius)
        assert len(neighborhood) == n

    ## Moore
    width = 10
    height = 10
    grid = OrthogonalMooreGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )
    for radius, n in zip(range(1, 4), [3, 8, 15]):
        if radius == 1:
            neighborhood = grid._cells[(0, 0)].neighborhood
        else:
            neighborhood = grid._cells[(0, 0)].get_neighborhood(radius=radius)
        assert len(neighborhood) == n

    with pytest.raises(ValueError):
        grid._cells[(0, 0)].get_neighborhood(radius=0)

    # hexgrid
    width = 10
    height = 10
    grid = HexGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )
    for radius, n in zip(range(1, 4), [3, 7, 13]):
        if radius == 1:
            neighborhood = grid._cells[(0, 0)].neighborhood
        else:
            neighborhood = grid._cells[(0, 0)].get_neighborhood(radius=radius)
        assert len(neighborhood) == n

    width = 10
    height = 10
    grid = HexGrid(
        (width, height), torus=False, capacity=None, random=random.Random(42)
    )
    for radius, n in zip(range(1, 4), [4, 10, 17]):
        if radius == 1:
            neighborhood = grid._cells[(1, 0)].neighborhood
        else:
            neighborhood = grid._cells[(1, 0)].get_neighborhood(radius=radius)
        assert len(neighborhood) == n

    # networkgrid


def test_hexgrid():
    """Test HexGrid."""
    width = 10
    height = 10

    grid = HexGrid((width, height), torus=False, random=random.Random(42))
    assert len(grid._cells) == width * height

    # first row
    assert len(grid._cells[(0, 0)].connections.values()) == 3
    for connection in grid._cells[(0, 0)].connections.values():
        assert connection.coordinate in {(0, 1), (1, 0), (1, 1)}

    # second row
    assert len(grid._cells[(1, 0)].connections.values()) == 4
    for connection in grid._cells[(1, 0)].connections.values():
        # fmt: off
        assert connection.coordinate in {   (1, 1), (2, 1),
                                         (0, 0),    (2, 0),}
        # fmt: on

    # middle odd row
    assert len(grid._cells[(5, 5)].connections.values()) == 6
    for connection in grid._cells[(5, 5)].connections.values():
        # fmt: off
        assert connection.coordinate in {  (4, 4), (5, 4),
                                         (4, 5), (6, 5),
                                         (4, 6), (5, 6)}

        # fmt: on

    # middle even row
    assert len(grid._cells[(4, 4)].connections.values()) == 6
    for connection in grid._cells[(4, 4)].connections.values():
        # fmt: off
        assert connection.coordinate in {(4, 3), (5, 3),
                                         (3, 4), (5, 4),
                                         (4, 5), (5, 5)}

        # fmt: on

    grid = HexGrid((width, height), torus=True, random=random.Random(42))
    assert len(grid._cells) == width * height

    # first row
    assert len(grid._cells[(0, 0)].connections.values()) == 6
    for connection in grid._cells[(0, 0)].connections.values():
        # fmt: off
        assert connection.coordinate in {(0, 9), (1, 9),
                                         (9, 0), (1, 0),
                                         (0, 1), (1, 1)}

        # fmt: on


def test_networkgrid():
    """Test NetworkGrid."""
    n = 10
    m = 20
    rng = 42
    G = nx.gnm_random_graph(n, m, seed=rng)  # noqa: N806
    grid = Network(G, random=random.Random(42))

    assert len(grid._cells) == n

    for i, cell in grid._cells.items():
        for connection in cell.connections.values():
            assert connection.coordinate in G.neighbors(i)

    pickle.loads(pickle.dumps(grid))  # noqa: S301

    cell = NetworkCell(
        10, position=(1, 1), random=random.Random(42)
    )  # n = 10, so 10 + 1
    grid.add_cell(cell)
    grid.add_connection(cell, grid._cells[0])
    assert cell in grid._cells[0].neighborhood
    assert grid._cells[0] in cell.neighborhood

    grid.remove_connection(cell, grid._cells[0])
    assert cell not in grid._cells[0].neighborhood
    assert grid._cells[0] not in cell.neighborhood

    grid.remove_cell(cell)
    cell = NetworkCell(
        10, position=(1, 1), random=random.Random(42)
    )  # n = 10, so 10 + 1
    grid.add_cell(cell)
    grid.add_connection(cell, grid._cells[0])
    grid.remove_cell(cell)  # this also removes all connections
    assert cell not in grid._cells[0].neighborhood
    assert grid._cells[0] not in cell.neighborhood


def _connected_to(cell):
    return {c.coordinate for c in cell.connections.values()}


def test_network_directed_remove_cell():
    """Removing a cell from a directed Network removes it everywhere.

    Connections follow successors only, so remove_cell must also disconnect
    predecessors. See https://github.com/mesa/mesa/issues/4085.
    """
    # directed cycle: the removed cell's successor does not point back to it
    grid = Network(nx.DiGraph([(0, 1), (1, 2), (2, 0)]), random=random.Random(42))
    removed = grid._cells[1]
    grid.remove_cell(removed)

    assert 1 not in grid._cells
    assert 1 not in grid.G
    assert _connected_to(grid._cells[0]) == set()
    assert _connected_to(grid._cells[2]) == {0}
    assert removed.connections == {}

    # cell with only incoming edges: no dangling connection to the removed cell
    model = Model(rng=42)
    grid = Network(nx.DiGraph([(0, 1)]), random=model.random)
    grid.remove_cell(grid._cells[1])
    assert _connected_to(grid._cells[0]) == set()
    assert len(grid._cells[0].neighborhood) == 0

    # self-loop on a directed graph
    grid = Network(nx.DiGraph([(0, 0), (0, 1)]), random=random.Random(42))
    grid.remove_cell(grid._cells[0])
    assert list(grid._cells) == [1]
    assert list(grid.G.nodes) == [1]

    with pytest.raises(CellMissingException):
        grid.remove_cell(NetworkCell(5, random=random.Random(42)))


def test_network_directed_connections():
    """add_connection and remove_connection on a directed Network are one-way."""
    grid = Network(nx.DiGraph([(0, 1)]), random=random.Random(42))
    cell = NetworkCell(2, position=(1, 1), random=random.Random(42))
    grid.add_cell(cell)

    grid.add_connection(grid._cells[0], cell)
    assert list(grid.G.edges) == [(0, 1), (0, 2)]
    assert _connected_to(grid._cells[0]) == {1, 2}
    assert _connected_to(cell) == set()

    grid.remove_connection(grid._cells[0], cell)
    assert list(grid.G.edges) == [(0, 1)]
    assert _connected_to(grid._cells[0]) == {1}


def test_network_undirected_remove_cell_unchanged():
    """Undirected networks keep connecting and disconnecting both ways."""
    grid = Network(nx.Graph([(0, 1), (1, 2)]), random=random.Random(42))
    grid.remove_cell(grid._cells[1])
    assert _connected_to(grid._cells[0]) == set()
    assert _connected_to(grid._cells[2]) == set()
    assert list(grid.G.nodes) == [0, 2]


@pytest.mark.parametrize("kind", ["directed", "undirected"])
def test_remove_occupied_cell_is_rejected_without_mutation(kind):
    """Occupied cells stay registered, connected, and spatially indexed."""
    if kind == "directed":
        space = Network(
            nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
            layout={0: (0, 0), 1: (1, 0), 2: (2, 0)},
            random=random.Random(42),
        )
    else:
        space = Network(
            nx.Graph([(0, 1), (1, 2), (2, 0)]),
            layout={0: (0, 0), 1: (1, 0), 2: (2, 0)},
            random=random.Random(42),
        )

    model = Model(rng=42)
    cell = next(iter(space.all_cells))
    cell_agent = CellAgent(model)
    cell_agent.cell = cell
    fixed_agent = FixedAgent(model)
    fixed_agent.cell = cell

    # Snapshot observable topology and agent state before attempting removal.
    neighborhoods = {
        other: tuple(neighbor.coordinate for neighbor in other.neighborhood)
        for other in space.all_cells
    }
    graph = space.G.copy()
    connections = {other: dict(other.connections) for other in space.all_cells}
    cell_agents = list(cell.agents)

    with pytest.raises(CellNotEmptyException, match="contains 2 agents") as exc_info:
        space.remove_cell(cell)

    assert str(cell.coordinate) in str(exc_info.value)
    assert cell in space.all_cells
    assert {other: dict(other.connections) for other in space.all_cells} == connections
    assert {
        other: tuple(neighbor.coordinate for neighbor in other.neighborhood)
        for other in space.all_cells
    } == neighborhoods
    assert list(cell.agents) == cell_agents == [cell_agent, fixed_agent]
    assert cell_agent.cell is cell
    assert fixed_agent.cell is cell
    assert cell_agent in model.agents and fixed_agent in model.agents
    assert cell_agent in space.agents and fixed_agent in space.agents
    assert nx.utils.graphs_equal(space.G, graph)


def test_voronoigrid():
    """Test VoronoiGrid."""
    # Index 0: [0, 1]
    # Index 1: [1, 3]
    # Index 2: [1.1, 1]
    # Index 3: [1, 1]
    points = [[0, 1], [1, 3], [1.1, 1], [1, 1]]

    grid = VoronoiGrid(points, random=random.Random(42))

    assert len(grid._cells) == len(points)

    # Check cell neighborhood
    assert len(grid._cells[0].connections.values()) == 2
    for connection in grid._cells[0].connections.values():
        assert connection.coordinate in [1, 3]

    with pytest.raises(TypeError):
        VoronoiGrid(points, capacity="str", random=random.Random(42))

    with pytest.raises(ValueError):
        VoronoiGrid((1, 1), random=random.Random(42))

    with pytest.raises(ValueError):
        VoronoiGrid([[0, 1], [0, 1, 1]], random=random.Random(42))

    # Identical centroids used to raise IndexError, or never finish
    for duplicated in (
        [[0, 0], [10, 0], [0, 10], [10, 10], [5, 5], [5, 5]],
        [[0, 0], [10, 0], [0, 10], [0, 0]],
    ):
        with pytest.raises(ValueError, match="distinct"):
            VoronoiGrid(duplicated, random=random.Random(42))

    for empty in ([], ()):
        with pytest.raises(ValueError, match="Centroids"):
            VoronoiGrid(empty, random=random.Random(42))


@pytest.mark.parametrize(
    ("points", "edges"),
    [
        # [3, 8], [4, 6], [6, 7] and [4, 9] share a circle, raised StopIteration
        ([[4, 6], [6, 8], [6, 7], [3, 8], [4, 9]], 7),
        # [4, 8], [4, 7], [3, 9] and [2, 6] share a circle, raised KeyError
        ([[4, 8], [1, 7], [4, 7], [3, 9], [2, 6], [9, 3]], 10),
        # nearly on one line, the long edge along the hull was missing
        ([[95.9, 98.5], [7.0, 98.9], [62.7, 98.6]], 3),
    ],
)
def test_voronoigrid_full_triangulation(points, edges):
    """Every pair of centroids whose regions share an edge is connected."""
    # Bounds wide enough that every pair of neighbouring regions meets inside
    # them; the long hull edge in the last case only meets far from the points.
    grid = VoronoiGrid(
        points, random=random.Random(42), bounds=[[-1e6, 1e6], [-1e6, 1e6]]
    )

    # A full triangulation of n points, h of them on the hull, has 3n - 3 - h
    # edges. Which diagonal joins points on one circle can vary, so only the
    # count is checked.
    found = {
        frozenset((cell.coordinate, other.coordinate))
        for cell in grid.all_cells.cells
        for other in cell.connections.values()
    }
    assert len(found) == edges


def test_voronoigrid_regions_apart_are_not_connected():
    """Cells are connected only if their regions touch inside the bounds."""
    # Cells 0 and 1 are Delaunay neighbours, but cell 2 lies between them, so
    # their regions only meet below y = -24.75.
    points = [[0, 0], [10, 0], [5, 0.5], [5, 5]]

    grid = VoronoiGrid(points, random=random.Random(42))
    assert grid._cells[1] not in grid._cells[0].neighborhood
    assert grid._cells[0] not in grid._cells[1].neighborhood
    assert sorted(grid._cells[0].connections) == [2, 3]

    grid = VoronoiGrid(points, random=random.Random(42), bounds=[[0, 10], [-30, 5]])
    assert grid._cells[1] in grid._cells[0].neighborhood
    assert grid._cells[0] in grid._cells[1].neighborhood


def test_voronoigrid_far_from_origin():
    """VoronoiGrid accepts centroids far from the origin, e.g. UTM coordinates."""
    base = [[0, 1], [1, 3], [1.1, 1], [1, 1]]
    offset = (500_000.0, 4_100_000.0)
    far = [[x + offset[0], y + offset[1]] for x, y in base]

    grid = VoronoiGrid(far, random=random.Random(42))

    assert len(grid._cells) == len(far)

    # Same tessellation shape as the identical near-origin point set
    assert len(grid._cells[0].connections.values()) == 2
    for connection in grid._cells[0].connections.values():
        assert connection.coordinate in [1, 3]

    # Nearest-cell lookup works at these coordinates
    cell = grid.find_nearest_cell((500_000.1, 4_100_001.1))
    assert cell.coordinate == 0

    # Polygons are translated back to the original coordinate system
    vertices = np.concatenate([cell.polygon for cell in grid.all_cells])
    assert vertices.min(axis=0) == pytest.approx([offset[0], offset[1] + 1])
    assert vertices.max(axis=0) == pytest.approx([offset[0] + 1.1, offset[1] + 3])


def test_voronoigrid_bounds():
    """Polygons are clipped to bounds, by default the centroids' bounding box."""
    lattice = [[x, y] for x in range(3) for y in range(3)]

    grid = VoronoiGrid(lattice, random=random.Random(42))
    areas = [cell.area for cell in grid.all_cells]
    assert areas == pytest.approx([0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25])

    grid = VoronoiGrid(
        lattice, random=random.Random(42), bounds=[[-0.5, 2.5], [-0.5, 2.5]]
    )
    assert [cell.area for cell in grid.all_cells] == pytest.approx([1] * 9)

    with pytest.raises(ValueError, match="contain every centroid"):
        VoronoiGrid(lattice, random=random.Random(42), bounds=[[0, 1], [0, 2]])


def test_voronoigrid_copies_bounds():
    """Reusing the input buffer must leave the original grid fully covered."""
    bounds = np.array([[0, 2], [0, 2]], dtype=np.float64)
    grid = VoronoiGrid(
        [(0, 0), (2, 0), (0, 2)], random=random.Random(42), bounds=bounds
    )

    bounds[:, 1] = 4

    np.testing.assert_array_equal(grid.bounds, [[0, 2], [0, 2]])
    area = sum(cell.area for cell in grid.all_cells)
    assert area == pytest.approx(4)
    assert area / np.prod(np.ptp(grid.bounds, axis=1)) == pytest.approx(1)


def test_voronoigrid_cells_tile_bounds():
    """The polygons cover the bounds without gaps or overlaps."""
    rng = random.Random(3)
    points = [[rng.uniform(0, 100), rng.uniform(0, 100)] for _ in range(100)]
    grid = VoronoiGrid(points, random=random.Random(42), bounds=[[0, 100], [0, 100]])

    areas = [cell.area for cell in grid.all_cells]
    assert sum(areas) == pytest.approx(10_000)


@pytest.mark.parametrize(
    ("points", "connections"),
    [
        ([[0.5, 0.5]], [[]]),
        ([[0, 0], [1, 1]], [[1], [0]]),
        ([[0, 0], [2, 2], [1, 1], [3, 3]], [[2], [2, 3], [0, 1], [1]]),
    ],
)
def test_voronoigrid_centroids_on_one_line(points, connections):
    """With all centroids on one line, each cell borders the next one along it."""
    grid = VoronoiGrid(points, random=random.Random(42))
    assert [sorted(cell.connections) for cell in grid.all_cells] == connections


def test_voronoigrid_far_from_origin_matches_near_origin_connectivity():
    """Translating the centroids does not change the tessellation's edges."""

    def edges(points):
        grid = VoronoiGrid(points, random=random.Random(42))
        return {
            tuple(sorted((cell.coordinate, other.coordinate)))
            for cell in grid.all_cells.cells
            for other in cell.connections.values()
        }

    base = [[0, 1], [1, 3], [1.1, 1], [1, 1], [2.3, 2.1], [0.4, 2.6]]
    far = [[x + 15_000.0, y - 28_000.0] for x, y in base]

    assert edges(far) == edges(base)


def test_voronoigrid_area_precision_far_from_origin():
    """Polygon areas stay precise when centroids are far from the origin."""
    rng = random.Random(7)
    base = [[rng.uniform(0, 50), rng.uniform(0, 50)] for _ in range(60)]
    near = VoronoiGrid(base, random=random.Random(42))
    for offset in [(500_000.0, 4_100_000.0), (5e6, 4.1e7)]:
        far = VoronoiGrid(
            [[x + offset[0], y + offset[1]] for x, y in base],
            random=random.Random(42),
        )
        for i in range(60):
            a_far = far._cells[i].area
            a_near = near._cells[i].area
            assert abs(a_far - a_near) / a_near < 1e-6


def test_empties_space():
    """Test empties method for Discrete Spaces."""
    n = 10
    m = 20
    rng = 42
    G = nx.gnm_random_graph(n, m, seed=rng)  # noqa: N806
    grid = Network(G, random=random.Random(42))

    assert len(grid.empties) == n

    model = Model()
    agents = []
    for i in range(8):
        agent = CellAgent(model)
        grid._cells[i].add_agent(agent)
        agents.append(agent)

    assert len(grid.empties) == n - 8

    # Remove an agent and verify empties count updates
    grid._cells[0].remove_agent(agents[0])
    assert len(grid.empties) == n - 7


def test_cell_missing_exception():
    """Test that CellMissingException is raised when accessing non-existent cells."""
    grid = OrthogonalMooreGrid((10, 10), torus=False, random=random.Random(42))

    with pytest.raises(
        CellMissingException, match=r"Cell at coordinate \(100, 100\) does not exist"
    ):
        _ = grid[(100, 100)]

    with pytest.raises(
        CellMissingException, match=r"Cell at coordinate \(5, 15\) does not exist"
    ):
        _ = grid[(5, 15)]

    with pytest.raises(
        CellMissingException, match=r"Cell at coordinate \(-1, 0\) does not exist"
    ):
        _ = grid[(-1, 0)]


def test_grid_validate_parameters():
    """Test that OrthogonalMooreGrid raises standard exceptions for invalid parameters."""
    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid([], torus=False, random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((), torus=False, random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((0,), torus=False, random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((-1, 5), torus=False, random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid(("a", 5), torus=False, random=random.Random(42))

    with pytest.raises(TypeError, match="Torus must be a boolean"):
        OrthogonalMooreGrid((5, 5), torus="true", random=random.Random(42))

    with pytest.raises(TypeError, match="capacity must be an integer"):
        OrthogonalMooreGrid((5, 5), capacity="invalid", random=random.Random(42))


def test_grid_accepts_numpy_integer_dimensions():
    """Grid dimensions accept NumPy integers and are stored as Python int tuples."""
    grid = OrthogonalMooreGrid((np.int64(3), np.int32(2)), random=random.Random(42))
    assert grid.dimensions == (3, 2)
    assert all(type(dim) is int for dim in grid.dimensions)
    assert (grid.width, grid.height) == (3, 2)
    assert len(list(grid.all_cells)) == 6

    grid = OrthogonalMooreGrid(np.array([2, 2]), random=random.Random(42))
    assert grid.dimensions == (2, 2)

    grid = HexGrid((np.int64(2), np.int64(2)), random=random.Random(42))
    assert grid.dimensions == (2, 2)

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((True, 2), random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((np.bool_(True), 2), random=random.Random(42))

    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid((np.int64(0), 2), random=random.Random(42))


def test_agents_property():
    """Test agents property for Discrete Spaces."""
    n = 10
    m = 20
    rng = 42
    G = nx.gnm_random_graph(n, m, seed=rng)  # noqa: N806
    grid = Network(G, random=random.Random(42))

    model = Model()
    for i in range(8):
        grid._cells[i].add_agent(CellAgent(model))

    cell = grid.select_random_empty_cell()
    assert cell.coordinate in {8, 9}

    assert len(grid.agents) == 8

    for i, j in enumerate(sorted(grid.agents.get("unique_id"))):
        assert (i + 1) == j  # unique_id starts from 1


def test_cell():
    """Test Cell class."""
    cell1 = Cell((1,), capacity=None, random=random.Random())
    cell2 = Cell((2,), capacity=None, random=random.Random())

    # connect
    cell1.connect(cell2)
    assert cell2 in cell1.connections.values()

    # disconnect
    cell1.disconnect(cell2)
    assert cell2 not in cell1.connections.values()

    # remove cell not in connections
    with pytest.raises(ConnectionMissingException):
        cell1.disconnect(cell2)

    # add_agent
    model = Model()
    agent = CellAgent(model)

    cell1.add_agent(agent)
    assert agent in cell1.agents

    # remove_agent
    cell1.remove_agent(agent)
    assert agent not in cell1.agents

    with pytest.raises(AgentMissingException):
        cell1.remove_agent(agent)

    cell1 = Cell((1,), capacity=1, random=random.Random())
    cell1.add_agent(CellAgent(model))
    assert cell1.is_full

    with pytest.raises(CellFullException):
        cell1.add_agent(CellAgent(model))

    # Test capacity=0 (no agents allowed)
    cell_zero = Cell((1,), capacity=0, random=random.Random())
    with pytest.raises(CellFullException):
        cell_zero.add_agent(CellAgent(model))
    assert cell_zero.empty is True
    assert cell_zero.is_empty is True


def test_cell_empty_attribute_initialized():
    """A freshly created Cell exposes `empty` without first adding/removing an agent.

    Cells that are not grid cells (e.g. those in Network and VoronoiGrid) have no
    `empty` property layer overriding the attribute, so reading `cell.empty` must
    work straight after construction. Regression test for the uninitialized
    `_empty` slot which raised AttributeError.
    """
    model = Model()
    cell = Cell((0,), capacity=None, random=random.Random())

    # readable immediately after construction, and consistent with is_empty
    assert cell.empty is True
    assert cell.empty == cell.is_empty

    # tracks agent occupancy
    agent = CellAgent(model)
    cell.add_agent(agent)
    assert cell.empty is False

    cell.remove_agent(agent)
    assert cell.empty is True


def test_cell_deepcopy():
    """Verify that Cell deepcopy correctly handles circular references via coordinates."""
    rng = random.Random(42)
    c1 = Cell(coordinate=(0, 0), random=rng)
    c2 = Cell(coordinate=(0, 1), random=rng)
    c1.connect(c2)

    # Perform standalone deepcopy
    c1_copy = copy.deepcopy(c1)

    # In standalone Cell copy, connections are stored as coordinates (to break recursion)
    assert c1_copy.connections[(0, 1)] == (0, 1)

    # Now verify it works within a Space (relinking happens)
    grid = OrthogonalMooreGrid((2, 2), random=rng)
    grid_copy = copy.deepcopy(grid)

    cell = grid_copy[(0, 0)]
    # Connections are keyed by the coordinate of the neighbor
    neighbor = cell.connections[(0, 1)]
    assert isinstance(neighbor, Cell)
    assert neighbor.coordinate == (0, 1)

    # From (0,1), the cell at (0,0) is in direction (0, -1)
    assert neighbor.directions[(0, -1)] is cell


def test_cell_is_full_with_none_capacity():
    """Ensure a cell with unlimited capacity is never considered full regardless of agent count."""
    cell = Cell((0, 0), capacity=None)
    assert cell.is_full is False

    model = Model()
    for _ in range(100):
        agent = CellAgent(model)
        agent._mesa_cell = cell
        cell._agents.append(agent)

    assert cell.is_full is False


def test_cell_is_full_with_finite_capacity():
    """Verify a cell reports full only after reaching its defined finite capacity."""
    cell = Cell((0, 0), capacity=3)
    model = Model()

    assert cell.is_full is False

    cell.add_agent(CellAgent(model))
    assert cell.is_full is False

    cell.add_agent(CellAgent(model))
    assert cell.is_full is False

    cell.add_agent(CellAgent(model))
    assert cell.is_full is True


def test_is_empty_no_list_copy():
    """Verify is_empty checks len() directly without copying the agents list."""
    model = Model()
    cell = Cell((0, 0), capacity=None)

    # Add agents and store reference to internal list
    for _ in range(10):
        cell.add_agent(CellAgent(model))

    internal_list = cell._agents

    # Calling is_empty should not replace _agents with a copy
    _ = cell.is_empty
    assert cell._agents is internal_list

    # Same for is_full
    _ = cell.is_full
    assert cell._agents is internal_list

    # But .agents property SHOULD return a copy
    agents_copy = cell.agents
    assert agents_copy is not internal_list


def test_cell_collection():
    """Test CellCollection."""
    cell1 = Cell((1,), capacity=None, random=random.Random())

    collection = CellCollection({cell1: cell1.agents}, random=random.Random())
    assert len(collection) == 1
    assert cell1 in collection

    rng = random.Random()
    n = 10
    collection = CellCollection([Cell((i,), random=rng) for i in range(n)], random=rng)
    assert len(collection) == n

    cell = collection.select_random_cell()
    assert cell in collection

    cells = collection.cells
    assert len(cells) == n

    agents = collection.agents
    assert len(list(agents)) == 0

    cells = collection.cells
    model = Model()
    cells[0].add_agent(CellAgent(model))
    cells[3].add_agent(CellAgent(model))
    cells[7].add_agent(CellAgent(model))
    agents = collection.agents
    assert len(list(agents)) == 3

    agent = collection.select_random_agent()
    assert agent in set(collection.agents)

    agents = collection[cells[0]]
    assert agents == cells[0].agents

    cell = collection.select(at_most=1)
    assert len(cell) == 1

    cells = collection.select(at_most=2)
    assert len(cells) == 2

    cells = collection.select(at_most=0.5)
    assert len(cells) == 5

    for bad_at_most in (float("nan"), 0.0, -0.5, 1.5, -1, -5):
        with pytest.raises(ValueError):
            collection.select(at_most=bad_at_most)

    for bad_type in (False, True, "1", [1], None):
        with pytest.raises(TypeError, match="must be an integer or float"):
            collection.select(at_most=bad_type)

    cells = collection.select()
    assert len(cells) == len(collection)


def test_cell_collection_getitem_does_not_mutate_cell():
    """Test that modifying retrieved agents preserves cell occupancy."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)

    cell = grid[(1, 1)]
    agent = CellAgent(model)
    agent.cell = cell

    grid.all_cells[cell].clear()

    assert cell.agents == [agent]
    assert not cell.is_empty
    assert not cell.empty
    assert agent.cell is cell
    assert agent in model.agents


def test_cell_collection_agents_survive_moves_during_iteration():
    """Every agent is visited once, even if agents move while iterating.

    See https://github.com/mesa/mesa/issues/4347.
    """
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((5, 5), torus=False, random=model.random)
    agents = [CellAgent(model) for _ in range(4)]
    for agent in agents:
        agent.cell = grid[(1, 1)]

    visited = []
    for agent in grid[(2, 2)].neighborhood.agents:
        agent.cell = grid[(4, 4)]
        visited.append(agent)

    assert visited == agents
    assert grid[(1, 1)].is_empty


def test_cell_collection_accepts_non_dict_mapping():
    """CellCollection preserves values from any Mapping, not just dicts."""
    cell = Cell((0,), random=random.Random(1))
    agent = CellAgent(Model())
    supplied_agents = [agent]
    cells = MappingProxyType({cell: supplied_agents})

    collection = CellCollection(cells, random=random.Random(1))

    assert collection[cell] == supplied_agents
    assert collection[cell] is not supplied_agents
    assert list(collection.agents) == [agent]


def test_cell_collection_snapshots_input_mapping():
    """Mutating the constructor mapping cannot change a collection afterward."""
    cell1 = Cell((0,), random=random.Random(1))
    cell2 = Cell((1,), random=random.Random(1))
    source = {cell1: cell1._agents}
    collection = CellCollection(source, random=random.Random(1))
    cached_cells = collection.cells

    source[cell2] = cell2._agents
    assert len(collection) == 1
    assert list(collection) == [cell1]
    assert collection.cells is cached_cells
    assert collection.cells == (cell1,)
    assert collection.select_random_cell() is cell1

    del source[cell1]
    assert len(collection) == 1
    assert list(collection) == [cell1]
    assert collection.cells is cached_cells
    assert collection.cells == (cell1,)
    assert collection.select_random_cell() is cell1


def test_cell_collection_cells_is_an_immutable_tuple():
    """CellCollection.cells is a tuple, so changing it cannot change the collection (#4142)."""
    cell1 = Cell((0, 0), random=random.Random(1))
    cell2 = Cell((0, 1), random=random.Random(1))
    collection = CellCollection([cell1, cell2], random=random.Random(1))

    cells = collection.cells
    assert isinstance(cells, tuple)
    assert cells == (cell1, cell2)
    assert not hasattr(cells, "clear")
    assert not hasattr(cells, "append")

    assert len(collection) == 2
    assert list(collection) == [cell1, cell2]
    assert collection.select_random_cell() in {cell1, cell2}

    # The tuple is built once, so reading it again costs nothing.
    assert collection.cells is cells


@pytest.mark.parametrize(("at_most", "expected"), [(0.29, 29), (0.295, 29)])
def test_cell_collection_select_fraction_without_floating_point_loss(at_most, expected):
    """0.29 of 100 cells selects 29, not 28 (#4732)."""
    rng = random.Random(42)
    collection = CellCollection(
        [Cell((i,), random=rng) for i in range(100)], random=rng
    )

    assert len(collection.select(at_most=at_most)) == expected


@pytest.mark.parametrize(
    ("at_most", "expected"),
    [
        (np.int8(2), 2),
        (np.int64(2), 2),
        (np.uint8(2), 2),
        (np.float16(0.5), 5),
        (np.float32(0.5), 5),
        (np.float64(0.5), 5),
        (np.float32("inf"), 10),
    ],
)
def test_cell_collection_select_accepts_numpy_numbers(at_most, expected):
    """Test that numpy integer and float scalars are accepted for at_most."""
    rng = random.Random()
    collection = CellCollection([Cell((i,), random=rng) for i in range(10)], random=rng)

    assert len(collection.select(lambda c: True, at_most=at_most)) == expected


@pytest.mark.parametrize(
    "at_most",
    [np.int64(-1), np.float32(0.0), np.float32(1.5), np.float32("nan")],
)
def test_cell_collection_select_rejects_invalid_numpy_values(at_most):
    """Test that out-of-range numpy values raise a ValueError."""
    rng = random.Random()
    collection = CellCollection([Cell((i,), random=rng) for i in range(10)], random=rng)

    with pytest.raises(ValueError):
        collection.select(at_most=at_most)


def test_cell_collection_select_rejects_numpy_bool():
    """Test that numpy booleans are rejected like Python booleans."""
    rng = random.Random()
    collection = CellCollection([Cell((i,), random=rng) for i in range(3)], random=rng)

    with pytest.raises(TypeError, match="at_most must be an integer or float"):
        collection.select(at_most=np.True_)


def test_empty_cell_collection():
    """Test that CellCollection properly handles empty collections."""
    rng = random.Random(42)

    # Test initializing with empty collection
    collection = CellCollection([], random=rng)
    assert len(collection) == 0
    assert list(collection.cells) == []
    assert list(collection.agents) == []

    # Test selecting from empty collection
    selected = collection.select(lambda cell: True)
    assert len(selected) == 0

    # Test filtering to empty collection
    n = 10
    full_collection = CellCollection(
        [Cell((i,), random=rng) for i in range(n)], random=rng
    )
    assert len(full_collection) == n

    # Filter to empty collection
    empty_result = full_collection.select(lambda cell: False)
    assert len(empty_result) == 0

    # Test at_most with empty collection
    at_most_result = full_collection.select(lambda cell: False, at_most=5)
    assert len(at_most_result) == 0


def test_cell_collection_select_preserves_mapping():
    """Selecting cells preserves their supplied agent lists."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)

    cell = grid[(0, 0)]

    agent1 = CellAgent(model)
    agent2 = CellAgent(model)

    agent1.cell = cell
    agent2.cell = cell

    collection = CellCollection(
        {cell: [agent1]},
        random=model.random,
    )

    selected = collection.select(lambda c: c.coordinate == (0, 0))

    assert selected[cell] == [agent1]
    assert list(selected.agents) == [agent1]
    assert cell.agents == [agent1, agent2]


def test_cell_collection_select_limit_preserves_mapping():
    """Limiting cell selection preserves supplied agent lists."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)

    cell1 = grid[(0, 0)]
    cell2 = grid[(0, 1)]

    agent1 = CellAgent(model)
    agent2 = CellAgent(model)
    agent3 = CellAgent(model)

    agent1.cell = cell1
    agent2.cell = cell1
    agent3.cell = cell2

    collection = CellCollection(
        {cell1: [agent1], cell2: [agent3]},
        random=model.random,
    )

    selected = collection.select(at_most=1)

    assert len(selected) == 1
    assert selected.cells == (cell1,)
    assert list(selected.agents) == [agent1]


### Property Layer tests
def test_property_layer_integration():
    """Test integration of Property Layer with DiscreteSpace and Cell."""
    dimensions = (10, 10)
    grid = OrthogonalMooreGrid(dimensions, torus=False, random=random.Random(42))

    grid.create_property_layer("elevation", default_value=0.0)
    assert "elevation" in grid.property_layers
    assert len(grid.property_layers) == 2

    # Test accessing Property Layer from a cell
    cell = grid._cells[(0, 0)]
    assert hasattr(cell, "elevation")
    assert cell.elevation == 0.0

    # Test setting property_layer value for a cell
    cell.elevation = 100
    assert cell.elevation == 100

    cell.elevation += 50
    assert cell.elevation == 150

    cell.elevation = np.add(cell.elevation, 50)
    assert cell.elevation == 200

    with pytest.raises(ValueError):
        grid.create_property_layer("capacity", 1, dtype=int)

    with pytest.raises(ValueError):
        grid.add_property_layer("test", np.array([1, 2]))
    assert "test" not in grid.property_layers

    with pytest.raises(KeyError):
        grid.remove_property_layer("foobar")

    with pytest.raises(ValueError):
        grid._attach_property_layer("elevation", np.array([0, 0]))

    assert grid.elevation is grid.property_layers["elevation"]
    grid.elevation[3, 4] = 99.0
    assert grid._cells[(3, 4)].elevation == 99.0

    grid.remove_property_layer("elevation")
    assert "elevation" not in grid.property_layers
    assert not hasattr(cell, "elevation")

    # Test name conflict raises ValueError
    with pytest.raises(ValueError):
        grid.create_property_layer("width")


@pytest.mark.parametrize("method", ["create_property_layer", "add_property_layer"])
@pytest.mark.parametrize(
    "reserved",
    ["dimensions", "torus", "_cells", "_celllist", "cell_klass", "_read_only_layers"],
)
def test_property_layer_rejects_grid_instance_attribute_collision(method, reserved):
    """Reject conflicting names before changing grid state or cell accessors."""
    grid = OrthogonalMooreGrid((3, 3), capacity=1, random=random.Random(42))
    original = getattr(grid, reserved)

    with pytest.raises(
        ValueError,
        match=f"property_layer '{reserved}' conflicts with an existing OrthogonalMooreGrid attribute",
    ):
        if method == "create_property_layer":
            grid.create_property_layer(reserved, read_only=True)
        else:
            grid.add_property_layer(reserved, np.zeros((3, 3)), read_only=True)

    assert getattr(grid, reserved) is original
    assert set(grid.property_layers) == {"empty"}
    assert grid.cell_klass.property_layers == {"empty"}
    assert grid._read_only_layers == set()
    cell = grid.find_nearest_cell([1.2, 1.2])
    assert cell.coordinate == (1, 1)
    assert len(grid.empties) == 9
    CellAgent(Model(rng=42)).cell = cell
    assert cell.is_full
    assert len(grid.empties) == 8


@pytest.mark.parametrize("method", ["create_property_layer", "add_property_layer"])
def test_property_layer_duplicate_name_preserves_existing_layer(method):
    """Duplicate names keep the original array and its read-only accessor."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    original = grid.create_property_layer("sugar", default_value=1, read_only=True)

    with pytest.raises(ValueError, match="property_layer 'sugar' already exists"):
        if method == "create_property_layer":
            grid.create_property_layer("sugar", default_value=2)
        else:
            grid.add_property_layer("sugar", np.full((3, 3), 2))

    assert grid.sugar is original
    assert grid.property_layers["sugar"] is original
    np.testing.assert_array_equal(original, np.ones((3, 3)))
    with pytest.raises(AttributeError):
        grid._cells[(1, 1)].sugar = 3


@pytest.mark.parametrize("method", ["create_property_layer", "add_property_layer"])
def test_property_layer_can_be_readded_after_removal(method):
    """Removing a layer releases its name for a new array and accessor."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    grid.create_property_layer("sugar", read_only=True)
    grid.remove_property_layer("sugar")

    assert not hasattr(grid, "sugar")
    assert not hasattr(grid._cells[(1, 1)], "sugar")
    assert "sugar" not in grid.property_layers
    assert "sugar" not in grid.cell_klass.property_layers
    assert "sugar" not in grid._read_only_layers

    if method == "create_property_layer":
        grid.create_property_layer("sugar", default_value=2)
    else:
        grid.add_property_layer("sugar", np.full((3, 3), 2))

    assert grid.sugar is grid.property_layers["sugar"]
    cell = grid._cells[(1, 1)]
    assert cell.sugar == 2
    cell.sugar = 3
    assert grid.sugar[1, 1] == 3


def test_property_layer_cannot_remove_empty():
    """Ensure remove_property_layer rejects removing the built-in 'empty' layer."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    with pytest.raises(
        ValueError, match="Cannot remove the built-in 'empty' property layer"
    ):
        grid.remove_property_layer("empty")

    assert "empty" in grid.property_layers
    assert hasattr(grid, "empty")
    assert hasattr(grid.cell_klass, "empty")
    assert "empty" in grid.cell_klass.property_layers
    assert hasattr(grid._cells[(1, 1)], "empty")


@pytest.mark.parametrize(
    "reserved",
    ["is_empty", "is_full", "neighborhood", "position", "coordinate", "connections"],
)
def test_property_layer_rejects_cell_attribute_collision(reserved):
    """A property_layer name must not shadow an existing Cell attribute.

    Regression test for a bug where creating a property layer named e.g.
    "is_empty" or "is_full" silently replaced the live Cell.is_empty /
    Cell.is_full properties with a static array-backed accessor, corrupting
    DiscreteSpace.empties and Grid.cells_with_capacity with no error raised.
    The check also covers __slots__ members ("coordinate", "connections"),
    since a slot is a descriptor in the class __dict__.
    """
    grid = OrthogonalMooreGrid((3, 3), torus=False, capacity=1, random=random.Random(1))

    with pytest.raises(ValueError):
        grid.create_property_layer(reserved, default_value=False, dtype=bool)
    assert reserved not in grid.property_layers

    # occupancy must still be computed correctly after the rejection
    model = Model(rng=1)
    assert len(grid.empties) == 9
    cell = grid._cells[(1, 1)]
    CellAgent(model).cell = cell
    assert cell.is_full is True
    assert len(list(grid.cells_with_capacity)) == 8


def test_property_layer_empty_bootstrap_is_not_blocked():
    """The internal "empty" property layer created by Grid.__init__ must still work."""
    grid = OrthogonalMooreGrid((3, 3), torus=False, random=random.Random(1))
    assert "empty" in grid.property_layers


def test_copy_pickle_with_property_layers():
    """Test deepcopy and pickle with dynamically created GridClass."""
    dimensions = (10, 10)
    grid = OrthogonalMooreGrid(dimensions, torus=False, random=random.Random(42))

    grid2 = copy.deepcopy(grid)
    assert grid2._cells[(0, 0)].empty
    grid2._cells[(0, 0)].empty = False
    assert grid2._cells[(0, 0)].empty == grid2.property_layers["empty"][0, 0]

    grid = OrthogonalMooreGrid(dimensions, torus=False, random=random.Random(42))
    dump = pickle.dumps(grid)
    grid2 = pickle.loads(dump)  # noqa: S301
    assert grid2._cells[(0, 0)].empty
    grid2._cells[(0, 0)].empty = False
    assert grid2._cells[(0, 0)].empty == grid2.property_layers["empty"][0, 0]


def test_read_only_property_layer_survives_pickle_and_deepcopy():
    """A read-only property layer must stay read-only after pickling/deepcopy.

    Previously Grid.__setstate__ rebuilt every property layer with a setter,
    silently dropping the read_only restriction on the round trip.
    """
    grid = OrthogonalMooreGrid((3, 3), torus=False, random=random.Random(42))
    grid.create_property_layer("protected", default_value=0.0, read_only=True)
    grid.create_property_layer("sugar", default_value=1.0, read_only=False)

    for label, restored in [
        ("deepcopy", copy.deepcopy(grid)),
        ("pickle", pickle.loads(pickle.dumps(grid))),  # noqa: S301
    ]:
        cell = restored._cells[(0, 0)]
        # read-only layer must still reject writes
        with pytest.raises(AttributeError):
            cell.protected = 99.0
        # read-write layer must still accept writes
        cell.sugar = 5.0
        assert cell.sugar == 5.0, label


class RequiredInitCell(GridCell):
    """A custom cell whose constructor needs the grid's capacity and RNG."""

    __slots__ = ("temperature",)

    def __init__(self, coordinate, *, capacity, random):
        """Initialise state using required keyword-only arguments."""
        super().__init__(coordinate, capacity=capacity, random=random)
        self.temperature = random.random()


@pytest.mark.parametrize(
    "grid_class", [OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid]
)
@pytest.mark.parametrize("cell_klass", [GridCell, RequiredInitCell])
@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_grid_mapping_and_required_cell_init_survive_round_trip(
    grid_class, cell_klass, method
):
    """Copy mapped grids without rerunning a custom Cell constructor."""
    mapping = (
        {}
        if grid_class is HexGrid
        else {"cell_size": (2.0, 3.0), "origin": (7.0, -4.0)}
    )
    grid = grid_class(
        (3, 3),
        capacity=3,
        random=random.Random(42),
        cell_klass=cell_klass,
        **mapping,
    )
    grid.create_property_layer("sugar", default_value=1.0)
    grid.create_property_layer("terrain", default_value=2, read_only=True)
    grid[(1, 1)].sugar = 7.0

    for _ in range(2):
        if method == "deepcopy":
            restored = copy.deepcopy(grid)
        else:
            restored = pickle.loads(pickle.dumps(grid))  # noqa: S301

        assert restored.random.getstate() == grid.random.getstate()
        np.testing.assert_array_equal(restored.cell_size, grid.cell_size)
        np.testing.assert_array_equal(restored.origin, grid.origin)
        assert not restored.cell_size.flags.writeable
        assert not restored.origin.flags.writeable
        assert not np.shares_memory(restored.sugar, grid.sugar)
        for cell in restored.all_cells:
            original = grid[cell.coordinate]
            assert isinstance(cell, cell_klass)
            assert cell.capacity == original.capacity
            assert cell.random is restored.random
            np.testing.assert_array_equal(cell.position, original.position)
            assert cell.sugar == original.sugar
            if cell_klass is RequiredInitCell:
                assert cell.temperature == original.temperature
            for neighbor in cell.connections.values():
                assert neighbor is restored[neighbor.coordinate]
        with pytest.raises(AttributeError):
            restored[(1, 1)].terrain = 99
        restored[(1, 1)].sugar = 11.0
        assert restored.sugar[1, 1] == 11.0
        assert grid.sugar[1, 1] == 7.0
        restored[(1, 1)].sugar = 7.0
        grid = restored


@pytest.mark.parametrize(
    "grid_class", [OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid]
)
@pytest.mark.parametrize("method", ["original", "deepcopy", "pickle"])
def test_property_layers_are_collected_with_grid(grid_class, method):
    """Repeated grid creation must not retain cell classes or layer arrays."""

    def create_references():
        grid = grid_class((3, 3), random=random.Random(42))
        grid.create_property_layer("sugar", default_value=1.0)
        grid.create_property_layer("terrain", default_value=2, read_only=True)
        if method == "deepcopy":
            grid = copy.deepcopy(grid)
        elif method == "pickle":
            grid = pickle.loads(pickle.dumps(grid))  # noqa: S301
        return (
            weakref.ref(grid),
            weakref.ref(grid.cell_klass),
            [weakref.ref(layer) for layer in grid.property_layers.values()],
        )

    references = [create_references() for _ in range(3)]
    gc.collect()

    for grid_ref, class_ref, layer_refs in references:
        assert grid_ref() is None
        assert all(layer_ref() is None for layer_ref in layer_refs)
        assert class_ref() is None


@pytest.mark.parametrize(
    "grid_class", [OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid]
)
def test_live_cell_keeps_property_layer_alive(grid_class):
    """A retained cell can use its layers until the cell is released too."""
    grid = grid_class((3, 3), random=random.Random(42))
    grid.create_property_layer("sugar", default_value=1.0)
    grid_ref = weakref.ref(grid)
    layer_ref = weakref.ref(grid.sugar)
    cell = grid[(1, 1)]

    del grid
    gc.collect()
    assert grid_ref() is None
    assert cell.sugar == 1.0
    cell.sugar = 5.0
    assert layer_ref()[1, 1] == 5.0

    del cell
    gc.collect()
    assert layer_ref() is None


class LayeredGridAgent(CellAgent):
    """Move and update a layer using both of the model's RNGs."""

    def __init__(self, model, cell):
        """Place an agent and initialise its accumulated deposits."""
        super().__init__(model)
        self.cell = cell
        self.total = 0.0

    def step(self):
        """Move to a neighbour and deposit a random amount of sugar."""
        self.cell = self.random.choice(list(self.cell.connections.values()))
        amount = self.rng.random()
        self.cell.sugar += amount
        self.total += amount


class LayeredGridModel(Model):
    """A small simulation for checking continuation after a round trip."""

    def __init__(self, grid_class):
        """Create a seeded grid with writable and read-only layers."""
        super().__init__(rng=42)
        self.grid = grid_class((4, 4), random=self.random)
        self.grid.create_property_layer("sugar", default_value=1.0)
        self.grid.create_property_layer("terrain", default_value=2, read_only=True)
        for coordinate in [(0, 0), (1, 1), (2, 2)]:
            LayeredGridAgent(self, self.grid[coordinate])

    def step(self):
        """Activate agents in a random order."""
        self.agents.shuffle_do("step")


@pytest.mark.parametrize(
    "grid_class", [OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid]
)
@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_layered_grid_model_continues_after_round_trip(grid_class, method):
    """A restored model must follow the same trajectory with independent arrays."""
    model = LayeredGridModel(grid_class)
    for _ in range(3):
        model.run_for(1)

    if method == "deepcopy":
        restored = copy.deepcopy(model)
    else:
        restored = pickle.loads(pickle.dumps(model))  # noqa: S301

    assert restored.grid.random is restored.random
    for agent in restored.agents:
        assert agent.model is restored
        assert agent.cell is restored.grid[agent.cell.coordinate]
    for cell in restored.grid.all_cells:
        assert type(cell) is restored.grid.cell_klass
        for neighbor in cell.connections.values():
            assert neighbor is restored.grid[neighbor.coordinate]
    for name in model.grid.property_layers:
        assert not np.shares_memory(
            model.grid.property_layers[name], restored.grid.property_layers[name]
        )
    with pytest.raises(AttributeError):
        restored.grid[(0, 0)].terrain = 99

    def agent_states(current):
        return sorted(
            (agent.unique_id, agent.cell.coordinate, agent.total)
            for agent in current.agents
        )

    for _ in range(5):
        model.run_for(1)
        restored.run_for(1)
        assert restored.time == model.time
        assert agent_states(restored) == agent_states(model)
        assert restored.random.getstate() == model.random.getstate()
        assert restored.rng.bit_generator.state == model.rng.bit_generator.state
        for name in model.grid.property_layers:
            np.testing.assert_array_equal(
                restored.grid.property_layers[name], model.grid.property_layers[name]
            )
        for cell in restored.grid.all_cells:
            assert cell.sugar == restored.grid.sugar[cell.coordinate]
            assert cell.empty == cell.is_empty


def test_property_layer_accessors_survive_copy_on_all_cells():
    """Every cell, not just the first one, keeps its property_layer accessors after a round trip.

    Previously, unpickling created a separate GridCell class for every cell
    and Grid.__setstate__ re-attached the accessors only to the class of the first
    cell. As a result cell.sugar raised AttributeError on all other cells,
    cell.empty no longer tracked the "empty" layer, and pickling the restored
    grid a second time failed.
    """
    grid = OrthogonalMooreGrid((3, 3), torus=False, random=random.Random(42))
    grid.create_property_layer("sugar", default_value=1.0)

    for label, restored in [
        ("deepcopy", copy.deepcopy(grid)),
        ("pickle", pickle.loads(pickle.dumps(grid))),  # noqa: S301
    ]:
        # all cells share one class, and it is the grid's cell_klass
        assert {type(cell) for cell in restored.all_cells} == {restored.cell_klass}, (
            label
        )
        assert restored.cell_klass.property_layers == {"empty", "sugar"}, label

        for cell in restored.all_cells:
            assert cell.sugar == 1.0, label
            cell.sugar = 5.0
            assert restored.property_layers["sugar"][cell.coordinate] == 5.0, label

        cell = restored._cells[(2, 2)]
        cell.empty = False
        assert not restored.property_layers["empty"][2, 2], label

        # layers created after the round trip reach every cell as well
        restored.create_property_layer("water", default_value=2.0)
        assert all(cell.water == 2.0 for cell in restored.all_cells), label

        # and the restored grid can be pickled again
        twice = pickle.loads(pickle.dumps(restored))  # noqa: S301
        assert all(cell.sugar == 5.0 for cell in twice.all_cells), label
        assert all(cell.water == 2.0 for cell in twice.all_cells), label


class SlottedCustomCell(GridCell):
    """A user cell class with an extra slot, as the tutorials recommend."""

    __slots__ = ("temperature",)

    def __init__(self, coordinate, capacity=None, random=None):
        """Create the cell with a default temperature."""
        super().__init__(coordinate, capacity=capacity, random=random)
        self.temperature = 20.0


class DictCustomCell(GridCell):
    """A user cell class without __slots__, so its instances carry a __dict__."""


@pytest.mark.parametrize("cell_klass", [SlottedCustomCell, DictCustomCell])
def test_custom_cell_klass_survives_copy_and_pickle(cell_klass):
    """A grid built on a user-supplied cell class survives deepcopy and pickle.

    The restored cells keep the user's class as their base, their own attributes
    (in a slot or in __dict__) and the property_layer accessors.
    """
    grid = OrthogonalMooreGrid(
        (3, 3), torus=False, random=random.Random(42), cell_klass=cell_klass
    )
    grid.create_property_layer("sugar", default_value=1.0)
    grid._cells[(1, 1)].temperature = 99.0
    grid._cells[(1, 1)].sugar = 3.0

    for label, restored in [
        ("deepcopy", copy.deepcopy(grid)),
        ("pickle", pickle.loads(pickle.dumps(grid))),  # noqa: S301
    ]:
        # one GridCell class, derived from the user's class
        assert {type(cell) for cell in restored.all_cells} == {restored.cell_klass}, (
            label
        )
        assert restored.cell_klass.__bases__ == (cell_klass,), label
        assert all(isinstance(cell, cell_klass) for cell in restored.all_cells), label

        # the cells' own attributes survive, whether stored in a slot or in __dict__
        assert restored._cells[(1, 1)].temperature == 99.0, label
        if cell_klass is SlottedCustomCell:
            assert restored._cells[(0, 0)].temperature == 20.0, label

        # property layers work on every cell and write through to the array
        assert restored._cells[(1, 1)].sugar == 3.0, label
        for cell in restored.all_cells:
            cell.sugar += 1.0
        assert (
            restored.property_layers["sugar"] == grid.property_layers["sugar"] + 1
        ).all(), label
        restored._cells[(2, 2)].empty = False
        assert not restored.property_layers["empty"][2, 2], label

        # and the restored grid can be pickled again
        twice = pickle.loads(pickle.dumps(restored))  # noqa: S301
        assert twice._cells[(1, 1)].temperature == 99.0, label
        assert twice._cells[(1, 1)].sugar == 4.0, label


def test_multiple_property_layers():
    """Test initialization of DiscreteSpace with Property Layers."""
    dimensions = (5, 5)
    grid = OrthogonalMooreGrid(dimensions, torus=False, random=random.Random(42))

    grid.create_property_layer("elevation", default_value=0.0)
    grid.create_property_layer("temperature", default_value=20.0)
    assert "elevation" in grid.property_layers
    assert "temperature" in grid.property_layers
    assert len(grid.property_layers) == 3  # empty + elevation + temperature

    grid.property_layers["elevation"][:] += 10
    grid.property_layers["temperature"][:] += 5

    for cell in grid.all_cells:
        assert cell.elevation == 10
        assert cell.temperature == 25


def test_get_neighborhood_mask():
    """Test get_neighborhood_mask."""
    dimensions = (5, 5)
    grid = OrthogonalMooreGrid(dimensions, torus=False, random=random.Random(42))
    grid.create_property_layer("elevation", default_value=0.0)

    grid.get_neighborhood_mask((2, 2))

    mask = grid.get_neighborhood_mask((2, 2))
    for cell in grid._cells[(2, 2)].connections.values():
        assert mask[cell.coordinate]
    assert mask[grid._cells[(2, 2)].coordinate]

    mask = grid.get_neighborhood_mask((2, 2), include_center=False)
    for cell in grid._cells[(2, 2)].connections.values():
        assert mask[cell.coordinate]
    assert not mask[grid._cells[(2, 2)].coordinate]


def test_get_neighborhood_mask_dimensions_and_radius():
    """Test get_neighborhood_mask across 1D/2D/3D grids and radius=2."""
    rng = random.Random(42)

    grid_1d = OrthogonalMooreGrid((5,), torus=False, random=rng)
    mask_1d = grid_1d.get_neighborhood_mask((2,), radius=1, include_center=False)
    assert mask_1d.shape == (5,)
    assert np.array_equal(mask_1d, np.array([False, True, False, True, False]))

    grid_2d = OrthogonalMooreGrid((5, 5), torus=False, random=rng)
    mask_r2 = grid_2d.get_neighborhood_mask((2, 2), radius=2, include_center=False)
    assert mask_r2.shape == (5, 5)
    assert mask_r2.sum() == 24
    assert not mask_r2[2, 2]

    grid_3d = OrthogonalMooreGrid((4, 4, 4), torus=False, random=rng)
    mask_3d = grid_3d.get_neighborhood_mask((1, 1, 1), radius=1, include_center=False)
    assert mask_3d.shape == (4, 4, 4)
    assert mask_3d.sum() == 26
    assert not mask_3d[1, 1, 1]


@pytest.mark.parametrize("grid_class", [OrthogonalMooreGrid, HexGrid])
def test_grid_keeps_its_dimensions_when_the_given_list_changes(grid_class):
    """Changing the list a grid was built from leaves the grid's size unchanged."""
    dimensions = [4, 6]
    grid = grid_class(dimensions, random=random.Random(42))
    dimensions[0] = 8

    assert list(grid.dimensions) == [4, 6]
    assert grid.width == 4
    assert grid.get_neighborhood_mask((0, 0)).shape == (4, 6)
    assert grid.create_property_layer("sugar").shape == (4, 6)
    position = (6.5, 0.5) if grid_class is OrthogonalMooreGrid else (12.0, 0.0)
    with pytest.raises(ValueError, match="outside grid bounds"):
        grid.find_nearest_cell(position)


def test_cell_agent():  # noqa: D103
    cell1 = Cell((1,), capacity=None, random=random.Random())
    cell2 = Cell((2,), capacity=None, random=random.Random())

    # connect
    # add_agent
    model = Model()
    agent = CellAgent(model)

    agent.cell = cell1
    assert agent in cell1.agents

    agent.cell = None
    assert agent not in cell1.agents

    agent.cell = cell2
    assert agent not in cell1.agents
    assert agent in cell2.agents

    agent.cell = cell1
    assert agent in cell1.agents
    assert agent not in cell2.agents

    agent.remove()
    assert agent not in model._all_agents
    assert agent not in cell1.agents
    assert agent not in cell2.agents

    model = Model()
    agent = CellAgent(model)
    agent.cell = cell1
    agent.move_to(cell2)
    assert agent not in cell1.agents
    assert agent in cell2.agents


def test_cell_assignment_atomic_on_capacity_failure():
    """Ensure cell assignment remains atomic if capacity is exceeded."""
    model = Model()

    cell = Cell((0,), capacity=1, random=random.Random())

    a1 = CellAgent(model)
    a2 = CellAgent(model)

    # Fill the cell
    a1.cell = cell
    assert a1 in cell.agents

    # Capture original state of a2
    original_cell = a2.cell

    # Attempt invalid placement
    with pytest.raises(Exception):
        a2.cell = cell

    # Agent state must remain unchanged
    assert a2.cell is original_cell

    # Invariant must hold
    if a2.cell is not None:
        assert a2 in a2.cell.agents


def test_grid2DMovingAgent():  # noqa: D103
    # we first test on a moore grid because all directions are defined
    grid = OrthogonalMooreGrid((10, 10), torus=False, random=random.Random(42))

    model = Model()
    agent = Grid2DMovingAgent(model)

    agent.cell = grid[4, 4]
    agent.move("up")
    assert agent.cell == grid[4, 5]

    grid = OrthogonalVonNeumannGrid((10, 10), torus=False, random=random.Random(42))

    model = Model()
    agent = Grid2DMovingAgent(model)
    agent.cell = grid[4, 4]

    with pytest.raises(ValueError):  # test for invalid direction
        agent.move("upright")

    with pytest.raises(ValueError):  # test for unknown direction
        agent.move("back")


@pytest.mark.parametrize(
    ("direction", "expected_coordinate", "expected_delta"),
    [
        ("n", (3, 3), (0, 1)),
        ("north", (3, 3), (0, 1)),
        ("up", (3, 3), (0, 1)),
        ("s", (3, 1), (0, -1)),
        ("south", (3, 1), (0, -1)),
        ("down", (3, 1), (0, -1)),
        ("e", (4, 2), (1, 0)),
        ("east", (4, 2), (1, 0)),
        ("right", (4, 2), (1, 0)),
        ("w", (2, 2), (-1, 0)),
        ("west", (2, 2), (-1, 0)),
        ("left", (2, 2), (-1, 0)),
        ("ne", (4, 3), (1, 1)),
        ("northeast", (4, 3), (1, 1)),
        ("upright", (4, 3), (1, 1)),
        ("nw", (2, 3), (-1, 1)),
        ("northwest", (2, 3), (-1, 1)),
        ("upleft", (2, 3), (-1, 1)),
        ("se", (4, 1), (1, -1)),
        ("southeast", (4, 1), (1, -1)),
        ("downright", (4, 1), (1, -1)),
        ("sw", (2, 1), (-1, -1)),
        ("southwest", (2, 1), (-1, -1)),
        ("downleft", (2, 1), (-1, -1)),
    ],
)
def test_grid2d_moving_agent_uses_xy_direction_coordinates(
    direction, expected_coordinate, expected_delta
):
    """Movement names follow the grid's physical x-right, y-up coordinates."""
    grid = OrthogonalMooreGrid((8, 6), torus=False, random=random.Random(42))
    agent = Grid2DMovingAgent(Model())
    agent.cell = grid[3, 2]
    start_position = agent.cell.position.copy()

    agent.move(direction)

    assert agent.cell.coordinate == expected_coordinate
    np.testing.assert_allclose(agent.cell.position - start_position, expected_delta)


def test_hexGridMovingAgent():
    """Test HexGridMovingAgent with 'even-r' (Even Row Shove) geometry."""
    grid = HexGrid((10, 10), torus=False, random=random.Random(42))
    model = Model()
    agent = HexGridMovingAgent(model)

    # On an even row, northwest is (0, 1) in the physical x/y axes.
    agent.cell = grid[5, 2]
    start_position = agent.cell.position.copy()
    agent.move("nw")

    assert agent.cell.coordinate == (5, 3)
    np.testing.assert_allclose(
        agent.cell.position - start_position, (-math.sqrt(3) / 2, 1.5)
    )

    # On an odd row, northwest is (-1, 1).
    agent.cell = grid[5, 1]  # Reset position to a known odd row
    start_position = agent.cell.position.copy()
    agent.move("nw")

    assert agent.cell.coordinate == (4, 2)
    np.testing.assert_allclose(
        agent.cell.position - start_position, (-math.sqrt(3) / 2, 1.5)
    )

    # West is (-1, 0) for both parities.
    agent.cell = grid[5, 2]
    agent.move("w")
    assert agent.cell.coordinate == (4, 2)

    # Invalid direction must still raise even when distance is 0.
    with pytest.raises(ValueError, match="Invalid hex direction"):
        agent.move("invalid", distance=0)
    agent.move("w", distance=0)
    assert agent.cell.coordinate == (4, 2)


@pytest.mark.parametrize(
    ("start_coordinate", "direction", "expected_coordinate", "expected_delta"),
    [
        # Even rows: NW aliases, NE aliases, SW aliases, SE aliases, W/E.
        ((5, 4), "nw", (5, 5), (-math.sqrt(3) / 2, 1.5)),
        ((5, 4), "northwest", (5, 5), (-math.sqrt(3) / 2, 1.5)),
        ((5, 4), "n", (5, 5), (-math.sqrt(3) / 2, 1.5)),
        ((5, 4), "north", (5, 5), (-math.sqrt(3) / 2, 1.5)),
        ((5, 4), "ne", (6, 5), (math.sqrt(3) / 2, 1.5)),
        ((5, 4), "northeast", (6, 5), (math.sqrt(3) / 2, 1.5)),
        ((5, 4), "sw", (5, 3), (-math.sqrt(3) / 2, -1.5)),
        ((5, 4), "southwest", (5, 3), (-math.sqrt(3) / 2, -1.5)),
        ((5, 4), "s", (5, 3), (-math.sqrt(3) / 2, -1.5)),
        ((5, 4), "south", (5, 3), (-math.sqrt(3) / 2, -1.5)),
        ((5, 4), "se", (6, 3), (math.sqrt(3) / 2, -1.5)),
        ((5, 4), "southeast", (6, 3), (math.sqrt(3) / 2, -1.5)),
        ((5, 4), "w", (4, 4), (-math.sqrt(3), 0)),
        ((5, 4), "west", (4, 4), (-math.sqrt(3), 0)),
        ((5, 4), "e", (6, 4), (math.sqrt(3), 0)),
        ((5, 4), "east", (6, 4), (math.sqrt(3), 0)),
        # Odd rows: the offset column differs, but physical directions do not.
        ((5, 5), "nw", (4, 6), (-math.sqrt(3) / 2, 1.5)),
        ((5, 5), "northwest", (4, 6), (-math.sqrt(3) / 2, 1.5)),
        ((5, 5), "n", (4, 6), (-math.sqrt(3) / 2, 1.5)),
        ((5, 5), "north", (4, 6), (-math.sqrt(3) / 2, 1.5)),
        ((5, 5), "ne", (5, 6), (math.sqrt(3) / 2, 1.5)),
        ((5, 5), "northeast", (5, 6), (math.sqrt(3) / 2, 1.5)),
        ((5, 5), "sw", (4, 4), (-math.sqrt(3) / 2, -1.5)),
        ((5, 5), "southwest", (4, 4), (-math.sqrt(3) / 2, -1.5)),
        ((5, 5), "s", (4, 4), (-math.sqrt(3) / 2, -1.5)),
        ((5, 5), "south", (4, 4), (-math.sqrt(3) / 2, -1.5)),
        ((5, 5), "se", (5, 4), (math.sqrt(3) / 2, -1.5)),
        ((5, 5), "southeast", (5, 4), (math.sqrt(3) / 2, -1.5)),
        ((5, 5), "w", (4, 5), (-math.sqrt(3), 0)),
        ((5, 5), "west", (4, 5), (-math.sqrt(3), 0)),
        ((5, 5), "e", (6, 5), (math.sqrt(3), 0)),
        ((5, 5), "east", (6, 5), (math.sqrt(3), 0)),
    ],
)
def test_hex_grid_moving_agent_directions_follow_cell_positions(
    start_coordinate, direction, expected_coordinate, expected_delta
):
    """Hex directions and aliases match the x-right, y-up cell positions."""
    grid = HexGrid((10, 10), torus=False, random=random.Random(42))
    agent = HexGridMovingAgent(Model())
    agent.cell = grid[start_coordinate]
    start_position = agent.cell.position.copy()

    agent.move(direction)

    assert agent.cell.coordinate == expected_coordinate
    np.testing.assert_allclose(agent.cell.position - start_position, expected_delta)


def test_move_unplaced_agent_raises():
    """Moving an unplaced discrete-space agent raises SpaceException with context."""
    grid = OrthogonalMooreGrid((5, 5), torus=False, random=random.Random(42))
    hex_grid = HexGrid((5, 5), torus=False, random=random.Random(42))
    model = Model()

    cell_agent = CellAgent(model)
    with pytest.raises(
        SpaceException,
        match=f"Cannot move CellAgent {cell_agent.unique_id}:.*not in a cell",
    ):
        cell_agent.move_relative((1, 0))
    assert cell_agent.cell is None

    # Removing from cell leaves agent unplaced and still raises cleanly
    cell_agent.cell = grid[2, 2]
    cell_agent.move_relative((1, 0))
    assert cell_agent.cell == grid[3, 2]
    cell_agent.cell = None
    with pytest.raises(SpaceException, match="not in a cell"):
        cell_agent.move_relative((1, 0))

    grid_agent = Grid2DMovingAgent(model)
    for distance in (1, 0):
        with pytest.raises(
            SpaceException,
            match=f"Cannot move Grid2DMovingAgent {grid_agent.unique_id}:.*not in a cell",
        ):
            grid_agent.move("up", distance=distance)
    assert grid_agent.cell is None
    grid_agent.cell = grid[2, 2]
    grid_agent.move("up")
    assert grid_agent.cell == grid[2, 3]

    hex_agent = HexGridMovingAgent(model)
    for distance in (1, 0):
        with pytest.raises(
            SpaceException,
            match=f"Cannot move HexGridMovingAgent {hex_agent.unique_id}:.*not in a cell",
        ):
            hex_agent.move("nw", distance=distance)
    assert hex_agent.cell is None
    hex_agent.cell = hex_grid[2, 2]
    hex_agent.move("nw")
    assert hex_agent.cell.coordinate == (2, 3)

    class BareMover(HasCell, BasicMovement):
        pass

    bare_mover = BareMover()
    with pytest.raises(
        SpaceException, match="Cannot move BareMover: it is not in a cell"
    ):
        bare_mover.move_relative((1, 0))


def test_patch():  # noqa: D103
    cell1 = Cell((1,), capacity=None, random=random.Random())
    cell2 = Cell((2,), capacity=None, random=random.Random())

    # connect
    # add_agent
    model = Model()
    agent = FixedAgent(model)
    agent.cell = cell1

    with pytest.raises(ValueError):
        agent.cell = cell2

    agent.remove()
    assert agent not in model._all_agents


def test_copying_discrete_spaces():  # noqa: D103
    # inspired by #2373
    # we use deepcopy but this also applies to pickle
    # Large grids (100x100 = 10k cells) hit default recursion limit (1000)
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(5000)
    try:
        grid = OrthogonalMooreGrid((100, 100), random=random.Random(42))
        grid_copy = copy.deepcopy(grid)

        for c1, c2 in zip(grid.all_cells, grid_copy.all_cells):
            for k, v in c1.connections.items():
                assert v.coordinate == c2.connections[k].coordinate

        n = 10
        m = 20
        seed = 42
        G = nx.gnm_random_graph(n, m, seed=seed)  # noqa: N806
        grid = Network(G, random=random.Random(42))
        grid_copy = copy.deepcopy(grid)

        for c1, c2 in zip(grid.all_cells, grid_copy.all_cells):
            for k, v in c1.connections.items():
                assert v.coordinate == c2.connections[k].coordinate

        grid = HexGrid((100, 100), random=random.Random(42))
        grid_copy = copy.deepcopy(grid)

        for c1, c2 in zip(grid.all_cells, grid_copy.all_cells):
            for k, v in c1.connections.items():
                assert v.coordinate == c2.connections[k].coordinate
    finally:
        sys.setrecursionlimit(old_limit)


def test_select_random_agent_empty_safe():
    """Test that select_random_agent returns None when no agents are present."""
    rng = random.Random(42)
    empty_collection = CellCollection([], random=rng)
    with pytest.raises(LookupError):
        empty_collection.select_random_agent()
    assert empty_collection.select_random_agent(default=None) is None
    assert empty_collection.select_random_agent(default="Empty") == "Empty"


def test_select_random_cell_empty_safe():
    """Test that select_random_cell raises LookupError on an empty collection and honors default."""
    rng = random.Random(42)
    empty_collection = CellCollection([], random=rng)
    with pytest.raises(LookupError):
        empty_collection.select_random_cell()
    assert empty_collection.select_random_cell(default=None) is None
    assert empty_collection.select_random_cell(default="Empty") == "Empty"

    # A non-empty collection still returns a cell from the collection
    collection = CellCollection([Cell((i,), random=rng) for i in range(5)], random=rng)
    assert collection.select_random_cell() in collection


def test_infinite_loop_on_full_grid():
    """Test that select_random_empty_cell raises SpaceException with informative message on a full grid."""
    # 1. Create a small 2x2 model
    model = Model()
    grid = OrthogonalMooreGrid((2, 2), random=model.random)

    # 2. Fill the grid completely
    for cell in grid.all_cells:
        agent = CellAgent(model)
        agent.cell = cell

    # 3. Verify grid is full
    assert len(grid.empties) == 0

    # 4. Ensure SpaceException is raised with a clear message
    with pytest.raises(SpaceException, match="OrthogonalMooreGrid is completely full"):
        grid.select_random_empty_cell()


@pytest.mark.parametrize("space_factory", ["network", "voronoi"])
def test_select_random_empty_cell_on_full_space_raises(space_factory):
    """A full space that does not override select_random_empty_cell still explains itself.

    Network and VoronoiGrid inherit DiscreteSpace.select_random_empty_cell,
    which used to call random.choice on an empty list and surface the stdlib
    "Cannot choose from an empty sequence" IndexError, saying nothing about
    the space being full.
    """
    model = Model()
    if space_factory == "network":
        space = Network(nx.cycle_graph(4), random=model.random)
    else:
        space = VoronoiGrid(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], random=model.random
        )

    for cell in space.all_cells:
        CellAgent(model).cell = cell
    assert len(space.empties) == 0

    with pytest.raises(SpaceException, match="completely full"):
        space.select_random_empty_cell()


def test_select_random_empty_cell_still_works_when_space_has_room():
    """The guard must not fire while an empty cell is left."""
    model = Model()
    space = Network(nx.cycle_graph(4), random=model.random)
    cells = list(space.all_cells)
    for cell in cells[:-1]:
        CellAgent(model).cell = cell

    assert space.select_random_empty_cell() is cells[-1]


def test_select_random_empty_cell_fallback():
    """Test the vectorized fallback of select_random_empty_cell (when heuristic is skipped)."""
    width = 10
    height = 10
    grid = OrthogonalMooreGrid((width, height), torus=False, random=random.Random(42))

    # Fill the grid completely except one specific cell
    model = Model()
    target_empty = (5, 5)

    for x in range(width):
        for y in range(height):
            if (x, y) != target_empty:
                agent = CellAgent(model)
                grid._cells[(x, y)].add_agent(agent)

    # Force the code to skip the heuristic loop and hit the 'np.argwhere' fallback
    grid._try_random = False

    selected_cell = grid.select_random_empty_cell()

    # Ensure it found the only available empty cell via the fallback path
    assert selected_cell.coordinate == target_empty
    assert selected_cell.is_empty

    # Ensure the property layer data was actually correct (the fallback relies on this)
    assert grid.property_layers["empty"][5, 5]
    assert not grid.property_layers["empty"][0, 0]


def test_fixed_agent_removal_state():
    """Test that a FixedAgent's cell is None after removal."""
    model = Model()
    cell1 = Cell((1,), capacity=None, random=random.Random())
    agent = FixedAgent(model)
    agent.cell = cell1

    assert agent in cell1.agents
    assert agent.cell == cell1

    # Remove the agent
    agent.remove()

    assert agent not in cell1.agents
    assert agent.cell is None


def test_fixed_agent_assign_none_while_unplaced():
    """Assigning None to an unplaced fixed agent does nothing, it can still be placed later."""
    model = Model()
    cell = Cell((1,), capacity=None, random=random.Random())
    agent = FixedAgent(model)

    agent.cell = None
    assert agent.cell is None

    agent.cell = cell
    assert agent.cell is cell
    assert agent in cell.agents


def test_fixed_agent_remove_unplaced_raises():
    """Removing an unplaced fixed agent raises SpaceException and leaves it untouched."""
    model = Model()
    agent = FixedAgent(model)

    with pytest.raises(
        SpaceException,
        match=f"Cannot remove FixedAgent {agent.unique_id}:.*not in a cell",
    ):
        agent.remove()

    # the check runs before anything is removed
    assert agent in model.agents
    assert agent.cell is None


def test_fixed_agent_remove_twice_is_noop():
    """A second remove() leaves a removed FixedAgent unchanged."""
    model = Model()
    cell = Cell((1,), capacity=None, random=random.Random())
    agent = FixedAgent(model)
    agent.cell = cell

    agent.remove()
    agent.remove()

    assert agent not in model.agents
    assert agent.cell is None
    assert agent not in cell.agents


def test_fixed_agent_cannot_unassign_after_placement():
    """Once placed, a fixed agent can't be set back to None."""
    model = Model()
    cell = Cell((1,), capacity=None, random=random.Random())
    agent = FixedAgent(model)
    agent.cell = cell

    with pytest.raises(ValueError, match="Cannot move agent"):
        agent.cell = None
    assert agent.cell is cell


def test_pickling_cell():
    """Test pickling of a Cell."""
    cell = Cell((1,), capacity=1, random=random.Random(42))

    unpickled_cell = pickle.loads(pickle.dumps(cell))  # noqa: S301

    assert cell.coordinate == unpickled_cell.coordinate
    assert cell.capacity == unpickled_cell.capacity


def test_neighborhood_cache_does_not_keep_discarded_models_alive():
    """Cached neighborhoods must not retain cells, agents, or their model."""

    def make_model_reference():
        model = Model()
        cells = [Cell((i,), random=random.Random(42)) for i in range(3)]
        agents = [CellAgent(model) for _ in cells]

        for cell, agent in zip(cells, agents, strict=True):
            cell.add_agent(agent)

        for left, right in itertools.pairwise(cells):
            left.connect(right)

        for cell in cells:
            cell.get_neighborhood(radius=2)

        return weakref.ref(model)

    model_ref = make_model_reference()
    gc.collect()

    assert model_ref() is None


def test_neighborhood_cache_is_invalidated_by_topology_changes():
    """A topology change must invalidate cached neighborhoods on other cells."""
    cells = [Cell((i,), random=random.Random(42)) for i in range(3)]
    first, second, third = cells

    first.connect(second)
    initial_neighborhood = first.get_neighborhood(radius=2)
    assert set(initial_neighborhood) == {second}
    assert first.get_neighborhood(radius=2) is initial_neighborhood

    # The first cell is not directly modified, but its radius-2 neighborhood
    # changes when a connection is added one hop away.
    second.connect(third)
    updated_neighborhood = first.get_neighborhood(radius=2)
    assert set(updated_neighborhood) == {second, third}
    assert updated_neighborhood is not initial_neighborhood

    second.disconnect(third)
    assert set(first.get_neighborhood(radius=2)) == {second}


def test_neighborhood_caches_of_spaces_are_independent():
    """Changing or making one space must not clear the neighborhoods of another."""
    first, second = (Network(nx.path_graph(4), random=random.Random(42)) for _ in "ab")
    assert set(first[0].get_neighborhood(radius=2)) == {first[1], first[2]}
    near, far = second[0].neighborhood, second[0].get_neighborhood(radius=2)

    first.add_connection(first[0], first[3])
    OrthogonalMooreGrid((3, 3), random=random.Random(42))

    assert set(first[0].neighborhood) == {first[1], first[3]}
    assert set(first[0].get_neighborhood(radius=2)) == {first[1], first[2], first[3]}
    assert second[0].neighborhood is near
    assert second[0].get_neighborhood(radius=2) is far

    # A copy is a space of its own as well
    copied = copy.deepcopy(second)
    copied_near = copied[0].neighborhood
    second.remove_connection(second[0], second[1])
    assert len(second[0].neighborhood) == 0
    assert copied[0].neighborhood is copied_near
    copied.remove_connection(copied[0], copied[1])
    assert len(copied[0].neighborhood) == 0


def test_neighborhood_cache_of_cell_that_joins_a_network():
    """A cell can have cached neighborhoods from before it is part of a network."""
    network = Network(nx.path_graph(2), random=random.Random(42))
    cell = NetworkCell(2, position=(0, 0), random=random.Random(42))
    assert len(cell.neighborhood) == len(cell.get_neighborhood(radius=2)) == 0

    network.add_cell(cell)
    network.add_connection(network[1], cell)

    assert set(cell.neighborhood) == {network[1]}
    assert set(cell.get_neighborhood(radius=2)) == {network[0], network[1]}


def test_pickling_cell_after_warming_neighborhood_cache():
    """Derived neighborhood caches are not serialized and are rebuilt on use."""
    cell = Cell((1,), random=random.Random(42))
    cell.get_neighborhood()

    unpickled_cell = pickle.loads(pickle.dumps(cell))  # noqa: S301

    assert unpickled_cell.coordinate == cell.coordinate
    assert len(unpickled_cell.get_neighborhood()) == 0


def test_pickling_discrete_space_resets_neighborhood_caches():
    """Unpickling a space restores empty derived caches for every cell."""
    grid = OrthogonalMooreGrid((3, 3), torus=False, random=random.Random(42))

    # Warm both cache paths on every cell before serializing the space.
    for cell in grid._cells.values():
        _ = cell.neighborhood
        _ = cell.get_neighborhood(radius=2, include_center=True)

    restored_grid = pickle.loads(pickle.dumps(grid, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301

    # DiscreteSpace.__setstate__ reconnects cells and initializes their caches.
    for cell in restored_grid._cells.values():
        assert cell._neighborhood_cache == {}
        assert cell._neighborhood_radius1 is None

    center = restored_grid[(1, 1)]
    assert len(center.neighborhood) == 8
    assert center.neighborhood is center.neighborhood

    radius2 = center.get_neighborhood(radius=2, include_center=True)
    assert len(radius2) == 9
    assert center.get_neighborhood(radius=2, include_center=True) is radius2


@pytest.mark.parametrize(
    ("radius", "include_center"),
    [
        (1, False),
        (1, True),
        (2, False),
        (2, True),
        (3, False),
        (3, True),
    ],
)
def test_neighborhood_cache_is_reused_and_invalidated_for_each_query_key(
    radius: int, include_center: bool
):
    """The direct-neighborhood slot and dictionary keys are reused and invalidated."""
    cells = [Cell((i,), random=random.Random(42)) for i in range(4)]
    for left, right in itertools.pairwise(cells):
        left.connect(right)

    cell = cells[0]
    cached = cell.get_neighborhood(radius=radius, include_center=include_center)
    assert cell.get_neighborhood(radius=radius, include_center=include_center) is cached
    assert (cell in cached) is include_center

    if radius == 1 and not include_center:
        assert cell.neighborhood is cached

    cell.disconnect(cells[1])
    updated = cell.get_neighborhood(radius=radius, include_center=include_center)
    assert updated is not cached
    assert (cell in updated) is include_center
    assert cells[1] not in updated


def test_large_radius_neighborhood():
    """Test that get_neighborhood works with large radius values without RecursionError.

    This is a regression test for issue #3105:
    Cell.get_neighborhood() crashes with RecursionError for large radius values.

    The fix replaces recursive traversal with iterative BFS.
    """
    # Create a linear chain of 2000 cells (e.g., a highway, pipeline, or network path)
    cells = [Cell((i,), random=random.Random(42)) for i in range(2000)]

    # Connect them in a chain
    for i in range(len(cells) - 1):
        cells[i].connect(cells[i + 1])

    # This should NOT raise RecursionError (previously crashed at radius > 1000)
    neighbors = cells[0].get_neighborhood(radius=1500)

    # Verify we got the expected number of neighbors
    assert len(neighbors) == 1500


def test_large_radius_with_include_center():
    """Test include_center parameter with large radius values."""
    cells = [Cell((i,), random=random.Random(42)) for i in range(1500)]

    for i in range(len(cells) - 1):
        cells[i].connect(cells[i + 1])

    # With include_center=True
    neighbors_with_center = cells[0].get_neighborhood(radius=1200, include_center=True)

    # With include_center=False (default)
    neighbors_without_center = cells[0].get_neighborhood(
        radius=1200, include_center=False
    )

    # Center should add exactly 1 cell
    assert len(neighbors_with_center) == len(neighbors_without_center) + 1
    assert cells[0] in neighbors_with_center
    assert cells[0] not in neighbors_without_center


def test_radius_exceeds_reachable_cells():
    """Test that radius larger than reachable cells doesn't crash."""
    # Create a small chain of 100 cells
    cells = [Cell((i,), random=random.Random(42)) for i in range(100)]

    for i in range(len(cells) - 1):
        cells[i].connect(cells[i + 1])

    # Request radius much larger than chain length - should not crash
    neighbors = cells[0].get_neighborhood(radius=5000)

    # Should return all reachable cells (99, since we exclude center by default)
    assert len(neighbors) == 99


def test_network_missing_layout_node():
    """Test that Network raises a SpaceException when nodes are missing from the layout mapping."""
    g = nx.Graph()
    g.add_nodes_from([1, 2, 3])

    rng = random.Random(42)

    # Completely empty layout dictionary
    with pytest.raises(
        SpaceException, match="is missing from the provided layout dictionary"
    ):
        Network(g, layout={}, random=rng)

    # Partially missing layout dictionary
    partial_layout = {1: (0, 0), 2: (1, 1)}
    with pytest.raises(
        SpaceException, match="is missing from the provided layout dictionary"
    ):
        Network(g, layout=partial_layout, random=rng)


# Grid capacity tests — PR #3542
RNG = stdlib_random.Random(42)

# All concrete Grid subclasses parametrized so every test runs on each type.
GRID_FACTORIES = [
    pytest.param(
        lambda cap: OrthogonalMooreGrid((4, 4), torus=False, capacity=cap, random=RNG),
        id="OrthogonalMooreGrid",
    ),
    pytest.param(
        lambda cap: OrthogonalVonNeumannGrid(
            (4, 4), torus=False, capacity=cap, random=RNG
        ),
        id="OrthogonalVonNeumannGrid",
    ),
    pytest.param(
        lambda cap: HexGrid((4, 4), torus=False, capacity=cap, random=RNG),
        id="HexGrid",
    ),
]


def make_model() -> Model:
    """Return a freshly seeded Model instance."""
    return Model(rng=42)


def make_agent(model: Model) -> CellAgent:
    """Return a new CellAgent attached to model."""
    return CellAgent(model)


# ---------------------------------------------------------------------------
# Section 1 — CellFullException  (regression tests for Issue #3505)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_move_to_raises_when_cell_full(factory) -> None:
    """move_to must raise CellFullException once capacity=1 is occupied."""
    model = make_model()
    grid = factory(1)
    cell = grid._celllist[0]
    bob, julie = make_agent(model), make_agent(model)
    bob.move_to(cell)
    with pytest.raises(CellFullException):
        julie.move_to(cell)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_direct_cell_property_raises_when_full(factory) -> None:
    """Direct assignment ``agent.cell = <full cell>`` must also raise."""
    model = make_model()
    grid = factory(1)
    cell = grid._celllist[0]
    bob, julie = make_agent(model), make_agent(model)
    bob.cell = cell
    with pytest.raises(CellFullException):
        julie.cell = cell


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_capacity_2_allows_exactly_two_agents(factory) -> None:
    """capacity=2: two agents fit; a third must be rejected."""
    model = make_model()
    grid = factory(2)
    cell = grid._celllist[0]
    agents = [make_agent(model) for _ in range(3)]
    agents[0].move_to(cell)
    agents[1].move_to(cell)
    with pytest.raises(CellFullException):
        agents[2].move_to(cell)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_unlimited_capacity_never_raises(factory) -> None:
    """capacity=None: no CellFullException no matter how many agents enter."""
    model = make_model()
    grid = factory(None)
    cell = grid._celllist[0]
    for _ in range(20):
        make_agent(model).move_to(cell)
    assert len(cell._agents) == 20


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_vacating_agent_frees_capacity(factory) -> None:
    """After an agent leaves, the freed slot must accept a new occupant."""
    model = make_model()
    grid = factory(1)
    cell = grid._celllist[0]
    bob, julie = make_agent(model), make_agent(model)
    bob.move_to(cell)
    bob.cell = None
    julie.move_to(cell)
    assert julie in cell._agents


# ---------------------------------------------------------------------------
# Section 2 — available_cells property
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_available_cells_full_grid_all_returned(factory) -> None:
    """On a fresh (empty) grid every cell is available."""
    grid = factory(2)
    assert len(list(grid.cells_with_capacity)) == len(grid._celllist)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_available_cells_excludes_full_cell(factory) -> None:
    """A cell filled to capacity must not appear in available_cells."""
    model = make_model()
    grid = factory(1)
    cell = grid._celllist[0]
    make_agent(model).move_to(cell)
    available = list(grid.cells_with_capacity)
    assert cell not in available
    assert len(available) == len(grid._celllist) - 1


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_available_cells_includes_partially_filled_cell(factory) -> None:
    """A cell at capacity=3 holding 2 agents must still appear in available_cells."""
    model = make_model()
    grid = factory(3)
    cell = grid._celllist[0]
    for _ in range(2):
        make_agent(model).move_to(cell)
    assert cell in list(grid.cells_with_capacity)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_available_cells_unlimited_always_includes_cell(factory) -> None:
    """With capacity=None a cell is always available regardless of agent count."""
    model = make_model()
    grid = factory(None)
    cell = grid._celllist[0]
    for _ in range(50):
        make_agent(model).move_to(cell)
    assert cell in list(grid.cells_with_capacity)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_available_cells_recovers_after_agent_leaves(factory) -> None:
    """A full cell must re-appear in available_cells after an agent departs."""
    model = make_model()
    grid = factory(1)
    cell = grid._celllist[0]
    agent = make_agent(model)
    agent.move_to(cell)
    assert cell not in list(grid.cells_with_capacity)
    agent.cell = None
    assert cell in list(grid.cells_with_capacity)


# ---------------------------------------------------------------------------
# Section 3 — select_random_available_cell()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_select_random_available_cell_not_full(factory) -> None:
    """Returned cell must have remaining capacity."""
    model = make_model()
    grid = factory(2)
    half = len(grid._celllist) // 2
    for cell in grid._celllist[:half]:
        for _ in range(2):
            make_agent(model).move_to(cell)
    chosen = grid.select_random_cell_with_capacity()
    assert not chosen.is_full


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_select_random_available_cell_raises_when_all_full(factory) -> None:
    """IndexError must be raised when every cell is at capacity."""
    model = make_model()
    grid = factory(1)
    for cell in grid._celllist:
        make_agent(model).move_to(cell)
    with pytest.raises(IndexError, match="No available cells"):
        grid.select_random_cell_with_capacity()


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_select_random_available_cell_consistent_with_available_cells(factory) -> None:
    """Every result from select_random_available_cell must be in available_cells."""
    model = make_model()
    grid = factory(3)
    for cell in grid._celllist[::3]:
        for _ in range(2):
            make_agent(model).move_to(cell)
    available_set = set(grid.cells_with_capacity)
    for _ in range(30):
        chosen = grid.select_random_cell_with_capacity()
        assert chosen in available_set


def test_cell_is_full_with_capacity_none() -> None:
    """is_full must always be False for a cell with unlimited capacity."""
    cell = Cell(coordinate=(0, 0), capacity=None, random=RNG)
    assert not cell.is_full


def test_cell_is_full_transitions_correctly() -> None:
    """is_full must reflect the exact agent count vs capacity boundary."""
    model = make_model()
    cell = Cell(coordinate=(0, 0), capacity=2, random=RNG)
    a1, a2 = make_agent(model), make_agent(model)

    assert not cell.is_full  # 0 / 2
    cell.add_agent(a1)
    assert not cell.is_full  # 1 / 2
    cell.add_agent(a2)
    assert cell.is_full  # 2 / 2
    cell.remove_agent(a1)
    assert not cell.is_full  # 1 / 2


def test_cell_add_agent_raises_when_full() -> None:
    """add_agent must raise CellFullException directly, not silently overflow."""
    model = make_model()
    cell = Cell(coordinate=(0, 0), capacity=1, random=RNG)
    cell.add_agent(make_agent(model))
    with pytest.raises(CellFullException):
        cell.add_agent(make_agent(model))


def test_voronoi_default_no_capacity() -> None:
    """Default VoronoiGrid (capacity=None) leaves cells with None capacity."""
    centroids = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.5, 1.0], [0.0, 2.0], [1.0, 2.0]]
    grid = VoronoiGrid(centroids, random=random.Random(42))
    for cell in grid._cells.values():
        assert cell.capacity is None


def test_voronoi_int_capacity_applied_to_all_cells() -> None:
    """Integer capacity is applied uniformly to every cell."""
    centroids = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.5, 1.0], [0.0, 2.0], [1.0, 2.0]]
    grid = VoronoiGrid(centroids, capacity=5, random=random.Random(42))
    for cell in grid._cells.values():
        assert cell.capacity == 5


def test_voronoi_callable_capacity_derives_from_area() -> None:
    """A callable capacity is called per-cell with polygon area and must return int."""
    centroids = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.5, 1.0], [0.0, 2.0], [1.0, 2.0]]
    grid = VoronoiGrid(centroids, capacity=round_float, random=random.Random(42))
    for cell in grid._cells.values():
        assert cell.capacity is not None
        assert isinstance(cell.capacity, int)
        assert cell.capacity >= 0


def test_voronoi_callable_capacity_custom_function() -> None:
    """A custom callable capacity is applied correctly."""
    centroids = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.5, 1.0], [0.0, 2.0], [1.0, 2.0]]
    grid = VoronoiGrid(centroids, capacity=lambda area: 10, random=random.Random(42))
    for cell in grid._cells.values():
        assert cell.capacity == 10


def test_voronoi_int_capacity_enforced_at_runtime() -> None:
    """CellFullException fires when integer capacity is exceeded."""
    centroids = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [1.5, 1.0], [0.0, 2.0], [1.0, 2.0]]
    model = Model(rng=42)
    grid = VoronoiGrid(centroids, capacity=1, random=random.Random(42))
    cell = next(iter(grid._cells.values()))
    a1 = CellAgent(model)
    a2 = CellAgent(model)
    a1.move_to(cell)
    with pytest.raises(CellFullException):
        a2.move_to(cell)


_VORONOI_CENTROIDS = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.5, 1.0],
    [1.5, 1.0],
    [0.0, 2.0],
    [1.0, 2.0],
]


@pytest.mark.parametrize(
    "centroids",
    [
        [tuple(c) for c in _VORONOI_CENTROIDS],
        np.array(_VORONOI_CENTROIDS),
        list(np.array(_VORONOI_CENTROIDS)),
    ],
    ids=["list of tuples", "array", "list of arrays"],
)
def test_voronoi_accepts_any_sequence_of_points(centroids) -> None:
    """Tuples and NumPy arrays give the same grid as a list of lists."""
    reference = VoronoiGrid(_VORONOI_CENTROIDS, random=random.Random(42))
    grid = VoronoiGrid(centroids, random=random.Random(42))
    for i, cell in grid._cells.items():
        assert sorted(cell.connections) == sorted(reference._cells[i].connections)
        assert cell.area == pytest.approx(reference._cells[i].area)


def test_voronoi_leaves_the_callers_centroids_writeable() -> None:
    """The grid keeps a read-only copy of the centroids, not the caller's array."""
    centroids = np.array(_VORONOI_CENTROIDS, dtype=float)
    grid = VoronoiGrid(centroids, random=random.Random(42))
    centroids[0] = [99.0, 99.0]
    assert grid.centroids_coordinates[0].tolist() == _VORONOI_CENTROIDS[0]
    assert not grid.centroids_coordinates.flags.writeable


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_voronoi_centroids_remain_read_only(method) -> None:
    """Copying or pickling a grid preserves its read-only centroids."""
    grid = VoronoiGrid(_VORONOI_CENTROIDS, random=random.Random(42))
    if method == "deepcopy":
        restored = copy.deepcopy(grid)
    else:
        restored = pickle.loads(pickle.dumps(grid))  # noqa: S301

    assert restored.centroids_coordinates.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        restored.centroids_coordinates[0, 0] = 5.0


def test_voronoi_cell_positions_are_read_only_arrays() -> None:
    """Cell positions are float arrays that can't be changed in place, as on grids."""
    grid = VoronoiGrid(_VORONOI_CENTROIDS, random=random.Random(42))
    for i, cell in grid._cells.items():
        assert isinstance(cell.position, np.ndarray)
        assert cell.position.tolist() == _VORONOI_CENTROIDS[i]
        with pytest.raises(ValueError, match="read-only"):
            cell.position[0] = 5.0


@pytest.mark.parametrize("method", ["original", "deepcopy", "pickle"])
def test_grid_dimensions_are_read_only(method) -> None:
    """Dimensions are an immutable tuple so cells cannot desync from the grid."""
    grid = OrthogonalMooreGrid((4, 4), random=random.Random(42))
    if method == "deepcopy":
        grid = copy.deepcopy(grid)
    elif method == "pickle":
        grid = pickle.loads(pickle.dumps(grid))  # noqa: S301

    assert isinstance(grid.dimensions, tuple)
    assert grid.dimensions == (4, 4)
    with pytest.raises(TypeError):
        grid.dimensions[0] = 10
    assert len(grid.all_cells) == 16


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_voronoi_bounds_remain_read_only(method) -> None:
    """Copying or pickling a grid preserves its read-only bounds."""
    grid = VoronoiGrid(
        _VORONOI_CENTROIDS, random=random.Random(42), bounds=[[0, 2], [0, 2]]
    )
    assert not grid.bounds.flags.writeable
    if method == "deepcopy":
        restored = copy.deepcopy(grid)
    else:
        restored = pickle.loads(pickle.dumps(grid))  # noqa: S301

    assert restored.bounds.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        restored.bounds[0, 1] = 4.0


@pytest.mark.parametrize(
    ("centroids", "message"),
    [
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "two coordinates"),
        ([[0, 0], [1, 0], [0, 1, 1]], "homogeneous array"),
        ([["a", "b"], ["c", "d"]], "homogeneous array"),
        ([1, 2, 3], "sequence of points"),
    ],
)
def test_voronoi_rejects_centroids_that_are_not_points(centroids, message) -> None:
    """Centroids must be (x, y) points."""
    with pytest.raises(ValueError, match=message):
        VoronoiGrid(centroids, random=random.Random(42))


@pytest.mark.parametrize(
    ("capacity_function", "error"),
    [
        (lambda area: area, TypeError),  # a float
        (lambda area: True, TypeError),
        (lambda area: -1, ValueError),
    ],
    ids=["float", "bool", "negative"],
)
def test_voronoi_callable_capacity_is_checked(capacity_function, error) -> None:
    """A capacity computed from the area must be a valid capacity (#4101)."""
    with pytest.raises(error, match="capacity function returned"):
        VoronoiGrid(
            _VORONOI_CENTROIDS, capacity=capacity_function, random=random.Random(42)
        )


@pytest.mark.parametrize(
    ("capacity_function", "expected"),
    [(lambda area: np.int64(3), 3), (lambda area: None, None)],
    ids=["numpy integer", "no limit"],
)
def test_voronoi_callable_capacity_numpy_integer_or_none(
    capacity_function, expected
) -> None:
    """A computed capacity may be a NumPy integer, or None for no limit."""
    grid = VoronoiGrid(
        _VORONOI_CENTROIDS, capacity=capacity_function, random=random.Random(42)
    )
    for cell in grid._cells.values():
        assert cell.capacity == expected
        assert type(cell.capacity) is type(expected)


def test_voronoi_callable_capacity_never_reaches_cell_init() -> None:
    """A cell class only ever receives an int or None as capacity (#4101)."""
    passed_capacities = []

    class RecordingCell(VoronoiCell):
        def __init__(self, coordinate, position=None, capacity=None, random=None):
            passed_capacities.append(capacity)
            super().__init__(
                coordinate, position=position, capacity=capacity, random=random
            )

    grid = VoronoiGrid(
        _VORONOI_CENTROIDS,
        capacity=round_float,
        cell_klass=RecordingCell,
        random=random.Random(42),
    )
    assert len(passed_capacities) == len(_VORONOI_CENTROIDS)
    assert all(c is None or isinstance(c, int) for c in passed_capacities)
    for cell in grid._cells.values():
        assert cell.capacity == round_float(cell.area)


def test_cell_neighborhood_self_loop_bug_3885():
    """Verifying radius=1 neighborhood excludes self on self-connected cells when include_center=False (#3885)."""
    # 1. Torus Grid (1xN ring wrapping around)
    grid = OrthogonalVonNeumannGrid((5, 1), torus=True, random=random.Random(42))
    cell = grid._cells[(2, 0)]
    neighborhood = [
        c.coordinate for c in cell.get_neighborhood(radius=1, include_center=False)
    ]
    assert cell.coordinate not in neighborhood, (
        f"Cell {cell.coordinate} found in its own neighborhood!"
    )

    # 2. Network with a self-loop
    net = Network(nx.Graph([(0, 1), (1, 1), (1, 2)]), random=random.Random(42))
    net_cell = net._cells[1]
    net_neighborhood = [
        c.coordinate for c in net_cell.get_neighborhood(radius=1, include_center=False)
    ]
    assert net_cell.coordinate not in net_neighborhood, (
        f"Node {net_cell.coordinate} found in its own neighborhood!"
    )


def _spy_on_fallback_scan(monkeypatch):
    """Count calls made by the O(n) fallback (np.argwhere or np.flatnonzero)."""
    calls = []

    def wrap(real):
        def spy(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        return spy

    monkeypatch.setattr(np, "argwhere", wrap(np.argwhere))
    monkeypatch.setattr(np, "flatnonzero", wrap(np.flatnonzero))
    return calls


def test_select_random_empty_cell_no_scan_when_grid_has_room(monkeypatch):
    """With plenty of empty cells the O(n) fallback must (practically) never run.

    Half of the cells are empty, so all 50 probes missing has probability 0.5**50.
    This protects models such as Schelling (~20% empty) from paying for the scan.
    """
    model = Model()
    grid = OrthogonalMooreGrid((20, 20), random=model.random, capacity=1)
    for cell in list(grid.all_cells)[::2]:
        CellAgent(model).cell = cell

    calls = _spy_on_fallback_scan(monkeypatch)
    for _ in range(500):
        assert grid.select_random_empty_cell().is_empty
    assert not calls


def test_select_random_empty_cell_probe_budget_is_honoured(monkeypatch):
    """A probe budget of zero goes straight to the deterministic fallback."""
    model = Model()
    grid = OrthogonalMooreGrid((20, 20), random=model.random, capacity=1)
    for cell in list(grid.all_cells)[::2]:
        CellAgent(model).cell = cell
    monkeypatch.setattr(grid, "_MAX_RANDOM_PROBES", 0)

    calls = _spy_on_fallback_scan(monkeypatch)
    assert grid.select_random_empty_cell().is_empty
    assert len(calls) == 1


def test_add_connection_keeps_existing_neighbors():
    """A connection added at runtime must not replace a neighbor. See #4354."""
    grid = OrthogonalMooreGrid((5, 5), random=random.Random(42))
    cell, east, far = grid[2, 2], grid[2, 3], grid[0, 1]

    # (0, 1) is both the coordinate of far and the direction of east
    grid.add_connection(cell, far)

    assert cell.connections[(0, 1)] is far
    assert cell.connections[(2, 3)] is east
    assert len(cell.connections) == 9
    assert cell.directions[(0, 1)] is east
    assert far not in cell.directions.values()


def test_directions_follow_removed_and_added_connections():
    """Directions are rebuilt after connections change."""
    grid = OrthogonalVonNeumannGrid((5, 5), random=random.Random(42))
    cell, east = grid[2, 2], grid[2, 3]
    agent = CellAgent(Model(rng=42))
    agent.cell = cell
    assert cell.directions[(0, 1)] is east

    grid.remove_connection(cell, east)
    assert (0, 1) not in cell.directions
    with pytest.raises(ValueError):
        agent.move_relative((0, 1))

    grid.add_connection(cell, east)
    agent.move_relative((0, 1))
    assert agent.cell is east


def test_directions_on_small_torus():
    """On a torus of width 2, east and west lead to the same cell."""
    grid = OrthogonalVonNeumannGrid((2, 2), torus=True, random=random.Random(42))
    cell = grid[0, 0]

    assert len(cell.connections) == 2
    assert cell.directions[(0, 1)] is grid[0, 1]
    assert cell.directions[(0, -1)] is grid[0, 1]
    assert cell.directions[(1, 0)] is grid[1, 0]
    assert cell.directions[(-1, 0)] is grid[1, 0]


@pytest.mark.parametrize("torus", [False, True])
def test_hex_grid_directions_match_connections(torus):
    """Every connection of a hex grid has a direction."""
    grid = HexGrid((6, 6), torus=torus, random=random.Random(42))
    for cell in grid.all_cells:
        assert set(cell.directions.values()) == set(cell.connections.values())


def test_directions_are_rebuilt_after_pickle():
    """Directions refer to the restored cells, not to the original ones."""
    grid = OrthogonalMooreGrid((5, 5), torus=True, random=random.Random(42))
    assert grid[0, 0].directions[(0, -1)] is grid[0, 4]  # build before pickling

    for restored in (pickle.loads(pickle.dumps(grid)), copy.deepcopy(grid)):  # noqa: S301
        assert restored[0, 0].directions[(0, -1)] is restored[0, 4]


def test_cells_outside_a_grid_have_no_directions():
    """Only a cell in a grid has directions."""
    cells = [Cell((i,), random=random.Random(42)) for i in range(2)]
    cells[0].connect(cells[1])
    assert not hasattr(cells[0], "directions")
    assert not hasattr(GridCell((0, 0), random=random.Random(42)), "directions")

    network = Network(nx.path_graph(3), random=random.Random(42))
    agent = CellAgent(Model(rng=42))
    agent.cell = network[0]
    with pytest.raises(TypeError, match="needs a cell in a grid"):
        agent.move_relative(1)


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_grid_empties_matches_cell_selection(factory) -> None:
    """Grid.empties matches all_cells.select(is_empty) across occupancy states."""
    grid = factory(None)
    model = Model()
    all_cells = list(grid.all_cells)
    assert list(grid.empties) == all_cells

    a1 = CellAgent(model)
    a2 = CellAgent(model)
    a3 = CellAgent(model)
    a1.cell = all_cells[0]
    a2.cell = all_cells[0]
    a3.cell = all_cells[5]

    expected = list(grid.all_cells.select(lambda c: c.is_empty))
    assert list(grid.empties) == expected
    assert grid.empties.random is grid.random

    a1.cell = None
    assert list(grid.empties) == list(grid.all_cells.select(lambda c: c.is_empty))

    a2.cell = None
    a3.cell = None
    assert list(grid.empties) == all_cells

    agents = [CellAgent(model) for _ in all_cells]
    for agent, cell in zip(agents, all_cells):
        agent.cell = cell
    assert list(grid.empties) == []


def test_grid_empties_3d_and_pickle_roundtrip() -> None:
    """Grid.empties preserves cell order in 3D grids and after unpickling."""
    model = Model()
    grid = OrthogonalMooreGrid((2, 3, 4), torus=False, random=model.random)
    CellAgent(model).cell = grid[(0, 1, 2)]
    CellAgent(model).cell = grid[(1, 2, 0)]

    expected_coords = [c.coordinate for c in grid.all_cells if c.is_empty]
    assert [c.coordinate for c in grid.empties] == expected_coords

    restored = pickle.loads(pickle.dumps(grid))  # noqa: S301
    assert [c.coordinate for c in restored.empties] == expected_coords


def test_grid_empty_layer_tracks_multi_agent_transitions() -> None:
    """Empty layer and cell flags stay consistent across 0 <-> 1 <-> 2 agent counts."""
    model = Model()
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cell = grid[1, 1]
    a1 = CellAgent(model)
    a2 = CellAgent(model)

    assert cell.is_empty
    assert cell.empty
    assert bool(grid.empty[1, 1]) is True

    a1.cell = cell
    assert not cell.is_empty
    assert not cell.empty
    assert bool(grid.empty[1, 1]) is False

    a2.cell = cell
    assert not cell.is_empty
    assert not cell.empty
    assert bool(grid.empty[1, 1]) is False

    a1.cell = None
    assert not cell.is_empty
    assert not cell.empty
    assert bool(grid.empty[1, 1]) is False

    a2.cell = None
    assert cell.is_empty
    assert cell.empty
    assert bool(grid.empty[1, 1]) is True


def test_standalone_cell_empty_tracks_multi_agent_transitions() -> None:
    """Standalone Cell.empty and is_empty stay consistent across 0 <-> 1 <-> 2 agents."""
    model = Model()
    cell = Cell((0, 0), random=model.random)
    a1 = CellAgent(model)
    a2 = CellAgent(model)

    assert cell.is_empty
    assert cell.empty

    cell.add_agent(a1)
    assert not cell.is_empty
    assert not cell.empty

    cell.add_agent(a2)
    assert not cell.is_empty
    assert not cell.empty

    cell.remove_agent(a1)
    assert not cell.is_empty
    assert not cell.empty

    cell.remove_agent(a2)
    assert cell.is_empty
    assert cell.empty


_SPACE_FACTORIES = {
    "moore": lambda capacity: OrthogonalMooreGrid(
        (3, 3), capacity=capacity, random=random.Random(42)
    ),
    "hex": lambda capacity: HexGrid(
        (4, 4), capacity=capacity, random=random.Random(42)
    ),
    "network": lambda capacity: Network(
        nx.path_graph(3), capacity=capacity, random=random.Random(42)
    ),
    "voronoi": lambda capacity: VoronoiGrid(
        [[0, 0], [0, 1], [1, 0], [1, 1]], capacity=capacity, random=random.Random(42)
    ),
}


@pytest.mark.parametrize("space", _SPACE_FACTORIES)
@pytest.mark.parametrize(
    ("capacity", "expected"),
    [(3, 3), (np.int64(3), 3), (np.uint8(3), 3), (0, 0)],
)
def test_capacity_accepts_python_and_numpy_integers(space, capacity, expected):
    """Capacity may be a Python or NumPy integer, and cells get a plain Python int."""
    grid = _SPACE_FACTORIES[space](capacity)
    assert grid.capacity == expected
    assert type(grid.capacity) is type(expected)
    for cell in grid.all_cells:
        assert type(cell.capacity) is type(expected)


@pytest.mark.parametrize("space", _SPACE_FACTORIES)
@pytest.mark.parametrize(
    "capacity", [True, np.True_, "3", 2.0, 2.5, np.float32(2.0), math.inf]
)
def test_capacity_rejects_non_integers(space, capacity):
    """Capacity must be an integer or None, not a boolean or a float."""
    with pytest.raises(TypeError, match="capacity must be an integer, or None"):
        _SPACE_FACTORIES[space](capacity)


@pytest.mark.parametrize("space", _SPACE_FACTORIES)
def test_capacity_rejects_negative_values(space):
    """A negative capacity is meaningless."""
    with pytest.raises(ValueError, match="capacity must not be negative"):
        _SPACE_FACTORIES[space](-1)


@pytest.mark.parametrize(
    "cell_size", [np.float32(2.0), np.int64(2), [2.0, np.int64(2)], (2, np.float32(2))]
)
def test_cell_size_accepts_python_and_numpy_numbers(cell_size):
    """cell_size may be one number or one per dimension, Python or numpy."""
    grid = OrthogonalMooreGrid((3, 3), cell_size=cell_size, random=random.Random(42))
    assert grid.cell_size.tolist() == [2.0, 2.0]


@pytest.mark.parametrize("cell_size", [True, [2.0, True], ["2", 2.0]])
def test_cell_size_rejects_non_numbers(cell_size):
    """cell_size must be numbers, not booleans or strings."""
    with pytest.raises(TypeError, match="cell_size must be an integer or float"):
        OrthogonalMooreGrid((3, 3), cell_size=cell_size, random=random.Random(42))


def test_cell_collection_select_falsey_callable():
    """A falsey callable must not be treated as an absent filter."""

    class CellFilter:
        def __init__(self, coordinates):
            self.coordinates = set(coordinates)

        def __len__(self):
            return len(self.coordinates)

        def __call__(self, cell):
            return cell.coordinate in self.coordinates

    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    collection = grid.all_cells

    cell_filter = CellFilter([])

    assert not cell_filter
    assert len(collection.select(cell_filter)) == 0
    assert len(collection.select()) == 9


@pytest.mark.parametrize("include_center", [False, True])
@pytest.mark.parametrize("radius", [2, 3, 10])
def test_neighborhood_bfs_preserves_order(radius, include_center):
    """BFS preserves discovery order and live agent-list references."""
    model = Model(rng=42)
    a, b, c, d, e, f = (Cell((i,), random=model.random) for i in range(6))

    a._connect_one_way(a)
    a._connect_one_way(b)
    a._connect_one_way(c)
    a._connect_one_way(b)  # connecting again keeps a single connection

    b._connect_one_way(d)
    c._connect_one_way(d)
    c._connect_one_way(e)
    d._connect_one_way(a)
    e._connect_one_way(f)
    f._connect_one_way(b)

    expected = [b, c, d, e]
    if radius >= 3:
        expected.append(f)
    if include_center:
        expected.append(a)

    neighborhood = a._neighborhood(radius, include_center)

    assert list(neighborhood) == expected
    assert all(neighborhood[cell] is cell._agents for cell in expected)

    agent = CellAgent(model)
    agent.cell = d

    assert neighborhood[d] == [agent]


@pytest.mark.parametrize(
    "grid_class",
    [OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid],
)
@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize("include_center", [False, True])
def test_neighborhood_bfs_reaches_all_cells(grid_class, torus, include_center):
    """Large-radius BFS visits every reachable cell exactly once."""
    grid = grid_class((6, 6), torus=torus, random=random.Random(42))
    center = grid[(0, 0)]

    neighborhood = center._neighborhood(radius=20, include_center=include_center)

    expected = set(grid.all_cells)
    if not include_center:
        expected.remove(center)

    assert set(neighborhood) == expected
    assert len(neighborhood) == len(expected)
    assert all(neighborhood[cell] is cell._agents for cell in expected)


@pytest.mark.parametrize("include_center", [False, True])
def test_neighborhood_bfs_custom_cell_equality(include_center):
    """Preserve traversal behavior for cells with custom equality."""

    class CoordinateCell(Cell):
        """Cell whose equality depends on its coordinate."""

        def __eq__(self, other):
            """Compare cells by coordinate."""
            if not isinstance(other, CoordinateCell):
                return NotImplemented
            return self.coordinate == other.coordinate

        def __hash__(self):
            """Hash cells by coordinate."""
            return hash(self.coordinate)

    center = CoordinateCell((0,))
    assert center != Cell((0,))
    equivalent_center = CoordinateCell((0,))
    b = CoordinateCell((1,))
    c = CoordinateCell((2,))
    d = CoordinateCell((3,))

    # Connections are keyed by coordinate, so a cell can have at most one
    # neighbor per coordinate. A neighbor equal to the center is still left out.
    center.connect(equivalent_center)
    center.connect(b)

    equivalent_center.connect(c)
    b.connect(d)

    expected = [b, c, d]
    if include_center:
        expected.append(center)

    neighborhood = center._neighborhood(2, include_center)

    assert len(neighborhood) == len(expected)
    assert all(
        actual is wanted for actual, wanted in zip(neighborhood, expected, strict=True)
    )
    assert all(neighborhood[cell] is cell._agents for cell in expected)


def test_cell_collection_warns_without_random():
    """CellCollection warns when no random generator is given."""
    with pytest.warns(UserWarning):
        CellCollection([])


def test_cell_collection_repr():
    """The repr shows the class name and its cells."""
    collection = CellCollection([], random=random.Random(1))
    assert repr(collection) == "CellCollection({})"


CONNECTED_SPACES = {
    "moore": lambda: OrthogonalMooreGrid((4, 4), random=random.Random(42)),
    "von_neumann": lambda: OrthogonalVonNeumannGrid((4, 4), random=random.Random(42)),
    "hex": lambda: HexGrid((4, 4), random=random.Random(42)),
    "voronoi": lambda: VoronoiGrid(
        np.random.default_rng(42).random((12, 2)), random=random.Random(42)
    ),
    "network": lambda: Network(nx.cycle_graph(6), random=random.Random(42)),
}


def _pick_cells(space):
    """Return a cell, one of its neighbors, and a cell it isn't connected to."""
    cell = next(iter(space))
    near = next(iter(cell.connections.values()))
    far = next(c for c in space if c is not cell and c not in cell.neighborhood)
    return cell, near, far


@pytest.mark.parametrize("kind", CONNECTED_SPACES)
def test_connections_go_both_ways(kind):
    """Adding and removing a connection changes both cells, and larger radii too."""
    space = CONNECTED_SPACES[kind]()
    for cell in space:
        assert all(cell in other.neighborhood for other in cell.neighborhood)

    cell, near, far = _pick_cells(space)
    cell.get_neighborhood(radius=2)
    space.remove_connection(cell, near)
    assert near not in cell.neighborhood
    assert cell not in near.neighborhood

    space.add_connection(cell, far)
    assert far in cell.neighborhood
    assert cell in far.neighborhood
    assert set(far.neighborhood) - {cell} <= set(cell.get_neighborhood(radius=2))

    space.remove_connection(far, cell)  # the order of the cells doesn't matter
    assert far not in cell.neighborhood
    assert cell not in far.neighborhood


@pytest.mark.parametrize("kind", CONNECTED_SPACES)
def test_removing_a_missing_connection_changes_nothing(kind):
    """It raises, and all cells keep their connections."""
    space = CONNECTED_SPACES[kind]()
    cell, _, far = _pick_cells(space)
    before = {c: dict(c.connections) for c in space}
    with pytest.raises(ConnectionMissingException):
        space.remove_connection(cell, far)
    assert {c: c.connections for c in space} == before


@pytest.mark.parametrize("kind", [*CONNECTED_SPACES, "directed"])
def test_a_cell_cannot_be_connected_to_itself(kind):
    """It isn't one of its own neighbors, so such a connection has no meaning."""
    if kind == "directed":
        space = Network(nx.DiGraph([(0, 1)]), random=random.Random(42))
    else:
        space = CONNECTED_SPACES[kind]()
    cell = next(iter(space))
    with pytest.raises(ValueError, match="can't be connected to itself"):
        space.add_connection(cell, cell)
    assert cell.coordinate not in cell.connections
    if isinstance(space, Network):
        assert not space.G.has_edge(cell.coordinate, cell.coordinate)


def test_connect_and_disconnect_cells_directly():
    """The methods of a cell also work in both directions."""
    a, b = (Cell((i,), random=random.Random(42)) for i in range(2))
    with pytest.raises(ValueError, match="can't be connected to itself"):
        a.connect(a)

    a.connect(b)
    assert (a.connections, b.connections) == ({(1,): b}, {(0,): a})
    b.disconnect(a)
    assert (a.connections, b.connections) == ({}, {})

    # a space of your own can have one-way connections
    a._connect_one_way(b)
    b.disconnect(a)
    assert a.connections == {}


@pytest.mark.parametrize("graph", [nx.Graph([(0, 1)]), nx.DiGraph([(0, 1)])])
def test_network_cells_are_connected_by_the_network(graph):
    """A cell can't change the graph, so it raises and says what to use."""
    network = Network(graph, random=random.Random(42))
    with pytest.raises(TypeError, match="add_connection of the network"):
        network[1].connect(network[0])
    with pytest.raises(TypeError, match="remove_connection of the network"):
        network[0].disconnect(network[1])
    assert network[0].connections == {1: network[1]}


def test_directed_network_connects_one_way():
    """Only the direction of the edge is added and removed."""
    network = Network(nx.DiGraph([(0, 1), (1, 0)]), random=random.Random(42))
    network.remove_connection(network[0], network[1])
    assert network[1] not in network[0].neighborhood
    assert network[0] in network[1].neighborhood
    assert list(network.G.edges) == [(1, 0)]

    with pytest.raises(ConnectionMissingException):
        network.remove_connection(network[0], network[1])
    network.add_connection(network[0], network[1])
    assert network[1] in network[0].neighborhood
    assert set(network.G.edges) == {(0, 1), (1, 0)}


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.DiGraph])
def test_self_loop_of_the_graph_can_be_removed(graph_type):
    """A graph can come with one, and removing it also updates the graph (#4220)."""
    network = Network(graph_type([(0, 0), (0, 1)]), random=random.Random(42))
    network.remove_connection(network[0], network[0])
    assert list(network.G.edges) == [(0, 1)]
    assert network[0].connections == {1: network[1]}


def test_removed_connection_blocks_movement():
    """A wall between two cells of a grid stops an agent from both sides."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    agent = Grid2DMovingAgent(Model(rng=42))
    grid.remove_connection(grid[1, 1], grid[1, 2])
    for start, direction in (((1, 1), "north"), ((1, 2), "south")):
        agent.cell = grid[start]
        with pytest.raises(ValueError, match="No cell in direction"):
            agent.move(direction)

    grid.add_connection(grid[1, 1], grid[1, 2])
    agent.move("south")
    assert agent.cell is grid[1, 1]


def test_torus_with_one_cell_in_a_dimension():
    """Moving around such a torus still ends in the same cell."""
    grid = OrthogonalMooreGrid((3, 1), torus=True, random=random.Random(42))
    agent = Grid2DMovingAgent(Model(rng=42))
    agent.cell = grid[1, 0]
    agent.move("north")
    assert agent.cell is grid[1, 0]
    assert set(grid[1, 0].neighborhood) == {grid[0, 0], grid[2, 0]}
