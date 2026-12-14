"""Test the spatial lookups and physical positioning of different discrete spaces."""

import math
import random
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from mesa.discrete_space import (
    Cell,
    HexGrid,
    Network,
    OrthogonalMooreGrid,
    VoronoiGrid,
)


def test_grid_lookups():
    """Test OrthogonalGrid positioning and nearest cell lookups."""
    grid = OrthogonalMooreGrid((10, 10), torus=False, random=random.Random(42))

    cell = grid._cells[(5, 5)]
    np.testing.assert_array_equal(cell.position, [5, 5])

    found_cell = grid.find_nearest_cell([5.2, 5.8])
    assert found_cell.coordinate == (5, 5)

    found_cell = grid.find_nearest_cell([0.1, 0.1])
    assert found_cell.coordinate == (0, 0)

    with pytest.raises(ValueError):
        grid.find_nearest_cell([-1, 5])
    with pytest.raises(ValueError):
        grid.find_nearest_cell([10.1, 5])

    torus_grid = OrthogonalMooreGrid((10, 10), torus=True, random=random.Random(42))

    cell = torus_grid.find_nearest_cell([-0.5, 5])
    assert cell.coordinate == (9, 5)

    cell = torus_grid.find_nearest_cell([10.5, 5])
    assert cell.coordinate == (0, 5)


def test_hex_grid_lookups():
    """Test HexGrid Pointy-Topped positioning, KD-Tree, and Torus math."""
    grid = HexGrid((4, 4), torus=False, random=random.Random(42))

    for cell in grid.all_cells:
        pos = cell.position
        found_cell = grid.find_nearest_cell(pos)
        assert cell == found_cell

    # Specific Geometry Checks (Even-R Pointy-Topped, even rows shifted right)
    cell_0_0 = grid._cells[(0, 0)]
    np.testing.assert_array_almost_equal(cell_0_0.position, [math.sqrt(3) * 0.5, 0.0])

    cell_1_0 = grid._cells[(1, 0)]
    np.testing.assert_array_almost_equal(cell_1_0.position, [math.sqrt(3) * 1.5, 0.0])

    cell_0_1 = grid._cells[(0, 1)]
    np.testing.assert_array_almost_equal(cell_0_1.position, [0.0, 1.5])

    torus_hex = HexGrid((4, 4), torus=True, random=random.Random(42))
    width_px = 4 * math.sqrt(3)

    wrapped_cell = torus_hex.find_nearest_cell([-0.1, 0])
    expected_wrapped_cell = torus_hex.find_nearest_cell([width_px - 0.1, 0])
    assert wrapped_cell == expected_wrapped_cell

    # The exact upper edge still belongs to the last cell, including on
    # shifted odd rows.
    assert grid.find_nearest_cell([width_px, 1.5]).coordinate == (3, 1)
    assert grid.find_nearest_cell([width_px, 5.5]).coordinate == (3, 3)

    # A bounded HexGrid raises outside its physical extents, like the
    # orthogonal grids, instead of returning the closest edge cell.
    height_px = 4 * 1.5
    for outside in (
        [-100.0, -100.0],
        [1000.0, 2.0],
        [-1.0, 2.0],
        [2.0, -1.1],
        [width_px + 0.1, 2.0],
        [2.0, height_px],
    ):
        with pytest.raises(ValueError, match="outside grid bounds"):
            grid.find_nearest_cell(outside)

    # The left edge of the shifted odd rows counts as inside, within the
    # same tolerance as the upper edge.
    assert grid.find_nearest_cell([-math.sqrt(3) / 2 - 1e-12, 1.5]).coordinate == (
        0,
        1,
    )

    # A single row has no shifted odd row, so its left edge is x = 0.
    single_row = HexGrid((4, 1), torus=False, random=random.Random(42))
    with pytest.raises(ValueError, match="outside grid bounds"):
        single_row.find_nearest_cell([-0.5, 0.0])

    # Positions that are not 2D are refused.
    for wrong_shape in ([1.0], [1.0, 1.0, 1.0]):
        with pytest.raises(ValueError):
            grid.find_nearest_cell(wrong_shape)


@pytest.mark.parametrize("dimensions", [(5, 5), (4, 7)])
def test_hex_grid_finds_cell_at_points_inside_edge_cells(dimensions):
    """Every point inside a hexagon, including the edge ones, finds that cell."""
    grid = HexGrid(dimensions, torus=False, random=random.Random(42))

    for cell in grid.all_cells:
        for k in range(6):
            angle = math.radians(30 + 60 * k)
            point = cell.position + 0.95 * np.array([math.cos(angle), math.sin(angle)])
            assert grid.find_nearest_cell(point) is cell


@pytest.mark.parametrize("torus", [False, True])
def test_hex_grid_positions_match_connections(torus):
    """Hexagons that touch (centres sqrt(3) apart) must be connected cells."""
    grid = HexGrid((6, 4), torus=torus, random=random.Random(42))

    for cell in grid.all_cells:
        touching = {
            other
            for other in grid.all_cells
            if other is not cell
            and math.isclose(
                np.linalg.norm(other.position - cell.position), math.sqrt(3)
            )
        }
        connected = set(cell.connections.values())
        if torus:
            # wrapped connections are not drawn next to each other
            assert touching <= connected
        else:
            assert touching == connected


def test_hex_grid_torus_nearest_cell():
    """The nearest cell on a toroidal HexGrid can lie across an edge."""
    width, height = 4, 6
    grid = HexGrid((width, height), torus=True, random=random.Random(42))
    period = np.array([width * math.sqrt(3), height * 1.5])
    positions = np.array([cell.position for cell in grid.all_cells])
    rng = np.random.default_rng(42)

    for point in rng.uniform(-period, 2 * period, size=(200, 2)):
        wrapped = point % period
        # Distance to every cell, taking the shortest way around the torus.
        delta = np.abs(positions - wrapped)
        delta = np.minimum(delta, period - delta)
        distances = np.hypot(delta[:, 0], delta[:, 1])
        found = grid.find_nearest_cell(point)
        assert distances[list(grid.all_cells).index(found)] == pytest.approx(
            distances.min()
        )


def test_voronoi_lookups():
    """Test VoronoiGrid positioning and KD-Tree lookups."""
    centroids = [(10, 10), (20, 10), (50, 50)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    cell_0 = grid._cells[0]
    np.testing.assert_array_equal(cell_0.position, [10, 10])

    assert grid.find_nearest_cell([10, 10]) == cell_0

    assert grid.find_nearest_cell([12, 10]) == grid._cells[0]
    assert grid.find_nearest_cell([18, 10]) == grid._cells[1]
    assert grid.find_nearest_cell([40, 40]) == grid._cells[2]


def test_voronoi_remove_cell_updates_kdtree():
    """Removing a cell should update the KDTree and prevent KeyError (#3984)."""
    centroids = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    cell_to_remove = grid._cells[0]
    grid.remove_cell(cell_to_remove)

    assert grid._kdtree_dirty is True

    # Query near the removed cell's position; should return nearest remaining cell without KeyError
    nearest = grid.find_nearest_cell([0.05, 0.05])
    assert nearest != cell_to_remove
    assert nearest in grid.all_cells
    assert grid._kdtree_dirty is False


def test_voronoi_lazy_rebuild_deferred_until_query():
    """VoronoiGrid KDTree rebuild should be deferred until nearest-cell query."""
    centroids = [(0.0, 0.0), (10.0, 0.0)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    with patch.object(
        grid, "_rebuild_kdtree", wraps=grid._rebuild_kdtree
    ) as rebuild_spy:
        new_cell = Cell(
            coordinate=99, position=np.array([100.0, 100.0]), random=random.Random(42)
        )
        grid.add_cell(new_cell)

        assert grid._kdtree_dirty is True
        assert rebuild_spy.call_count == 0

        found = grid.find_nearest_cell([101.0, 101.0])
        assert found.coordinate == 99
        assert rebuild_spy.call_count == 1
        assert grid._kdtree_dirty is False


def test_voronoi_lazy_rebuild_batches_mutations_to_single_rebuild():
    """Multiple VoronoiGrid mutations should trigger a single rebuild at first query."""
    centroids = [(0.0, 0.0), (10.0, 0.0)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    with patch.object(
        grid, "_rebuild_kdtree", wraps=grid._rebuild_kdtree
    ) as rebuild_spy:
        cell_a = Cell(
            coordinate=99, position=np.array([100.0, 100.0]), random=random.Random(42)
        )
        cell_b = Cell(
            coordinate=100,
            position=np.array([200.0, 200.0]),
            random=random.Random(42),
        )
        grid.add_cell(cell_a)
        grid.add_cell(cell_b)
        grid.remove_cell(cell_a)

        assert grid._kdtree_dirty is True
        assert rebuild_spy.call_count == 0

        found = grid.find_nearest_cell([201.0, 201.0])
        assert found.coordinate == 100
        assert rebuild_spy.call_count == 1
        assert grid._kdtree_dirty is False


def test_voronoi_empty_grid_raises_value_error():
    """Querying an empty VoronoiGrid should raise ValueError."""
    centroids = [(0.0, 0.0), (10.0, 0.0)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    for cell in list(grid._cells.values()):
        grid.remove_cell(cell)

    with pytest.raises(ValueError, match="No cells found in VoronoiGrid"):
        grid.find_nearest_cell([0.0, 0.0])


def test_voronoi_non_spatial_cell_mutation_does_not_dirty_kdtree():
    """Mutating non-spatial cells should not mark KDTree dirty."""
    centroids = [(0.0, 0.0), (10.0, 0.0)]
    grid = VoronoiGrid(centroids, random=random.Random(42))

    with patch.object(
        grid, "_rebuild_kdtree", wraps=grid._rebuild_kdtree
    ) as rebuild_spy:
        non_spatial = Cell(coordinate=999, position=None, random=random.Random(42))
        grid.add_cell(non_spatial)
        grid.remove_cell(non_spatial)

        assert grid._kdtree_dirty is False
        assert rebuild_spy.call_count == 0

        # Query should not trigger rebuild because no spatial mutation happened.
        _ = grid.find_nearest_cell([1.0, 0.0])
        assert rebuild_spy.call_count == 0


def test_network_lookups():
    """Test Network spatial vs topological modes and dynamic KD-Tree updates."""
    G = nx.Graph()  # noqa: N806
    G.add_node(0)
    G.add_node(1)

    with pytest.raises(ValueError):
        _ = Network(G, layout=[], random=random.Random(42))

    layout_dict = {0: (0, 0), 1: (10, 0)}
    net = Network(G, layout=layout_dict, random=random.Random(42))

    # Test spatial cell position
    cell_0 = net._cells[0]
    np.testing.assert_array_equal(cell_0.position, [0, 0])

    assert net.find_nearest_cell([1, 1]) == cell_0
    assert net.find_nearest_cell([9, 1]) == net._cells[1]

    new_cell = Cell(
        coordinate=99, position=np.array([100, 100]), random=random.Random(42)
    )
    net.add_cell(new_cell)

    assert net.find_nearest_cell([101, 101]).coordinate == 99

    net.remove_cell(new_cell)
    assert net.find_nearest_cell([101, 101]).coordinate != 99

    G_for_layout = nx.path_graph(3)  # noqa: N806
    net_layout = Network(
        G_for_layout, layout=nx.spring_layout, random=random.Random(42)
    )
    assert net_layout._cells[0].position is not None
    assert net_layout.find_nearest_cell([0, 0]) is not None

    # Test Pure Topological Network
    G_for_topo = nx.path_graph(3)  # noqa: N806
    net_topo = Network(G_for_topo, layout=None, random=random.Random(42))

    np.testing.assert_equal(net_topo._cells[0].position, 0.0)

    # Should fail for pure topological network
    with pytest.raises(ValueError):
        net_topo.find_nearest_cell([0, 0])


def test_network_lazy_rebuild_deferred_until_query():
    """KDTree rebuild should be deferred until nearest-cell query."""
    G = nx.Graph()  # noqa: N806
    G.add_nodes_from([0, 1])
    net = Network(G, layout={0: (0, 0), 1: (10, 0)}, random=random.Random(42))

    with patch.object(net, "_rebuild_kdtree", wraps=net._rebuild_kdtree) as rebuild_spy:
        new_cell = Cell(
            coordinate=99, position=np.array([100, 100]), random=random.Random(42)
        )
        net.add_cell(new_cell)

        assert net._kdtree_dirty is True
        assert rebuild_spy.call_count == 0

        found = net.find_nearest_cell([101, 101])
        assert found.coordinate == 99
        assert rebuild_spy.call_count == 1
        assert net._kdtree_dirty is False


def test_network_lazy_rebuild_batches_mutations_to_single_rebuild():
    """Multiple mutations should trigger a single rebuild at first query."""
    G = nx.Graph()  # noqa: N806
    G.add_nodes_from([0, 1])
    net = Network(G, layout={0: (0, 0), 1: (10, 0)}, random=random.Random(42))

    with patch.object(net, "_rebuild_kdtree", wraps=net._rebuild_kdtree) as rebuild_spy:
        cell_a = Cell(
            coordinate=99, position=np.array([100, 100]), random=random.Random(42)
        )
        cell_b = Cell(
            coordinate=100, position=np.array([200, 200]), random=random.Random(42)
        )
        net.add_cell(cell_a)
        net.add_cell(cell_b)
        net.remove_cell(cell_a)

        assert net._kdtree_dirty is True
        assert rebuild_spy.call_count == 0

        found = net.find_nearest_cell([201, 201])
        assert found.coordinate == 100
        assert rebuild_spy.call_count == 1
        assert net._kdtree_dirty is False


def test_network_non_spatial_cell_mutation_does_not_dirty_kdtree():
    """Mutating non-spatial cells should not mark KDTree dirty."""
    G = nx.Graph()  # noqa: N806
    G.add_nodes_from([0, 1])
    net = Network(G, layout={0: (0, 0), 1: (10, 0)}, random=random.Random(42))

    with patch.object(net, "_rebuild_kdtree", wraps=net._rebuild_kdtree) as rebuild_spy:
        non_spatial = Cell(coordinate=999, position=None, random=random.Random(42))
        net.add_cell(non_spatial)
        net.remove_cell(non_spatial)

        assert net._kdtree_dirty is False
        assert rebuild_spy.call_count == 0

        # Query should not trigger rebuild because no spatial mutation happened.
        _ = net.find_nearest_cell([1, 0])
        assert rebuild_spy.call_count == 0


def test_all_spaces():
    """Test that all spaces adhere to the DiscreteSpace interface."""
    spaces = [
        OrthogonalMooreGrid((5, 5), random=random.Random(42)),
        HexGrid((4, 4), random=random.Random(42)),
        VoronoiGrid([(0, 0), (10, 10)], random=random.Random(42)),
        Network(nx.path_graph(3), layout=nx.spring_layout, random=random.Random(42)),
    ]

    for space in spaces:
        cell = space.select_random_empty_cell()
        pos = cell.position
        assert isinstance(pos, (np.ndarray, list, tuple))

        found_cell = space.find_nearest_cell(pos)
        assert cell == found_cell
