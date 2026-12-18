"""Test the spatial lookups and physical positioning of different discrete spaces."""

import copy
import math
import pickle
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
    # the position of a grid cell is its center
    np.testing.assert_array_equal(cell.position, [5.5, 5.5])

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


def test_grid_upper_edge_belongs_to_last_cell():
    """A bounded grid includes its upper edge, like ContinuousSpace."""
    grid = OrthogonalMooreGrid((10, 10), torus=False, random=random.Random(42))
    assert grid.find_nearest_cell([10.0, 10.0]).coordinate == (9, 9)
    assert grid.find_nearest_cell([0.0, 10.0]).coordinate == (0, 9)

    scaled = OrthogonalMooreGrid((5, 5), cell_size=2.0, random=random.Random(42))
    assert scaled.find_nearest_cell([10.0, 3.0]).coordinate == (4, 1)


@pytest.mark.parametrize(
    ("n", "width", "origin"),
    [(49, 1.0, 0.0), (98, 1.0, 0.1), (49, 1.0, -1.0), (161, 1.0, 0.0)],
)
def test_grid_upper_edge_survives_rounding(n, width, origin):
    """The upper edge belongs to the grid when n * (width / n) rounds below width."""
    grid = OrthogonalMooreGrid(
        (n, n), cell_size=width / n, origin=(origin, origin), random=random.Random(42)
    )
    edge = origin + width
    assert grid.find_nearest_cell([edge, edge]).coordinate == (n - 1, n - 1)
    with pytest.raises(ValueError):
        grid.find_nearest_cell([edge + 1e-6, edge])


def test_grid_upper_edge_with_large_origin():
    """A large origin preserves the exact upper edge but excludes the next float."""
    grid = OrthogonalMooreGrid(
        (10, 12), origin=(0.0, 5_000_000.0), cell_size=0.1, random=random.Random(42)
    )
    edge = grid.origin[1] + grid.height * grid.cell_size[1]
    assert grid.find_nearest_cell([0.25, edge]).coordinate == (2, 11)
    with pytest.raises(ValueError, match="outside grid bounds"):
        grid.find_nearest_cell([0.25, math.nextafter(edge, math.inf)])


@pytest.mark.parametrize(
    ("dimensions", "cell_size", "origin", "pos", "expected"),
    [
        # (3 * 0.7) / 0.7 rounds down below 3, so it must still wrap to cell 0.
        ((3, 3), (0.7, 1.0), (0.0, 0.0), [3 * 0.7, 0.5], (0, 0)),
        (
            (3, 3),
            (0.7, 1.0),
            (0.0, 0.0),
            np.array([math.nextafter(3 * 0.7, -math.inf), 0.5]),
            (2, 0),
        ),
        # (7.0 - eps) / 0.7 rounds up to 10.0, so wrapped == 0 must pull back to 9.
        (
            (10, 2),
            (0.7, 1.0),
            (0.0, 0.0),
            [math.nextafter(10 * 0.7, -math.inf), 0.5],
            (9, 0),
        ),
        # Negative periods, multiple periods, non-zero origins, and 1/49 cell sizes.
        ((3, 3), 0.7, (0.0, 0.0), [-3 * 0.7, -1e-17], (0, 2)),
        ((3, 3), 0.7, (0.0, 0.0), [math.nextafter(-3 * 0.7, -math.inf), 0.5], (2, 0)),
        (
            (3, 3),
            0.7,
            (0.1, 5_000_000.0),
            [0.1 + 3 * 0.7, 5_000_000.0 + 3 * 0.7],
            (0, 0),
        ),
        (
            (3, 3),
            0.7,
            (0.1, 5_000_000.0),
            [
                math.nextafter(0.1 + 3 * 0.7, -math.inf),
                math.nextafter(5_000_000.0 + 3 * 0.7, -math.inf),
            ],
            (2, 2),
        ),
        ((49, 2), (1 / 49, 1.0), (0.0, 0.0), [49 * (1 / 49), 0.5], (0, 0)),
        (
            (49, 2),
            (1 / 49, 1.0),
            (0.0, 0.0),
            [math.nextafter(49 * (1 / 49), -math.inf), 0.5],
            (48, 0),
        ),
        (
            (3, 3),
            0.7,
            (0.0, 0.0),
            [100 * (3 * 0.7), math.nextafter(100 * (3 * 0.7), -math.inf)],
            (0, 2),
        ),
        # Single-cell axis always resolves to index 0 across boundaries.
        ((1, 3), 0.7, (0.0, 0.0), [0.7, -1e-17], (0, 2)),
    ],
)
def test_torus_grid_period_boundaries(dimensions, cell_size, origin, pos, expected):
    """Torus grid lookups honor exact period boundaries across float rounding."""
    grid = OrthogonalMooreGrid(
        dimensions,
        cell_size=cell_size,
        origin=origin,
        torus=True,
        random=random.Random(42),
    )
    assert grid.find_nearest_cell(pos).coordinate == expected


@pytest.mark.parametrize(
    ("cell_size", "origin"),
    [(1.0, None), (2.0, None), (1 / 3, None), ((0.5, 4.0), (-10.0, 7.5))],
)
def test_grid_cell_size_and_origin(cell_size, origin):
    """Cell positions are centers in the grid's coordinates and round-trip exactly."""
    grid = OrthogonalMooreGrid(
        (6, 4), cell_size=cell_size, origin=origin, random=random.Random(42)
    )
    size = np.broadcast_to(np.asarray(cell_size, dtype=float), (2,))
    offset = np.zeros(2) if origin is None else np.asarray(origin)

    for cell in grid.all_cells:
        expected = (np.asarray(cell.coordinate) + 0.5) * size + offset
        np.testing.assert_allclose(cell.position, expected)
        assert grid.find_nearest_cell(cell.position) is cell
        # any point inside the cell, including its lower corner, maps to it
        corner = np.asarray(cell.coordinate) * size + offset
        assert grid.find_nearest_cell(corner + size * 0.999) is cell
        assert grid.find_nearest_cell(corner) is cell


def test_grid_cell_size_validation():
    """cell_size and origin must match the dimensions, and sizes must be positive."""
    with pytest.raises(ValueError):
        OrthogonalMooreGrid((3, 3), cell_size=(1.0,), random=random.Random(42))
    with pytest.raises(ValueError):
        OrthogonalMooreGrid((3, 3), origin=(0.0, 0.0, 0.0), random=random.Random(42))
    with pytest.raises(ValueError):
        OrthogonalMooreGrid((3, 3), cell_size=0, random=random.Random(42))
    # numpy scalars count as a single number
    for size in (np.int64(2), np.float32(2.0)):
        grid = OrthogonalMooreGrid((3, 3), cell_size=size, random=random.Random(42))
        np.testing.assert_array_equal(grid.cell_size, [2.0, 2.0])


def test_grids_share_coordinates():
    """A fine and a coarse grid over the same area agree on what lies where."""
    ground = OrthogonalMooreGrid((50, 50), cell_size=2.0, random=random.Random(42))
    soil = OrthogonalMooreGrid((5, 5), cell_size=20.0, random=random.Random(42))

    for cell in ground.all_cells:
        coarse = soil.find_nearest_cell(cell.position)
        assert coarse.coordinate == tuple(c // 10 for c in cell.coordinate)


def test_grid_cell_position_is_read_only():
    """The cached center of a grid cell cannot be changed in place."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    with pytest.raises(ValueError):
        grid._cells[(1, 1)].position[0] = 9.0
    # and so are the cell size and origin it is computed from
    with pytest.raises(ValueError):
        grid.cell_size[0] = 2.0
    with pytest.raises(ValueError):
        grid.origin[0] = 1.0
    with pytest.raises(AttributeError):
        grid.cell_size = np.array([2.0, 2.0])
    with pytest.raises(AttributeError):
        grid.origin = np.array([1.0, 1.0])


@pytest.mark.parametrize(
    "make_space",
    [
        lambda: OrthogonalMooreGrid((5, 5), random=random.Random(1)),
        lambda: HexGrid((5, 5), random=random.Random(1)),
        lambda: Network(nx.grid_2d_graph(5, 5), random=random.Random(1)),
        lambda: VoronoiGrid([(0, 0), (4, 1), (1, 4), (4, 4)], random=random.Random(1)),
    ],
    ids=["orthogonal", "hex", "network", "voronoi"],
)
@pytest.mark.parametrize("method", ["original", "deepcopy", "pickle"])
def test_cell_position_cannot_be_changed(make_space, method):
    """No space lets a cell move away from where its KD-tree has it (#4588)."""
    space = make_space()
    # Orthogonal grids cache cell centers on first access.
    assert not next(iter(space.all_cells)).position.flags.writeable
    if method == "deepcopy":
        space = copy.deepcopy(space)
    elif method == "pickle":
        space = pickle.loads(pickle.dumps(space))  # noqa: S301

    for cell in space.all_cells:
        assert cell.position.flags.writeable is False
        before = cell.position.copy()
        with pytest.raises(ValueError):
            cell.position[:] = before + 1.0
        with pytest.raises(AttributeError):
            cell.position = before + 1.0
        np.testing.assert_array_equal(cell.position, before)
        assert space.find_nearest_cell(cell.position) is cell


def test_cell_given_position_is_stored_as_read_only_floats():
    """A position passed to a cell is a float array that can't be changed in place."""
    cell = Cell((0, 0), position=[1, 2])
    assert cell.position.dtype == np.float64
    np.testing.assert_array_equal(cell.position, [1.0, 2.0])
    with pytest.raises(ValueError):
        cell.position[0] = 5.0


@pytest.mark.parametrize("method", ["copy", "deepcopy", "pickle"])
def test_single_cell_position_stays_read_only(method):
    """Copying or pickling a single cell keeps its position read-only."""
    cell = Cell((0, 0), position=[1, 2])
    if method == "copy":
        restored = copy.copy(cell)
    elif method == "deepcopy":
        restored = copy.deepcopy(cell)
    else:
        restored = pickle.loads(pickle.dumps(cell))  # noqa: S301

    assert restored.position.flags.writeable is False
    with pytest.raises(ValueError):
        restored.position[0] = 5.0
    np.testing.assert_array_equal(restored.position, [1.0, 2.0])


def test_cell_position_is_a_copy_of_the_given_array():
    """A cell neither freezes the caller's array nor moves when the caller changes it."""
    position = np.array([1.0, 2.0])
    points = np.array([[0.0, 0.0], [5.0, 5.0]])
    cell = Cell((0, 0), position=position)
    row_cells = [Cell(i, position=point) for i, point in enumerate(points)]

    position[0] = 3.0
    points += 10.0

    np.testing.assert_array_equal(cell.position, [1.0, 2.0])
    np.testing.assert_array_equal(row_cells[0].position, [0.0, 0.0])
    np.testing.assert_array_equal(row_cells[1].position, [5.0, 5.0])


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


def test_grid_mapping_survives_pickle():
    """Cell positions of an unpickled grid are still the centers, after two rounds."""
    grid = OrthogonalMooreGrid(
        (5, 5), cell_size=2.0, origin=(-5.0, 0.0), random=random.Random(42)
    )
    restored = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(grid))))  # noqa: S301

    # (3, 3) was never read before pickling, so its position is computed afterwards
    np.testing.assert_array_equal(restored[3, 3].position, [2.0, 7.0])
    for cell in restored.all_cells:
        assert restored.find_nearest_cell(cell.position) is cell
    assert not restored.cell_size.flags.writeable
    assert not restored.origin.flags.writeable


def test_network_lookups():
    """Test Network spatial vs topological modes and dynamic KD-Tree updates."""
    G = nx.Graph()  # noqa: N806
    G.add_node(0)
    G.add_node(1)

    with pytest.raises(TypeError):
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
