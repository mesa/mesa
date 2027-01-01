"""Test cell spaces."""

import copy
import gc
import itertools
import math
import pickle
import random
import random as stdlib_random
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
from mesa.experimental.continuous_space import ContinuousSpace


@pytest.mark.parametrize("torus", [False, True])
@pytest.mark.parametrize(
    ("grid_class", "dimensions"),
    [
        (OrthogonalVonNeumannGrid, (4, 5)),
        (OrthogonalVonNeumannGrid, (3, 4, 5)),
        (OrthogonalMooreGrid, (10,)),
        (OrthogonalMooreGrid, (4, 5)),
        (OrthogonalMooreGrid, (3, 4, 5)),
        (OrthogonalMooreGrid, (3, 3, 3, 4)),
    ],
)
def test_orthogonal_grid_connections(grid_class, dimensions, torus):
    """Every cell is connected to exactly the cells that are one step away."""
    grid = grid_class(dimensions, torus=torus, random=random.Random(42))
    coordinates = list(np.ndindex(*dimensions))
    assert [cell.coordinate for cell in grid] == coordinates

    combine = max if grid_class is OrthogonalMooreGrid else sum
    for cell in grid:
        expected = set()
        for other in coordinates:
            steps = [abs(a - b) for a, b in zip(cell.coordinate, other)]
            if torus:
                steps = [min(s, n - s) for s, n in zip(steps, dimensions)]
            if combine(steps) == 1:
                expected.add(other)
        assert set(cell.connections) == expected
        assert all(cell.connections[other] is grid[other] for other in expected)

    with pytest.raises(AttributeError):  # because of __slots__
        cell.a = 5

        # fmt: on

        # fmt: on

        # fmt: on


@pytest.mark.parametrize(
    ("grid_class", "start", "sizes"),
    [
        (OrthogonalVonNeumannGrid, (0, 0), [2, 5, 9]),
        (OrthogonalMooreGrid, (0, 0), [3, 8, 15]),
        (HexGrid, (0, 0), [3, 7, 13]),
        (HexGrid, (1, 0), [4, 10, 17]),
    ],
)
def test_neighborhood_sizes(grid_class, start, sizes):
    """The neighborhood grows with the radius, which has to be at least 1."""
    cell = grid_class((10, 10), random=random.Random(42))[start]
    assert [len(cell.get_neighborhood(radius=r)) for r in (1, 2, 3)] == sizes
    assert len(cell.neighborhood) == sizes[0]
    with pytest.raises(ValueError):
        cell.get_neighborhood(radius=0)

    # networkgrid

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

    with pytest.raises(CellMissingException):
        grid.remove_cell(NetworkCell(5, random=random.Random(42)))


@pytest.mark.parametrize(
    ("make_space", "coordinate", "missing"),
    [
        (lambda: OrthogonalMooreGrid((3, 3), random=random.Random(42)), (2, 2), (3, 3)),
        (lambda: Network(nx.path_graph(3), random=random.Random(42)), 2, 3),
    ],
)
def test_space_contains(make_space, coordinate, missing):
    """A space contains its own cells and their coordinates."""
    space = make_space()
    assert coordinate in space
    assert space[coordinate] in space
    assert missing not in space
    assert make_space()[coordinate] not in space  # the same place in another space


def test_network_directed_connections():
    """add_connection and remove_connection on a directed Network are one-way."""
    grid = Network(nx.DiGraph([(0, 1)]), random=random.Random(42))
    cell = NetworkCell(2, position=(1, 1), random=random.Random(42))
    grid.add_cell(cell)

    grid.add_connection(grid._cells[0], cell)
    assert list(grid.G.edges) == [(0, 1), (0, 2)]
    assert _connected_to(grid._cells[0]) == {1, 2}
    assert _connected_to(cell) == set()

    # removing it keeps the connection in the other direction
    grid.add_connection(cell, grid._cells[0])
    grid.remove_connection(grid._cells[0], cell)
    assert list(grid.G.edges) == [(0, 1), (2, 0)]
    assert _connected_to(grid._cells[0]) == {1}
    assert _connected_to(cell) == {0}


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.DiGraph])
def test_network_owns_its_graph(graph_type):
    """The graph only changes along with the cells, also in a copy."""
    graph = graph_type([(2, 1), (0, 1), (0, 2)])
    original = Network(graph, random=random.Random(42))
    # a copy of a NetworkX graph can have the neighbors in another order
    for node in graph:
        assert list(original[node].connections) == list(graph[node])

    graph.add_edge(3, 4)
    for network in (original, copy.deepcopy(original)):
        view = network.G
        assert 3 not in view
        for change in (
            lambda: view.add_node(5),  # noqa: B023
            lambda: view.remove_edge(0, 1),  # noqa: B023
        ):
            with pytest.raises(nx.NetworkXError, match="Frozen"):
                change()
        with pytest.raises(AttributeError):
            network.G = graph

        network.add_cell(NetworkCell(5, position=(1, 1)), kind="station")
        network.add_connection(network[0], network[5], weight=2)
        network.remove_connection(network[0], network[1])
        network.remove_cell(network[2])
        assert dict(view.nodes(data=True)) == {1: {}, 0: {}, 5: {"kind": "station"}}
        assert list(view.edges(data=True)) == [(0, 5, {"weight": 2})]
        assert _connected_to(network[0]) == {5}

        view.edges[0, 5]["weight"] = 3  # attributes can change
        network.add_connection(network[0], network[5], line="red")
        assert view.edges[0, 5] == {"weight": 3, "line": "red"}


@pytest.mark.parametrize("directed", [False, True])
def test_network_refuses_graphs_it_cannot_represent(directed):
    """The message says how to solve it, and that works."""
    multi = nx.MultiDiGraph if directed else nx.MultiGraph
    simple = nx.DiGraph if directed else nx.Graph
    graph = multi([(0, 1), (0, 1), (1, 1)])
    with pytest.raises(ValueError, match=rf"networkx\.{simple.__name__}\(G\)"):
        Network(graph, random=random.Random(42))

    graph = simple(graph)
    with pytest.raises(ValueError, match=r"on 1 of its nodes, such as 1\..*selfloop"):
        Network(graph, random=random.Random(42))

    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    network = Network(graph, random=random.Random(42))
    with pytest.raises(ValueError, match="can't be connected to itself"):
        network.add_connection(network[0], network[0])
    assert list(network.G.edges) == [(0, 1)]


def test_network_cells_are_connected_by_the_network():
    """A cell can't change the graph, so it says which method to use."""
    network = Network(nx.path_graph(2), random=random.Random(42))
    with pytest.raises(TypeError, match="Use add_connection"):
        network[0].connect(network[1])
    with pytest.raises(TypeError, match="Use remove_connection"):
        network[0].disconnect(network[1])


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


@pytest.mark.parametrize("scale", [1.0, 1e-9])
def test_voronoigrid_clipped_neighbors_across_scales(scale):
    """Cell 1 separates cells 0 and 2 in both nanometers and meters."""
    points = np.array([[0, 0], [10, 9.25], [20, 0]]) * scale
    grid = VoronoiGrid(points, random=random.Random(42))
    assert sorted(grid._cells[0].connections) == [1]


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


@pytest.mark.parametrize(
    "dimensions",
    [[], (0,), (-1, 5), ("a", 5), (True, 2), (np.bool_(True), 2), (np.int64(0), 2)],
)
def test_grid_rejects_invalid_dimensions(dimensions):
    """Dimensions are positive integers, and a boolean is not one."""
    with pytest.raises(
        ValueError, match="Dimensions must be a list of positive integers"
    ):
        OrthogonalMooreGrid(dimensions, random=random.Random(42))


def test_grid_rejects_an_invalid_torus():
    """A non-empty string would otherwise count as True."""
    with pytest.raises(TypeError, match="Torus must be a boolean"):
        OrthogonalMooreGrid((5, 5), torus="true", random=random.Random(42))


@pytest.mark.parametrize("grid_class", [OrthogonalMooreGrid, HexGrid])
@pytest.mark.parametrize("dimensions", [(np.int64(3), np.int32(2)), np.array([3, 2])])
def test_grid_accepts_numpy_integer_dimensions(grid_class, dimensions):
    """Grid dimensions accept NumPy integers and are stored as Python int tuples."""
    grid = grid_class(dimensions, random=random.Random(42))
    assert grid.dimensions == (3, 2)
    assert all(type(dim) is int for dim in grid.dimensions)
    assert (grid.width, grid.height) == (3, 2)


def test_agents_property():
    """Test agents property for Discrete Spaces."""
    n = 10
    m = 20
    rng = 42
    G = nx.gnm_random_graph(n, m, seed=rng)  # noqa: N806
    grid = Network(G, random=random.Random(42))

    model = Model()
    for i in range(8):
        CellAgent(model).cell = grid._cells[i]

    cell = grid.select_random_empty_cell()
    assert cell.coordinate in {8, 9}
    assert {cell.coordinate for cell in grid.empties} == {8, 9}

    assert len(grid.agents) == 8

    for i, j in enumerate(sorted(grid.agents.get("unique_id"))):
        assert (i + 1) == j  # unique_id starts from 1


def test_cell():
    """Test Cell class."""
    cell1 = Cell((1,), capacity=None, random=random.Random())
    cell2 = Cell((2,), capacity=None, random=random.Random())

    # connecting changes both cells, and doing it again changes nothing
    cell1.connect(cell2)
    cell2.connect(cell1)
    assert cell1.connections == {(2,): cell2}
    assert cell2.connections == {(1,): cell1}

    # a cell is not its own neighbor, and doesn't replace one at the same coordinate
    with pytest.raises(ValueError, match="can't be connected to itself"):
        cell1.connect(cell1)
    twin = Cell((2,), capacity=None, random=random.Random())
    for first, second in ((cell1, twin), (twin, cell1)):
        with pytest.raises(ValueError, match="already connected to another cell"):
            first.connect(second)
    assert cell1.connections == {(2,): cell2}
    assert twin.connections == {}

    # disconnecting changes both cells as well, and raises if they aren't connected
    cell1.disconnect(cell2)
    assert cell1.connections == cell2.connections == {}
    with pytest.raises(ConnectionMissingException):
        cell1.disconnect(cell2)

    # adding and removing an agent
    model = Model()
    agent = CellAgent(model)

    agent.cell = cell1
    assert agent in cell1.agents
    assert cell1.agents is not cell1._agents  # changing the list doesn't matter

    agent.cell = None
    assert agent not in cell1.agents

    with pytest.raises(AgentMissingException):
        cell1._remove_agent(agent)

    cell1 = Cell((1,), capacity=1, random=random.Random())
    CellAgent(model).cell = cell1
    assert cell1.is_full

    with pytest.raises(CellFullException):
        CellAgent(model).cell = cell1

    # Test capacity=0 (no agents allowed)
    cell_zero = Cell((1,), capacity=0, random=random.Random())
    with pytest.raises(CellFullException):
        CellAgent(model).cell = cell_zero
    assert cell_zero.empty is True
    assert cell_zero.is_empty is True


def test_agents_only_enter_a_cell_through_the_agent():
    """Otherwise the agent wouldn't know its cell, and could end up in two cells."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((2, 2), random=model.random)
    agent = CellAgent(model)
    agent.cell = grid[0, 0]
    for change in (grid[1, 1].add_agent, grid[0, 0].remove_agent):
        with pytest.raises(TypeError, match=r"agent\.cell = cell"):
            change(agent)
    assert grid[0, 0].agents == [agent]
    assert grid[1, 1].agents == []


@pytest.mark.parametrize("name", ["add_agent", "remove_agent"])
def test_cell_class_cannot_override_add_or_remove_agent(name):
    """Mesa wouldn't call it, so a rule in it would silently do nothing."""
    with pytest.raises(TypeError, match=f"Pavement can't define {name}"):
        type("Pavement", (GridCell,), {name: lambda self, agent: None})


def test_agent_can_check_a_cell_on_every_move():
    """This is the replacement for a cell with its own add_agent."""

    class Pavement(GridCell):
        def check_entry(self, agent):
            if self.agents:
                raise ValueError("The pavement is full.")

    class Walker(CellAgent):
        @property
        def cell(self):
            return super().cell

        @cell.setter
        def cell(self, cell):
            if cell is not None and cell is not self.cell:
                cell.check_entry(self)
            CellAgent.cell.fset(self, cell)

    model = Model(rng=42)
    grid = OrthogonalMooreGrid((2, 2), random=model.random, cell_klass=Pavement)
    first, second = Walker(model), Walker(model)
    first.cell, second.cell = grid[0, 0], grid[0, 1]
    for move in (
        lambda: setattr(second, "cell", grid[0, 0]),
        lambda: second.move_to(grid[0, 0]),
        lambda: second.move_relative((0, -1)),
    ):
        with pytest.raises(ValueError, match="full"):
            move()
        assert second.cell is grid[0, 1]
    first.remove()
    second.move_to(grid[0, 0])
    assert grid[0, 0].agents == [second]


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
    CellAgent(model).cell = cells[0]
    CellAgent(model).cell = cells[3]
    CellAgent(model).cell = cells[7]
    agents = collection.agents
    assert len(list(agents)) == 3

    agent = collection.select_random_agent()
    assert agent in set(collection.agents)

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


def test_cell_collection_is_a_sequence():
    """Cells have a position, and the random functions of Python accept a collection."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cells = list(grid)
    collection = grid.all_cells

    assert collection[0] is cells[0]
    assert collection[-1] is cells[-1]
    assert collection[1:3] == tuple(cells[1:3])
    with pytest.raises(IndexError):
        collection[9]

    assert cells[4] in collection
    assert grid[1, 1] not in grid[1, 1].neighborhood
    assert model.random.choice(collection) in cells
    assert len(model.random.sample(collection, 3)) == 3


def test_create_agents_with_a_cell_collection():
    """Each agent gets its own cell, as with any other sequence."""

    class Patch(CellAgent):
        def __init__(self, model, cell):
            super().__init__(model)
            self.cell = cell

    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    patches = Patch.create_agents(model, 9, cell=grid.all_cells)
    assert patches.get("cell") == list(grid)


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

    assert collection.agents == supplied_agents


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
    """A collection can be empty from the start, or after selecting cells."""
    rng = random.Random(42)
    empty = CellCollection([], random=rng)
    cells = CellCollection([Cell((i,), random=rng) for i in range(10)], random=rng)
    for collection in (
        empty,
        empty.select(lambda cell: True),
        cells.select(lambda cell: False),
        cells.select(lambda cell: False, at_most=5),
    ):
        assert len(collection) == 0
        assert list(collection.cells) == list(collection.agents) == []


def test_cell_collection_select_preserves_mapping():
    """Selecting cells preserves their supplied agent lists."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    first, second = grid[0, 0], grid[0, 1]
    agents = [CellAgent(model) for _ in range(3)]
    for agent, cell in zip(agents, (first, first, second)):
        agent.cell = cell
    collection = CellCollection(
        {first: [agents[0]], second: [agents[2]]}, random=model.random
    )

    for selected in (
        collection.select(lambda cell: cell is first),
        collection.select(at_most=1),
    ):
        assert selected.cells == (first,)
        assert selected.agents == [agents[0]]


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
    assert grid._read_only_layers == {"empty"}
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
    with pytest.raises(KeyError, match="No property_layer named 'sugar'"):
        grid.remove_property_layer("sugar")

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
        agent = CellAgent(Model(rng=42))
        agent.cell = restored[2, 2]
        assert not restored.empty[2, 2], label
        agent.cell = None
        assert grid.empty[2, 2], label

        # and the restored grid can be pickled again
        twice = pickle.loads(pickle.dumps(restored))  # noqa: S301
        assert twice._cells[(1, 1)].temperature == 99.0, label
        assert twice._cells[(1, 1)].sugar == 4.0, label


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


@pytest.mark.parametrize("distance", [0, 1])
def test_move_in_an_invalid_direction_raises(distance):
    """Also for a distance of 0, and for a direction that the grid doesn't have."""
    model = Model()
    agent = Grid2DMovingAgent(model)
    agent.cell = OrthogonalVonNeumannGrid((10, 10), random=model.random)[4, 4]
    hex_agent = HexGridMovingAgent(model)
    hex_agent.cell = HexGrid((10, 10), random=model.random)[4, 4]

    with pytest.raises(ValueError, match="Invalid direction"):
        agent.move("back", distance=distance)
    with pytest.raises(ValueError, match="Invalid hex direction"):
        hex_agent.move("back", distance=distance)
    with pytest.raises(ValueError):
        agent.move("upright")
    hex_agent.move("w", distance=0)
    assert hex_agent.cell.coordinate == (4, 4)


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


@pytest.mark.parametrize(
    "make_space",
    [
        lambda: OrthogonalMooreGrid((100, 100), random=random.Random(42)),
        lambda: HexGrid((100, 100), random=random.Random(42)),
        lambda: Network(nx.gnm_random_graph(10, 20, seed=42), random=random.Random(42)),
    ],
)
def test_copying_discrete_spaces(make_space):
    """A large space can be copied without too much recursion (#2373)."""
    space = make_space()
    for original, copied in zip(space, copy.deepcopy(space), strict=True):
        assert copied.coordinate == original.coordinate
        assert list(copied.connections) == list(original.connections)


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


def test_select_random_empty_cell_on_full_grid_raises():
    """A full grid has no empty cell, and used to search for one forever."""
    model = Model()
    grid = OrthogonalMooreGrid((2, 2), random=model.random)
    for cell in grid:
        CellAgent(model).cell = cell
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
            agent.cell = cell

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


def test_radius1_cache_survives_while_radius2_is_invalidated():
    """A remote edge change invalidates radius>1 caches but preserves radius=1 caches."""
    network = Network(nx.path_graph(4), random=random.Random(42))
    r1_zero = network[0].neighborhood
    r2_zero = network[0].get_neighborhood(radius=2)
    assert set(r2_zero) == {network[1], network[2]}

    network.add_connection(network[1], network[3])

    assert network[0].neighborhood is r1_zero
    updated_r2 = network[0].get_neighborhood(radius=2)
    assert updated_r2 is not r2_zero
    assert set(updated_r2) == {network[1], network[2], network[3]}


def test_radius1_cache_invalidation_on_grid_cell():
    """GridCell invalidates its own radius=1 cache even when _cells_with_cache is empty."""
    grid = OrthogonalMooreGrid((4, 4), torus=False, random=random.Random(42))
    c00 = grid[(0, 0)]
    c01 = grid[(0, 1)]
    c33 = grid[(3, 3)]

    r1_00 = c00.neighborhood
    r1_00_center = c00.get_neighborhood(radius=1, include_center=True)
    r1_33 = c33.neighborhood
    assert len(grid.cell_klass._cells_with_cache) == 0

    grid.remove_connection(c00, c01)

    assert c00.neighborhood is not r1_00
    assert c01 not in c00.neighborhood
    assert c01 not in c00.get_neighborhood(radius=1, include_center=True)
    assert c00.get_neighborhood(radius=1, include_center=True) is not r1_00_center
    assert c33.neighborhood is r1_33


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
    """A large radius gives no RecursionError (#3105), and may pass the last cell."""
    cells = [Cell((i,), random=random.Random(42)) for i in range(2000)]
    for left, right in itertools.pairwise(cells):
        left.connect(right)

    assert set(cells[0].get_neighborhood(radius=1500)) == set(cells[1:1501])
    with_center = cells[0].get_neighborhood(radius=5000, include_center=True)
    assert set(with_center) == set(cells)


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


@pytest.mark.parametrize("factory", GRID_FACTORIES)
def test_grid_capacity(factory):
    """A full cell refuses agents and has no capacity, until an agent leaves."""
    model = Model(rng=42)
    grid = factory(2)
    cell = grid[0, 0]
    first, second, third = (CellAgent(model) for _ in range(3))

    first.move_to(cell)
    assert list(grid.cells_with_capacity) == list(grid)
    second.cell = cell
    with pytest.raises(CellFullException):
        third.move_to(cell)
    with pytest.raises(CellFullException):
        third.cell = cell
    assert third.cell is None
    assert list(grid.cells_with_capacity) == list(grid)[1:]

    first.cell = None
    assert cell in list(grid.cells_with_capacity)
    third.move_to(cell)
    assert cell.agents == [second, third]


def test_grid_without_a_capacity():
    """Any number of agents fits in a cell."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((2, 2), random=model.random)
    for _ in range(20):
        CellAgent(model).cell = grid[0, 0]
    assert len(grid[0, 0].agents) == 20
    assert grid[0, 0].is_full is False
    assert list(grid.cells_with_capacity) == list(grid)


def test_select_random_cell_with_capacity():
    """Only cells with room left are selected, and a full grid raises."""
    model = Model(rng=42)
    grid = OrthogonalMooreGrid((4, 4), capacity=1, random=model.random)
    *others, a, b = grid
    for cell in others:
        CellAgent(model).cell = cell
    assert {grid.select_random_cell_with_capacity() for _ in range(30)} == {a, b}

    for cell in (a, b):
        CellAgent(model).cell = cell
    with pytest.raises(IndexError, match="No available cells"):
        grid.select_random_cell_with_capacity()


def test_cell_is_full_transitions_correctly() -> None:
    """is_full must reflect the exact agent count vs capacity boundary."""
    model = make_model()
    cell = Cell(coordinate=(0, 0), capacity=2, random=RNG)
    a1, a2 = make_agent(model), make_agent(model)

    assert not cell.is_full  # 0 / 2
    a1.cell = cell
    assert not cell.is_full  # 1 / 2
    a2.cell = cell
    assert cell.is_full  # 2 / 2
    a1.cell = None
    assert not cell.is_full  # 1 / 2


@pytest.mark.parametrize("capacity", [None, 5, round_float])
def test_voronoi_capacity(capacity):
    """The capacity is the same for all cells, or calculated from the area of each."""
    grid = VoronoiGrid(
        [[0.0, 0.0], [10.0, 0.0], [5.0, 12.0], [15.0, 20.0]],
        capacity=capacity,
        random=random.Random(42),
    )
    for cell in grid:
        expected = capacity(cell.area) if callable(capacity) else capacity
        assert cell.capacity == expected
    if callable(capacity):
        assert len({cell.capacity for cell in grid}) > 1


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
    # Torus Grid (1xN ring wrapping around)
    grid = OrthogonalVonNeumannGrid((5, 1), torus=True, random=random.Random(42))
    cell = grid._cells[(2, 0)]
    neighborhood = [
        c.coordinate for c in cell.get_neighborhood(radius=1, include_center=False)
    ]
    assert cell.coordinate not in neighborhood, (
        f"Cell {cell.coordinate} found in its own neighborhood!"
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
    """A probe budget of zero goes straight to the scan, which finds the last cell."""
    model = Model()
    grid = OrthogonalMooreGrid((20, 20), random=model.random)
    last = grid[13, 7]
    for cell in grid:
        if cell is not last:
            CellAgent(model).cell = cell
    monkeypatch.setattr(grid, "_MAX_RANDOM_PROBES", 0)

    calls = _spy_on_fallback_scan(monkeypatch)
    assert grid.select_random_empty_cell() is last
    assert len(calls) == 1
    grid._try_random = False
    assert grid.select_random_empty_cell() is last
    assert len(calls) == 2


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
    """Directions and neighborhoods are rebuilt after connections change."""
    grid = OrthogonalVonNeumannGrid((5, 5), random=random.Random(42))
    cell, east = grid[2, 2], grid[2, 3]
    agent = CellAgent(Model(rng=42))
    agent.cell = cell
    assert cell.directions[(0, 1)] is east
    assert east in cell.neighborhood

    grid.remove_connection(cell, east)
    assert (0, 1) not in cell.directions
    assert east not in cell.neighborhood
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


@pytest.mark.parametrize("in_grid", [True, False])
def test_empty_follows_the_number_of_agents(in_grid):
    """A cell with two agents is only empty after both have left."""
    model = Model()
    grid = OrthogonalMooreGrid((3, 3), random=model.random)
    cell = grid[1, 1] if in_grid else Cell((0, 0), random=model.random)
    first, second = CellAgent(model), CellAgent(model)
    assert cell.empty == cell.is_empty == True  # noqa: E712

    for agent, place, empty in (
        (first, cell, False),
        (second, cell, False),
        (first, None, False),
        (second, None, True),
    ):
        agent.cell = place
        assert cell.empty == cell.is_empty == empty
        assert not in_grid or grid.empty[1, 1] == empty


def test_empty_is_read_only():
    """Changing it would hide a cell from ``empties``, also in a copy of the grid."""
    grid = OrthogonalMooreGrid((3, 3), random=random.Random(42))
    for space in (grid, copy.deepcopy(grid), pickle.loads(pickle.dumps(grid))):  # noqa: S301
        with pytest.raises(AttributeError, match="no setter"):
            space[1, 1].empty = False
        with pytest.raises(ValueError, match="read-only"):
            space.empty[1, 1] = False
        assert len(space.empties) == 9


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


@pytest.mark.parametrize("grid_class", [OrthogonalMooreGrid, OrthogonalVonNeumannGrid])
@pytest.mark.parametrize("torus", [True, False])
@pytest.mark.parametrize(
    ("bounds", "cell_size", "dimensions"),
    [
        ([[-50, 50], [0, 100]], 2, [50, 50]),
        ([[-50, 50], [10, 40]], (5, 10), [20, 3]),
        ([[0, 100], [0, 100]], 100 / 3, [3, 3]),
        ([[0, 1], [0.3, 0.9]], 0.1, [10, 6]),
        ([[0, 4], [0, 4], [-2, 0]], 1, [4, 4, 2]),
    ],
)
def test_grid_covering_a_continuous_space(
    grid_class, torus, bounds, cell_size, dimensions
):
    """The grid has the bounds and torus of the space, and a cell for every point."""
    space = ContinuousSpace(bounds, torus=torus, random=random.Random(42))
    grid = grid_class.covering(space, cell_size, capacity=3, random=space.random)

    assert type(grid) is grid_class
    assert grid.dimensions == tuple(dimensions)
    assert grid.torus is torus
    assert grid.capacity == 3
    assert grid.random is space.random
    np.testing.assert_allclose(grid.cell_size, cell_size)
    np.testing.assert_array_equal(grid.origin, space.dimensions[:, 0])

    # Every point of the space is in a cell, also on the outer edge
    for corner in itertools.product(*bounds):
        grid.find_nearest_cell(np.array(corner, dtype=float))
    points = np.random.default_rng(42).uniform(*space.dimensions.T, (50, space.ndims))
    for point in points:
        distance = np.abs(grid.find_nearest_cell(point).position - point)
        assert np.all(distance <= grid.cell_size / 2 + 1e-9)


def test_grid_covering_torus_seam():
    """Rounded cell edges and both ends of a periodic axis land in the right cell."""
    space = ContinuousSpace([(0, 100), (0, 10)], torus=True, random=random.Random(42))
    grid = OrthogonalMooreGrid.covering(space, (100 / 11, 5), random=space.random)
    point = space.calculate_point_towards((99, 2), (100, 2), 1)

    assert grid.find_nearest_cell(point).coordinate == (0, 0)
    assert grid.find_nearest_cell((0, 2)).coordinate == (0, 0)
    for i in range(11):
        assert grid.find_nearest_cell((i * 100 / 11, 2)).coordinate == (i, 0)


@pytest.mark.parametrize("cell_size", [30, 200, 0, -10, np.inf, (10, np.nan)])
def test_grid_covering_needs_a_whole_number_of_cells(cell_size):
    """The bounds or the cell size aren't changed silently to make the cells fit."""
    space = ContinuousSpace([[0, 100], [0, 50]], random=random.Random(42))
    with pytest.raises(ValueError, match="A space of 100 by 50 can't be divided"):
        OrthogonalMooreGrid.covering(space, cell_size, random=space.random)


def test_grid_can_not_cover_a_space_without_bounds():
    """An infinite space would need infinitely many cells."""
    space = ContinuousSpace([[0, np.inf], [0, 50]], random=random.Random(42))
    with pytest.raises(ValueError, match="A space of inf by 50 can't be divided"):
        OrthogonalMooreGrid.covering(space, 10, random=space.random)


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
    graph = nx.DiGraph(["ab", "ac", "bd", "cd", "ce", "da", "ef", "fb"])
    network = Network(graph, random=model.random)
    a, b, c, d, e, f = (network[node] for node in "abcdef")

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
