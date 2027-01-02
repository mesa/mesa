"""Tests for property layers in every discrete space, and for changing a network."""

import copy
import gc
import pickle
import random
import weakref

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from mesa import Model
from mesa.discrete_space import (
    Cell,
    CellAgent,
    GridCell,
    HexGrid,
    Network,
    NetworkCell,
    OrthogonalMooreGrid,
    VoronoiGrid,
)
from mesa.exceptions import CellMissingException, SpaceException

NODES = ["a", 7, ("b", 1), 9]


def _network(graph_class=nx.Graph, **kwargs):
    graph = graph_class()
    graph.add_nodes_from(NODES)
    nx.add_path(graph, NODES)
    return Network(graph, random=random.Random(42), **kwargs)


def _voronoi(**kwargs):
    points = [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]
    return VoronoiGrid(points, random=random.Random(42), **kwargs)


SPACES = {
    "moore": lambda: OrthogonalMooreGrid((3, 4), random=random.Random(42)),
    "moore_3d": lambda: OrthogonalMooreGrid((3, 4, 2), random=random.Random(42)),
    "hex": lambda: HexGrid((3, 4), random=random.Random(42)),
    "voronoi": _voronoi,
    "network": _network,
    "directed": lambda: _network(nx.DiGraph),
}
NETWORKS = ["network", "directed"]


@pytest.fixture(params=SPACES)
def space(request):
    """Return one space of every kind."""
    return SPACES[request.param]()


def _copies(obj):
    return [copy.deepcopy(obj), pickle.loads(pickle.dumps(obj))]  # noqa: S301


# ============================================================
# Layers in every space
# ============================================================


def test_layer_and_cells_share_values(space):
    """A cell reads and writes its value at its layer index in the array."""
    layer = space.create_property_layer("sugar", default_value=1, dtype=int)
    assert layer is space.sugar is space.property_layers["sugar"]
    assert layer.size == len(space.all_cells)

    for i, cell in enumerate(space):
        assert cell.sugar == 1
        cell.sugar = i
        assert layer[cell.layer_index] == i
    np.testing.assert_array_equal(layer.ravel(), np.arange(layer.size))

    layer += 10
    assert [cell.sugar for cell in space] == [10 + i for i in range(layer.size)]


def test_add_existing_array(space):
    """A layer has the values of the array but doesn't change it, another shape raises."""
    shape = space.create_property_layer("first").shape
    array = np.random.default_rng(42).random(shape)
    space.add_property_layer("rain", array)
    assert all(cell.rain == array[cell.layer_index] for cell in space)

    before = array.copy()
    space.rain += 1
    next(iter(space)).rain = 5
    np.testing.assert_array_equal(array, before)

    with pytest.raises(ValueError, match="does not match"):
        space.add_property_layer("snow", np.zeros((*shape, 2)))
    assert "snow" not in space.property_layers


def test_layer_has_to_be_a_numpy_array(space):
    """A Series would give a cell the value with that label, not at that position."""
    shape = space.create_property_layer("first").shape
    values = np.zeros(shape)
    for array in (pd.Series(values.ravel()), values.tolist()):
        with pytest.raises(TypeError, match="has to be a NumPy array, got"):
            space.add_property_layer("rain", array)
    assert list(space.property_layers)[-1] == "first"


def test_remove_layer(space):
    """After removing a layer, its name is free again."""
    space.create_property_layer("sugar")
    space.remove_property_layer("sugar")
    cell = next(iter(space))
    assert not hasattr(cell, "sugar")
    assert not hasattr(space, "sugar")
    space.create_property_layer("sugar", default_value=3.0)
    assert cell.sugar == 3.0


def test_another_array_cannot_replace_a_layer(space):
    """The cells would keep using the old array, so this raises."""
    layer = space.create_property_layer("sugar", default_value=1.0)
    with pytest.raises(AttributeError, match=r"Use sugar\[:\] = \.\.\. to give"):
        space.sugar = space.sugar + 1
    assert space.sugar is layer is space.property_layers["sugar"]

    space.sugar[:] = layer + 1
    space.sugar *= 2
    space.sugar = space.sugar
    assert space.sugar is layer
    assert all(cell.sugar == 4.0 for cell in space)

    for restored in _copies(space):
        with pytest.raises(AttributeError, match="can't take the place"):
            restored.sugar = np.zeros_like(layer)

    space.remove_property_layer("sugar")
    space.sugar = "no longer a layer"
    assert space.sugar == "no longer a layer"


@pytest.mark.parametrize("name", ["capacity", "agents", "random", "layer_index"])
def test_name_in_use_raises(space, name):
    """A layer can't replace an attribute of the space or its cells."""
    with pytest.raises(ValueError, match="conflicts with"):
        space.create_property_layer(name)
    assert name not in space.property_layers


def test_layers_survive_copy_and_pickle(space):
    """Layers stay connected to the cells of the copy, and only to those."""
    space.create_property_layer("sugar", default_value=1.0)
    space.create_property_layer("rock", default_value=2.0, read_only=True)
    for restored in _copies(space):
        again = pickle.loads(pickle.dumps(restored))  # noqa: S301
        for other in (restored, again):
            assert {type(cell) for cell in other} == {other.cell_klass}
            assert other.cell_klass is not space.cell_klass
            for cell in other:
                cell.sugar = 5.0
                assert other.sugar[cell.layer_index] == 5.0
                with pytest.raises(AttributeError):
                    cell.rock = 1.0
                assert other[cell.coordinate] is cell
                for neighbor in cell.connections.values():
                    assert neighbor is other[neighbor.coordinate]
    assert all(cell.sugar == 1.0 for cell in space)


def test_copy_that_starts_at_an_occupied_cell(space):
    """The agent in the cell leads to the space, which is then restored first."""
    model = Model(rng=42)
    model.space = space
    space.create_property_layer("sugar", default_value=1)
    agent = CellAgent(model)
    agent.cell = space.all_cells.cells[1]

    for cell in _copies(agent.cell):
        (agent_copy,) = cell.agents
        space_copy = agent_copy.model.space
        assert agent_copy.cell is cell
        assert space_copy is not space
        assert space_copy[cell.coordinate] is cell
        assert type(cell) is space_copy.cell_klass

        assert cell.connections.keys() == agent.cell.connections.keys()
        for neighbor in cell.connections.values():
            assert space_copy[neighbor.coordinate] is neighbor

        cell.sugar = 5
        assert space_copy.sugar[cell.layer_index] == 5
        assert agent.cell.sugar == 1


def test_layers_of_two_spaces_are_separate(space):
    """A layer only gives an accessor to the cells of its own space."""
    other = copy.deepcopy(space)
    space.create_property_layer("sugar")
    assert not hasattr(next(iter(other)), "sugar")
    assert not hasattr(space.cell_klass.__bases__[0], "sugar")


def test_neighborhood_mask(space):
    """The mask has the shape of a layer and marks the neighborhood."""
    layer = space.create_property_layer("sugar")
    cell = next(iter(space))
    mask = space.get_neighborhood_mask(cell.coordinate, include_center=False)
    assert mask.shape == layer.shape
    assert {c for c in space if mask[c.layer_index]} == set(cell.neighborhood)
    with pytest.raises(CellMissingException):
        space.get_neighborhood_mask("nowhere")


@pytest.mark.parametrize("kind", SPACES)
def test_space_is_garbage_collected(kind):
    """The cell class of a space and its layers don't stay in memory."""
    space = SPACES[kind]()
    copy.deepcopy(space)
    space.create_property_layer("sugar")
    references = [weakref.ref(space.cell_klass), weakref.ref(space.sugar)]
    del space
    gc.collect()
    assert [reference() for reference in references] == [None, None]


@pytest.mark.parametrize("kind", ["voronoi", *NETWORKS])
def test_empty_is_a_normal_attribute_outside_grids(kind):
    """Networks and Voronoi grids have no layer for empty cells yet."""
    space = SPACES[kind]()
    assert space.property_layers == {}
    cell = next(iter(space))
    agent = CellAgent(Model(rng=42))
    agent.cell = cell
    assert not cell.empty
    with pytest.raises(ValueError, match="conflicts with"):
        space.create_property_layer("empty")


def test_layer_index(space):
    """It is the coordinate, except in a network, where it follows the nodes."""
    if isinstance(space, Network):
        assert [cell.coordinate for cell in space] == NODES
        assert [cell.layer_index for cell in space] == [0, 1, 2, 3]
    else:
        assert all(cell.layer_index == cell.coordinate for cell in space)
    for restored in _copies(space):
        for cell in space:
            assert restored[cell.coordinate].layer_index == cell.layer_index


def test_missing_cell_is_a_key_error(space):
    """Looking up a cell raised a KeyError before Mesa 4, so catching that works."""
    with pytest.raises(KeyError) as exc_info:
        space["nowhere"]
    assert type(exc_info.value) is CellMissingException
    assert str(exc_info.value) == "Cell at coordinate nowhere does not exist."


def test_cell_outside_a_space_has_no_layer_index():
    """None would be a valid index for NumPy, and select every value."""
    network = _network()
    removed = network["a"]
    network.remove_cell(removed)
    layer = network.create_property_layer("sugar")
    for cell in (removed, NetworkCell("new", position=(5.0, 5.0))):
        with pytest.raises(AttributeError):
            layer[cell.layer_index] = 5
        assert not hasattr(cell, "sugar")
    assert not layer.any()


def test_cells_of_two_spaces_cannot_be_connected(space):
    """The other cell would replace the neighbor with the same coordinate."""
    other = copy.deepcopy(space)
    cell = next(iter(space))
    neighbor = next(iter(cell.connections.values()))
    foreign = other[neighbor.coordinate]
    for pair in ((cell, foreign), (foreign, cell)):
        for change in (space.add_connection, space.remove_connection):
            with pytest.raises(ValueError, match="is not in this space"):
                change(*pair)
    assert cell.connections[neighbor.coordinate] is neighbor
    assert cell not in foreign.connections.values()


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: OrthogonalMooreGrid((2, 2), cell_klass=Cell), "GridCell"),
        (lambda: _network(cell_klass=GridCell), "NetworkCell"),
        (lambda: _voronoi(cell_klass=Cell), "VoronoiCell"),
    ],
)
@pytest.mark.filterwarnings("ignore:Random number generator")
def test_cell_class_has_to_fit_the_space(make, match):
    """Another kind of cell class raises when the space is made."""
    with pytest.raises(TypeError, match=f"based on {match}"):
        make()


@pytest.mark.parametrize("kind", ["moore", "hex", "voronoi"])
def test_only_a_network_adds_and_removes_cells(kind):
    """The cells of a grid and a Voronoi grid are fixed."""
    space = SPACES[kind]()
    assert not hasattr(space, "add_cell")
    assert not hasattr(space, "remove_cell")


def test_voronoi_cells_have_a_polygon_and_an_area():
    """They are set by the grid, and survive a copy."""
    grid = _voronoi()
    assert sum(cell.area for cell in grid) == pytest.approx(16)
    for other in _copies(grid):
        for cell, original in zip(other, grid, strict=True):
            assert cell.area == original.area
            np.testing.assert_array_equal(cell.polygon, original.polygon)


# ============================================================
# Changing a network
# ============================================================


def _new_cell(node="new", **kwargs):
    return NetworkCell(node, position=(5.0, 5.0), **kwargs)


@pytest.mark.parametrize("kind", NETWORKS)
def test_layers_follow_the_cells(kind):
    """The values stay in the order of the cells, without gaps."""
    original = SPACES[kind]()
    original.create_property_layer("sugar", default_value=2, dtype=int)
    original.add_property_layer(
        "name",
        np.array(["p", "q", "r", "s"], dtype=object),
        read_only=True,
        default_value="?",
    )
    original.sugar[:] = [1, 7, 3, 9]

    for network in (original, *_copies(original)):
        kept, removed = network.sugar, network[7]
        network.remove_cell(removed)
        network.add_cell(_new_cell())
        network["new"].sugar += 3
        network.remove_cell(network["a"])
        network.add_cell(removed)

        assert [cell.coordinate for cell in network] == [("b", 1), 9, "new", 7]
        assert [cell.layer_index for cell in network] == [0, 1, 2, 3]
        assert list(network.sugar) == [cell.sugar for cell in network] == [3, 9, 5, 2]
        assert [cell.name for cell in network] == ["r", "s", "?", "?"]
        assert network.property_layers["sugar"] is network.sugar
        assert network.sugar.dtype == int
        with pytest.raises(AttributeError):
            network["new"].name = "t"
        # an array from before the change no longer belongs to the network
        with pytest.raises(ValueError, match="read-only"):
            kept[:] = 0
        network.sugar[:] = 0
        assert [cell.sugar for cell in network] == [0, 0, 0, 0]


@pytest.mark.parametrize("kind", NETWORKS)
def test_new_cell_needs_a_default_value(kind):
    """Without one, adding a cell raises, and changes nothing."""
    network = SPACES[kind]()
    network.create_property_layer("sugar")
    network.remove_property_layer("sugar")  # also forgets its default value
    network.add_property_layer("sugar", np.arange(4))
    network.create_property_layer("spice", default_value=np.arange(4))
    cells, new = list(network), _new_cell()
    with pytest.raises(SpaceException, match=r"\['spice', 'sugar'\] have no default"):
        network.add_cell(new)
    assert type(new) is NetworkCell
    assert list(network) == cells
    assert list(network.G) == NODES

    network.remove_property_layer("spice")
    network.remove_property_layer("sugar")
    network.add_property_layer("sugar", np.arange(4), default_value=8)
    network.add_cell(new)
    assert new.sugar == 8


@pytest.mark.parametrize(
    ("dtype", "fits", "too_much"),
    [
        (int, [8, 2.0, True], ["much", 2.7, np.nan, np.inf, 2**70, [1, 2], None]),
        (np.uint8, [255], [256, -1, None]),
        (bool, [True, 0], [2, None]),
        ("U2", ["ab"], ["abc", None]),
        (np.float32, [0.1, 3, np.nan, np.inf], ["much"]),
        (object, [None, "abc", np.nan], []),
    ],
)
def test_default_value_fits_in_the_layer(dtype, fits, too_much):
    """A default value that would change in the array raises."""
    network = SPACES["network"]()
    array = np.zeros(4, dtype=dtype)
    for value in too_much:
        with pytest.raises(ValueError, match="'sugar' doesn't fit in"):
            network.add_property_layer("sugar", array, default_value=value)
        assert not network.property_layers
    for value in fits:
        network.add_property_layer("sugar", array, default_value=value)
        network.remove_property_layer("sugar")


@pytest.mark.parametrize(
    ("dtype", "fits", "too_much"),
    [
        (int, [8, 2.0, True], ["much", 2.7, np.nan, np.inf, 2**70]),
        (np.uint8, [255], [256, -1]),
        (bool, [True, 0], [2]),
        ("U2", ["ab"], ["abc"]),
        (np.float32, [0.1, 3, np.nan, np.inf], ["much"]),
        (object, [None, "abc", np.nan], []),
    ],
)
def test_create_property_layer_default_value_fits(dtype, fits, too_much):
    """create_property_layer rejects default values that don't fit in dtype."""
    network = SPACES["network"]()
    for value in too_much:
        with pytest.raises(ValueError, match="'sugar' doesn't fit in"):
            network.create_property_layer("sugar", default_value=value, dtype=dtype)
        assert not network.property_layers
    for value in fits:
        network.create_property_layer("sugar", default_value=value, dtype=dtype)
        network.remove_property_layer("sugar")

    inferred = network.create_property_layer("sugar", default_value=2, dtype=None)
    assert inferred.dtype == np.dtype(int)
    assert inferred[0] == 2


@pytest.mark.parametrize("kind", NETWORKS)
def test_none_default_value_is_kept_for_new_cells(kind):
    """None is a valid default value for an object layer, not a missing one."""
    network = SPACES[kind]()
    owners = np.array(["a", None, "b", None], dtype=object)
    network.add_property_layer("owner", owners, default_value=None)
    new = _new_cell()
    network.add_cell(new)
    assert new.owner is None
    assert [cell.owner for cell in network] == ["a", None, "b", None, None]


@pytest.mark.parametrize("kind", NETWORKS)
def test_added_cell_belongs_to_the_network(kind):
    """It gets the class, the capacity and the random generator of the network."""
    network = SPACES[kind]()
    network.capacity = 2
    cell, larger = _new_cell(), _new_cell("larger", capacity=5)
    network.add_cell(cell)
    network.add_cell(larger)

    assert network["new"] is cell
    assert type(cell) is network.cell_klass
    assert cell.random is network.random
    assert (cell.capacity, larger.capacity) == (2, 5)

    network.add_connection(network["a"], cell)
    assert network.G.has_edge("a", "new")
    assert cell in network["a"].neighborhood


@pytest.mark.parametrize("kind", NETWORKS)
def test_removed_cell_can_be_added_anywhere(kind):
    """Also in a copy of the model, where the network has another cell class."""
    model = Model(rng=42)
    model.space = SPACES[kind]()
    model.removed = cell = model.space[7]
    model.space.remove_cell(cell)
    assert cell.connections == {}
    assert not any(cell in other.connections.values() for other in model.space)

    for other in (*_copies(model), model):
        other.space.add_cell(other.removed)
        assert other.space[7] is other.removed
        assert type(other.removed) is other.space.cell_klass

    model.space.remove_cell(cell)
    another = SPACES[kind]()
    another.remove_cell(another[7])
    another.add_cell(cell)
    assert cell in another.all_cells


@pytest.mark.parametrize("kind", NETWORKS)
def test_add_cell_refuses_a_cell_that_does_not_fit(kind):
    """The network and the cell then stay as they were."""
    network = SPACES[kind]()
    cells = list(network)

    class Special(NetworkCell):
        pass

    foreign = SPACES[kind]()["a"]
    for cell in (GridCell((0, 0)), Special(1, position=(0, 1)), foreign):
        with pytest.raises(TypeError, match="another space"):
            network.add_cell(cell)
    for cell in (cells[0], _new_cell("a")):
        with pytest.raises(ValueError, match="already has a cell for 'a'"):
            network.add_cell(cell)
    with pytest.raises(ValueError, match="'new' has no position"):
        network.add_cell(NetworkCell("new"))
    assert list(network) == cells
    assert list(network.G) == NODES


@pytest.mark.parametrize("kind", NETWORKS)
def test_add_cell_accepts_a_cell_of_the_class_of_the_network(kind):
    """A new cell can also be made with the cell_klass of the network itself."""
    network = SPACES[kind]()
    cell = network.cell_klass("new", position=(1, 1))
    network.add_cell(cell)
    assert network["new"] is cell


@pytest.mark.parametrize("kind", NETWORKS)
def test_connect_needs_a_cell_in_the_network(kind):
    """A cell that isn't in the network can't be connected, and nothing changes."""
    network = SPACES[kind]()
    cell = _new_cell()
    connections = dict(network["a"].connections)
    edges = list(network.G.edges)
    for pair in ((cell, network["a"]), (network["a"], cell)):
        with pytest.raises(ValueError, match="is not in this space"):
            network.add_connection(*pair)
    assert network["a"].connections == connections
    assert cell.connections == {}
    assert list(network.G.edges) == edges


def test_nodes_that_are_tuples_or_numbers_in_another_order():
    """A node is never mistaken for a place in the array."""
    for graph in (nx.grid_2d_graph(3, 3), nx.Graph([(3, 2), (1, 0)])):
        network = Network(graph, random=random.Random(42))
        layer = network.create_property_layer("heat")
        for i, node in enumerate(graph):
            network[node].heat = i
        np.testing.assert_array_equal(layer, np.arange(len(graph)))
        hottest = network.all_cells.cells[np.argmax(layer)]
        assert hottest.coordinate == list(graph)[-1]


def test_custom_network_cell():
    """A subclass of NetworkCell keeps its own attributes, also in a copy."""
    network = _network(cell_klass=Station)
    network["a"].trains = 5
    network.create_property_layer("passengers")
    for restored in _copies(network):
        cell = restored["a"]
        assert isinstance(cell, Station)
        assert cell.trains == 5
        cell.passengers = 3.0
        assert restored.passengers[0] == 3.0


class Station(NetworkCell):
    """A network cell with an extra attribute."""

    __slots__ = ["trains"]
