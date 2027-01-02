"""Test cases for the SpaceRenderer class in Mesa."""

import contextlib
import copy
import pickle
import random
from unittest.mock import MagicMock, Mock, patch

import altair as alt
import networkx as nx
import numpy as np
import pytest
import solara
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from PIL import Image

import mesa
from mesa import Agent
from mesa.discrete_space import (
    CellAgent,
    HexGrid,
    Network,
    NetworkCell,
    OrthogonalMooreGrid,
    VoronoiGrid,
)
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent
from mesa.experimental.locations import CellLocation, ContinuousLocation
from mesa.visualization.backends import altair_backend, matplotlib_backend
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle
from mesa.visualization.solara_viz import (
    ComponentsView,
    SpaceRendererComponent,
    copy_renderer,
    create_space_component,
)
from mesa.visualization.space_drawers import (
    NetworkSpaceDrawer,
    OrthogonalSpaceDrawer,
    VoronoiSpaceDrawer,
)
from mesa.visualization.space_renderer import SpaceRenderer


class CustomModel(mesa.Model):
    """A simple model for testing purposes."""

    def __init__(self, rng=None):  # noqa: D107
        super().__init__(rng=rng)
        self.grid = mesa.discrete_space.OrthogonalMooreGrid(
            [2, 2], random=random.Random(42)
        )
        self.grid.create_property_layer("test", default_value=0, dtype=int)


def test_backend_selection():
    """Test that the SpaceRenderer selects the correct backend."""
    model = CustomModel()
    sr = SpaceRenderer(model, backend="matplotlib")
    assert isinstance(sr.backend_renderer, matplotlib_backend.MatplotlibBackend)
    sr = SpaceRenderer(model, backend="altair")
    assert isinstance(sr.backend_renderer, altair_backend.AltairBackend)
    with pytest.raises(ValueError):
        SpaceRenderer(model, backend=None)


@pytest.mark.parametrize(
    "grid,expected_drawer",
    [
        (
            OrthogonalMooreGrid([2, 2], random=random.Random(42)),
            OrthogonalSpaceDrawer,
        ),
        (
            VoronoiGrid([[0, 0], [1, 1]], random=random.Random(42)),
            VoronoiSpaceDrawer,
        ),
    ],
)
def test_space_drawer_selection(grid, expected_drawer):
    """Test that the SpaceRenderer selects the correct space drawer based on the grid type."""
    model = CustomModel()
    with patch.object(model, "grid", new=grid):
        sr = SpaceRenderer(model)
        assert isinstance(sr.space_drawer, expected_drawer)


@pytest.mark.parametrize(
    ("points", "bounds"),
    [
        pytest.param(
            [(2, 2), (8, 2), (5, 8)],
            [[0, 10], [0, 10]],
            id="explicit-square-bounds",
        ),
        pytest.param(
            [(2, 2), (8, 2), (5, 8)],
            None,
            id="default-bounds",
        ),
        pytest.param(
            [(-4, -1), (2, -1), (-1, 5)],
            [[-10, 8], [-5, 9]],
            id="asymmetric-negative-nonsquare-bounds",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_voronoi_renderer_limits_contain_cell_polygons(points, bounds, backend):
    """The rendered view includes the polygons clipped to the Voronoi bounds."""
    grid_kwargs = {"random": random.Random(42)}
    if bounds is not None:
        grid_kwargs["bounds"] = bounds
    grid = VoronoiGrid(points, **grid_kwargs)
    model = mesa.Model(rng=42)
    model.grid = grid
    renderer = SpaceRenderer(model, backend=backend)

    polygons = np.concatenate([np.asarray(cell.polygon) for cell in grid.all_cells])
    x_min, x_max = grid.bounds[0]
    y_min, y_max = grid.bounds[1]
    x_padding = (x_max - x_min) / 20
    y_padding = (y_max - y_min) / 20
    expected_limits = (
        x_min - x_padding,
        x_max + x_padding,
        y_min - y_padding,
        y_max + y_padding,
    )

    if backend == "matplotlib":
        ax = renderer.canvas
        try:
            renderer.render()
            actual_limits = (*ax.get_xlim(), *ax.get_ylim())
        finally:
            plt.close(ax.figure)
    else:
        renderer.render()
        encoding = renderer.canvas.to_dict()["encoding"]
        actual_limits = (
            *encoding["x"]["scale"]["domain"],
            *encoding["y"]["scale"]["domain"],
        )

    assert actual_limits == pytest.approx(expected_limits)
    x_min, x_max, y_min, y_max = actual_limits
    assert np.all((polygons[:, 0] >= x_min) & (polygons[:, 0] <= x_max))
    assert np.all((polygons[:, 1] >= y_min) & (polygons[:, 1] <= y_max))


def test_map_coordinates():
    """Test that the SpaceRenderer maps the coordinates correctly based on the grid type."""
    model = CustomModel()

    sr = SpaceRenderer(model)
    arr = np.array([[1, 2], [3, 4]])
    args = {"loc": arr}
    mapped = sr._map_coordinates(args)

    # same for orthogonal grids
    assert np.array_equal(mapped["loc"], arr)

    with patch.object(model, "grid", new=HexGrid([2, 2], random=random.Random(42))):
        sr = SpaceRenderer(model)
        mapped = sr._map_coordinates(args)

        # HexGrid positions are already physical, so they are used as they are
        assert np.array_equal(mapped["loc"], arr)
        assert mapped["loc"].shape == arr.shape

    with patch.object(
        model, "grid", new=Network(nx.path_graph(2), random=random.Random(42))
    ):
        sr = SpaceRenderer(model)
        mapped = sr._map_coordinates(args)

        assert np.array_equal(mapped["loc"], arr)
        assert mapped["loc"].shape == arr.shape


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_hexgrid_agents_drawn_at_hexagon_centre(backend):
    """Each agent on a HexGrid should be drawn at the centre of its own hexagon."""
    model = mesa.Model(rng=42)
    model.grid = HexGrid((4, 4), random=random.Random(42))

    # cells on both even and odd rows, since odd rows are shifted
    coordinates = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 3)]
    for coordinate in coordinates:
        CellAgent(model).cell = model.grid[coordinate]

    sr = SpaceRenderer(model, backend=backend).setup_agents(
        lambda _: AgentPortrayalStyle()
    )
    arguments = sr.backend_renderer.collect_agent_data(
        sr.space, sr.agent_portrayal, default_size=sr.space_drawer.s_default
    )
    drawn = sr._map_coordinates(arguments)["loc"]

    # the drawer builds one hexagon per cell, in the same order as all_cells
    hexagon_centres = {
        cell.coordinate: np.mean(vertices, axis=0)
        for cell, vertices in zip(sr.space.all_cells, sr.space_drawer.hexagons)
    }
    expected = np.array([hexagon_centres[c] for c in coordinates])

    # agents are collected in space order, so compare the points regardless of order
    def sort_rows(points):
        return points[np.lexsort(points.T[::-1])]

    np.testing.assert_allclose(sort_rows(drawn), sort_rows(expected))


def test_render_calls():
    """Test that the render method calls the appropriate drawing methods."""
    model = CustomModel()
    sr = SpaceRenderer(model)

    sr.draw_structure = MagicMock()
    sr.draw_agents = MagicMock()
    sr.draw_property_layer = MagicMock()

    sr.setup_agents(agent_portrayal=lambda _: {}).setup_property_layer(
        property_layer_portrayal=lambda _: PropertyLayerStyle(color="red")
    ).render()

    sr.draw_structure.assert_called_once()
    sr.draw_agents.assert_called_once()
    sr.draw_property_layer.assert_called_once()


def test_no_property_layers():
    """Test to confirm the SpaceRenderer raises an exception when no property layers are found."""
    model = CustomModel()
    sr = SpaceRenderer(model)

    # Simulate missing property layer in the grid
    with (
        patch.object(model.grid, "property_layers", new={}),
        pytest.raises(
            Exception,
            match="No property layer",  # More flexible pattern
        ),
    ):
        sr.setup_property_layer(
            lambda _: PropertyLayerStyle(color="red")
        ).draw_property_layer()


def test_post_process():
    """Test the post-processing step of the SpaceRenderer."""
    model = CustomModel()
    sr = SpaceRenderer(model)

    def post_process_ax(ax):
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 400)
        return ax

    ax = MagicMock()
    sr.post_process_ax = post_process_ax
    processed = sr.post_process_ax(ax)

    # Assert that the axis limits were set correctly
    ax.set_xlim.assert_called_once_with(0, 400)
    ax.set_ylim.assert_called_once_with(0, 400)
    assert processed == ax

    def post_process_chart(chart):
        chart = chart.properties(width=400, height=400)
        return chart

    # Simulate a chart object
    chart = MagicMock()
    chart.properties.return_value = chart

    # Call the post_process method
    sr.post_process = post_process_chart
    processed = sr.post_process(chart)

    # Assert that the chart properties were set correctly
    chart.properties.assert_called_once_with(width=400, height=400)
    assert processed == chart


def test_property_layer_style_instance():
    """Test that draw_property_layer accepts a PropertyLayerStyle instance."""
    model = CustomModel()
    sr = SpaceRenderer(model)
    sr.backend_renderer = MagicMock()

    style = PropertyLayerStyle(color="blue")
    sr.setup_property_layer(style).draw_property_layer()

    # Verify that the backend renderer's draw_property_layer was called
    sr.backend_renderer.draw_property_layer.assert_called_once()

    # Verify that the portrayal passed to the backend is a callable that returns the style
    call_args = sr.backend_renderer.draw_property_layer.call_args
    portrayal_arg = call_args[0][2]
    assert callable(portrayal_arg)
    assert portrayal_arg("any_layer") == style


def test_none_property_layer_portrayal_returns_none_colorbar():
    """A callable that skips all layers returns no colorbar."""
    sr = SpaceRenderer(CustomModel(), backend="matplotlib")

    result = sr.setup_property_layer(lambda _: None).draw_property_layer()

    assert result[0] is sr.backend_renderer.ax
    assert result[1] is None


def test_mismatched_property_layer_dimensions_returns_none_colorbar():
    """A property layer with mismatched dimensions is skipped with a warning."""
    model = CustomModel()
    model.grid.property_layers["test"] = np.zeros((1, 1))
    sr = SpaceRenderer(model, backend="matplotlib")

    with pytest.warns(UserWarning, match="Layer test dimensions"):
        result = sr.setup_property_layer(
            lambda _: PropertyLayerStyle(color="red")
        ).draw_property_layer()

    assert result == (sr.backend_renderer.ax, None)


def test_altair_canvas_with_skipped_property_layer():
    """Altair canvas remains valid when all property layers are skipped."""
    model = CustomModel()
    sr = SpaceRenderer(model, backend="altair")
    sr.setup_property_layer(lambda _: None)

    sr.render()
    assert sr.property_layer_mesh is None
    spec = sr.canvas.to_dict()
    assert "layer" in spec or "mark" in spec

    model.grid.property_layers["test"] = np.zeros((1, 1))
    sr2 = SpaceRenderer(model, backend="altair")
    sr2.setup_property_layer(lambda _: PropertyLayerStyle(color="red"))

    with pytest.warns(UserWarning, match="Property Layer test dimensions"):
        sr2.render()
    assert sr2.property_layer_mesh is None
    with pytest.warns(UserWarning, match="Property Layer test dimensions"):
        spec2 = sr2.canvas.to_dict()
    assert "layer" in spec2 or "mark" in spec2


@pytest.mark.parametrize("initially_visible", [False, True])
def test_altair_canvas_property_layer_visibility_recovers(initially_visible):
    """An initially hidden or temporarily hidden property layer can reappear."""
    model = CustomModel()
    water = model.grid.property_layers["test"]
    water.fill(int(initially_visible))

    def property_layer_portrayal(_):
        if water.any():
            return PropertyLayerStyle(colormap="Blues", vmin=0, vmax=1)
        return None

    sr = (
        SpaceRenderer(model, backend="altair")
        .setup_property_layer(property_layer_portrayal)
        .render()
    )

    for _ in range(4):
        spec = sr.canvas.to_dict()
        assert (sr.property_layer_mesh is not None) == bool(water.any())
        if water.any():
            assert spec["layer"][0]["layer"][0]["mark"]["type"] == "rect"
        water.fill(0 if water.any() else 1)


@pytest.mark.parametrize("with_agents", [False, True])
def test_altair_canvas_with_property_layer(with_agents):
    """The Altair canvas should work when a property layer is drawn.

    The Altair backend returns the property layers as one chart, so canvas
    must not try to unpack it into a chart and a colorbar.
    """
    model = CustomModel()
    sr = SpaceRenderer(model, backend="altair")
    sr.setup_property_layer(lambda _: PropertyLayerStyle(colormap="viridis"))
    if with_agents:
        CellAgent(model).cell = model.grid[(1, 1)]
        sr.setup_agents(lambda _: AgentPortrayalStyle())
    sr.render()

    chart = sr.canvas

    assert isinstance(chart, alt.LayerChart)
    chart.to_dict()  # raises if the combined chart is not a valid spec

    # the property layer, the grid structure, then the agents on top
    assert len(chart.layer) == (3 if with_agents else 2)
    assert isinstance(chart.layer[0], alt.LayerChart)
    assert chart.layer[1].to_dict()["mark"]["type"] == "rule"
    if with_agents:
        assert chart.layer[2].to_dict()["mark"]["type"] == "point"


def _merged_color_scales(spec, channels=("color", "fill")):
    """Group the color scales of a layered Altair spec the way Vega-Lite merges them.

    Layers that encode the same channel share one scale, unless the layer chart
    around them resolves that channel as independent.
    """
    groups = {}

    def walk(node, owners):
        for channel in channels:
            scale = node.get("encoding", {}).get(channel, {}).get("scale")
            if scale is not None:
                groups.setdefault((owners[channel], channel), []).append(scale)
        resolve = node.get("resolve", {}).get("scale", {})
        for child in node.get("layer", []):
            child_owners = {
                channel: id(child)
                if resolve.get(channel) == "independent"
                else owners[channel]
                for channel in channels
            }
            walk(child, child_owners)

    walk(spec, dict.fromkeys(channels, id(spec)))
    return list(groups.values())


@pytest.mark.parametrize("grid_class", [OrthogonalMooreGrid, HexGrid])
def test_altair_layers_and_agents_keep_their_own_color_scale(grid_class):
    """Each property layer has its own color scale and agents keep theirs, on every grid."""
    model = mesa.Model(rng=42)
    model.grid = grid_class((3, 3), random=model.random)
    model.grid.create_property_layer("sugar", default_value=0.0)
    model.grid.create_property_layer("spice", default_value=0.0)
    CellAgent(model).cell = model.grid[(0, 0)]

    sr = SpaceRenderer(model, backend="altair")
    sr.setup_property_layer(
        lambda name: PropertyLayerStyle(
            color="blue" if name == "sugar" else "red", vmin=0, vmax=10
        )
    )
    sr.setup_agents(
        lambda _: AgentPortrayalStyle(color=1), cmap="viridis", vmin=0, vmax=3
    )
    sr.render()

    scales = _merged_color_scales(sr.canvas.to_dict())

    # sugar, spice and the agents each get a scale of their own
    assert [len(group) for group in scales] == [1, 1, 1]
    viridis = altair_backend._sample_colors(colormaps["viridis"])
    assert [altair_backend._make_color_scale(viridis, 0, 3).to_dict()] in scales


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_hexgrid_property_layer_alignment(backend):
    """Test that property layer values on HexGrid align with their cell coordinates."""
    model = mesa.Model(rng=42)
    grid = HexGrid((4, 2), random=model.random)
    grid.create_property_layer("sugar", default_value=0.0)
    grid.property_layers["sugar"][3, 0] = 10.0

    model.grid = grid
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_property_layer(lambda _: PropertyLayerStyle(colormap="viridis"))
    sr.render()

    cells = list(grid.all_cells)
    if backend == "matplotlib":
        poly = sr.backend_renderer.ax.collections[1]
        facecolors = np.array(poly.get_facecolors())
        max_idx = np.argmax(facecolors[:, 0])
        assert cells[max_idx].coordinate == (3, 0)
    else:
        chart = sr.canvas.layer[0]
        data = next(iter(chart.to_dict()["datasets"].values()))
        max_idx = max(data, key=lambda row: row["value"])["cell"]
        assert cells[max_idx].coordinate == (3, 0)


def _draw_heat(space, backend, **structure):
    """Draw a layer with another value in every cell, and an agent on top of it."""
    model = mesa.Model(rng=42)
    model.grid = space
    space.create_property_layer("heat")
    space.heat[:] = np.arange(len(space.all_cells))
    CellAgent(model).cell = next(iter(space))
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_structure(**structure).setup_agents(lambda _: AgentPortrayalStyle())
    sr.setup_property_layer(PropertyLayerStyle(colormap="viridis", alpha=1))
    return sr.render()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_layer_fills_the_cells_of_a_voronoi_grid(backend):
    """Each cell gets the color of its own value, below the structure and the agents."""
    points = [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]
    grid = VoronoiGrid(points, random=random.Random(42))
    sr = _draw_heat(grid, backend)

    if backend == "matplotlib":
        layer = min(sr.canvas.collections, key=lambda artist: artist.get_zorder())
        drawn = [path.vertices[:-1] for path in layer.get_paths()]
        colors = colormaps["viridis"](grid.heat / 4)
        np.testing.assert_allclose(layer.get_facecolors(), colors)
    else:
        rows = next(iter(sr.canvas.layer[0].to_dict()["datasets"].values()))
        drawn = [
            [(row["x"], row["y"]) for row in rows if row["value"] == value][:-1]
            for value in grid.heat
        ]
    for cell, vertices in zip(grid, drawn, strict=True):
        np.testing.assert_allclose(vertices, cell.polygon)


@pytest.mark.parametrize(
    ("backend", "size"),
    [("matplotlib", "node_size"), ("matplotlib", "size"), ("altair", "size")],
)
def test_layer_colors_the_nodes_of_a_network(backend, size):
    """Each node gets the color of its own value, below the agents."""
    graph = nx.Graph([("c", "a"), ("a", 7), (7, ("b", 1))])
    network = Network(graph, random=random.Random(42))
    sr = _draw_heat(network, backend, node_kwargs={size: 50})
    positions = [cell.position for cell in network]

    if backend == "matplotlib":
        artists = sorted(sr.canvas.collections, key=lambda artist: artist.get_zorder())
        _edges, nodes, blank, layer, _agents = artists
        for circles in (nodes, blank, layer):
            np.testing.assert_allclose(circles.get_offsets(), positions)
            assert circles.get_sizes().tolist() == [50]
        colors = colormaps["viridis"](network.heat / 3)
        np.testing.assert_allclose(layer.get_facecolors(), colors)
        # so the default color of the nodes doesn't shine through
        assert blank.get_facecolors().tolist() == [[1, 1, 1, 1]]
    else:
        structure, layers, agents = sr.canvas.layer
        # The size is in points squared, and Altair draws in pixels
        node_size = 50 * (100 / 72) ** 2
        assert structure.layer[1].mark.size == pytest.approx(node_size)
        spec = layers.to_dict()
        rows = next(iter(spec["datasets"].values()))
        assert [row["value"] for row in rows] == network.heat.tolist()
        np.testing.assert_allclose([(row["x"], row["y"]) for row in rows], positions)
        blank, layer = spec["layer"]
        assert blank["encoding"]["color"] == {"value": "white"}
        for circles in (blank, layer):
            assert circles["mark"]["size"] == pytest.approx(node_size)
        assert agents.to_dict()["mark"]["type"] == "point"


def _grid_model(grid_class, shape):
    model = mesa.Model(rng=42)
    model.grid = grid_class(shape, random=model.random)
    CellAgent(model).cell = model.grid[(0, 0)]
    return model


def _continuous_model(shape):
    model = mesa.Model(rng=42)
    model.space = ContinuousSpace([[0, side] for side in shape], random=model.random)
    ContinuousSpaceAgent(model, model.space, position=[1] * len(shape))
    return model


def _voronoi_model(shape):
    model = mesa.Model(rng=42)
    width, height = shape
    centroids = [[0, 0], [width, 0], [0, height], [width, height]]
    model.grid = VoronoiGrid(centroids, random=model.random)
    CellAgent(model).cell = model.grid[0]
    return model


@pytest.mark.parametrize(
    "make_model",
    [
        lambda shape: _grid_model(OrthogonalMooreGrid, shape),
        lambda shape: _grid_model(HexGrid, shape),
        _continuous_model,
        _voronoi_model,
    ],
    ids=["orthogonal", "hex", "continuous", "voronoi"],
)
@pytest.mark.parametrize("shape", [(10, 10), (20, 10), (6, 12)])
@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_spaces_keep_their_proportions(backend, shape, make_model):
    """A unit in x and in y take the same number of pixels in both backends."""
    model = make_model(shape)
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_agents(lambda _: AgentPortrayalStyle())
    sr.render()
    xmin, xmax, ymin, ymax = sr.space_drawer.get_viz_limits()

    if backend == "matplotlib":
        ax = sr.canvas
        ax.figure.canvas.draw()
        box = ax.get_position()
        width = box.width * ax.figure.get_figwidth()
        height = box.height * ax.figure.get_figheight()
    else:
        sizes = {
            (node["width"], node["height"])
            for node in [sr.canvas.to_dict(), *sr.canvas.to_dict().get("layer", [])]
            if "width" in node
        }
        assert len(sizes) == 1
        width, height = sizes.pop()

    assert width / (xmax - xmin) == pytest.approx(height / (ymax - ymin), rel=0.01)


def test_altair_layers_have_the_size_of_the_viz_dims_after_a_reset():
    """A new space is drawn with the configured dimensions from the first layer on."""
    shape = (100, 40, 200)
    sr = SpaceRenderer(_continuous_model(shape), backend="altair")
    sr.setup_structure(viz_dims=(0, 2)).setup_agents(lambda _: AgentPortrayalStyle())
    sr.render()

    # As in SolaraViz, which draws and layers the parts itself
    sr.space = _continuous_model(shape).space
    layers = [sr.draw_structure(), sr.draw_agents()]

    assert [(layer.width, layer.height) for layer in layers] == [(175, 350)] * 2
    alt.layer(*layers).to_dict()


def test_altair_grid_chart_fits_the_default_box():
    """The chart is as large as possible inside 450 by 350 pixels."""
    wide = OrthogonalSpaceDrawer(_grid_model(OrthogonalMooreGrid, (20, 10)).grid)
    tall = OrthogonalSpaceDrawer(_grid_model(OrthogonalMooreGrid, (10, 20)).grid)
    square = OrthogonalSpaceDrawer(_grid_model(OrthogonalMooreGrid, (10, 10)).grid)

    assert wide.get_chart_size() == (450, 225)
    assert tall.get_chart_size() == (175, 350)
    assert square.get_chart_size() == (350, 350)


@pytest.mark.parametrize("setup", ["setup_structure", "setup_agents"])
@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({"chart_width": 600, "chart_height": 300}, (600, 300)),
        ({"chart_width": 600}, (600, 600)),
        ({"chart_height": 300}, (300, 300)),
        ({"chart_width": None, "chart_height": 300}, (300, 300)),
        ({"chart_height": None, "chart_width": 600}, (600, 600)),
        ({"width": None, "chart_height": 300}, (300, 300)),
        ({"height": None, "chart_width": 600}, (600, 600)),
    ],
)
def test_altair_chart_size_given_by_the_user_is_used_for_every_layer(
    setup, given, expected
):
    """A chart_width or chart_height from the user decides the size of all layers."""
    model = _grid_model(OrthogonalMooreGrid, (10, 10))
    sr = SpaceRenderer(model, backend="altair")
    sr.setup_structure(**(given if setup == "setup_structure" else {}))
    sr.setup_agents(
        lambda _: AgentPortrayalStyle(),
        **(given if setup == "setup_agents" else {}),
    )

    sr.render()

    canvas = sr.canvas.to_dict()
    sizes = {
        (node["width"], node["height"])
        for node in [canvas, *canvas.get("layer", [])]
        if "width" in node
    }
    assert sizes == {expected}


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({"chart_width": 900}, (900, 450)),
        ({"width": 600}, (600, 300)),
        ({"height": 300}, (600, 300)),
        ({"width": 600, "chart_width": 600}, (600, 300)),
    ],
)
def test_altair_missing_chart_side_follows_the_proportions_of_the_space(
    given, expected
):
    """Both layers keep the proportions of a 20x10 grid."""
    model = _grid_model(OrthogonalMooreGrid, (20, 10))
    sr = SpaceRenderer(model, backend="altair")
    sr.setup_structure(**given)
    sr.setup_agents(lambda _: AgentPortrayalStyle())

    sr.render()

    canvas = sr.canvas.to_dict()
    sizes = {
        (node["width"], node["height"])
        for node in [canvas, *canvas.get("layer", [])]
        if "width" in node
    }
    assert sizes == {expected}


def test_altair_none_dimensions_use_the_other_layer_size():
    """Each layer supplies one side of the shared chart."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (10, 10)), backend="altair")
    sr.setup_structure(width=600, chart_height=None)
    sr.setup_agents(lambda _: AgentPortrayalStyle(), chart_width=None, chart_height=250)
    sr.render()
    canvas = sr.canvas.to_dict()
    assert (canvas["width"], canvas["height"]) == (600, 250)


def test_altair_conflicting_structure_widths_raise():
    """Reject conflicting names for the same dimension."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="altair")
    with pytest.raises(ValueError, match="chart_width"):
        sr.setup_structure(width=600, chart_width=400)


def test_altair_draw_structure_shares_width_with_agents():
    """Deprecated draw arguments use the same sizing rules as setup."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="altair")
    sr.setup_agents(lambda _: AgentPortrayalStyle())
    with pytest.warns(PendingDeprecationWarning):
        sr.draw_structure(width=600)
    canvas = sr.canvas.to_dict()
    assert (canvas["width"], canvas["height"]) == (600, 300)


def test_altair_container_width_passes_through():
    """Altair handles responsive widths directly."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="altair")
    sr.setup_structure(width="container")
    assert sr.draw_structure().width == "container"


@pytest.mark.parametrize("side", ["width", "height"])
def test_altair_container_size_is_used_for_every_layer(side):
    """A container size must not clash with the default size of other layers."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="altair")
    sr.setup_structure(**{side: "container"})
    sr.setup_agents(lambda _: AgentPortrayalStyle())

    sr.render()

    canvas = sr.canvas.to_dict()
    sizes = {node[side] for node in [canvas, *canvas.get("layer", [])] if side in node}
    assert sizes == {"container"}


@pytest.mark.parametrize("side", ["width", "height"])
def test_altair_container_chart_size_via_setup_agents(side):
    """A container chart size given to setup_agents is used for every layer."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="altair")
    sr.setup_structure()
    sr.setup_agents(lambda _: AgentPortrayalStyle(), **{f"chart_{side}": "container"})

    sr.render()

    canvas = sr.canvas.to_dict()
    sizes = {node[side] for node in [canvas, *canvas.get("layer", [])] if side in node}
    assert sizes == {"container"}


@pytest.mark.parametrize("width", [None, 600])
@pytest.mark.parametrize("layer", ["structure", "agents"])
def test_matplotlib_ignores_chart_width(layer, width, recwarn):
    """Matplotlib warns only when a chart width is specified."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (20, 10)), backend="matplotlib")
    if layer == "structure":
        sr.setup_structure(width=width)
        kwargs = sr.draw_space_kwargs
        sr.draw_structure()
    else:
        sr.setup_agents(lambda _: AgentPortrayalStyle(), width=width)
        kwargs = sr.draw_agent_kwargs
        sr.draw_agents()

    if width is None:
        assert kwargs == {}
    else:
        assert kwargs == {"chart_width": width}
        assert "unused with the Matplotlib backend: chart_width" in str(
            recwarn.pop(UserWarning).message
        )
    assert not recwarn


@pytest.mark.parametrize("side", ["chart_width", "chart_height"])
def test_altair_different_chart_sizes_for_structure_and_agents_raise(side):
    """setup_structure and setup_agents must agree on the chart size."""
    model = _grid_model(OrthogonalMooreGrid, (10, 10))
    sr = SpaceRenderer(model, backend="altair")
    sr.setup_structure(**{side: 250})
    sr.setup_agents(lambda _: AgentPortrayalStyle(), **{side: 200})

    with pytest.raises(ValueError, match=side):
        sr.render()


def test_altair_network_fills_the_default_box():
    """A network has no distances to keep in proportion."""
    model = mesa.Model(rng=42)
    network = Network(nx.path_graph(4), random=model.random)

    assert NetworkSpaceDrawer(network).get_chart_size() == (450, 350)


def _layer_encodings(spec):
    # a layer can hold layers, such as a network's edges and nodes
    for layer in spec.get("layer", []):
        if "encoding" in layer:
            yield layer["encoding"]
        yield from _layer_encodings(layer)


def _add_and_remove_a_node(network):
    new_cell = NetworkCell(4, position=(2, 2), random=network.random)
    network.add_cell(new_cell)
    network.add_connection(new_cell, network[0])
    network.remove_cell(network[3])


def _replace_a_node(network):
    network.remove_cell(network[3])
    network.add_cell(NetworkCell(3, position=(9, 9), random=network.random))


@pytest.mark.parametrize("change", [_add_and_remove_a_node, _replace_a_node])
@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_changed_network_is_drawn_as_it_is_now(backend, change):
    """A network is drawn with its current nodes, at their current positions."""
    model = mesa.Model(rng=42)
    network = model.grid = Network(nx.path_graph(4), random=model.random)
    renderer = SpaceRenderer(model, backend=backend)
    renderer.draw_structure()

    change(network)
    drawn = renderer.draw_structure()

    if backend == "matplotlib":
        nodes = [c for c in drawn.collections if isinstance(c, PathCollection)][-1]
        positions = nodes.get_offsets()
    else:
        datasets = drawn.to_dict()["datasets"].values()
        nodes = next(rows for rows in datasets if "node" in rows[0])
        positions = [(row["x"], row["y"]) for row in nodes]
    expected = [cell.position for cell in network.all_cells]
    np.testing.assert_allclose(positions, expected)


def test_altair_frame_fits_new_nodes_when_only_agents_are_drawn():
    """The frame also follows the network if its structure isn't drawn."""
    model = mesa.Model(rng=42)
    network = model.grid = Network(nx.path_graph(4), random=model.random)
    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_agents(lambda _: AgentPortrayalStyle())
    renderer.draw_agents()

    new_cell = NetworkCell(4, position=(9, 9), random=model.random)
    network.add_cell(new_cell)
    CellAgent(model).cell = new_cell

    encoding = renderer.draw_agents().to_dict()["encoding"]
    for axis in ("x", "y"):
        low, high = encoding[axis]["scale"]["domain"]
        assert low < 9 < high


def test_altair_network_with_agents_has_no_axes():
    """Every layer of a network drawn with agents hides its axes.

    Vega-Lite can't compile the layered chart when the node layer keeps its axes
    and the edge and agent layers don't, so nothing was drawn (#4463).
    """
    model = mesa.Model(rng=42)
    model.grid = Network(nx.cycle_graph(6), random=model.random)
    for node in (0, 2, 4):
        CellAgent(model).cell = model.grid[node]

    sr = SpaceRenderer(model, backend="altair")
    sr.setup_agents(lambda _: AgentPortrayalStyle(color="red"))
    sr.render()

    encodings = list(_layer_encodings(sr.canvas.to_dict()))
    assert len(encodings) == 3  # edges, nodes and agents
    for encoding in encodings:
        # a missing axis means the default axis is shown
        assert encoding["x"].get("axis", "default") is None
        assert encoding["y"].get("axis", "default") is None


@pytest.mark.parametrize("space", ["orthogonal", "hex", "voronoi", "continuous"])
def test_altair_agents_keep_the_axes_of_the_space(space):
    """Agents drawn in Altair keep the axes of the space, as in Matplotlib.

    The agent layer hid its axes, and as all layers share them, the chart lost its
    tick labels, grid lines and axis titles.
    """
    model = mesa.Model(rng=42)
    if space == "continuous":
        model.space = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
        ContinuousSpaceAgent(model, model.space, position=(5, 5))
    else:
        if space == "voronoi":
            points = [(0, 0), (0, 4), (4, 0), (4, 4), (2, 2)]
            model.grid = VoronoiGrid(points, random=model.random)
        else:
            grid_class = OrthogonalMooreGrid if space == "orthogonal" else HexGrid
            model.grid = grid_class((5, 5), random=model.random)
            model.grid.create_property_layer("food", default_value=1.0)
        CellAgent(model).cell = model.grid.all_cells.cells[0]

    sr = SpaceRenderer(model, backend="altair")
    sr.setup_agents(lambda _: AgentPortrayalStyle(), xlabel="col", ylabel="row")
    if space in ("orthogonal", "hex"):
        sr.setup_property_layer(lambda _: PropertyLayerStyle(colormap="viridis"))
    sr.render()

    encodings = list(_layer_encodings(sr.canvas.to_dict()))
    for encoding in encodings:
        for channel in ("x", "y"):
            # one quantitative scale, so the layers share their axes
            assert encoding[channel]["type"] == "quantitative"
            assert encoding[channel].get("axis", "default") is not None
    # the axis titles come from setup_agents only
    titles = {encoding[c].get("title") for encoding in encodings for c in "xy"}
    assert titles - {None, ""} == {"col", "row"}


def test_altair_orthogonal_grid_lines_follow_cell_edges_and_use_integer_ticks():
    """Orthogonal Altair grids draw cell-edge rules and disable axis grid lines."""
    model = _grid_model(OrthogonalMooreGrid, (6, 3))
    CellAgent(model).cell = model.grid[(0, 0)]

    sr = SpaceRenderer(model, backend="altair")
    sr.setup_structure()
    sr.setup_agents(lambda _: AgentPortrayalStyle())
    sr.render()

    spec = sr.canvas.to_dict()
    structure_layer = spec["layer"][0]
    assert structure_layer["mark"]["type"] == "rule"
    for channel in ("x", "y"):
        axis = structure_layer["encoding"][channel]["axis"]
        assert axis["grid"] is False
        assert axis["tickMinStep"] == 1
        assert axis["format"] == "d"


def _colorbar_labels(sr):
    """Labels of the colorbars drawn by either backend."""
    if sr.backend == "matplotlib":
        return [cbar.ax.get_ylabel() for cbar in sr.backend_renderer._active_colorbars]
    return [
        encoding[channel]["legend"]["title"]
        for encoding in _layer_encodings(sr.canvas.to_dict())
        for channel in ("fill", "color")
        if (encoding.get(channel) or {}).get("legend")
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_agents_colorbar_shows_their_color_scale(backend):
    """Colorbar draws the agents' color scale, with its label, in both backends."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_agents(
        lambda _: AgentPortrayalStyle(color=3),
        vmin=0,
        vmax=10,
        colorbar=True,
        colorbar_label="Wealth",
    )
    sr.render()

    assert _colorbar_labels(sr) == ["Wealth"]
    if backend == "matplotlib":
        norm = sr.backend_renderer._active_colorbars[0].mappable.norm
        assert (norm.vmin, norm.vmax) == (0, 10)
        scatter = sr.backend_renderer.ax.collections[-1]
        np.testing.assert_array_equal(
            scatter.get_facecolors()[0], colormaps["viridis"](0.3)
        )


@pytest.mark.parametrize("limits", [{}, {"vmin": 5, "vmax": 5}])
def test_uniform_agent_colorbar_matches_scatter(limits):
    """A single color and tick show the shared value without changing the scatter norm."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    other = CellAgent(model)
    other.cell = model.grid[(1, 1)]
    wealth = 5
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_agents(
        lambda agent: AgentPortrayalStyle(
            color=wealth if agent is other else 5, alpha=0.6
        ),
        cmap="plasma",
        colorbar=True,
        **limits,
    )
    sr.render()

    (bar,) = sr.backend_renderer._active_colorbars
    scatter = sr.backend_renderer.ax.collections[-1]
    face = scatter.get_facecolors()[0]
    np.testing.assert_array_equal(face, colormaps["plasma"](0.0, alpha=0.6))
    np.testing.assert_array_equal(bar.mappable.to_rgba(5), face)
    assert scatter.get_clim() == (5, 5)
    assert (bar.vmin, bar.vmax) == (4.5, 5.5)
    np.testing.assert_array_equal(bar.get_ticks(), [5])
    assert bar.cmap.N == 1

    if not limits:
        wealth = 8
        sr.draw_agents()
        bar = sr.backend_renderer._active_colorbars[-1]
        assert (bar.vmin, bar.vmax) == (5, 8)
        assert bar.cmap.name == "plasma"


def test_space_with_colorbars_keeps_its_size_when_drawn_again():
    """The space gets back what the old colorbars took, so new ones take the same."""
    model = _grid_model(OrthogonalMooreGrid, (10, 10))
    for name in ("sugar", "spice", "water"):
        model.grid.create_property_layer(name, default_value=1.0)
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_property_layer(PropertyLayerStyle(colormap="viridis", colorbar=True))

    def draw_in_app():
        solara.render(SpaceRendererComponent(model, sr), handle_error=False)

    widths = []
    for draw in (sr.render, sr.render, draw_in_app, draw_in_app):
        draw()
        assert _colorbar_labels(sr) == ["sugar", "spice", "water"]
        sr.canvas.figure.draw_without_rendering()
        widths.append(sr.canvas.get_window_extent().width)
    # The app has already drawn the figure once
    assert widths[1] == pytest.approx(widths[0])
    assert widths[3] == pytest.approx(widths[2])


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize(("color", "colorbar"), [(3, False), ("red", True)])
def test_agents_colorbar_only_with_the_option_and_number_colors(
    backend, color, colorbar
):
    """No colorbar unless asked for, and a warning for colors that aren't numbers."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_agents(lambda _: AgentPortrayalStyle(color=color), colorbar=colorbar)
    expected_warning = (
        pytest.warns(UserWarning, match="needs agent colors that are numbers")
        if colorbar
        else contextlib.nullcontext()
    )
    with expected_warning:
        sr.render()
        assert _colorbar_labels(sr) == []


def test_colorbar_label_needs_colorbar():
    """A colorbar label without a colorbar is a mistake, for agents and layers."""
    sr = SpaceRenderer(_grid_model(OrthogonalMooreGrid, (5, 5)), backend="altair")
    with pytest.raises(ValueError, match="colorbar_label"):
        sr.setup_agents(lambda _: AgentPortrayalStyle(), colorbar_label="Wealth")
    with pytest.raises(ValueError, match="colorbar_label"):
        PropertyLayerStyle(colormap="viridis", colorbar=False, colorbar_label="Food")


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize(("label", "expected"), [(None, "food"), ("Food", "Food")])
def test_property_layer_colorbar_label(backend, label, expected):
    """A property layer's colorbar shows its label, or else the layer's name."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    model.grid.create_property_layer("food", default_value=1.0)
    sr = SpaceRenderer(model, backend=backend)
    sr.setup_property_layer(
        lambda _: PropertyLayerStyle(colormap="viridis", colorbar_label=label)
    )
    sr.render()

    assert _colorbar_labels(sr) == [expected]


def test_uniform_property_layer_colorbar_matches_image():
    """A uniform layer shows one color and tick until its values diverge."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    model.grid.create_property_layer("temperature", default_value=20.0)
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_property_layer(
        lambda _: PropertyLayerStyle(colormap="viridis", colorbar=True)
    )
    sr.render()

    (bar,) = sr.backend_renderer._active_colorbars
    image = sr.backend_renderer.ax.images[0]
    np.testing.assert_array_equal(bar.mappable.to_rgba(20.0), image.to_rgba(20.0))
    np.testing.assert_array_equal(bar.get_ticks(), [20.0])
    assert bar.cmap.N == 1

    model.grid.temperature[0, 0] = 25.0
    sr.render()
    (bar,) = sr.backend_renderer._active_colorbars
    assert (bar.vmin, bar.vmax) == (20.0, 25.0)
    assert bar.cmap.name == "viridis"


def _pixels(sr):
    """Draw a Matplotlib renderer's figure and return its pixels."""
    canvas = FigureCanvasAgg(sr.canvas.figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())


@pytest.mark.parametrize("grid_class", [OrthogonalMooreGrid, HexGrid])
@pytest.mark.parametrize("layer_style", [{"color": "red"}, {"colormap": "viridis"}])
def test_matplotlib_render_again_shows_current_state(grid_class, layer_style):
    """A second render() looks like a first render() of the changed model."""
    model = _grid_model(grid_class, (5, 5))
    model.grid.create_property_layer("food", default_value=1.0)
    model.grid.food[0, 0] = 5.0

    def render_new():
        return (
            SpaceRenderer(model, backend="matplotlib")
            .setup_agents(lambda _: AgentPortrayalStyle())
            .setup_property_layer(
                lambda _: PropertyLayerStyle(**layer_style, colorbar=False)
            )
            .render()
        )

    sr = render_new()
    before = _pixels(sr)

    model.agents[0].cell = model.grid[3, 2]
    model.grid.food[4, 4] = 9.0
    sr.draw_agents()  # drawn outside render(), so render() has to replace it too
    sr.render()

    after = _pixels(sr)
    assert not np.array_equal(after, before)
    np.testing.assert_array_equal(after, _pixels(render_new()))


@pytest.mark.parametrize("change", [_add_and_remove_a_node, _replace_a_node])
def test_matplotlib_render_again_shows_changed_network(change):
    """A second render() draws a network with its current nodes and agents."""
    model = mesa.Model(rng=42)
    network = model.grid = Network(nx.path_graph(4), random=model.random)
    agent = CellAgent(model)
    agent.cell = network[0]

    def render_new():
        sr = SpaceRenderer(model, backend="matplotlib")
        return sr.setup_agents(lambda _: AgentPortrayalStyle()).render()

    sr = render_new()
    before = _pixels(sr)

    change(network)
    agent.cell = list(network.all_cells)[-1]  # the new node
    sr.render()

    after = _pixels(sr)
    assert not np.array_equal(after, before)
    np.testing.assert_array_equal(after, _pixels(render_new()))


def test_matplotlib_render_again_moves_image_markers(tmp_path):
    """A second render() draws an image marker once, at the current position."""
    marker = str(tmp_path / "marker.png")
    Image.new("RGB", (8, 8), "blue").save(marker)
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_agents(lambda _: AgentPortrayalStyle(marker=marker)).render()

    model.agents[0].cell = model.grid[3, 2]
    sr.render()

    (images,) = sr.canvas.artists
    assert images.positions.tolist() == [[3, 2]]


def test_matplotlib_render_again_replaces_colorbars():
    """A second render() replaces the colorbars instead of adding more."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    model.grid.create_property_layer("food", default_value=1.0)
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_agents(
        lambda _: AgentPortrayalStyle(color=3), colorbar=True, colorbar_label="Wealth"
    )
    sr.setup_property_layer(lambda _: PropertyLayerStyle(colormap="viridis"))
    sr.render()
    sr.render()

    assert _colorbar_labels(sr) == ["food", "Wealth"]
    assert len(sr.canvas.figure.axes) == 3  # the space and two colorbars


def test_matplotlib_render_again_keeps_artists_of_the_user():
    """render() only replaces what the renderer drew, not what a user added."""
    model = _grid_model(OrthogonalMooreGrid, (5, 5))
    sr = SpaceRenderer(model, backend="matplotlib")
    sr.setup_agents(lambda _: AgentPortrayalStyle())
    (line,) = sr.canvas.plot([0, 4], [0, 4])
    sr.render()
    text = sr.canvas.text(2, 2, "note")
    sr.render()

    assert line in sr.canvas.lines
    assert text in sr.canvas.texts


class _Citizen(Agent):
    """Someone with a place in two spaces, as in the docs of the locations."""

    home = CellLocation("city")
    view = ContinuousLocation("opinion")


class _Town(mesa.Model):
    """A model whose spaces have names of their own."""

    def __init__(self, size=5):
        super().__init__(rng=42)
        self.city = OrthogonalMooreGrid((size, size), random=self.random)
        self.opinion = ContinuousSpace([[-1, 1], [-1, 1]], random=self.random)
        citizen = _Citizen(self)
        citizen.home = self.city[size - 1, 0]
        citizen.view = (0.5, -0.5)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
@pytest.mark.parametrize(
    ("space", "place"), [("city", (4, 0)), ("opinion", (0.5, -0.5))]
)
def test_space_with_its_own_name_is_drawn(backend, space, place):
    """The renderer draws the space it was given the name of."""
    model = _Town()
    renderer = SpaceRenderer(model, backend=backend, space=space)
    renderer.setup_agents(lambda _: AgentPortrayalStyle()).setup_structure().render()

    assert renderer.space is getattr(model, space)
    if backend == "matplotlib":
        collections = renderer.canvas.collections
        (agents,) = (c for c in collections if isinstance(c, PathCollection))
        drawn = agents.get_offsets()[0]
    else:
        drawn = renderer.agent_mesh.data[["x", "y"]].iloc[0]
    np.testing.assert_allclose(np.asarray(drawn, dtype=float), place)


def test_space_with_its_own_name_needs_the_option():
    """Without grid or space, the error says how to draw a space with another name."""
    with pytest.raises(ValueError, match=r'SpaceRenderer\(model, space="city"\)'):
        SpaceRenderer(_Town(5))


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_renderer_follows_a_new_model(backend):
    """On Reset, a renderer finds the space with the same name, and fits its frame."""
    renderer = SpaceRenderer(_Town(5), backend=backend, space="city")
    renderer.setup_agents(lambda _: AgentPortrayalStyle())
    new_model = _Town(9)

    assert copy_renderer(renderer, new_model).space is new_model.city

    solara.render(SpaceRendererComponent(new_model, renderer), handle_error=False)
    assert renderer.space is new_model.city
    assert renderer.space_drawer.get_viz_limits() == (-0.5, 8.5, -0.5, 8.5)


def test_renderer_with_only_a_layer_follows_a_new_model():
    """A map that shows only a property layer draws every cell of a larger grid."""

    def heat_model(size):
        model = mesa.Model(rng=42)
        model.grid = HexGrid((size, size), random=model.random)
        model.grid.create_property_layer("heat")
        return model

    renderer = SpaceRenderer(heat_model(4))
    renderer.setup_property_layer(PropertyLayerStyle(colormap="viridis"))
    solara.render(SpaceRendererComponent(heat_model(6), renderer), handle_error=False)

    (hexagons,) = renderer.canvas.collections
    assert len(hexagons.get_paths()) == 36


def test_copy_renderer_of_a_subclass_with_its_own_init():
    """A subclass that doesn't know the space option can still be reset."""

    class MyRenderer(SpaceRenderer):
        def __init__(self, model, backend="matplotlib"):
            super().__init__(model, backend)

    model = _grid_model(OrthogonalMooreGrid, (4, 4))
    new_model = _grid_model(OrthogonalMooreGrid, (6, 6))
    assert copy_renderer(MyRenderer(model), new_model).space is new_model.grid


class _Person(CellAgent):
    def __init__(self, model, cell, wealth=0):
        super().__init__(model)
        self.cell = cell
        self.wealth = wealth


class _PeopleModel(mesa.Model):
    def __init__(self, space=None):
        super().__init__(rng=42)
        self.grid = space or OrthogonalMooreGrid((4, 4), random=self.random)
        self.grid.create_property_layer("heat", default_value=0.0)
        for cell in list(self.grid.all_cells)[:2]:
            _Person(self, cell)

    def step(self):
        for agent in list(self.agents):
            agent.wealth += 0.5
            self.halfway()
        self.grid.heat[...] = self.time

    def halfway(self):
        pass


def _draw_page(renderer, model):
    """Draw the space as a page does."""
    _, rc = solara.render(SpaceRendererComponent(model, renderer), handle_error=False)
    rc.close()


def _drawn_heat(renderer, model):
    """Return the drawn value of each cell."""
    renderer.use_last_snapshot(model)
    with patch.object(renderer.backend_renderer, "draw_property_layer") as draw:
        renderer.draw_property_layer()
    _, layers, _ = draw.call_args.args
    return layers["heat"]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_portrayal_gets_rows_of_a_snapshot(backend):
    """With attributes, the portrayal gets rows with the place, class and attributes."""
    model = _PeopleModel()
    CellAgent(model).cell = model.grid[(3, 1)]  # has no wealth
    rows = []

    def portrayal(row):
        rows.append(vars(row))
        return AgentPortrayalStyle()

    renderer = SpaceRenderer(model, backend=backend).setup_agents(portrayal, "wealth")
    renderer.draw_agents()
    assert rows == [
        {"time": 0, "x": 0, "y": 0, "agent_type": "_Person", "wealth": 0},
        {"time": 0, "x": 0, "y": 1, "agent_type": "_Person", "wealth": 0},
        {"time": 0, "x": 3, "y": 1, "agent_type": "CellAgent"},
    ]


def test_missing_attribute_is_explained():
    """The error says which name to add, and that the row isn't the agent."""
    renderer = SpaceRenderer(_PeopleModel()).setup_agents(
        lambda row: AgentPortrayalStyle(size=row.age), "wealth"
    )
    with pytest.raises(AttributeError, match=r"no 'age', only time, x, y.*\['age'\]"):
        renderer.draw_agents()


def test_attribute_that_the_agent_does_not_have_is_an_error():
    """A name that is wrong gives an error, as with the agent, and None is a value."""

    def portrayal(row):
        return AgentPortrayalStyle(color="red" if row.partner else "green")

    model = _PeopleModel()
    renderer = SpaceRenderer(model).setup_agents(portrayal, "partner")
    with pytest.raises(AttributeError, match="no 'partner'"):
        _draw_page(renderer, model)

    first, second = model.agents
    first.partner = None
    second.partner = first.unique_id
    model.run_for(1)
    _draw_page(renderer, model)


@pytest.mark.parametrize("name", ["time", "x", "y", "agent_type"])
def test_attribute_that_every_row_has_is_explained(name):
    """The error names the attribute, and the renderer stays as it was."""
    renderer = SpaceRenderer(_PeopleModel()).setup_agents(
        lambda _: AgentPortrayalStyle(), "wealth"
    )
    with pytest.raises(ValueError, match=f"can't include '{name}'"):
        renderer.setup_agents(lambda _: AgentPortrayalStyle(), ["wealth", name])
    assert renderer.agent_attributes == ["wealth"]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_page_draws_the_last_recorded_time(backend):
    """The page draws the agents and layers of the time that the model left last."""
    wealths = []

    def portrayal(row):
        wealths.append(row.wealth)
        return AgentPortrayalStyle()

    model = _PeopleModel()
    renderer = SpaceRenderer(model, backend=backend).setup_agents(portrayal, "wealth")
    renderer.setup_property_layer(PropertyLayerStyle(color="red", vmin=0, vmax=5))

    def drawn():
        wealths.clear()
        _draw_page(renderer, model)
        (heat,) = np.unique(_drawn_heat(renderer, model))
        return wealths.copy(), heat

    halfway = []
    model.halfway = lambda: halfway.append(drawn())

    assert drawn() == ([0, 0], 0)  # nothing is recorded yet, so this is the model now
    model.run_for(1)
    assert drawn() == ([0, 0], 0)
    model.run_for(1)
    assert drawn() == ([0.5, 0.5], 1)
    assert halfway[2:] == [([0.5, 0.5], 1)] * 2  # during the step at time 2

    # Outside the page, a drawing still shows the model as it is now
    wealths.clear()
    if backend == "matplotlib":
        renderer.backend_renderer.clear()
    _draw_page(renderer, model)
    wealths.clear()
    renderer.draw_agents()
    assert wealths == [1, 1]

    model.remove_all_agents()
    model.run_for(1)
    assert drawn()[0] == []
    model.stop()
    assert drawn() == ([], 3)  # the final state


def test_time_that_is_recorded_during_a_drawing():
    """If a thread runs the model, the agents of a newer time are drawn too."""
    model = _PeopleModel()
    renderer = SpaceRenderer(model).setup_agents(lambda _: AgentPortrayalStyle(), [])
    _draw_page(renderer, model)
    model.run_for(1)
    summary = renderer._recorder.summary()
    model.run_for(1)
    with patch.object(renderer._recorder, "summary", return_value=summary):
        renderer.use_last_snapshot(model)
    assert renderer.snapshot["agents"]["time"].to_pylist() == [1, 1]


def test_page_starts_again_with_other_attributes():
    """Another portrayal, and the new model of a Reset, get their own snapshots."""
    model = _PeopleModel()
    renderer = SpaceRenderer(model).setup_agents(lambda _: AgentPortrayalStyle(), [])
    _draw_page(renderer, model)
    model.run_for(2)

    rows = []

    def portrayal(row):
        rows.append((row.agent_type, row.unique_id))
        return AgentPortrayalStyle()

    renderer.setup_agents(portrayal, "unique_id")
    _draw_page(renderer, model)
    assert rows == [("_Person", 1), ("_Person", 2)]

    renderer.setup_property_layer(PropertyLayerStyle(color="red", vmin=0, vmax=5))
    _draw_page(renderer, model)
    model.run_for(1)
    assert (_drawn_heat(renderer, model) == 2).all()

    # A component keeps its renderer after a Reset, and the main renderer is copied
    for copied in (False, True):
        new_model = _PeopleModel()
        new_model.agents[0].remove()
        rows.clear()
        if copied:
            renderer = copy_renderer(renderer, new_model)
        _draw_page(renderer, new_model)
        assert rows == [("_Person", 2)]


def test_only_the_last_portrayal_is_recorded():
    """If the agents or layers are set up again, their old recorder is gone."""
    model = _PeopleModel()
    renderer = SpaceRenderer(model)
    for _ in range(2):
        renderer.setup_agents(lambda _: AgentPortrayalStyle(), "wealth")
        _draw_page(renderer, model)
        renderer.setup_property_layer(PropertyLayerStyle(color="red", vmin=0, vmax=5))
        _draw_page(renderer, model)

    taken = []
    for state in model.states:
        state.take_snapshot = Mock(wraps=state.take_snapshot)
        taken.append(state.take_snapshot)
    model.run_for(1)
    assert [snapshot.call_count for snapshot in taken[-2:]] == [1, 1]
    assert sum(snapshot.call_count for snapshot in taken) == 2


def test_space_on_a_closed_page_is_recorded():
    """A space that is opened later shows the same moment as the rest of the page."""
    model = _PeopleModel()
    wealths = []

    def portrayal(row):
        wealths.append(row.wealth)
        return AgentPortrayalStyle()

    renderer = SpaceRenderer(model).setup_agents(portrayal, "wealth")
    space = create_space_component(renderer)
    _, rc = solara.render(
        ComponentsView([(lambda _: solara.Text("first"), 0), (space, 1)], model),
        handle_error=False,
    )
    rc.close()
    assert wealths == []
    model.run_for(3)
    _draw_page(renderer, model)
    assert wealths == [1, 1]


def test_portrayal_without_attributes_gets_the_agents():
    """Then the page draws the model as it is now, also its layers."""
    model = _PeopleModel()
    agents = []

    def portrayal(agent):
        agents.append(agent)
        return AgentPortrayalStyle()

    renderer = SpaceRenderer(model).setup_agents(portrayal)
    renderer.setup_property_layer(PropertyLayerStyle(color="red"))
    model.run_for(3)
    _draw_page(renderer, model)
    assert agents == list(model.agents)
    assert (_drawn_heat(renderer, model) == 3).all()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_page_draws_the_recorded_nodes_of_a_layer(backend):
    """A layer has the nodes of its own time, also if one of them is gone now."""
    model = _PeopleModel(Network(nx.path_graph(4), random=random.Random(42)))
    renderer = SpaceRenderer(model, backend=backend)
    renderer.setup_property_layer(PropertyLayerStyle(color="red", vmin=0, vmax=5))
    _draw_page(renderer, model)
    positions = [cell.position for cell in model.grid.all_cells]
    model.run_for(1)
    model.grid.remove_cell(model.grid[3])

    assert len(_drawn_heat(renderer, model)) == 4
    np.testing.assert_allclose([*renderer.space_drawer.pos.values()], positions)
    _draw_page(renderer, model)
    model.run_for(1)
    assert len(_drawn_heat(renderer, model)) == 3
    assert len(renderer.space_drawer.pos) == 3


def test_page_draws_layers_that_are_added_and_removed():
    """The layers can change during a run."""
    model = _PeopleModel()
    renderer = SpaceRenderer(model).setup_property_layer(
        lambda _: PropertyLayerStyle(color="red", vmin=0, vmax=5, colorbar=False)
    )
    _draw_page(renderer, model)
    model.run_for(1)
    model.grid.create_property_layer("rain", default_value=2)
    # This can't be drawn or recorded, but it doesn't stop the model
    model.grid.create_property_layer("notes", default_value=None, dtype=object)
    _draw_page(renderer, model)
    model.run_for(1)
    renderer.use_last_snapshot(model)
    layers = renderer._recorder.datasets["layers"].state
    assert set(layers.read(renderer.snapshot["layers"])) == {"empty", "heat", "rain"}
    model.grid.remove_property_layer("rain")
    _draw_page(renderer, model)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_model_on_a_page_can_be_copied(backend):
    """The states of the space don't hold on to the drawing."""
    model = _PeopleModel()
    renderer = SpaceRenderer(model, backend=backend).setup_agents(
        lambda _: AgentPortrayalStyle(), "wealth"
    )
    renderer.setup_property_layer(PropertyLayerStyle(color="red", vmin=0, vmax=5))
    _draw_page(renderer, model)
    model.run_for(1)
    for copied in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):  # noqa: S301
        copied.run_for(1)
        assert [agent.wealth for agent in copied.agents] == [1, 1]


def test_rows_have_the_dimensions_that_are_drawn():
    """In a space with three dimensions, x and y are the two that are drawn."""
    model = _continuous_model((10, 10, 10))
    (agent,) = model.agents
    agent.position = [1, 2, 3]
    rows = []

    def portrayal(row):
        rows.append((row.x, row.y))
        return AgentPortrayalStyle()

    renderer = SpaceRenderer(model).setup_structure(viz_dims=(2, 0))
    renderer.setup_agents(portrayal, []).draw_agents()
    assert rows == [(3, 1)]
