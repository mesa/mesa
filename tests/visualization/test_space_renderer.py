"""Test cases for the SpaceRenderer class in Mesa."""

import random
from unittest.mock import MagicMock, patch

import altair as alt
import numpy as np
import pytest
from matplotlib import pyplot as plt

import mesa
from mesa.discrete_space import (
    CellAgent,
    HexGrid,
    Network,
    OrthogonalMooreGrid,
    VoronoiGrid,
)
from mesa.visualization.backends import altair_backend, matplotlib_backend
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle
from mesa.visualization.space_drawers import (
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

    polygons = np.concatenate(
        [np.asarray(cell.properties["polygon"]) for cell in grid.all_cells]
    )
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
            assert actual_limits == pytest.approx(expected_limits)
            assert np.all(polygons[:, 0] >= actual_limits[0])
            assert np.all(polygons[:, 0] <= actual_limits[1])
            assert np.all(polygons[:, 1] >= actual_limits[2])
            assert np.all(polygons[:, 1] <= actual_limits[3])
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
        assert np.all(polygons[:, 0] >= actual_limits[0])
        assert np.all(polygons[:, 0] <= actual_limits[1])
        assert np.all(polygons[:, 1] >= actual_limits[2])
        assert np.all(polygons[:, 1] <= actual_limits[3])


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
        model, "grid", new=Network(G=MagicMock(), random=random.Random(42))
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


def test_empty_property_layer_portrayal_returns_none_colorbar():
    """An empty legacy portrayal skips all layers and returns no colorbar."""
    sr = SpaceRenderer(CustomModel(), backend="matplotlib")

    with pytest.warns(FutureWarning):
        result = sr.setup_property_layer({}).draw_property_layer()

    assert result[0] is sr.backend_renderer.ax
    assert result[1] is None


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

    # the grid structure, the property layer chart, then the agents on top
    assert len(chart.layer) == (3 if with_agents else 2)
    assert isinstance(chart.layer[1], alt.LayerChart)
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
    assert [{"scheme": "viridis", "domain": [0, 3]}] in scales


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
        chart = sr.canvas.layer[1]
        data = next(iter(chart.to_dict()["datasets"].values()))
        max_idx = max(data, key=lambda row: row["value"])["cell"]
        assert cells[max_idx].coordinate == (3, 0)
