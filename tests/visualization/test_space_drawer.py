"""Test space drawer classes for various grid types."""

import random
import subprocess
import sys
import warnings
from enum import IntEnum, StrEnum
from unittest.mock import MagicMock, patch
from uuid import UUID

import altair as alt
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from mesa import Model
from mesa.discrete_space import (
    CellAgent,
    HexGrid,
    Network,
    OrthogonalMooreGrid,
    VoronoiGrid,
)
from mesa.experimental.continuous_space import (
    ContinuousSpace,
    ContinuousSpaceAgent,
)
from mesa.visualization import SpaceRenderer
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.space_drawers import (
    ContinuousSpaceDrawer,
    HexSpaceDrawer,
    NetworkSpaceDrawer,
    OrthogonalSpaceDrawer,
    VoronoiSpaceDrawer,
)


@pytest.fixture
def orthogonal_grid():  # noqa: D103
    return OrthogonalMooreGrid([5, 5], random=random.Random(42))


@pytest.fixture
def hex_grid():  # noqa: D103
    return HexGrid([5, 5], random=random.Random(42))


@pytest.fixture
def continuous_space():  # noqa: D103
    return ContinuousSpace(((0, 10), (0, 10)), torus=False, random=random.Random(42))


@pytest.fixture
def network_grid():  # noqa: D103
    G = nx.Graph()  # noqa: N806
    G.add_nodes_from([0, 1, 2])
    G.add_edges_from([(0, 1), (1, 2)])
    return Network(G, random=random.Random(42))


@pytest.fixture
def voronoi_space():  # noqa: D103
    points = [(0, 0), (1, 0), (0, 1), (1, 1)]
    return VoronoiGrid(points, random=random.Random(42))


class TestOrthogonalSpaceDrawer:
    """Test cases for OrthogonalSpaceDrawer class."""

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib(self, mock_subplots, orthogonal_grid):  # noqa: D102
        mock_ax = MagicMock()
        mock_fig = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        drawer = OrthogonalSpaceDrawer(orthogonal_grid)
        ax = drawer.draw_matplotlib()

        assert ax == mock_ax
        mock_ax.set_xlim.assert_called_with(drawer.viz_xmin, drawer.viz_xmax)
        mock_ax.set_ylim.assert_called_with(drawer.viz_ymin, drawer.viz_ymax)

    def test_draw_matplotlib_grid_lines(self):
        """Grid lines run along every cell edge, as one collection per direction."""
        grid = OrthogonalMooreGrid([4, 3], random=random.Random(42))
        ax = Figure().add_subplot()

        OrthogonalSpaceDrawer(grid).draw_matplotlib(ax, color="red", linewidth=2)

        vertical, horizontal = ax.collections
        assert isinstance(vertical, LineCollection)
        assert isinstance(horizontal, LineCollection)
        assert [seg.tolist() for seg in vertical.get_segments()] == [
            [[x, -0.5], [x, 2.5]] for x in (-0.5, 0.5, 1.5, 2.5, 3.5)
        ]
        assert [seg.tolist() for seg in horizontal.get_segments()] == [
            [[-0.5, y], [3.5, y]] for y in (-0.5, 0.5, 1.5, 2.5)
        ]
        for lines in (vertical, horizontal):
            assert to_hex(lines.get_color()[0]) == "#ff0000"
            assert lines.get_linewidth()[0] == 2

    @pytest.mark.parametrize("colors", ["red", ["red", "blue"]])
    def test_draw_matplotlib_grid_line_colors(self, orthogonal_grid, colors):
        """The native Matplotlib colors argument sets both sets of grid lines."""
        ax = Figure().add_subplot()
        OrthogonalSpaceDrawer(orthogonal_grid).draw_matplotlib(ax, colors=colors)
        expected = ["#ff0000"] if isinstance(colors, str) else ["#ff0000", "#0000ff"]
        for lines in ax.collections:
            assert [to_hex(color) for color in lines.get_colors()] == expected

    def test_draw_altair(self, orthogonal_grid):  # noqa: D102
        drawer = OrthogonalSpaceDrawer(orthogonal_grid)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.Chart)
        assert chart.encoding.x.shorthand == "x:Q"
        assert chart.encoding.y.shorthand == "y:Q"
        spec = chart.to_dict()
        mark = spec["mark"]
        assert mark["type"] == "rule"
        assert mark["color"] == to_hex("gray", keep_alpha=True)
        assert mark["strokeDash"] == pytest.approx([100 / 72, 1.65 * 100 / 72])
        assert mark["strokeWidth"] == pytest.approx(100 / 72)
        for channel in ("x", "y"):
            axis = spec["encoding"][channel]["axis"]
            assert axis["grid"] is False
            assert axis["tickMinStep"] == 1
            assert axis["format"] == "d"
        assert len(chart.data) == orthogonal_grid.width + orthogonal_grid.height + 2
        vertical = chart.data[chart.data["x"] == chart.data["x2"]]
        horizontal = chart.data[chart.data["y"] == chart.data["y2"]]
        assert vertical["x"].tolist() == pytest.approx(
            [x - 0.5 for x in range(orthogonal_grid.width + 1)]
        )
        assert horizontal["y"].tolist() == pytest.approx(
            [y - 0.5 for y in range(orthogonal_grid.height + 1)]
        )

    def test_get_viz_limits(self, orthogonal_grid):  # noqa: D102
        drawer = OrthogonalSpaceDrawer(orthogonal_grid)
        limits = drawer.get_viz_limits()
        assert limits == (-0.5, 4.5, -0.5, 4.5)

    @pytest.mark.parametrize(("width", "height"), [(6, 3), (6, 1), (1, 6)])
    def test_draw_matplotlib_uses_integer_ticks(self, width, height):
        """Matplotlib orthogonal grids label whole cell indices on small grids."""
        grid = OrthogonalMooreGrid((width, height), random=random.Random(42))
        ax = OrthogonalSpaceDrawer(grid).draw_matplotlib()
        try:
            xticks = [t for t in ax.get_xticks() if -0.5 <= t <= width - 0.5]
            yticks = [t for t in ax.get_yticks() if -0.5 <= t <= height - 0.5]
            assert xticks == list(range(width))
            assert yticks == list(range(height))
        finally:
            plt.close(ax.figure)


class TestHexSpaceDrawer:
    """Test cases for HexSpaceDrawer class."""

    def test_init(self, hex_grid):  # noqa: D102
        drawer = HexSpaceDrawer(hex_grid)
        assert drawer.space == hex_grid
        assert len(drawer.hexagons) == hex_grid.width * hex_grid.height
        assert hasattr(drawer, "x_spacing")
        assert hasattr(drawer, "y_spacing")
        assert hasattr(drawer, "s_default")

    def test_get_unique_edges(self, hex_grid):  # noqa: D102
        drawer = HexSpaceDrawer(hex_grid)
        edges = drawer._get_unique_edges()
        assert isinstance(edges, set)
        assert all(isinstance(e, tuple) for e in edges)

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib(self, mock_subplots, hex_grid):  # noqa: D102
        mock_ax = MagicMock()
        mock_fig = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        drawer = HexSpaceDrawer(hex_grid)
        ax = drawer.draw_matplotlib(ax=mock_ax)

        assert ax == mock_ax
        assert mock_ax.add_collection.called
        collection = mock_ax.add_collection.call_args[0][0]
        assert isinstance(collection, LineCollection)

    def test_draw_altair(self, hex_grid):  # noqa: D102
        drawer = HexSpaceDrawer(hex_grid)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.Chart)
        assert chart.mark.type == "line"
        assert chart.encoding.detail.shorthand == "edge_id:N"
        mark = chart.to_dict()["mark"]
        assert mark["strokeDash"] == pytest.approx([100 / 72, 1.65 * 100 / 72])
        assert mark["strokeWidth"] == pytest.approx(100 / 72)

    def test_draw_altair_uses_integer_ticks(self, hex_grid):
        """Altair hex grids use whole-number ticks on both axes."""
        encoding = HexSpaceDrawer(hex_grid).draw_altair().to_dict()["encoding"]
        for channel in ("x", "y"):
            assert encoding[channel]["axis"]["tickMinStep"] == 1
            assert encoding[channel]["axis"]["format"] == "d"

    def test_get_viz_limits(self, hex_grid):  # noqa: D102
        drawer = HexSpaceDrawer(hex_grid)
        limits = drawer.get_viz_limits()
        assert len(limits) == 4
        assert all(isinstance(limit, int | float) for limit in limits)

    @pytest.mark.parametrize(
        ("width", "height"), [(1, 1), (6, 1), (6, 2), (6, 4), (6, 5)]
    )
    def test_symmetric_margins_around_hexagons(self, width, height):
        """Plot limits leave equal margins on opposite sides for all heights."""
        grid = HexGrid((width, height), random=random.Random(1))
        drawer = HexSpaceDrawer(grid)
        xs = [v[0] for verts in drawer.hexagons for v in verts]
        ys = [v[1] for verts in drawer.hexagons for v in verts]

        left = min(xs) - drawer.viz_xmin
        right = drawer.viz_xmax - max(xs)
        bottom = min(ys) - drawer.viz_ymin
        top = drawer.viz_ymax - max(ys)

        assert left == pytest.approx(right)
        assert bottom == pytest.approx(top)
        assert left > 0
        assert bottom > 0


class TestNetworkSpaceDrawer:
    """Test cases for NetworkSpaceDrawer class."""

    @pytest.mark.parametrize(
        ("positions", "size"),
        [
            ([(0, 0), (2, 0)], (2.2, 0.2)),
            ([(1, 4e-8), (-1, -4e-8)], (2.2, 0.2)),  # flat, up to rounding errors
            ([(0, 0), (0, 2)], (0.2, 2.2)),
            ([(0, 0)], (0.1, 0.1)),
            ([(0, 0), (1, 20)], (1.1, 22)),
        ],
    )
    def test_limits(self, positions, size):
        """A flat axis gets the margin of the other one, instead of no size at all."""
        graph = nx.path_graph(len(positions))
        network = Network(
            graph, layout=dict(enumerate(positions)), random=random.Random(42)
        )
        drawer = NetworkSpaceDrawer(network)
        assert drawer.viz_xmax - drawer.viz_xmin == pytest.approx(size[0])
        assert drawer.viz_ymax - drawer.viz_ymin == pytest.approx(size[1])

    @patch("networkx.draw_networkx_nodes")
    @patch("networkx.draw_networkx_edges")
    def test_draw_matplotlib(self, mock_edges, mock_nodes, network_grid):  # noqa: D102
        mock_ax = MagicMock()
        drawer = NetworkSpaceDrawer(network_grid)
        drawer.draw_matplotlib(ax=mock_ax)

        mock_nodes.assert_called_once()
        mock_edges.assert_called_once()
        mock_ax.set_axis_off.assert_called_once()

    @patch("matplotlib.pyplot.subplots")
    @patch("networkx.draw_networkx_nodes")
    @patch("networkx.draw_networkx_edges")
    def test_draw_matplotlib_figsize_dpi(
        self, mock_edges, mock_nodes, mock_subplots, network_grid
    ):
        """figsize/dpi size the figure created when no ax is given."""
        mock_ax = MagicMock()
        mock_subplots.return_value = (MagicMock(), mock_ax)

        drawer = NetworkSpaceDrawer(network_grid)
        ax = drawer.draw_matplotlib(figsize=(5, 5), dpi=80)

        assert ax == mock_ax
        mock_subplots.assert_called_once_with(figsize=(5, 5), dpi=80)
        mock_nodes.assert_called_once()
        mock_edges.assert_called_once()

    def test_draw_matplotlib_figsize_dpi_with_ax(self, network_grid):
        """figsize/dpi are accepted (and ignored) when an ax is given."""
        ax = Figure().add_subplot()
        drawer = NetworkSpaceDrawer(network_grid)

        result = drawer.draw_matplotlib(ax, figsize=(5, 5), dpi=80)

        assert result is ax
        assert len(ax.collections) >= 1

    def test_draw_altair(self, network_grid):  # noqa: D102
        drawer = NetworkSpaceDrawer(network_grid)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.LayerChart)
        assert len(chart.layer) == 2

    def test_draw_altair_figsize_dpi(self, network_grid):
        """figsize/dpi warn instead of reaching chart properties."""
        drawer = NetworkSpaceDrawer(network_grid)
        with pytest.warns(
            UserWarning,
            match="unused with the Altair backend: dpi, figsize",
        ):
            chart = drawer.draw_altair(figsize=(5, 5), dpi=80)

        assert isinstance(chart, alt.LayerChart)
        chart.to_dict()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"node_kwargs": {"color": "red", "size": 30, "alpha": 0.3}},
            {
                "edge_kwargs": {
                    "color": "red",
                    "linewidth": 2,
                    "linestyle": ":",
                    "alpha": 0.3,
                }
            },
        ],
    )
    def test_shared_names_work_in_both_backends(self, network_grid, kwargs):
        """The shared node and edge names draw without warnings in both backends."""
        drawer = NetworkSpaceDrawer(network_grid)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            drawer.draw_matplotlib(Figure().add_subplot(), **kwargs)
            drawer.draw_altair(**kwargs).to_dict()

    def test_shared_names_in_matplotlib(self, network_grid):
        """Shared names set the same properties as the networkx names."""
        drawer = NetworkSpaceDrawer(network_grid)
        ax = drawer.draw_matplotlib(
            Figure().add_subplot(),
            node_kwargs={"color": "red", "size": 30, "alpha": 0.3},
            edge_kwargs={"color": "blue", "linewidth": 2, "alpha": 0.4},
        )
        nodes = next(c for c in ax.collections if not isinstance(c, LineCollection))
        edges = next(c for c in ax.collections if isinstance(c, LineCollection))
        assert to_hex(nodes.get_facecolor()[0]) == "#ff0000"
        assert nodes.get_sizes()[0] == 30
        assert nodes.get_alpha() == 0.3
        assert to_hex(edges.get_color()[0]) == "#0000ff"
        assert edges.get_linewidth()[0] == 2
        assert edges.get_alpha() == 0.4

    def test_shared_names_in_altair(self, network_grid):
        """Shared names are converted to Vega marks in Matplotlib's units."""
        drawer = NetworkSpaceDrawer(network_grid)
        spec = drawer.draw_altair(
            node_kwargs={"color": "red", "size": 30, "alpha": 0.3},
            edge_kwargs={"color": "blue", "linewidth": 2, "linestyle": "-"},
        ).to_dict()
        edge_mark, node_mark = spec["layer"][0]["mark"], spec["layer"][1]["mark"]
        assert node_mark["color"] == "#ff0000ff"
        assert node_mark["size"] == pytest.approx(30 * (100 / 72) ** 2)
        assert node_mark["opacity"] == 0.3
        assert edge_mark["color"] == "#0000ffff"
        assert edge_mark["strokeWidth"] == pytest.approx(2 * 100 / 72)
        assert edge_mark["strokeDash"] == []

    def test_other_backend_names_are_ignored_with_a_warning(self, network_grid):
        """A name only the other backend knows is dropped instead of crashing."""
        drawer = NetworkSpaceDrawer(network_grid)
        with pytest.warns(UserWarning, match="Matplotlib backend: opacity"):
            drawer.draw_matplotlib(Figure().add_subplot(), node_kwargs={"opacity": 0.5})
        with pytest.warns(UserWarning, match="Altair backend: node_color"):
            drawer.draw_altair(node_kwargs={"node_color": "red"}).to_dict()
        with pytest.warns(UserWarning, match="Altair backend: edge_color"):
            drawer.draw_altair(edge_kwargs={"edge_color": "red"}).to_dict()

    def test_native_name_wins_over_shared_name(self, network_grid):
        """If both names set the same property, the backend's own name is used."""
        drawer = NetworkSpaceDrawer(network_grid)
        with pytest.warns(UserWarning, match="color and node_color"):
            ax = drawer.draw_matplotlib(
                Figure().add_subplot(),
                node_kwargs={"color": "red", "node_color": "blue"},
            )
        nodes = next(c for c in ax.collections if not isinstance(c, LineCollection))
        assert to_hex(nodes.get_facecolor()[0]) == "#0000ff"
        with pytest.warns(UserWarning, match="alpha and opacity"):
            spec = drawer.draw_altair(
                edge_kwargs={"alpha": 0.2, "opacity": 0.9}
            ).to_dict()
        assert spec["layer"][0]["mark"]["opacity"] == 0.9

    def test_altair_node_labels(self):
        """Altair serializes UUID and tuple labels while preserving primitive labels."""
        model = Model(rng=42)
        node = UUID(int=1)
        graph = nx.path_graph([node, (2, 3), 4, "5"])
        model.grid = Network(graph, random=model.random)
        for cell in model.grid.all_cells:
            CellAgent(model).cell = cell

        renderer = SpaceRenderer(model, backend="altair")
        renderer.setup_agents(lambda _: AgentPortrayalStyle())
        renderer.render()
        canvas = renderer.canvas
        assert str(node) in canvas.to_json()
        spec = canvas.to_dict()
        labels = [
            row["node"]
            for rows in spec["datasets"].values()
            for row in rows
            if "node" in row
        ]
        assert labels == [str(node), "(2, 3)", 4, "5"]

    @pytest.mark.parametrize("enum_type", [IntEnum, StrEnum])
    def test_altair_enum_node_labels(self, enum_type):
        """Enum nodes show their name, and edges still find their positions."""
        kind = enum_type("Kind", ["DEPOT", "SHOP"])
        grid = Network(nx.path_graph(list(kind)), random=random.Random(42))
        drawer = NetworkSpaceDrawer(grid)

        datasets = drawer.draw_altair().to_dict()["datasets"].values()
        rows = [row for dataset in datasets for row in dataset]

        assert [row["node"] for row in rows if "node" in row] == ["DEPOT", "SHOP"]
        (edge,) = (row for row in rows if "x_source" in row)
        source, target = drawer.pos.values()
        assert (edge["x_source"], edge["y_source"]) == pytest.approx(tuple(source))
        assert (edge["x_target"], edge["y_target"]) == pytest.approx(tuple(target))

    def test_get_viz_limits(self, network_grid):  # noqa: D102
        drawer = NetworkSpaceDrawer(network_grid)
        limits = drawer.get_viz_limits()
        assert len(limits) == 4
        assert all(isinstance(limit, int | float) for limit in limits)

    def test_network_layout_comes_from_network(self):
        """Nodes are drawn where the Network's layout puts them."""
        graph = nx.path_graph(5)
        network = Network(
            graph,
            layout=lambda g: nx.spring_layout(g, seed=0),
            random=random.Random(42),
        )
        drawer = NetworkSpaceDrawer(network)
        expected = nx.spring_layout(graph, seed=0)
        for node in graph:
            assert tuple(drawer.pos[node]) == pytest.approx(tuple(expected[node]))


class TestContinuousSpaceDrawer:
    """Test cases for ContinuousSpaceDrawer class."""

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib(self, mock_subplots, continuous_space):  # noqa: D102
        mock_ax = MagicMock()
        mock_fig = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        drawer = ContinuousSpaceDrawer(continuous_space)
        ax = drawer.draw_matplotlib(ax=mock_ax)

        assert ax == mock_ax
        mock_ax.set_xlim.assert_called_with(drawer.viz_xmin, drawer.viz_xmax)
        mock_ax.set_ylim.assert_called_with(drawer.viz_ymin, drawer.viz_ymax)

    def test_draw_altair(self, continuous_space):  # noqa: D102
        drawer = ContinuousSpaceDrawer(continuous_space)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.Chart)
        assert chart.mark.type == "rect"

    def test_get_viz_limits(self, continuous_space):  # noqa: D102
        drawer = ContinuousSpaceDrawer(continuous_space)
        limits = drawer.get_viz_limits()
        assert len(limits) == 4
        assert all(isinstance(limit, int | float) for limit in limits)

    def test_continuous_space_with_custom_bounds(self):  # noqa: D102
        # Test with custom x_min, y_min
        space = ContinuousSpace(
            ((5, 20), (3, 15)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space)

        expected_xmin = space.x_min - space.width / 20
        expected_xmax = space.x_max + space.width / 20
        expected_ymin = space.y_min - space.height / 20
        expected_ymax = space.y_max + space.height / 20

        assert drawer.viz_xmin == expected_xmin
        assert drawer.viz_xmax == expected_xmax
        assert drawer.viz_ymin == expected_ymin
        assert drawer.viz_ymax == expected_ymax

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_viz_dims_accept_numpy_integers(self, dtype):  # noqa: D102
        space = ContinuousSpace(
            ((0, 10), (0, 20), (0, 100)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space)

        drawer.set_viz_dims((dtype(0), dtype(2)))

        assert drawer.viz_dims == (0, 2)
        assert all(type(dim) is int for dim in drawer.viz_dims)

    def test_viz_dims_projection_updates_bounds(self):  # noqa: D102
        space = ContinuousSpace(
            ((0, 10), (0, 20), (0, 100)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space, viz_dims=(0, 2))

        assert drawer.viz_xmin == pytest.approx(-0.5)
        assert drawer.viz_xmax == pytest.approx(10.5)
        assert drawer.viz_ymin == pytest.approx(-5.0)
        assert drawer.viz_ymax == pytest.approx(105.0)

        assert drawer.project([1, 2, 3]) == (1, 3)

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib_accepts_viz_dims_kwarg(self, mock_subplots):  # noqa: D102
        mock_ax = MagicMock()
        mock_fig = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        space = ContinuousSpace(
            ((0, 10), (0, 20), (0, 100)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space)

        ax = drawer.draw_matplotlib(ax=mock_ax, viz_dims=(1, 2))
        assert ax == mock_ax
        assert drawer.viz_dims == (1, 2)

        mock_ax.set_xlim.assert_called_with(drawer.viz_xmin, drawer.viz_xmax)
        mock_ax.set_ylim.assert_called_with(drawer.viz_ymin, drawer.viz_ymax)

    def test_drawer_rejects_1d_space(self):  # noqa: D102
        space = ContinuousSpace(((0, 1),), torus=False, random=random.Random(42))
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            ContinuousSpaceDrawer(space)

    @pytest.mark.parametrize("viz_dims", [(0,), (0, 1, 2), (0, 0)])
    def test_viz_dims_must_be_two_distinct_indices(self, viz_dims):  # noqa: D102
        space = ContinuousSpace(
            ((0, 1), (0, 1), (0, 1)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space)
        with pytest.raises(
            ValueError, match="viz_dims must contain exactly two distinct dimensions"
        ):
            drawer.set_viz_dims(viz_dims)

    @pytest.mark.parametrize("viz_dims", [(0, 3), (-1, 1)])
    def test_viz_dims_must_be_in_range(self, viz_dims):  # noqa: D102
        space = ContinuousSpace(
            ((0, 1), (0, 1), (0, 1)), torus=False, random=random.Random(42)
        )
        drawer = ContinuousSpaceDrawer(space)
        with pytest.raises(ValueError, match=r"viz_dims must be within"):
            drawer.set_viz_dims(viz_dims)

    def test_draw_matplotlib_ignores_altair_only_options_with_warning(
        self, continuous_space
    ):
        """Altair-only options warn instead of dropping valid Spine kwargs."""
        ax = Figure().add_subplot()
        with pytest.warns(
            UserWarning,
            match="unused with the Matplotlib backend: chart_height, chart_width",
        ):
            ContinuousSpaceDrawer(continuous_space).draw_matplotlib(
                ax=ax,
                chart_width=300,
                chart_height=200,
                color="red",
                bounds=(0, 1),
                fill=False,
            )
        for spine in ax.spines.values():
            assert to_hex(spine.get_edgecolor()) == "#ff0000"
            assert spine.get_bounds() == (0, 1)
            assert spine.get_fill() is False

        model = Model(rng=42)
        model.space = continuous_space
        renderer = SpaceRenderer(model, backend="matplotlib").setup_structure(
            chart_width=300, chart_height=200
        )
        try:
            with pytest.warns(
                UserWarning,
                match="unused with the Matplotlib backend: chart_height, chart_width",
            ):
                renderer.draw_structure()
        finally:
            plt.close(renderer.canvas.figure)

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib_figsize_dpi(self, mock_subplots, continuous_space):
        """figsize/dpi size the figure created when no ax is given."""
        mock_ax = MagicMock()
        mock_subplots.return_value = (MagicMock(), mock_ax)

        drawer = ContinuousSpaceDrawer(continuous_space)
        ax = drawer.draw_matplotlib(figsize=(5, 5), dpi=80)

        assert ax == mock_ax
        mock_subplots.assert_called_once_with(figsize=(5, 5), dpi=80)

    def test_draw_matplotlib_figsize_dpi_with_ax(self, continuous_space):
        """figsize/dpi are accepted (and ignored) when an ax is given."""
        ax = Figure().add_subplot()
        drawer = ContinuousSpaceDrawer(continuous_space)

        result = drawer.draw_matplotlib(ax, figsize=(5, 5), dpi=80)

        assert result is ax
        assert ax.get_xlim() == (drawer.viz_xmin, drawer.viz_xmax)
        assert ax.get_ylim() == (drawer.viz_ymin, drawer.viz_ymax)

    def test_draw_altair_figsize_dpi(self, continuous_space):
        """figsize/dpi warn instead of reaching chart properties."""
        with pytest.warns(
            UserWarning,
            match="unused with the Altair backend: dpi, figsize",
        ):
            chart = ContinuousSpaceDrawer(continuous_space).draw_altair(
                figsize=(5, 5), dpi=80
            )

        assert isinstance(chart, alt.Chart)
        spec = chart.to_dict()
        assert spec["width"] == 350
        assert spec["height"] == 350

    def test_draw_altair_ignores_matplotlib_only_options_with_warning(
        self, continuous_space
    ):
        """Matplotlib-only options warn, and the chart properties still apply."""
        with pytest.warns(
            UserWarning,
            match="unused with the Altair backend: "
            "alpha, color, dpi, figsize, linestyle, lw",
        ):
            chart = ContinuousSpaceDrawer(continuous_space).draw_altair(
                color="green",
                lw=3,
                linestyle="--",
                alpha=0.5,
                figsize=(5, 5),
                dpi=80,
                title="Space",
                bounds="flush",
            )

        spec = chart.to_dict()  # Altair validates the properties here
        assert spec["title"] == "Space"
        assert spec["bounds"] == "flush"

    def test_draw_altair_rejects_unknown_options(self, continuous_space):
        """A name neither backend understands still fails, so typos do too."""
        chart = ContinuousSpaceDrawer(continuous_space).draw_altair(unknown="Space")
        with pytest.raises(alt.utils.schemapi.SchemaValidationError, match="unknown"):
            chart.to_dict()

    def test_matplotlib_options_render_with_altair(self, continuous_space):
        """The options of the Matplotlib docstring example work in both backends."""
        model = Model(rng=42)
        model.space = continuous_space
        renderer = SpaceRenderer(model, backend="altair").setup_structure(
            figsize=(5, 5), linewidth=3, color="green"
        )
        with pytest.warns(UserWarning, match="unused with the Altair backend"):
            renderer.render()
            renderer.canvas.to_dict()

    @pytest.mark.parametrize("backend", ["matplotlib", "altair"])
    def test_draw_agents_uses_viz_dims_without_draw_structure(self, backend):  # noqa: D102
        # See #4684: draw_agents() called without draw_structure() ignored the
        # viz_dims passed to setup_structure().
        model = Model(rng=42)
        space = ContinuousSpace(
            ((0, 10), (0, 100), (0, 1000)), torus=False, random=model.random
        )
        model.space = space
        ContinuousSpaceAgent(model, space, position=(2.0, 20.0, 300.0))

        renderer = SpaceRenderer(model, backend=backend)
        renderer.setup_agents(lambda agent: AgentPortrayalStyle())
        renderer.setup_structure(viz_dims=(1, 2))
        renderer.draw_agents()

        assert renderer.space_drawer.viz_dims == (1, 2)
        if backend == "matplotlib":
            offsets = renderer.agent_mesh.collections[0].get_offsets()
            assert offsets.tolist() == [[20.0, 300.0]]


class TestVoronoiSpaceDrawer:
    """Test cases for VoronoiSpaceDrawer class."""

    def test_init(self, voronoi_space):  # noqa: D102
        drawer = VoronoiSpaceDrawer(voronoi_space)
        assert drawer.space == voronoi_space
        assert hasattr(drawer, "s_default")

    @pytest.mark.parametrize("scale", [1e-7, 1, 1e7])
    def test_shared_borders_are_drawn_once(self, scale):
        """Cells calculate a shared border separately, with other rounding errors."""
        rng = random.Random(3)
        centroids = [[rng.random() * scale, rng.random() * scale] for _ in range(50)]
        space = VoronoiGrid(centroids, random=rng)
        drawer = VoronoiSpaceDrawer(space)

        # An edge on the bounds belongs to one cell, every other edge to two
        n_edges = n_outer = 0
        for cell in space.all_cells:
            for p, q in zip(cell.polygon, [*cell.polygon[1:], cell.polygon[0]]):
                n_edges += 1
                n_outer += any(
                    p[i] == pytest.approx(bound, rel=1e-9, abs=1e-9 * scale)
                    and q[i] == pytest.approx(bound, rel=1e-9, abs=1e-9 * scale)
                    for i in (0, 1)
                    for bound in space.bounds[i]
                )
        expected = n_outer + (n_edges - n_outer) / 2

        ax = drawer.draw_matplotlib(Figure().add_subplot())
        assert len(ax.collections[0].get_segments()) == expected
        data = drawer.draw_altair().data
        assert data["line_id"].nunique() == expected

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib(self, mock_subplots, voronoi_space):  # noqa: D102
        mock_ax = MagicMock()
        mock_fig = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)

        drawer = VoronoiSpaceDrawer(voronoi_space)
        ax = drawer.draw_matplotlib(ax=mock_ax)

        assert ax == mock_ax
        assert mock_ax.add_collection.called
        collection = mock_ax.add_collection.call_args[0][0]
        assert isinstance(collection, LineCollection)

    @patch("matplotlib.pyplot.subplots")
    def test_draw_matplotlib_figsize_dpi(self, mock_subplots, voronoi_space):
        """figsize/dpi size the figure created when no ax is given (#4806)."""
        mock_ax = MagicMock()
        mock_subplots.return_value = (MagicMock(), mock_ax)

        drawer = VoronoiSpaceDrawer(voronoi_space)
        ax = drawer.draw_matplotlib(figsize=(10, 10), dpi=80)

        assert ax == mock_ax
        mock_subplots.assert_called_once_with(figsize=(10, 10), dpi=80)

    def test_draw_matplotlib_figsize_dpi_with_ax(self, voronoi_space):
        """figsize/dpi are accepted (and ignored) when an ax is given (#4806)."""
        ax = Figure().add_subplot()
        drawer = VoronoiSpaceDrawer(voronoi_space)

        result = drawer.draw_matplotlib(ax, figsize=(10, 10), dpi=80)

        assert result is ax
        assert len(ax.collections) == 1
        assert isinstance(ax.collections[0], LineCollection)

    def test_draw_altair(self, voronoi_space):  # noqa: D102
        drawer = VoronoiSpaceDrawer(voronoi_space)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.Chart)
        assert chart.mark.type == "line"
        assert "line_id" in chart.encoding.detail.shorthand
        mark = chart.to_dict()["mark"]
        assert mark["color"] == to_hex("black", keep_alpha=True)
        assert mark["strokeDash"] == pytest.approx([100 / 72, 1.65 * 100 / 72])
        assert mark["strokeWidth"] == pytest.approx(100 / 72)
        assert mark["opacity"] == 1.0

    def test_get_viz_limits(self, voronoi_space):  # noqa: D102
        drawer = VoronoiSpaceDrawer(voronoi_space)
        limits = drawer.get_viz_limits()
        assert len(limits) == 4
        assert all(isinstance(limit, int | float) for limit in limits)

    def test_get_unique_segments(self, voronoi_space):  # noqa: D102
        drawer = VoronoiSpaceDrawer(voronoi_space)
        segments = drawer._get_unique_segments()
        assert isinstance(segments, list)
        # Four square cells have 16 polygon edges, but only 12 unique edges.
        expected_segments = {
            ((x, y), (x + 0.5, y)) for x in (0, 0.5) for y in (0, 0.5, 1)
        } | {((x, y), (x, y + 0.5)) for x in (0, 0.5, 1) for y in (0, 0.5)}
        assert len(segments) == len(expected_segments)
        assert set(segments) == expected_segments


class TestEdgeCases:  # noqa: D101
    def test_single_point_voronoi_grid(self):  # noqa: D102
        single_point_voronoi = VoronoiGrid([(0.5, 0.5)], random=random.Random(42))
        drawer = VoronoiSpaceDrawer(single_point_voronoi)
        assert drawer.viz_xmin is not None
        assert drawer.viz_xmax is not None

    def test_network_empty_graph(self):  # noqa: D102
        empty_graph = nx.Graph()
        network = Network(empty_graph, random=random.Random(42))
        drawer = NetworkSpaceDrawer(network)
        assert len(drawer.pos) == 0
        assert drawer.s_default == 1  # Default when no nodes

    def test_network_empty_graph_draw_altair(self):  # noqa: D102
        network = Network(nx.Graph(), random=random.Random(42))
        drawer = NetworkSpaceDrawer(network)
        chart = drawer.draw_altair()
        assert isinstance(chart, alt.LayerChart)
        assert len(chart.layer) == 2


def _mark_colors(spec):
    """Return every color, fill and stroke of the marks in a Vega-Lite spec."""
    colors = []
    if isinstance(spec, dict):
        mark = spec.get("mark")
        if isinstance(mark, dict):
            colors += [mark[k] for k in ("color", "fill", "stroke") if k in mark]
        for value in spec.values():
            colors += _mark_colors(value)
    elif isinstance(spec, list):
        for value in spec:
            colors += _mark_colors(value)
    return colors


@pytest.mark.parametrize(
    ("color", "expected"),
    [
        ("tab:red", "#d62728ff"),
        ("C3", "#d62728ff"),
        ((0.839, 0.153, 0.157), "#d62728ff"),
        ("none", "#00000000"),
        ("transparent", "transparent"),
    ],
)
@pytest.mark.parametrize(
    ("drawer_cls", "make_space", "make_kwargs"),
    [
        pytest.param(
            OrthogonalSpaceDrawer,
            lambda: OrthogonalMooreGrid([3, 3], random=random.Random(42)),
            lambda c: {"color": c},
            id="orthogonal",
        ),
        pytest.param(
            HexSpaceDrawer,
            lambda: HexGrid([3, 3], random=random.Random(42)),
            lambda c: {"color": c},
            id="hex",
        ),
        pytest.param(
            VoronoiSpaceDrawer,
            lambda: VoronoiGrid(
                [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.5)], random=random.Random(42)
            ),
            lambda c: {"color": c},
            id="voronoi",
        ),
        pytest.param(
            NetworkSpaceDrawer,
            lambda: Network(nx.path_graph(3), random=random.Random(42)),
            lambda c: {"node_kwargs": {"color": c}, "edge_kwargs": {"stroke": c}},
            id="network",
        ),
    ],
)
def test_draw_altair_converts_matplotlib_colors(
    drawer_cls, make_space, make_kwargs, color, expected
):
    """Matplotlib colors reach Vega as hex, and other colors unchanged."""
    chart = drawer_cls(make_space()).draw_altair(**make_kwargs(color))

    assert expected in _mark_colors(chart.to_dict())


GRID_DRAWERS = [
    pytest.param(
        OrthogonalSpaceDrawer,
        lambda: OrthogonalMooreGrid([3, 3], random=random.Random(42)),
        id="orthogonal",
    ),
    pytest.param(
        HexSpaceDrawer,
        lambda: HexGrid([3, 3], random=random.Random(42)),
        id="hex",
    ),
    pytest.param(
        VoronoiSpaceDrawer,
        lambda: VoronoiGrid(
            [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.5)], random=random.Random(42)
        ),
        id="voronoi",
    ),
]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"color": "tab:red", "linestyle": "--", "linewidth": 2, "alpha": 0.5},
        {"color": "tab:red", "ls": "dashed", "lw": 2, "alpha": 0.5},
        {"color": "C3", "linestyle": (0, (3.7, 1.6)), "linewidth": 2, "alpha": 0.5},
        {"color": "red", "linestyle": "-", "linewidth": 3, "alpha": 1},
        {"color": "red", "linestyle": ":", "linewidth": 1, "alpha": 1},
        {"color": "red", "linestyle": "-.", "linewidth": 1.5, "alpha": 0.2},
    ],
)
@pytest.mark.parametrize(("drawer_cls", "make_space"), GRID_DRAWERS)
def test_line_options_mean_the_same_in_both_backends(drawer_cls, make_space, kwargs):
    """One setup_structure call gives the same lines in Matplotlib and Altair."""
    drawer = drawer_cls(make_space())
    ax = drawer.draw_matplotlib(ax=Figure().add_subplot(), **kwargs)
    lines = next(c for c in ax.collections if isinstance(c, LineCollection))
    mark = drawer.draw_altair(**kwargs).to_dict()["mark"]

    pixels = 100 / 72
    _, dashes = lines.get_linestyle()[0]
    assert mark["strokeWidth"] == pytest.approx(lines.get_linewidth()[0] * pixels)
    assert mark["strokeDash"] == pytest.approx([d * pixels for d in dashes or ()])
    assert mark["opacity"] == lines.get_alpha()
    assert mark["color"][:7] == to_hex(lines.get_color()[0])


@pytest.mark.parametrize(("drawer_cls", "make_space"), GRID_DRAWERS)
def test_draw_altair_keeps_vega_line_options(drawer_cls, make_space):
    """Vega's own options are used as they are, in pixels."""
    options = {"strokeDash": [6, 2], "strokeWidth": 3, "opacity": 0.3}
    mark = drawer_cls(make_space()).draw_altair(**options).to_dict()["mark"]
    assert {key: mark[key] for key in options} == options


@pytest.mark.parametrize(("drawer_cls", "make_space"), GRID_DRAWERS)
def test_draw_altair_warns_about_matplotlib_only_options(drawer_cls, make_space):
    """Options only Matplotlib has are ignored with a warning instead of failing."""
    with pytest.warns(UserWarning, match="unused with the Altair backend: zorder, dpi"):
        drawer_cls(make_space()).draw_altair(zorder=2, dpi=200)


@pytest.mark.parametrize(("drawer_cls", "make_space"), GRID_DRAWERS)
def test_draw_matplotlib_warns_about_altair_only_options(drawer_cls, make_space):
    """Options only Altair has are ignored with a warning instead of failing."""
    ax = Figure().add_subplot()
    with pytest.warns(
        UserWarning,
        match="unused with the Matplotlib backend: chart_width, opacity, strokeDash",
    ):
        drawer_cls(make_space()).draw_matplotlib(
            ax=ax, strokeDash=[2, 2], opacity=0.5, chart_width=300, color="red"
        )
    (collection, *_) = ax.collections
    assert to_hex(collection.get_colors()[0]) == "#ff0000"


def test_draw_matplotlib_ignores_old_altair_grid_names(orthogonal_grid):
    """The old Altair grid names don't break the Matplotlib backend."""
    with pytest.warns(UserWarning, match="grid_color, grid_dash"):
        OrthogonalSpaceDrawer(orthogonal_grid).draw_matplotlib(
            ax=Figure().add_subplot(), grid_color="red", grid_dash=[2, 2]
        )


@pytest.mark.parametrize(("drawer_cls", "make_space"), GRID_DRAWERS)
def test_draw_altair_vega_name_wins_over_shared_name(drawer_cls, make_space):
    """If a shared name and its Vega name are both given, the Vega name is used."""
    with pytest.warns(UserWarning, match="Both linewidth and strokeWidth; alpha and"):
        mark = (
            drawer_cls(make_space())
            .draw_altair(linewidth=5, strokeWidth=2, alpha=0.2, opacity=0.7)
            .to_dict()["mark"]
        )
    assert (mark["strokeWidth"], mark["opacity"]) == (2, 0.7)


def test_draw_altair_unknown_linestyle(orthogonal_grid):
    """An unknown line style gives a clear error."""
    with pytest.raises(ValueError, match="Unknown linestyle 'wavy'"):
        OrthogonalSpaceDrawer(orthogonal_grid).draw_altair(linestyle="wavy")


@pytest.mark.parametrize(
    ("old", "value", "option"),
    [
        ("grid_color", "#ff0000ff", "color"),
        ("grid_dash", [6, 2], "strokeDash"),
        ("grid_width", 3, "strokeWidth"),
        ("grid_opacity", 0.3, "opacity"),
    ],
)
def test_draw_altair_grid_arguments_are_deprecated(orthogonal_grid, old, value, option):
    """The old Altair names still work, with a warning."""
    drawer = OrthogonalSpaceDrawer(orthogonal_grid)
    with pytest.warns(FutureWarning, match=f"'{old}' is deprecated"):
        mark = drawer.draw_altair(**{old: value}).to_dict()["mark"]
    assert mark[option] == value


@pytest.mark.parametrize(
    ("drawer_cls", "space_fixture"),
    [
        (OrthogonalSpaceDrawer, "orthogonal_grid"),
        (HexSpaceDrawer, "hex_grid"),
        (ContinuousSpaceDrawer, "continuous_space"),
        (VoronoiSpaceDrawer, "voronoi_space"),
    ],
)
def test_axis_labels_in_both_backends(drawer_cls, space_fixture, request):
    """The xlabel and ylabel arguments label the axes in both backends."""
    drawer = drawer_cls(request.getfixturevalue(space_fixture))
    ax = drawer.draw_matplotlib(ax=Figure().add_subplot(), xlabel="a", ylabel="b")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("a", "b")
    encoding = drawer.draw_altair(xlabel="a", ylabel="b").to_dict()["encoding"]
    assert (encoding["x"]["title"], encoding["y"]["title"]) == ("a", "b")


@pytest.mark.parametrize(
    "space_fixture",
    ["hex_grid", "continuous_space", "voronoi_space"],
)
def test_space_renderer_setup_structure_axis_labels(space_fixture, request):
    """SpaceRenderer.setup_structure forwards xlabel and ylabel in both backends."""
    model = Model(rng=42)
    model.grid = request.getfixturevalue(space_fixture)

    mpl_renderer = SpaceRenderer(model, backend="matplotlib").setup_structure(
        xlabel="X", ylabel="Y"
    )
    ax = mpl_renderer.draw_structure()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("X", "Y")

    alt_renderer = SpaceRenderer(model, backend="altair").setup_structure(
        xlabel="X", ylabel="Y"
    )
    encoding = alt_renderer.draw_structure().to_dict()["encoding"]
    assert (encoding["x"]["title"], encoding["y"]["title"]) == ("X", "Y")


@pytest.mark.parametrize(
    ("drawer_cls", "space_fixture"),
    [
        (OrthogonalSpaceDrawer, "orthogonal_grid"),
        (HexSpaceDrawer, "hex_grid"),
        (VoronoiSpaceDrawer, "voronoi_space"),
    ],
)
@pytest.mark.parametrize(
    ("width_key", "style_key"),
    [
        ("linewidth", "linestyle"),
        ("lw", "ls"),
        ("linewidths", "linestyles"),
    ],
)
def test_matplotlib_grid_line_style_aliases(
    drawer_cls, space_fixture, width_key, style_key, request
):
    """Native Matplotlib aliases override the default grid styling."""
    space = request.getfixturevalue(space_fixture)
    ax = Figure().add_subplot()

    drawer_cls(space).draw_matplotlib(ax, **{width_key: 3, style_key: "solid"})

    assert len(ax.collections) > 0
    for lines in ax.collections:
        assert lines.get_linewidths() == pytest.approx([3])
        assert lines.get_linestyles() == [(0, None)]


@pytest.mark.parametrize(
    ("width_key", "style_key"),
    [("linewidth", "linestyle"), ("lw", "ls")],
)
def test_matplotlib_continuous_line_style_aliases(
    continuous_space, width_key, style_key
):
    """Native Matplotlib aliases override the continuous space border styling."""
    ax = Figure().add_subplot()

    ContinuousSpaceDrawer(continuous_space).draw_matplotlib(
        ax, **{width_key: 3, style_key: "--"}
    )

    for spine in ax.spines.values():
        assert spine.get_linewidth() == 3
        assert spine.get_linestyle() == "--"


def test_visualization_imports_without_networkx():
    """The viz extra does not install networkx, so importing the viz must not need it."""
    code = (
        "import sys\n"
        "sys.modules['networkx'] = None  # simulate networkx not being installed\n"
        "from mesa.visualization import SolaraViz  # noqa: F401\n"
        "from mesa.visualization.space_drawers import NetworkSpaceDrawer  # noqa: F401\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_network_setup_structure_accepts_axis_labels(network_grid, backend):
    """Network SpaceRenderer accepts xlabel and ylabel in both backends without error."""
    model = Model(rng=42)
    model.grid = network_grid
    renderer = SpaceRenderer(model, backend=backend).setup_structure(
        xlabel="X", ylabel="Y"
    )
    result = renderer.draw_structure()
    assert result is not None


@pytest.mark.parametrize(
    "space_fixture",
    [
        "orthogonal_grid",
        "hex_grid",
        "network_grid",
        "continuous_space",
        "voronoi_space",
    ],
)
def test_matplotlib_setup_structure_sets_title_without_warning(space_fixture, request):
    """SpaceRenderer(..., backend='matplotlib').setup_structure(title=...) sets ax title cleanly."""
    model = Model(rng=42)
    model.grid = request.getfixturevalue(space_fixture)
    renderer = SpaceRenderer(model, backend="matplotlib").setup_structure(
        title="My Title"
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        renderer.render()

    assert not recorded
    assert renderer.backend_renderer.ax.get_title() == "My Title"
