"""Test the backends of the visualization package."""

import datetime
import io
import json
import random
import re
import types
import warnings
from enum import Enum, IntEnum
from typing import ClassVar
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import solara
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import LogNorm, to_hex, to_rgba
from matplotlib.markers import MarkerStyle
from PIL import Image

from mesa import Model
from mesa.discrete_space import CellAgent, HexGrid, Network, VoronoiGrid
from mesa.discrete_space.grid import OrthogonalMooreGrid
from mesa.experimental.continuous_space import ContinuousSpace, ContinuousSpaceAgent
from mesa.visualization import SpaceRenderer
from mesa.visualization.backends import (
    AltairBackend,
    MatplotlibBackend,
    matplotlib_backend,
)
from mesa.visualization.backends.abstract_renderer import get_colormap
from mesa.visualization.backends.altair_backend import _SHAPE_PATHS
from mesa.visualization.backends.matplotlib_backend import _to_numpy_argument_array
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle
from mesa.visualization.solara_viz import SpaceRendererComponent
from mesa.visualization.space_drawers import HexSpaceDrawer


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
def test_backend_get_agent_pos_raises_when_position_too_short(backend_cls):
    """Backends should reject agent positions with fewer than 2 coordinates."""
    backend = backend_cls(space_drawer=MagicMock())

    class DummySpace:
        viz_dims = (0, 1)

    class DummyAgent:
        position = (0.1,)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        backend._get_agent_pos(DummyAgent(), DummySpace())


def test_matplotlib_initialize_canvas():
    """Test that MatplotlibBackend initializes canvas with ax and fig."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    assert mb.ax is not None
    assert mb.fig is not None


def test_matplotlib_initialize_canvas_with_custom_ax():
    """Test initializing canvas with a provided ax skips creating fig."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    ax = MagicMock()
    mb.initialize_canvas(ax=ax)
    assert mb.ax == ax
    assert not hasattr(mb, "fig")


def test_matplotlib_backend_draw_structure(monkeypatch):
    """Test draw_structure returns ax from draw_matplotlib."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    ax = MagicMock()
    monkeypatch.setattr(mb, "ax", ax)
    mb.space_drawer.draw_matplotlib = MagicMock(return_value=ax)
    assert mb.draw_structure() == ax


def test_matplotlib_backend_collects_agent_data():
    """Test collect_agent_data."""
    mb = MatplotlibBackend(space_drawer=MagicMock())

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    # Test with AgentPortrayalStyle
    def agent_portrayal_style(agent):
        return AgentPortrayalStyle(
            x=0,
            y=0,
            size=5,
            color="red",
            marker="o",
            zorder=1,
            alpha=1.0,
            edgecolors="black",
            linewidths=1,
        )

    data = mb.collect_agent_data(DummySpace(), agent_portrayal_style)
    assert "loc" in data and data["loc"].shape[0] == 1


@pytest.mark.parametrize(
    ("field", "expected"),
    [("alpha", 1.0), ("linewidths", 1.0), ("marker", "o"), ("zorder", 1)],
)
def test_matplotlib_backend_uses_default_for_none_agent_style(field, expected):
    """None style fields use the AgentPortrayalStyle defaults."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    data = mb.collect_agent_data(
        DummySpace(), lambda _: AgentPortrayalStyle(**{field: None})
    )

    assert data[field].tolist() == [expected]
    mb.draw_agents(data)


def test_none_agent_color_matches_matplotlib():
    """Explicit None is transparent, while omitted colors retain the default."""
    styles = [
        AgentPortrayalStyle(color="red"),
        AgentPortrayalStyle(color=None),
        AgentPortrayalStyle(color=None, edgecolors="black"),
        AgentPortrayalStyle(),
    ]
    space = types.SimpleNamespace(
        agents=[
            types.SimpleNamespace(position=(i, 0), style=s)
            for i, s in enumerate(styles)
        ]
    )
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 5, 0, 1)
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    data = ab.collect_agent_data(space, lambda a: a.style)
    collection = mb.draw_agents(
        mb.collect_agent_data(space, lambda a: a.style)
    ).collections[0]

    for filled in (True, False):
        data["filled"][1:3] = filled
        rows = ab.draw_agents(data).data
        assert rows["viz_fill_color"].tolist()[1:3] == ["none", "none"]
        np.testing.assert_allclose(
            [to_rgba(c) for c in rows["viz_fill_color"]], collection.get_facecolors()
        )
        np.testing.assert_allclose(
            [to_rgba(c) for c in rows["viz_stroke_color"]], collection.get_edgecolors()
        )


def test_matplotlib_backend_converts_none_color_to_transparent():
    """color='none' stays transparent when an alpha override is provided."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    data = mb.collect_agent_data(
        DummySpace(), lambda _: AgentPortrayalStyle(color="none", alpha=1.0)
    )

    ax = mb.draw_agents(data)
    assert ax.collections[0].get_facecolors()[0, 3] == 0.0


def test_matplotlib_backend_keeps_hollow_marker_outline_visible():
    """An explicit edge remains visible around a transparent face."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    data = mb.collect_agent_data(
        DummySpace(),
        lambda _: AgentPortrayalStyle(color="none", edgecolors="black", linewidths=2),
    )

    collection = mb.draw_agents(data).collections[0]
    assert collection.get_facecolors()[0, 3] == 0.0
    assert collection.get_edgecolors()[0, 3] == 1.0
    assert collection.get_linewidths()[0] == 2


def test_matplotlib_backend_numeric_colors_keep_scatter_alpha():
    """Numeric colors retain the per-agent alpha passed to scatter."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

        def __init__(self, color, alpha):
            self.color = color
            self.alpha = alpha

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent(0.2, 0.25), DummyAgent(0.8, 0.75)]

    data = mb.collect_agent_data(
        DummySpace(),
        lambda agent: AgentPortrayalStyle(color=agent.color, alpha=agent.alpha),
    )

    collection = mb.draw_agents(data, cmap="viridis").collections[0]
    np.testing.assert_allclose(collection.get_facecolors()[:, 3], [0.25, 0.75])


@pytest.mark.parametrize("edgecolor", ["black", (1.0, 0.0, 0.0, 1.0)])
def test_matplotlib_backend_collects_partial_edgecolors(edgecolor):
    """Unset edges retain their default color when another agent sets an edgecolor."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

        def __init__(self, kind):
            self.kind = kind

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent(0), DummyAgent(1)]

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            size=5, color="red", edgecolors=edgecolor if agent.kind == 0 else None
        )

    data = mb.collect_agent_data(DummySpace(), agent_portrayal)

    expected_edgecolor = to_rgba(edgecolor)
    assert data["edgecolors"].tolist() == [expected_edgecolor, None]
    assert len(data["edgecolors"]) == data["loc"].shape[0]

    collection = mb.draw_agents(data).collections[0]
    assert collection.get_edgecolors()[0, 3] == 1.0
    np.testing.assert_allclose(collection.get_edgecolors()[1], to_rgba("red"))


def test_matplotlib_backend_default_color_with_partial_edgecolors():
    """Default color (None) with partial edgecolors works without KeyError."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

        def __init__(self, kind):
            self.kind = kind

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent(0), DummyAgent(1)]

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            size=5, color=None, edgecolors="black" if agent.kind == 0 else None
        )

    data = mb.collect_agent_data(DummySpace(), agent_portrayal)

    # Should not raise KeyError on 'c' when all agents have color=None
    collection = mb.draw_agents(data).collections[0]
    assert collection.get_facecolors()[:, 3].tolist() == [0.0, 0.0]
    assert collection.get_edgecolors()[0, 3] == 1.0
    assert collection.get_edgecolors()[1, 3] == 0.0


def test_matplotlib_numeric_colors_alpha_and_partial_edgecolors():
    """Numeric fills and partial edges preserve per-agent alpha in one scatter."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

        def __init__(self, color, alpha, edgecolors):
            self.color = color
            self.alpha = alpha
            self.edgecolors = edgecolors

    class DummySpace:
        agents: ClassVar[list] = [
            DummyAgent(0.2, 0.25, "black"),
            DummyAgent(0.8, 0.75, None),
        ]

    data = mb.collect_agent_data(
        DummySpace(),
        lambda agent: AgentPortrayalStyle(
            color=agent.color, alpha=agent.alpha, edgecolors=agent.edgecolors
        ),
    )
    scatter = MagicMock(wraps=mb.ax.scatter)
    mb.ax.scatter = scatter

    collection = mb.draw_agents(data, cmap="viridis").collections[0]

    scatter.assert_called_once()
    assert "alpha" not in scatter.call_args.kwargs
    np.testing.assert_allclose(collection.get_facecolors()[:, 3], [0.25, 0.75])
    np.testing.assert_allclose(collection.get_edgecolors()[:, 3], [0.25, 0.75])


def test_matplotlib_backend_collects_tuple_markers_without_flattening():
    """Equal-length tuple marker specs must stay 1D, not collapse into a 2D array.

    Regression guard: a naive ``np.asarray(value, dtype=object)`` silently turns a
    list of same-length tuples (e.g. Matplotlib's ``(numsides, style, angle)``
    polygon marker spec) into a 2D array of scalars instead of a 1D array of
    tuple objects.
    """
    mb = MatplotlibBackend(space_drawer=MagicMock())

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent(), DummyAgent()]

    def agent_portrayal(agent):
        return AgentPortrayalStyle(size=5, color="red", marker=(3, 0, 0))

    data = mb.collect_agent_data(DummySpace(), agent_portrayal)

    assert data["marker"].shape == (2,)
    assert list(data["marker"]) == [(3, 0, 0), (3, 0, 0)]


@pytest.mark.parametrize(
    ("markers", "zorders"),
    [pytest.param([(5, 0, 0)] * n, [1] * n, id=f"tuple-{n}") for n in (1, 2, 3, 4)]
    + [
        pytest.param(["o", (3, 0, 0), "s", (3, 0, 0)], [1, 1, 2, 2], id="mixed"),
        pytest.param(
            [(3, 0, 0), (4, 0, 45), (5, 1, 0), (3, 0, 0)],
            [1, 2, 1, 2],
            id="distinct-tuples",
        ),
        pytest.param(["o", "s", "o", "s"], [1, 1, 2, 2], id="strings"),
    ],
)
def test_matplotlib_tuple_markers_render_at_correct_positions(markers, zorders):
    """Render each marker group exactly once at its position and requested z-order."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 3), random=model.random)
    marker_colors = dict(
        zip(dict.fromkeys(markers), ["red", "green", "blue", "orange"])
    )
    expected = []
    for i, (marker, zorder) in enumerate(zip(markers, zorders)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, i % 2]
        agent.marker = marker
        agent.zorder = zorder
        expected.append((marker, zorder, i, i % 2))

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda agent: AgentPortrayalStyle(
            marker=agent.marker,
            color=marker_colors[agent.marker],
            zorder=agent.zorder,
        )
    )
    try:
        renderer.render()

        actual = []
        agent_collections = [
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        ]
        for collection in agent_collections:
            paths = collection.get_paths()
            for i, (x, y) in enumerate(collection.get_offsets()):
                marker = next(
                    marker
                    for marker, color in marker_colors.items()
                    if np.allclose(collection.get_facecolors()[i], to_rgba(color))
                )
                style = MarkerStyle(marker)
                expected_path = style.get_path().transformed(style.get_transform())
                np.testing.assert_allclose(
                    paths[i % len(paths)].vertices, expected_path.vertices
                )
                actual.append((marker, collection.get_zorder(), x, y))

        assert sorted(actual, key=repr) == sorted(expected, key=repr)
    finally:
        plt.close(renderer.canvas.figure)


@pytest.mark.parametrize("as_array", [False, True])
def test_matplotlib_vertex_markers_render_at_correct_positions(as_array):
    """Custom shapes defined by vertices render alongside ordinary markers."""
    vertices = [(0, -1), (1, 0), (0, 1), (0.25, 0), (0, -1)]
    marker = np.asarray(vertices) if as_array else vertices
    markers = [marker, "o", marker]

    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 2), random=model.random)
    for i, shape in enumerate(markers):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        agent.marker = shape

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda agent: AgentPortrayalStyle(marker=agent.marker, color="red")
    )
    try:
        renderer.render()
        FigureCanvasAgg(renderer.canvas.figure).draw()
        actual = {}
        for collection in renderer.canvas.collections:
            if isinstance(collection, PathCollection):
                paths = collection.get_paths()
                for i, (x, y) in enumerate(collection.get_offsets()):
                    actual[(x, y)] = paths[i % len(paths)].vertices

        assert set(actual) == {(0, 0), (1, 0), (2, 0)}
        for i, shape in enumerate(markers):
            style = MarkerStyle(shape)
            path = style.get_path().transformed(style.get_transform())
            np.testing.assert_allclose(actual[(i, 0)], path.vertices)
    finally:
        plt.close(renderer.canvas.figure)


@pytest.mark.parametrize(
    ("markers", "zorders", "values", "scatter_kwargs", "limits", "colors"),
    [
        (("o", "s"), (1, 1), (0, 1), {}, (0, 1), (0, 1)),
        (("o", "o"), (1, 2), (0, 1), {}, (0, 1), None),
        (("o", "s"), (1, 2), (0, 1), {"vmin": 0, "vmax": 2}, (0, 2), None),
        (("o", "s"), (1, 2), (0, 1), {"vmin": -1}, (-1, 1), None),
        (("o", "s", "o"), (1, 1, 2), (np.nan, 0, 1), {}, (0, 1), None),
    ],
)
def test_matplotlib_numeric_agent_colors_share_normalization(
    markers, zorders, values, scatter_kwargs, limits, colors
):
    """Numeric agent colors share limits across scatter groups."""
    backend = MatplotlibBackend(space_drawer=MagicMock())
    backend.initialize_canvas()
    data = {
        "loc": np.array([(i, 0) for i in range(len(values))]),
        "marker": np.array(markers),
        "zorder": np.array(zorders),
        "s": np.ones(len(values)),
        "c": np.array(values),
        "alpha": np.ones(len(values)),
        "edgecolors": np.array(["none"] * len(values)),
        "linewidths": np.zeros(len(values)),
    }
    try:
        backend.draw_agents(data, **scatter_kwargs)
        assert all(
            (collection.norm.vmin, collection.norm.vmax) == limits
            for collection in backend.ax.collections
        )
        if colors is not None:
            FigureCanvasAgg(backend.ax.figure).draw()
            actual = {
                int(position[0]): color
                for collection in backend.ax.collections
                for position, color in zip(
                    collection.get_offsets(), collection.get_facecolors()
                )
            }
            np.testing.assert_allclose(
                [actual[0], actual[1]],
                colormaps["viridis"](np.asarray(colors, dtype=float)),
            )
    finally:
        plt.close(backend.ax.figure)


@pytest.mark.parametrize(
    ("markers", "zorders", "calls"),
    [
        pytest.param(["o", "s", "^", "o"], [1, 1, 1, 1], 1, id="one-zorder"),
        pytest.param(["o", "s", "^", "o"], [1, 2, 1, 2], 2, id="two-zorders"),
        # "x" and "+" can't be filled, so scatter colors them differently
        pytest.param(["o", "x", "s", "+"], [1, 1, 1, 1], 2, id="unfilled"),
        pytest.param(["o", MarkerStyle("s", fillstyle="none")], [1, 1], 2, id="hollow"),
    ],
)
def test_matplotlib_backend_draws_different_markers_together(markers, zorders, calls):
    """Agents need one scatter call per zorder, not one per marker."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 1), random=model.random)
    portrayals = {}
    for i, (marker, zorder) in enumerate(zip(markers, zorders)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        portrayals[agent] = AgentPortrayalStyle(
            marker=marker, zorder=zorder, color="red"
        )
    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(portrayals.get)
    renderer.render()

    collections = [
        c for c in renderer.canvas.collections if isinstance(c, PathCollection)
    ]
    assert len(collections) == calls
    assert sum(len(c.get_offsets()) for c in collections) == len(markers)
    # filled or not, every marker is drawn in its own color
    for collection in collections:
        np.testing.assert_allclose(collection.get_edgecolors()[0], to_rgba("red"))


def test_matplotlib_backend_image_markers_respect_alpha(tmp_path):
    """Image markers should respect portrayal alpha independently."""
    image_path = tmp_path / "marker.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(image_path)

    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    sizes = np.array([20, 20, 40, 40])
    alphas = np.array([0.0, 0.5, 1.0, 0.25])

    locations = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])

    arguments = {
        "loc": locations,
        "marker": np.array([str(image_path)] * 4, dtype=object),
        "zorder": np.array([1, 1, 1, 1]),
        "s": sizes,
        "c": np.array(["red"] * 4),
        "alpha": alphas,
        "edgecolors": np.array(["black"] * 4),
        "linewidths": np.array([1] * 4),
    }

    mb.draw_agents(arguments)

    image_artists = mb.ax.artists

    assert len(image_artists) == 4

    expected_alphas = {
        tuple(position): alpha for position, alpha in zip(locations, alphas)
    }

    actual_alphas_by_position = {
        tuple(artist.xy): artist.offsetbox.image.get_alpha() for artist in image_artists
    }

    assert actual_alphas_by_position == pytest.approx(expected_alphas)


def test_matplotlib_backend_image_markers_apply_axis_labels(tmp_path):
    """Image markers apply setup labels without passing them to AnnotationBbox."""
    image_path = tmp_path / "marker.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(image_path)

    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((1, 1), random=model.random)
    agent = CellAgent(model)
    agent.cell = model.grid[(0, 0)]

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda _: AgentPortrayalStyle(marker=str(image_path)),
        title="Population",
        xlabel="Column",
        ylabel="Row",
    )
    try:
        result = renderer.draw_agents()

        assert result.get_title() == "Population"
        assert result.get_xlabel() == "Column"
        assert result.get_ylabel() == "Row"
    finally:
        plt.close(renderer.canvas.figure)


def test_matplotlib_backend_image_markers_ignore_scatter_arguments(tmp_path):
    """Image markers only get the setup arguments AnnotationBbox accepts."""
    image_path = tmp_path / "marker.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(image_path)

    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    for i, cell in enumerate(model.grid.all_cells):
        agent = CellAgent(model)
        agent.cell = cell
        agent.energy = i

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda agent: AgentPortrayalStyle(
            marker=str(image_path) if agent.energy % 2 else "o", color=agent.energy
        ),
        cmap="coolwarm",
        vmin=0,
        vmax=3,
        gid="agents",
    )
    try:
        ax = renderer.draw_agents()

        assert len(ax.artists) == 2
        assert all(artist.get_gid() == "agents" for artist in ax.artists)
        assert ax.collections[0].get_cmap().name == "coolwarm"
    finally:
        plt.close(renderer.canvas.figure)


def test_matplotlib_backend_mixed_image_and_regular_markers(tmp_path):
    """Image, string, and tuple markers keep their groups and positions."""
    image_path = tmp_path / "marker.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(image_path)
    image_marker = str(image_path)
    markers = ["o", (3, 0, 0), image_marker] * 2
    zorders = [1, 2, 3, 1, 4, 3]
    marker_colors = {"o": "red", (3, 0, 0): "green", image_marker: "blue"}

    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((6, 3), random=model.random)
    expected = []
    for i, (marker, zorder) in enumerate(zip(markers, zorders)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, i % 2]
        agent.marker = marker
        agent.zorder = zorder
        expected.append((marker, zorder, i, i % 2))

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda agent: AgentPortrayalStyle(
            marker=agent.marker,
            color=marker_colors[agent.marker],
            zorder=agent.zorder,
        )
    )
    try:
        renderer.render()

        actual = []
        agent_collections = [
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        ]
        for collection in agent_collections:
            collection_marker = next(
                marker
                for marker, color in marker_colors.items()
                if marker != image_marker
                and np.allclose(collection.get_facecolors()[0], to_rgba(color))
            )
            actual.extend(
                (collection_marker, collection.get_zorder(), x, y)
                for x, y in collection.get_offsets()
            )
        actual.extend(
            (image_marker, artist.get_zorder(), *artist.xy)
            for artist in renderer.canvas.artists
        )

        assert sorted(actual, key=repr) == sorted(expected, key=repr)
    finally:
        plt.close(renderer.canvas.figure)


@pytest.mark.parametrize(
    "marker_pair",
    [
        [("o", "red"), ("x", "blue")],
        [("x", "blue"), ("o", "red")],
    ],
)
def test_matplotlib_preserves_marker_kind_order(marker_pair):
    """Distinct marker kinds draw in deterministic first-seen group order."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)
    # "o" (filled) and "x" (unfilled) form separate scatter groups, so their
    # collection order decides which overlaps the other when zorder matches.
    for marker, color in marker_pair:
        agent = CellAgent(model)
        agent.cell = model.grid[1, 1]
        agent.marker = marker
        agent.color = color

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda agent: AgentPortrayalStyle(marker=agent.marker, color=agent.color)
    )
    try:
        ax = renderer.draw_agents()
        drawn_colors = [
            to_hex(collection.get_edgecolors()[0]) for collection in ax.collections
        ]
        assert drawn_colors == [to_hex(color) for _, color in marker_pair]
    finally:
        plt.close(renderer.canvas.figure)


def test_matplotlib_preserves_image_marker_order(tmp_path):
    """Image marker artists preserve first-seen order within the image group."""
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    Image.new("RGBA", (12, 12), (255, 0, 0, 255)).save(first)
    Image.new("RGBA", (12, 12), (0, 0, 255, 255)).save(second)

    for paths, expected in (
        ([str(first), str(second)], [255, 0]),
        ([str(second), str(first)], [0, 255]),
    ):
        model = Model(rng=42)
        model.grid = OrthogonalMooreGrid((3, 3), random=model.random)
        for path in paths:
            agent = CellAgent(model)
            agent.cell = model.grid[1, 1]
            agent.image_path = path

        renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
            lambda agent: AgentPortrayalStyle(marker=agent.image_path)
        )
        try:
            ax = renderer.draw_agents()
            assert [
                int(a.offsetbox.get_data()[0, 0, 0]) for a in ax.artists
            ] == expected
        finally:
            plt.close(renderer.canvas.figure)


@pytest.mark.parametrize("colorbar", [None, "layer", "agents"])
@pytest.mark.parametrize("dpi", [72, 100, 200])
def test_matplotlib_image_marker_size(tmp_path, dpi, colorbar):
    """An image of size 100 fills its cell from the first drawing on, at any dpi."""
    path = tmp_path / "marker.png"
    Image.new("RGBA", (12, 12), "red").save(path)
    model = Model(rng=42)
    # A colorbar only makes the cells of a wide grid smaller
    model.grid = OrthogonalMooreGrid((12, 3), random=model.random)
    model.grid.create_property_layer("sugar", default_value=1.0)
    image_agent, numeric_agent = CellAgent(model), CellAgent(model)
    image_agent.cell = model.grid[1, 1]
    numeric_agent.cell = model.grid[2, 1]

    def portray(agent):
        if agent is image_agent:
            return AgentPortrayalStyle(marker=str(path), size=100)
        return AgentPortrayalStyle(color=1.0)

    with plt.rc_context({"figure.dpi": dpi}):
        renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
            portray, colorbar=colorbar == "agents"
        )
    renderer.setup_property_layer(
        PropertyLayerStyle(colormap="viridis", colorbar=colorbar == "layer")
    )

    def draw_in_app():
        solara.render(SpaceRendererComponent(model, renderer), handle_error=False)

    for draw in (renderer.render, renderer.render, draw_in_app):
        draw()
        ax = renderer.canvas
        assert ax.figure.dpi == dpi
        ax.figure.draw_without_rendering()
        image = ax.artists[0].offsetbox.get_window_extent()
        (left, _), (right, _) = ax.transData.transform([(0.5, 1), (1.5, 1)])
        # The layout of a colorbar is only final after a second drawing
        assert image.width == pytest.approx(right - left, rel=1e-3)


def test_matplotlib_image_markers_without_structure(tmp_path):
    """Images get the same view as regular markers when no structure is drawn."""
    path = tmp_path / "marker.png"
    Image.new("RGBA", (12, 12), "red").save(path)
    limits = []
    for marker in ("o", str(path)):
        model = Model(rng=42)
        model.grid = OrthogonalMooreGrid((10, 5), random=model.random)
        for cell in (model.grid[2, 1], model.grid[9, 4]):
            CellAgent(model).cell = cell
        renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
            lambda agent, marker=marker: AgentPortrayalStyle(marker=marker, size=100)
        )
        ax = renderer.draw_agents()
        limits.append((ax.get_xlim(), ax.get_ylim()))
        plt.close(renderer.canvas.figure)

    assert limits[1] == limits[0]
    image = ax.artists[0].offsetbox.get_window_extent()
    (left, _), (right, _) = ax.transData.transform([(0.5, 1), (1.5, 1)])
    assert image.width == pytest.approx(right - left, rel=1e-3)


def test_matplotlib_backend_draw_agents():
    """Test drawing agents."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    # Test with empty data
    arguments = {"loc": np.array([]), "marker": np.array([]), "zorder": np.array([])}
    result = mb.draw_agents(arguments)
    assert result is None

    # Test with data
    arguments = {
        "loc": np.array([[0, 0], [1, 1]]),
        "marker": np.array(["o", "s"]),
        "zorder": np.array([1, 1]),
        "s": np.array([5, 5]),
        "c": np.array(["red", "blue"]),
        "alpha": np.array([1.0, 1.0]),
        "edgecolors": np.array(["black", "black"]),
        "linewidths": np.array([1, 1]),
    }
    result = mb.draw_agents(arguments)
    assert result == mb.ax


@pytest.mark.parametrize("tooltip_count, expected_warnings", [(0, 0), (1, 1), (2, 1)])
def test_matplotlib_warns_once_per_render_for_unsupported_tooltips(
    tooltip_count, expected_warnings
):
    """Multiple agent tooltips warn once without dropping any agents."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 1), random=model.random)
    for i in range(3):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]

    def portrayal(agent):
        x = agent.cell.coordinate[0]
        tooltip = {"cell": x} if 0 < x <= tooltip_count else None
        return AgentPortrayalStyle(tooltip=tooltip)

    renderer = SpaceRenderer(model, backend="matplotlib")
    try:
        for _ in range(2):
            renderer.canvas.clear()
            renderer.setup_agents(portrayal)
            with warnings.catch_warnings(record=True) as recorded:
                warnings.filterwarnings(
                    "always", message=".*tooltip.*", category=UserWarning
                )
                renderer.render()
            assert len(recorded) == expected_warnings
            points = [
                tuple(pos)
                for collection in renderer.canvas.collections
                if isinstance(collection, PathCollection)
                for pos in collection.get_offsets()
            ]
            assert sorted(points) == [(0, 0), (1, 0), (2, 0)]
    finally:
        plt.close(renderer.canvas.figure)


def test_matplotlib_backend_forwards_scatter_kwargs_without_warning():
    """Extra setup options reach scatter without warning or being consumed."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    scatter = MagicMock(wraps=mb.ax.scatter)
    mb.ax.scatter = scatter
    arguments = {
        "loc": np.array([[0, 0]]),
        "marker": np.array(["o"]),
        "zorder": np.array([1]),
        "s": np.array([5]),
        "c": np.array([1.0]),
        "alpha": np.array([1.0]),
        "edgecolors": np.array([]),
        "linewidths": np.array([1]),
    }

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        mb.draw_agents(arguments, edgecolors="red")

    assert not recorded
    scatter.assert_called_once()
    assert scatter.call_args.kwargs["edgecolors"] == "red"


def test_setup_agents_linewidths_kwarg_works_with_default_portrayal():
    """setup_agents linewidths applies in Matplotlib when portrayal uses default."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    agent = CellAgent(model)
    agent.cell = model.grid[(0, 0)]

    mpl_renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda _: AgentPortrayalStyle(edgecolors="black"),
        linewidths=2.5,
    )
    ax = mpl_renderer.draw_agents()
    assert ax.collections[0].get_linewidths()[0] == 2.5

    alt_renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle(edgecolors="black"),
        linewidths=2.5,
    )
    with pytest.warns(UserWarning, match="linewidths"):
        alt_renderer.draw_agents()


def test_setup_agents_linewidths_kwarg_conflicts_with_explicit_portrayal():
    """Explicit portrayal linewidths conflicts with setup_agents linewidths kwarg."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    agent = CellAgent(model)
    agent.cell = model.grid[(0, 0)]

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda _: AgentPortrayalStyle(edgecolors="black", linewidths=1.5),
        linewidths=2.5,
    )
    with pytest.raises(
        ValueError,
        match="linewidths is specified in agent portrayal and via plotting kwargs",
    ):
        renderer.draw_agents()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_setup_agents_shared_options_work_in_both_backends(backend):
    """Shared setup options configure titles, labels, and numeric colors."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 1), random=model.random)
    for kind, cell in enumerate(model.grid.all_cells, start=1):
        agent = CellAgent(model)
        agent.cell = cell
        agent.kind = kind

    options = {
        "title": "Population",
        "xlabel": "Column",
        "ylabel": "Row",
        "cmap": "plasma",
        "vmin": 0,
        "vmax": 3,
    }
    renderer = SpaceRenderer(model, backend=backend).setup_agents(
        lambda agent: AgentPortrayalStyle(color=agent.kind), **options
    )

    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            result = renderer.draw_agents()

        assert not recorded
        assert renderer.draw_agent_kwargs == options
        if backend == "matplotlib":
            assert result.get_title() == "Population"
            assert result.get_xlabel() == "Column"
            assert result.get_ylabel() == "Row"
            collection = result.collections[0]
            assert collection.get_cmap().name == "plasma"
            assert (collection.norm.vmin, collection.norm.vmax) == (0, 3)
        else:
            chart = result.to_dict()
            assert chart["title"] == "Population"
            assert chart["encoding"]["x"]["title"] == "Column"
            assert chart["encoding"]["y"]["title"] == "Row"
            scale = chart["encoding"]["fill"]["scale"]
            assert scale["domain"] == [0, 3]
            plasma = colormaps["plasma"]
            assert scale["range"][0] == to_hex(plasma(0.0), keep_alpha=True)
            assert scale["range"][-1] == to_hex(plasma(1.0), keep_alpha=True)
    finally:
        if backend == "matplotlib":
            plt.close(renderer.canvas.figure)


@pytest.mark.parametrize(
    ("color", "expected"),
    [
        ("tab:blue", "#1f77b4"),
        ("C0", "#1f77b4"),
        ("red", "#ff0000"),
        ("#ff000080", "#ff0000"),
        ("none", "none"),
    ],
)
def test_altair_backend_converts_agent_colors(color, expected):
    """Convert Matplotlib colors for agent fills and strokes."""
    ab = AltairBackend(space_drawer=MagicMock())

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    def portrayal(agent):
        return AgentPortrayalStyle(
            x=0,
            y=0,
            color=color,
            edgecolors=color,
        )

    data = ab.collect_agent_data(DummySpace(), portrayal)

    assert data["color"][0] == expected
    assert data["stroke"][0] == expected


def test_altair_backend_warns_for_unused_setup_agents_kwargs():
    """Unused setup options identify their names and Matplotlib applicability."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((1, 1), random=model.random)
    CellAgent(model).cell = model.grid[(0, 0)]
    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle(), edgecolors="red", plotnonfinite=True
    )

    with pytest.warns(UserWarning) as record:
        renderer.draw_agents()

    message = str(record[0].message)
    assert "edgecolors" in message
    assert "plotnonfinite" in message
    assert "Matplotlib backend" in message


def test_matplotlib_backend_warns_for_altair_chart_size_in_setup_agents():
    """An Altair chart size given to setup_agents is ignored with a warning."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((1, 1), random=model.random)
    CellAgent(model).cell = model.grid[(0, 0)]
    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(
        lambda _: AgentPortrayalStyle(), chart_width=400, chart_height=300
    )

    with pytest.warns(
        UserWarning,
        match="unused with the Matplotlib backend: chart_width, chart_height",
    ):
        renderer.draw_agents()

    (collection,) = renderer.canvas.collections
    assert len(collection.get_offsets()) == 1


def test_matplotlib_backend_draw_agents_bad_marker(monkeypatch):
    """Test drawing agents with nonexistent marker file raises ValueError."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    monkeypatch.setattr("os.path.isfile", lambda path: False)
    arguments = {
        "loc": np.array([[0, 0]]),
        "marker": np.array(["notafile.png"], dtype=object),
        "zorder": np.array([1]),
        "s": np.array([1]),
        "c": np.array(["red"]),
        "alpha": np.array([1.0]),
        "edgecolors": np.array(["black"]),
        "linewidths": np.array([1]),
    }
    with pytest.raises(ValueError):
        mb.draw_agents(arguments.copy())


def test_matplotlib_backend_draw_property():
    """Test drawing property layer."""
    # Test with color
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    # set up space and layer
    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)

    result = mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(  # noqa: E741
            color="red", alpha=0.5, vmin=0, vmax=1, colorbar=False
        ),
    )
    assert result[0] == mb.ax
    assert result[1] is None

    result = mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(  # noqa: E741
            colormap="viridis", alpha=0.5, vmin=0, vmax=1, colorbar=True
        ),
    )
    assert result[0] == mb.ax
    assert result[1] is not None

    with pytest.raises(ValueError, match="Specify one of 'color' or 'colormap'"):
        mb.draw_property_layer(
            space,
            space.property_layers,
            lambda l: PropertyLayerStyle(  # noqa: E741
                color=None, colormap=None, alpha=1.0, vmin=0, vmax=1, colorbar=False
            ),
        )


def test_matplotlib_backend_property_layer_colorbar_opens_no_pyplot_figure():
    """The colorbar goes on the renderer's figure, without opening a pyplot one.

    A pyplot figure stays open, so a notebook would show it as an extra, empty
    figure under the cell.
    """
    plt.close("all")
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)

    _, cbar = mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(colormap="viridis", colorbar=True),  # noqa: E741
    )

    assert cbar.ax.figure is mb.ax.figure
    assert plt.get_fignums() == []


def test_matplotlib_backend_draw_property_layer_with_nan():
    """A single NaN cell stays transparent without hiding the rest of the layer."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    space = OrthogonalMooreGrid([6, 6], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    layer = space.property_layers["test"]
    layer[:] = np.arange(36, dtype=float).reshape(6, 6)
    layer[2, 2] = np.nan

    mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(color="red", colorbar=False),  # noqa: E741
    )
    alpha = np.asarray(mb.ax.get_images()[-1].get_array()[..., 3], dtype=float)
    assert np.nanmean(alpha > 0.01) > 0.9
    assert alpha[2, 2] == 0 or np.isnan(alpha[2, 2])

    mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(colormap="viridis", colorbar=False),  # noqa: E741
    )
    image = mb.ax.get_images()[-1].get_array()
    assert np.ma.count_masked(image) == 1


def test_altair_backend_draw_property_layer_with_nan():
    """The color scale domain stays finite when the layer contains a NaN."""
    ab = AltairBackend(space_drawer=MagicMock())

    space = OrthogonalMooreGrid([6, 6], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    layer = space.property_layers["test"]
    layer[:] = np.arange(36, dtype=float).reshape(6, 6)
    layer[2, 2] = np.nan

    chart = ab.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(color="red", colorbar=True),  # noqa: E741
    )
    domain = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]["domain"]
    assert domain == [0.0, 35.0]


@pytest.mark.parametrize(
    "colormap",
    ["coolwarm", colormaps["Blues"], ["white", "green"]],
    ids=["name", "Colormap", "list"],
)
def test_altair_backend_property_layer_takes_matplotlib_colormaps(colormap):
    """Altair takes a layer's colors from the Matplotlib colormap, like Matplotlib."""
    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("food", default_value=0.0)
    space.property_layers["food"][:] = [[0.0, 1.0], [2.0, 3.0]]

    chart = AltairBackend(space_drawer=MagicMock()).draw_property_layer(
        space,
        space.property_layers,
        lambda _: PropertyLayerStyle(colormap=colormap),
    )

    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == [0.0, 3.0]
    cmap = get_colormap(colormap, "food")
    assert scale["range"][0] == to_hex(cmap(0.0), keep_alpha=True)
    assert scale["range"][-1] == to_hex(cmap(1.0), keep_alpha=True)


@pytest.mark.parametrize(
    "style", [PropertyLayerStyle(color="red"), PropertyLayerStyle(colormap="viridis")]
)
def test_altair_backend_uniform_property_layer_gets_the_lowest_color(style):
    """With vmin equal to vmax every cell gets the lowest color, as in Matplotlib."""
    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("pollution", default_value=5.0)

    chart = AltairBackend(space_drawer=MagicMock()).draw_property_layer(
        space, space.property_layers, lambda _: style
    )

    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]
    # a domain starting at the value gives it the lowest color, as Normalize does
    assert scale["domain"] == [5.0, 6.0]


def test_altair_backend_numeric_agent_colors_follow_matplotlib():
    """Agents colored by a number get the colormap's colors, as with Matplotlib's scatter."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    for cell in list(model.grid.all_cells)[:2]:
        CellAgent(model).cell = cell

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle(color=1), cmap=plt.cm.coolwarm
    )
    chart = renderer.draw_agents()

    scale = chart.to_dict()["encoding"]["fill"]["scale"]
    # equal values get the lowest color, as with Matplotlib's Normalize
    assert scale["domain"] == [1, 2]
    assert scale["range"][0] == to_hex(plt.cm.coolwarm(0.0), keep_alpha=True)


def test_altair_backend_colormap_with_few_colors_splits_values_into_bins():
    """A colormap with few colors, such as tab10, gives every value one of them.

    Matplotlib splits vmin to vmax into one equal bin per color, so with the
    values 0, 1 and 2 the middle one gets tab10's sixth color, not a blend.
    """
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 1), random=model.random)
    model.grid.create_property_layer("kind", default_value=0.0)
    model.grid.property_layers["kind"][:] = [[0.0], [1.0], [2.0]]
    for kind, cell in enumerate(model.grid.all_cells):
        agent = CellAgent(model)
        agent.cell, agent.kind = cell, kind

    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_agents(lambda a: AgentPortrayalStyle(color=a.kind), cmap="tab10")
    renderer.setup_property_layer(lambda _: PropertyLayerStyle(colormap="tab10"))
    agent_scale = renderer.draw_agents().to_dict()["encoding"]["fill"]["scale"]
    layer_chart = renderer.draw_property_layer().to_dict()
    layer_scale = layer_chart["layer"][0]["encoding"]["color"]["scale"]

    tab10 = [to_hex(c, keep_alpha=True) for c in colormaps["tab10"].colors]
    for scale in (agent_scale, layer_scale):
        assert scale["type"] == "quantize"
        assert scale["domain"] == [0, 2]
        assert scale["range"] == tab10


def _agents_colored_by_kind(portrayal):
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 1), random=model.random)
    for kind in range(3):
        agent = CellAgent(model)
        agent.cell, agent.kind = model.grid[(kind, 0)], kind
    renderer = SpaceRenderer(model, backend="altair")
    return renderer.setup_agents(portrayal, cmap="tab10").draw_agents()


def test_altair_backend_outlines_numeric_colors_in_their_own_color():
    """Agents colored by a number are outlined in their own color, as in Matplotlib."""
    chart = _agents_colored_by_kind(lambda a: AgentPortrayalStyle(color=a.kind))

    encoding = chart.to_dict()["encoding"]
    assert encoding["stroke"]["field"] == "original_color"
    assert encoding["stroke"]["scale"] == encoding["fill"]["scale"]


@pytest.mark.parametrize("cmap", ["viridis", "tab10"])
def test_altair_backend_numeric_colors_keep_their_edgecolors(cmap):
    """Explicit edge colors must not remove other agents' default outlines."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 1), random=model.random)

    for kind in range(4):
        agent = CellAgent(model)
        agent.cell = model.grid[(kind, 0)]
        agent.kind = kind

    renderer = SpaceRenderer(model, backend="altair")
    chart = renderer.setup_agents(
        lambda a: AgentPortrayalStyle(
            color=a.kind,
            edgecolors=["#000000", None, "none", None][a.kind],
            marker="x" if a.kind == 3 else "o",
        ),
        cmap=cmap,
    ).draw_agents()

    encoding = chart.to_dict()["encoding"]
    stroke = encoding["stroke"]

    assert stroke["field"] == "original_color"
    assert stroke["scale"] == encoding["fill"]["scale"]
    assert stroke["legend"] is None
    assert stroke["condition"]["test"] == "isString(datum.viz_stroke_color)"
    assert stroke["condition"]["value"] == {"expr": "datum.viz_stroke_color"}
    strokes = chart.data["viz_stroke_color"].tolist()
    assert strokes[0] == "#000000"
    assert pd.isna(strokes[1])
    assert strokes[2] == "none"
    assert pd.isna(strokes[3])


def test_matplotlib_backend_draw_property_layer_all_nan():
    """An all-NaN layer renders fully transparent instead of crashing."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    space = OrthogonalMooreGrid([6, 6], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    layer = space.property_layers["test"]
    layer[:] = np.nan

    mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(color="red", colorbar=False),  # noqa: E741
    )
    alpha = np.asarray(mb.ax.get_images()[-1].get_array()[..., 3], dtype=float)
    assert np.nanmean(alpha > 0.01) == 0

    mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(colormap="viridis", colorbar=False),  # noqa: E741
    )
    image = mb.ax.get_images()[-1].get_array()
    assert np.ma.count_masked(image) == layer.size


def test_matplotlib_backend_hex_property_layer_single_finite_with_nan():
    """HexGrid colormap keeps NaN cells transparent next to one finite cell."""
    space = HexGrid([2, 3], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    layer = space.property_layers["test"]
    data = np.full((2, 3), np.nan)
    data[0, 0] = 5.0
    layer[:] = data

    mb = MatplotlibBackend(space_drawer=HexSpaceDrawer(space))
    mb.initialize_canvas()
    mb.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(colormap="viridis", colorbar=False),  # noqa: E741
    )
    facecolors = np.asarray(mb.ax.collections[-1].get_facecolors())
    assert facecolors.shape == (6, 4)
    assert facecolors[0, 3] > 0.5
    assert np.all(facecolors[1:, 3] == 0)


def test_altair_backend_draw_property_layer_all_nan():
    """An all-NaN layer does not crash the color scale."""
    ab = AltairBackend(space_drawer=MagicMock())

    space = OrthogonalMooreGrid([6, 6], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    layer = space.property_layers["test"]
    layer[:] = np.nan

    chart = ab.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(color="red", colorbar=True),  # noqa: E741
    )
    domain = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]["domain"]
    assert domain == [0.0, 1.0]


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
@pytest.mark.parametrize(
    ("values", "limits", "expected"),
    [
        ([0, 1, np.inf, -np.inf], (None, None), (0, 1)),
        ([0, 1, np.inf, -np.inf], (-1, 2), (-1, 2)),
        ([0, 1, np.inf, -np.inf], (-1, None), (-1, 1)),
        ([0, 1, np.inf, -np.inf], (None, 2), (0, 2)),
        ([np.inf, -np.inf, np.nan, np.inf], (None, None), (0, 1)),
    ],
    ids=["automatic", "explicit", "explicit-minimum", "explicit-maximum", "no-finite"],
)
def test_property_layer_nonfinite_bounds(backend_cls, values, limits, expected):
    """Automatic scale limits ignore infinities and preserve explicit bounds."""
    space = OrthogonalMooreGrid((2, 2), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = np.array(values).reshape(2, 2)
    backend = backend_cls(space_drawer=MagicMock())
    backend.initialize_canvas()
    try:
        result = backend.draw_property_layer(
            space,
            space.property_layers,
            lambda _: PropertyLayerStyle(
                colormap="viridis", vmin=limits[0], vmax=limits[1], colorbar=True
            ),
        )
        if backend_cls is AltairBackend:
            actual = result.to_dict()["layer"][0]["encoding"]["color"]["scale"][
                "domain"
            ]
        else:
            actual = (result[1].norm.vmin, result[1].norm.vmax)
        assert tuple(actual) == expected
    finally:
        if backend_cls is MatplotlibBackend:
            plt.close(backend.ax.figure)


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
@pytest.mark.parametrize(
    ("values", "vmin", "vmax", "expected_mpl", "expected_altair"),
    [
        ([1.0] * 4, 5, None, (5, 6), [5, 6]),
        ([1.0] * 4, None, -1, (-2, -1), [-2, -1]),
        ([np.nan] * 4, 5, None, (5, 6), [5, 6]),
        ([np.nan] * 4, None, -1, (-2, -1), [-2, -1]),
        ([1.0] * 4, np.uint8(255), None, (255, 256), [255, 256]),
        ([1.0] * 4, None, np.uint8(0), (-1, 0), [-1, 0]),
        ([1.0] * 4, np.int8(127), None, (127, 128), [127, 128]),
        ([1.0] * 4, None, np.int8(-128), (-129, -128), [-129, -128]),
    ],
    ids=[
        "vmin-above-data",
        "vmax-below-data",
        "vmin-above-nan",
        "vmax-below-nan",
        "unsigned-vmin",
        "unsigned-vmax",
        "signed-vmin",
        "signed-vmax",
    ],
)
def test_property_layer_single_bound_clamps_resolved_range(
    backend_cls, values, vmin, vmax, expected_mpl, expected_altair
):
    """A single bound outside the data leaves a one-unit range."""
    space = OrthogonalMooreGrid((2, 2), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = np.array(values).reshape(2, 2)
    backend = backend_cls(space_drawer=MagicMock())
    backend.initialize_canvas()
    try:
        result = backend.draw_property_layer(
            space,
            space.property_layers,
            lambda _: PropertyLayerStyle(
                colormap="viridis", vmin=vmin, vmax=vmax, colorbar=True
            ),
        )
        if backend_cls is AltairBackend:
            actual = result.to_dict()["layer"][0]["encoding"]["color"]["scale"][
                "domain"
            ]
            assert actual == expected_altair
        else:
            norm = backend.ax.images[0].norm
            assert (norm.vmin, norm.vmax) == expected_mpl
            assert result[1].norm.vmin <= result[1].norm.vmax
            backend.ax.figure.savefig(io.BytesIO(), format="png")
    finally:
        if backend_cls is MatplotlibBackend:
            plt.close(backend.ax.figure)


@pytest.mark.parametrize(
    ("bounds", "endpoint"), [({"vmax": 1}, 1.0), ({"vmin": 6}, 0.0)]
)
def test_property_layer_single_bound_uses_end_color(bounds, endpoint):
    """Values beyond a single bound get the corresponding end color."""
    space = OrthogonalMooreGrid((2, 2), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = [[2, 3], [4, 5]]
    style = PropertyLayerStyle(colormap="viridis", colorbar=False, **bounds)
    expected = plt.cm.viridis(endpoint)

    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    try:
        mb.draw_property_layer(space, space.property_layers, lambda _: style)
        image = mb.ax.images[0]
        assert np.all(image.to_rgba(image.get_array()) == expected)
    finally:
        plt.close(mb.ax.figure)

    chart = AltairBackend(space_drawer=MagicMock()).draw_property_layer(
        space, space.property_layers, lambda _: style
    )
    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]
    assert scale["clamp"]
    index = -1 if endpoint else 0
    assert scale["domain"][index] == bounds["vmax" if endpoint else "vmin"]
    assert scale["range"][index] == to_hex(expected, keep_alpha=True)


@pytest.mark.parametrize("grid_cls", [OrthogonalMooreGrid, HexGrid])
def test_matplotlib_property_layer_nonfinite_cells_keep_finite_colors(grid_cls):
    """Nonfinite cells are transparent without changing finite cells' colors."""
    space = grid_cls((2, 3), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = [[0, 1, 0.5], [np.inf, -np.inf, np.nan]]
    drawer = HexSpaceDrawer(space) if grid_cls is HexGrid else MagicMock()
    backend = MatplotlibBackend(space_drawer=drawer)
    backend.initialize_canvas()
    try:
        backend.draw_property_layer(
            space,
            space.property_layers,
            lambda _: PropertyLayerStyle(color="red", alpha=0.8, colorbar=False),
        )
        if grid_cls is HexGrid:
            alpha = backend.ax.collections[-1].get_facecolors()[:, 3].reshape(2, 3)
        else:
            alpha = np.asarray(backend.ax.images[-1].get_array())[..., 3].T
        np.testing.assert_allclose(alpha, [[0.0, 0.8, 0.4], [0.0, 0.0, 0.0]])

        backend.draw_property_layer(
            space,
            space.property_layers,
            lambda _: PropertyLayerStyle(
                colormap=["black", "white"], alpha=0.8, colorbar=False
            ),
        )
        if grid_cls is HexGrid:
            colors = backend.ax.collections[-1].get_facecolors()[:2]
        else:
            image = backend.ax.images[-1]
            colors = image.to_rgba(image.get_array(), alpha=0.8)[:2, 0]
        np.testing.assert_allclose(colors, [[0, 0, 0, 0.8], [1, 1, 1, 0.8]])
    finally:
        plt.close(backend.ax.figure)


def test_matplotlib_backend_preserves_colorbar_from_previous_layer(monkeypatch):
    """A layer without a colorbar does not clear the previous layer's colorbar."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()

    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("layer_a", default_value=0.0)
    space.create_property_layer("layer_b", default_value=1.0)

    created_colorbars = []
    original_colorbar = mb.ax.figure.colorbar

    def track_colorbar(*args, **kwargs):
        colorbar = original_colorbar(*args, **kwargs)
        created_colorbars.append(colorbar)
        return colorbar

    monkeypatch.setattr(mb.ax.figure, "colorbar", track_colorbar)

    result = mb.draw_property_layer(
        space,
        space.property_layers,
        lambda layer_name: PropertyLayerStyle(
            colormap="viridis",
            alpha=0.5,
            vmin=0,
            vmax=1,
            colorbar=layer_name == "layer_a",
        ),
    )

    assert len(mb.ax.images) == 2
    assert len(created_colorbars) == 1
    assert result[0] is mb.ax
    assert result[1] is created_colorbars[0]


def test_altair_backend_draw_structure():
    """Test AltairBackend draw_structure returns chart."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.draw_altair = MagicMock(return_value="chart")
    assert ab.draw_structure() == "chart"


def test_altair_backend_draw_property_hexgrid_fills_hexagons():
    """A HexGrid property layer renders filled hexagons, not a square rect grid."""
    space = HexGrid([3, 3], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    ab = AltairBackend(space_drawer=HexSpaceDrawer(space))

    chart = ab.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(  # noqa: E741
            colormap="viridis", alpha=0.5, vmin=0, vmax=1, colorbar=True
        ),
    )

    layer_spec = chart.to_dict()["layer"][0]
    # Hex cells are drawn as filled closed polygons (a filled line mark),
    # not the square rect grid used for orthogonal spaces.
    assert layer_spec["mark"]["type"] == "line"
    assert layer_spec["mark"]["filled"] is True
    assert "color" in layer_spec["encoding"]


def test_altair_backend_hex_property_layer_rows_follow_the_cells():
    """Each hexagon gives seven rows in drawing order, closed and with its value."""
    space = HexGrid([3, 2], random=random.Random(42))
    layer = space.create_property_layer("test", default_value=0.0)
    layer[:] = np.arange(6).reshape(3, 2)
    drawer = HexSpaceDrawer(space)
    ab = AltairBackend(space_drawer=drawer)

    chart = ab.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(  # noqa: E741
            colormap="viridis", alpha=0.5, vmin=0, vmax=5
        ),
    )

    rows = chart.data  # alt.layer moves the data of a single layer up
    expected = [
        {"cell": cell, "order": order, "x": x, "y": y, "value": float(value)}
        for cell, (vertices, value) in enumerate(zip(drawer.hexagons, layer.ravel()))
        for order, (x, y) in enumerate([*vertices, vertices[0]])
    ]
    assert rows.to_dict("records") == expected


def test_altair_backend_draw_property_orthogonal_uses_rect():
    """An orthogonal grid property layer still uses the square rect path."""
    space = OrthogonalMooreGrid([3, 3], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    ab = AltairBackend(space_drawer=MagicMock())

    chart = ab.draw_property_layer(
        space,
        space.property_layers,
        lambda l: PropertyLayerStyle(  # noqa: E741
            colormap="viridis", alpha=0.5, vmin=0, vmax=1, colorbar=True
        ),
    )

    layer_spec = chart.to_dict()["layer"][0]
    assert layer_spec["mark"]["type"] == "rect"


def test_altair_backend_collects_agent_data():
    """Test collect_agent_data."""
    ab = AltairBackend(space_drawer=MagicMock())

    class DummyAgent:
        position = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    # Test with AgentPortrayalStyle
    def agent_portrayal_style(agent):
        return AgentPortrayalStyle(
            x=0,
            y=0,
            size=5,
            color="tab:orange",
            marker="o",
            zorder=1,
            alpha=1.0,
            edgecolors="black",
            linewidths=1,
        )

    data = ab.collect_agent_data(DummySpace(), agent_portrayal_style)
    assert data["color"][0] == "#ff7f0e"
    assert "loc" in data and data["loc"].shape[0] == 1


def test_altair_backend_collects_agent_data_marker_mapping():
    """Test collect_agent_data maps markers to Altair shapes."""
    ab = AltairBackend(space_drawer=MagicMock())

    class DummyAgent:
        pos = (0, 0)
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent()]

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            x=0, y=0, size=5, color="red", marker="s", zorder=1, alpha=1.0
        )

    data = ab.collect_agent_data(DummySpace(), agent_portrayal)
    assert data["shape"][0] == "square"


def test_altair_backend_draws_tuple_colors():
    """RGB and RGBA tuples work as color and edgecolors, as in Matplotlib."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits = MagicMock(return_value=(0, 10, 0, 10))

    class DummyAgent:
        cell = types.SimpleNamespace(coordinate=(0, 0))

    class DummySpace:
        agents: ClassVar[list] = [DummyAgent(), DummyAgent()]

    colors = iter([(1.0, 0.0, 0.0, 0.5), "blue"])

    def agent_portrayal(agent):
        return AgentPortrayalStyle(x=0, y=0, color=next(colors), edgecolors=(0, 0, 1))

    data = ab.collect_agent_data(DummySpace(), agent_portrayal)
    assert list(data["color"]) == ["#ff0000", "#0000ff"]
    assert list(data["stroke"]) == ["#0000ff", "#0000ff"]

    chart = ab.draw_agents(data)
    rows = next(iter(chart.to_dict()["datasets"].values()))
    assert [row["viz_stroke_color"] for row in rows] == ["#0000ff", "#0000ff"]


def test_altair_backend_draw_agents():
    """Test draw_agents."""
    # Test with empty data
    ab = AltairBackend(space_drawer=MagicMock())
    result = ab.draw_agents({"loc": np.array([])})
    assert result is None

    # Test with data
    arguments = {
        "loc": np.array([[0, 0], [1, 1]]),
        "size": np.array([5, 5]),
        "shape": np.array(["circle", "square"]),
        "opacity": np.array([1.0, 1.0]),
        "strokeWidth": np.array([1, 1]),
        "color": np.array(["red", "blue"]),
        "filled": np.array([True, True]),
        "stroke": np.array(["black", "black"]),
        "tooltip": np.array([None, None]),
        "order": np.array([1, 1]),
    }
    ab.space_drawer.get_viz_limits = MagicMock(return_value=(0, 10, 0, 10))
    assert ab.draw_agents(arguments) is not None


@pytest.mark.parametrize("markers", [["o", "^"], ["^", "o"]])
def test_altair_backend_shape_legend_order_ignores_agent_order(markers):
    """The shape legend keeps its order when agents swap places in the data."""
    model = Model(rng=1)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)
    for position, marker in zip([(0, 0), (2, 2)], markers):
        agent = CellAgent(model)
        agent.cell = model.grid[position]
        agent.marker = marker

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(marker=agent.marker)
    )
    spec = renderer.draw_agents().to_dict()

    assert spec["encoding"]["shape"]["scale"]["domain"] == ["circle", "triangle-up"]


def test_altair_backend_draw_agents_paints_higher_zorder_on_top():
    """A higher zorder is painted on top, whatever order the agents were placed in."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((1, 1), random=model.random)
    for zorder in (2, 1):
        agent = CellAgent(model)
        agent.cell = model.grid[(0, 0)]
        agent.zorder = zorder

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(zorder=agent.zorder)
    )
    chart = renderer.draw_agents()

    # Vega-Lite paints marks that aren't stacked in the order of this field
    assert chart.to_dict()["encoding"]["order"] == {
        "field": "order",
        "type": "quantitative",
    }
    assert chart.data["order"].tolist() == [2, 1]


def test_altair_backend_draw_property_layer():
    """Test drawing property_layer."""
    ab = AltairBackend(space_drawer=MagicMock())

    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)

    assert (
        ab.draw_property_layer(
            space,
            space.property_layers,
            lambda l: PropertyLayerStyle(  # noqa: E741
                color="red", alpha=0.5, vmin=0, vmax=1, colorbar=False
            ),
        )
        is not None
    )

    assert (
        ab.draw_property_layer(
            space,
            space.property_layers,
            lambda l: PropertyLayerStyle(  # noqa: E741
                colormap="viridis", alpha=0.5, vmin=0, vmax=1, colorbar=True
            ),
        )
        is not None
    )

    with pytest.raises(ValueError, match="Specify one of 'color' or 'colormap'"):
        ab.draw_property_layer(
            space,
            space.property_layers,
            lambda l: PropertyLayerStyle(  # noqa: E741
                color=None, colormap=None, alpha=1.0, vmin=0, vmax=1, colorbar=False
            ),
        )


def test_altair_backend_draw_property_layer_returns_none_when_all_skipped():
    """Returning None or skipping all layers yields None instead of an empty LayerChart."""
    ab = AltairBackend(space_drawer=MagicMock())
    space = OrthogonalMooreGrid([2, 2], random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)

    assert ab.draw_property_layer(space, space.property_layers, lambda _: None) is None

    space.property_layers["bad"] = np.zeros((1, 1))
    with pytest.warns(UserWarning, match="Property Layer bad dimensions"):
        assert (
            ab.draw_property_layer(
                space,
                {"bad": space.property_layers["bad"]},
                lambda _: PropertyLayerStyle(color="red"),
            )
            is None
        )


@pytest.mark.parametrize("backend_cls", [AltairBackend, MatplotlibBackend])
@pytest.mark.parametrize(
    "space_factory",
    [
        lambda: ContinuousSpace([[0, 10], [0, 10]], random=random.Random(42)),
        lambda: Network(nx.path_graph(3), random=random.Random(42)),
        lambda: VoronoiGrid(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], random=random.Random(42)
        ),
    ],
    ids=["continuous", "network", "voronoi"],
)
@pytest.mark.parametrize(
    "portrayal",
    [lambda _: None, lambda _: PropertyLayerStyle(color="red")],
    ids=["none-portrayal", "color-portrayal"],
)
def test_backend_draw_property_layer_unsupported_space(
    backend_cls, space_factory, portrayal
):
    """Unsupported space types raise NotImplementedError in both backends."""
    backend = backend_cls(space_drawer=MagicMock())
    space = space_factory()

    with pytest.raises(
        NotImplementedError, match="Property Layer visualization not implemented"
    ):
        backend.draw_property_layer(
            space,
            {"layer": np.zeros((2, 2))},
            portrayal,
        )


def test_backend_get_agent_pos():
    """Test extracting agent position from pos and cell.coordinate attributes."""
    mb = MatplotlibBackend(space_drawer=MagicMock())

    class AgentWithPos:
        position = (1, 2)

    x, y = mb._get_agent_pos(AgentWithPos(), None)
    assert (x, y) == (1, 2)

    class AgentWithCell:
        position = (3, 4)
        cell = types.SimpleNamespace(coordinate=(3, 4))

    x, y = mb._get_agent_pos(AgentWithCell(), None)
    assert (x, y) == (3, 4)


def test_backend_get_agent_pos_uses_space_drawer_viz_dims():
    """Backends should project continuous positions using the space drawer's viz_dims."""
    mb = MatplotlibBackend(space_drawer=types.SimpleNamespace(viz_dims=(0, 2)))

    class DummyAgent:
        position = (0.1, 0.2, 0.3)

    x, y = mb._get_agent_pos(DummyAgent(), None)
    assert (x, y) == (0.1, 0.3)


def test_backend_get_agent_pos_raises_when_viz_dims_out_of_range():
    """Backends should raise a helpful error when viz_dims do not match the position."""
    mb = MatplotlibBackend(space_drawer=types.SimpleNamespace(viz_dims=(0, 2)))

    class DummyAgent:
        position = (0.1, 0.2)

    with pytest.raises(ValueError, match="not have enough dimensions"):
        mb._get_agent_pos(DummyAgent(), None)


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
def test_backend_collect_agent_data_projects_3d_continuous_positions(backend_cls):
    """Test collect_agent_data projects nD continuous positions onto viz_dims."""
    backend = backend_cls(space_drawer=MagicMock())
    model = Model(rng=42)
    space = ContinuousSpace(
        dimensions=np.array([[0, 1], [0, 1], [0, 1]]),
        torus=False,
        random=model.random,
    )

    ContinuousSpaceAgent(model, space, position=[0.1, 0.2, 0.3])
    ContinuousSpaceAgent(model, space, position=[0.4, 0.5, 0.6])

    def agent_portrayal(agent):
        return AgentPortrayalStyle(
            x=None,
            y=None,
            size=5,
            color="red",
            marker="o",
            zorder=1,
            alpha=1.0,
            edgecolors="black",
            linewidths=1,
        )

    data = backend.collect_agent_data(space, agent_portrayal)

    assert data["loc"].shape == (2, 2)
    np.testing.assert_allclose(data["loc"][:, 0], [0.1, 0.4])
    np.testing.assert_allclose(data["loc"][:, 1], [0.2, 0.5])


def test_backends_handle_errors():
    """Test error handling scenarios for invalid agent/property_layer data."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    arguments = {
        "loc": np.array([[0, 0]]),
        "marker": np.array(["o"]),
        "zorder": np.array([1]),
        "s": np.array([5]),
        "c": np.array(["red"]),
        "alpha": np.array([1.0]),
        "edgecolors": np.array(["black"]),
        "linewidths": np.array([1]),
    }
    with pytest.raises(ValueError):
        mb.draw_agents(arguments, edgecolors="blue")


@pytest.mark.parametrize(
    ("portrayal_size", "default_size", "expected_size"),
    [
        (0, 100, 0),  # Explicit zero preserved (the bug)
        (5, 100, 5),  # Explicit positive preserved
        (None, 100, 100),  # size=None -> default_size
        (None, 0, 0),  # size=None -> default_size=0
        (None, None, 50),  # Both None -> class default
    ],
)
def test_collect_agent_data_size_fallback(portrayal_size, default_size, expected_size):
    """Test size fallback logic: explicit size preserved, None falls back correctly."""

    class DummyAgent:
        def __init__(self, position):
            self.position = position

    class DummySpace:
        pass

    portrayal = AgentPortrayalStyle(size=portrayal_size)
    space = DummySpace()
    space.agents = [DummyAgent((0, 1)), DummyAgent((2, 3))]

    backend = MatplotlibBackend(space_drawer=MagicMock())
    data = backend.collect_agent_data(
        space,
        lambda agent: portrayal,
        default_size=default_size,
    )

    assert data["s"].tolist() == [expected_size, expected_size]


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
def test_collect_agent_data_uses_space_coordinates_when_portrayal_none(backend_cls):
    """Space coordinates should be used when portrayal x, y are None."""

    class DummyAgent:
        def __init__(self, position):
            self.position = position

    class DummySpace:
        pass

    portrayal = AgentPortrayalStyle(x=None, y=None)
    space = DummySpace()
    space.agents = [DummyAgent((0, 1)), DummyAgent((2, 3))]

    backend = backend_cls(space_drawer=MagicMock())
    data = backend.collect_agent_data(space, lambda agent: portrayal)

    assert data["loc"].tolist() == [[0, 1], [2, 3]]
    assert (portrayal.x, portrayal.y) == (None, None)


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
def test_collect_agent_data_preserves_explicit_coordinates(backend_cls):
    """Explicit x, y coordinates should be used and not mutated."""

    class DummyAgent:
        def __init__(self, position):
            self.position = position

    class DummySpace:
        pass

    portrayal = AgentPortrayalStyle(x=10, y=20)
    space = DummySpace()
    space.agents = [DummyAgent((0, 1)), DummyAgent((2, 3))]

    backend = backend_cls(space_drawer=MagicMock())
    data = backend.collect_agent_data(space, lambda agent: portrayal)

    assert data["loc"].tolist() == [[10, 20], [10, 20]]
    assert (portrayal.x, portrayal.y) == (10, 20)


@pytest.mark.parametrize(
    ("edgecolors", "expected"),
    [
        ([None, None], []),
        (["black", None], ["black", None]),
        ([(1.0, 0.0, 0.0, 1.0), None], [(1.0, 0.0, 0.0, 1.0), None]),
    ],
)
def test_to_numpy_argument_array_edgecolors(edgecolors, expected):
    """Edgecolors preserve None, or drop entirely if unused by anyone."""
    result = _to_numpy_argument_array("edgecolors", edgecolors)
    assert result.tolist() == expected


def test_to_numpy_argument_array_preserves_tuple_markers():
    """Equal-length tuple marker specs must not collapse into a 2D array."""
    result = _to_numpy_argument_array("marker", [(3, 0, 0), (3, 0, 0)])
    assert result.shape == (2,)
    assert list(result) == [(3, 0, 0), (3, 0, 0)]


def test_to_numpy_argument_array_mixed_face_colors():
    """Face colors can be a mix of named and RGBA colors."""
    mixed = ["blue", (1.0, 0.0, 0.0, 1.0)]
    result = _to_numpy_argument_array("c", mixed)
    assert list(result) == mixed

    uniform = [(1.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0)]
    result = _to_numpy_argument_array("c", uniform)
    assert result.shape == (2, 4)


@pytest.mark.parametrize(
    "key",
    [
        "x",
        "y",
        "size",
        "shape",
        "opacity",
        "strokeWidth",
        "original_color",
        "is_filled",
        "original_stroke",
        "viz_fill_color",
        "viz_stroke_color",
        "order",
    ],
)
@pytest.mark.parametrize("colors", [["red", "blue"], [2, 4]])
def test_altair_tooltip_does_not_overwrite_rendering_columns(key, colors):
    """Tooltip fields must not change position, styling, or color inference."""
    backend = AltairBackend(space_drawer=MagicMock())
    backend.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2], [3, 4]]),
        "size": np.array([5, 10]),
        "shape": np.array(["circle", "square"]),
        "opacity": np.array([0.5, 1.0]),
        "strokeWidth": np.array([1, 2]),
        "color": np.array(colors),
        "filled": np.array([True, False]),
        "stroke": np.array(["black", "green"]),
        "tooltip": np.array([None, None]),
        "order": np.array([1, 1]),
    }
    control = backend.draw_agents(arguments)
    arguments["tooltip"] = np.array([{key: 99}, {key: None}], dtype=object)
    chart = backend.draw_agents(arguments)
    for column in control.data:
        assert chart.data[column].equals(control.data[column])
    encoding = chart.to_dict()["encoding"]
    control_encoding = control.to_dict()["encoding"]
    assert {k: v for k, v in encoding.items() if k != "tooltip"} == {
        k: v for k, v in control_encoding.items() if k != "tooltip"
    }
    tooltip = encoding["tooltip"][0]
    assert tooltip["title"] == key
    assert tooltip["field"] not in control.data
    assert chart.data[tooltip["field"]].iloc[0] == 99
    assert np.isnan(chart.data[tooltip["field"]].iloc[1])


def test_altair_tooltip_heterogeneous_keys_and_labels():
    """Preserve labels and missing values without interpreting field syntax."""
    backend = AltairBackend(space_drawer=MagicMock())
    backend.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2], [3, 4], [5, 6]]),
        "size": np.array([5, 5, 5]),
        "shape": np.array(["circle"] * 3),
        "opacity": np.ones(3),
        "strokeWidth": np.ones(3),
        "color": np.array(["red"] * 3),
        "filled": np.ones(3, dtype=bool),
        "stroke": np.array(["black"] * 3),
        "tooltip": np.array(
            [
                {"x": 99, "rate:Q": 1, "a.b": "first"},
                {"_mesa_tooltip_0": "user", "empty": None, "a[b]": "second"},
                None,
            ],
            dtype=object,
        ),
        "order": np.ones(3),
    }
    chart = backend.draw_agents(arguments)
    tooltips = chart.to_dict()["encoding"]["tooltip"]
    assert [t["title"] for t in tooltips] == sorted(
        ["x", "rate:Q", "a.b", "_mesa_tooltip_0", "empty", "a[b]"]
    )
    fields = {t["title"]: f"tooltip_{t['title']}" for t in tooltips}
    assert len(set(fields.values())) == len(fields)
    assert chart.data[fields["x"]].iloc[0] == 99
    assert chart.data[fields["_mesa_tooltip_0"]].iloc[1] == "user"
    assert chart.data[fields["a.b"]].iloc[0] == "first"
    assert chart.data[fields["a[b]"]].iloc[1] == "second"
    assert chart.data[fields["empty"]].isna().all()
    assert chart.data[list(fields.values())].iloc[2].isna().all()
    assert chart.data["x"].tolist() == [1, 3, 5]


def _tooltip_chart(tooltips, **kwargs):
    backend = AltairBackend(space_drawer=MagicMock())
    backend.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    count = len(tooltips)
    return backend.draw_agents(
        {
            "loc": np.ones((count, 2)),
            "size": np.ones(count),
            "shape": np.array(["circle"] * count),
            "opacity": np.ones(count),
            "strokeWidth": np.ones(count),
            "color": np.array(["red"] * count),
            "filled": np.ones(count, dtype=bool),
            "stroke": np.array(["black"] * count),
            "tooltip": np.array(tooltips, dtype=object),
            "order": np.ones(count),
        },
        **kwargs,
    )


def test_altair_tooltip_names_are_stable_for_post_processing():
    """Adding another tooltip does not rename existing data columns."""
    first = _tooltip_chart([{"wealth": 3}])
    second = _tooltip_chart([{"age": 4, "wealth": 3}])
    assert first.data["tooltip_wealth"].equals(second.data["tooltip_wealth"])
    from mesa.visualization import SpaceRenderer  # noqa: PLC0415

    renderer = SpaceRenderer.__new__(SpaceRenderer)
    renderer.post_process = lambda chart: chart.transform_filter(
        "datum.tooltip_wealth > 2"
    )
    assert renderer.post_process(second).to_dict()["transform"] == [
        {"filter": "datum.tooltip_wealth > 2"}
    ]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 2], "quantitative"),
        (["a", "b"], "nominal"),
        ([pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")], "temporal"),
        ([None, None], "nominal"),
    ],
)
def test_altair_tooltip_types(values, expected):
    """Tooltip specifications retain the inferred measurement type."""
    chart = _tooltip_chart([{"value": value} for value in values])
    assert chart.to_dict()["encoding"]["tooltip"][0]["type"] == expected


def test_altair_tooltip_values_json_cannot_hold_are_shown_as_text():
    """An Enum by its name, and a date, a tuple or another object as its text."""

    class State(Enum):
        INFECTED = 1

    class Risk(IntEnum):
        LOW = 1

    class Herd:
        def __str__(self):
            return "herd 3"

    chart = _tooltip_chart(
        [
            {
                "State": State.INFECTED,
                "Risk": Risk.LOW,
                "Herd": Herd(),
                "Day": datetime.date(2026, 1, 2),
                "Duration": np.timedelta64(5, "D"),
                "Cell": (2, 3),
                "Age": 4,
            }
        ]
    )

    json.dumps(chart.to_dict())
    assert chart.data["tooltip_State"].tolist() == ["INFECTED"]
    assert chart.data["tooltip_Risk"].tolist() == ["LOW"]
    assert chart.data["tooltip_Herd"].tolist() == ["herd 3"]
    assert chart.data["tooltip_Day"].tolist() == ["2026-01-02"]
    assert chart.data["tooltip_Duration"].tolist() == ["5 days"]
    assert chart.data["tooltip_Cell"].tolist() == ["(2, 3)"]
    assert chart.data["tooltip_Age"].tolist() == [4]


@pytest.mark.parametrize("key", [7, None, (1, 2)])
def test_altair_tooltip_titles_are_strings(key):
    """Non-string dictionary keys become valid tooltip titles."""
    chart = _tooltip_chart([{key: 3, "other": 4}])
    tooltip = next(
        t for t in chart.to_dict()["encoding"]["tooltip"] if t["title"] == str(key)
    )
    assert tooltip["field"] == f"tooltip_{key}"


def test_altair_tooltip_duplicate_string_labels():
    """Ambiguous labels cannot silently overwrite another tooltip column."""
    with pytest.raises(ValueError, match="distinct string labels"):
        _tooltip_chart([{1: 2, "1": 3}])


@pytest.mark.parametrize(
    "key, escaped",
    [
        ("a.b", r"a\.b"),
        ("a[b]", r"a\[b\]"),
        ("a\\b", r"a\\b"),
        ("rate:Q", "rate:Q"),
        ("Agent's age", r"Agent\'s age"),
        ('Length (in")', r"Length (in\")"),
    ],
)
def test_altair_tooltip_special_fields_are_literal(key, escaped):
    """Encoding field paths escape punctuation while dataframe names stay literal."""
    chart = _tooltip_chart([{key: 3}])
    tooltip = chart.to_dict()["encoding"]["tooltip"][0]
    assert tooltip["field"] == f"tooltip_{escaped}"
    assert chart.data[f"tooltip_{key}"].iloc[0] == 3


@pytest.mark.parametrize("title", ["", "Population"])
def test_altair_tooltip_preserves_chart_title(title):
    """Tooltip labels must not replace the chart title."""
    chart = _tooltip_chart([{"wealth": 3}], title=title)
    assert chart.to_dict()["title"] == title


def _uniform_alpha(space, mb, **style):
    with warnings.catch_warnings():
        # vmax == vmin: any warning (e.g. "invalid value encountered in
        # divide") is a failure
        warnings.simplefilter("error")
        mb.draw_property_layer(
            space,
            space.property_layers,
            lambda layer: PropertyLayerStyle(
                color="red", alpha=0.5, colorbar=False, **style
            ),
        )


def test_altair_backend_marker_size_is_points_squared_in_pixels():
    """A size is an area in points squared, like in Matplotlib at its 100 dpi."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2], [3, 4]]),
        "size": np.array([36, 144]),
        "shape": np.array(["circle", "circle"]),
        "opacity": np.array([1.0, 1.0]),
        "strokeWidth": np.array([1, 1]),
        "color": np.array(["red", "red"]),
        "filled": np.array([True, True]),
        "stroke": np.array([None, None]),
        "tooltip": np.array([None, None]),
        "order": np.array([1, 1]),
    }

    chart = ab.draw_agents(arguments)

    # a point is 100 / 72 pixels, so 36 and 144 points squared are 69.4 and 277.8
    points_to_pixels = 100 / 72
    assert chart.data["size"].tolist() == pytest.approx(
        [36 * points_to_pixels**2, 144 * points_to_pixels**2]
    )
    # Vega only multiplies the size, by the square of the plot's zoom
    spec = chart.to_dict()
    assert spec["encoding"]["size"]["scale"] == {
        "type": "linear",
        "domain": [0, 1],
        "range": [0, {"expr": "pow(marker_zoom, 2)"}],
    }
    # 450x350 is this much of the 610x448 plot in Matplotlib's figure
    (zoom,) = spec["params"]
    assert zoom == {"name": "marker_zoom", "value": pytest.approx(350 / 448)}


def test_matplotlib_backend_uniform_color_layer_orthogonal():
    """A uniform layer with a single color maps to 0, like matplotlib's Normalize."""
    mb = MatplotlibBackend(space_drawer=MagicMock())
    mb.initialize_canvas()
    space = OrthogonalMooreGrid([3, 3], random=random.Random(42))
    space.create_property_layer("test", default_value=5.0)
    layer = space.property_layers["test"]
    layer[1, 1] = np.nan

    _uniform_alpha(space, mb, vmin=5.0, vmax=5.0)

    alpha_channel = np.asarray(mb.ax.images[-1].get_array()[..., 3], dtype=float)
    assert np.all(alpha_channel == 0)


def test_matplotlib_backend_color_layer_alpha_above_vmax():
    """Values at or above vmax use the configured alpha on both grids."""
    for grid in (OrthogonalMooreGrid, HexGrid):
        space = grid([2, 2], random=random.Random(42))
        space.create_property_layer("test", default_value=0.0)
        space.property_layers["test"][:] = [[0, 10], [15, 20]]
        drawer = HexSpaceDrawer(space) if grid is HexGrid else MagicMock()
        mb = MatplotlibBackend(space_drawer=drawer)
        mb.initialize_canvas()

        _uniform_alpha(space, mb, vmax=10)

        if grid is HexGrid:
            alpha = mb.ax.collections[-1].get_facecolors()[:, 3]
        else:
            alpha = mb.ax.images[-1].get_array()[..., 3].T.ravel()
        np.testing.assert_array_equal(alpha, [0, 0.5, 0.5, 0.5])


def test_matplotlib_backend_uniform_color_layer_hexgrid():
    """Same result on a HexGrid: no warning, every cell maps to 0."""
    space = HexGrid([3, 3], random=random.Random(42))
    space.create_property_layer("test", default_value=5.0)
    mb = MatplotlibBackend(space_drawer=HexSpaceDrawer(space))
    mb.initialize_canvas()

    _uniform_alpha(space, mb)

    assert np.all(mb.ax.collections[-1].get_facecolors()[:, 3] == 0)


def test_matplotlib_backend_uniform_color_layer_matches_across_grids():
    """Default bounds on a uniform layer give the same alpha on both grids."""
    ortho = OrthogonalMooreGrid([3, 3], random=random.Random(42))
    ortho.create_property_layer("test", default_value=5.0)
    mb_o = MatplotlibBackend(space_drawer=MagicMock())
    mb_o.initialize_canvas()
    _uniform_alpha(ortho, mb_o)

    hexg = HexGrid([3, 3], random=random.Random(42))
    hexg.create_property_layer("test", default_value=5.0)
    mb_h = MatplotlibBackend(space_drawer=HexSpaceDrawer(hexg))
    mb_h.initialize_canvas()
    _uniform_alpha(hexg, mb_h)

    ortho_alpha = np.asarray(mb_o.ax.images[-1].get_array()[..., 3], dtype=float)
    hex_alpha = mb_h.ax.collections[-1].get_facecolors()[:, 3]
    assert np.all(ortho_alpha == 0)
    assert np.all(hex_alpha == 0)


def test_matplotlib_backend_uniform_color_layer_visible_with_range():
    """A uniform layer is drawn when vmin and vmax span a range, on both grids."""
    ortho = OrthogonalMooreGrid([3, 3], random=random.Random(42))
    ortho.create_property_layer("test", default_value=5.0)
    mb_o = MatplotlibBackend(space_drawer=MagicMock())
    mb_o.initialize_canvas()
    _uniform_alpha(ortho, mb_o, vmin=0.0, vmax=10.0)

    hexg = HexGrid([3, 3], random=random.Random(42))
    hexg.create_property_layer("test", default_value=5.0)
    mb_h = MatplotlibBackend(space_drawer=HexSpaceDrawer(hexg))
    mb_h.initialize_canvas()
    _uniform_alpha(hexg, mb_h, vmin=0.0, vmax=10.0)

    ortho_alpha = np.asarray(mb_o.ax.images[-1].get_array()[..., 3], dtype=float)
    hex_alpha = mb_h.ax.collections[-1].get_facecolors()[:, 3]
    assert np.allclose(ortho_alpha, 0.25)
    assert np.allclose(hex_alpha, 0.25)


_NAMED_VEGA_SHAPES = {
    "circle",
    "square",
    "cross",
    "diamond",
    "triangle-up",
    "triangle-down",
    "triangle-right",
    "triangle-left",
    "stroke",
    "arrow",
    "wedge",
    "triangle",
}


class _MarkerDummyAgent:
    position = (0, 0)
    cell = types.SimpleNamespace(coordinate=(0, 0))


class _MarkerDummySpace:
    agents: ClassVar[list] = [_MarkerDummyAgent()]


@pytest.mark.parametrize(
    "marker", ["*", "p", "d", "|", "_", ",", "h", "H", "x", "1", "2", "3", "4"]
)
def test_altair_backend_maps_matplotlib_markers_to_drawable_shapes(marker):
    """Every Matplotlib marker maps to a named Vega shape or an SVG path string."""
    ab = AltairBackend(space_drawer=MagicMock())

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # supported markers must not warn
        data = ab.collect_agent_data(
            _MarkerDummySpace(),
            lambda agent: AgentPortrayalStyle(size=5, color="red", marker=marker),
        )

    shape = data["shape"][0]
    assert shape in _NAMED_VEGA_SHAPES or shape in _SHAPE_PATHS
    assert shape != marker or shape in _NAMED_VEGA_SHAPES or shape == "x"


@pytest.mark.parametrize(
    ("marker", "shape"),
    [
        ("1", "tri down"),
        ("2", "tri up"),
        ("3", "tri left"),
        ("4", "tri right"),
        ("+", "plus"),
        ("x", "x"),
        ("P", "plus (filled)"),
        ("X", "x (filled)"),
        ("8", "octagon"),
        (".", "point"),
        (",", "pixel"),
    ],
)
def test_altair_backend_draws_each_marker_in_its_own_shape(marker, shape):
    """Thin Matplotlib markers stay thin, and filled ones keep their outline."""
    ab = AltairBackend(space_drawer=MagicMock())
    data = ab.collect_agent_data(
        _MarkerDummySpace(),
        lambda agent: AgentPortrayalStyle(size=5, color="red", marker=marker),
    )

    assert data["shape"][0] == shape


@pytest.mark.parametrize(
    ("name", "marker"),
    [
        ("circle", "o"),
        ("square", "s"),
        ("diamond", "D"),
        ("cross", "P"),
        ("triangle", "^"),
        ("triangle-up", "^"),
        ("triangle-down", "v"),
        ("triangle-left", "<"),
        ("triangle-right", ">"),
    ],
)
@pytest.mark.parametrize("backend", [AltairBackend, MatplotlibBackend])
def test_backends_draw_vega_shape_names_as_matplotlib_markers(backend, name, marker):
    """A Vega shape name draws the same shape as its Matplotlib marker in both backends."""
    renderer = backend(space_drawer=MagicMock())
    key = "shape" if backend is AltairBackend else "marker"

    def drawn_shape(marker):
        data = renderer.collect_agent_data(
            _MarkerDummySpace(),
            lambda agent: AgentPortrayalStyle(size=5, color="red", marker=marker),
        )
        return data[key][0]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the names must not fall back to a circle
        assert drawn_shape(name) == drawn_shape(marker)


def test_altair_backend_draws_custom_shapes_as_svg_paths():
    """Custom shapes keep a readable legend name and are drawn from an SVG path."""
    model = Model(rng=1)
    model.grid = OrthogonalMooreGrid((2, 1), random=model.random)
    for i, marker in enumerate(["*", "o"]):
        agent = CellAgent(model)
        agent.cell = model.grid[(i, 0)]
        agent.marker = marker

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(marker=agent.marker)
    )
    renderer.render()
    scales = [
        layer["encoding"]["shape"]["scale"]
        for layer in renderer.canvas.to_dict()["layer"]
        if "shape" in layer.get("encoding", {})
    ]

    assert len(scales) == 1
    assert set(scales[0]["domain"]) == {"star", "circle"}
    assert (
        dict(zip(scales[0]["domain"], scales[0]["range"]))["star"]
        == (_SHAPE_PATHS["star"])
    )


@pytest.mark.parametrize(
    ("markers", "legends"), [(["o", "o"], []), (["o", "s"], ["shape"])]
)
def test_altair_backend_shows_a_shape_legend_only_for_several_shapes(markers, legends):
    """As in Matplotlib, agents get no legend for their shape or opacity.

    Only when the agents differ in shape, a legend tells the shapes apart.
    """
    model = Model(rng=1)
    model.grid = OrthogonalMooreGrid((2, 1), random=model.random)
    for i, marker in enumerate(markers):
        agent = CellAgent(model)
        agent.cell = model.grid[(i, 0)]
        agent.marker = marker

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(marker=agent.marker, alpha=0.5)
    )
    renderer.render()
    agents = renderer.canvas.to_dict()["layer"][-1]["encoding"]

    shown = [
        channel
        for channel in ("shape", "opacity")
        if agents[channel].get("legend", "default") is not None
    ]
    assert shown == legends


def test_altair_backend_unsupported_marker_warns_and_falls_back_to_circle():
    """Markers Altair cannot draw (e.g. image paths) warn and become circles."""
    ab = AltairBackend(space_drawer=MagicMock())

    with pytest.warns(UserWarning, match="not supported in Altair"):
        data = ab.collect_agent_data(
            _MarkerDummySpace(),
            lambda agent: AgentPortrayalStyle(
                size=5, color="red", marker="/does/not/exist.png"
            ),
        )

    assert list(data["shape"]) == ["circle"]


@pytest.mark.parametrize("as_array", [False, True])
def test_altair_vertex_markers_warn_and_fall_back(as_array):
    """Unsupported vertex markers must warn rather than crash the Altair chart."""
    vertices = [(0, -1), (1, 0), (0, 1), (0.25, 0), (0, -1)]
    marker = np.asarray(vertices) if as_array else vertices
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 1), random=model.random)
    for i in range(2):
        CellAgent(model).cell = model.grid[i, 0]
    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda _: AgentPortrayalStyle(marker=marker)
    )
    with pytest.warns(UserWarning, match="not supported in Altair") as caught:
        renderer.render()
    assert len(caught) == 1
    assert renderer.agent_mesh.data["shape"].tolist() == ["circle", "circle"]


def test_matplotlib_backend_unsupported_marker_warns_and_falls_back_to_circle():
    """Markers Matplotlib cannot draw warn and fall back to 'o' instead of raising."""
    with pytest.warns(UserWarning, match="not supported in Matplotlib"):
        data = _to_numpy_argument_array("marker", ["o", "not-a-marker"])

    assert list(data) == ["o", "o"]


def test_matplotlib_backend_unsupported_marker_warns_once_per_marker():
    """The same unsupported marker warns only once per collection call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _to_numpy_argument_array("marker", ["not-a-marker", "not-a-marker"])

    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1


def test_matplotlib_backend_text_marker_is_kept():
    """Text markers such as a heart are valid for Matplotlib and must not warn."""
    markers = ["$\u2665$", "$a$", "o"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = _to_numpy_argument_array("marker", markers)

    assert list(data) == markers


def test_altair_svg_paths_fill_the_vega_box():
    """Vega expects custom paths in a box from -1 to 1, as the named shapes use."""
    for name, path in _SHAPE_PATHS.items():
        numbers = [float(n) for n in re.findall(r"-?\d+\.?\d*", path)]
        assert max(abs(n) for n in numbers) <= 1, name
        if name not in ("pixel", "point"):  # "," and "." are meant to be small
            assert max(abs(n) for n in numbers) >= 0.8, name


def test_matplotlib_backend_checks_each_distinct_marker_once(monkeypatch):
    """The marker check runs once per distinct marker, not once per agent."""
    calls = []
    original = matplotlib_backend.MarkerStyle

    def counting_marker_style(marker, *args, **kwargs):
        calls.append(marker)
        return original(marker, *args, **kwargs)

    monkeypatch.setattr(matplotlib_backend, "MarkerStyle", counting_marker_style)
    matplotlib_backend._is_marker_style.cache_clear()
    try:
        with pytest.warns(UserWarning, match="not supported in Matplotlib"):
            data = _to_numpy_argument_array("marker", ["o", "s", "not-a-marker"] * 100)
    finally:
        matplotlib_backend._is_marker_style.cache_clear()

    assert sorted(calls) == ["not-a-marker", "o", "s"]
    assert list(data[:3]) == ["o", "s", "o"]


def test_matplotlib_backend_unhashable_marker_is_passed_through():
    """Markers that cannot be hashed, such as vertex lists, skip the check."""
    vertices = [(0, 0), (1, 0), (0, 1)]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = _to_numpy_argument_array("marker", [vertices, "o", vertices])

    assert data[0] == vertices
    assert data[1] == "o"


@pytest.mark.parametrize(
    ("filled", "stroke", "expected"),
    [
        (True, None, "red"),
        (True, "black", "black"),
        (False, None, "red"),
    ],
)
def test_altair_backend_outline_colour_defaults_to_marker_colour(
    filled, stroke, expected
):
    """Like Matplotlib, a marker without an edge colour is outlined in its own colour."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2]]),
        "size": np.array([5]),
        "shape": np.array(["circle"]),
        "opacity": np.array([1.0]),
        "strokeWidth": np.array([1]),
        "color": np.array(["red"]),
        "filled": np.array([filled]),
        "stroke": np.array([stroke]),
        "tooltip": np.array([None]),
        "order": np.array([1]),
    }

    chart = ab.draw_agents(arguments)

    assert chart.data["viz_stroke_color"].iloc[0] == expected


def test_altair_backend_number_colour_gets_no_default_outline():
    """A number colour is mapped by the colormap, so it is not used as an outline colour."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2], [3, 4]]),
        "size": np.array([5, 5]),
        "shape": np.array(["circle", "circle"]),
        "opacity": np.array([1.0, 1.0]),
        "strokeWidth": np.array([1, 1]),
        "color": np.array([0, 1]),
        "filled": np.array([True, True]),
        "stroke": np.array([None, None]),
        "tooltip": np.array([None, None]),
        "order": np.array([1, 1]),
    }

    chart = ab.draw_agents(arguments, cmap="viridis")

    assert chart.data["viz_stroke_color"].tolist() == [None, None]


def test_altair_backend_fill_and_outline_colours_per_agent():
    """Each agent gets its own fill and outline colour, in the order of the agents."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2], [3, 4], [5, 6]]),
        "size": np.array([5, 5, 5]),
        "shape": np.array(["circle", "circle", "circle"]),
        "opacity": np.array([1.0, 1.0, 1.0]),
        "strokeWidth": np.array([1, 1, 1]),
        "color": np.array(["red", "blue", "green"]),
        "filled": np.array([True, True, False]),
        "stroke": np.array([None, "black", None]),
        "tooltip": np.array([None, None, None]),
        "order": np.array([1, 1, 1]),
    }

    chart = ab.draw_agents(arguments)

    # an outline defaults to the marker colour, and an unfilled marker is drawn
    # as its outline only
    fill = chart.data["viz_fill_color"]
    assert fill[:2].tolist() == ["red", "blue"]
    assert pd.isna(fill[2])
    assert chart.data["viz_stroke_color"].tolist() == ["red", "black", "green"]


def test_matplotlib_backend_image_path_marker_does_not_warn(tmp_path):
    """Existing image files are valid Matplotlib markers and must not warn."""
    image_path = tmp_path / "icon.png"
    Image.new("RGB", (4, 4)).save(image_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = _to_numpy_argument_array("marker", [str(image_path)])

    assert list(data) == [str(image_path)]


@pytest.mark.parametrize(
    ("linewidth", "pixels"), [(0, 0), (1, 100 / 72), (3, 300 / 72)]
)
def test_altair_backend_linewidths_are_converted_from_points_to_pixels(
    linewidth, pixels
):
    """Altair draws the outline as wide as Matplotlib does at 100 dpi."""
    ab = AltairBackend(space_drawer=MagicMock())
    ab.space_drawer.get_viz_limits.return_value = (0, 10, 0, 10)
    arguments = {
        "loc": np.array([[1, 2]]),
        "size": np.array([5]),
        "shape": np.array(["circle"]),
        "opacity": np.array([1.0]),
        "strokeWidth": np.array([linewidth]),
        "color": np.array(["red"]),
        "filled": np.array([True]),
        "stroke": np.array(["black"]),
        "tooltip": np.array([None]),
        "order": np.array([1]),
    }

    chart = ab.draw_agents(arguments)

    assert chart.data["strokeWidth"].iloc[0] == pytest.approx(pixels)
    # Vega only multiplies the width, by the plot's zoom
    assert chart.to_dict()["encoding"]["strokeWidth"]["scale"] == {
        "type": "linear",
        "domain": [0, 1],
        "range": [0, {"expr": "marker_zoom"}],
    }


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_agent_portrayal_none_hides_agent(backend):
    """An agent whose portrayal is None is left out of the drawing."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 5), random=model.random)
    for cell in list(model.grid.all_cells)[:4]:
        CellAgent(model).cell = cell
    hidden = {agent for agent in model.agents if agent.unique_id % 2 == 0}

    renderer = SpaceRenderer(model, backend=backend)
    renderer.setup_agents(
        lambda agent: None if agent in hidden else AgentPortrayalStyle(color="red")
    )
    data = renderer.backend_renderer.collect_agent_data(
        model.grid, renderer.agent_portrayal
    )
    visible = sorted(agent.cell.coordinate for agent in model.agents - hidden)
    assert sorted(map(tuple, data["loc"].tolist())) == visible
    renderer.render()

    # Hiding every agent draws the space without agents
    renderer = SpaceRenderer(model, backend=backend).setup_agents(lambda agent: None)
    renderer.render()


def _numeric_agent_renderer(backend, colors=(0, 1, 2), **kwargs):
    """Return a rendered SpaceRenderer with one agent per number in colors."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)
    for color, cell in zip(colors, model.grid.all_cells):
        agent = CellAgent(model)
        agent.cell = cell
        agent.value = float(color)
    renderer = SpaceRenderer(model, backend=backend).setup_agents(
        lambda agent: AgentPortrayalStyle(color=agent.value), cmap="viridis", **kwargs
    )
    renderer.render()
    return renderer


@pytest.mark.parametrize("vmax, expected", [(None, (1, 100)), (1000, (1, 1000))])
def test_norm_object_follows_the_agents_in_every_frame(vmax, expected):
    """Limits left open in a norm come from the current agents, given ones are kept."""
    renderer = _numeric_agent_renderer("matplotlib", (1, 1, 1), norm=LogNorm(vmax=vmax))
    for agent, value in zip(renderer.space.agents, (1, 10, 100)):
        agent.value = value
    renderer.render()

    collection = renderer.canvas.collections[-1]
    assert (collection.norm.vmin, collection.norm.vmax) == expected
    assert len(np.unique(collection.get_facecolors(), axis=0)) == 3


def _altair_fill_domain(spec):
    """Return the domain of the first fill scale in a Vega-Lite spec."""
    if isinstance(spec, dict):
        fill = spec.get("fill")
        if isinstance(fill, dict) and isinstance(fill.get("scale"), dict):
            return fill["scale"]["domain"]
        children = spec.values()
    elif isinstance(spec, list):
        children = spec
    else:
        return None
    for child in children:
        domain = _altair_fill_domain(child)
        if domain is not None:
            return domain
    return None


@pytest.mark.parametrize(
    ("colors", "bounds", "expected"),
    [
        pytest.param((0, 1, 2), {"vmin": 5}, (5, 6), id="vmin-above-data"),
        pytest.param((0, 1, 2), {"vmax": -1}, (-2, -1), id="vmax-below-data"),
        pytest.param((0, 1, 2), {"vmin": 1}, (1, 2), id="vmin-inside-data"),
        pytest.param((0, 1, 2), {"vmax": 1}, (0, 1), id="vmax-inside-data"),
        pytest.param((0, 1, np.inf), {"vmin": 0.5}, (0.5, 1), id="infinite-vmin"),
        pytest.param((0, 1, np.inf), {}, (0, 1), id="infinite-no-bounds"),
        pytest.param((0, 1, np.nan), {"vmin": 5}, (5, 6), id="nan-vmin-above-data"),
        pytest.param((-2, 0, 1), {}, (-2, 1), id="negative"),
    ],
)
def test_agent_color_range_matches_across_backends(colors, bounds, expected):
    """Both backends use the finite colors and never reverse the range (#4532)."""
    renderer = _numeric_agent_renderer("matplotlib", colors, **bounds)
    try:
        (collection,) = (
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        )
        assert (collection.norm.vmin, collection.norm.vmax) == expected
        renderer.canvas.get_figure().savefig(io.BytesIO(), format="png")
    finally:
        plt.close(renderer.canvas.get_figure())

    domain = _altair_fill_domain(
        _numeric_agent_renderer("altair", colors, **bounds).canvas.to_dict()
    )
    assert domain == list(expected)


@pytest.mark.parametrize("all_outlined", [False, True])
@pytest.mark.parametrize(
    ("invalid", "finite_colors", "domain"),
    [
        (np.nan, (0.1, 0.9), [0.1, 0.9]),
        (np.inf, (0.1, 0.9), [0.1, 0.9]),
        (np.nan, (np.nan, np.nan), [0.0, 1.0]),
    ],
)
def test_altair_nonfinite_agent_color_preserves_explicit_outline(
    invalid, finite_colors, domain, all_outlined
):
    """A missing numeric fill must not hide a separately specified outline."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 1), random=model.random)
    for i, color in enumerate((finite_colors[0], invalid, finite_colors[1], invalid)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        agent.color = color

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(
            color=agent.color,
            edgecolors="black"
            if all_outlined or agent.cell.coordinate[0] == 1
            else None,
        ),
        cmap="viridis",
    )
    chart = renderer.draw_agents()
    data = chart.data.sort_values("x")
    spec = chart.to_dict()
    fill = spec["encoding"]["fill"]
    stroke = spec["encoding"]["stroke"]

    # Preserve original colors while using finite rendering placeholders
    # only for nonfinite colors with explicit outlines.
    np.testing.assert_array_equal(
        data["original_color"], [finite_colors[0], invalid, finite_colors[1], invalid]
    )

    assert fill["field"] == "numeric_color"
    assert fill["scale"]["domain"] == domain
    assert fill["condition"]["test"] == "isString(datum.viz_fill_color)"
    assert fill["condition"]["value"] == {"expr": "datum.viz_fill_color"}

    assert "invalid" not in spec["mark"]
    assert "transform" not in spec

    assert data["numeric_color"].iloc[1] == domain[0]
    assert data["viz_fill_color"].iloc[1] == "none"
    assert data["viz_stroke_color"].iloc[1] == "#000000"

    if all_outlined:
        assert stroke["field"] == "viz_stroke_color"
        assert data["numeric_color"].iloc[3] == domain[0]
        assert data["viz_fill_color"].iloc[3] == "none"
        assert data["viz_stroke_color"].iloc[3] == "#000000"
    else:
        assert stroke["field"] == "numeric_color"
        assert stroke["condition"]["value"] == {"expr": "datum.viz_stroke_color"}
        assert not np.isfinite(data["numeric_color"].iloc[3])
        assert pd.isna(data["viz_stroke_color"].iloc[3])


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({}, (1, 10)),
        ({"vmax": 5}, (1, 5)),
        ({"vmin": 50}, (50, 51)),
        ({"vmax": 1}, (0.5, 1)),
    ],
)
@pytest.mark.parametrize("how", ["name", "object", "object next to the limits"])
def test_matplotlib_log_norm_skips_agent_colors_it_cannot_show(how, bounds, expected):
    """A color of 0 doesn't become the lower limit of a log norm."""
    if how == "object":
        kwargs = {"norm": LogNorm(**bounds)}
    else:
        kwargs = {"norm": "log" if how == "name" else LogNorm(), **bounds}
    renderer = _numeric_agent_renderer("matplotlib", (0, 1, 10), **kwargs)
    try:
        (collection,) = (
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        )
        assert (collection.norm.vmin, collection.norm.vmax) == expected
    finally:
        plt.close(renderer.canvas.get_figure())


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_setup_agents_rejects_vmin_greater_than_vmax(backend):
    """Both bounds in the wrong order raise when setup_agents is called (#4532)."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)
    with pytest.raises(
        ValueError,
        match=re.escape("vmin (1) must be less than or equal to vmax (0)"),
    ):
        SpaceRenderer(model, backend=backend).setup_agents(
            lambda agent: AgentPortrayalStyle(color=1.0), vmin=1, vmax=0
        )


def test_matplotlib_log_norm_preserves_masked_color_transparency():
    """Masked numeric agent colors remain transparent with log normalization."""
    renderer = _numeric_agent_renderer("matplotlib", (0, 1, 10), norm="log")
    fig, ax = plt.subplots()

    try:
        reference = ax.scatter(
            [0, 0, 0],
            [0, 1, 2],
            c=[0, 1, 10],
            cmap="viridis",
            norm="log",
            alpha=1.0,
        )
        fig.canvas.draw()

        (collection,) = (
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        )

        np.testing.assert_allclose(
            collection.get_facecolors(),
            reference.get_facecolors(),
        )
    finally:
        plt.close(fig)
        plt.close(renderer.canvas.get_figure())


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_partial_edgecolors_preserve_default_outline(numeric, alpha):
    """Highlighting one agent must not change another agent's default outline."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)

    for i in range(3):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        agent.color = [0.2, 0.5, 0.8][i] if numeric else "green"

    def draw(highlight):
        renderer = SpaceRenderer(model, backend="matplotlib")

        def portrayal(agent):
            i = agent.cell.coordinate[0]
            edge = None
            if highlight and i == 1:
                edge = "black"
            elif highlight and i == 2:
                edge = "none"

            return AgentPortrayalStyle(
                color=agent.color,
                edgecolors=edge,
                alpha=alpha,
                linewidths=3,
            )

        renderer.setup_agents(portrayal)
        renderer.render()

        try:
            return {
                int(pos[0]): (face.copy(), edge.copy())
                for collection in renderer.canvas.collections
                if isinstance(collection, PathCollection)
                for pos, face, edge in zip(
                    collection.get_offsets(),
                    collection.get_facecolors(),
                    collection.get_edgecolors(),
                    strict=True,
                )
            }
        finally:
            plt.close(renderer.canvas.figure)

    baseline = draw(False)
    highlighted = draw(True)

    np.testing.assert_allclose(highlighted[0][1], baseline[0][1])
    np.testing.assert_allclose(highlighted[1][1], to_rgba("black", alpha))
    assert highlighted[2][1][3] == 0.0

    for i in range(3):
        np.testing.assert_allclose(highlighted[i][0], baseline[i][0])


@pytest.mark.parametrize("colormap", ["viridis", "tab10"])
def test_altair_equal_explicit_property_layer_bounds(colormap):
    """Equal bounds map every value to the lowest color."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    layer = model.grid.create_property_layer("resource")
    layer[:] = [[4, 5], [6, 7]]

    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_property_layer(
        PropertyLayerStyle(colormap=colormap, vmin=5, vmax=5, colorbar=False)
    )

    chart = renderer.draw_property_layer()
    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]

    expected = to_hex(colormaps[colormap](0.0), keep_alpha=True)
    assert set(scale["range"]) == {expected}


def test_altair_equal_explicit_single_color_bounds():
    """Equal bounds keep a single-color property layer transparent."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)
    layer = model.grid.create_property_layer("resource")
    layer[:] = [[4, 5], [6, 7]]

    renderer = SpaceRenderer(model, backend="altair")
    renderer.setup_property_layer(
        PropertyLayerStyle(color="red", vmin=5, vmax=5, colorbar=False)
    )

    chart = renderer.draw_property_layer()
    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]

    assert set(scale["range"]) == {"rgba(255,0,0,0)"}


@pytest.mark.parametrize("cmap", ["viridis", "tab10"])
def test_altair_equal_explicit_agent_color_bounds(cmap):
    """Equal color bounds map every agent to the lowest color."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((2, 2), random=model.random)

    for value, cell in zip((4, 5, 6, 7), model.grid.all_cells):
        agent = CellAgent(model)
        agent.cell = cell
        agent.value = value

    renderer = SpaceRenderer(model, backend="altair").setup_agents(
        lambda agent: AgentPortrayalStyle(color=agent.value),
        cmap=cmap,
        vmin=5,
        vmax=5,
    )

    scale = renderer.draw_agents().to_dict()["encoding"]["fill"]["scale"]
    expected = to_hex(colormaps[cmap](0.0), keep_alpha=True)
    assert set(scale["range"]) == {expected}


@pytest.mark.parametrize(("dtype", "value"), [(np.uint8, 255), (np.int8, 127)])
def test_altair_uniform_integer_layer_domain(dtype, value):
    """Extending a uniform layer's color domain must not overflow."""
    space = OrthogonalMooreGrid((2, 2), random=random.Random(42))
    space.create_property_layer("resource", default_value=value, dtype=dtype)

    chart = AltairBackend(space_drawer=MagicMock()).draw_property_layer(
        space,
        space.property_layers,
        lambda _: PropertyLayerStyle(colormap="viridis"),
    )

    scale = chart.to_dict()["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == [value, value + 1]


@pytest.mark.parametrize("grid_cls", [OrthogonalMooreGrid, HexGrid])
@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
@pytest.mark.parametrize("color", ["#ff000080", "none", "red"])
def test_property_layer_preserves_color_alpha(grid_cls, backend_cls, color):
    """Property layers preserve transparency embedded in their color."""
    space = grid_cls((2, 2), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = [[0, 5], [10, 20]]

    drawer = HexSpaceDrawer(space) if grid_cls is HexGrid else MagicMock()
    backend = backend_cls(space_drawer=drawer)
    backend.initialize_canvas()

    style = PropertyLayerStyle(
        color=color,
        alpha=0.8,
        vmin=0,
        vmax=10,
        colorbar=True,
    )

    expected_alpha = to_rgba(color)[3] * style.alpha

    try:
        result = backend.draw_property_layer(
            space, space.property_layers, lambda _: style
        )

        if backend_cls is MatplotlibBackend:
            if grid_cls is HexGrid:
                actual = backend.ax.collections[-1].get_facecolors()[:, 3]
            else:
                actual = backend.ax.images[-1].get_array()[..., 3].T.ravel()

            np.testing.assert_allclose(
                actual, np.array([0, 0.5, 1, 1]) * expected_alpha
            )

            colorbar = result[1]
            assert colorbar.cmap(1.0)[3] == pytest.approx(expected_alpha)
        else:
            scale = result.to_dict()["layer"][0]["encoding"]["color"]["scale"]
            max_color = scale["range"][-1]
            actual_alpha = float(max_color.rsplit(",", 1)[-1].rstrip(")"))
            assert actual_alpha == pytest.approx(expected_alpha)
    finally:
        if backend_cls is MatplotlibBackend:
            plt.close(backend.ax.figure)


@pytest.mark.parametrize("backend_cls", [MatplotlibBackend, AltairBackend])
@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (2.25, None, [[2.25, 2], [2.25, 3]]),
        (None, 2.25, [[1, 2.25], [3, 2.25]]),
        (0, None, [[0, 2], [0, 3]]),
        (None, 0, [[1, 0], [3, 0]]),
    ],
)
def test_collect_agent_data_preserves_partial_coordinates(backend_cls, x, y, expected):
    """Resolve unspecified coordinates independently without mutating portrayals."""
    model = Model(rng=42)
    space = OrthogonalMooreGrid((5, 5), random=model.random)

    CellAgent(model).cell = space[(1, 2)]
    CellAgent(model).cell = space[(3, 3)]

    portrayal = AgentPortrayalStyle(x=x, y=y)
    backend = backend_cls(space_drawer=MagicMock())

    data = backend.collect_agent_data(space, lambda _: portrayal)

    np.testing.assert_array_equal(data["loc"], expected)
    assert (portrayal.x, portrayal.y) == (x, y)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("edgecolor", ["black", (0.2, 0.3, 0.4), "face", "none"])
def test_shared_edgecolor_respects_agent_alpha(numeric, edgecolor):
    """Shared outline colors respect individual agent opacity."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 3), random=model.random)

    alphas = [0.25, 0.75, 0.5]

    for i in range(3):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]

    def portrayal(agent):
        i = agent.cell.coordinate[0]
        return AgentPortrayalStyle(
            color=float(i) if numeric else "red",
            alpha=alphas[i],
            zorder=1 if i < 2 else 2,
        )

    renderer = SpaceRenderer(model, backend="matplotlib")
    renderer.setup_agents(portrayal, edgecolors=edgecolor)
    renderer.render()

    try:
        for collection in renderer.canvas.collections:
            if not isinstance(collection, PathCollection):
                continue

            edges = collection.get_edgecolors()
            faces = collection.get_facecolors()

            if edgecolor == "none":
                assert edges.size == 0
                continue

            if edgecolor == "face":
                np.testing.assert_allclose(edges, faces)
                continue

            for position, edge in zip(collection.get_offsets(), edges, strict=True):
                i = int(position[0])
                np.testing.assert_allclose(edge, to_rgba(edgecolor, alpha=alphas[i]))
    finally:
        plt.close(renderer.canvas.figure)


@pytest.mark.parametrize("grid_cls", [OrthogonalMooreGrid, HexGrid])
@pytest.mark.parametrize("color", ["red", "#3366cc80"])
def test_single_color_property_layer_colorbar_matches_cells(grid_cls, color):
    """The legend keeps the same RGB as the cells at intermediate values."""
    space = grid_cls((2, 2), random=random.Random(42))
    space.create_property_layer("test", default_value=0.0)
    space.property_layers["test"][:] = [[0, 0.5], [0.5, 1]]
    drawer = HexSpaceDrawer(space) if grid_cls is HexGrid else MagicMock()
    backend = MatplotlibBackend(space_drawer=drawer)
    backend.initialize_canvas()
    try:
        _, colorbar = backend.draw_property_layer(
            space,
            space.property_layers,
            lambda _: PropertyLayerStyle(
                color=color, alpha=0.8, vmin=0, vmax=1, colorbar=True
            ),
        )
        if grid_cls is HexGrid:
            cell = backend.ax.collections[-1].get_facecolors()[1]
        else:
            cell = backend.ax.images[-1].get_array()[0, 1]
        legend = colorbar.cmap(colorbar.norm(0.5))
        np.testing.assert_allclose(legend[:3], cell[:3])
        assert legend[3] == pytest.approx(cell[3], abs=1 / 255)
    finally:
        plt.close(backend.ax.figure)


@pytest.mark.parametrize("as_array", [False, True])
def test_matplotlib_identical_vertex_markers_share_path(as_array):
    """Independently created markers with equal vertices share one path."""
    vertices = [(0, -1), (1, 0), (0, 1), (0.25, 0), (0, -1)]
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 2), random=model.random)

    for i in range(3):
        CellAgent(model).cell = model.grid[i, 0]

    def portrayal(_):
        marker = np.array(vertices) if as_array else list(vertices)
        return AgentPortrayalStyle(marker=marker)

    renderer = SpaceRenderer(model, backend="matplotlib").setup_agents(portrayal)

    try:
        renderer.render()
        collections = [
            c for c in renderer.canvas.collections if isinstance(c, PathCollection)
        ]
        assert len(collections) == 1
        assert len(collections[0].get_offsets()) == 3
        assert len(collections[0].get_paths()) == 1
    finally:
        plt.close(renderer.canvas.figure)


@pytest.mark.parametrize("image_color", ["tab:blue", 100])
@pytest.mark.parametrize(
    ("scatter_kwargs", "limits"),
    [
        ({}, (1, 3)),
        ({"vmin": 0, "vmax": 4}, (0, 4)),
    ],
)
def test_matplotlib_image_markers_preserve_numeric_color_normalization(
    tmp_path, image_color, scatter_kwargs, limits
):
    """Image markers must not change the numeric scatter color scale."""
    image_path = tmp_path / "marker.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(image_path)

    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 2), random=model.random)
    portrayals = {}

    for i, color in enumerate((1, 3, image_color)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        portrayals[agent] = AgentPortrayalStyle(
            color=color,
            marker=str(image_path) if i == 2 else "o",
            zorder=i + 1,
        )

    backend = MatplotlibBackend(space_drawer=MagicMock())
    backend.initialize_canvas()
    backend.ax.set_xlim(-0.5, 2.5)
    backend.ax.set_ylim(-0.5, 1.5)
    canvas = FigureCanvasAgg(backend.fig)

    try:
        data = backend.collect_agent_data(model.grid, portrayals.get)
        backend.draw_agents(data, cmap="viridis", **scatter_kwargs)
        canvas.draw()

        assert len(backend.ax.artists) == 1
        assert tuple(backend.ax.artists[0].xy) == (2, 0)
        assert len(backend.ax.collections) == 2

        for collection in backend.ax.collections:
            assert (collection.norm.vmin, collection.norm.vmax) == limits

        values = (np.array([1, 3]) - limits[0]) / (limits[1] - limits[0])
        expected = colormaps["viridis"](values)
        actual = [c.get_facecolors()[0] for c in backend.ax.collections]
        np.testing.assert_allclose(actual, expected)
    finally:
        plt.close(backend.fig)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_mixed_numeric_and_literal_agent_colors(backend):
    """A fixed highlight must preserve the numeric agents' shared color scale."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((3, 2), random=model.random)
    for i, color in enumerate((1.0, "red", 3.0)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        agent.color = color

    renderer = SpaceRenderer(model, backend=backend).setup_agents(
        lambda agent: AgentPortrayalStyle(color=agent.color, alpha=0.5),
        cmap="viridis",
    )
    renderer.render()

    if backend == "matplotlib":
        fig = renderer.canvas.get_figure()
        try:
            fig.savefig(io.BytesIO(), format="png")
            colors = {
                int(pos[0]): rgba
                for collection in renderer.canvas.collections
                if isinstance(collection, PathCollection)
                for pos, rgba in zip(
                    collection.get_offsets(), collection.get_facecolors(), strict=True
                )
            }
            np.testing.assert_allclose(colors[0], colormaps["viridis"](0.0, alpha=0.5))
            np.testing.assert_allclose(colors[1], to_rgba("red", alpha=0.5))
            np.testing.assert_allclose(colors[2], colormaps["viridis"](1.0, alpha=0.5))
        finally:
            plt.close(fig)
    else:
        chart = renderer.agent_mesh
        rows = chart.data.sort_values("x")
        assert rows["numeric_color"].iloc[0] == 1.0
        assert rows["numeric_color"].iloc[1] == 1.0
        assert rows["original_color"].iloc[1] == "#ff0000"
        assert rows["numeric_color"].iloc[2] == 3.0
        assert rows["viz_fill_color"].iloc[1] == "#ff0000"
        spec = chart.to_dict()
        assert spec["encoding"]["fill"]["scale"]["domain"] == [1.0, 3.0]
        assert (
            spec["encoding"]["fill"]["condition"]["value"]["expr"]
            == "datum.viz_fill_color"
        )
        assert (
            spec["encoding"]["stroke"]["condition"]["value"]["expr"]
            == "datum.viz_stroke_color"
        )


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_mixed_numeric_and_literal_agent_colors_with_colorbar(backend):
    """Only numeric agent colors should contribute to the colorbar."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((5, 2), random=model.random)

    for i, color in enumerate((10.0, "red", 30.0, 50.0)):
        agent = CellAgent(model)
        agent.cell = model.grid[i, 0]
        agent.color = color

    renderer = SpaceRenderer(model, backend=backend).setup_agents(
        lambda agent: AgentPortrayalStyle(color=agent.color),
        cmap="viridis",
        colorbar=True,
        colorbar_label="Agent value",
    )
    renderer.render()

    if backend == "matplotlib":
        fig = renderer.canvas.get_figure()
        try:
            colorbars = renderer.backend_renderer._active_colorbars
            assert len(colorbars) == 1

            colorbar = colorbars[0]
            assert colorbar.ax.get_ylabel() == "Agent value"
            assert colorbar.mappable.norm.vmin == 10.0
            assert colorbar.mappable.norm.vmax == 50.0
        finally:
            plt.close(fig)
    else:
        chart = renderer.agent_mesh
        colorbar_layer, agent_layer = chart.layer

        assert sorted(colorbar_layer.data["numeric_color"]) == [10.0, 30.0, 50.0]
        assert len(agent_layer.data) == 4
        assert "#ff0000" in agent_layer.data["viz_fill_color"].values

        spec = chart.to_dict()
        fill = spec["layer"][0]["encoding"]["fill"]

        assert fill["field"] == "numeric_color"
        assert fill["scale"]["domain"] == [10.0, 50.0]
        assert fill["legend"]["title"] == "Agent value"


def test_altair_canvas_redraws_configured_structure():
    """An Altair canvas honors new grid styling without another render call."""
    model = Model(rng=42)
    model.grid = OrthogonalMooreGrid((4, 4), random=model.random)
    renderer = SpaceRenderer(model, backend="altair")

    assert renderer.canvas.to_dict()["mark"]["type"] == "point"

    for width in (2, 3):
        renderer.setup_structure(linewidth=width)
        mark = renderer.canvas.to_dict()["mark"]
        assert mark["type"] == "rule"
        assert mark["strokeWidth"] == pytest.approx(width * 100 / 72)
