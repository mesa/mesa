"""Mesa visualization space drawers.

This module provides the core logic for drawing spaces in Mesa, supporting
orthogonal grids, hexagonal grids, networks, continuous spaces, and Voronoi grids.
It includes implementations for both Matplotlib and Altair backends.
"""

import functools
import inspect
import warnings
from itertools import pairwise

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import LineCollection
from matplotlib.spines import Spine
from matplotlib.ticker import MaxNLocator

import mesa
from mesa.discrete_space import (
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
    VoronoiGrid,
)
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.utils import INT_TYPES
from mesa.visualization.utils import (
    _POINTS_TO_PIXELS,
    convert_to_vega_color,
    convert_to_vega_value,
)

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network


def _with_vega_colors(mark_kwargs: dict) -> dict:
    """Convert the Matplotlib colors among Altair mark options to colors Vega knows.

    Vega doesn't know Matplotlib's names such as "tab:red" or "C3", nor tuples,
    so they are converted as for agents.
    """
    return {
        key: convert_to_vega_color(value)
        if key in ("color", "fill", "stroke")
        else value
        for key, value in mark_kwargs.items()
    }


# Matplotlib's names for its dash patterns
_DASH_PATTERNS = {
    "--": "dashed",
    "dashed": "dashed",
    ":": "dotted",
    "dotted": "dotted",
    "-.": "dashdot",
    "dashdot": "dashdot",
}


def _to_stroke_dash(linestyle, linewidth: float) -> list[float]:
    """Convert a Matplotlib line style to a Vega dash pattern in pixels.

    Args:
        linestyle: A style name such as "--" or "dashed", or a tuple of an offset
            and a sequence of dash and gap lengths. The offset is ignored.
        linewidth: The line width in points. Matplotlib scales the pattern by it.

    Returns:
        The lengths of the dashes and gaps in pixels, empty for a solid line.

    Raises:
        ValueError: If the line style isn't known.
    """
    if isinstance(linestyle, str):
        if linestyle in ("-", "solid"):
            return []
        if linestyle not in _DASH_PATTERNS:
            raise ValueError(
                f"Unknown linestyle {linestyle!r}. Use 'solid', 'dashed', 'dotted', "
                "'dashdot' or a tuple such as (0, (6, 2))."
            )
        pattern = rcParams[f"lines.{_DASH_PATTERNS[linestyle]}_pattern"]
    else:
        _, pattern = linestyle
    scale = linewidth if rcParams["lines.scale_dashes"] else 1
    return [length * scale * _POINTS_TO_PIXELS for length in pattern or ()]


def _pop_line_mark_kwargs(kwargs: dict, color, alpha: float = 1) -> dict:
    """Take the options for grid lines out of kwargs, as Altair mark options.

    ``color``, ``linestyle``, ``linewidth`` and ``alpha`` mean the same as in
    Matplotlib, including short names such as ``lw``. Vega's own ``strokeDash``,
    ``strokeWidth`` and ``opacity`` are used as they are. If both a shared name and
    the Vega name for the same property are given, the Vega name wins, with a
    warning.

    Args:
        kwargs: The options given to the drawer. The line options are removed.
        color: The default color.
        alpha: The default opacity.

    Returns:
        The options for an Altair line or rule mark.
    """
    line_options = {
        key: kwargs.pop(key)
        for key in list(kwargs)
        if key != "transform" and hasattr(LineCollection, f"set_{key}")
    }
    if "colors" in line_options:
        line_options.setdefault("color", line_options.pop("colors"))
    line_options = normalize_kwargs(line_options, LineCollection)

    duplicates = [
        f"{name} and {vega_name}"
        for name, vega_name in _VEGA_NAMES.items()
        if name in line_options and vega_name in kwargs
    ]
    if duplicates:
        warnings.warn(
            f"Both {'; '.join(duplicates)} were given. They set the same property, "
            "so the Vega name is used.",
            UserWarning,
            stacklevel=3,
        )

    color = line_options.pop("color", color)
    alpha = line_options.pop("alpha", alpha)
    linewidth = line_options.pop("linewidth", 1)
    linestyle = line_options.pop("linestyle", ":")

    unused = sorted(line_options)
    unused += [key for key in ("figsize", "dpi") if kwargs.pop(key, None) is not None]
    if unused:
        warnings.warn(
            f"The following arguments are unused with the Altair backend: "
            f"{', '.join(unused)}. They only apply with the Matplotlib backend.",
            UserWarning,
            stacklevel=3,
        )

    mark_kwargs = {
        "color": convert_to_vega_color(color),
        "strokeWidth": kwargs.pop("strokeWidth", linewidth * _POINTS_TO_PIXELS),
        "opacity": kwargs.pop("opacity", 1 if alpha is None else alpha),
    }
    stroke_dash = kwargs.pop("strokeDash", None)
    if stroke_dash is None:
        stroke_dash = _to_stroke_dash(linestyle, linewidth)
    mark_kwargs["strokeDash"] = stroke_dash
    return mark_kwargs


# Mesa's old Altair names for the grid line options of the orthogonal grid
_OLD_GRID_NAMES = ("grid_color", "grid_dash", "grid_width", "grid_opacity")

# Shared names and the Vega names for the same line property
_VEGA_NAMES = {
    "linestyle": "strokeDash",
    "linewidth": "strokeWidth",
    "alpha": "opacity",
}


def _altair_only_names(artist_cls: type) -> frozenset[str]:
    """Return the names that Altair understands and a Matplotlib artist doesn't.

    These are Vega's mark and chart options, the chart size and Mesa's old Altair
    grid names, without the names accepted by ``artist_cls``.
    """
    names = {"chart_width", "chart_height", *_OLD_GRID_NAMES}
    for spec in (alt.MarkDef, alt.TopLevelUnitSpec):
        names.update(spec.resolve_references()["properties"])
    return frozenset(
        name
        for name in names
        if name != "transform" and not hasattr(artist_cls, f"set_{name}")
    )


_ALTAIR_ONLY_NAMES = _altair_only_names(LineCollection)
_ALTAIR_ONLY_SPINE_NAMES = _altair_only_names(Spine)


def _drop_altair_only_kwargs(
    kwargs: dict, *, altair_only: frozenset[str] = _ALTAIR_ONLY_NAMES
) -> None:
    """Remove the options only Altair understands from kwargs, with a warning.

    This lets the same arguments be used with both backends, so switching
    backends never fails.

    Args:
        kwargs: The options given to a Matplotlib drawer.
        altair_only: Names unsupported by the target Matplotlib artist.
    """
    unused = sorted(key for key in kwargs if key in altair_only)
    for key in unused:
        del kwargs[key]
    if unused:
        warnings.warn(
            f"The following arguments are unused with the Matplotlib backend: "
            f"{', '.join(unused)}. They only apply with the Altair backend.",
            UserWarning,
            stacklevel=3,
        )


def _drop_matplotlib_only_kwargs(kwargs: dict, artist_cls: type | None = None) -> None:
    """Remove the options only Matplotlib understands from kwargs, with a warning.

    This is the Altair-backend counterpart of ``_drop_altair_only_kwargs``,
    for options that are passed on to ``chart.properties()``. These are the
    figure options and, when ``artist_cls`` is given, the names accepted by
    that artist without those that are also properties of an Altair chart.
    Grid drawers already drop the figure options in
    ``_pop_line_mark_kwargs``.

    Args:
        kwargs: The options given to an Altair drawer.
        artist_cls: The Matplotlib artist that the options style (for
            example ``Spine`` for the continuous space border), or None to
            drop only the figure options.
    """
    chart_properties = (
        alt.TopLevelUnitSpec.resolve_references()["properties"] if artist_cls else ()
    )
    unused = sorted(
        key
        for key in kwargs
        if key in ("figsize", "dpi")
        or (
            artist_cls is not None
            and hasattr(artist_cls, f"set_{key}")
            and key not in chart_properties
        )
    )
    for key in unused:
        del kwargs[key]
    if unused:
        warnings.warn(
            f"The following arguments are unused with the Altair backend: "
            f"{', '.join(unused)}. They only apply with the Matplotlib backend.",
            UserWarning,
            stacklevel=3,
        )


# Shared names for network styling, in Matplotlib's units, and the networkx
# argument each one sets.
_NETWORK_NODE_NAMES = {"color": "node_color", "size": "node_size", "alpha": "alpha"}
_NETWORK_EDGE_NAMES = {
    "color": "edge_color",
    "linewidth": "width",
    "linestyle": "style",
    "alpha": "alpha",
}


@functools.cache
def _drawing_args(func) -> frozenset[str]:
    """Return the arguments a networkx drawing function takes, besides the graph."""
    return frozenset(inspect.signature(func).parameters) - {"G", "pos", "ax"}


def _networkx_args() -> tuple[frozenset[str], frozenset[str]]:
    """Return the node and edge arguments that networkx's drawing functions take.

    networkx is imported here, not at module level, so that the visualization
    can be imported without it (#5079).
    """
    import networkx as nx  # noqa: PLC0415

    return (
        _drawing_args(nx.draw_networkx_nodes),
        _drawing_args(nx.draw_networkx_edges),
    )


_VEGA_MARK_NAMES = frozenset(alt.MarkDef.resolve_references()["properties"])


def _warn_unused(names, backend: str, other: str, stacklevel: int) -> None:
    """Warn that the given names only apply with the other backend."""
    if names:
        warnings.warn(
            f"The following arguments are unused with the {backend} backend: "
            f"{', '.join(sorted(names))}. They only apply with the {other} backend.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )


def _to_networkx_kwargs(
    kwargs: dict, shared_names: dict[str, str], networkx_args: frozenset[str]
) -> dict:
    """Turn the node or edge options of a network into networkx arguments.

    Shared names are renamed to the networkx argument for the same property. If
    both are given, the networkx name wins, with a warning. Names that only
    Altair understands are dropped with a warning.
    """
    kwargs = dict(kwargs)
    duplicates = []
    for name, networkx_name in shared_names.items():
        if name == networkx_name or name not in kwargs:
            continue
        value = kwargs.pop(name)
        if networkx_name in kwargs:
            duplicates.append(f"{name} and {networkx_name}")
        else:
            kwargs[networkx_name] = value
    if duplicates:
        warnings.warn(
            f"Both {'; '.join(duplicates)} were given. They set the same property, "
            "so the Matplotlib name is used.",
            UserWarning,
            stacklevel=3,
        )
    altair_only = [
        key
        for key in kwargs
        if key in _VEGA_MARK_NAMES and key not in networkx_args and key != "zorder"
    ]
    for key in altair_only:
        del kwargs[key]
    _warn_unused(altair_only, "Matplotlib", "Altair", stacklevel=3)
    return kwargs


def _drop_networkx_only_kwargs(
    kwargs: dict, networkx_args: frozenset[str], shared_names: dict[str, str]
) -> None:
    """Remove the networkx-only names from a network's Altair mark options."""
    unused = [
        key
        for key in kwargs
        if key == "zorder"
        or (
            key in networkx_args
            and key not in _VEGA_MARK_NAMES
            and key not in shared_names
        )
    ]
    for key in unused:
        del kwargs[key]
    _warn_unused(unused, "Altair", "Matplotlib", stacklevel=4)


def _pop_vega_duplicates(kwargs: dict, pairs: dict[str, str]) -> None:
    """Drop a shared name when the Vega name for the same property is also given."""
    both = [
        (name, vega_name)
        for name, vega_name in pairs.items()
        if name in kwargs and vega_name in kwargs
    ]
    for name, _ in both:
        del kwargs[name]
    if both:
        duplicates = [f"{name} and {vega_name}" for name, vega_name in both]
        warnings.warn(
            f"Both {'; '.join(duplicates)} were given. They set the same property, "
            "so the Vega name is used.",
            UserWarning,
            stacklevel=4,
        )


def _network_node_marks(kwargs: dict) -> dict:
    """Turn a network's node options into options for an Altair point mark.

    ``size`` is an area in points squared, as in Matplotlib and for agents.
    """
    kwargs = dict(kwargs)
    _drop_networkx_only_kwargs(kwargs, _networkx_args()[0], _NETWORK_NODE_NAMES)
    _pop_vega_duplicates(kwargs, {"alpha": "opacity"})
    if "alpha" in kwargs:
        kwargs["opacity"] = kwargs.pop("alpha")
    if "size" in kwargs:
        kwargs["size"] = kwargs["size"] * _POINTS_TO_PIXELS**2
    return _with_vega_colors(kwargs)


def _network_edge_marks(kwargs: dict) -> dict:
    """Turn a network's edge options into options for an Altair rule mark.

    ``linewidth`` is in points and ``linestyle`` takes Matplotlib's styles.
    """
    kwargs = dict(kwargs)
    _drop_networkx_only_kwargs(kwargs, _networkx_args()[1], _NETWORK_EDGE_NAMES)
    _pop_vega_duplicates(kwargs, _VEGA_NAMES)
    linewidth = kwargs.pop("linewidth", None)
    linestyle = kwargs.pop("linestyle", None)
    if "alpha" in kwargs:
        kwargs["opacity"] = kwargs.pop("alpha")
    if linewidth is not None:
        kwargs["strokeWidth"] = linewidth * _POINTS_TO_PIXELS
    if linestyle is not None:
        kwargs["strokeDash"] = _to_stroke_dash(
            linestyle, 1 if linewidth is None else linewidth
        )
    return _with_vega_colors(kwargs)


class BaseSpaceDrawer:
    """Base class for all space drawers.

    Attributes:
        space: The Mesa grid or space instance to draw.
        viz_xmin: Minimum x-axis limit for visualization.
        viz_xmax: Maximum x-axis limit for visualization.
        viz_ymin: Minimum y-axis limit for visualization.
        viz_ymax: Maximum y-axis limit for visualization.
        s_default: Default marker size scaled to the dimensions of the space.
    """

    def __init__(self, space):
        """Initialize the base space drawer.

        Args:
            space: Grid/Space type to draw.
        """
        self.space = space
        self.viz_xmin = None
        self.viz_xmax = None
        self.viz_ymin = None
        self.viz_ymax = None

    # A unit has the same length in x and y when this is True.
    keeps_aspect = False

    # Whether the space is drawn with axes. Every Altair layer drawn on the space
    # follows this, because Vega-Lite can't combine a layer that hides its axes
    # with one that doesn't.
    has_axes = True

    def get_chart_size(self, max_width=450, max_height=350):
        """Get the size of an Altair chart that fits the space.

        Spaces that keep their aspect ratio get a chart with the same proportions
        as their limits, as the Matplotlib backend draws them. A network has no
        distances to keep, so it fills the given box.

        Args:
            max_width: Largest width of the chart in pixels.
            max_height: Largest height of the chart in pixels.

        Returns:
            A tuple of (width, height) in pixels.
        """
        if not self.keeps_aspect:
            return max_width, max_height
        x_range = self.viz_xmax - self.viz_xmin
        y_range = self.viz_ymax - self.viz_ymin
        if x_range <= 0 or y_range <= 0:
            return max_width, max_height
        scale = min(max_width / x_range, max_height / y_range)
        return round(x_range * scale), round(y_range * scale)

    def get_viz_limits(self):
        """Get visualization limits for the space.

        Returns:
            A tuple of (xmin, xmax, ymin, ymax) for visualization limits.
        """
        return (
            self.viz_xmin,
            self.viz_xmax,
            self.viz_ymin,
            self.viz_ymax,
        )

    @staticmethod
    def _apply_matplotlib_labels(ax, draw_space_kwargs: dict) -> None:
        if "title" in draw_space_kwargs:
            ax.set_title(draw_space_kwargs.pop("title"))
        if "xlabel" in draw_space_kwargs:
            ax.set_xlabel(draw_space_kwargs.pop("xlabel"))
        if "ylabel" in draw_space_kwargs:
            ax.set_ylabel(draw_space_kwargs.pop("ylabel"))

    @staticmethod
    def _pop_altair_labels(draw_chart_kwargs: dict) -> tuple[str, str]:
        return (
            draw_chart_kwargs.pop("xlabel", ""),
            draw_chart_kwargs.pop("ylabel", ""),
        )


class OrthogonalSpaceDrawer(BaseSpaceDrawer):
    """Drawer for orthogonal grid spaces (OrthogonalMooreGrid, OrthogonalVonNeumannGrid)."""

    keeps_aspect = True

    def __init__(self, space: OrthogonalGrid):
        """Initialize the orthogonal space drawer.

        Args:
            space: The orthogonal grid space to draw
        """
        super().__init__(space)
        self.s_default = (180 / max(self.space.width, self.space.height)) ** 2

        # Parameters for visualization limits
        self.viz_xmin = -0.5
        self.viz_xmax = self.space.width - 0.5
        self.viz_ymin = -0.5
        self.viz_ymax = self.space.height - 0.5

    def draw_matplotlib(self, ax=None, **draw_space_kwargs):
        """Draw the orthogonal grid using matplotlib.

        Args:
            ax: Matplotlib axes object to draw on
            **draw_space_kwargs: Additional keyword arguments for styling.
                * ``color``, ``linestyle``, ``linewidth`` and ``alpha`` style the
                  grid lines in both backends.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.
                * Other kwargs are passed to Matplotlib's LineCollection.
                  Names only Altair understands, such as ``strokeDash`` or
                  ``opacity``, are ignored with a warning.

        Examples:
                drawer.draw_matplotlib(figsize=(10, 10), color="blue", linewidth=2)

        Returns:
            The modified axes object
        """
        fig_kwargs = {
            "figsize": draw_space_kwargs.pop("figsize", (8, 8)),
            "dpi": draw_space_kwargs.pop("dpi", 100),
        }

        if ax is None:
            _, ax = plt.subplots(**fig_kwargs)

        self._apply_matplotlib_labels(ax, draw_space_kwargs)
        _drop_altair_only_kwargs(draw_space_kwargs)

        # gridline styling kwargs
        line_kwargs = {
            "colors": "gray",
            "linestyle": ":",
            "linewidth": 1,
            "alpha": 1,
        }
        line_kwargs.update(normalize_kwargs(draw_space_kwargs, LineCollection))

        ax.set_xlim(self.viz_xmin, self.viz_xmax)
        ax.set_ylim(self.viz_ymin, self.viz_ymax)
        ax.set_aspect("equal", adjustable="box")
        # Only one whole number fits next to a single row or column
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))

        # Draw the grid lines along the cell edges, one collection per direction
        ax.vlines(
            np.arange(-0.5, self.space.width, 1),
            self.viz_ymin,
            self.viz_ymax,
            **line_kwargs,
        )
        ax.hlines(
            np.arange(-0.5, self.space.height, 1),
            self.viz_xmin,
            self.viz_xmax,
            **line_kwargs,
        )

        return ax

    def draw_altair(self, chart_width=None, chart_height=None, **draw_chart_kwargs):
        """Draw the orthogonal grid using Altair.

        Args:
            chart_width: Width for the shown chart. Defaults to a width that
                keeps the cells in proportion.
            chart_height: Height for the shown chart. Defaults to a height that
                keeps the cells in proportion.
            **draw_chart_kwargs: Additional keyword arguments for styling the chart.
                * ``color``, ``linestyle``, ``linewidth`` (in points) and ``alpha``
                  style the grid lines in both backends.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.
                * Vega's ``strokeDash``, ``strokeWidth`` (in pixels) and ``opacity``
                  only work with Altair.
                * Other kwargs (e.g., title) apply to the chart.
                * ``grid_color``, ``grid_dash``, ``grid_width`` and ``grid_opacity``
                  are deprecated.

        Examples:
                drawer.draw_altair(color="blue", linewidth=2, title="Grid")

        Returns:
            Altair chart object
        """
        xlabel, ylabel = self._pop_altair_labels(draw_chart_kwargs)

        for old, name, replacement in (
            ("grid_color", "color", "color"),
            ("grid_dash", "strokeDash", "linestyle"),
            ("grid_width", "strokeWidth", "linewidth"),
            ("grid_opacity", "opacity", "alpha"),
        ):
            if old in draw_chart_kwargs:
                warnings.warn(
                    f"The argument '{old}' is deprecated. Use '{replacement}', which "
                    "works with both backends.",
                    FutureWarning,
                    stacklevel=2,
                )
                draw_chart_kwargs.setdefault(name, draw_chart_kwargs.pop(old))
        mark_kwargs = _pop_line_mark_kwargs(draw_chart_kwargs, color="gray")

        # for chart properties
        default_width, default_height = self.get_chart_size()
        chart_props = {
            "width": chart_width if chart_width is not None else default_width,
            "height": chart_height if chart_height is not None else default_height,
        }
        chart_props.update(draw_chart_kwargs)

        # Draw cell-edge grid lines as rules instead of Vega's axis grid,
        # which follows ticks rather than grid cell boundaries.
        grid_lines = [
            {
                "x": float(x),
                "x2": float(x),
                "y": float(self.viz_ymin),
                "y2": float(self.viz_ymax),
            }
            for x in np.arange(-0.5, self.space.width, 1)
        ] + [
            {
                "x": float(self.viz_xmin),
                "x2": float(self.viz_xmax),
                "y": float(y),
                "y2": float(y),
            }
            for y in np.arange(-0.5, self.space.height, 1)
        ]
        source = pd.DataFrame(grid_lines, columns=["x", "x2", "y", "y2"])

        chart = (
            alt.Chart(source)
            .mark_rule(**mark_kwargs)
            .encode(
                x=alt.X(
                    "x:Q",
                    title=xlabel,
                    scale=alt.Scale(domain=[self.viz_xmin, self.viz_xmax], nice=False),
                    axis=alt.Axis(grid=False, tickMinStep=1, format="d"),
                ),
                x2="x2:Q",
                y=alt.Y(
                    "y:Q",
                    title=ylabel,
                    scale=alt.Scale(domain=[self.viz_ymin, self.viz_ymax], nice=False),
                    axis=alt.Axis(grid=False, tickMinStep=1, format="d"),
                ),
                y2="y2:Q",
            )
            .properties(**chart_props)
        )
        return chart


class HexSpaceDrawer(BaseSpaceDrawer):
    """Drawer for hexagonal grid spaces."""

    keeps_aspect = True

    def __init__(self, space: HexGrid):
        """Initialize the hexagonal space drawer.

        Args:
            space: The hexagonal grid space to draw
        """
        super().__init__(space)
        self.s_default = (180 / max(self.space.width, self.space.height)) ** 2
        size = 1.0

        self.x_spacing = np.sqrt(3) * size
        self.y_spacing = 1.5 * size

        x_margin = 0.8 * size * np.sqrt(3) / 2
        y_margin = 0.5 * size

        self.hexagons = self._get_hexmesh(size)
        vertices = np.concatenate(self.hexagons)
        x_min, y_min = vertices.min(axis=0)
        x_max, y_max = vertices.max(axis=0)

        # Parameters for visualization limits, with equal margins on opposite sides
        self.viz_xmin = x_min - x_margin
        self.viz_xmax = x_max + x_margin
        self.viz_ymin = y_min - y_margin
        self.viz_ymax = y_max + y_margin

    def _get_hexmesh(self, size: float = 1.0) -> list[list[tuple[float, float]]]:
        """Generate hexagon vertices for the mesh. Returns list of list of vertex coordinates for each hexagon."""

        # Helper function for getting the vertices of a hexagon given the center and size
        def _get_hex_vertices(
            center_x: float, center_y: float, size: float = 1.0
        ) -> list[tuple[float, float]]:
            """Get vertices for a hexagon centered at (center_x, center_y)."""
            vertices = [
                (center_x, center_y + size),  # top
                (center_x + size * np.sqrt(3) / 2, center_y + size / 2),  # top right
                (center_x + size * np.sqrt(3) / 2, center_y - size / 2),  # bottom right
                (center_x, center_y - size),  # bottom
                (center_x - size * np.sqrt(3) / 2, center_y - size / 2),  # bottom left
                (center_x - size * np.sqrt(3) / 2, center_y + size / 2),  # top left
            ]
            return vertices

        hexagons = []
        for cell in self.space.all_cells:
            cx, cy = cell.position
            hexagons.append(_get_hex_vertices(cx, cy, size))

        return hexagons

    def _get_unique_edges(self):
        """Helper method to extract unique edges from all hexagons."""
        edges = set()
        # Generate edges for each hexagon
        for vertices in self.hexagons:
            # Edge logic, connecting each vertex to the next
            for v1, v2 in pairwise([*vertices, vertices[0]]):
                # Sort vertices to ensure consistent edge representation and avoid duplicates.
                edge = tuple(sorted([tuple(np.round(v1, 6)), tuple(np.round(v2, 6))]))
                edges.add(edge)
        return edges

    def draw_matplotlib(self, ax=None, **draw_space_kwargs):
        """Draw the hexagonal grid using matplotlib.

        Args:
            ax: Matplotlib axes object to draw on
            **draw_space_kwargs: Keyword arguments passed to Matplotlib's
                LineCollection, such as ``color``, ``linestyle``, ``linewidth`` and
                ``alpha``. Names only Altair understands, such as ``strokeDash`` or
                ``opacity``, are ignored with a warning.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.

        Examples:
                drawer.draw_matplotlib(figsize=(8, 8), color="red", alpha=0.5)

        Returns:
            The modified axes object
        """
        fig_kwargs = {
            "figsize": draw_space_kwargs.pop("figsize", (8, 8)),
            "dpi": draw_space_kwargs.pop("dpi", 100),
        }

        if ax is None:
            _, ax = plt.subplots(**fig_kwargs)

        self._apply_matplotlib_labels(ax, draw_space_kwargs)
        _drop_altair_only_kwargs(draw_space_kwargs)
        line_kwargs = {
            "color": "black",
            "linestyle": ":",
            "linewidth": 1,
            "alpha": 0.8,
        }
        line_kwargs.update(normalize_kwargs(draw_space_kwargs, LineCollection))

        ax.set_xlim(self.viz_xmin, self.viz_xmax)
        ax.set_ylim(self.viz_ymin, self.viz_ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

        edges = self._get_unique_edges()
        ax.add_collection(LineCollection(list(edges), **line_kwargs))
        return ax

    def draw_altair(self, chart_width=None, chart_height=None, **draw_chart_kwargs):
        """Draw the hexagonal grid using Altair.

        Args:
            chart_width: Width for the shown chart. Defaults to a width that
                keeps the cells in proportion.
            chart_height: Height for the shown chart. Defaults to a height that
                keeps the cells in proportion.
            **draw_chart_kwargs: Additional keyword arguments for styling the chart.
                * ``color``, ``linestyle``, ``linewidth`` (in points) and ``alpha``
                  work in both backends.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.
                * ``strokeDash``, ``strokeWidth`` (in pixels) and ``opacity`` only
                  work with Altair.
                * Other kwargs (e.g., width, title) apply to the chart.

        Examples:
                drawer.draw_altair(color="blue", linewidth=2, title="Grid")

        Returns:
            Altair chart object representing the hexagonal grid.
        """
        xlabel, ylabel = self._pop_altair_labels(draw_chart_kwargs)
        mark_kwargs = _pop_line_mark_kwargs(draw_chart_kwargs, color="black", alpha=0.8)

        default_width, default_height = self.get_chart_size()
        chart_props = {
            "width": chart_width if chart_width is not None else default_width,
            "height": chart_height if chart_height is not None else default_height,
        }
        chart_props.update(draw_chart_kwargs)

        edge_data = []
        edges = self._get_unique_edges()

        for i, edge_tuple in enumerate(edges):
            p1, p2 = edge_tuple
            edge_data.append({"edge_id": i, "point_order": 0, "x": p1[0], "y": p1[1]})
            edge_data.append({"edge_id": i, "point_order": 1, "x": p2[0], "y": p2[1]})

        source = pd.DataFrame(edge_data)

        chart = (
            alt.Chart(source)
            .mark_line(**mark_kwargs)
            .encode(
                x=alt.X(
                    "x:Q",
                    scale=alt.Scale(domain=[self.viz_xmin, self.viz_xmax], zero=False),
                    axis=alt.Axis(grid=False, tickMinStep=1, format="d"),
                    title=xlabel,
                ),
                y=alt.Y(
                    "y:Q",
                    scale=alt.Scale(domain=[self.viz_ymin, self.viz_ymax], zero=False),
                    axis=alt.Axis(grid=False, tickMinStep=1, format="d"),
                    title=ylabel,
                ),
                detail="edge_id:N",
                order="point_order:Q",
            )
            .properties(**chart_props)
        )
        return chart


class NetworkSpaceDrawer(BaseSpaceDrawer):
    """Drawer for network-based spaces."""

    has_axes = False

    def __init__(self, space: Network):
        """Initialize the network space drawer.

        Nodes are drawn at their cell positions, which the ``layout`` argument
        of :class:`~mesa.discrete_space.Network` sets.

        Args:
            space: The network space to draw
        """
        super().__init__(space)

        # gather locations for nodes in network
        self.graph = self.space.G

        self.pos = {}

        for node_id, cell in self.space._cells.items():
            if getattr(cell, "_position", None) is not None:
                self.pos[node_id] = cell.position

        x, y = list(zip(*self.pos.values())) if self.pos else ([0], [0])
        xmin, xmax = min(x), max(x)
        ymin, ymax = min(y), max(y)

        width = xmax - xmin
        height = ymax - ymin
        self.s_default = (
            (180 / max(width, height)) ** 2 if width > 0 or height > 0 else 1
        )

        # Parameters for visualization limits
        # An axis that is flat, up to rounding errors, gets the margin of the other one
        size = max(width, height) or 1
        x_padding = (width if width > 1e-6 * size else size) / 20
        y_padding = (height if height > 1e-6 * size else size) / 20
        self.viz_xmin = xmin - x_padding
        self.viz_xmax = xmax + x_padding
        self.viz_ymin = ymin - y_padding
        self.viz_ymax = ymax + y_padding

    def draw_matplotlib(self, ax=None, **draw_space_kwargs):
        """Draw the network using matplotlib.

        Args:
            ax: Matplotlib axes object to draw on.
            **draw_space_kwargs: Dictionaries of keyword arguments for styling.
                Can also handle zorder for both nodes and edges if passed.
                    * ``figsize`` and ``dpi`` size the figure when ``ax`` is None.
                    * ``node_kwargs``: A dict passed to nx.draw_networkx_nodes.
                      ``color``, ``size`` and ``alpha`` work in both backends.
                    * ``edge_kwargs``: A dict passed to nx.draw_networkx_edges.
                      ``color``, ``linewidth``, ``linestyle`` and ``alpha`` work
                      in both backends.
                    * Names only Altair understands, such as ``opacity`` or
                      ``strokeDash``, are ignored with a warning. If a shared
                      name and the networkx name for the same property are both
                      given, the networkx name is used, with a warning.

        Returns:
            The modified axes object.
        """
        import networkx as nx  # noqa: PLC0415

        fig_kwargs = {
            "figsize": draw_space_kwargs.pop("figsize", (8, 8)),
            "dpi": draw_space_kwargs.pop("dpi", 100),
        }

        if ax is None:
            _, ax = plt.subplots(**fig_kwargs)

        self._apply_matplotlib_labels(ax, draw_space_kwargs)
        _drop_altair_only_kwargs(draw_space_kwargs)
        ax.set_axis_off()
        ax.set_xlim(self.viz_xmin, self.viz_xmax)
        ax.set_ylim(self.viz_ymin, self.viz_ymax)

        node_kwargs = {"alpha": 0.5}
        edge_kwargs = {"alpha": 0.5, "style": "--"}

        node_kwargs.update(
            _to_networkx_kwargs(
                draw_space_kwargs.get("node_kwargs", {}),
                _NETWORK_NODE_NAMES,
                _networkx_args()[0],
            )
        )
        edge_kwargs.update(
            _to_networkx_kwargs(
                draw_space_kwargs.get("edge_kwargs", {}),
                _NETWORK_EDGE_NAMES,
                _networkx_args()[1],
            )
        )

        # Below the agents, with room for a property layer in between
        node_zorder = node_kwargs.pop("zorder", 0.5)
        edge_zorder = edge_kwargs.pop("zorder", 0)

        nodes = nx.draw_networkx_nodes(self.graph, self.pos, ax=ax, **node_kwargs)
        edges = nx.draw_networkx_edges(self.graph, self.pos, ax=ax, **edge_kwargs)

        if nodes:
            nodes.set_zorder(node_zorder)
        # In some matplotlib versions, edges can be a list of collections
        if isinstance(edges, list):
            for edge_collection in edges:
                edge_collection.set_zorder(edge_zorder)
        elif edges:
            edges.set_zorder(edge_zorder)

        return ax

    def draw_altair(self, chart_width=450, chart_height=350, **draw_chart_kwargs):
        """Draw the network using Altair.

        Args:
            chart_width: Width for the shown chart
            chart_height: Height for the shown chart
            **draw_chart_kwargs: Dictionaries for styling the chart.
                * ``node_kwargs``: A dict of properties for the node's mark_point.
                  ``color``, ``size`` (an area in points squared, as in
                  Matplotlib) and ``alpha`` work in both backends.
                * ``edge_kwargs``: A dict of properties for the edge's mark_rule.
                  ``color``, ``linewidth`` (in points), ``linestyle`` and
                  ``alpha`` work in both backends.
                * Names only networkx understands, such as ``node_color`` or
                  ``style``, are ignored with a warning. If a shared name and
                  the Vega name for the same property are both given, the Vega
                  name is used, with a warning.
                * Other kwargs (e.g., title, width) are passed to chart.properties().
                  Matplotlib-only names such as ``figsize`` and ``dpi`` are
                  ignored with a warning.

        Returns:
            Altair chart object representing the network.
        """
        nodes_df = pd.DataFrame(
            [(node, pos[0], pos[1]) for node, pos in self.pos.items()],
            columns=["node", "x", "y"],
        )

        edges_df = pd.DataFrame(self.graph.edges(), columns=["source", "target"])
        edge_positions = edges_df.merge(
            nodes_df, how="left", left_on="source", right_on="node"
        ).merge(
            nodes_df,
            how="left",
            left_on="target",
            right_on="node",
            suffixes=("_source", "_target"),
        )

        edge_positions = edge_positions[
            ["x_source", "y_source", "x_target", "y_target"]
        ]
        # From the original nodes, because pandas stores IntEnum and StrEnum members as
        # plain numbers and strings
        nodes_df["node"] = [convert_to_vega_value(node) for node in self.pos]

        node_mark_kwargs = {"filled": True, "opacity": 0.5, "size": 500}
        edge_mark_kwargs = {"opacity": 0.5, "strokeDash": [5, 3]}

        node_mark_kwargs.update(
            _network_node_marks(draw_chart_kwargs.pop("node_kwargs", {}))
        )
        edge_mark_kwargs.update(
            _network_edge_marks(draw_chart_kwargs.pop("edge_kwargs", {}))
        )

        self._pop_altair_labels(draw_chart_kwargs)
        _drop_matplotlib_only_kwargs(draw_chart_kwargs)

        chart_props = {
            "width": chart_width,
            "height": chart_height,
        }
        chart_props.update(draw_chart_kwargs)

        edge_plot = (
            alt.Chart(edge_positions)
            .mark_rule(**edge_mark_kwargs)
            .encode(
                x=alt.X(
                    "x_source",
                    scale=alt.Scale(domain=[self.viz_xmin, self.viz_xmax]),
                    axis=None,
                ),
                y=alt.Y(
                    "y_source",
                    scale=alt.Scale(domain=[self.viz_ymin, self.viz_ymax]),
                    axis=None,
                ),
                x2="x_target",
                y2="y_target",
            )
        )

        node_plot = (
            alt.Chart(nodes_df)
            .mark_point(**node_mark_kwargs)
            .encode(
                x=alt.X("x", axis=None),
                y=alt.Y("y", axis=None),
                tooltip=["node"],
            )
        )

        chart = edge_plot + node_plot

        if chart_props:
            chart = chart.properties(**chart_props)

        return chart


class ContinuousSpaceDrawer(BaseSpaceDrawer):
    """Drawer for continuous spaces."""

    keeps_aspect = True

    def __init__(self, space: ContinuousSpace, viz_dims: tuple[int, int] = (0, 1)):
        """Initialize the continuous space drawer.

        Args:
            space: The continuous space to draw.
            viz_dims: The pair of dimension indices to project onto the x and y axes.

        Raises:
            ValueError: If the space has fewer than two dimensions.
            ValueError: If viz_dims does not contain exactly two distinct valid indices.
        """
        super().__init__(space)
        # Default is the classic 2D XY plane.
        self.viz_dims: tuple[int, int] = (0, 1)
        self.set_viz_dims(viz_dims)

    def set_viz_dims(self, viz_dims: tuple[int, int]) -> None:
        """Set which dimensions are visualized on the x and y axes.

        Args:
            viz_dims: Tuple of two distinct dimension indices.

        Raises:
            ValueError: If viz_dims is invalid for the underlying space.
        """
        self._validate_viz_dims(viz_dims)
        # Normalize to a plain tuple[int, int]
        self.viz_dims = (int(viz_dims[0]), int(viz_dims[1]))
        self._update_viz_params()

    def _validate_viz_dims(self, viz_dims) -> None:
        """Validate viz_dims against the underlying space."""
        ndims = getattr(self.space, "ndims", self.space.dimensions.shape[0])
        if ndims < 2:
            raise ValueError(
                "Continuous space visualization requires at least 2 dimensions"
            )

        if not isinstance(viz_dims, (tuple, list)) or len(viz_dims) != 2:
            raise ValueError("viz_dims must contain exactly two distinct dimensions")

        i, j = viz_dims
        if not isinstance(i, INT_TYPES) or not isinstance(j, INT_TYPES) or i == j:
            raise ValueError("viz_dims must contain exactly two distinct dimensions")

        if any(dim < 0 or dim >= ndims for dim in (i, j)):
            raise ValueError(f"viz_dims must be within [0, {ndims - 1}] for this space")

    def _update_viz_params(self) -> None:
        """Recompute visualization limits and marker defaults."""
        i, j = self.viz_dims
        x_min, x_max = self.space.dimensions[i]
        y_min, y_max = self.space.dimensions[j]

        width = x_max - x_min
        height = y_max - y_min

        self.s_default = (
            (180 / max(width, height)) ** 2 if width > 0 or height > 0 else 1
        )

        x_padding = width / 20
        y_padding = height / 20

        self.viz_xmin = x_min - x_padding
        self.viz_xmax = x_max + x_padding
        self.viz_ymin = y_min - y_padding
        self.viz_ymax = y_max + y_padding

    def project(self, position):
        """Project an n-dimensional position onto the configured 2D plane.

        Args:
            position: A sequence or array of coordinates with length >= ``ndims``.

        Returns:
            A ``(x, y)`` tuple of the projected coordinates corresponding to
            ``self.viz_dims``.
        """
        i, j = self.viz_dims
        return position[i], position[j]

    def draw_matplotlib(self, ax=None, **draw_space_kwargs):
        """Draw the continuous space using matplotlib.

        Args:
            ax: Matplotlib axes object to draw on.
            **draw_space_kwargs: Keyword arguments for styling the axis frame. You may
                optionally pass ``viz_dims=(i, j)`` to select which two dimensions of an
                n-dimensional space are projected to x/y. Names only Altair understands,
                such as ``chart_width``, ``chart_height``, or ``strokeDash``, are
                ignored with a warning.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.

        Examples:
                drawer.draw_matplotlib(figsize=(5, 5), linewidth=3, color="green")

        Returns:
            The modified axes object.
        """
        fig_kwargs = {
            "figsize": draw_space_kwargs.pop("figsize", (8, 8)),
            "dpi": draw_space_kwargs.pop("dpi", 100),
        }

        viz_dims = draw_space_kwargs.pop("viz_dims", None)
        if viz_dims is not None:
            self.set_viz_dims(viz_dims)

        if ax is None:
            _, ax = plt.subplots(**fig_kwargs)

        self._apply_matplotlib_labels(ax, draw_space_kwargs)
        _drop_altair_only_kwargs(
            draw_space_kwargs, altair_only=_ALTAIR_ONLY_SPINE_NAMES
        )
        border_style = "solid" if not self.space.torus else (0, (5, 10))
        spine_kwargs = {"linewidth": 1.5, "color": "black", "linestyle": border_style}
        spine_kwargs.update(normalize_kwargs(draw_space_kwargs, Spine))

        for spine in ax.spines.values():
            spine.set(**spine_kwargs)

        ax.set_xlim(self.viz_xmin, self.viz_xmax)
        ax.set_ylim(self.viz_ymin, self.viz_ymax)
        ax.set_aspect("equal", adjustable="box")

        return ax

    def draw_altair(self, chart_width=None, chart_height=None, **draw_chart_kwargs):
        """Draw the continuous space using Altair.

        Args:
            chart_width: Width for the shown chart. Defaults to a width that
                keeps the space in proportion.
            chart_height: Height for the shown chart. Defaults to a height that
                keeps the space in proportion.
            **draw_chart_kwargs: Keyword arguments for styling the chart's view properties.
                You may optionally pass ``viz_dims=(i, j)`` to select which two dimensions of an
                n-dimensional space are projected to x/y. Matplotlib-only names such as
                ``figsize`` and ``dpi`` are ignored with a warning.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.

        Returns:
            An Altair Chart object representing the space.
        """
        viz_dims = draw_chart_kwargs.pop("viz_dims", None)
        if viz_dims is not None:
            self.set_viz_dims(viz_dims)

        xlabel, ylabel = self._pop_altair_labels(draw_chart_kwargs)
        _drop_matplotlib_only_kwargs(draw_chart_kwargs, Spine)

        default_width, default_height = self.get_chart_size()
        chart_props = {
            "width": chart_width if chart_width is not None else default_width,
            "height": chart_height if chart_height is not None else default_height,
        }
        chart_props.update(draw_chart_kwargs)

        chart = (
            alt.Chart(pd.DataFrame([{}]))
            .mark_rect(color="transparent")
            .encode(
                x=alt.X(
                    "x:Q",
                    scale=alt.Scale(domain=[self.viz_xmin, self.viz_xmax]),
                    axis=alt.Axis(grid=False),
                    title=xlabel,
                ),
                y=alt.Y(
                    "y:Q",
                    scale=alt.Scale(domain=[self.viz_ymin, self.viz_ymax]),
                    axis=alt.Axis(grid=False),
                    title=ylabel,
                ),
            )
            .properties(**chart_props)
        )

        return chart


class VoronoiSpaceDrawer(BaseSpaceDrawer):
    """Drawer for Voronoi diagram spaces."""

    keeps_aspect = True

    def __init__(self, space: VoronoiGrid):
        """Initialize the Voronoi space drawer.

        Args:
            space: The Voronoi grid space to draw
        """
        super().__init__(space)
        (x_min, x_max), (y_min, y_max) = self.space.bounds

        width = x_max - x_min
        height = y_max - y_min
        self.s_default = (
            (180 / max(width, height)) ** 2 if width > 0 or height > 0 else 1
        )

        # Parameters for visualization limits
        self.viz_xmin = x_min - width / 20
        self.viz_xmax = x_max + width / 20
        self.viz_ymin = y_min - height / 20
        self.viz_ymax = y_max + height / 20

    def _get_unique_segments(self):
        """Extract unique edges from the polygons already clipped by VoronoiGrid."""
        # Cells calculate a shared edge separately, so its coordinates can differ in
        # the last digits. Compare them rounded, relative to the size of the grid.
        bounds = np.asarray(self.space.bounds, dtype=float)
        origin = bounds[:, 0]
        size = np.ptp(bounds, axis=1).max() or 1.0

        unique_segments = {}
        for cell in self.space.all_cells.cells:
            polygon = np.asarray(cell.polygon)
            vertices = [tuple(v) for v in polygon]
            keys = [tuple(k) for k in np.round((polygon - origin) / size, 9)]
            for (p1, k1), (p2, k2) in pairwise(
                [*zip(vertices, keys), (vertices[0], keys[0])]
            ):
                # Sort to avoid duplicate segments going in opposite directions
                unique_segments.setdefault(
                    tuple(sorted((k1, k2))), tuple(sorted((p1, p2)))
                )

        return list(unique_segments.values())

    def draw_matplotlib(self, ax=None, **draw_space_kwargs):
        """Draw the Voronoi diagram using matplotlib.

        Args:
            ax: Matplotlib axes object to draw on
            **draw_space_kwargs: Keyword arguments passed to Matplotlib's
                LineCollection. Names only Altair understands, such as
                ``strokeDash`` or ``opacity``, are ignored with a warning.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.

        Examples:
                drawer.draw_matplotlib(figsize=(8, 8), lw=2, alpha=0.5, colors="red")

        Returns:
            The modified axes object
        """
        fig_kwargs = {
            "figsize": draw_space_kwargs.pop("figsize", (8, 8)),
            "dpi": draw_space_kwargs.pop("dpi", 100),
        }

        if ax is None:
            _, ax = plt.subplots(**fig_kwargs)

        self._apply_matplotlib_labels(ax, draw_space_kwargs)
        _drop_altair_only_kwargs(draw_space_kwargs)

        final_segments = self._get_unique_segments()

        ax.set_xlim(self.viz_xmin, self.viz_xmax)
        ax.set_ylim(self.viz_ymin, self.viz_ymax)
        ax.set_aspect("equal", adjustable="box")

        if final_segments:
            # Define default styles for the plot
            style_args = {"colors": "k", "linestyle": "dotted", "linewidth": 1}
            style_args.update(normalize_kwargs(draw_space_kwargs, LineCollection))

            # Create the LineCollection with the final styles
            lc = LineCollection(final_segments, **style_args)
            ax.add_collection(lc)

        return ax

    def draw_altair(self, chart_width=None, chart_height=None, **draw_chart_kwargs):
        """Draw the Voronoi diagram using Altair.

        Args:
            chart_width: Width for the shown chart. Defaults to a width that
                keeps the space in proportion.
            chart_height: Height for the shown chart. Defaults to a height that
                keeps the space in proportion.
            **draw_chart_kwargs: Additional keyword arguments for styling the chart.
                * ``color``, ``linestyle``, ``linewidth`` (in points) and ``alpha``
                  work in both backends.
                * ``xlabel`` and ``ylabel`` label the axes in both backends.
                * ``strokeDash``, ``strokeWidth`` (in pixels) and ``opacity`` only
                  work with Altair.
                * Other kwargs (e.g., width, title) apply to the chart.

        Examples:
                drawer.draw_altair(color="blue", linewidth=2, title="Grid")

        Returns:
            An Altair Chart object representing the Voronoi diagram.
        """
        final_segments = self._get_unique_segments()

        # Prepare data
        final_data = []
        for i, (p1, p2) in enumerate(final_segments):
            final_data.append({"x": p1[0], "y": p1[1], "line_id": i})
            final_data.append({"x": p2[0], "y": p2[1], "line_id": i})

        df = pd.DataFrame(final_data)

        xlabel, ylabel = self._pop_altair_labels(draw_chart_kwargs)
        # Define default properties for the mark
        mark_kwargs = _pop_line_mark_kwargs(draw_chart_kwargs, color="black", alpha=1.0)

        default_width, default_height = self.get_chart_size()
        chart_props = {
            "width": chart_width if chart_width is not None else default_width,
            "height": chart_height if chart_height is not None else default_height,
        }
        chart_props.update(draw_chart_kwargs)

        chart = (
            alt.Chart(df)
            .mark_line(**mark_kwargs)
            .encode(
                x=alt.X(
                    "x:Q",
                    scale=alt.Scale(domain=[self.viz_xmin, self.viz_xmax]),
                    axis=alt.Axis(grid=False),
                    title=xlabel,
                ),
                y=alt.Y(
                    "y:Q",
                    scale=alt.Scale(domain=[self.viz_ymin, self.viz_ymax]),
                    axis=alt.Axis(grid=False),
                    title=ylabel,
                ),
                detail="line_id:N",
            )
            .properties(**chart_props)
        )
        return chart
