# noqa: D100
import warnings
from collections.abc import Callable
from dataclasses import fields
from functools import partial

import altair as alt
import numpy as np
import pandas as pd
from altair.utils.core import infer_vegalite_type_for_pandas
from matplotlib.colors import Colormap, to_hex, to_rgba

import mesa
from mesa.discrete_space import (
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
)
from mesa.visualization.backends.abstract_renderer import (
    AbstractRenderer,
    get_colormap,
    get_marker,
)
from mesa.visualization.utils import (
    _MARKER_ZOOM,
    _POINTS_TO_PIXELS,
    convert_to_vega_color,
    convert_to_vega_value,
    get_marker_zoom,
)

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network
VoronoiGrid = mesa.discrete_space.VoronoiGrid

# SVG paths (a box from -1 to 1 centered on the origin) for Matplotlib markers
# that have no named Vega shape. Vega scales a custom path to the mark size.
_STAR_PATH = "M0,-1 L0.224,-0.308 L0.952,-0.31 L0.362,0.118 L0.588,0.81 L0,0.38 L-0.588,0.81 L-0.362,0.118 L-0.952,-0.31 L-0.224,-0.308Z"
_PENTAGON_PATH = "M0,-1 L0.952,-0.31 L0.588,0.81 L-0.588,0.81 L-0.952,-0.31Z"
_HEXAGON1_PATH = "M0.866,0.5 L0,1 L-0.866,0.5 L-0.866,-0.5 L0,-1 L0.866,-0.5Z"
_HEXAGON2_PATH = "M1,0 L0.5,0.866 L-0.5,0.866 L-1,0 L-0.5,-0.866 L0.5,-0.866Z"
_THIN_DIAMOND_PATH = "M0,-1 L0.56,0 L0,1 L-0.56,0Z"
_VLINE_PATH = "M-0.12,-1 L0.12,-1 L0.12,1 L-0.12,1Z"
_HLINE_PATH = "M-1,-0.12 L1,-0.12 L1,0.12 L-1,0.12Z"
_PIXEL_PATH = "M-0.2,-0.2 L0.2,-0.2 L0.2,0.2 L-0.2,0.2Z"
# Thin markers ("+", "x", "1" to "4") are bars as thin as "|" and "_", the filled
# ones follow Matplotlib's outlines, and "." is half as wide as "o".
_X_PATH = "M-1,0.844 L-0.844,1 L0,0.156 L0.844,1 L1,0.844 L0.156,0 L1,-0.844 L0.844,-1 L0,-0.156 L-0.844,-1 L-1,-0.844 L-0.156,0Z"
_PLUS_PATH = "M-0.12,1 L0.12,1 L0.12,0.12 L1,0.12 L1,-0.12 L0.12,-0.12 L0.12,-1 L-0.12,-1 L-0.12,-0.12 L-1,-0.12 L-1,0.12 L-0.12,0.12Z"
_TRI_DOWN_PATH = "M-0.12,1 L0.12,1 L0.12,0.067 L0.864,-0.398 L0.736,-0.602 L0,-0.142 L-0.736,-0.602 L-0.864,-0.398 L-0.12,0.067Z"
_TRI_UP_PATH = "M-0.864,0.398 L-0.736,0.602 L0,0.142 L0.736,0.602 L0.864,0.398 L0.12,-0.067 L0.12,-1 L-0.12,-1 L-0.12,-0.067Z"
_TRI_LEFT_PATH = "M0.398,0.864 L0.602,0.736 L0.142,0 L0.602,-0.736 L0.398,-0.864 L-0.067,-0.12 L-1,-0.12 L-1,0.12 L-0.067,0.12Z"
_TRI_RIGHT_PATH = "M-0.602,0.736 L-0.398,0.864 L0.067,0.12 L1,0.12 L1,-0.12 L0.067,-0.12 L-0.398,-0.864 L-0.602,-0.736 L-0.142,0Z"
_PLUS_FILLED_PATH = "M-0.333,1 L0.333,1 L0.333,0.333 L1,0.333 L1,-0.333 L0.333,-0.333 L0.333,-1 L-0.333,-1 L-0.333,-0.333 L-1,-0.333 L-1,0.333 L-0.333,0.333Z"
_X_FILLED_PATH = "M-0.5,1 L0,0.5 L0.5,1 L1,0.5 L0.5,0 L1,-0.5 L0.5,-1 L0,-0.5 L-0.5,-1 L-1,-0.5 L-0.5,0 L-1,0.5Z"
_OCTAGON_PATH = "M-0.383,-0.924 L-0.924,-0.383 L-0.924,0.383 L-0.383,0.924 L0.383,0.924 L0.924,0.383 L0.924,-0.383 L0.383,-0.924Z"
_POINT_PATH = "M0.5,0 A0.5,0.5 0 1,1 -0.5,0 A0.5,0.5 0 1,1 0.5,0Z"

# Readable shape names (shown in the legend) mapped to their SVG paths.
_SHAPE_PATHS = {
    "x": _X_PATH,
    "plus": _PLUS_PATH,
    "tri down": _TRI_DOWN_PATH,
    "tri up": _TRI_UP_PATH,
    "tri left": _TRI_LEFT_PATH,
    "tri right": _TRI_RIGHT_PATH,
    "plus (filled)": _PLUS_FILLED_PATH,
    "x (filled)": _X_FILLED_PATH,
    "octagon": _OCTAGON_PATH,
    "star": _STAR_PATH,
    "pentagon": _PENTAGON_PATH,
    "thin diamond": _THIN_DIAMOND_PATH,
    "vertical line": _VLINE_PATH,
    "horizontal line": _HLINE_PATH,
    "pixel": _PIXEL_PATH,
    "point": _POINT_PATH,
    "hexagon": _HEXAGON1_PATH,
    "hexagon (rotated)": _HEXAGON2_PATH,
}


# A colormap with at most this many colors, such as tab10, keeps its own colors.
# Larger ones, such as viridis, are sampled and blended by Vega.
_SAMPLES = 64


def _sample_colors(cmap: Colormap) -> list[str]:
    """Return the colors of a Matplotlib colormap for a Vega color range."""
    values = np.arange(cmap.N) if cmap.N <= _SAMPLES else np.linspace(0, 1, _SAMPLES)
    return [to_hex(c, keep_alpha=True) for c in cmap(values)]


def _make_color_scale(colors: list[str], vmin, vmax, *, binned=False) -> alt.Scale:
    """Return a Vega scale that colors vmin to vmax the way Matplotlib's Normalize does.

    Values outside vmin and vmax get the end colors. When vmin equals vmax,
    Normalize gives every value the lowest color, so the scale then uses only
    that color. With ``binned``, the domain is split into one equal bin per
    color, as Matplotlib does for a colormap with few colors. Otherwise Vega
    blends neighbouring colors.
    """
    if vmin == vmax:
        # Vega needs a domain of some width, but with one color it doesn't matter which
        return alt.Scale(domain=[vmin, vmin + 1], range=[colors[0], colors[0]])
    if binned:
        return alt.Scale(type="quantize", domain=[vmin, vmax], range=colors)
    return alt.Scale(domain=[vmin, vmax], range=colors, interpolate="rgb", clamp=True)


class AltairBackend(AbstractRenderer):
    """Altair-based renderer for Mesa spaces.

    This module provides an Altair-based renderer for visualizing Mesa model spaces,
    agents, and property layers with interactive charting capabilities.

    Note:
        Altair embeds the chart data in the chart specification and limits it
        to 5000 rows by default. Rendering a space with more than 5000 agents,
        grid cells, or property layer values raises ``MaxRowsError``. To lift
        the limit, call ``alt.data_transformers.disable_max_rows()`` once at
        the start of your app, before launching ``SolaraViz``.
    """

    def initialize_canvas(self) -> None:
        """Initialize the Altair canvas."""
        self._canvas = None

    def draw_structure(self, **kwargs) -> alt.Chart:
        """Draw the space structure using Altair.

        Args:
            **kwargs: Additional arguments passed to the space drawer.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            alt.Chart: The Altair chart representing the space structure.
        """
        return self.space_drawer.draw_altair(**kwargs)

    def collect_agent_data(
        self, space, agent_portrayal: Callable, default_size: float | None = None
    ):
        """Collect plotting data for all agents in the space for Altair.

        Args:
            space: The Mesa space containing agents.
            agent_portrayal: Callable that returns AgentPortrayalStyle for each agent.
            default_size: Default marker size if not specified in portrayal.

        Returns:
            dict: Dictionary containing agent plotting data arrays.
        """
        # Initialize data collection arrays
        arguments = {
            "loc": [],
            "size": [],
            "color": [],
            "shape": [],
            "order": [],  # z-order
            "opacity": [],
            "stroke": [],  # Stroke color
            "strokeWidth": [],
            "filled": [],
            "tooltip": [],
        }

        # Import here to avoid circular import issues
        from mesa.visualization.components import AgentPortrayalStyle  # noqa: PLC0415

        style_fields = {f.name: f.default for f in fields(AgentPortrayalStyle)}
        class_default_size = style_fields.get("size")

        # Marker mapping from Matplotlib to Altair
        marker_to_shape_map = {
            "o": "circle",
            "s": "square",
            "D": "diamond",
            "^": "triangle-up",
            "v": "triangle-down",
            "<": "triangle-left",
            ">": "triangle-right",
            # No named Vega shape exists for these; draw them as SVG paths.
            "+": "plus",
            ".": "point",
            "1": "tri down",
            "2": "tri up",
            "3": "tri left",
            "4": "tri right",
            "P": "plus (filled)",
            "X": "x (filled)",
            "8": "octagon",
            "x": "x",
            "*": "star",
            "p": "pentagon",
            "d": "thin diamond",
            "|": "vertical line",
            "_": "horizontal line",
            ",": "pixel",
            "h": "hexagon",
            "H": "hexagon (rotated)",
        }

        # Warn only once per call instead of once per agent
        dict_portrayal_warned = False
        unsupported_markers_warned = set()

        for agent in space.agents:
            portray_input = agent_portrayal(agent)
            if portray_input is None:
                continue  # a portrayal of None hides the agent
            aps: AgentPortrayalStyle

            if isinstance(portray_input, dict):
                if not dict_portrayal_warned:
                    warnings.warn(
                        (
                            "Returning a dict from agent_portrayal is deprecated and will be removed in Mesa 4.0. "
                            "Please return an AgentPortrayalStyle instance instead. "
                            "For more information, refer to the migration guide: "
                            "https://mesa.readthedocs.io/latest/migration_guide.html#defining-portrayal-components"
                        ),
                        FutureWarning,
                        stacklevel=2,
                    )
                    dict_portrayal_warned = True
                dict_data = portray_input.copy()
                agent_x, agent_y = self._get_agent_pos(agent, space)

                aps = AgentPortrayalStyle(
                    x=agent_x,
                    y=agent_y,
                    size=dict_data.pop("size", style_fields.get("size")),
                    color=dict_data.pop("color", style_fields.get("color")),
                    marker=dict_data.pop("marker", style_fields.get("marker")),
                    zorder=dict_data.pop("zorder", style_fields.get("zorder")),
                    alpha=dict_data.pop("alpha", style_fields.get("alpha")),
                    edgecolors=dict_data.pop(
                        "edgecolors", style_fields.get("edgecolors")
                    ),
                    linewidths=dict_data.pop(
                        "linewidths", style_fields.get("linewidths")
                    ),
                )
                if dict_data:
                    ignored_keys = list(dict_data.keys())
                    warnings.warn(
                        f"The following keys were ignored from dict portrayal: {', '.join(ignored_keys)}",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                aps = portray_input

            if aps.x is None or aps.y is None:
                agent_x, agent_y = self._get_agent_pos(agent, space)
                agent_x = aps.x if aps.x is not None else agent_x
                agent_y = aps.y if aps.y is not None else agent_y
            else:
                agent_x, agent_y = aps.x, aps.y

            arguments["loc"].append((agent_x, agent_y))

            size_to_collect = aps.size if aps.size is not None else default_size
            if size_to_collect is None:
                size_to_collect = class_default_size
            arguments["size"].append(size_to_collect)

            color = "none" if aps.color is None else aps.color
            arguments["color"].append(convert_to_vega_color(color, keep_alpha=False))

            arguments["tooltip"].append(aps.tooltip)

            # Map marker to Altair shape; warn and fall back to circle for
            # markers Vega cannot draw (including image paths).
            raw_marker = get_marker(
                aps.marker if aps.marker is not None else style_fields.get("marker")
            )
            shape_value = (
                marker_to_shape_map.get(raw_marker)
                if isinstance(raw_marker, str)
                else None
            )
            if shape_value is None:
                marker_label = str(raw_marker)
                if marker_label not in unsupported_markers_warned:
                    warnings.warn(
                        f"Marker '{marker_label}' is not supported in Altair. "
                        "Using 'circle' as default.",
                        UserWarning,
                        stacklevel=2,
                    )
                    unsupported_markers_warned.add(marker_label)
                shape_value = "circle"
            arguments["shape"].append(shape_value)

            arguments["order"].append(
                aps.zorder if aps.zorder is not None else style_fields.get("zorder")
            )
            arguments["opacity"].append(
                aps.alpha if aps.alpha is not None else style_fields.get("alpha")
            )
            edgecolor = aps.edgecolors
            if edgecolor is not None:
                edgecolor = convert_to_vega_color(edgecolor, keep_alpha=False)
            arguments["stroke"].append(edgecolor)
            arguments["strokeWidth"].append(
                aps.linewidths
                if aps.linewidths is not None
                else style_fields.get("linewidths")
            )

            # FIXME: Make filled user-controllable
            filled_value = True
            arguments["filled"].append(filled_value)

        final_data = {}
        for k, v in arguments.items():
            if k == "shape":
                # Ensure shape is an object array
                arr = np.empty(len(v), dtype=object)
                arr[:] = v
                final_data[k] = arr
            elif k == "color":
                array = np.asarray(v)
                if array.dtype.kind in "US":
                    array = np.asarray(v, dtype=object)
                final_data[k] = array
            elif k in ["x", "y", "size", "order", "opacity", "strokeWidth"]:
                final_data[k] = np.asarray(v, dtype=float)
            else:
                final_data[k] = np.asarray(v)

        return final_data

    def draw_agents(
        self, arguments, chart_width: int = 450, chart_height: int = 350, **kwargs
    ):
        """Draw agents using Altair backend.

        Args:
            arguments: Dictionary containing agent data arrays.
            chart_width: Width of the chart.
            chart_height: Height of the chart.
            **kwargs: Additional keyword arguments for customization.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            alt.Chart: The Altair chart representing the agents, or None if no agents.
        """
        title = kwargs.pop("title", "")
        xlabel = kwargs.pop("xlabel", "")
        ylabel = kwargs.pop("ylabel", "")
        cmap = kwargs.pop("cmap", "viridis")
        vmin = kwargs.pop("vmin", None)
        vmax = kwargs.pop("vmax", None)
        colorbar = kwargs.pop("colorbar", False)
        colorbar_label = kwargs.pop("colorbar_label", None)

        if kwargs:
            unused = ", ".join(sorted(kwargs))
            warnings.warn(
                f"The following arguments are unused with the Altair backend: {unused}. "
                "They only apply with the Matplotlib backend.",
                UserWarning,
                stacklevel=2,
            )

        if arguments["loc"].size == 0:
            return None

        # Matplotlib line widths are in points, Altair's are in pixels.
        stroke_width = [data * _POINTS_TO_PIXELS for data in arguments["strokeWidth"]]

        # Matplotlib gives a marker size as an area in points squared, Altair
        # as an area in pixels squared, so the same factor applies to both sides.

        # Agent data preparation
        df_data = {
            "x": arguments["loc"][:, 0],
            "y": arguments["loc"][:, 1],
            "size": np.asarray(arguments["size"], dtype=float) * _POINTS_TO_PIXELS**2,
            "shape": arguments["shape"],
            "opacity": arguments["opacity"],
            "strokeWidth": stroke_width,
            "original_color": arguments["color"],
            "is_filled": arguments["filled"],
            "original_stroke": arguments["stroke"],
            "order": arguments["order"],
        }
        df = pd.DataFrame(df_data)

        # To ensure distinct shapes according to agent portrayal
        unique_shape_names_in_data = sorted(df["shape"].unique())

        fill_colors = []
        stroke_colors = []
        # Iterate over the columns, as indexing df by row costs microseconds per value
        for filled, main_color, stroke in zip(
            df["is_filled"], df["original_color"], df["original_stroke"]
        ):
            stroke_spec = stroke if isinstance(stroke, str) else None
            if filled or main_color == "none":
                fill_colors.append(main_color)
                # Matplotlib outlines a marker in its own colour by default.
                # A number colour gets its outline from the colour scale below.
                default_stroke = main_color if isinstance(main_color, str) else None
                stroke_colors.append(
                    stroke_spec if stroke_spec is not None else default_stroke
                )
            else:
                fill_colors.append(None)
                stroke_colors.append(main_color)
        df["viz_fill_color"] = fill_colors
        df["viz_stroke_color"] = stroke_colors

        # Tooltip list for interactivity
        tooltip_list = []

        # Find ALL unique keys
        all_tooltips_key = set()
        column_data = {}

        for tooltip in arguments["tooltip"]:
            if tooltip:
                all_tooltips_key.update(tooltip.keys())

        if all_tooltips_key:
            # pre-build columns
            column_data = {
                key: [None] * len(arguments["tooltip"]) for key in all_tooltips_key
            }

        for i, tooltip in enumerate(arguments["tooltip"]):
            if tooltip:
                for key, value in tooltip.items():
                    column_data[key][i] = convert_to_vega_value(value)

        # Prefix the original label so post-processing can find the column.
        tooltip_fields = set()
        for key in sorted(all_tooltips_key, key=str):
            tooltip_title = str(key)
            field = f"tooltip_{tooltip_title}"
            if field in tooltip_fields:
                raise ValueError(
                    f"Tooltip keys must have distinct string labels: {tooltip_title!r}"
                )
            tooltip_fields.add(field)
            df[field] = column_data[key]
            inferred_type = infer_vegalite_type_for_pandas(df[field])
            if isinstance(inferred_type, tuple):
                inferred_type = inferred_type[0]
            # Escape Vega access-path syntax while preserving the original title.
            escaped_field = field.replace("\\", "\\\\")
            for character in ".[]'\"":
                escaped_field = escaped_field.replace(character, f"\\{character}")
            tooltip_list.append(
                alt.Tooltip(
                    field=escaped_field,
                    title=tooltip_title,
                    type=inferred_type,
                )
            )

        # Handle custom colormapping
        missing_stroke = df["original_stroke"].isna()
        color_is_numeric = pd.api.types.is_numeric_dtype(df["original_color"])
        mixed_colors = False
        color_field = "original_color"

        if (
            not color_is_numeric
            and pd.api.types.infer_dtype(df["original_color"], skipna=False) != "string"
        ):
            numeric_mask = df["original_color"].map(
                lambda color: isinstance(color, int | float | np.number)
            )
            mixed_colors = numeric_mask.any()
            if mixed_colors:
                color_field = "numeric_color"
                df[color_field] = df["original_color"].where(numeric_mask).astype(float)

        has_numeric_colors = color_is_numeric or mixed_colors

        if colorbar and not has_numeric_colors:
            warnings.warn(
                "colorbar=True needs agent colors that are numbers, so no "
                "colorbar is drawn.",
                UserWarning,
                stacklevel=2,
            )

        if has_numeric_colors:
            numeric_values = (
                df.loc[numeric_mask, color_field].to_numpy()
                if mixed_colors
                else df[color_field].to_numpy()
            )

            color_min, color_max = self._resolve_value_range(numeric_values, vmin, vmax)

            if mixed_colors:
                # Keep literal-color agents visible in Vega-Lite without
                # allowing their placeholder values to define the scale.
                df[color_field] = df[color_field].where(numeric_mask, color_min)

            # Preserve explicit outlines when numeric colors are nonfinite.
            nonfinite = ~np.isfinite(df[color_field])
            if mixed_colors:
                nonfinite &= numeric_mask

            outlined_nonfinite = nonfinite & ~missing_stroke
            if outlined_nonfinite.any():
                if color_field == "original_color":
                    color_field = "numeric_color"
                    df[color_field] = df["original_color"].copy()

                df.loc[outlined_nonfinite, color_field] = color_min
                df["viz_fill_color"] = df["viz_fill_color"].astype(object)
                df.loc[outlined_nonfinite, "viz_fill_color"] = "none"

            cmap = get_colormap(cmap, "agents")
            color_scale = _make_color_scale(
                _sample_colors(cmap), color_min, color_max, binned=cmap.N <= _SAMPLES
            )
            fill_encoding = alt.Fill(f"{color_field}:Q", scale=color_scale, legend=None)

            if mixed_colors or outlined_nonfinite.any():
                fill_encoding = alt.condition(
                    "isString(datum.viz_fill_color)",
                    alt.value(alt.ExprRef(expr="datum.viz_fill_color")),
                    fill_encoding,
                )
        else:
            fill_encoding = alt.Fill(
                "viz_fill_color:N",
                scale=None,
                title="Color",
            )

        if color_is_numeric and missing_stroke.all():
            stroke_encoding = alt.Stroke(
                f"{color_field}:Q", scale=color_scale, legend=None
            )
        elif mixed_colors or (color_is_numeric and missing_stroke.any()):
            stroke_encoding = alt.condition(
                "isString(datum.viz_stroke_color)",
                alt.value(alt.ExprRef(expr="datum.viz_stroke_color")),
                alt.Stroke(f"{color_field}:Q", scale=color_scale, legend=None),
            )
        else:
            stroke_encoding = alt.Stroke("viz_stroke_color:N", scale=None)

        # Determine space dimensions
        xmin, xmax, ymin, ymax = self.space_drawer.get_viz_limits()
        # The space drawer decides whether there are axes; the agents follow it.
        axis = alt.Undefined if self.space_drawer.has_axes else None

        # Markers scale with the plot, as in Matplotlib's image. SolaraViz updates
        # the parameter when it fits the chart to its card.
        zoom = alt.param(
            name=_MARKER_ZOOM,
            value=get_marker_zoom(
                chart_width, chart_height, self.space_drawer.keeps_aspect
            ),
        )

        x_encoding = alt.X(
            "x:Q",
            title=xlabel,
            scale=alt.Scale(type="linear", domain=[xmin, xmax]),
            axis=axis,
        )
        y_encoding = alt.Y(
            "y:Q",
            title=ylabel,
            scale=alt.Scale(type="linear", domain=[ymin, ymax]),
            axis=axis,
        )
        chart = (
            alt.Chart(df)
            .mark_point()
            .encode(
                x=x_encoding,
                y=y_encoding,
                size=alt.Size(
                    "size:Q",
                    legend=None,
                    # A size is an area, so it grows with the square of the zoom
                    scale=alt.Scale(
                        type="linear",
                        domain=[0, 1],
                        range=[0, alt.ExprRef(f"pow({_MARKER_ZOOM}, 2)")],
                    ),
                ),
                shape=alt.Shape(
                    "shape:N",
                    scale=alt.Scale(
                        domain=unique_shape_names_in_data,
                        range=[
                            _SHAPE_PATHS.get(name, name)
                            for name in unique_shape_names_in_data
                        ],
                    ),
                    title="Shape",
                    # As in Matplotlib, no legend unless the agents differ in shape
                    legend=(
                        alt.Undefined if len(unique_shape_names_in_data) > 1 else None
                    ),
                ),
                opacity=alt.Opacity(
                    "opacity:Q",
                    scale=alt.Scale(domain=[0, 1], range=[0, 1]),
                    legend=None,
                ),
                fill=fill_encoding,
                stroke=stroke_encoding,
                strokeWidth=alt.StrokeWidth(
                    "strokeWidth:Q",
                    legend=None,
                    scale=alt.Scale(
                        type="linear",
                        domain=[0, 1],
                        range=[0, alt.ExprRef(_MARKER_ZOOM)],
                    ),
                ),
                tooltip=tooltip_list,
                # A higher zorder is painted on top, as in Matplotlib
                order=alt.Order("order:Q"),
            )
            .properties(title=title, width=chart_width, height=chart_height)
            .add_params(zoom)
        )

        if colorbar and has_numeric_colors:
            # Vega-Lite merges the fill and stroke legends of the agents into one of
            # symbols, so an invisible layer with only a fill draws the colorbar,
            # with a legend of its own. It goes below the agents, so their
            # tooltips still show.
            # Exclude fixed colors and their rendering placeholders.
            colorbar_data = df.loc[numeric_mask] if mixed_colors else df
            colorbar_layer = (
                alt.Chart(colorbar_data)
                .mark_point(filled=True, opacity=0)
                .encode(
                    x=x_encoding,
                    y=y_encoding,
                    fill=alt.Fill(
                        f"{color_field}:Q",
                        scale=color_scale,
                        legend=alt.Legend(title=colorbar_label),
                    ),
                )
                .properties(width=chart_width, height=chart_height)
            )
            return alt.layer(colorbar_layer, chart).resolve_legend(
                fill="independent", stroke="independent"
            )

        return chart

    def draw_property_layer(
        self,
        space,
        property_layers: dict[str, np.ndarray],
        property_layer_portrayal: Callable,
        chart_width: int = 450,
        chart_height: int = 350,
        node_size: float = 500,
    ):
        """Draw property layers using Altair backend.

        Args:
            space: The Mesa space object containing the property layers.
            property_layers: A dictionary mapping property_layer names to numpy arrays.
            property_layer_portrayal: A function that returns PropertyLayerStyle
                that contains the visualization parameters.
            chart_width: The width of the chart.
            chart_height: The height of the chart.
            node_size: The size of the nodes of a network.

        Returns:
            alt.LayerChart | None: All property layers combined into one chart, or
                None if no layers were drawn. Each layer's legend is part of this
                chart, there is no separate color bar chart.
        """
        if not isinstance(space, OrthogonalGrid | HexGrid | VoronoiGrid | Network):
            raise NotImplementedError(
                f"Property Layer visualization not implemented for {type(space)}"
            )

        main_charts = []

        for layer_name, layer in property_layers.items():
            if layer_name == "empty":
                continue

            portrayal = property_layer_portrayal(layer_name)

            if portrayal is None:
                continue

            data = layer.astype(float) if layer.dtype == bool else layer

            # Check dimensions
            shape = self._get_layer_shape(space)
            if data.shape != shape:
                warnings.warn(
                    f"Property Layer {layer_name} dimensions ({data.shape}) "
                    f"don't match space dimensions {shape}",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Get portrayal parameters
            color = portrayal.color
            colormap = portrayal.colormap
            alpha = portrayal.alpha
            vmin, vmax = self._get_value_range(data, portrayal)

            if color:
                # For a single color gradient, we define the range from transparent to solid.
                r, g, b, color_alpha = to_rgba(color)
                r, g, b = (int(c * 255) for c in (r, g, b))

                min_color = f"rgba({r},{g},{b},0)"
                max_color = f"rgba({r},{g},{b},{color_alpha * alpha})"
                opacity = 1
                color_scale = _make_color_scale([min_color, max_color], vmin, vmax)

            elif colormap:
                cmap = get_colormap(colormap, layer_name)
                color_scale = _make_color_scale(
                    _sample_colors(cmap), vmin, vmax, binned=cmap.N <= _SAMPLES
                )
                opacity = alpha

            else:
                raise ValueError(
                    f"Property Layer {layer_name} portrayal must include 'color' or 'colormap'."
                )

            label = portrayal.colorbar_label
            legend = (
                alt.Legend(
                    title=layer_name if label is None else label, orient="bottom"
                )
                if portrayal.colorbar
                else None
            )
            # All kinds of cells share this encoding, so the resolve_scale below
            # keeps each layer's scale separate in every space.
            color_encoding = alt.Color(
                "value:Q", scale=color_scale, title=layer_name, legend=legend
            )

            if isinstance(space, OrthogonalGrid):
                draw_layer = self._draw_square_property_layer
            elif isinstance(space, Network):
                draw_layer = partial(self._draw_node_property_layer, size=node_size)
                if not main_charts:
                    # so the default color of the nodes doesn't shine through
                    main_charts.append(
                        draw_layer(
                            data=data,
                            color=alt.value("white"),
                            opacity=1,
                            chart_width=chart_width,
                            chart_height=chart_height,
                        )
                    )
            else:
                draw_layer = self._draw_polygon_property_layer
            main_charts.append(
                draw_layer(
                    data=data,
                    color=color_encoding,
                    opacity=opacity,
                    chart_width=chart_width,
                    chart_height=chart_height,
                )
            )

        if not main_charts:
            return None

        base = alt.layer(*main_charts).resolve_scale(color="independent")
        return base

    def _draw_square_property_layer(
        self,
        *,
        data: np.ndarray,
        color: alt.Color,
        opacity: float,
        chart_width: int,
        chart_height: int,
    ) -> alt.Chart:
        """Render a property layer as one square per cell.

        Args:
            data: The property layer values with shape ``(space.width, space.height)``.
            color: The Altair color encoding of the cell values.
            opacity: The cell opacity.
            chart_width: The width of the chart.
            chart_height: The height of the chart.

        Returns:
            An Altair chart of the squares for the property layer.
        """
        width, height = data.shape
        x = np.repeat(np.arange(width), height)
        y = np.tile(np.arange(height), width)
        df = pd.DataFrame(
            {
                "x": x - 0.5,
                "x2": x + 0.5,
                "y": y - 0.5,
                "y2": y + 0.5,
                "value": data.flatten(),
            }
        )

        # Each cell spans one unit around its centre, on the same scale as the grid
        # and the agents, so all layers share their axes.
        return (
            alt.Chart(df)
            .mark_rect(opacity=opacity)
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[-0.5, width - 0.5], nice=False)),
                x2="x2",
                y=alt.Y(
                    "y:Q", scale=alt.Scale(domain=[-0.5, height - 0.5], nice=False)
                ),
                y2="y2",
                color=color,
            )
            .properties(width=chart_width, height=chart_height)
        )

    def _draw_node_property_layer(
        self,
        *,
        data: np.ndarray,
        color: alt.Color,
        opacity: float,
        chart_width: int,
        chart_height: int,
        size: float,
    ) -> alt.Chart:
        """Render a property layer of a network as one circle per node.

        Args:
            data: The property layer values, with one value per node.
            color: The Altair color encoding of the node values.
            opacity: The opacity of the circles.
            chart_width: The width of the chart.
            chart_height: The height of the chart.
            size: The size of the circles.

        Returns:
            An Altair chart of the circles for the property layer.
        """
        xmin, xmax, ymin, ymax = self.space_drawer.get_viz_limits()
        positions = list(self.space_drawer.pos.values())
        df = pd.DataFrame(
            {
                "x": [float(position[0]) for position in positions],
                "y": [float(position[1]) for position in positions],
                "value": data,
            }
        )
        return (
            alt.Chart(df)
            # The outline keeps a node with a light color visible
            .mark_circle(size=size, fillOpacity=opacity, stroke="gray", strokeWidth=1)
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[xmin, xmax]), axis=None),
                y=alt.Y("y:Q", scale=alt.Scale(domain=[ymin, ymax]), axis=None),
                color=color,
            )
            .properties(width=chart_width, height=chart_height)
        )

    def _draw_polygon_property_layer(
        self,
        *,
        data: np.ndarray,
        color: alt.Color,
        opacity: float,
        chart_width: int,
        chart_height: int,
    ) -> alt.Chart:
        """Render a property layer of a hex or Voronoi grid as filled cells.

        The default ``mark_rect`` path draws a square grid, which does not match
        these spaces. This fills the outline of each cell, which is also what the
        structure of the space draws, so the layer aligns with the structure and the
        agents.

        The outlines are in the order of ``space.all_cells``, and so are the values of
        ``data.ravel()``. The Matplotlib backend uses the same order.

        Args:
            data: The property layer values, with one value per cell.
            color: The Altair color encoding of the cell values.
            opacity: The fill opacity.
            chart_width: The width of the chart.
            chart_height: The height of the chart.

        Returns:
            An Altair chart of the filled cells for the property layer.
        """
        polygons = self._get_cell_polygons()
        xmin, xmax, ymin, ymax = self.space_drawer.get_viz_limits()
        values = data.ravel()

        rows = []
        for cell_id, (vertices, value) in enumerate(zip(polygons, values)):
            # Repeat the first vertex so the polygon is closed for filling.
            for order, (vertex_x, vertex_y) in enumerate([*vertices, vertices[0]]):
                rows.append(
                    {
                        "cell": cell_id,
                        "order": order,
                        "x": float(vertex_x),
                        "y": float(vertex_y),
                        "value": float(value),
                    }
                )

        df = pd.DataFrame(rows)

        return (
            alt.Chart(df)
            # filled=True makes the color encoding fill each closed polygon
            .mark_line(filled=True, stroke=None, fillOpacity=opacity)
            .encode(
                # follow the axes of the structure drawn on top
                x=alt.X("x:Q", scale=alt.Scale(domain=[xmin, xmax], zero=False)),
                y=alt.Y("y:Q", scale=alt.Scale(domain=[ymin, ymax], zero=False)),
                color=color,
                detail="cell:N",
                order="order:Q",
            )
            .properties(width=chart_width, height=chart_height)
        )
