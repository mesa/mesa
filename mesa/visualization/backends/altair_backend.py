# noqa: D100
import warnings
from collections.abc import Callable
from dataclasses import fields

import altair as alt
import numpy as np
import pandas as pd
from altair.utils.core import infer_vegalite_type_for_pandas
from matplotlib.colors import Colormap, Normalize, to_hex, to_rgb

import mesa
from mesa.discrete_space import (
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
)
from mesa.visualization.backends.abstract_renderer import AbstractRenderer, get_colormap

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network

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
_X_PATH = "M0.552,-0.862 L0.862,-0.552 L0.312,0 L0.862,0.552 L0.552,0.862 L0,0.312 L-0.552,0.862 L-0.862,0.552 L-0.312,0 L-0.862,-0.552 L-0.552,-0.862 L0,-0.312Z"

# Readable shape names (shown in the legend) mapped to their SVG paths.
_SHAPE_PATHS = {
    "x": _X_PATH,
    "star": _STAR_PATH,
    "pentagon": _PENTAGON_PATH,
    "thin diamond": _THIN_DIAMOND_PATH,
    "vertical line": _VLINE_PATH,
    "horizontal line": _HLINE_PATH,
    "point": _PIXEL_PATH,
    "hexagon": _HEXAGON1_PATH,
    "hexagon (rotated)": _HEXAGON2_PATH,
}


# Values are normalized with Matplotlib's Normalize and colored on a 0 to 1 scale,
# so both backends give a value the same color, also when vmin equals vmax.
def _normalize(values, vmin, vmax) -> np.ndarray:
    """Scale values to 0 to 1 the way the Matplotlib backend does. NaN stays NaN."""
    return np.ma.filled(Normalize(vmin, vmax)(np.ma.masked_invalid(values)), np.nan)


def _colormap_scale(cmap: Colormap) -> alt.Scale:
    """Return a 0 to 1 color scale with the colors of a Matplotlib colormap."""
    colors = [to_hex(c, keep_alpha=True) for c in cmap(np.linspace(0, 1, 64))]
    return alt.Scale(domain=[0, 1], range=colors, interpolate="rgb", clamp=True)


def _value_legend(vmin, vmax, **kwargs) -> alt.Legend:
    """Return a legend that labels each 0 to 1 tick with the value it stands for."""
    if vmin == vmax:
        kwargs["values"] = [0]  # every tick would show the same value
    label = f"format({float(vmin)} + datum.value * {float(vmax) - float(vmin)}, '.3~g')"
    return alt.Legend(labelExpr=label, **kwargs)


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
            "+": "cross",
            ".": "circle",  # Small point becomes circle
            "1": "triangle-down",
            "2": "triangle-up",
            "3": "triangle-left",
            "4": "triangle-right",
            # No named Vega shape exists for these; draw them as SVG paths.
            "x": "x",
            "*": "star",
            "p": "pentagon",
            "d": "thin diamond",
            "|": "vertical line",
            "_": "horizontal line",
            ",": "point",
            "h": "hexagon",
            "H": "hexagon (rotated)",
        }

        # Warn only once per call instead of once per agent
        dict_portrayal_warned = False
        unsupported_markers_warned = set()

        for agent in space.agents:
            portray_input = agent_portrayal(agent)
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

            if aps.x is None and aps.y is None:
                agent_x, agent_y = self._get_agent_pos(agent, space)
            else:
                agent_x, agent_y = aps.x, aps.y

            arguments["loc"].append((agent_x, agent_y))

            size_to_collect = aps.size if aps.size is not None else default_size
            if size_to_collect is None:
                size_to_collect = class_default_size
            arguments["size"].append(size_to_collect)

            arguments["color"].append(
                aps.color if aps.color is not None else style_fields.get("color")
            )

            arguments["tooltip"].append(aps.tooltip)

            # Map marker to Altair shape; warn and fall back to circle for
            # markers Vega cannot draw (including image paths).
            raw_marker = (
                aps.marker if aps.marker is not None else style_fields.get("marker")
            )
            if raw_marker in marker_to_shape_map:
                shape_value = marker_to_shape_map[raw_marker]
            else:
                if raw_marker not in unsupported_markers_warned:
                    warnings.warn(
                        f"Marker '{raw_marker}' is not supported in Altair. "
                        "Using 'circle' as default.",
                        UserWarning,
                        stacklevel=2,
                    )
                    unsupported_markers_warned.add(raw_marker)
                shape_value = "circle"
            arguments["shape"].append(shape_value)

            arguments["order"].append(
                aps.zorder if aps.zorder is not None else style_fields.get("zorder")
            )
            arguments["opacity"].append(
                aps.alpha if aps.alpha is not None else style_fields.get("alpha")
            )
            arguments["stroke"].append(aps.edgecolors)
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
        if arguments["loc"].size == 0:
            return None

        # To get a continuous scale for color the domain should be between [0, 1]
        # that's why changing the the domain of strokeWidth beforehand.
        stroke_width = [data / 10 for data in arguments["strokeWidth"]]

        # Agent data preparation
        df_data = {
            "x": arguments["loc"][:, 0],
            "y": arguments["loc"][:, 1],
            "size": arguments["size"],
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
        unique_shape_names_in_data = df["shape"].unique().tolist()

        fill_colors = []
        stroke_colors = []
        for i in range(len(df)):
            filled = df["is_filled"][i]
            main_color = df["original_color"][i]
            stroke_spec = (
                df["original_stroke"][i]
                if isinstance(df["original_stroke"][i], str)
                else None
            )
            if filled:
                fill_colors.append(main_color)
                stroke_colors.append(stroke_spec)
            else:
                fill_colors.append(None)
                stroke_colors.append(main_color)
        df["viz_fill_color"] = fill_colors
        df["viz_stroke_color"] = stroke_colors

        # Extract additional parameters from kwargs
        # FIXME: Add more parameters to kwargs
        title = kwargs.pop("title", "")
        xlabel = kwargs.pop("xlabel", "")
        ylabel = kwargs.pop("ylabel", "")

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
                    column_data[key][i] = value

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
            # Vega-Lite treats dots and brackets as paths unless escaped.
            escaped_field = field.replace("\\", "\\\\")
            for character in ".[]":
                escaped_field = escaped_field.replace(character, f"\\{character}")
            tooltip_list.append(
                alt.Tooltip(
                    field=escaped_field,
                    title=tooltip_title,
                    type=inferred_type,
                )
            )

        # Handle custom colormapping
        cmap = kwargs.pop("cmap", "viridis")
        vmin = kwargs.pop("vmin", None)
        vmax = kwargs.pop("vmax", None)

        color_is_numeric = pd.api.types.is_numeric_dtype(df["original_color"])
        if color_is_numeric:
            color_min = vmin if vmin is not None else df["original_color"].min()
            color_max = vmax if vmax is not None else df["original_color"].max()

            df["color_value"] = _normalize(
                df["original_color"].to_numpy(dtype=float), color_min, color_max
            )
            fill_encoding = alt.Fill(
                "color_value:Q",
                scale=_colormap_scale(get_colormap(cmap, "agents")),
                title="original_color",
                legend=_value_legend(color_min, color_max),
            )
        else:
            fill_encoding = alt.Fill(
                "viz_fill_color:N",
                scale=None,
                title="Color",
            )

        # Determine space dimensions
        xmin, xmax, ymin, ymax = self.space_drawer.get_viz_limits()

        chart = (
            alt.Chart(df)
            .mark_point()
            .encode(
                x=alt.X(
                    "x:Q",
                    title=xlabel,
                    scale=alt.Scale(type="linear", domain=[xmin, xmax]),
                    axis=None,
                ),
                y=alt.Y(
                    "y:Q",
                    title=ylabel,
                    scale=alt.Scale(type="linear", domain=[ymin, ymax]),
                    axis=None,
                ),
                size=alt.Size("size:Q", legend=None, scale=alt.Scale(domain=[0, 50])),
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
                ),
                opacity=alt.Opacity(
                    "opacity:Q",
                    title="Opacity",
                    scale=alt.Scale(domain=[0, 1], range=[0, 1]),
                ),
                fill=fill_encoding,
                stroke=alt.Stroke("viz_stroke_color:N", scale=None),
                strokeWidth=alt.StrokeWidth(
                    "strokeWidth:Q", scale=alt.Scale(domain=[0, 1])
                ),
                tooltip=tooltip_list,
                # A higher zorder is painted on top, as in Matplotlib
                order=alt.Order("order:Q"),
            )
            .properties(title=title, width=chart_width, height=chart_height)
        )

        return chart

    def draw_property_layer(
        self,
        space,
        property_layers: dict[str, np.ndarray],
        property_layer_portrayal: Callable,
        chart_width: int = 450,
        chart_height: int = 350,
    ):
        """Draw property layers using Altair backend.

        Args:
            space: The Mesa space object containing the property layers.
            property_layers: A dictionary mapping property_layer names to numpy arrays.
            property_layer_portrayal: A function that returns PropertyLayerStyle
                that contains the visualization parameters.
            chart_width: The width of the chart.
            chart_height: The height of the chart.

        Returns:
            alt.LayerChart: All property layers combined into one chart. Each layer's
                legend is part of this chart, there is no separate color bar chart.
        """
        main_charts = []

        for layer_name, layer in property_layers.items():
            if layer_name == "empty":
                continue

            portrayal = property_layer_portrayal(layer_name)

            if portrayal is None:
                continue

            data = layer.astype(float) if layer.dtype == bool else layer

            # Check dimensions
            if (space.width, space.height) != data.shape:
                warnings.warn(
                    f"Property Layer {layer_name} dimensions ({data.shape}) "
                    f"don't match space dimensions ({space.width}, {space.height})",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Get portrayal parameters
            color = portrayal.color
            colormap = portrayal.colormap
            alpha = portrayal.alpha
            has_valid_data = bool(np.isfinite(data).any())
            vmin = (
                portrayal.vmin
                if portrayal.vmin is not None
                else (np.nanmin(data) if has_valid_data else 0.0)
            )
            vmax = (
                portrayal.vmax
                if portrayal.vmax is not None
                else (np.nanmax(data) if has_valid_data else 1.0)
            )

            data = _normalize(data, vmin, vmax)
            if color:
                # For a single color gradient, we define the range from transparent to solid.
                rgb = to_rgb(color)
                r, g, b = (int(c * 255) for c in rgb)

                min_color = f"rgba({r},{g},{b},0)"
                max_color = f"rgba({r},{g},{b},{alpha})"
                opacity = 1
                color_scale = alt.Scale(
                    range=[min_color, max_color], domain=[0, 1], clamp=True
                )

            elif colormap:
                color_scale = _colormap_scale(get_colormap(colormap, layer_name))
                opacity = alpha

            else:
                raise ValueError(
                    f"Property Layer {layer_name} portrayal must include 'color' or 'colormap'."
                )

            legend = (
                _value_legend(vmin, vmax, title=layer_name, orient="bottom")
                if portrayal.colorbar
                else None
            )
            # Square and hex cells share this encoding, so the resolve_scale below
            # keeps each layer's scale separate on every grid type.
            color_encoding = alt.Color(
                "value:Q", scale=color_scale, title=layer_name, legend=legend
            )

            draw_layer = (
                self._draw_hex_property_layer
                if isinstance(space, HexGrid)
                else self._draw_square_property_layer
            )
            main_charts.append(
                draw_layer(
                    data=data,
                    color=color_encoding,
                    opacity=opacity,
                    chart_width=chart_width,
                    chart_height=chart_height,
                )
            )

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
        df = pd.DataFrame(
            {
                "x": np.repeat(np.arange(data.shape[0]), data.shape[1]),
                "y": np.tile(np.arange(data.shape[1] - 1, -1, -1), data.shape[0]),
                "value": data.flatten(),
            }
        )

        return (
            alt.Chart(df)
            .mark_rect(opacity=opacity)
            .encode(
                x=alt.X("x:O", axis=None),
                y=alt.Y("y:O", axis=None),
                color=color,
            )
            .properties(width=chart_width, height=chart_height)
        )

    def _draw_hex_property_layer(
        self,
        *,
        data: np.ndarray,
        color: alt.Color,
        opacity: float,
        chart_width: int,
        chart_height: int,
    ) -> alt.Chart:
        """Render a hex grid property layer as filled hexagons.

        The default ``mark_rect`` path draws a square grid, which does not match a
        hexagonal space. This reuses the hexagon geometry already computed by the
        space drawer for the grid structure and fills each cell polygon with its
        property value, so the layer aligns with the hex structure and agents.

        Cell values are ordered to match ``HexSpaceDrawer.hexagons``, which iterates
        ``space.all_cells``. This is the same ordering the Matplotlib backend uses
        (``data.ravel()``).

        Args:
            data: The property layer values with shape ``(space.width, space.height)``.
            color: The Altair color encoding of the cell values.
            opacity: The fill opacity.
            chart_width: The width of the chart.
            chart_height: The height of the chart.

        Returns:
            An Altair chart of the filled hexagons for the property layer.
        """
        hexagons = self.space_drawer.hexagons
        xmin, xmax, ymin, ymax = self.space_drawer.get_viz_limits()
        values = data.ravel()

        rows = []
        for cell_id, (vertices, value) in enumerate(zip(hexagons, values)):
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
            # filled=True makes the color encoding fill each closed hexagon
            .mark_line(filled=True, stroke=None, fillOpacity=opacity)
            .encode(
                x=alt.X(
                    "x:Q",
                    scale=alt.Scale(domain=[xmin, xmax], zero=False),
                    axis=None,
                ),
                y=alt.Y(
                    "y:Q",
                    scale=alt.Scale(domain=[ymin, ymax], zero=False),
                    axis=None,
                ),
                color=color,
                detail="cell:N",
                order="order:Q",
            )
            .properties(width=chart_width, height=chart_height)
        )
