# noqa: D100
import contextlib
import copy
import functools
import os
import warnings
import weakref
from dataclasses import fields

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.artist import Artist
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    LogNorm,
    Normalize,
    is_color_like,
    to_rgba,
    to_rgba_array,
)
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from PIL import Image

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

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network
VoronoiGrid = mesa.discrete_space.VoronoiGrid


CORRECTION_FACTOR_MARKER_ZOOM = 0.01


@functools.lru_cache(maxsize=256)
def _is_marker_style(marker: str) -> bool:
    """Return whether Matplotlib accepts this string as a marker style."""
    try:
        MarkerStyle(marker)
    except ValueError:
        return False
    return True


def _is_usable_marker(marker) -> bool:
    """Return whether Matplotlib can draw this marker."""
    if not isinstance(marker, str) or _is_marker_style(marker):
        return True
    return os.path.isfile(marker)  # an image file


def _to_numpy_argument_array(key: str, value: list) -> np.ndarray:
    """Convert a per-agent argument list into a NumPy array for Matplotlib.

    It keeps the array-construction rules for "tricky" arguments in one place.

    Args:
        key: the argument name (e.g. "marker", "edgecolors", "s", "c", ...).
        value: the list of per-agent values collected for that argument, with
            exactly one entry per agent so positions stay aligned.

    Returns:
        A NumPy array suitable for passing to Matplotlib's scatter call.
    """
    if key == "marker":
        # Check each distinct marker once, not once per agent. Markers that
        # cannot be hashed (e.g. a list of vertices) skip the check.
        try:
            distinct = set(value)
        except TypeError:
            distinct = set()
            for marker in value:
                with contextlib.suppress(TypeError):
                    distinct.add(marker)
        unsupported = {m for m in distinct if not _is_usable_marker(m)}
        for marker in unsupported:
            warnings.warn(
                f"Marker '{marker}' is not supported in Matplotlib. "
                "Using 'o' as default.",
                UserWarning,
                stacklevel=2,
            )
        normalized = value
        if unsupported:
            normalized = []
            for marker in value:
                try:
                    normalized.append("o" if marker in unsupported else marker)
                except TypeError:
                    normalized.append(marker)
        arr = np.empty(len(value), dtype=object)
        arr[:] = normalized
        return arr

    if key == "edgecolors":
        if not any(edgecolor is not None for edgecolor in value):
            return np.asarray([])

        return _coerce_color_array(value)

    if key == "c":
        return _coerce_color_array(value)
    return np.asarray(value)


def _coerce_color_array(value: list) -> np.ndarray:
    """Try a normal array first; fall back to a manual 1D object array.

    Color-like argument lists can freely mix plain color-name strings, RGBA/RGB tuples,
    and (for edge colors) the "none" sentinel. When every entry has a consistent shape, and (for edgecolors) the "none" sentinel.
    When every entry has a consistent shape, we can use np.asarray() does the right thing on its own. When it doesn't
    e.g. a string next to a 4 tuple -- it raises ValueError, and we build the array by hand instead so each entry stays intact as one element.
    """
    try:
        return np.asarray(value)
    except ValueError:
        arr = np.empty(len(value), dtype=object)
        arr[:] = value
        return arr


class _ImageMarkers(Artist):
    """An image at many positions, resized once per drawing and not once per agent."""

    def __init__(self, image, zoom, positions):
        super().__init__()
        self.image = image
        self.zoom = zoom
        self.positions = positions

    def get_size(self):
        """Return the width and height of one marker in pixels."""
        # In points, as for the size of regular markers
        scale = self.zoom * self.get_figure(root=True).dpi / 72
        return tuple(max(1, round(side * scale)) for side in self.image.size)

    def draw(self, renderer):
        """Draw the image centered on each position."""
        if not self.get_visible():
            return
        size = np.array(self.get_size())
        # Vector formats such as SVG draw images at a higher resolution
        pixel_size = np.rint(size * renderer.get_image_magnification()).astype(int)
        resized = self.image.resize(pixel_size, Image.Resampling.LANCZOS)
        pixels = np.array(resized)[::-1]  # renderers start at the bottom row
        # Agg ignores the alpha of the graphics context for images
        if self.get_alpha() is not None:
            pixels[..., 3] = np.rint(pixels[..., 3] * self.get_alpha())

        gc = renderer.new_gc()
        self._set_gc_clip(gc)
        corners = self.axes.transData.transform(self.positions) - size / 2
        # Agg crashes on positions that aren't finite
        for x, y in np.rint(corners[np.isfinite(corners).all(axis=1)]):
            renderer.draw_image(gc, x, y, pixels)
        gc.restore()
        self.stale = False


class MatplotlibBackend(AbstractRenderer):
    """Matplotlib-based renderer for Mesa spaces.

    Provides visualization capabilities using Matplotlib for rendering
    space structures, agents, and property layers.
    """

    def __init__(self, space_drawer):
        """Initialize the Matplotlib backend.

        Args:
            space_drawer: An instance of a SpaceDrawer class that handles
                the drawing of the space structure.
        """
        super().__init__(space_drawer)

        self._active_colorbars = []
        self._axes_configured = False
        # What the draw methods added to the axes. Weak, so that artists removed
        # from the axes elsewhere can be freed.
        self._drawn_artists = weakref.WeakSet()

    def initialize_canvas(self, ax=None):
        """Initialize the matplotlib canvas.

        Args:
            ax (matplotlib.axes.Axes, optional): Existing axes to use.
                If None, creates new figure and axes.
        """
        if ax is None:
            fig = Figure(constrained_layout=True)
            ax = fig.add_subplot()
            self.fig = fig
        self.ax = ax
        self._axes_configured = False

    def _ensure_axes_configured(self):
        if not self._axes_configured:
            self.space_drawer.configure_matplotlib_axes(self.ax)
            self._axes_configured = True

    def clear(self):
        """Remove what this backend drew, keeping artists added by the user."""
        self._remove_colorbars()

        for artist in self.ax.get_children():
            if artist in self._drawn_artists:
                artist.remove()
        self._drawn_artists.clear()

    def _draw_colorbar(self, norm, cmap, label, uniform_color):
        """Draw a colorbar, in a single color if all values are equal."""
        ticks = None
        if norm.vmin == norm.vmax:
            # Colorbar expands equal limits in place, so give it its own norm.
            ticks = [norm.vmin]
            norm = Normalize(norm.vmin, norm.vmin)
            cmap = ListedColormap([uniform_color])
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = self.ax.get_figure().colorbar(
            mappable, ax=self.ax, label=label, ticks=ticks
        )
        self._active_colorbars.append(cbar)
        return cbar

    def _remove_colorbars(self):
        """Remove the colorbars and give the axes their space back."""
        for colorbar in self._active_colorbars:
            colorbar.remove()
        # Matplotlib only makes the axes smaller for a colorbar, and not larger again
        # when it is removed. The layout can't correct that if it runs out of space.
        if self._active_colorbars and (spec := self.ax.get_subplotspec()):
            self.ax.set_subplotspec(spec)
        self._active_colorbars.clear()

    def draw_structure(self, **kwargs):
        """Draw the space structure using matplotlib.

        Args:
            **kwargs: Additional arguments passed to the space drawer.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            The matplotlib axes with the drawn structure.
        """
        before = set(self.ax.get_children())
        ax = self.space_drawer.draw_matplotlib(self.ax, **kwargs)
        self._axes_configured = True
        self._drawn_artists.update(set(self.ax.get_children()) - before)
        return ax

    def collect_agent_data(self, space, agent_portrayal, default_size=None):
        """Collect plotting data for all agents in the space.

        Args:
            space: The Mesa space containing agents.
            agent_portrayal (Callable): Function that returns AgentPortrayalStyle for each agent.
            default_size (float, optional): Default marker size if not specified in portrayal.

        Returns:
            dict: Dictionary containing agent plotting data arrays.
        """
        # Initialize data collection arrays
        arguments = {
            "loc": [],
            "s": [],
            "c": [],
            "marker": [],
            "zorder": [],
            "alpha": [],
            "edgecolors": [],
            "linewidths": [],
        }
        # Import here to prevent circular imports
        from mesa.visualization.components import AgentPortrayalStyle  # noqa: PLC0415

        # Get default values from AgentPortrayalStyle
        style_fields = {f.name: f.default for f in fields(AgentPortrayalStyle)}
        class_default_size = style_fields.get("size")

        # Warn only once per call instead of once per agent
        tooltip_warned = False

        for agent in space.agents:
            aps = agent_portrayal(agent)
            if aps is None:
                continue  # a portrayal of None hides the agent

            if aps.tooltip is not None and not tooltip_warned:
                warnings.warn(
                    "The 'tooltip' attribute in AgentPortrayalStyle is "
                    "only supported by the Altair backend. "
                    "Tooltips will be ignored when using the Matplotlib backend.",
                    UserWarning,
                    stacklevel=2,
                )
                tooltip_warned = True

            # Determine final position without mutating aps in-place
            if aps.x is None or aps.y is None:
                agent_x, agent_y = self._get_agent_pos(agent, space)
                agent_x = aps.x if aps.x is not None else agent_x
                agent_y = aps.y if aps.y is not None else agent_y
            else:
                agent_x, agent_y = aps.x, aps.y

            # Collect agent data
            arguments["loc"].append((agent_x, agent_y))

            # Determine final size
            size_to_collect = aps.size if aps.size is not None else default_size
            if size_to_collect is None:
                size_to_collect = class_default_size

            alpha = aps.alpha if aps.alpha is not None else style_fields.get("alpha")
            color = aps.color
            arguments["s"].append(size_to_collect)
            arguments["c"].append(
                color
                if isinstance(color, int | float | np.number)
                else to_rgba("none" if color is None else color, alpha=alpha)
            )
            arguments["marker"].append(
                get_marker(
                    aps.marker if aps.marker is not None else style_fields.get("marker")
                )
            )
            arguments["zorder"].append(
                aps.zorder if aps.zorder is not None else style_fields.get("zorder")
            )
            arguments["alpha"].append(alpha)
            arguments["edgecolors"].append(
                to_rgba(aps.edgecolors, alpha=alpha)
                if aps.edgecolors is not None
                else None
            )
            arguments["linewidths"].append(
                aps.linewidths
                if aps.linewidths is not None
                else style_fields.get("linewidths")
            )

        return {
            key: _to_numpy_argument_array(key, value)
            for key, value in arguments.items()
        }

    def _get_zoom_factor(self, ax, img):
        """Calculate zoom factor only once and cache the result."""
        bbox = ax.get_window_extent().transformed(
            ax.get_figure().dpi_scale_trans.inverted()
        )
        # In points, because _ImageMarkers draws a pixel of the image as one point
        width, height = bbox.width * 72, bbox.height * 72

        xr = ax.get_xlim()
        yr = ax.get_ylim()

        x_points_per_data = width / (xr[1] - xr[0])
        y_points_per_data = height / (yr[1] - yr[0])

        zoom_x = (x_points_per_data / img.width) * CORRECTION_FACTOR_MARKER_ZOOM
        zoom_y = (y_points_per_data / img.height) * CORRECTION_FACTOR_MARKER_ZOOM

        return min(zoom_x, zoom_y)

    def draw_agents(self, arguments, **kwargs):
        """Draw agents on the backend's axes - optimized version.

        Args:
            arguments: Dictionary containing agent data arrays.
            **kwargs: Additional keyword arguments for customization.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            matplotlib.axes.Axes: The Matplotlib Axes with the agents drawn upon it.
        """
        title = kwargs.pop("title", None)
        xlabel = kwargs.pop("xlabel", None)
        ylabel = kwargs.pop("ylabel", None)
        colorbar = kwargs.pop("colorbar", False)
        colorbar_label = kwargs.pop("colorbar_label", None)

        # The chart size is Altair's, so it doesn't stop a switch of backend
        unused = [
            key
            for key in ("chart_width", "chart_height")
            if kwargs.pop(key, None) is not None
        ]
        if unused:
            warnings.warn(
                f"The following arguments are unused with the Matplotlib backend: "
                f"{', '.join(unused)}. They only apply with the Altair backend.",
                UserWarning,
                stacklevel=2,
            )

        if title is not None:
            self.ax.set_title(title)
        if xlabel is not None:
            self.ax.set_xlabel(xlabel)
        if ylabel is not None:
            self.ax.set_ylabel(ylabel)

        self._ensure_axes_configured()

        if arguments["loc"].size == 0:
            return None

        loc = arguments.pop("loc")
        loc_x, loc_y = loc[:, 0], loc[:, 1]
        # Matplotlib fits the view to the markers of a scatter plot, but not to images
        self.ax.update_datalim(loc)
        self.ax.autoscale_view()
        marker = arguments.pop("marker")
        zorder = arguments.pop("zorder")
        malpha = arguments["alpha"]
        msize = arguments["s"]

        # Validate edge arguments
        from mesa.visualization.components import AgentPortrayalStyle  # noqa: PLC0415

        default_linewidth = AgentPortrayalStyle.linewidths
        for entry in ["edgecolors", "linewidths"]:
            if len(arguments[entry]) == 0:
                arguments.pop(entry)
            elif entry in kwargs:
                if entry == "linewidths" and np.all(
                    arguments[entry] == default_linewidth
                ):
                    arguments.pop(entry)
                else:
                    raise ValueError(
                        f"{entry} is specified in agent portrayal and via plotting kwargs, "
                        "you can only use one or the other"
                    )

        # Cache for loaded images and their zoom factors
        image_cache = {}

        codes = {}
        ids = []
        for mark in marker:
            # Vertex sequences become hashable without changing their shape.
            key = (
                tuple(map(tuple, mark)) if isinstance(mark, list | np.ndarray) else mark
            )
            ids.append(codes.setdefault(key, len(codes)))

        marker_ids = np.asarray(ids, dtype=int)

        # Separate image and non-image markers while keeping codes' insertion order
        image_markers = []
        regular_markers = []

        for mark in codes:
            if isinstance(mark, str | os.PathLike) and os.path.isfile(mark):
                image_markers.append(mark)
            else:
                regular_markers.append(mark)

        image_ids = [codes[mark] for mark in image_markers]
        scatter_mask = ~np.isin(marker_ids, image_ids)

        numeric_color_norm = None
        numeric_color_map = None
        numeric_colorizer = kwargs.get("colorizer")
        colors = arguments["c"]
        # Only regular markers contribute to a numeric scale. Literal colors
        # remain unchanged, even when other agents use numeric colors.
        numeric_mask = scatter_mask.copy()
        if colors.ndim == 1 and colors.dtype.kind == "O":
            numeric_mask &= np.array(
                [isinstance(color, int | float | np.number) for color in colors]
            )
        elif colors.ndim != 1 or colors.dtype.kind not in "biuf":
            numeric_mask[:] = False
        precomputed_facecolors = colors.ndim == 2 and colors.shape[1] == 4
        if numeric_mask.any():
            numeric_values = colors[numeric_mask]
            if numeric_values.dtype.kind == "O":
                numeric_values = _coerce_color_array(numeric_values.tolist())
            numeric_color_norm = (
                numeric_colorizer.norm
                if numeric_colorizer is not None
                else kwargs.get("norm")
            )
            if isinstance(numeric_color_norm, Normalize):
                # A copy, so limits the user left open follow the agents in every frame
                numeric_color_norm = copy.deepcopy(numeric_color_norm)
                for limit in ("vmin", "vmax"):
                    given = getattr(numeric_color_norm, limit)
                    if given is not None:
                        kwargs[limit] = given
            else:
                numeric_color_norm = ScalarMappable(norm=numeric_color_norm).norm
            # Share the scale across groups; image colors do not contribute.
            numeric_color_norm.autoscale_None(np.ma.masked_invalid(numeric_values))
            # Start from the norm's own limits, because a norm such as LogNorm skips
            # colors it can't show. They are None without colors.
            numeric_color_norm.vmin, numeric_color_norm.vmax = (
                self._resolve_value_range(
                    np.array(
                        [numeric_color_norm.vmin, numeric_color_norm.vmax],
                        dtype=float,
                    ),
                    kwargs.get("vmin"),
                    kwargs.get("vmax"),
                )
            )
            # Widening below vmax by one can cross zero on a log scale.
            if (
                isinstance(numeric_color_norm, LogNorm)
                and kwargs.get("vmin") is None
                and kwargs.get("vmax") is not None
                and numeric_color_norm.vmin <= 0 < numeric_color_norm.vmax
            ):
                numeric_color_norm.vmin = numeric_color_norm.vmax / 2
            numeric_color_map = (
                numeric_colorizer.cmap
                if numeric_colorizer is not None
                else get_colormap(kwargs.get("cmap", "viridis"), "agents")
            )
            mapped = np.asarray(
                numeric_color_map(
                    numeric_color_norm(numeric_values),
                    alpha=arguments["alpha"][numeric_mask],
                )
            )
            mapped[~np.isfinite(numeric_values), 3] = 0
            rgba = np.zeros((len(colors), 4))
            rgba[numeric_mask] = mapped
            literal_mask = scatter_mask & ~numeric_mask
            if literal_mask.any():
                rgba[literal_mask] = to_rgba_array(colors[literal_mask].tolist())
            arguments["c"] = rgba
            precomputed_facecolors = True
            # The colors have already been mapped. Do not ask scatter to map
            # them a second time (it warns when cmap/norm accompany RGBA colors).
            for key in ("colorizer", "cmap", "norm", "vmin", "vmax"):
                kwargs.pop(key, None)
            if colorbar:
                uniform_color = (
                    mapped[np.argmax(np.isfinite(numeric_values))]
                    if numeric_color_norm.vmin == numeric_color_norm.vmax
                    else None
                )
                self._draw_colorbar(
                    numeric_color_norm,
                    numeric_color_map,
                    colorbar_label or "",
                    uniform_color,
                )
        elif colorbar:
            warnings.warn(
                "colorbar=True needs agent colors that are numbers, so no "
                "colorbar is drawn.",
                UserWarning,
                stacklevel=2,
            )

        if image_markers:
            # The size of an image depends on the final size of the axes, so the
            # colorbar has to be there already
            self.ax.get_figure().draw_without_rendering()

        # An artist only accepts properties it has a setter for, while
        # arguments such as cmap are meant for scatter
        image_kwargs = {
            key: value
            for key, value in kwargs.items()
            if callable(getattr(_ImageMarkers, f"set_{key}", None))
        }

        for mark in image_markers:
            if mark not in image_cache:
                image = Image.open(mark).convert("RGBA")
                base_zoom = self._get_zoom_factor(self.ax, image)
                image_cache[mark] = {
                    "image": image,
                    "base_zoom": base_zoom,
                }

            cache_entry = image_cache[mark]
            mask_marker = marker_ids == codes[mark]

            unique_sizes = np.unique(msize[mask_marker])

            for m_size in unique_sizes:
                zoom = cache_entry["base_zoom"] * m_size
                if zoom == 0:
                    continue
                size_marker_mask = mask_marker & (msize == m_size)

                unique_zorders = np.unique(zorder[size_marker_mask])
                unique_alphas = np.unique(malpha[size_marker_mask])

                for z_order in unique_zorders:
                    for m_alpha in unique_alphas:
                        final_mask = (
                            (zorder == z_order) & (malpha == m_alpha) & size_marker_mask
                        )
                        if not final_mask.any():
                            continue
                        markers = _ImageMarkers(
                            cache_entry["image"],
                            zoom,
                            loc[final_mask],
                        )
                        markers.set(
                            **image_kwargs | {"zorder": z_order, "alpha": m_alpha}
                        )
                        self._drawn_artists.add(self.ax.add_artist(markers))

        # scatter takes a single marker, so agents are drawn together and then each
        # gets the path of its own marker. It colors filled and unfilled markers
        # differently, so those stay apart.
        paths = {}
        marker_kinds = np.zeros(len(codes), dtype=int)
        kinds = {}
        for mark in regular_markers:
            style = mark if isinstance(mark, MarkerStyle) else MarkerStyle(mark)
            code = codes[mark]
            paths[code] = style.get_path().transformed(style.get_transform())
            kind = (style.is_filled(), style.get_fillstyle() == "none")
            marker_kinds[code] = kinds.setdefault(kind, len(kinds))
        distinct_markers = list(codes)

        for z_order in np.unique(zorder[scatter_mask]):
            for (filled, hollow), kind in kinds.items():
                mask = (
                    scatter_mask
                    & (zorder == z_order)
                    & (marker_kinds[marker_ids] == kind)
                )
                if not mask.any():
                    continue
                group_ids = marker_ids[mask]

                scatter_args = {k: v[mask] for k, v in arguments.items()}

                edges = scatter_args.get("edgecolors")
                if (
                    edges is not None
                    and edges.ndim == 1
                    and edges.dtype == object
                    and any(edge is None for edge in edges)
                ):
                    if all(edge is None for edge in edges):
                        scatter_args.pop("edgecolors")
                    elif filled and not hollow:
                        default = plt.rcParams["scatter.edgecolors"]
                        scatter_args["edgecolors"] = _coerce_color_array(
                            [
                                edge
                                if edge is not None
                                else (
                                    face
                                    if default == "face"
                                    else to_rgba(default, alpha=alpha)
                                )
                                for edge, face, alpha in zip(
                                    edges,
                                    scatter_args["c"],
                                    scatter_args["alpha"],
                                    strict=True,
                                )
                            ]
                        )
                    else:
                        scatter_args["edgecolors"] = _coerce_color_array(
                            ["none" if edge is None else edge for edge in edges]
                        )

                scatter_kwargs = kwargs.copy()
                if precomputed_facecolors:
                    # Apply per-agent opacity to a shared outline color too.
                    edgecolor = scatter_kwargs.get("edgecolors")
                    if (
                        edgecolor is not None
                        and is_color_like(edgecolor)
                        and not (
                            isinstance(edgecolor, str) and edgecolor.lower() == "none"
                        )
                    ):
                        rgba = to_rgba(edgecolor)
                        if np.any(scatter_args["alpha"] != rgba[3]):
                            scatter_kwargs["edgecolors"] = to_rgba_array(
                                np.asarray([rgba]),
                                alpha=scatter_args["alpha"],
                            )
                    scatter_args.pop("alpha")
                    for key in ("alpha", "colorizer", "cmap", "norm", "vmin", "vmax"):
                        scatter_kwargs.pop(key, None)

                collection = self.ax.scatter(
                    loc_x[mask],
                    loc_y[mask],
                    marker=distinct_markers[group_ids[0]],
                    zorder=z_order,
                    **scatter_args,
                    **scatter_kwargs,
                )
                self._drawn_artists.add(collection)
                if (group_ids != group_ids[0]).any():
                    collection.set_paths([paths[code] for code in group_ids])
                if numeric_color_norm is not None:
                    collection.set_cmap(numeric_color_map)
                    collection.set_norm(numeric_color_norm)

        return self.ax

    def draw_property_layer(
        self, space, property_layers, property_layer_portrayal, node_size=300
    ):
        """Draw property layers using matplotlib backend.

        Args:
            space: The Mesa space object.
            property_layers (dict): Dictionary of property layers to visualize.
            property_layer_portrayal (Callable): Function that returns PropertyLayerStyle.
            node_size: The size of the nodes of a network.

        Returns:
            tuple: (matplotlib.axes.Axes, colorbar), where colorbar is None if no
            property layer is drawn or no colorbar is created.
        """
        if not isinstance(space, OrthogonalGrid | HexGrid | VoronoiGrid | Network):
            raise NotImplementedError(
                f"Property Layer visualization not implemented for {type(space)}"
            )

        self._ensure_axes_configured()

        cbar = None
        is_first = True
        # Draw each layer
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
                    f"Layer {layer_name} dimensions ({data.shape}) "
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

            # Set up colormap
            if color:
                rgba_color = to_rgba(color)
                cmap = LinearSegmentedColormap.from_list(
                    layer_name,
                    [(*rgba_color[:3], 0), (*rgba_color[:3], rgba_color[3] * alpha)],
                )
            elif colormap:
                cmap = get_colormap(colormap, layer_name)
            else:
                raise ValueError(
                    f"Property Layer {layer_name} must include 'color' or 'colormap'"
                )

            # Draw based on space type
            if isinstance(space, OrthogonalGrid):
                if color:
                    data = data.T
                    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
                    normalized_data = np.where(np.isfinite(data), norm(data), 0.0)
                    rgba_data = np.full((*data.shape, 4), rgba_color)
                    rgba_data[..., 3] *= normalized_data * alpha
                    rgba_data = np.clip(rgba_data, 0, 1)
                    image = self.ax.imshow(rgba_data, origin="lower")
                else:
                    image = self.ax.imshow(
                        data.T,
                        cmap=cmap,
                        alpha=alpha,
                        vmin=vmin,
                        vmax=vmax,
                        origin="lower",
                    )
                self._drawn_artists.add(image)
            else:
                norm = Normalize(vmin=vmin, vmax=vmax)
                # one value per cell, in the order of space.all_cells
                colors = data.ravel()

                if color:
                    normalized_colors = np.where(np.isfinite(colors), norm(colors), 0.0)
                    normalized_colors = np.clip(normalized_colors, 0, 1)
                    rgba_colors = np.full((len(colors), 4), rgba_color)
                    rgba_colors[:, 3] *= normalized_colors * alpha
                else:
                    rgba_colors = cmap(norm(np.ma.masked_invalid(colors)))
                    rgba_colors[..., 3] *= alpha

                if isinstance(space, Network):
                    positions = list(self.space_drawer.pos.values())
                    draw_nodes = functools.partial(
                        self.ax.scatter,
                        [position[0] for position in positions],
                        [position[1] for position in positions],
                        s=node_size,
                        edgecolors="gray",  # keeps a node with a light color visible
                        linewidths=1,
                        zorder=0.75,  # on top of the nodes, and below the agents
                    )
                    if is_first:
                        # so the default color of the nodes doesn't shine through
                        blank = draw_nodes(facecolors=[self.ax.get_facecolor()])
                        self._drawn_artists.add(blank)
                    collection = draw_nodes(facecolors=rgba_colors)
                else:
                    collection = self.ax.add_collection(
                        PolyCollection(
                            self._get_cell_polygons(), facecolors=rgba_colors, zorder=-1
                        )
                    )
                self._drawn_artists.add(collection)
            is_first = False

            # Add colorbar if requested
            if portrayal.colorbar:
                label = portrayal.colorbar_label
                cbar = self._draw_colorbar(
                    Normalize(vmin=vmin, vmax=vmax),
                    cmap,
                    layer_name if label is None else label,
                    cmap(0.0),
                )
        return self.ax, cbar
