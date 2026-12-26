"""Space rendering module for Mesa visualizations.

This module provides functionality to render Mesa model spaces with different
backends, supporting various space types and visualization components.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

    from mesa.visualization.components import PropertyLayerStyle

import altair as alt
import pandas as pd

import mesa
from mesa.discrete_space import (
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
    VoronoiGrid,
)
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.visualization.backends import AltairBackend, MatplotlibBackend
from mesa.visualization.space_drawers import (
    ContinuousSpaceDrawer,
    HexSpaceDrawer,
    NetworkSpaceDrawer,
    OrthogonalSpaceDrawer,
    VoronoiSpaceDrawer,
)

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network


class SpaceRenderer:
    """Renders Mesa spaces using different visualization backends.

    Supports multiple space types and backends for flexible visualization
    of agent-based models.

    The renderer captures the model's space during initialization. If the
    model's grid or space is replaced afterward, the renderer will continue
    using the originally captured space. Create a new SpaceRenderer instance
    to render the replacement space. In SolaraViz this isn't needed, because it
    looks up the space again every time it draws.
    """

    def __init__(
        self,
        model: mesa.Model,
        backend: Literal["matplotlib", "altair"] | None = "matplotlib",
        *,
        space: str | None = None,
    ):
        """Initialize the space renderer.

        Args:
            model (mesa.Model): The Mesa model to render.
            backend (Literal["matplotlib", "altair"] | None): The visualization backend to use.
            space: The name of the model attribute with the space to draw, such as
                "city" for model.city. By default model.grid, or else model.space.
        """
        self.space_name = space
        self.space = self._find_space(model)

        self.space_drawer = self._get_space_drawer()

        self.space_mesh = None
        self._structure_enabled = False
        self.agent_mesh = None
        self.property_layer_mesh = None

        self.draw_agent_kwargs = {}
        self.draw_space_kwargs = {}

        self.agent_portrayal = None
        self.property_layer_portrayal = None

        self.post_process_func = None

        self.backend = backend

        if backend == "matplotlib":
            self.backend_renderer = MatplotlibBackend(
                self.space_drawer,
            )
        elif backend == "altair":
            self.backend_renderer = AltairBackend(
                self.space_drawer,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.backend_renderer.initialize_canvas()

    def _find_space(self, model: mesa.Model):
        """Return the space of the model to draw."""
        if self.space_name is not None:
            return getattr(model, self.space_name)
        return getattr(model, "grid", getattr(model, "space", None))

    def _get_space_drawer(self):
        """Get appropriate space drawer based on space type.

        Returns:
            Space drawer instance for the model's space type.

        Raises:
            ValueError: If the space type is not supported.
        """
        if isinstance(self.space, HexGrid):
            return HexSpaceDrawer(self.space)
        elif isinstance(self.space, OrthogonalGrid):
            return OrthogonalSpaceDrawer(self.space)
        elif isinstance(
            self.space,
            mesa.experimental.continuous_space.ContinuousSpace,
        ):
            return ContinuousSpaceDrawer(self.space)
        elif isinstance(self.space, VoronoiGrid):
            return VoronoiSpaceDrawer(self.space)
        elif isinstance(self.space, Network):
            return NetworkSpaceDrawer(self.space)
        raise ValueError(
            f"Unsupported space type: {type(self.space).__name__}. "
            "Supported types are OrthogonalGrid, HexGrid, ContinuousSpace, VoronoiGrid, and Network."
        )

    def _update_space_drawer(self):
        """Make a new drawer if the old one may not fit the space anymore.

        After a reset, the model has another space, which can have another size. The
        drawer of a network reads the positions of the nodes when it's made, and nodes
        can be added, removed or replaced during a run.
        """
        if isinstance(self.space, Network) or self.space_drawer.space is not self.space:
            self.space_drawer = self._get_space_drawer()
            self.backend_renderer.space_drawer = self.space_drawer

    def _map_coordinates(self, arguments):
        """Map agent coordinates to appropriate space coordinates.

        Args:
            arguments (dict): Dictionary containing agent data with coordinates.

        Returns:
            dict: Dictionary with mapped coordinates appropriate for the space type.
        """
        mapped_arguments = arguments.copy()

        if isinstance(
            self.space,
            OrthogonalGrid | HexGrid | VoronoiGrid | ContinuousSpace | Network,
        ):
            # Agent positions come from _get_agent_pos: cell.coordinate for orthogonal
            # grids, which are drawn in cell coordinates, and cell.position (or
            # agent.position) for the other spaces. HexGrid stores the hexagon centre
            # there, the same point the drawer uses.
            mapped_arguments["loc"] = arguments["loc"].astype(float)

        return mapped_arguments

    def setup_structure(self, **kwargs) -> SpaceRenderer:
        """Setup the space structure without drawing.

        Args:
            **kwargs: Additional keyword arguments for the setup function. For ContinuousSpace,
                you may pass ``viz_dims=(i, j)`` to select which two dimensions are projected
                to x/y.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            SpaceRenderer: The current instance for method chaining.
        """
        if self.backend == "altair":
            for side in ("width", "height"):
                if isinstance(kwargs.get(side), (int, float)):
                    key = f"chart_{side}"
                    value = kwargs.pop(side)
                    if kwargs.get(key) is not None and kwargs[key] != value:
                        raise ValueError(f"{side} and {key} must be the same.")
                    kwargs[key] = value
        self.draw_space_kwargs = kwargs
        self._structure_enabled = True
        self.space_mesh = None

        return self

    def setup_agents(
        self,
        agent_portrayal: Callable,
        *,
        cmap: str | list | Colormap | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        colorbar: bool = False,
        colorbar_label: str | None = None,
        **kwargs,
    ) -> SpaceRenderer:
        """Setup agents on the space without drawing.

        cmap, vmin and vmax set the color scale of agents whose color is a number,
        and colorbar shows that scale next to the space, in both backends.

        Args:
            agent_portrayal (Callable): Function that takes an agent and returns AgentPortrayalStyle,
                or None to leave the agent out of the drawing.
            cmap: Colormap for agents whose color is a number, as a name, a list
                of colors or a Matplotlib Colormap. Defaults to "viridis".
            vmin: The value drawn in the first color of cmap. Defaults to the
                lowest agent color.
            vmax: The value drawn in the last color of cmap. Defaults to the
                highest agent color.
            colorbar: Whether to show a colorbar for the agents' colors. It is
                only drawn when at least one agent has a numeric color.
            colorbar_label: The label of the colorbar.
            **kwargs: Additional keyword arguments for the setup function.
            Checkout respective `SpaceDrawer` class on details how to pass **kwargs.

        Returns:
            SpaceRenderer: The current instance for method chaining.

        Raises:
            ValueError: If both vmin and vmax are given and vmin is greater than vmax,
                or if colorbar_label is given without colorbar.
        """
        if vmin is not None and vmax is not None and vmin > vmax:
            raise ValueError(
                f"vmin ({vmin}) must be less than or equal to vmax ({vmax})"
            )
        if colorbar_label is not None and not colorbar:
            raise ValueError("colorbar_label needs colorbar=True")

        color_scale = {"cmap": cmap, "vmin": vmin, "vmax": vmax}
        kwargs.update({k: v for k, v in color_scale.items() if v is not None})
        if colorbar:
            kwargs.update(colorbar=True, colorbar_label=colorbar_label)

        self.agent_portrayal = agent_portrayal
        self.draw_agent_kwargs = kwargs
        self.agent_mesh = None

        return self

    def setup_property_layer(
        self, property_layer_portrayal: Callable | dict | PropertyLayerStyle
    ) -> SpaceRenderer:
        """Setup property layers on the space without drawing.

        A layer fills the cells of a grid or a VoronoiGrid, and colors the nodes of a
        Network.

        Args:
            property_layer_portrayal (Callable | dict | PropertyLayerStyle): A PropertyLayerStyle,
                a function that produces a PropertyLayerStyle instance, or a dictionary specifying portrayal parameters.

        Returns:
            SpaceRenderer: The current instance for method chaining.
        """
        self.property_layer_portrayal = property_layer_portrayal
        self.property_layer_mesh = None

        return self

    def _get_altair_chart_size(self):
        """Chart size for the Altair backend, or no arguments for other backends.

        A chart_width or chart_height given to setup_structure or setup_agents is
        used for every layer. If only one of the two is given, the other is
        derived from the proportions of the space. Altair can only layer charts
        that have the same size.

        Raises:
            ValueError: If setup_structure and setup_agents get different sizes.
        """
        if self.backend != "altair":
            return {}
        width, height = self.space_drawer.get_chart_size()
        given = {}
        for key in ("chart_width", "chart_height"):
            values = {
                kwargs[key]
                for kwargs in (self.draw_space_kwargs, self.draw_agent_kwargs)
                if kwargs.get(key) is not None
            }
            if len(values) > 1:
                raise ValueError(
                    f"setup_structure and setup_agents got different values for "
                    f"{key}: {sorted(values)}. They must be the same."
                )
            if values:
                given[key] = values.pop()
        if self.space_drawer.keeps_aspect:
            if "chart_width" in given and "chart_height" not in given:
                given["chart_height"] = round(given["chart_width"] * height / width)
            elif "chart_height" in given and "chart_width" not in given:
                given["chart_width"] = round(given["chart_height"] * width / height)
        return {"chart_width": width, "chart_height": height, **given}

    def draw_structure(self, **kwargs):
        """Draw the space structure.

        Args:
            **kwargs: (Deprecated) Additional keyword arguments for drawing.
                    Use setup_structure() instead.

        Returns:
            The visual representation of the space structure.
        """
        if kwargs:
            warnings.warn(
                "Passing kwargs to draw_structure() is deprecated. "
                "Use setup_structure(**kwargs) before calling draw_structure().",
                PendingDeprecationWarning,
                stacklevel=2,
            )
            self.setup_structure(**(self.draw_space_kwargs | kwargs))

        self._update_space_drawer()
        self.space_mesh = self.backend_renderer.draw_structure(
            **{**self._get_altair_chart_size(), **self.draw_space_kwargs}
        )
        self._structure_enabled = True
        return self.space_mesh

    def draw_agents(self, agent_portrayal=None, **kwargs):
        """Draw agents on the space.

        Args:
            agent_portrayal: (Deprecated) Function that takes an agent and returns AgentPortrayalStyle.
                            Use setup_agents() instead.
            **kwargs: (Deprecated) Additional keyword arguments for drawing.

        Returns:
            The visual representation of the agents.
        """
        if agent_portrayal is not None:
            warnings.warn(
                "Passing agent_portrayal to draw_agents() is deprecated and will be removed in Mesa 4.0. "
                "Use setup_agents(agent_portrayal, **kwargs) before calling draw_agents()."
                "See https://mesa.readthedocs.io/latest/migration_guide.html#passing-portrayal-arguments-to-draw-methods",
                FutureWarning,
                stacklevel=2,
            )
            self.agent_portrayal = agent_portrayal
        if kwargs:
            warnings.warn(
                "Passing kwargs to draw_agents() is deprecated. "
                "Use setup_agents(**kwargs) before calling draw_agents().",
                PendingDeprecationWarning,
                stacklevel=2,
            )
            self.draw_agent_kwargs.update(kwargs)

        self._update_space_drawer()

        # setup_structure() only stores viz_dims; the drawer applies it when the
        # structure is drawn. Apply it here too so draw_agents() projects onto
        # the configured dimensions even when draw_structure() was not called.
        viz_dims = self.draw_space_kwargs.get("viz_dims")
        if viz_dims is not None and hasattr(self.space_drawer, "set_viz_dims"):
            self.space_drawer.set_viz_dims(viz_dims)

        # Prepare data for agent plotting
        arguments = self.backend_renderer.collect_agent_data(
            self.space, self.agent_portrayal, default_size=self.space_drawer.s_default
        )
        arguments = self._map_coordinates(arguments)

        self.agent_mesh = self.backend_renderer.draw_agents(
            arguments, **{**self._get_altair_chart_size(), **self.draw_agent_kwargs}
        )
        return self.agent_mesh

    def draw_property_layer(self, property_layer_portrayal=None):
        """Draw property layers on the space.

        Args:
            property_layer_portrayal: (Deprecated) A PropertyLayerStyle, a function that produces
            a PropertyLayerStyle instance, or a dictionary specifying portrayal parameters.
            Use setup_property_layer() instead.

        Returns:
            The visual representation of the property layers.

        Raises:
            Exception: If no property layers are found on the space.
        """
        if property_layer_portrayal is not None:
            warnings.warn(
                "Passing property_layer_portrayal to draw_property_layer() is deprecated and will be removed in Mesa 4.0. "
                "Use setup_property_layer(property_layer_portrayal) before calling draw_property_layer()."
                "See https://mesa.readthedocs.io/latest/migration_guide.html#passing-portrayal-arguments-to-draw-methods",
                FutureWarning,
                stacklevel=2,
            )
            self.property_layer_portrayal = property_layer_portrayal

        # Import here to avoid circular imports
        from mesa.visualization.components import PropertyLayerStyle  # noqa: PLC0415

        def _dict_to_callable(portrayal_dict):
            """Convert legacy dict portrayal to callable.

            Args:
                portrayal_dict (dict): Dictionary with portrayal parameters.

            Returns:
                Callable: Function that returns PropertyLayerStyle.
            """

            def style_callable(layer_object):
                layer_name = layer_object
                params = portrayal_dict.get(layer_name)

                warnings.warn(
                    (
                        "The property_layer_portrayal dict is deprecated and will be removed in Mesa 4.0. "
                        "Please use a callable that returns a PropertyLayerStyle instance instead. "
                        "For more information, refer to the migration guide: "
                        "https://mesa.readthedocs.io/latest/migration_guide.html#defining-portrayal-components"
                    ),
                    FutureWarning,
                    stacklevel=2,
                )

                if params is None:
                    return None

                return PropertyLayerStyle(
                    color=params.get("color"),
                    colormap=params.get("colormap"),
                    alpha=params.get("alpha", PropertyLayerStyle.alpha),
                    vmin=params.get("vmin"),
                    vmax=params.get("vmax"),
                    colorbar=params.get("colorbar", PropertyLayerStyle.colorbar),
                )

            return style_callable

        property_layers = self.space.property_layers

        # Convert portrayal to callable if needed
        if isinstance(self.property_layer_portrayal, dict):
            self.property_layer_portrayal = _dict_to_callable(
                self.property_layer_portrayal
            )
        elif isinstance(self.property_layer_portrayal, PropertyLayerStyle):
            # Capture the style instance to avoid circular reference
            style = self.property_layer_portrayal
            self.property_layer_portrayal = lambda _: style
        # else: already a callable, use as-is

        number_of_props = sum([1 for layer in property_layers if layer != "empty"])
        if number_of_props < 1:
            raise Exception("No property layers were found on the space.")

        self._update_space_drawer()
        kwargs = self._get_altair_chart_size()
        if isinstance(self.space, Network):
            # A layer colors the nodes, so it has the size of the nodes
            size = "size" if self.backend == "altair" else "node_size"
            node_kwargs = self.draw_space_kwargs.get("node_kwargs", {})
            if size in node_kwargs:
                kwargs["node_size"] = node_kwargs[size]
        self.property_layer_mesh = self.backend_renderer.draw_property_layer(
            self.space, property_layers, self.property_layer_portrayal, **kwargs
        )
        return self.property_layer_mesh

    def _stack_charts(self, structure, property_layers, agents) -> list:
        """Return the Altair charts that exist, from the bottom to the top."""
        charts = [property_layers, structure, agents]
        if isinstance(self.space, Network):
            charts = [structure, property_layers, agents]  # a layer colors the nodes
        return [chart for chart in charts if chart]

    def render(self, agent_portrayal=None, property_layer_portrayal=None, **kwargs):
        """Render the complete space with structure, agents, and property layers.

        Calling it again shows the current state of the model. The space is drawn again, so axis limits set by the user are reset.

        Args:
            agent_portrayal: (Deprecated) Function for agent portrayal. Use setup_agents() instead.
            property_layer_portrayal: (Deprecated) Function for property layer portrayal. Use setup_property_layer() instead.
            **kwargs: (Deprecated) Additional keyword arguments.
        """
        if (
            agent_portrayal is not None
            or property_layer_portrayal is not None
            or kwargs
        ):
            warnings.warn(
                "Passing parameters to render() is deprecated. "
                "Use setup_structure(), setup_agents(), and setup_property_layer() before calling render().",
                PendingDeprecationWarning,
                stacklevel=2,
            )
            if agent_portrayal is not None:
                self.agent_portrayal = agent_portrayal
            if property_layer_portrayal is not None:
                self.property_layer_portrayal = property_layer_portrayal

            deprecated_kwargs_map = {
                "space_kwargs": self.draw_space_kwargs,
                "agent_kwargs": self.draw_agent_kwargs,
            }
            for key, target_dict in deprecated_kwargs_map.items():
                if key in kwargs:
                    value = kwargs.pop(key)
                    if isinstance(value, dict):
                        target_dict.update(value)

            # Update with any remaining kwargs (now that the dangerous ones are removed)
            self.draw_space_kwargs.update(kwargs)

        if self.backend == "matplotlib":
            # Artists keep the data they were drawn with, so draw everything again.
            # Altair charts are already rebuilt from the model by canvas.
            self.backend_renderer.clear()
            self.space_mesh = self.agent_mesh = self.property_layer_mesh = None

        if self.space_mesh is None:
            self.draw_structure()
        if self.agent_mesh is None and self.agent_portrayal is not None:
            self.draw_agents()
        if (
            self.property_layer_mesh is None
            and self.property_layer_portrayal is not None
        ):
            self.draw_property_layer()

        return self

    @property
    def canvas(self):
        """Get the current canvas object.

        Returns:
            The backend-specific canvas object.
        """
        if self.backend == "matplotlib":
            ax = self.backend_renderer.ax
            if ax is None:
                self.backend_renderer.initialize_canvas()
            return ax

        elif self.backend == "altair":
            structure = self.space_mesh if self.space_mesh else None
            agents = self.agent_mesh if self.agent_mesh else None
            # The Altair backend returns the property layers as one chart, with
            # the legend already part of it, so there is no separate colorbar.
            prop_layers = self.property_layer_mesh if self.property_layer_mesh else None

            if self._structure_enabled:
                structure = self.draw_structure()
            if self.agent_portrayal is not None:
                agents = self.draw_agents()
            if self.property_layer_portrayal is not None:
                prop_layers = self.draw_property_layer()

            spatial_charts_list = self._stack_charts(structure, prop_layers, agents)

            final_chart = None
            if spatial_charts_list:
                final_chart = (
                    spatial_charts_list[0]
                    if len(spatial_charts_list) == 1
                    else alt.layer(*spatial_charts_list)
                )

            if final_chart is None:
                # If no charts are available, return an empty chart
                final_chart = (
                    alt.Chart(pd.DataFrame())
                    .mark_point()
                    .properties(width=450, height=350)
                )

            final_chart = final_chart.configure_view(stroke="black", strokeWidth=1.5)

            return final_chart

    @property
    def post_process(self):
        """Get the current post-processing function.

        Returns:
            Callable | None: The post-processing function, or None if not set.
        """
        return self.post_process_func

    @post_process.setter
    def post_process(self, func: Callable | None):
        """Set the post-processing function.

        Args:
            func (Callable | None): Function to apply post-processing to the canvas.
                With the Matplotlib backend, the callable receives an Axes
                object and modifies it in place; its return value is ignored.
                With the Altair backend, the callable receives a chart and
                must return the resulting chart.
        """
        self.post_process_func = func
