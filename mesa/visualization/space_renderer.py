"""Space rendering module for Mesa visualizations.

This module provides functionality to render Mesa model spaces with different
backends, supporting various space types and visualization components.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from types import SimpleNamespace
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
from mesa.experimental.data_collection import Recorder
from mesa.visualization.backends import AltairBackend, MatplotlibBackend
from mesa.visualization.space_drawers import (
    ContinuousSpaceDrawer,
    HexSpaceDrawer,
    NetworkSpaceDrawer,
    OrthogonalSpaceDrawer,
    VoronoiSpaceDrawer,
)
from mesa.visualization.space_snapshot import AgentRow, DrawnAgents, DrawnLayers
from mesa.visualization.utils import _POINTS_TO_PIXELS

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
        self.agent_attributes = None
        self.property_layer_portrayal = None

        self.post_process_func = None

        # The recorded agents and layers to draw, or None to draw the model as it is now
        self.snapshot = None
        self._recorder = None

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
        space = getattr(model, "grid", getattr(model, "space", None))
        if space is None:
            raise ValueError(
                f"Found no space in `grid` or `space` of {type(model).__name__}. To draw "
                "a space with another name, such as model.city, use "
                'SpaceRenderer(model, space="city"). SolaraViz takes it as `renderer`.'
            )
        return space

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
        """Make sure the drawer fits the space and the configured dimensions.

        After a reset, the model has another space, which can have another size. The
        drawer of a network reads the positions of the nodes when it's made, and nodes
        can be added, removed or replaced during a run.
        """
        if isinstance(self.space, Network) or self.space_drawer.space is not self.space:
            self.space_drawer = self._get_space_drawer()
            self.backend_renderer.space_drawer = self.space_drawer

        # setup_structure() only stores viz_dims. Apply it before anything is drawn,
        # because the size of the chart and the agents' positions depend on it.
        viz_dims = self.draw_space_kwargs.get("viz_dims")
        if viz_dims is not None and hasattr(self.space_drawer, "set_viz_dims"):
            self.space_drawer.set_viz_dims(viz_dims)

    def start_recording(self, model: mesa.Model):
        """Record the agents and layers of a model, if that wasn't started before.

        This does nothing if `setup_agents` didn't get attributes, because the portrayal
        then needs the agents themselves.

        Args:
            model: The model to draw.
        """
        # After a reset, the model has another space
        self.space = self._find_space(model)
        if self.agent_portrayal is not None and self.agent_attributes is None:
            return
        if self._recorder is not None and self._recorder.model is model:
            return
        self._recorder = Recorder(model, window_size=1)
        number = len(list(model.states))  # another renderer can use this model too
        if self.agent_portrayal is not None:
            self._record("agents", self._create_agents_state(f"_agents_{number}"))
        if self.property_layer_portrayal is not None:
            self._record("layers", DrawnLayers(f"_layers_{number}", self.space))

    def use_last_snapshot(self, model: mesa.Model):
        """Draw what was recorded last, instead of the model as it is now.

        A ``Recorder`` stores a time when the model leaves it, also for the plots. So
        there is no snapshot until the first step, and the model is drawn as it is now.

        Args:
            model: The model to draw.
        """
        self.start_recording(model)
        self.snapshot = None
        if self._recorder is None:
            return
        snapshot = {}
        for name, details in self._recorder.summary()["datasets_detail"].items():
            if details["last_recorded"] is None:
                return
            table = self._recorder.datasets[name].to_arrow()
            # A snapshot without agents isn't stored, so these are from before that
            if table.num_rows and table["time"][0].as_py() < details["last_recorded"]:
                table = table.slice(0, 0)
            snapshot[name] = table
        self.snapshot = snapshot

    def _record(self, name, state):
        """Add the state to the model, and record it."""
        self._recorder.model.states.add_state(state)
        self._recorder.record(state, name=name)

    def _create_agents_state(self, name="agents"):
        """Return a state with where and how to draw each agent."""
        self._update_space_drawer()
        viz_dims = getattr(self.space_drawer, "viz_dims", None)
        return DrawnAgents(name, self.space, self.agent_attributes, viz_dims)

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
        self.draw_space_kwargs = self._resolve_chart_size(kwargs)
        self._structure_enabled = True
        self.space_mesh = None

        return self

    def setup_agents(
        self,
        agent_portrayal: Callable,
        attributes: str | Iterable[str] | None = None,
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
            attributes: The names of the agent attributes that the portrayal uses, such
                as "wealth" or ["wealth", "happy"]. The portrayal then gets a row of a
                snapshot instead of the agent, with these attributes, ``x``, ``y``, and
                the name of its class as ``agent_type``. If the portrayal uses an
                attribute that the agent doesn't have, it gets an error, as with the agent
                itself. An Enum is stored as its name. `SolaraViz` can then draw the space
                at the same moment as the plots. Without names, the portrayal gets the
                agent itself.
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
                if colorbar_label is given without colorbar, or if attributes has a
                name that every row already has.
        """
        if vmin is not None and vmax is not None and vmin > vmax:
            raise ValueError(
                f"vmin ({vmin}) must be less than or equal to vmax ({vmax})"
            )
        if colorbar_label is not None and not colorbar:
            raise ValueError("colorbar_label needs colorbar=True")
        if attributes is not None:
            attributes = [attributes] if isinstance(attributes, str) else [*attributes]
            for name in ("time", "x", "y", "agent_type"):
                if name in attributes:
                    raise ValueError(
                        f"The attributes can't include {name!r}, because every row of "
                        "the snapshot already has a time, x, y and agent_type. If your "
                        f"agent has another {name!r}, add a property with a different "
                        "name to it."
                    )

        color_scale = {"cmap": cmap, "vmin": vmin, "vmax": vmax}
        kwargs.update({k: v for k, v in color_scale.items() if v is not None})
        if colorbar:
            kwargs.update(colorbar=True, colorbar_label=colorbar_label)

        self.agent_portrayal = agent_portrayal
        self.agent_attributes = attributes
        # A new recorder has to record these attributes. The old one stops by itself,
        # because the model only has a weak reference to it.
        self._recorder = None
        self.draw_agent_kwargs = self._resolve_chart_size(kwargs)
        self.agent_mesh = None

        return self

    def setup_property_layer(
        self, property_layer_portrayal: Callable | PropertyLayerStyle
    ) -> SpaceRenderer:
        """Setup property layers on the space without drawing.

        A layer fills the cells of a grid or a VoronoiGrid, and colors the nodes of a
        Network.

        Args:
            property_layer_portrayal (Callable | PropertyLayerStyle): A PropertyLayerStyle,
                or a function that produces a PropertyLayerStyle instance.

        Returns:
            SpaceRenderer: The current instance for method chaining.
        """
        self.property_layer_portrayal = property_layer_portrayal
        self._recorder = None
        self.property_layer_mesh = None

        return self

    @staticmethod
    def _resolve_chart_size(kwargs: dict) -> dict:
        """Rename width and height to chart_width and chart_height, and drop None.

        A size of None means the same as leaving it out. Matplotlib ignores the
        chart size with a warning.
        """
        for side in ("width", "height"):
            key = f"chart_{side}"
            values = {kwargs.pop(name, None) for name in (side, key)} - {None}
            if len(values) > 1:
                raise ValueError(f"{side} and {key} must be the same.")
            if values:
                kwargs[key] = values.pop()
        return kwargs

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
                    f"{key}: {sorted(values, key=repr)}. They must be the same."
                )
            if values:
                given[key] = values.pop()
        if self.space_drawer.keeps_aspect:
            if (
                isinstance(given.get("chart_width"), (int, float))
                and "chart_height" not in given
            ):
                given["chart_height"] = round(given["chart_width"] * height / width)
            elif (
                isinstance(given.get("chart_height"), (int, float))
                and "chart_width" not in given
            ):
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

    def draw_agents(self, **kwargs):
        """Draw agents on the space.

        Args:
            **kwargs: (Deprecated) Additional keyword arguments for drawing.

        Returns:
            The visual representation of the agents.
        """
        if kwargs:
            warnings.warn(
                "Passing kwargs to draw_agents() is deprecated. "
                "Use setup_agents(**kwargs) before calling draw_agents().",
                PendingDeprecationWarning,
                stacklevel=2,
            )
            self.draw_agent_kwargs.update(kwargs)

        self._update_space_drawer()

        # Prepare data for agent plotting
        space = self.space
        if self.agent_attributes is not None:
            space = SimpleNamespace(agents=self._get_agent_rows())
        arguments = self.backend_renderer.collect_agent_data(
            space, self.agent_portrayal, default_size=self.space_drawer.s_default
        )
        arguments = self._map_coordinates(arguments)

        self.agent_mesh = self.backend_renderer.draw_agents(
            arguments, **{**self._get_altair_chart_size(), **self.draw_agent_kwargs}
        )
        return self.agent_mesh

    def _get_agent_rows(self) -> list[AgentRow]:
        """Return the recorded agents, or a new snapshot of them."""
        if self.snapshot is None:
            time = next((agent.model.time for agent in self.space.agents), 0.0)
            rows = self._create_agents_state().take_snapshot(time)
        else:
            rows = self.snapshot["agents"]
        agents = []
        for row in rows.to_pylist():
            # So the portrayal gets an error, as it does from the agent itself
            for name in row.pop("_missing").split():
                del row[name]
            agents.append(AgentRow(**row))
        return agents

    def draw_property_layer(self):
        """Draw property layers on the space.

        Returns:
            The visual representation of the property layers.

        Raises:
            Exception: If no property layers are found on the space.
        """
        # Import here to avoid circular imports
        from mesa.visualization.components import PropertyLayerStyle  # noqa: PLC0415

        property_layers = self.space.property_layers

        # Convert portrayal to callable if needed
        if isinstance(self.property_layer_portrayal, PropertyLayerStyle):
            # Capture the style instance to avoid circular reference
            style = self.property_layer_portrayal
            self.property_layer_portrayal = lambda _: style
        # else: already a callable, use as-is

        number_of_props = sum([1 for layer in property_layers if layer != "empty"])
        if number_of_props < 1:
            raise Exception("No property layers were found on the space.")

        self._update_space_drawer()
        if self.snapshot is not None:
            layers = self.snapshot["layers"]
            property_layers = self._recorder.datasets["layers"].state.read(layers)
            if isinstance(self.space, Network):
                positions = zip(layers["x"].to_pylist(), layers["y"].to_pylist())
                self.space_drawer.pos = dict(enumerate(positions))
        kwargs = self._get_altair_chart_size()
        if isinstance(self.space, Network):
            # A layer colors the nodes, so it has the size of the nodes
            # Use the size the nodes are drawn with, so the layer covers them
            node_kwargs = self.draw_space_kwargs.get("node_kwargs", {})
            size = node_kwargs.get("size")
            if self.backend == "matplotlib":
                size = node_kwargs.get("node_size", size)
            elif size is not None:
                size *= _POINTS_TO_PIXELS**2
            if size is not None:
                kwargs["node_size"] = size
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
        # Before the agents: a colorbar makes the axes smaller, and with them the cells
        if (
            self.property_layer_mesh is None
            and self.property_layer_portrayal is not None
        ):
            self.draw_property_layer()
        if self.agent_mesh is None and self.agent_portrayal is not None:
            self.draw_agents()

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
