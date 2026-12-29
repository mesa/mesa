"""Mesa visualization module for creating interactive model visualizations.

This module provides components to create browser- and Jupyter notebook-based visualizations of
Mesa models, allowing users to watch models run step-by-step and interact with model parameters.

Key features:
    - SolaraViz: Main component for creating visualizations, supporting grid displays and plots
    - ModelController: Handles model execution controls (step, play, pause, reset)
    - UserInputs: Generates UI elements for adjusting model parameters

The module uses Solara for rendering in Jupyter notebooks or as standalone web applications.
It supports various types of visualizations including matplotlib plots, agent grids, and
custom visualization components.

Usage:
    1. Define an agent_portrayal function to specify how agents should be displayed
    2. Set up model_params to define adjustable parameters
    3. Create a SolaraViz instance with your model, parameters, and desired measures
    4. Display the visualization in a Jupyter notebook or run as a Solara app

See the Visualization Tutorial and example models for more details.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import inspect
import threading
import time
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import altair as alt
import pandas as pd
import reacton.core
import solara
import solara.lab

from mesa.experimental.scenarios import Scenario
from mesa.mesa_logging import create_module_logger, function_logger
from mesa.visualization.command_console import CommandConsole
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.space_drawers import BaseSpaceDrawer
from mesa.visualization.space_renderer import SpaceRenderer
from mesa.visualization.user_param import Slider
from mesa.visualization.utils import (
    _MARKER_ZOOM,
    check_altair_row_limit,
    force_update,
    get_marker_zoom,
    update_counter,
)

if TYPE_CHECKING:
    from mesa.model import Model

_mesa_logger = create_module_logger()

_NON_KEYWORD_PARAM_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.VAR_POSITIONAL,
)


def _validate_model_params(model_params: dict) -> None:
    # Any value that isn't a user-adjustable parameter is a fixed parameter and is
    # passed to the model as it is, so only raw Solara components are rejected.
    for key, val in model_params.items():
        if isinstance(val, solara.Element):
            raise TypeError(
                f"model_params['{key}'] has unsupported type '{type(val).__name__}'. "
                "Use Mesa's Slider wrapper from mesa.visualization instead of raw "
                "Solara components."
            )


@solara.component
@function_logger(__name__)
def SolaraViz(
    model: Model | solara.Reactive[Model] | Callable[..., Model],
    renderer: SpaceRenderer | Callable[[Model], SpaceRenderer] | None = None,
    components: list[tuple[reacton.core.Component], int]
    | list[tuple[Callable[[Model], reacton.core.Component], 0]]
    | Literal["default"] = [],  # noqa: B006
    *,
    play_interval: int = 100,
    render_interval: int = 1,
    model_params=None,
    name: str | None = None,
    use_threads: bool = False,
    **console_kwargs,
):
    """Solara visualization component.

    This component provides a visualization interface for a given model using Solara.
    It supports various visualization components and allows for interactive model
    stepping and parameter adjustments.

    Args:
        model (Model | solara.Reactive[Model] | Callable[..., Model]): A Model instance,
            a reactive Model, or a callable that creates a Model. A callable is called
            with the values of ``model_params`` when the page opens and on every Reset,
            so each browser session has its own model and starts with the values its
            controls show.
        renderer (SpaceRenderer | Callable[[Model], SpaceRenderer] | None): A SpaceRenderer
            instance to render the model's space, or a callable taking the session's model
            and returning a SpaceRenderer.
        components (list[tuple[solara.component], int] | Literal["default"], optional): List of solara
            (components, page) or functions that return a solara (component, page).
            These components are used to render different parts of the model visualization.
            Defaults to an empty list. Pass "default" to show the model's space with a default
            Altair ``SpaceRenderer`` on page 0, unless a ``renderer`` is given.
        play_interval (int, optional): Interval for playing the model steps in milliseconds.
            This controls the speed of the model's automatic stepping. Defaults to 100 ms.
        render_interval (int, optional): Controls how often plots are updated during a simulation,
            allowing users to skip intermediate steps and update graphs less frequently.
        use_threads: Flag for indicating whether to utilize multi-threading for model execution.
            When checked, the model will utilize multiple threads,adjust based on system capabilities.
        model_params (dict, optional): Parameters for (re-)instantiating a model.
            Can include user-adjustable parameters and fixed parameters. A fixed value
            is passed on as it is. If the model changes it, make a copy in `__init__`,
            or Reset won't start from the original. Defaults to None.
        name (str | None, optional): Name of the visualization. Defaults to the model's class name.
        **console_kwargs (dict, optional): Arguments to pass to the command console.
            Currently supported arguments:
            - additional_imports: Dictionary of names to objects to import into the command console.
                - Example:
                    >>> import numpy as np
                    >>> from mesa.visualization import CommandConsole
                    >>> console_kwargs = {"additional_imports": {"numpy": np}}
                    >>> SolaraViz(model, components=[CommandConsole], **console_kwargs)  # doctest: +SKIP

    Returns:
        solara.component: A Solara component that renders the visualization interface for the model.

    Example:
        >>> model = MyModel()  # doctest: +SKIP
        >>> page = SolaraViz(model)  # doctest: +SKIP
        >>> page  # doctest: +SKIP

    Notes:
        - The `model` argument can be either a direct model instance or a reactive model. If a direct
          model instance is provided, it will be converted to a reactive model using `solara.use_reactive`.
        - The `play_interval` argument controls the speed of the model's automatic stepping. A lower
          value results in faster stepping, while a higher value results in slower stepping.
        - The `render_interval` argument determines how often plots are updated during simulation. Higher values
          reduce update frequency, resulting in faster execution.
    """
    if model_params is None:
        model_params = {}

    _validate_model_params(model_params)

    # Validate that model is an instance, not a class
    if isinstance(model, type):
        raise TypeError(
            f"SolaraViz requires an initialized model instance, not a model class. "
            f"Did you mean: SolaraViz({model.__name__}(), ...) instead of SolaraViz({model.__name__}, ...)?"
        )
    if isinstance(model, solara.Reactive) and isinstance(model.value, type):
        raise TypeError(
            f"SolaraViz requires an initialized model instance, not a model class. "
            f"Did you mean: SolaraViz({model.value.__name__}(), ...) instead of SolaraViz({model.value.__name__}, ...)?"
        )

    if isinstance(renderer, type):
        raise TypeError(
            f"SolaraViz requires a SpaceRenderer instance or factory callable, not a class ({renderer.__name__})."
        )

    # A callable creates each session's model from the control start values
    create_model = model if callable(model) else None
    if create_model is not None:
        model = solara.use_memo(  # noqa: RUF100  # noqa: SH102
            lambda: create_model(**_start_values(model_params)), dependencies=[]
        )

    # Convert model to reactive
    if not isinstance(model, solara.Reactive):
        model = solara.use_reactive(model)  # noqa: RUF100  # noqa: SH102

    if components == "default":
        components = []
        if renderer is None:
            renderer = solara.use_memo(  # noqa: RUF100  # noqa: SH102
                lambda: _default_renderer(model.value), dependencies=[]
            )

    reactive_model_parameters = solara.use_reactive({})
    reactive_play_interval = solara.use_reactive(play_interval)
    reactive_render_interval = solara.use_reactive(render_interval)
    reactive_use_threads = solara.use_reactive(use_threads)

    # Make a copy of the components to avoid modifying the original list
    display_components = list(components)
    # Create space component based on the renderer
    create_renderer = renderer if callable(renderer) else None
    if renderer is not None:
        if create_renderer is not None:
            renderer = solara.use_memo(  # noqa: RUF100  # noqa: SH102
                lambda: create_renderer(model.value), dependencies=[]
            )
        elif isinstance(renderer, SpaceRenderer) and create_model is not None:
            renderer = solara.use_memo(  # noqa: RUF100  # noqa: SH102
                lambda: copy_renderer(renderer, model.value), dependencies=[]
            )
        if isinstance(renderer, SpaceRenderer):
            renderer = solara.use_reactive(renderer)  # noqa: RUF100  # noqa: SH102
        display_components.insert(0, (create_space_component(renderer.value), 0))

    with solara.AppBar():
        solara.AppBarTitle(name if name else type(model.value).__name__)
        solara.lab.ThemeToggle()

    # Solara renders the sidebar outside this component, so without a key another
    # SolaraViz that replaces this one would take over the state of its controls
    controls_key = solara.use_unique_key()
    with solara.Sidebar(), solara.Column().key(controls_key):
        with solara.Card("Controls"):
            solara.SliderInt(
                label="Play Interval (ms)",
                value=reactive_play_interval,
                on_value=reactive_play_interval.set,
                min=1,
                max=500,
            )
            solara.SliderInt(
                label="Render Interval (steps)",
                value=reactive_render_interval,
                on_value=reactive_render_interval.set,
                min=1,
                max=100,
            )
            ModelController(
                model,
                renderer=renderer,
                create_model=create_model,
                create_renderer=create_renderer,
                model_parameters=reactive_model_parameters,
                play_interval=reactive_play_interval,
                render_interval=reactive_render_interval,
                use_threads=reactive_use_threads,
            )

        with solara.Card("Model Parameters"):
            ModelCreator(
                model,
                model_params,
                create_model=create_model,
                model_parameters=reactive_model_parameters,
            )
        with solara.Card("Information"):
            ShowSteps(model.value)
        if (
            CommandConsole in display_components
        ):  # If command console in components show it in sidebar
            display_components.remove(CommandConsole)
            additional_imports = console_kwargs.get("additional_imports", {})
            with solara.Card("Command Console"):
                CommandConsole(model.value, additional_imports=additional_imports)

    # Render the main components view
    ComponentsView(display_components, model.value)


def _default_renderer(model: Model) -> SpaceRenderer:
    """Create the Altair renderer used by ``SolaraViz(components="default")``."""
    return (
        SpaceRenderer(model, backend="altair")
        .setup_agents(
            lambda agent: AgentPortrayalStyle(tooltip={"id": agent.unique_id})
        )
        .render()
    )


def create_space_component(renderer: SpaceRenderer):
    """Create a space visualization component for the given renderer."""

    def SpaceVisualizationComponent(model: Model):
        """Component that renders the model's space using the provided renderer."""
        return SpaceRendererComponent(model, renderer)

    return SpaceVisualizationComponent


# Smallest plot an Altair chart is fitted to, and the change in pixels that makes
# it worth drawing the chart again.
_MIN_PLOT_SIZE = 50
_PLOT_SIZE_STEP = 2


@solara.component_vue("chart_fit.vue")
def _ChartFit(event_measured: Callable[[dict], None]):
    """Report the size of the card and of the chart in it, as drawn in the browser."""


def _fit_plot_size(
    card: tuple[float, float],
    chart: tuple[float, float],
    plot: tuple[int, int],
    ratio: float | None,
) -> tuple[int, int]:
    """Return the plot size that fills a card without scaling the chart.

    The axes and legend take the room between the plot and the chart. The plot
    gets the rest of the card, as the largest rectangle with the given ratio of
    width to height, or all of it without a ratio.

    Args:
        card: Width and height of the card in pixels.
        chart: Width and height of the chart as drawn, around a plot of size plot.
        plot: Width and height of the plot as drawn.
        ratio: Width over height the plot must keep, or None to fill the card.

    Returns:
        The (width, height) of the plot in pixels.
    """
    width = max(card[0] - (chart[0] - plot[0]), _MIN_PLOT_SIZE)
    height = max(card[1] - (chart[1] - plot[1]), _MIN_PLOT_SIZE)
    if ratio is not None:
        width, height = min(width, height * ratio), min(height, width / ratio)
    return round(width), round(height)


@solara.component
def _FittedAltairChart(chart: alt.TopLevelMixin, drawer: BaseSpaceDrawer):
    """Draw a space chart so that it fills its card, with cells in proportion.

    The plot is given an explicit size, as the largest rectangle that fits what the
    card leaves after the axes and legend. Nothing is scaled with CSS, which would
    put the tooltips off their marks.
    """
    plot_size, set_plot_size = solara.use_state(drawer.get_chart_size())

    if not isinstance(chart, alt.Chart | alt.LayerChart):
        # A chart from post_process that is placed side by side or stacked
        # (hconcat, vconcat) has no single plot to size, so draw it as it is.
        check_altair_row_limit(chart)
        solara.FigureAltair(chart, on_click=None, on_hover=None)
        return

    ratio = None
    if drawer.keeps_aspect:
        x_range = drawer.viz_xmax - drawer.viz_xmin
        y_range = drawer.viz_ymax - drawer.viz_ymin
        if x_range > 0 and y_range > 0:
            ratio = x_range / y_range

    def on_measured(sizes):
        new_size = _fit_plot_size(sizes["card"], sizes["chart"], plot_size, ratio)
        if max(abs(a - b) for a, b in zip(new_size, plot_size)) >= _PLOT_SIZE_STEP:
            set_plot_size(new_size)

    _ChartFit(event_measured=on_measured)
    chart = chart.properties(width=plot_size[0], height=plot_size[1])
    if chart.params is not alt.Undefined:
        # Keep the markers the same size compared to a cell
        zoom = alt.param(
            name=_MARKER_ZOOM, value=get_marker_zoom(*plot_size, drawer.keeps_aspect)
        ).param
        chart.params = [
            zoom if getattr(param, "name", None) == _MARKER_ZOOM else param
            for param in chart.params
        ]
    check_altair_row_limit(chart)
    solara.FigureAltair(
        chart,
        on_click=None,
        on_hover=None,
    )


@solara.component
def SpaceRendererComponent(
    model: Model,
    renderer: SpaceRenderer,
    # FIXME: Manage dependencies properly
    dependencies: list[Any] | None = None,
):
    """Render the space of a model using a SpaceRenderer.

    Args:
        model (Model): The model whose space is to be rendered.
        renderer: A SpaceRenderer instance to render the model's space.
        dependencies (list[any], optional): List of dependencies for the component.
    """
    update_counter.get()

    # update renderer's space according to the model's space/grid
    renderer.space = renderer._find_space(model)

    viz_dependencies = [update_counter.value]
    if dependencies:
        viz_dependencies.extend(dependencies)

    if renderer.backend == "matplotlib":
        # Remove what was drawn last time, keeping artists added by the user
        renderer.backend_renderer.clear()

        if renderer._structure_enabled:
            renderer.draw_structure()
        # The same order as in SpaceRenderer.render()
        if renderer.property_layer_portrayal is not None:
            renderer.draw_property_layer()
        if renderer.agent_portrayal is not None:
            renderer.draw_agents()

        if renderer.post_process:
            before = set(renderer.canvas.get_children())
            renderer.post_process(renderer.canvas)
            # Remove these on the next draw too, or they would pile up
            renderer.backend_renderer._drawn_artists.update(
                set(renderer.canvas.get_children()) - before
            )

        solara.FigureMatplotlib(
            renderer.canvas.get_figure(),
            format="png",
            bbox_inches="tight",
            dependencies=viz_dependencies,
        )
        return None
    else:
        structure = renderer.space_mesh if renderer.space_mesh else None
        agents = renderer.agent_mesh if renderer.agent_mesh else None
        props = renderer.property_layer_mesh or None

        if renderer._structure_enabled:
            structure = renderer.draw_structure()
        if renderer.agent_portrayal is not None:
            agents = renderer.draw_agents()
        if renderer.property_layer_portrayal is not None:
            props = renderer.draw_property_layer()

        spatial_charts_list = renderer._stack_charts(structure, props, agents)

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
                alt.Chart(pd.DataFrame()).mark_point().properties(width=450, height=350)
            )

        if renderer.post_process:
            final_chart = renderer.post_process(final_chart)

        view_options = {"stroke": "black", "strokeWidth": 1.5}
        if final_chart.config is not alt.Undefined:
            config = final_chart.config
            if not isinstance(config, dict):
                config = config.to_dict()
            view_options.update(config.get("view", {}))

        final_chart = final_chart.configure_view(**view_options)
        _FittedAltairChart(final_chart, renderer.space_drawer)
        return None


def _wrap_component(
    component: reacton.core.Component | Callable[[Model], reacton.core.Component],
) -> reacton.core.Component:
    """Wrap a component in an auto-updated Solara component if needed."""
    if isinstance(component, reacton.core.Component):
        return component

    @solara.component
    def WrappedComponent(model):
        update_counter.get()
        return component(model)

    return WrappedComponent


@solara.component
def ComponentsView(
    components: list[tuple[reacton.core.Component], int]
    | list[tuple[Callable[[Model], reacton.core.Component], int]],
    model: Model,
):
    """Display a list of components.

    Args:
        components: List of (components, page) to display
        model: Model instance to pass to each component
    """
    # State for current tab and layouts
    current_tab_index, set_current_tab_index = solara.use_state(0)
    layouts, set_layouts = solara.use_state({})

    # Backward's compatibility, page = 0 if not passed.
    for i, comp in enumerate(components):
        if not isinstance(comp, tuple):
            components[i] = (comp, 0)

    # Build pages mapping
    pages = collections.defaultdict(list)
    for component, page_index in components:
        pages[page_index].append(_wrap_component(component))

    # Fill in missing page indices for sequential tab order
    all_indices = sorted(pages.keys())
    if len(all_indices) > 1:
        min_page, max_page = all_indices[0], all_indices[-1]
        all_indices = list(range(min_page, max_page + 1))
        for idx in all_indices:
            pages.setdefault(idx, [])

    sorted_page_indices = all_indices

    # Keep layouts in sync with pages
    def sync_layouts():
        if not components:  # Handle empty case inside the effect
            return

        current_keys = set(pages.keys())
        layout_keys = set(layouts.keys())

        # Add layouts for new pages
        new_layouts = {
            index: make_initial_grid_layout(len(pages[index]))
            for index in current_keys - layout_keys
        }

        # Remove layouts for deleted pages
        cleaned_layouts = {k: v for k, v in layouts.items() if k in current_keys}

        if new_layouts or len(cleaned_layouts) != len(layouts):
            set_layouts({**cleaned_layouts, **new_layouts})

    solara.use_effect(sync_layouts, list(pages.keys()))

    # Allow early return (which is now safe because all hooks have been called)
    if not components:
        return

    # Tab Navigation
    with solara.v.Tabs(v_model=current_tab_index, on_v_model=set_current_tab_index):
        for index in sorted_page_indices:
            solara.v.Tab(children=[f"Page {index}"])

    with solara.v.Window(v_model=current_tab_index):
        for i, page_id in enumerate(sorted_page_indices):
            with solara.v.WindowItem():
                # Use tab index 'i' instead of 'page_id' because solara.v.Window
                # Tracks active tabs using 0-based indexing, which may differ from page IDs.
                if i == current_tab_index:
                    page_components = pages[page_id]
                    page_layout = layouts.get(page_id)

                    if page_layout:

                        def on_layout_change(new_layout, current_page_id=page_id):
                            set_layouts(
                                lambda old: {**old, current_page_id: new_layout}
                            )

                        solara.Style(_GRID_ITEM_IMAGE_CSS)
                        solara.GridDraggable(
                            items=[c(model) for c in page_components],
                            grid_layout=page_layout,
                            resizable=True,
                            draggable=True,
                            on_grid_layout=on_layout_change,
                        )


JupyterViz = SolaraViz


def _get_scenario_parameters(scenario: Scenario) -> dict[str, Any]:
    """Return the parameters of a scenario instance, validating scenario type.

    These are the class defaults and the parameters given when the scenario
    was created, plus ``rng``.
    """
    scenario_class = type(scenario)
    if not issubclass(scenario_class, Scenario):
        raise ValueError(
            "Expected model.scenario to be a subclass instance of mesa.experimental.scenarios.Scenario."
        )

    parameters = dict(scenario)
    parameters["rng"] = None

    return parameters


def _build_model_init_kwargs(
    model: Model,
    model_parameters: dict[str, Any],
    *,
    add_scenario_when_empty: bool,
    require_model_accepts_scenario: bool,
) -> dict[str, Any]:
    """Build kwargs for model re-instantiation, splitting scenario/model params."""
    kwargs: dict[str, Any] = {}
    scenario_kwargs: dict[str, Any] = {}

    if getattr(model, "scenario", None) is not None:
        scenario = model_parameters.get("scenario", model.scenario)
        if not isinstance(scenario, Scenario):
            scenario = model.scenario
        scenario_class = type(scenario)
        scenario_parameters = _get_scenario_parameters(scenario)
        model_init_params = inspect.signature(type(model).__init__).parameters

        for key, value in model_parameters.items():
            if key in scenario_parameters and key not in model_init_params:
                scenario_kwargs[key] = value
            else:
                kwargs[key] = value

        has_kwargs = any(p.kind == p.VAR_KEYWORD for p in model_init_params.values())
        accepts_scenario = "scenario" in model_init_params or has_kwargs
        should_add_scenario = add_scenario_when_empty or bool(scenario_kwargs)

        if should_add_scenario and (
            accepts_scenario or not require_model_accepts_scenario
        ):
            # Preserve an explicitly supplied scenario unless parameters override it.
            if "scenario" in kwargs and not scenario_kwargs and "rng" not in kwargs:
                return kwargs
            # A model takes its rng from the scenario when it gets one.
            if "rng" in kwargs:
                scenario_kwargs["rng"] = kwargs.pop("rng")
            if isinstance(model_parameters.get("scenario"), Scenario):
                scenario_kwargs.setdefault("rng", scenario.rng)
            rng = scenario_kwargs.pop("rng", None)
            kwargs["scenario"] = scenario_class._create_from(
                {**dict(scenario), **scenario_kwargs}, rng=rng
            )
    else:
        kwargs = {**model_parameters}

    return kwargs


@solara.component
def ModelController(
    model: solara.Reactive[Model],
    *,
    renderer: solara.Reactive[SpaceRenderer] | None = None,
    create_model: Callable[..., Model] | None = None,
    create_renderer: Callable[[Model], SpaceRenderer] | None = None,
    model_parameters: dict | solara.Reactive[dict] = None,
    play_interval: int | solara.Reactive[int] = 100,
    render_interval: int | solara.Reactive[int] = 1,
    use_threads: bool | solara.Reactive[bool] = False,
):
    """Create controls for model execution (step, play, pause, reset).

    Args:
        model: Reactive model instance
        renderer: SpaceRenderer instance to render the model's space.
        create_model: Optional callable that creates the model on Reset using
            the current parameter values. Defaults to the current model's class.
        create_renderer: Optional callable taking a Model and returning a new
            SpaceRenderer on Reset. Defaults to copying the current renderer.
        model_parameters: Reactive parameters for (re-)instantiating a model.
        play_interval: Interval for playing the model steps in milliseconds.
        render_interval: Controls how often the plots are updated during simulation steps.Higher value reduce update frequency.
        use_threads: Flag for indicating whether to utilize multi-threading for model execution.
    """
    playing = solara.use_reactive(False)
    running = solara.use_reactive(not model.value.stopped)

    if model_parameters is None:
        model_parameters = {}
    model_parameters = solara.use_reactive(model_parameters)
    use_threads = solara.use_reactive(use_threads)
    render_context = reacton.core.get_render_context(required=False)
    visualization_pause_event = solara.use_memo(threading.Event, [])
    # The Step button and the play loop step the same model from different threads
    step_lock = solara.use_memo(threading.Lock, [])

    error_message = solara.use_reactive(None)
    # After an error the model can only be reset, not continued: after an error
    # in its step its state is undefined, and after a failed Reset the
    # parameters shown are not the model's.
    needs_reset = solara.use_reactive(False)

    def show_step_error(error: Exception):
        """Show an error from the model's step and stop playing."""
        traceback.print_exception(error)
        error_message.value = f"error in step: {error}"
        needs_reset.value = True
        # Last, because the task that plays the model is restarted by it
        playing.value = False

    def step():
        try:
            # Pausing and playing again starts this task anew, so a loop that
            # is still inside a step must stop when it gets out
            while running.value and playing.value and play_task.is_current():
                time.sleep(play_interval.value / 1000)
                if not (running.value and playing.value and play_task.is_current()):
                    break
                do_step()
                if use_threads.value:
                    visualization_pause_event.set()
        except Exception as e:
            show_step_error(e)

    async def step_without_threads():
        # Browsers (Pyodide) have no threads, so give control back between steps
        try:
            while running.value and playing.value:
                await asyncio.sleep(play_interval.value / 1000)
                if not (running.value and playing.value):
                    break
                do_step()
                if use_threads.value:
                    force_update()
        except Exception as e:
            show_step_error(e)

    def visualization_task():
        if use_threads.value:
            try:
                while playing.value and running.value:
                    visualization_pause_event.wait()
                    visualization_pause_event.clear()
                    force_update()

            except Exception as e:
                error_message.value = f"error in visualization: {e}"
                traceback.print_exc()

    # The play loop doesn't stop by itself when the controls are removed
    solara.use_effect(lambda: lambda: playing.set(False), [])

    play_task = solara.lab.use_task(
        step if solara.util.has_threads else step_without_threads,
        dependencies=[playing.value, running.value],
        prefer_threaded=True,
    )

    if solara.util.has_threads:  # constant, so the hook order is stable
        solara.use_thread(  # noqa: RUF100  # noqa: SH102
            visualization_task,
            dependencies=[playing.value, running.value],
        )

    @function_logger(__name__)
    def do_step():
        """Advance the model by the number of steps specified by the render_interval slider."""
        if model.value.stopped:
            running.value = False
            return
        if playing.value:
            for _ in range(render_interval.value):
                with step_lock:
                    # the step we waited for may have stopped the model
                    if not model.value.stopped:
                        model.value.run_for(1)
                running.value = not model.value.stopped
                if not playing.value or not running.value:
                    break
            if not use_threads.value:
                force_update()

        else:
            for _ in range(render_interval.value):
                with step_lock:
                    # the step we waited for may have stopped the model
                    if not model.value.stopped:
                        model.value.run_for(1)
                running.value = not model.value.stopped
                if not running.value:
                    break
            force_update()

    def on_step_click():
        """Advance the model, and keep the page if the model raises an error."""
        try:
            do_step()
        except Exception as e:
            show_step_error(e)

    @function_logger(__name__)
    def do_reset():
        """Reset the model to its initial state."""
        error_message.set(None)
        needs_reset.value = False
        playing.value = False
        visualization_pause_event.clear()
        _mesa_logger.log(
            10,
            f"creating new {type(model.value)} instance with {model_parameters.value}",
        )
        try:
            if create_model is not None:
                new_model = create_model(**model_parameters.value)
            else:
                kwargs = _build_model_init_kwargs(
                    model.value,
                    model_parameters.value,
                    add_scenario_when_empty=True,
                    require_model_accepts_scenario=True,
                )
                new_model = type(model.value)(**kwargs)
            new_renderer = (
                (
                    create_renderer(new_model)
                    if create_renderer is not None
                    else copy_renderer(renderer.value, new_model)
                )
                if renderer is not None
                else None
            )
        except Exception as e:
            # for example a seed typed as text: keep the page and the current model
            traceback.print_exception(e)
            error_message.value = f"error in reset: {e}"
            needs_reset.value = True
            return

        # Change both at once, so nothing is drawn with only one of them renewed
        with render_context or contextlib.nullcontext():
            model.value = new_model
            running.value = not new_model.stopped
            if renderer is not None:
                renderer.value = new_renderer
                force_update()

    @function_logger(__name__)
    def do_play_pause():
        """Toggle play/pause."""
        playing.value = not playing.value

    if solara.util.has_threads:
        if use_threads.value:
            solara.Text("Increase play interval to avoid skipping plots")

        # Changing this during a play freezes the view or causes a render loop (#4704)
        solara.Checkbox(
            label="Use Threads",
            value=use_threads,
            disabled=playing.value and running.value,
        )

    with solara.Row(justify="space-between"):
        solara.Button(label="Reset", color="primary", on_click=do_reset)
        solara.Button(
            # A model that stops by itself while playing leaves `playing` set
            label="❚❚" if playing.value and running.value else "▶",
            color="primary",
            on_click=do_play_pause,
            disabled=not running.value or needs_reset.value,
        )
        solara.Button(
            label="Step",
            color="primary",
            on_click=on_step_click,
            disabled=playing.value or not running.value or needs_reset.value,
        )

    if error_message.value:
        solara.Error(label=error_message.value)


def split_model_params(model_params):
    """Split model parameters into user-adjustable and fixed parameters.

    Args:
        model_params: Dictionary of all model parameters

    Returns:
        tuple: (user_adjustable_params, fixed_params)
    """
    model_params_input = {}
    model_params_fixed = {}
    for k, v in model_params.items():
        if check_param_is_fixed(v):
            model_params_fixed[k] = v
        else:
            model_params_input[k] = v
    return model_params_input, model_params_fixed


def _start_values(model_params: dict) -> dict[str, Any]:
    """Return the fixed parameters and the initial values of the controls."""
    user_adjust_params, fixed_params = split_model_params(model_params)
    return {
        **fixed_params,
        **{k: v.get("value") for k, v in user_adjust_params.items()},
    }


def check_param_is_fixed(param):
    """Check if a parameter is fixed (not user-adjustable).

    Args:
        param: Parameter to check

    Returns:
        bool: True if parameter is fixed, False otherwise
    """
    if isinstance(param, Slider):
        return False
    if not isinstance(param, dict):
        return True
    if "type" not in param:
        return True


@solara.component
def ModelCreator(
    model: solara.Reactive[Model],
    user_params: dict,
    *,
    create_model: Callable[..., Model] | None = None,
    model_parameters: dict | solara.Reactive[dict] = None,
):
    """Solara component for creating and managing a model instance with user-defined parameters.

    This component allows users to create a model instance with specified parameters and seed.
    It provides an interface for adjusting model parameters and reseeding the model's random
    number generator.

    Args:
        model: A reactive model instance. This is the main model to be created and managed.
        user_params: Parameters for (re-)instantiating a model. Can include user-adjustable parameters and fixed parameters. Defaults to None.
        create_model: Optional callable that receives the parameters instead of the model class.
        model_parameters: reactive parameters for reinitializing the model

    Returns:
        solara.component: A Solara component that renders the model creation and management interface.

    Example:
        >>> model = solara.reactive(MyModel())  # doctest: +SKIP
        >>> model_params = {
        ...     "param1": {"type": "SliderInt", "value": 10, "min": 0, "max": 100},
        ...     "param2": {"type": "SliderInt", "value": 5, "min": 1, "max": 10},
        ... }
        >>> creator = ModelCreator(model, model_params)  # doctest: +SKIP
        >>> creator  # doctest: +SKIP

    Notes:
        - The `model_params` argument should be a dictionary where keys are parameter names and values either fixed values
          or are dictionaries containing parameter details such as type, value, min, and max.
        - The component provides an interface for adjusting user-defined parameters and reseeding the model.
    """
    if model_parameters is None:
        model_parameters = {}
    model_parameters = solara.use_reactive(model_parameters)

    solara.use_effect(
        lambda: _check_model_params(
            create_model if create_model is not None else model.value, user_params
        ),
        [model.value],
    )
    user_adjust_params, _ = split_model_params(user_params)

    # Use solara.use_effect to run the initialization code only once
    solara.use_effect(
        # set model_parameters to the default values for all parameters
        lambda: model_parameters.set(_start_values(user_params)),
        [],
    )

    @function_logger(__name__)
    def on_change(name, value):
        model_parameters.value = {**model_parameters.value, name: value}

    UserInputs(user_adjust_params, on_change=on_change)


def _check_model_params(model_or_func, model_params):
    """Check if model parameters are valid for the model's initialization function.

    Args:
        model_or_func: Model instance or its initialization function
        model_params: Dictionary of model parameters

    Raises:
        ValueError: If a parameter is not valid for the model's initialization function
    """
    if callable(model_or_func):
        init_func = model_or_func
        model = None
    else:
        model = model_or_func
        init_func = type(model).__init__

    model_parameters = inspect.signature(init_func).parameters

    has_non_keyword_param = any(
        param.kind in _NON_KEYWORD_PARAM_KINDS for param in model_parameters.values()
    )

    if has_non_keyword_param:
        raise ValueError(
            "Mesa's visualization requires the use of keyword arguments to ensure the parameters are passed to Solara correctly. Please ensure all model parameters are of form param=value"
        )

    has_var_keyword = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in model_parameters.values()
    )

    scenario_parameters = {}
    if model is not None and getattr(model, "scenario", None) is not None:
        scenario_parameters = _get_scenario_parameters(model.scenario)

    for name in model_parameters:
        if (
            model_parameters[name].default == inspect.Parameter.empty
            and name not in model_params
            and name not in ["self", "kwargs", "args", "scenario"]
            and not has_var_keyword
        ):
            raise ValueError(f"Missing required model parameter: {name}")

    for name in model_params:
        if (
            name not in model_parameters
            and name not in scenario_parameters
            and name not in ["rng", "seed"]
            and not has_var_keyword
        ):
            raise ValueError(f"Invalid model parameter: {name}")


@solara.component
def UserInputs(user_params, on_change=None):
    """Initialize user inputs for configurable model parameters.

    Currently supports :class:`solara.SliderInt`, :class:`solara.SliderFloat`,
    :class:`solara.Select`, and :class:`solara.Checkbox`.

    Args:
        user_params: Dictionary with options for the input, including label, min and max values, and other fields specific to the input type.
        on_change: Function to be called with (name, value) when the value of an input changes.
    """
    solara.Style(_SLIDER_LABEL_CSS)

    for name, options in user_params.items():

        def change_handler(value, name=name):
            on_change(name, value)

        if isinstance(options, Slider):
            slider_class = (
                solara.SliderFloat if options.is_float_slider else solara.SliderInt
            )
            slider_class(
                options.label,
                value=options.value,
                on_value=change_handler,
                min=options.min,
                max=options.max,
                step=options.step,
            )
            continue

        # label for the input is "label" from options or name
        label = options.get("label", name)
        input_type = options.get("type")
        if input_type == "SliderInt":
            solara.SliderInt(
                label,
                value=options.get("value"),
                on_value=change_handler,
                min=options.get("min"),
                max=options.get("max"),
                step=options.get("step"),
            )
        elif input_type == "SliderFloat":
            min_val = options.get("min")
            max_val = options.get("max")
            step = options.get("step")
            if (
                step is None
                and min_val is not None
                and max_val is not None
                and max_val > min_val
            ):
                step = float(f"{(max_val - min_val) / 100:.12g}")
            solara.SliderFloat(
                label,
                value=options.get("value"),
                on_value=change_handler,
                min=min_val,
                max=max_val,
                step=step,
            )
        elif input_type == "Select":
            solara.Select(
                label,
                value=options.get("value"),
                on_value=change_handler,
                values=options.get("values"),
            )
        elif input_type == "Checkbox":
            solara.Checkbox(
                label=label,
                on_value=change_handler,
                value=options.get("value"),
            )

        elif input_type == "InputText":
            text_parameter = isinstance(options.get("value"), str)

            def input_change_handler(value, name=name, text_parameter=text_parameter):
                if text_parameter:
                    on_change(name, value)
                    return
                converted = value
                with contextlib.suppress(ValueError, TypeError):
                    converted = int(value)
                    on_change(name, converted)
                    return
                with contextlib.suppress(ValueError, TypeError):
                    converted = float(value)
                on_change(name, converted)

            solara.InputText(
                label=label,
                on_value=input_change_handler,
                value=str(options.get("value")),
            )
        else:
            raise ValueError(f"{input_type} is not a supported input type")


# A slider's label takes all the width it wants, and the slider gets what is left.
# Wrap a long label instead, so that it can't push the slider out of the sidebar.
_SLIDER_LABEL_CSS = """
.v-input.v-slider {
    grid-template-columns: fit-content(65%) minmax(0, 1fr) max-content;
}
.v-input.v-slider .v-slider__label {
    white-space: normal;
    overflow-wrap: anywhere;
}
"""


# Space views are drawn as images at their natural size. Scale them down to fit
# their grid card instead of letting the tab window cut off the bottom.
_GRID_ITEM_IMAGE_CSS = """
.vgl-item img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
}
"""


def make_initial_grid_layout(num_components):
    """Create an initial grid layout for visualization components.

    Args:
        num_components: Number of components to display

    Returns:
        list: Initial grid layout configuration
    """
    return [
        {
            "i": i,
            "w": 6,
            "h": 10,
            "moved": False,
            "x": 6 * (i % 2),
            "y": 16 * (i - i % 2),
        }
        for i in range(num_components)
    ]


def copy_renderer(renderer: SpaceRenderer, model: Model):
    """Create a new renderer instance with the same configuration as the original."""
    # A subclass may have its own __init__, without the space option
    space = {} if renderer.space_name is None else {"space": renderer.space_name}
    new_renderer = type(renderer)(model=model, backend=renderer.backend, **space)

    attributes_to_copy = [
        "agent_portrayal",
        "property_layer_portrayal",
        "draw_space_kwargs",
        "draw_agent_kwargs",
        "space_mesh",
        "_structure_enabled",
        "agent_mesh",
        "property_layer_mesh",
        "post_process_func",
    ]

    for attr in attributes_to_copy:
        if getattr(renderer, attr, None) is not None:
            value_to_copy = getattr(renderer, attr)
            # copy dicts so the old and new renderer don't share the same kwargs
            if isinstance(value_to_copy, dict):
                value_to_copy = dict(value_to_copy)
            setattr(new_renderer, attr, value_to_copy)

    return new_renderer


@solara.component
def ShowSteps(model):
    """Display the current step of the model."""
    update_counter.get()
    return solara.Text(f"Time: {model.time}")
