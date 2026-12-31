"""Altair based solara components for plotting model measures."""

import functools
import math
import warnings
from collections.abc import Callable

import altair as alt
import numpy as np
import pandas as pd
import solara
from matplotlib import rcParams

from mesa.time import Schedule
from mesa.visualization.utils import (
    _PLOT_SIZE_STEP,
    _ChartFit,
    _fit_plot_size,
    check_altair_row_limit,
    convert_to_vega_color,
    get_plot_data,
    split_measures,
    update_counter,
)


def make_altair_plot_component(
    state: str,
    measure: str | dict[str, str] | list[str] | tuple[str] | None = None,
    post_process: Callable | None = None,
    page: int = 0,
    grid=False,
    save_format=None,
    secondary_y: str | list[str] | tuple[str] = (),
    schedule: Schedule | None = None,
):
    """Create a plotting function for a state of the model.

    Args:
        state: Name of the state to plot, which the model adds with
            ``self.states.track_model``.
        measure: Field(s) of the state to plot. A dict gives each of them a color.
            Without it, all fields are plotted.
        post_process: Optional callable that receives an Altair chart.
            The callable must return the resulting chart.
        page: Page number where the plot should be displayed.
        grid: Bool to draw grid or not.
        save_format: Unused with the Altair backend, it only applies with Matplotlib.
        secondary_y: Measure(s) to draw on their own y-axis on the right.
        schedule: When the plot records the state, such as ``Schedule(interval=10)``.
            Without it, every time unit.
            If the run stops between two of these times, the plot doesn't have its
            final state.

    Returns:
        (function, page): A tuple of a function that creates a PlotAltair component and a page number.

    Note:
        Altair embeds the chart data in the chart specification and limits it
        to 5000 rows by default. The plot has one row per step for each
        measure, so a long run passes the limit, for example after about 1667
        steps with three measures. The plot then fails with Altair's
        ``MaxRowsError``. To lift the limit, call
        ``alt.data_transformers.disable_max_rows()`` once at the start of your
        app, before launching ``SolaraViz``.
    """
    if save_format is not None:
        warnings.warn(
            "save_format is unused with the Altair backend. "
            "It only applies with the Matplotlib backend.",
            UserWarning,
            stacklevel=3,  # the make_plot_component call
        )

    def MakePlotAltair(model):
        return PlotAltair(
            model,
            state,
            measure,
            post_process=post_process,
            grid=grid,
            secondary_y=secondary_y,
            schedule=schedule,
        )

    MakePlotAltair.connect = functools.partial(
        get_plot_data, state=state, measure=measure, schedule=schedule
    )
    return (MakePlotAltair, page)


@solara.component
def PlotAltair(
    model,
    state,
    measure=None,
    post_process: Callable | None = None,
    grid=False,
    secondary_y: str | list[str] | tuple[str] = (),
    schedule: Schedule | None = None,
):
    """Create an Altair-based plot for a state of the model.

    Args:
        model (mesa.Model): The model instance.
        state: Name of the state to plot, which the model adds with
            ``self.states.track_model``.
        measure: Field(s) of the state to plot. A dict gives each of them a color.
            Without it, all fields are plotted.
        post_process: Optional callable that receives an Altair chart.
            The callable must return the resulting chart.
        grid: Bool to draw grid or not.
        secondary_y: Measure(s) to draw on their own y-axis on the right. The chart
            then has a layer for each axis.
        schedule: When the plot records the state, such as ``Schedule(interval=10)``.
            Without it, every time unit.
            If the run stops between two of these times, the plot doesn't have its
            final state.

    Returns:
        solara.FigureAltair: A component for rendering the plot.

    Note:
        Altair embeds the chart data in the chart specification and limits it
        to 5000 rows by default. The plot has one row per step for each
        measure, so a long run passes the limit, for example after about 1667
        steps with three measures. The plot then fails with Altair's
        ``MaxRowsError``. To lift the limit, call
        ``alt.data_transformers.disable_max_rows()`` once at the start of your
        app, before launching ``SolaraViz``.
    """
    update_counter.get()
    df, measure = get_plot_data(model, state, measure, schedule)

    # As in Matplotlib, only a single measure gives the y-axis a title
    y_title = None
    if isinstance(measure, str):
        measures_to_plot = [measure]
        y_title = measure
    else:
        measures_to_plot = list(dict.fromkeys(measure))

    values = df[measures_to_plot]
    df_long = pd.DataFrame(
        {
            "Time": np.tile(values.index, len(measures_to_plot)),
            "Measure": np.repeat(measures_to_plot, len(values)),
            "Value": values.to_numpy().ravel(order="F"),
        }
    )

    chart = (
        alt.Chart(df_long)
        .mark_line(point=len(df) == 1)
        .encode(
            x=alt.X(
                "Time:Q",
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    # Vega-Lite 5 can still place half-step ticks, leave them blank
                    labelExpr="datum.value % 1 === 0 ? datum.label : ''",
                    title="Time",
                    grid=grid,
                ),
            ),
            y=alt.Y("Value:Q", axis=alt.Axis(title=y_title, grid=grid)),
            tooltip=["Time:Q", "Measure:N", "Value:Q"],
        )
    )

    if len(measures_to_plot) > 0:
        if isinstance(measure, dict):
            for m, color in measure.items():
                if color is None:
                    raise ValueError(
                        f"Color for measure '{m}' cannot be None; "
                        "provide a color or use a list of measures instead."
                    )
            colors = list(measure.values())
        else:
            # Matplotlib's colour cycle, in the order the measures are given
            cycle = (
                rcParams["axes.prop_cycle"]
                .by_key()
                .get("color", [rcParams["lines.color"]])
            )
            colors = [cycle[i % len(cycle)] for i in range(len(measures_to_plot))]
        color_args = {
            "scale": alt.Scale(
                domain=measures_to_plot,
                range=[convert_to_vega_color(color) for color in colors],
            )
        }
        if isinstance(measure, str):
            # As in Matplotlib, a single measure gets no legend
            color_args["legend"] = None
        chart = chart.encode(color=alt.Color("Measure:N", **color_args))

    left, right = split_measures(measures_to_plot, secondary_y)
    if right:

        def lines(measures, **axis):
            axis = alt.Axis(title=", ".join(measures), **axis)
            return chart.encode(y=alt.Y("Value:Q", axis=axis)).transform_filter(
                alt.FieldOneOfPredicate("Measure", measures)
            )

        chart = alt.layer(
            lines(left, grid=grid), lines(right, orient="right", grid=False)
        )
        chart = chart.resolve_scale(y="independent")
    # Zooming would only change the left axis, which moves its lines past the others
    chart = chart.properties(width=450, height=350).interactive(bind_y=not right)

    if post_process is not None:
        chart = post_process(chart)

    check_altair_row_limit(chart)
    return _FittedPlot(chart)


@solara.component
def _FittedPlot(chart: alt.TopLevelMixin):
    """Draw a plot at its own size, or smaller if its card has less room.

    A Matplotlib plot is an image, which CSS shrinks in the same way. For an Altair
    plot, that would put the tooltips off their marks.
    """
    # The largest plot that fits the card, once the browser has measured it
    room, set_room = solara.use_state((math.inf, math.inf))

    own_size = getattr(chart, "width", None), getattr(chart, "height", None)
    if not all(isinstance(side, int | float) for side in own_size):
        # Several plots next to each other, or a size such as "container"
        solara.FigureAltair(chart)
        return

    size = tuple(min(own, left) for own, left in zip(own_size, room))

    def on_measured(sizes):
        new_room = _fit_plot_size(sizes["card"], sizes["chart"], size, None)
        if max(abs(a - b) for a, b in zip(new_room, room)) >= _PLOT_SIZE_STEP:
            set_room(new_room)

    _ChartFit(event_measured=on_measured)
    solara.FigureAltair(chart.properties(width=size[0], height=size[1]))
