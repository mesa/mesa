"""Altair based solara components for plotting model measures."""

import warnings
from collections.abc import Callable

import altair as alt
import numpy as np
import pandas as pd
import solara
from matplotlib import rcParams

from mesa.mesa_logging import create_module_logger
from mesa.visualization.utils import (
    convert_to_vega_color,
    report_missing_measure,
    update_counter,
)

logger = create_module_logger(__name__)


def make_altair_plot_component(
    measure: str | dict[str, str] | list[str] | tuple[str],
    post_process: Callable | None = None,
    page: int = 0,
    grid=False,
    save_format=None,
):
    """Create a plotting function for a specified measure.

    Args:
        measure (str | dict[str, str] | list[str] | tuple[str]): Measure(s) to plot.
        post_process: a user-specified callable to do post-processing called with the Axes instance.
        page: Page number where the plot should be displayed.
        grid: Bool to draw grid or not.
        save_format: Unused with the Altair backend, it only applies with Matplotlib.

    Returns:
        (function, page): A tuple of a function that creates a PlotAltair component and a page number.
    """
    if save_format is not None:
        warnings.warn(
            "save_format is unused with the Altair backend. "
            "It only applies with the Matplotlib backend.",
            UserWarning,
            stacklevel=3,  # the make_plot_component call
        )

    # One set per plot component, so a measure that was never collected is
    # logged once for this plot instead of once per render.
    reported = set()

    def MakePlotAltair(model):
        return PlotAltair(
            model, measure, post_process=post_process, grid=grid, reported=reported
        )

    return (MakePlotAltair, page)


@solara.component
def PlotAltair(
    model, measure, post_process: Callable | None = None, grid=False, reported=None
):
    """Create an Altair-based plot for a measure or measures.

    Args:
        model (mesa.Model): The model instance.
        measure (str | dict[str, str] | list[str] | tuple[str]): Measure(s) to plot.
            If a dict is given, keys are measure names and values are colors.
        post_process: A user-specified callable for post-processing, called
            with the Altair Chart instance.
        grid: Bool to draw grid or not.
        reported: measures this plot has already reported, so a missing one is
            logged once per plot instead of once per render.

    Returns:
        solara.FigureAltair: A component for rendering the plot.
    """
    update_counter.get()
    df = model.datacollector.get_model_vars_dataframe()

    # As in Matplotlib, only a single measure gives the y-axis a title
    y_title = None
    if isinstance(measure, str):
        measures_to_plot = [measure]
        y_title = measure
    else:
        measures_to_plot = list(dict.fromkeys(measure))

    # A reporter can be missing: the model may only collect it in some
    # configurations. Plot the measures that were collected and warn about the
    # rest instead of failing on a column that does not exist.
    for m in measures_to_plot:
        if m not in df.columns:
            report_missing_measure(m, df.columns, reported)
    measures_to_plot = [m for m in measures_to_plot if m in df.columns]
    values = df[measures_to_plot]
    df_long = pd.DataFrame(
        {
            "Step": np.tile(values.index, len(measures_to_plot)),
            "Measure": np.repeat(measures_to_plot, len(values)),
            "Value": values.to_numpy().ravel(order="F"),
        }
    )

    chart = (
        alt.Chart(df_long)
        .mark_line()
        .encode(
            x=alt.X("Step:Q", axis=alt.Axis(tickMinStep=1, title="Step", grid=grid)),
            y=alt.Y("Value:Q", axis=alt.Axis(title=y_title, grid=grid)),
            tooltip=["Step", "Measure", "Value"],
        )
        .properties(width=450, height=350)
        .interactive()
    )

    if len(measures_to_plot) > 0:
        if isinstance(measure, dict):
            colors = [color for m, color in measure.items() if m in df.columns]
        else:
            # Matplotlib's colour cycle, in the order the measures are given
            cycle = rcParams["axes.prop_cycle"].by_key()["color"]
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

    if post_process is not None:
        chart = post_process(chart)

    return solara.FigureAltair(chart)
