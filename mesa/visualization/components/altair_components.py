"""Altair based solara components for plotting model measures."""

import inspect
import warnings
from collections.abc import Callable

import altair as alt
import numpy as np
import pandas as pd
import solara
from matplotlib import rcParams

from mesa.visualization.utils import (
    convert_to_vega_color,
    missing_measure_message,
    update_counter,
)


def _get_altair_max_rows() -> int | None:
    """Return the active Altair data transformer row limit, if known."""
    options = alt.data_transformers.options
    if "max_rows" in options:
        return options["max_rows"]

    if alt.data_transformers.active not in {"default", "vegafusion"}:
        return None

    transformer = alt.data_transformers.get()
    parameter = inspect.signature(transformer).parameters.get("max_rows")
    if parameter is None:
        return None
    return parameter.default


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
        post_process: Optional callable that receives an Altair chart.
            The callable must return the resulting chart.
        page: Page number where the plot should be displayed.
        grid: Bool to draw grid or not.
        save_format: Unused with the Altair backend, it only applies with Matplotlib.

    Returns:
        (function, page): A tuple of a function that creates a PlotAltair component and a page number.

    Note:
        Altair embeds the chart data in the chart specification and limits it
        to 5000 rows by default. The plot has one row per step for each
        measure, so a long run passes the limit, for example after about 1667
        steps with three measures. The plot then fails with ``KeyError: 0``,
        raised by Solara after Altair's ``MaxRowsError``. To lift the limit, call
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
        return PlotAltair(model, measure, post_process=post_process, grid=grid)

    return (MakePlotAltair, page)


@solara.component
def PlotAltair(model, measure, post_process: Callable | None = None, grid=False):
    """Create an Altair-based plot for a measure or measures.

    Args:
        model (mesa.Model): The model instance.
        measure (str | dict[str, str] | list[str] | tuple[str]): Measure(s) to plot.
            If a dict is given, keys are measure names and values are colors.
        post_process: Optional callable that receives an Altair chart.
            The callable must return the resulting chart.
        grid: Bool to draw grid or not.

    Returns:
        solara.FigureAltair: A component for rendering the plot.

    Note:
        Altair embeds the chart data in the chart specification and limits it
        to 5000 rows by default. The plot has one row per step for each
        measure, so a long run passes the limit, for example after about 1667
        steps with three measures. The plot then fails with ``KeyError: 0``,
        raised by Solara after Altair's ``MaxRowsError``. To lift the limit, call
        ``alt.data_transformers.disable_max_rows()`` once at the start of your
        app, before launching ``SolaraViz``.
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

    # A measure that the collector never created is an error, not something to
    # plot around: a typo in a measure name has to fail loudly.
    for m in measures_to_plot:
        if m not in df.columns:
            raise KeyError(missing_measure_message(m, df.columns))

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
            x=alt.X(
                "Step:Q",
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    # Vega-Lite 5 can still place half-step ticks, leave them blank
                    labelExpr="datum.value % 1 === 0 ? datum.label : ''",
                    title="Step",
                    grid=grid,
                ),
            ),
            y=alt.Y("Value:Q", axis=alt.Axis(title=y_title, grid=grid)),
            tooltip=["Step", "Measure", "Value"],
        )
        .properties(width=450, height=350)
        .interactive()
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

    if post_process is not None:
        chart = post_process(chart)

    max_rows = _get_altair_max_rows()
    row_count = len(df_long)
    if max_rows is not None and row_count > max_rows:
        raise ValueError(
            f"The Altair plot has {row_count} rows, exceeding the configured "
            f"Altair maximum of {max_rows}. Call "
            "`alt.data_transformers.disable_max_rows()` before launching "
            "SolaraViz to disable the limit."
        )

    return solara.FigureAltair(chart)
