"""Matplotlib based solara components for plotting model measures."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import solara
from matplotlib.figure import Figure

from mesa.visualization.utils import (
    missing_measure_message,
    split_measures,
    update_counter,
)


def make_mpl_plot_component(
    measure: str | dict[str, str] | list[str] | tuple[str],
    post_process: Callable | None = None,
    page: int = 0,
    save_format="png",
    grid=False,
    secondary_y: str | list[str] | tuple[str] = (),
):
    """Create a plotting function for a specified measure.

    Args:
        measure (str | dict[str, str] | list[str] | tuple[str]): Measure(s) to plot.
        post_process: a user-specified callable to do post-processing called with the Axes instance.
        page: Page number where the plot should be displayed.
        save_format: save format of figure in solara backend
        grid: Bool to draw grid or not.
        secondary_y: Measure(s) to draw on their own y-axis on the right.

    Returns:
        (function, page): A tuple of a function that creates a PlotMatplotlib component and a page number.
    """

    def MakePlotMatplotlib(model):
        return PlotMatplotlib(
            model,
            measure,
            post_process=post_process,
            save_format=save_format,
            grid=grid,
            secondary_y=secondary_y,
        )

    return (MakePlotMatplotlib, page)


@solara.component
def PlotMatplotlib(
    model,
    measure,
    dependencies: list[any] | None = None,
    post_process: Callable | None = None,
    save_format="png",
    grid=False,
    secondary_y: str | list[str] | tuple[str] = (),
):
    """Create a Matplotlib-based plot for a measure or measures.

    Args:
        model (mesa.Model): The model instance.
        measure (str | dict[str, str] | list[str] | tuple[str]): Measure(s) to plot.
        dependencies (list[any] | None): Optional dependencies for the plot.
        post_process: a user-specified callable to do post-processing called with the Axes instance.
        save_format: format used for saving the figure.
        grid: Bool to draw grid or not.
        secondary_y: Measure(s) to draw on their own y-axis on the right.

    Returns:
        solara.FigureMatplotlib: A component for rendering the plot.
    """
    update_counter.get()
    fig = Figure()
    ax = fig.subplots()
    df = model.datacollector.get_model_vars_dataframe()
    # A measure that the collector never created is an error, not something to
    # plot around: a typo in a measure name has to fail loudly.
    if isinstance(measure, str):
        measures = [measure]
    elif isinstance(measure, dict | list | tuple):
        measures = list(measure)
    else:
        measures = []
    for m in measures:
        if m not in df.columns:
            raise KeyError(missing_measure_message(m, df.columns))

    marker = "o" if len(df) == 1 else None
    left, right = split_measures(measures, secondary_y)
    axes = dict.fromkeys(left, ax) | dict.fromkeys(right, ax.twinx() if right else ax)

    if isinstance(measure, str):
        ax.plot(df.loc[:, measure], marker=marker)
        ax.set_ylabel(measure)
    elif isinstance(measure, dict):
        for m, color in measure.items():
            if color is None:
                raise ValueError(
                    f"Color for measure '{m}' cannot be None; "
                    "provide a color or use a list of measures instead."
                )
            axes[m].plot(df.loc[:, m], label=m, color=color, marker=marker)
    elif isinstance(measure, list | tuple):
        for i, m in enumerate(measure):
            # Each axis has its own color cycle, so say which color is next
            axes[m].plot(df.loc[:, m], label=m, color=f"C{i}", marker=marker)

    if right:
        right_ax = axes[right[0]]
        ax.set_ylabel(", ".join(left))
        right_ax.set_ylabel(", ".join(right))
        # Above the plot, because the lines on the right would cover it
        ax.legend(
            handles=[*ax.lines, *right_ax.lines],
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=len(measures),
        )
    elif isinstance(measure, dict | list | tuple):
        ax.legend(loc="best")

    ax.set_xlabel("Step")
    # Set integer x axis, also before the first step, when only 0 fits
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, min_n_ticks=1))
    ax.grid(grid)

    if post_process is not None:
        post_process(ax)

    solara.FigureMatplotlib(
        fig, format=save_format, bbox_inches="tight", dependencies=dependencies
    )
