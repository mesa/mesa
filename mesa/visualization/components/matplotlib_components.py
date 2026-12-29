"""Matplotlib based solara components for plotting model measures."""

from __future__ import annotations

import functools
from collections.abc import Callable

import matplotlib.pyplot as plt
import solara
from matplotlib.figure import Figure

from mesa.visualization.utils import get_plot_data, update_counter


def make_mpl_plot_component(
    measure: str | dict[str, str] | list[str] | tuple[str],
    post_process: Callable | None = None,
    page: int = 0,
    save_format="png",
    grid=False,
):
    """Create a plotting function for a specified measure.

    Args:
        measure (str | dict[str, str] | list[str] | tuple[str]): Name(s) of the
            model attribute(s) to plot.
        post_process: a user-specified callable to do post-processing called with the Axes instance.
        page: Page number where the plot should be displayed.
        save_format: save format of figure in solara backend
        grid: Bool to draw grid or not.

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
        )

    MakePlotMatplotlib.connect = functools.partial(get_plot_data, measure=measure)
    return (MakePlotMatplotlib, page)


@solara.component
def PlotMatplotlib(
    model,
    measure,
    dependencies: list[any] | None = None,
    post_process: Callable | None = None,
    save_format="png",
    grid=False,
):
    """Create a Matplotlib-based plot for a measure or measures.

    Args:
        model (mesa.Model): The model instance.
        measure (str | dict[str, str] | list[str] | tuple[str]): Name(s) of the
            model attribute(s) to plot.
        dependencies (list[any] | None): Optional dependencies for the plot.
        post_process: a user-specified callable to do post-processing called with the Axes instance.
        save_format: format used for saving the figure.
        grid: Bool to draw grid or not.

    Returns:
        solara.FigureMatplotlib: A component for rendering the plot.
    """
    update_counter.get()
    fig = Figure()
    ax = fig.subplots()
    df = get_plot_data(model, measure).to_pandas().set_index("time")
    marker = "o" if len(df) == 1 else None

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
            ax.plot(df.loc[:, m], label=m, color=color, marker=marker)
        ax.legend(loc="best")
    elif isinstance(measure, list | tuple):
        for m in measure:
            ax.plot(df.loc[:, m], label=m, marker=marker)
        ax.legend(loc="best")

    ax.set_xlabel("Time")
    # Set integer x axis, also before the first step, when only 0 fits
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, min_n_ticks=1))
    ax.grid(grid)

    if post_process is not None:
        post_process(ax)

    solara.FigureMatplotlib(
        fig, format=save_format, bbox_inches="tight", dependencies=dependencies
    )
