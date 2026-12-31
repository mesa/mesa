"""Utils shared by the visualization components."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Iterable
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import solara
from matplotlib.colors import to_hex

from mesa.experimental.data_collection import ModelState
from mesa.experimental.mesa_signals import ModelSignals

if TYPE_CHECKING:
    from mesa.model import Model

# Matplotlib draws at 100 dpi by default, so one point is 100 / 72 pixels.
_POINTS_TO_PIXELS = 100 / 72

# Width and height in pixels that Matplotlib's default figure leaves for the plot.
_MATPLOTLIB_PLOT_SIZE = (610, 448)

# Vega parameter that scales the agents' markers with the plot.
_MARKER_ZOOM = "marker_zoom"

update_counter = solara.reactive(0)


def get_marker_zoom(width, height, keeps_aspect=True):
    """Return how much larger a plot is than Matplotlib draws the same space.

    Matplotlib's image is scaled as a whole, so a marker always covers the same
    part of a cell. Scaling Altair's markers by this factor does the same.

    Args:
        width: Width of the plot in pixels.
        height: Height of the plot in pixels.
        keeps_aspect: Whether the plot has the proportions of the space, so that it
            fills Matplotlib's plot area in one direction only.

    Returns:
        The zoom factor, or 1 for a size that isn't a number, such as "container".
    """
    if not all(isinstance(size, int | float) for size in (width, height)):
        return 1
    zooms = (width / _MATPLOTLIB_PLOT_SIZE[0], height / _MATPLOTLIB_PLOT_SIZE[1])
    return max(zooms) if keeps_aspect else min(zooms)


def force_update():  # noqa: D103
    update_counter.value += 1


def check_altair_row_limit(chart):
    """Raise a readable error if a chart has more rows than Altair allows.

    Solara renders a chart through Altair's ``_repr_mimebundle_``, which catches
    every exception and returns an empty bundle, so a chart over the row limit
    only fails with ``KeyError: 0``. This converts the chart first, so that
    Altair's ``MaxRowsError`` reaches the user. Call it before each
    ``solara.FigureAltair``.

    Args:
        chart: The Altair chart that is about to be drawn.

    Raises:
        altair.MaxRowsError: If a dataset of the chart is over the row limit.
    """
    import altair as alt  # noqa: PLC0415

    # Converting takes time on every update, so skip it when the limit is lifted
    if alt.data_transformers.options.get("max_rows", 5000) is None:
        return

    try:
        # The same conversion that Altair does when Solara renders the chart
        chart.to_dict(context={"pre_transform": False})
    except alt.MaxRowsError as error:
        raise alt.MaxRowsError(
            "The chart has more rows than Altair allows (5000 by default). "
            "To lift the limit, call alt.data_transformers.disable_max_rows() "
            "once before starting SolaraViz."
        ) from error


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


def convert_to_vega_color(color, keep_alpha=True):
    """Convert a Matplotlib color, such as "tab:orange" or a tuple, to a hex string.

    Vega doesn't know Matplotlib's names and tuples, so colors are converted
    before they are handed to Altair.

    Args:
        color: Any color Matplotlib accepts. Other colors, such as a CSS
            "rgb(...)" string, are returned unchanged.
        keep_alpha: Whether to keep the color's alpha. Use False where a separate
            alpha sets the opacity. Then "none" is returned unchanged, because
            without its alpha it would be black.

    Returns:
        The color as "#rrggbbaa", or as "#rrggbb" when keep_alpha is False.
    """
    if not keep_alpha and isinstance(color, str) and color.lower() == "none":
        return color
    try:
        return to_hex(color, keep_alpha=keep_alpha)
    except ValueError:
        return color


def convert_to_vega_value(value):
    """Return a value for Altair chart data: the value itself or its text.

    The chart is sent to the browser as JSON, so only numbers, strings, booleans,
    datetimes and None are kept. Integers outside JavaScript's safe range are
    shown as text to avoid rounding. An Enum member is shown by its name, also for an
    ``IntEnum`` or ``StrEnum``. Anything else, such as a UUID, a date or a tuple,
    is shown as its text.

    Args:
        value: A value to put in the chart's data, such as a tooltip value.

    Returns:
        The value, or ``str(value)``.
    """
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, np.timedelta64):
        return str(value)
    if isinstance(value, int | np.integer) and abs(int(value)) >= 2**53:
        return str(value)
    if value is None or isinstance(
        value, str | int | float | bool | np.generic | datetime.datetime
    ):
        return value
    return str(value)


def split_measures(measures, secondary_y) -> tuple[list, list]:
    """Split the measures of a plot between the left and the right y-axis.

    Args:
        measures: All measures of the plot.
        secondary_y: The measure(s) that go on the right axis.

    Returns:
        tuple[list, list]: The measures on the left and those on the right axis.
    """
    chosen = [secondary_y] if isinstance(secondary_y, str) else list(secondary_y)
    for m in chosen:
        if m not in measures:
            raise ValueError(
                f"secondary_y has {m!r}, which isn't one of the measures of the plot: "
                f"{', '.join(map(str, measures))}."
            )
    left = [m for m in measures if m not in chosen]
    if chosen and not left:
        raise ValueError("secondary_y can't have all measures of the plot.")
    return left, [m for m in measures if m in chosen]


class PlotData:
    """The values of model attributes over time, for a plot.

    It takes a snapshot each time before the model's time moves on.
    """

    def __init__(self, model: Model, attributes: tuple[str, ...]):
        """Take the first snapshot, and one for every later time.

        Args:
            model: The model to plot.
            attributes: The names of the model attributes, which are numbers.
        """
        self._model = model
        # Without a type, an attribute that is 0 first could not be 0.5 later
        schema = dict.fromkeys(attributes, float)
        self._state = ModelState("plot", model, list(attributes), schema=schema)
        self._rows = {}
        self._take()
        model.observe("model", ModelSignals.TIME_ADVANCING, self._take)

    def _take(self, signal=None):
        self._rows[self._model.time] = self._read()

    def _read(self) -> dict[str, float]:
        # As numbers, because a copy of the model also copies them
        return self._state.take_snapshot(self._model.time).to_pylist()[0]

    def to_pandas(self) -> pd.DataFrame:
        """Return a row for every time until now, with ``time`` as the first column."""
        rows = self._rows.copy()
        # Another thread can be in the middle of a step, so its state isn't shown yet
        if not self._model._run_active:
            rows[self._model.time] = self._read()
        return pd.DataFrame(list(rows.values()), dtype=float)


def get_plot_data(model: Model, measure: str | Iterable[str]) -> PlotData:
    """Return the data of a plot, which is made the first time that you ask for it.

    It is kept on the model. So it also has the values from while the plot was on a page
    that wasn't open, and all plots of the same attributes share it.

    Args:
        model: The model to plot.
        measure: The names of one or more attributes of the model.

    Raises:
        AttributeError: If the model doesn't have one of the attributes.
    """
    attributes = (
        (measure,) if isinstance(measure, str) else tuple(dict.fromkeys(measure))
    )
    plots = vars(model).setdefault("_plot_data", {})
    if attributes not in plots:
        try:
            plots[attributes] = PlotData(model, attributes)
        except AttributeError as error:
            if error.name not in attributes:  # it comes from inside a property
                raise
            raise AttributeError(
                f"{error}.\n"
                "A plot shows attributes of the model, and doesn't read a DataCollector.\n"
                "Turn the reporter into a property of the model, and use its name here."
            ) from error
    return plots[attributes]
