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

from mesa.experimental.data_collection import Dataset, ModelState, Recorder

if TYPE_CHECKING:
    from mesa.model import Model

# Matplotlib draws at 100 dpi by default, so one point is 100 / 72 pixels.
_POINTS_TO_PIXELS = 100 / 72

# The names of the states that the plots of the app show, see record_plotted_states
plotted_states: list[str] = []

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


def split_fields(fields, secondary_y) -> tuple[list, list]:
    """Split the fields of a plot between the left and the right y-axis.

    Args:
        fields: All fields of the plot.
        secondary_y: The field(s) that go on the right axis.

    Returns:
        tuple[list, list]: The fields on the left and those on the right axis.
    """
    chosen = [secondary_y] if isinstance(secondary_y, str) else list(secondary_y)
    for m in chosen:
        if m not in fields:
            raise ValueError(
                f"secondary_y has {m!r}, which isn't one of the fields of the plot: "
                f"{', '.join(map(str, fields))}."
            )
    left = [m for m in fields if m not in chosen]
    if chosen and not left:
        raise ValueError("secondary_y can't have all fields of the plot.")
    return left, [m for m in fields if m in chosen]


def record_plotted_states(model: Model) -> None:
    """Start a recorder for each state of the model that ``make_plot_component`` named.

    The page calls this when it opens, so a plot on a page that isn't open also has the
    whole run. Other states are left alone, because recording a state can stop the model,
    for example if an attribute is only set at the end of the run.
    """
    for state in model.states:
        if isinstance(state, ModelState) and state.name in plotted_states:
            _record_for_plots(model, state)


def _record_for_plots(model: Model, state: ModelState) -> Dataset:
    """Return the recorded history of a state, which all its plots share."""
    plots = vars(model).setdefault("_plot_data", {})
    if state.name not in plots:
        plots[state.name] = Recorder(model).record(state, name="plot")
    return plots[state.name]


def get_plot_data(
    model: Model, state: str, fields: str | Iterable[str] | None = None
) -> tuple[pd.DataFrame, str | Iterable[str]]:
    """Return the recorded history of a state of the model, and what to plot of it.

    The history starts when the page opens, see :func:`record_plotted_states`. Without
    ``make_plot_component``, it starts when the plot is first drawn.

    Args:
        model: The model to plot.
        state: The name of a state that was made with ``model.states.track_model``.
        fields: The names of one or more fields of the state. Without it, all of them.

    Raises:
        ValueError: If the model doesn't have the state, or the state doesn't have a field.
    """
    found = model.states.get(state) if isinstance(state, str) else None
    if not isinstance(found, ModelState):
        raise ValueError(
            f"The model has no state {state!r} to plot.\n"
            "A plot shows a state of the model, and doesn't read a DataCollector.\n"
            "Add one to the model, with the names of its attributes or properties:\n"
            'self.states.track_model("population", fields=["n_wolves", "n_sheep"])'
        )
    if fields is None:
        fields = found.columns if len(found.columns) > 1 else found.columns[0]
    names = [fields] if isinstance(fields, str) else list(dict.fromkeys(fields))
    for name in names:
        if name not in found.columns:
            raise ValueError(
                f"The state {state!r} has no field {name!r}, only "
                f"{', '.join(found.columns)}."
            )

    history = _record_for_plots(model, found).to_pandas().set_index("time")
    # A recorder stores a time when the model leaves it, so add the current moment
    history.loc[model.time] = found.data
    return history[names].astype(float), fields
