"""Utils shared by the visualization components."""

import solara
from matplotlib.colors import to_hex

from mesa.mesa_logging import create_module_logger

logger = create_module_logger(__name__)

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


def missing_measure_message(measure, columns) -> str:
    """Describe a measure that the collector never created.

    Args:
        measure: The measure the plot was asked for.
        columns: The columns of the collected dataframe.

    Returns:
        str: A message naming the measure and the measures that do exist.
    """
    available = ", ".join(sorted(str(column) for column in columns)) or "none"
    return (
        f"Measure {measure!r} is not in the collected data and is not plotted. "
        f"Collected measures: {available}."
    )


def report_missing_measure(measure, columns, reported=None) -> None:
    """Log that a measure the plot was asked for was never collected.

    A plot component re-renders on every step, so the same line would otherwise
    be logged again and again. ``reported`` is the set of measures one plot
    component has already reported: pass the same set on every render and each
    missing measure is logged once for that plot.

    Args:
        measure: The measure the plot was asked for.
        columns: The columns of the collected dataframe.
        reported: The set of measures this plot component has already logged.
            When None, the message is logged every time.
    """
    if reported is not None:
        if measure in reported:
            return
        reported.add(measure)
    logger.warning(missing_measure_message(measure, columns))
