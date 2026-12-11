"""Utils shared by the visualization components."""

import solara
from matplotlib.colors import to_hex

# Matplotlib draws at 100 dpi by default, so one point is 100 / 72 pixels.
_POINTS_TO_PIXELS = 100 / 72

update_counter = solara.reactive(0)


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
