"""Tests for the visualization utils."""

import pytest

from mesa.visualization.utils import convert_to_vega_color


@pytest.mark.parametrize(
    ("color", "keep_alpha", "expected"),
    [
        ("tab:orange", True, "#ff7f0eff"),
        ("C0", True, "#1f77b4ff"),
        ((1, 0.5, 0), True, "#ff8000ff"),
        ((1, 0, 0, 0.5), True, "#ff000080"),
        ("none", True, "#00000000"),
        ("rgb(255, 0, 0)", True, "rgb(255, 0, 0)"),
        (None, True, None),
        ("tab:orange", False, "#ff7f0e"),
        ((1, 0, 0, 0.5), False, "#ff0000"),
        ("none", False, "none"),
        ("None", False, "None"),
        ("rgb(255, 0, 0)", False, "rgb(255, 0, 0)"),
    ],
)
def test_convert_to_vega_color(color, keep_alpha, expected):
    """Matplotlib colors become hex, "none" without alpha and unknown colors stay."""
    assert convert_to_vega_color(color, keep_alpha=keep_alpha) == expected
