"""Tests for the visualization utils."""

import datetime

import numpy as np
import pytest

from mesa.visualization.utils import (
    convert_to_vega_color,
    convert_to_vega_value,
    get_marker_zoom,
)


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


@pytest.mark.parametrize(
    ("kind", "sign"),
    [(int, 1), (int, -1), (np.int64, 1), (np.int64, -1), (np.uint64, 1)],
)
def test_convert_to_vega_value_integer_limits(kind, sign):
    """Only integers outside JavaScript's safe range become text."""
    safe = kind(sign * (2**53 - 1))
    unsafe = kind(sign * 2**53)
    assert convert_to_vega_value(safe) is safe
    assert convert_to_vega_value(unsafe) == str(unsafe)


@pytest.mark.parametrize("value", [True, False, float(2**53)])
def test_convert_to_vega_value_booleans_and_floats(value):
    """Booleans and floats pass through unchanged."""
    assert convert_to_vega_value(value) is value


def test_convert_to_vega_value_timedelta64_becomes_text():
    """NumPy timedelta64 is converted to text; supported types still pass through."""
    assert convert_to_vega_value(np.timedelta64(5, "D")) == "5 days"

    datetime64 = np.datetime64("2024-01-01")
    assert convert_to_vega_value(datetime64) is datetime64

    integer = np.int64(7)
    assert convert_to_vega_value(integer) is integer

    python_datetime = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)
    assert convert_to_vega_value(python_datetime) is python_datetime


@pytest.mark.parametrize(
    ("size", "keeps_aspect", "zoom"),
    [
        # Matplotlib fits a square space in its 610x448 plot area as 448x448,
        # and a wide one as 610x203
        ((448, 448), True, 1),
        ((224, 224), True, 0.5),
        ((610, 203), True, 1),
        ((1220, 407), True, 2),
        # A plot that may be stretched is limited by its smaller side
        ((610, 448), False, 1),
        ((1220, 448), False, 1),
        (("container", 448), True, 1),
    ],
)
def test_get_marker_zoom(size, keeps_aspect, zoom):
    """The zoom compares a plot with the size Matplotlib draws the space at."""
    assert get_marker_zoom(*size, keeps_aspect) == pytest.approx(zoom)
