"""Tests for the visualization utils."""

import datetime
from unittest.mock import Mock

import altair as alt
import numpy as np
import pandas as pd
import pytest
import solara
from IPython.display import display

from mesa.visualization.utils import (
    convert_to_vega_color,
    convert_to_vega_value,
    draw_altair_chart,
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


def _chart(rows):
    """A point chart with the given number of rows."""
    return alt.Chart(pd.DataFrame({"x": range(rows)})).mark_point().encode(x="x:Q")


def test_draw_altair_chart_accepts_chart_at_limit():
    """5000 rows is still allowed."""
    with alt.data_transformers.enable("default"):
        draw_altair_chart(_chart(5000))


@pytest.mark.parametrize(
    "build",
    [
        lambda chart: chart,
        lambda chart: alt.layer(_chart(1), chart),
        lambda chart: alt.hconcat(_chart(1), chart),
        lambda chart: alt.vconcat(_chart(1), chart),
    ],
    ids=["single", "layer", "hconcat", "vconcat"],
)
def test_draw_altair_chart_rejects_chart_over_limit(build):
    """Every kind of chart reports the limit and keeps Altair's own error."""
    with (
        alt.data_transformers.enable("default"),
        pytest.raises(alt.MaxRowsError, match="disable_max_rows") as error,
    ):
        draw_altair_chart(build(_chart(5001)))

    assert isinstance(error.value.__cause__, alt.MaxRowsError)
    assert "5001" in str(error.value.__cause__)


def test_draw_altair_chart_respects_a_raised_limit():
    """A user's own limit is the one that is checked."""
    with alt.data_transformers.enable("default", max_rows=6000):
        draw_altair_chart(_chart(6000))
        with pytest.raises(alt.MaxRowsError):
            draw_altair_chart(_chart(6001))


def test_draw_altair_chart_accepts_transformer_without_limit(tmp_path, monkeypatch):
    """The json transformer stores data in files and has no row limit."""
    monkeypatch.chdir(tmp_path)
    with alt.data_transformers.enable("json"):
        draw_altair_chart(_chart(5001))


def test_draw_altair_chart_passes_other_errors_through():
    """A chart that fails for another reason reports that reason."""
    chart = Mock()
    chart.to_dict.side_effect = ValueError("bad encoding")
    with (
        alt.data_transformers.enable("default"),
        pytest.raises(ValueError, match="bad encoding"),
    ):
        draw_altair_chart(chart)


def test_altair_chart_stays_in_the_page(solara_test, page_session):
    """New data is drawn in the same chart, also if it comes in faster than every 100 ms.

    ``solara.FigureAltair`` makes a new chart each time, and waits for 100 ms without
    new data before it draws.
    """
    count = solara.reactive(1)

    @solara.component
    def Chart():
        rows = pd.DataFrame({"x": range(count.value)})
        draw_altair_chart(alt.Chart(rows).mark_point().encode(x="x").interactive())

    display(Chart())
    canvas = page_session.locator(".vega-embed canvas")
    canvas.wait_for()
    canvas.evaluate("canvas => { window.firstCanvas = canvas; }")
    before = canvas.screenshot()
    for _ in range(30):
        count.value += 1
        page_session.wait_for_timeout(20)

    assert canvas.screenshot() != before
    assert canvas.evaluate("canvas => canvas === window.firstCanvas")


def test_new_altair_chart_cleans_up_the_old_one(solara_test, page_session):
    """Vega keeps a chart in memory until it's told that the chart is gone."""
    size = solara.reactive(1)

    @solara.component
    def Chart():
        # Another mark needs another chart
        draw_altair_chart(_chart(3).mark_point(size=size.value))

    display(Chart())
    page_session.locator(".vega-embed canvas").wait_for()
    browser = page_session.context.new_cdp_session(page_session)

    def count_elements():
        browser.send("HeapProfiler.collectGarbage")
        return browser.send("Memory.getDOMCounters")["nodes"]

    before = count_elements()
    for _ in range(10):
        size.value += 1
        page_session.wait_for_timeout(100)

    assert count_elements() < before + 100
