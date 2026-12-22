"""Tests for the Altair components of ThreadedViz."""

import json
import math

import pytest
import solara
from ipyvue import VueTemplate

from mesa import Model
from mesa.experimental.threaded_altair import (
    AltairLinePlot,
    _StreamingChart,
    _Updates,
)
from mesa.experimental.threaded_viz import ModelRun


class Counter(Model):
    """Has an attribute that changes every step and one that isn't always a number."""

    def __init__(self):
        """Create the model."""
        super().__init__(rng=1)
        self.count = 0
        self.ratio = math.nan

    def step(self):
        """Count."""
        self.count += 10
        self.ratio = [0.5, math.nan, math.inf][self.count // 10 % 3]


class Browser:
    """Applies messages to its rows in the way threaded_altair.vue does."""

    def __init__(self):
        """Start without rows."""
        self.rows = []
        self.number = 0

    def apply(self, message):
        """Apply a message, or return False if one before it was missed."""
        message = json.loads(json.dumps(message, allow_nan=False))
        if message["number"] <= self.number:
            return True
        if not message["everything"] and message["number"] != self.number + 1:
            return False
        self.number = message["number"]
        if message["everything"]:
            self.rows = []
        self.rows = [r for r in self.rows if r["time"] not in message["remove"]]
        self.rows += message["add"]
        return True

    @property
    def times(self):
        """The times that are shown."""
        return sorted(row["time"] for row in self.rows)


@pytest.fixture
def run_plot():
    """Start a run with one plot, which ends with the test."""
    runs = []

    def _run(plot):
        runs.append(ModelRun(Counter, [plot]))
        runs[-1].start()
        return runs[-1]

    yield _run
    for run in runs:
        run.close()


@pytest.mark.parametrize("window", [None, 1, 3])
def test_the_browser_has_the_rows_of_the_history(run_plot, window):
    """Also after going back and forward, when rows leave and return."""
    run = run_plot(AltairLinePlot("count", window=window))
    updates, browser = _Updates(), Browser()

    for go in ["take"] * 8 + ["back"] * 5 + ["take"] * 7:
        assert run.take(wait=True) if go == "take" else run.step_back() is None
        [history] = run.get_history()
        assert browser.apply(updates.update(history, 0))
        expected = [s["time"][0].as_py() for s in history]
        assert browser.times == expected
        assert all(row["count"] == 10 * row["time"] for row in browser.rows)
    assert run.time == 9


def test_only_changed_rows_are_sent(run_plot):
    """A step sends one row, and drawing the same entry again sends nothing."""
    run = run_plot(AltairLinePlot("count"))
    updates = _Updates()
    for _ in range(50):
        run.take(wait=True)
        message = updates.update(run.get_history()[0], 0)
    assert message["add"] == [{"time": 49.0, "count": 490}]
    assert message["remove"] == []
    assert updates.update(run.get_history()[0], 0) is message


def test_values_json_has_no_number_for_are_left_out(run_plot):
    """NaN and infinity become None, which leaves a gap in the line."""
    run = run_plot(AltairLinePlot("ratio"))
    for _ in range(4):
        run.take(wait=True)
    message = _Updates().update(run.get_history()[0], 0)
    assert [row["ratio"] for row in message["add"]] == [None, None, None, 0.5]


def test_a_page_sends_everything_again_when_asked(run_plot):
    """A browser that missed an update asks for all rows. Other pages are not affected."""
    run = run_plot(AltairLinePlot("count"))
    run.take(wait=True)
    history = solara.reactive(run.get_history()[0])

    @solara.component
    def Page():
        _StreamingChart({}, history.value)

    pages = [solara.render(Page(), handle_error=False)[1] for _ in range(2)]
    try:
        widgets = [page.find(VueTemplate).widget for page in pages]
        browser, other = Browser(), Browser()
        assert browser.apply(widgets[0].message)
        assert other.apply(widgets[1].message)
        for missed in (True, False):
            run.take(wait=True)
            history.value = run.get_history()[0]
            assert other.apply(widgets[1].message)
            if not missed:
                assert not browser.apply(widgets[0].message)
        number = widgets[1].message["number"]
        widgets[0].vue_resend(None)
        assert browser.apply(widgets[0].message)
        assert browser.times == other.times == [0, 1, 2]
        assert widgets[1].message["number"] == number
    finally:
        for page in pages:
            page.close()


def test_the_chart_has_a_line_for_each_attribute():
    """The spec names its data, so that it doesn't contain any rows."""
    spec = AltairLinePlot("count", "ratio")._spec
    assert spec["data"] == {"name": "rows"}
    assert spec["transform"][0]["fold"] == ["count", "ratio"]
    assert spec["encoding"]["color"]["sort"] == ["count", "ratio"]
    assert AltairLinePlot("count")._spec["encoding"]["y"]["title"] == "count"
