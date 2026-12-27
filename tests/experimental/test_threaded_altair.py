"""Tests for the Altair components of ThreadedViz."""

import json
import math

import networkx as nx
import pyarrow as pa
import pytest
import solara
from ipyvue import VueTemplate

from mesa import Model
from mesa.discrete_space import CellAgent, Network, OrthogonalMooreGrid
from mesa.experimental.threaded_altair import (
    AltairLinePlot,
    AltairSpaceView,
    _LineUpdates,
    _SpaceUpdates,
    _StreamingChart,
)
from mesa.experimental.threaded_viz import ModelRun
from mesa.visualization.components import AgentPortrayalStyle

SPEC = {"mark": "line"}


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
        """Start without a chart."""
        self.spec = None
        self.rows = []
        self.number = 0

    def apply(self, message):
        """Apply a message, or return False if one before it was missed."""
        message = json.loads(json.dumps(message, allow_nan=False))
        if message["number"] <= self.number:
            return True
        if not message["spec"] and message["number"] != self.number + 1:
            return False
        self.number = message["number"]
        if message["spec"]:
            self.spec, self.rows = message["spec"], []
        assert {row["key"] for row in self.rows}.issuperset(message["remove"])
        self.rows = [r for r in self.rows if r["key"] not in message["remove"]]
        self.rows += message["add"]
        assert len({row["key"] for row in self.rows}) == len(self.rows)
        return True

    @property
    def times(self):
        """The times that are shown."""
        return sorted(row["time"] for row in self.rows)

    @property
    def looks(self):
        """What the rows show, without their keys."""
        return sorted(
            json.dumps({**row, "key": 0}, sort_keys=True) for row in self.rows
        )

    @property
    def painted(self):
        """What the rows show, in the order in which they are painted."""
        names = self.spec["usermeta"]["sort"]
        rows = sorted(self.rows, key=lambda row: [row[name] for name in names])
        return [{**row, "key": 0} for row in rows]


@pytest.fixture
def run_plot():
    """Start a run with one component, which ends with the test."""
    runs = []

    def _run(component, make_model=Counter):
        runs.append(ModelRun(make_model, [component]))
        runs[-1].start()
        return runs[-1]

    yield _run
    for run in runs:
        run.close()


@pytest.mark.parametrize("window", [None, 1, 3])
def test_the_browser_has_the_rows_of_the_history(run_plot, window):
    """Also when an earlier history is shown again, so that rows leave and return."""
    run = run_plot(AltairLinePlot("count", window=window))
    updates, browser = _LineUpdates(), Browser()
    histories = []
    for _ in range(10):
        run.take(wait=True)
        histories.append(list(run.get_history()[0]))

    for i in [*range(8), *range(6, 1, -1), *range(3, 10)]:
        history = histories[i]
        assert browser.apply(updates.update(SPEC, history, 0))
        expected = [s["time"][0].as_py() for s in history]
        assert browser.times == expected
        assert all(row["count"] == 10 * row["time"] for row in browser.rows)


def test_the_last_entry_can_be_replaced(run_plot):
    """There can be two entries for the last time, and only the second one is kept."""
    run = run_plot(AltairLinePlot("count"))
    updates, browser = _LineUpdates(), Browser()
    for _ in range(3):
        run.take(wait=True)
    history = list(run.get_history()[0])
    browser.apply(updates.update(SPEC, history, 0))

    values = {"time": [2.0], "count": [99.0]}
    history[-1] = pa.RecordBatch.from_pydict(values, schema=history[-1].schema)
    browser.apply(updates.update(SPEC, history, 0))
    assert [row["count"] for row in browser.rows] == [0, 10, 99]


def test_only_changed_rows_are_sent(run_plot):
    """A step sends one row, and drawing the same entry again sends nothing."""
    run = run_plot(AltairLinePlot("count"))
    updates = _LineUpdates()
    for _ in range(50):
        run.take(wait=True)
        message = updates.update(SPEC, run.get_history()[0], 0)
    assert message["add"] == [{"time": 49.0, "count": 490, "key": 49.0}]
    assert message["remove"] == []
    assert message["spec"] is None
    assert updates.update(SPEC, run.get_history()[0], 0) is message


def test_values_json_has_no_number_for_are_left_out(run_plot):
    """NaN and infinity become None, which leaves a gap in the line."""
    run = run_plot(AltairLinePlot("ratio"))
    for _ in range(4):
        run.take(wait=True)
    message = _LineUpdates().update(SPEC, run.get_history()[0], 0)
    assert [row["ratio"] for row in message["add"]] == [None, None, None, 0.5]


def test_a_page_sends_everything_again_when_asked(run_plot):
    """A browser that missed an update asks for all rows. Other pages are not affected."""
    run = run_plot(AltairLinePlot("count"))
    run.take(wait=True)
    history = solara.reactive(run.get_history()[0])

    @solara.component
    def Page():
        _StreamingChart(_LineUpdates, SPEC, history.value)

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


class Town(Model):
    """People who move, arrive and leave on a grid, while the houses never change."""

    def __init__(self, houses=30, people=5):
        """Create the model."""
        super().__init__(rng=1)
        self.grid = OrthogonalMooreGrid((10, 10), random=self.random)
        for cell in list(self.grid.all_cells)[:houses]:
            House(self).cell = cell
        self.arrive(people)

    def arrive(self, number):
        """Let new people arrive."""
        for _ in range(number):
            Person(self).cell = self.grid.all_cells.select_random_cell()

    def step(self):
        """Everyone moves. In every fourth step all leave, and later others arrive."""
        people = self.agents_by_type.get(Person, [])
        if self.time % 4 == 0:
            for person in list(people):
                person.remove()
        elif self.time % 4 == 2:
            self.arrive(3)
        for person in people:
            person.wealth += 1
            person.cell = self.grid.all_cells.select_random_cell()


class House(CellAgent):
    """Never changes."""


class Person(CellAgent):
    """Gets richer, which changes the color."""

    wealth = 0


def look(agent):
    """Return the style of a house, or of a person with a color that is a number."""
    if isinstance(agent, House):
        return AgentPortrayalStyle(color="tab:brown", marker="s", zorder=0)
    return AgentPortrayalStyle(color=agent.wealth, tooltip={"wealth": agent.wealth})


def test_the_browser_has_the_agents_of_the_entry(run_plot):
    """The rows are those of a new chart, also when an earlier entry is shown again."""
    run = run_plot(AltairSpaceView(look), Town)
    updates, browser = _SpaceUpdates(), Browser()
    entries = []
    for _ in range(15):
        run.take(wait=True)
        entries.append(run.get_history()[0][0])
    for i in [*range(12), *range(10, 3, -1), *range(5, 15)]:
        shown = entries[i]
        assert browser.apply(updates.update(*shown, 0))

        new = Browser()
        assert new.apply(_SpaceUpdates().update(*shown, 0))
        assert browser.looks == new.looks
        assert browser.spec["layer"] == new.spec["layer"]
        assert browser.painted == new.painted


def test_only_changed_agents_are_sent(run_plot):
    """The houses are sent once, and drawing the same entry again sends nothing."""
    run = run_plot(AltairSpaceView(look), lambda: Town(people=2))
    updates = _SpaceUpdates()
    run.take(wait=True)
    first = updates.update(*run.get_history()[0][0], 0)
    assert len(first["add"]) == 32

    run.take(wait=True)
    [[shown]] = run.get_history()
    message = updates.update(*shown, 0)
    assert message["spec"] is None
    assert len(message["add"]) == len(message["remove"]) == 2
    assert updates.update(*shown, 0) is message


def test_the_last_agent_in_a_cell_stays_on_top(run_plot):
    """Also when only an agent below it changes, so that only that one is sent."""

    class Crowd(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((2, 2), random=self.random)
            for _ in range(3):
                Person(self).cell = self.grid[0, 0]

        def step(self):
            self.agents[0].wealth += 1

    def look(agent):
        return AgentPortrayalStyle(color="#ff0000" if agent.wealth else "#0000ff")

    run = run_plot(AltairSpaceView(look), Crowd)
    updates, browser = _SpaceUpdates(), Browser()
    for sent in (3, 1):
        run.take(wait=True)
        message = updates.update(*run.get_history()[0][0], 0)
        assert len(message["add"]) == sent
        assert browser.apply(message)
    colors = [row["viz_fill_color"] for row in browser.painted]
    assert colors == ["#ff0000", "#0000ff", "#0000ff"]


def test_a_network_is_only_sent_once(run_plot):
    """The nodes and edges are part of the chart, and only the agent changes."""

    class Line(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = Network(nx.path_graph(3), random=self.random)
            CellAgent(self).cell = self.grid[0]

        def step(self):
            self.agents[0].cell = self.grid[1]

    run = run_plot(AltairSpaceView(lambda _: AgentPortrayalStyle()), Line)
    updates, browser = _SpaceUpdates(), Browser()
    numbers, charts = [], []
    for _ in range(3):
        run.take(wait=True)
        message = updates.update(*run.get_history()[0][0], 0)
        assert browser.apply(message)
        numbers.append(message["number"])
        charts.append(message["spec"] is not None)
        assert len(browser.rows) == 1
    # Nothing is sent when the agent stays where it is
    assert numbers == [1, 2, 2]
    assert charts == [True, False, False]
