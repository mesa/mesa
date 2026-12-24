"""Tests for running a model on its own thread behind a queue."""

import random
import threading
import time

import ipyvuetify as vw
import networkx as nx
import numpy as np
import pytest
import solara

from mesa import Model
from mesa.discrete_space import CellAgent, Network, OrthogonalMooreGrid, VoronoiGrid
from mesa.experimental.data_collection import DataRecorder
from mesa.experimental.mesa_signals import (
    ModelSignals,
    Observable,
    ObservableSignals,
    computed_property,
)
from mesa.experimental.threaded_viz import (
    LinePlot,
    ModelRun,
    SpaceView,
    ThreadedViz,
)
from mesa.time import Schedule
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.space_drawers import VoronoiSpaceDrawer


class Walkers(Model):
    """Agents on a random walk. Remembers which threads used the model."""

    def __init__(self, stop_at=None, fail_at=None, step_time=0):
        """Create the model, which can stop or fail at a time."""
        super().__init__(rng=1)
        self.stop_at, self.fail_at, self.step_time = stop_at, fail_at, step_time
        self.threads = set()
        self.steps_run = 0
        self.grid = OrthogonalMooreGrid((10, 10), random=self.random)
        for _ in range(20):
            CellAgent(self).cell = self.grid.select_random_empty_cell()

    @property
    def x_sum(self):
        """Sum of the x coordinates, which every step changes."""
        self.threads.add(threading.current_thread().name)
        return sum(agent.cell.coordinate[0] for agent in self.agents)

    def step(self):
        """Move every agent."""
        self.steps_run += 1
        self.threads.add(threading.current_thread().name)
        for agent in self.agents:
            time.sleep(self.step_time / 20)
            agent.cell = agent.cell.neighborhood.select_random_cell()
        if self.time == self.fail_at:
            raise RuntimeError("out of food")
        if self.time == self.stop_at:
            self.stop()


def style(agent):
    """Draw every agent the same."""
    return AgentPortrayalStyle()


def wait_until(condition, timeout=30):
    """Wait for something another thread does."""
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


@pytest.fixture
def start():
    """Start runs that end with the test."""
    runs = []

    def _start(make_model, components=(), **kwargs):
        run = ModelRun(make_model, list(components), **kwargs)
        runs.append(run)
        run.start()
        return run

    yield _start
    for run in runs:
        run.close()


def take_all(run):
    """Take entries until the run has ended."""
    while run.take(wait=True):
        pass


def test_entries_match_a_run_without_threads(start):
    """Every step is shown once, in order, with the values a recorder stores."""
    run = start(lambda: Walkers(stop_at=30), [LinePlot("x_sum")])
    take_all(run)
    [plot] = run.get_history()

    model = Walkers(stop_at=30)
    recorder = DataRecorder(model)
    model.data_registry.track_model(model, "plot", "x_sum").record(recorder)
    model.run_until(30)
    expected = recorder.get_table_dataframe("plot")

    assert [batch["time"][0].as_py() for batch in plot] == list(range(31))
    assert [batch["x_sum"][0].as_py() for batch in plot] == list(expected["x_sum"])


def test_components_show_the_same_step(start):
    """The space and the plot agree, although agents move during a step."""
    space, plot = SpaceView(style), LinePlot("x_sum")
    run = start(lambda: Walkers(step_time=0.002), [space, plot])
    for _ in range(20):
        run.take(wait=True)
        [[(_, agents)], rows] = run.get_history()
        assert agents["loc"][:, 0].sum() == rows[-1]["x_sum"][0].as_py()


class Arrivals(Model):
    """An event-driven model, with events between whole times."""

    def __init__(self):
        """Schedule an arrival every 0.75."""
        super().__init__(rng=1)
        self.waiting = 0
        self.schedule_recurring(self.arrive, Schedule(interval=0.75, start=0.75))
        self.schedule_event(self.stop, at=2.5)

    def arrive(self):
        """Add someone to the queue."""
        self.waiting += 1


def test_an_event_driven_model_has_an_entry_for_each_time(start):
    """What happens between two whole times is shown too."""
    run = start(Arrivals, [LinePlot("waiting")])
    take_all(run)
    [plot] = run.get_history()
    shown = {batch["time"][0].as_py(): batch["waiting"][0].as_py() for batch in plot}
    assert shown == {0: 0, 0.75: 1, 1: 1, 1.5: 2, 2: 2, 2.25: 3, 2.5: 3}


def test_a_later_entry_for_the_same_time_replaces_the_first(start):
    """A handler that stops the model gives a second entry for the last time."""

    class StopsInHandler(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.value = 0
            self.observe("model", ModelSignals.TIME_ADVANCING, self.check)

        def check(self, signal):
            if self.time == 2:
                self.stop()

    run = start(StopsInHandler, [LinePlot("value")], queue_size=1)
    take_all(run)
    [plot] = run.get_history()
    assert [batch["time"][0].as_py() for batch in plot] == [0, 1, 2]
    run.step_back()
    assert run.time == 1


def test_the_space_view_draws_the_network_of_that_step(start):
    """Edges the model adds later are not in an entry that waits in the queue."""

    class Growing(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = Network(nx.path_graph(9), random=self.random, capacity=1)
            CellAgent(self).cell = self.grid[0]

        def step(self):
            self.grid.add_connection(self.grid[0], self.grid[int(self.time) + 1])

    run = start(Growing, [SpaceView(style)])
    for _ in range(3):
        run.take(wait=True)
        wait_until(lambda: len(run._queue) == 4)
        [[(structure, _)]] = run.get_history()
        assert structure.graph.number_of_edges() == 8 + run.time


def test_the_space_view_copies_a_network_only_when_it_changes():
    """Entries share one copy of the graph until a node or an edge changes."""
    model = Walkers()
    model.grid = Network(nx.path_graph(5), random=model.random)
    take = SpaceView(style).connect(model)
    cells = model.grid
    changes = [
        lambda: cells.add_connection(cells[0], cells[2]),
        lambda: cells.remove_connection(cells[0], cells[2]),
        lambda: cells.remove_cell(cells[4]),
    ]
    first, _ = take()
    assert take()[0] is first
    seen = [first]
    for change in changes:
        change()
        structure, _ = take()
        assert structure is not seen[-1]
        assert take()[0] is structure
        seen.append(structure)
    assert [s.graph.number_of_edges() for s in seen] == [4, 5, 4, 3]
    assert [len(s.pos) for s in seen] == [5, 5, 5, 4]


def test_space_view_preserves_voronoi_geometry_after_cell_removal(start):
    """A historical Voronoi snapshot keeps its geometry after later removals."""
    points = [
        [8.050029237453803, 8.079407897364938],
        [5.15325561042142, 2.858013800881416],
        [0.5393070238165643, 3.8336888078551823],
        [4.0847320541999865, 0.45275193902445166],
        [0.4875771072716806, 9.991761150650714],
        [6.523691115879878, 2.3451020166982395],
        [4.349475522251421, 9.741861932592554],
        [8.976776081085488, 8.44231037608741],
        [3.924046643347782, 4.9302301873174255],
        [6.766893518310661, 0.6080271295805606],
        [5.555961169207234, 2.714516045301015],
        [8.796511733349222, 0.6421443731219101],
    ]  # 12 cells

    def edge_count(grid):
        ax = VoronoiSpaceDrawer(grid).draw_matplotlib()
        return len(ax.collections[0].get_segments())

    # Derive expected geometry from the same deterministic fixture/removal order.
    reference = VoronoiGrid(points, random=random.Random(1))
    expected = [edge_count(reference)]
    for _ in range(3):
        reference.remove_cell(next(iter(reference.all_cells.cells)))
        expected.append(edge_count(reference))
    assert expected[0] == 57  # the example from the discussion: 12 cells -> 57 edges

    class Shrinking(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = VoronoiGrid(points, random=self.random)

        def step(self):
            cells = list(self.grid.all_cells.cells)
            if len(cells) > 1:
                self.grid.remove_cell(cells[0])

    models = []

    def make_model():
        models.append(Shrinking())
        return models[-1]

    run = start(make_model, [SpaceView(style)], queue_size=4)
    snapshots = []
    for index, expected_edges in enumerate(expected):
        run.take(wait=True)
        wait_until(lambda: len(run._queue) == 4)
        # Queue full: model is blocked after producing 4 snapshots ahead of this one,
        # so at least 4 subsequent removals have already occurred on the live grid.
        assert len(run._queue) == 4
        assert len(list(models[0].grid.all_cells.cells)) <= len(points) - (index + 1)

        [[(structure, _)]] = run.get_history()
        snapshots.append((structure, expected_edges))

        ax = structure.draw_matplotlib()
        assert len(ax.collections[0].get_segments()) == expected_edges
        chart = structure.draw_altair()
        assert len(chart.data) == expected_edges * 2

    # Mutating live grid polygon coordinates must not affect historical snapshots.
    live_polygon = next(iter(models[0].grid.all_cells.cells)).properties["polygon"]
    live_polygon[0][0] = 999999.0
    live_polygon[0][1] = 999999.0
    for structure, expected_edges in snapshots:
        ax = structure.draw_matplotlib()
        assert len(ax.collections[0].get_segments()) == expected_edges
        chart = structure.draw_altair()
        assert len(chart.data) == expected_edges * 2


def test_the_space_view_keeps_what_was_shown(start):
    """An entry doesn't change when the model moves on."""
    run = start(Walkers, [SpaceView(style)], queue_size=1)
    run.take(wait=True)
    [[(_, agents)]] = run.get_history()
    before = agents["loc"].copy()
    for _ in range(5):
        run.take(wait=True)
    np.testing.assert_array_equal(agents["loc"], before)
    [[(_, later)]] = run.get_history()
    assert not np.array_equal(later["loc"], before)


@pytest.mark.parametrize("queue_size", [1, 4])
def test_the_model_waits_when_the_queue_is_full(start, queue_size):
    """The model is never more than queue_size steps ahead of the display."""
    models = []

    def make_model():
        models.append(Walkers())
        return models[0]

    run = start(make_model, queue_size=queue_size)
    run.take(wait=True)
    for shown in range(5):
        assert run.time == shown
        wait_until(lambda shown=shown: models[0].time == shown + queue_size)
        time.sleep(0.02)
        assert models[0].time == shown + queue_size
        run.take(wait=True)


def test_window_limits_the_history(start):
    """Each component gets the entries it draws, and no more."""
    run = start(
        lambda: Walkers(stop_at=10),
        [LinePlot("x_sum", window=3), LinePlot("x_sum")],
    )
    take_all(run)
    short, full = run.get_history()
    assert [batch["time"][0].as_py() for batch in short] == [8, 9, 10]
    assert len(full) == 11


def test_an_error_is_reported_after_the_steps_before_it(start):
    """What the model did before the error can still be shown."""
    run = start(lambda: Walkers(fail_at=3))
    wait_until(lambda: run.error is not None)
    assert not run.finished
    take_all(run)
    assert run.finished
    assert run.time == 2
    assert str(run.error) == "out of food"


def test_an_error_while_creating_the_model(start):
    """It ends the run like an error in a step."""
    run = start(lambda: Walkers(unknown=1))
    assert not run.take(wait=True)
    assert run.finished
    assert isinstance(run.error, TypeError)


class Savings(Model):
    """Adds the rate to the total at each of the given times."""

    def __init__(self, rate=1, start=0, times=range(1, 11)):
        """Schedule the payments, and record what a model's own recorder sees."""
        super().__init__(rng=1)
        self._rate, self.total = rate, start
        self.threads = set()
        for at in times:
            self.schedule_event(self.pay, at=at)
        self.schedule_event(self.stop, at=at)
        self.data_registry.track_model(self, "savings", ["rate", "total"])
        self.recorder = DataRecorder(self, {"savings": {}})

    @property
    def rate(self):
        """What is added each time."""
        return self._rate

    @rate.setter
    def rate(self, rate):
        """A higher rate also gives a bonus, which is an event of its own."""
        self.threads.add(threading.current_thread().name)
        self._rate = rate
        self.schedule_event(self.pay_bonus, at=self.time)

    def pay(self):
        """Add the rate."""
        self.total += self.rate

    def pay_bonus(self):
        """Add a fixed amount."""
        self.total += 1000


class RateAndTotal:
    """A component that keeps what it got for each time."""

    window = None

    def connect(self, model):
        """Read the time, the rate and the total, and keep the model."""
        self.model = model
        return lambda: (model.time, model.rate, model.total)


@pytest.mark.parametrize("queue_size", [1, 4])
@pytest.mark.parametrize("gap", [1, 0.1])
def test_a_new_value_is_used_after_the_queued_entries(start, queue_size, gap):
    """From the first time that wasn't calculated yet, also between whole steps."""
    times = [round(gap * i, 1) for i in range(1, 11)]
    component = RateAndTotal()
    run = start(lambda: Savings(times=times), [component], queue_size=queue_size)
    run.take(wait=True)
    wait_until(lambda: len(run._queue) == queue_size)
    run.set_parameter("rate", 5)
    run.set_parameter("rate", 10)  # only the last value counts
    take_all(run)

    [history] = run.get_history()
    expected, total = [(0, 1, 0)], 0
    for i, at in enumerate(times, start=1):
        total += 1 if i <= queue_size else 10
        total += 1000 if i == queue_size + 1 else 0
        expected.append((at, 1 if i <= queue_size else 10, total))
    assert history == expected

    # The model's own recorder, which records at whole times, saw the same
    recorded = component.model.recorder.get_table_dataframe("savings")
    rows = list(recorded[["time", "rate", "total"]].itertuples(index=False, name=None))
    assert rows == [row for row in expected if row[0] % 1 == 0]


class Clock(Model):
    """Reacts to time and to its rate, instead of using events."""

    rate = Observable()

    @computed_property
    def minutes(self):
        """The time in minutes."""
        return self.time * 60

    def __init__(self):
        """Subscribe before the run does."""
        super().__init__(rng=1)
        self.rate = 1
        self.at_time, self.at_rate = [], []
        assert self.minutes == 0  # so that it depends on time from here on
        self.observe("time", ObservableSignals.CHANGED, self.on_time)
        self.observe("rate", ObservableSignals.CHANGED, self.on_rate)

    def on_time(self, signal):
        """Remember the rate at each time."""
        self.at_time.append((self.time, self.rate))

    def on_rate(self, signal):
        """Remember what the computed property was when the rate changed."""
        self.at_rate.append((self.time, self.minutes))


def test_the_models_own_time_handlers_use_a_new_value(start):
    """And a handler of the parameter reads computed properties at the new time."""
    models = []

    def make_model():
        models.append(Clock())
        return models[-1]

    run = start(make_model, [], queue_size=1)
    run.take(wait=True)
    run.set_parameter("rate", 5)
    while run.time < 3:
        run.take(wait=True)
    # The entry for time 1 can be in the queue before the new value is set
    [model] = models
    [(changed_at, minutes)] = model.at_rate
    assert changed_at in (1, 2)
    assert minutes == changed_at * 60
    assert model.at_time[:3] == [(t, 5 if t >= changed_at else 1) for t in (1, 2, 3)]


def test_a_parameter_the_model_does_not_have(start):
    """It ends the run with an error instead of adding an unused attribute."""
    run = start(Savings, [RateAndTotal()], queue_size=1)
    run.take(wait=True)
    run.set_parameter("rat", 5)
    take_all(run)
    assert isinstance(run.error, AttributeError)
    assert "'rat' can't change during a run" in str(run.error)


@pytest.mark.parametrize("queue_size", [1, 4])
def test_close_ends_a_waiting_model_thread(queue_size):
    """A model that waits for room doesn't stay behind after a reset."""
    before = set(threading.enumerate())
    run = ModelRun(Walkers, [], queue_size=queue_size)
    close = run.start()
    [thread] = set(threading.enumerate()) - before
    wait_until(lambda: len(run._queue) == queue_size)
    close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not run.take(wait=True)


class Times:
    """A component that keeps the time of each entry."""

    def __init__(self, window):
        """Create the component with the given window."""
        self.window = window

    def connect(self, model):
        """Read the time."""
        return lambda: model.time


@pytest.mark.parametrize("steps_back", [0, 2, 100])
def test_stepping_back_shows_what_was_shown_before(start, steps_back):
    """Every component gets the same history again, in both directions."""
    components = [Times(1), Times(3), Times(None)]
    run = start(lambda: Walkers(stop_at=8), components, steps_back=steps_back)
    shown = {}
    while run.take(wait=True):
        shown[run.time] = run.get_history()
    assert shown[8] == [[8], [6, 7, 8], list(range(9))]
    assert len(run._history[0]) == min(9, 1 + steps_back)  # no more is kept

    first = max(0, 8 - steps_back)
    for expected in range(7, first - 1, -1):
        run.step_back()
        assert (run.time, run.get_history()) == (expected, shown[expected])
        assert not run.finished
    assert not run.can_step_back
    run.step_back()
    assert run.time == first

    for expected in range(first + 1, 9):
        assert run.take()
        assert (run.time, run.get_history()) == (expected, shown[expected])
    assert run.finished
    assert not run.take()


def test_going_forward_again_continues_with_the_queue(start):
    """No entry is skipped or shown twice, and the model waits meanwhile."""
    run = start(Walkers, [Times(None)], queue_size=1)
    for _ in range(4):
        run.take(wait=True)
    run.step_back()
    run.step_back()
    times = [run.time]
    for _ in range(5):
        run.take(wait=True)
        times.append(run.time)
    assert times == [1, 2, 3, 4, 5, 6]
    assert run.get_history() == [list(range(7))]


def test_stepping_back_while_waiting_for_the_model(start):
    """The entries stay in order, and the step goes forward from the earlier one."""
    models = []

    def make_model():
        models.append(Stuck())
        return models[-1]

    run = start(make_model, [Sum()], queue_size=1)
    run.take(wait=True)
    run.take(wait=True)
    waiting = threading.Thread(target=run.take, args=(True,))
    waiting.start()
    wait_until(lambda: models[0].time == 2)
    run.step_back()
    assert run.time == 0
    models[0].go_on.set()
    waiting.join()
    assert run.time == 1
    run.take(wait=True)
    assert run.time == 2


def test_steps_back_can_not_be_negative():
    """Without room for the entry that is shown, nothing could be drawn."""
    with pytest.raises(ValueError, match="steps_back can't be negative, got -1"):
        ModelRun(Walkers, [], steps_back=-1)


def test_queue_size_must_be_positive():
    """Without room for one entry the model could never start."""
    with pytest.raises(ValueError, match="queue_size"):
        ModelRun(Walkers, [], queue_size=0)


class Sum:
    """A component that only shows a number, so it is quick to draw."""

    window = 1

    def __init__(self, draw_time=0):
        """Create the component, which can be made slow to draw."""
        self.draw_time = draw_time
        self.drawn = []

    def connect(self, model):
        """Read the sum at each step."""
        return lambda: model.x_sum

    def draw(self, history):
        """Show the last sum."""
        time.sleep(self.draw_time)
        self.drawn.append(history[-1])
        solara.Text(f"Sum: {history[-1]}")


class Page:
    """A rendered ThreadedViz, used through its buttons."""

    def __init__(self, make_model=Walkers, components=None, **kwargs):
        """Render the page and wait for the first entry."""
        self.models = []

        def make(**params):
            self.models.append(make_model(**params))
            return self.models[-1]

        page = ThreadedViz(
            make,
            [Sum()] if components is None else components,
            play_interval=1,
            **kwargs,
        )
        # The layout is what shows the sidebar
        _, self.rc = solara.render(
            solara.AppLayout(children=[page]), handle_error=False
        )
        self.wait_for_time(0)

    def button(self, *labels):
        """Return the button with one of the labels, or None."""
        for button in self.rc.find(vw.Btn).widgets:
            if button.children[0] in labels:
                return button
        return None

    def click(self, *labels):
        """Click a button once it can be clicked.

        Another thread may still be drawing the page after the previous click.
        """
        wait_until(lambda: self.button(*labels) and not self.button(*labels).disabled)
        self.button(*labels).click()

    def texts(self):
        """Return all texts on the page."""
        return [
            child
            for html in self.rc.find(vw.Html, tag="span").widgets
            for child in html.children
            if isinstance(child, str)
        ]

    @property
    def time(self):
        """The model time on the page."""
        times = [t for t in self.texts() if t.startswith("Time: ")]
        return float(times[0].removeprefix("Time: ")) if times else None

    def wait_for_time(self, time):
        """Wait until the page shows at least this time."""
        wait_until(lambda: self.time is not None and self.time >= time)


@pytest.fixture
def make_page():
    """Render pages that are closed with the test."""
    pages = []

    def _make(*args, **kwargs):
        pages.append(Page(*args, **kwargs))
        return pages[-1]

    yield _make
    for page in pages:
        page.rc.close()


def test_step_shows_one_step(make_page):
    """Each click moves the display by one step."""
    page = make_page()
    for expected in (1, 2, 3):
        page.click("Step")
        page.wait_for_time(expected)
        time.sleep(0.05)
        assert page.time == expected


def test_only_the_model_thread_uses_the_model(make_page):
    """Drawing, playing and stepping don't read or run the model."""
    page = make_page(components=[SpaceView(style), LinePlot("x_sum")])
    page.click("▶")
    page.wait_for_time(1)
    page.click("❚❚")
    page.click("Step")
    assert page.models[0].threads == {"mesa-model"}


def test_pause_stops_the_display_and_the_model(make_page):
    """After a pause nothing moves, and Step continues with the next step."""
    page = make_page()
    page.click("▶")
    page.wait_for_time(3)
    page.click("❚❚")
    time.sleep(0.5)
    shown = page.time
    model_time = page.models[0].time
    time.sleep(0.2)
    assert page.time == shown
    assert page.models[0].time == model_time <= shown + 4
    page.click("Step")
    page.wait_for_time(shown + 1)
    assert page.time == shown + 1


def test_pausing_and_playing_during_a_slow_step(make_page):
    """There is one model thread, so no step is run twice or skipped."""
    page = make_page(lambda: Walkers(step_time=0.05))
    for _ in range(3):
        page.click("▶", "❚❚")
        page.click("▶", "❚❚")
        page.click("Step")
    page.wait_for_time(3)
    model = page.models[0]
    # The model waits once the queue is full, so then its values don't change
    wait_until(lambda: model.time == page.time + 4)
    assert model.steps_run == model.time
    assert model.threads == {"mesa-model"}


def test_reset_starts_a_new_model(make_page):
    """The old model's thread ends, and the new model starts at time 0."""
    page = make_page()
    old_threads = [t for t in threading.enumerate() if t.name == "mesa-model"]
    assert old_threads
    page.click("▶")
    page.wait_for_time(3)
    page.click("Reset")
    wait_until(lambda: len(page.models) == 2 and page.time == 0)
    page.click("Step")
    page.wait_for_time(1)
    wait_until(lambda: not any(thread.is_alive() for thread in old_threads))


class Stuck(Model):
    """Its second step only ends when the test says so."""

    def __init__(self):
        """Create the model."""
        super().__init__(rng=1)
        self.x_sum = 0
        self.go_on = threading.Event()

    def step(self):
        """Wait in the second step."""
        if self.time == 2:
            self.go_on.wait(timeout=10)


def test_step_does_not_block_the_page(make_page):
    """Every click still counts, once the model has finished the step."""
    page = make_page(Stuck)
    page.click("Step")
    page.wait_for_time(1)
    page.click("Step")
    page.click("Step")
    [model] = page.models
    assert model.time == 2  # still in the step
    assert page.time == 1
    model.go_on.set()
    page.wait_for_time(3)
    time.sleep(0.05)
    assert page.time == 3


def test_reset_during_a_long_step(make_page):
    """The page goes on with a new model, without waiting for the old one."""
    page = make_page(Stuck)
    page.click("Step")
    page.wait_for_time(1)
    page.click("Step")
    page.click("Reset")
    wait_until(lambda: len(page.models) == 2 and page.time == 0)
    page.click("Step")
    page.wait_for_time(1)
    assert page.models[0].time == 2  # still in the step
    for model in page.models:
        model.go_on.set()


def test_the_last_step_is_shown_before_the_page_stops(make_page):
    """A model that stops can't be played further, and Reset still works."""
    page = make_page(lambda: Walkers(stop_at=6))
    page.click("▶")
    wait_until(lambda: page.button("▶", "❚❚").disabled)
    assert page.time == 6
    assert page.button("Step").disabled
    page.click("Reset")
    wait_until(lambda: page.time == 0)
    assert not page.button("Step").disabled


def test_an_error_is_shown_on_the_page(make_page):
    """The page stays, with the last good step and the error."""
    page = make_page(lambda: Walkers(fail_at=3))
    page.click("▶")
    wait_until(lambda: page.rc.find(vw.Alert).widgets)
    assert page.time == 2
    assert "out of food" in str(page.rc.find(vw.Alert).widget.children)


def test_pause_works_when_drawing_is_slower_than_playing(make_page):
    """A click on pause isn't held up by steps that are still to be drawn."""
    page = make_page(components=[Sum(draw_time=0.05)])
    for _ in range(5):
        page.click("▶")
        time.sleep(0.2)
        shown = page.time
        page.click("❚❚")
        wait_until(lambda: page.button("▶"))
        assert page.time <= shown + 3


def test_every_step_is_drawn_once(make_page):
    """Clicks and Solara's own updates don't draw a step again."""
    component = Sum()
    page = make_page(lambda: Walkers(stop_at=8), components=[component])
    page.click("Step")
    page.wait_for_time(1)
    page.click("▶")
    page.wait_for_time(4)
    page.click("❚❚")
    page.click("▶")
    wait_until(lambda: page.time == 8 and page.button("Step").disabled)

    model = Walkers()
    expected = [model.x_sum]
    for _ in range(8):
        model.run_for(1)
        expected.append(model.x_sum)
    assert component.drawn == expected


RATE = {"type": "SliderInt", "label": "Rate", "value": 1, "min": 1, "max": 9}
START = {"type": "SliderInt", "label": "Start", "value": 0, "min": 0, "max": 9}


def slide(page, label, value):
    """Move a slider on the page."""
    [slider] = [s for s in page.rc.find(vw.Slider).widgets if s.label == label]
    slider.v_model = value


def test_a_live_parameter_changes_the_running_model(make_page):
    """On the model thread, and a new model starts with the new values."""
    page = make_page(
        Savings,
        [LinePlot("total")],
        model_params={"rate": RATE, "start": START, "times": range(1, 1000)},
        live_params=["rate"],
    )
    slide(page, "Rate", 3)
    slide(page, "Start", 7)
    for expected in range(1, 8):  # more than the queue holds
        page.click("Step")
        page.wait_for_time(expected)
    [model] = page.models
    assert model.rate == 3
    assert model.threads == {"mesa-model"}
    assert not hasattr(model, "start")

    page.click("Reset")
    wait_until(lambda: len(page.models) == 2 and page.time == 0)
    assert page.models[1].rate == 3
    assert page.models[1].recorder.get_table_dataframe("savings")["total"][0] == 7


def test_other_parameters_wait_for_a_reset(make_page):
    """The running model isn't touched."""
    page = make_page(Savings, [LinePlot("total")], model_params={"rate": RATE})
    slide(page, "Rate", 3)
    for expected in range(1, 8):
        page.click("Step")
        page.wait_for_time(expected)
    assert page.models[0].rate == 1

    page.click("Reset")
    wait_until(lambda: len(page.models) == 2 and page.time == 0)
    assert page.models[1].rate == 3


def test_live_params_need_an_input(make_page):
    """A misspelled or fixed name would otherwise do nothing."""
    with pytest.raises(ValueError, match=r"without an input: \['rat'\]"):
        make_page(Savings, model_params={"rate": RATE}, live_params=["rat"])


def test_back_shows_the_previous_step(make_page):
    """The model isn't touched, and playing goes on from the step that is shown."""
    component = Sum()
    page = make_page(lambda: Walkers(stop_at=8), components=[component])
    assert page.button("Back").disabled
    for expected in (1, 2, 3):
        page.click("Step")
        page.wait_for_time(expected)
    first_time = list(component.drawn)
    for expected in (2, 1):
        page.click("Back")
        wait_until(lambda expected=expected: page.time == expected)
    page.click("Step")
    wait_until(lambda: page.time == 2)
    page.click("▶")
    wait_until(lambda: page.time == 8 and page.button("Step").disabled)

    model = Walkers()
    expected = [model.x_sum]
    for _ in range(8):
        model.run_for(1)
        expected.append(model.x_sum)
    assert first_time == expected[:4]
    assert component.drawn == [*expected[:4], expected[2], expected[1], *expected[2:]]
    assert page.models[0].steps_run == 8

    # Also after the end, from where it can go forward again
    page.click("Back")
    wait_until(lambda: page.time == 7 and not page.button("Step").disabled)
