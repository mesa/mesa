"""Tests for running a model on its own thread behind a queue."""

import copy
import functools
import threading
import time

import ipyvuetify as vw
import networkx as nx
import numpy as np
import pyarrow as pa
import pytest
import solara

from mesa import Model
from mesa.discrete_space import CellAgent, Network, OrthogonalMooreGrid
from mesa.experimental.data_collection import Recorder
from mesa.experimental.mesa_signals import (
    ModelSignals,
)
from mesa.experimental.threaded_viz import (
    LinePlot,
    ModelRun,
    SpaceView,
    ThreadedViz,
)
from mesa.time import Schedule
from mesa.visualization.components import AgentPortrayalStyle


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
    plot_data = Recorder(model).record(model.states.track_model("plot", "x_sum"))
    model.run_until(30)
    expected = plot_data.to_pandas()

    assert [batch["time"][0].as_py() for batch in plot] == list(range(31))
    assert [batch["x_sum"][0].as_py() for batch in plot] == list(expected["x_sum"])


def test_a_line_can_start_with_a_whole_number(start):
    """An average is often 0 until there is something to average."""

    class Harvest(Model):
        share = 0

        def step(self):
            self.share += 0.5

    run = start(Harvest, [LinePlot("share")])
    for _ in range(3):
        assert run.take(wait=True)
    [history] = run.get_history()
    assert [snapshot["share"][0].as_py() for snapshot in history] == [0, 0.5, 1]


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


class Planner(Walkers):
    """Runs a copy of itself before each step."""

    is_plan = False

    def step(self):
        """Look ahead, and move the agents."""
        if not self.is_plan:
            plan = copy.deepcopy(self)
            plan.is_plan = True
            plan.run_for(10)
        super().step()


def test_a_copy_that_the_model_runs_is_not_shown(start):
    """It doesn't add entries, so it also doesn't wait for room in the queue."""
    shown = []
    for make_model in (Walkers, Planner):
        run = start(functools.partial(make_model, stop_at=6), [LinePlot("x_sum")])
        take_all(run)
        [history] = run.get_history()
        shown.append((run.taken, pa.Table.from_batches(history).to_pydict()))
    assert shown[1] == shown[0]
    assert shown[1][1]["time"] == list(range(7))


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
            play_interval=0,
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

        def clicked():
            button = self.button(*labels)
            if button is None or button.disabled:
                return False
            try:
                button.click()
            except ValueError:  # Solara is replacing its handler
                return False
            return True

        wait_until(clicked)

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


class Epidemic(Model):
    """Ends once nobody is sick, in a handler that runs after that of the page."""

    def __init__(self):
        """Start with three sick people."""
        super().__init__(rng=1)
        self.x_sum = 3
        self.schedule_event(self.watch, at=0.5)

    def watch(self):
        """Look at the number of sick people at the end of each time."""
        self.observe("model", ModelSignals.TIME_ADVANCING, self.check)

    def step(self):
        """Let one person recover."""
        self.x_sum -= 1

    def check(self, signal):
        """Stop, and change the state as well."""
        if self.x_sum == 0:
            self.x_sum = -1
            self.stop()


def test_the_page_ends_with_the_last_state(make_page):
    """The second entry for the last time is drawn too."""
    page = make_page(Epidemic)
    page.click("▶")
    wait_until(lambda: "Sum: -1" in page.texts())
    assert page.time == 3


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
    """Also when drawing takes longer than the time between two steps."""
    component = Sum(draw_time=0.05)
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


def slide(page, label, value):
    """Move a slider on the page."""
    [slider] = [s for s in page.rc.find(vw.Slider).widgets if s.label == label]
    slider.v_model = value


def test_a_new_parameter_waits_for_a_reset(make_page):
    """The running model isn't touched."""
    slider = {"type": "SliderInt", "label": "Stop", "value": 3, "min": 1, "max": 9}
    page = make_page(model_params={"stop_at": slider, "step_time": 0})
    slide(page, "Stop", 5)
    page.click("▶")
    wait_until(lambda: page.button("▶", "❚❚").disabled)
    assert page.time == 3

    page.click("Reset")
    wait_until(lambda: len(page.models) == 2 and page.time == 0)
    page.click("▶")
    wait_until(lambda: page.button("▶", "❚❚").disabled)
    assert page.time == 5
