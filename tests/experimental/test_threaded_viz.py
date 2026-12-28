"""Tests for running a model on its own thread behind a queue."""

import copy
import sys
import threading
import time

import ipyvuetify as vw
import pytest
import solara

from mesa import Model
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from mesa.experimental.threaded_viz import LinePlot, ModelRun, SpaceView, ThreadedViz
from mesa.time import Schedule
from mesa.visualization.components import AgentPortrayalStyle


class Walkers(Model):
    """Agents on a random walk. Remembers which threads used the model."""

    def __init__(self, stop_at=None, fail_at=None, step_time=0):
        """Create the model, which can stop or fail at a time."""
        super().__init__(rng=1)
        self.stop_at, self.fail_at, self.step_time = stop_at, fail_at, step_time
        self.threads = set()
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
        self.threads.add(threading.current_thread().name)
        for agent in self.agents:
            time.sleep(self.step_time / 20)
            agent.cell = agent.cell.neighborhood.select_random_cell()
        if self.time == self.fail_at:
            raise RuntimeError("out of food")
        if self.time == self.stop_at:
            self.stop()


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


def space_view():
    """Show every agent the same."""
    return SpaceView(lambda agent: AgentPortrayalStyle())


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

    def _start(make_model, *components, **kwargs):
        runs.append(ModelRun(make_model, components, **kwargs))
        runs[-1].start()
        return runs[-1]

    yield _start
    for run in runs:
        run.close()


def take_all(run):
    """Take entries until the run has ended."""
    while run.take():
        pass


@pytest.mark.parametrize("model_class", [Walkers, Planner])
def test_entries_match_a_run_without_threads(start, model_class):
    """Every step is there once, also if the model runs a copy of itself."""
    run = start(
        lambda: model_class(stop_at=10), LinePlot("x_sum"), LinePlot("x_sum", window=3)
    )
    take_all(run)

    model = Walkers()
    expected = [(0, model.x_sum)]
    for _ in range(10):
        model.run_for(1)
        expected.append((model.time, model.x_sum))
    assert run.history == [expected, expected[-3:]]


def test_an_event_driven_model_has_an_entry_for_each_time(start):
    """What happens between two whole times is shown too."""
    run = start(Arrivals, LinePlot("waiting"))
    take_all(run)
    [plot] = run.history
    assert plot == [(0, 0), (0.75, 1), (1, 1), (1.5, 2), (2, 2), (2.25, 3), (2.5, 3)]


def test_entries_stay_in_order_if_several_clicks_wait(start):
    """Each click waits for the model in its own thread."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # so that the threads get in each other's way
    try:
        for _ in range(20):
            run = start(lambda: Walkers(stop_at=50), LinePlot("time"))
            clicks = [threading.Thread(target=take_all, args=(run,)) for _ in range(4)]
            for click in clicks:
                click.start()
            for click in clicks:
                click.join()
            assert run.history == [[(time, time) for time in range(51)]]
    finally:
        sys.setswitchinterval(interval)


def test_components_show_the_same_step(start):
    """The model goes on during this, but an entry doesn't change anymore."""
    run = start(lambda: Walkers(step_time=0.002), space_view(), LinePlot("x_sum"))
    entries = []
    for _ in range(20):
        run.take()
        [[(_, agents)], rows] = run.history
        entries.append((agents["loc"], rows[-1][1]))
    assert len({x_sum for _, x_sum in entries}) > 1
    for positions, x_sum in entries:
        assert positions[:, 0].sum() == x_sum


@pytest.mark.parametrize("queue_size", [1, 4])
def test_the_model_waits_for_the_display_until_it_is_closed(queue_size):
    """It is never more than queue_size steps ahead."""
    model = Walkers()
    before = set(threading.enumerate())
    run = ModelRun(lambda: model, [], queue_size)
    close = run.start()
    [thread] = set(threading.enumerate()) - before
    for shown in range(5):
        run.take()
        wait_until(lambda ahead=shown + queue_size: model.time == ahead)
        time.sleep(0.02)
        assert (run.time, model.time) == (shown, shown + queue_size)
    close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_an_error_is_reported_after_the_steps_before_it(start):
    """What the model did before the error can still be shown."""
    run = start(lambda: Walkers(fail_at=3))
    wait_until(lambda: run.error is not None)
    assert not run.finished
    take_all(run)
    assert run.finished
    assert run.time == 2
    assert str(run.error) == "out of food"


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

    def __init__(self, make_model=Walkers, *components, model_params=None):
        """Render the page and wait for the first entry."""
        self.models = []

        def make(**params):
            self.models.append(make_model(**params))
            return self.models[-1]

        page = ThreadedViz(make, components or [Sum()], model_params, play_interval=0)
        # The layout is what shows the sidebar
        page = solara.AppLayout(children=[page])
        _, self.rc = solara.render(page, handle_error=False)
        self.wait_for_time(0)

    def button(self, *labels):
        """Return the button with one of the labels, or None."""
        buttons = self.rc.find(vw.Btn).widgets
        return next((b for b in buttons if b.children[0] in labels), None)

    def click(self, *labels):
        """Click a button once it can be clicked."""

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

    @property
    def time(self):
        """The model time on the page."""
        for html in self.rc.find(vw.Html, tag="span").widgets:
            if str(html.children[0]).startswith("Time: "):
                return float(html.children[0].removeprefix("Time: "))
        return None

    def wait_for_time(self, time):
        """Wait until the page shows this time."""
        wait_until(lambda: self.time == time)

    def play_to_the_end(self):
        """Play until the model has stopped."""
        self.click("▶")
        wait_until(lambda: self.button("▶", "❚❚").disabled)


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


def test_only_the_model_thread_uses_the_model(make_page):
    """Drawing the space and a plot doesn't read it."""
    page = make_page(lambda: Walkers(stop_at=3), space_view(), LinePlot("x_sum"))
    page.play_to_the_end()
    assert page.models[0].threads == {"mesa-model"}


def test_play_pause_and_step(make_page):
    """After a pause nothing moves, and Step continues with the next step."""
    page = make_page()
    [model] = page.models
    page.click("▶")
    wait_until(lambda: page.time >= 3)
    page.click("❚❚")
    time.sleep(0.5)
    shown = page.time
    for step in range(3):
        page.wait_for_time(shown + step)
        time.sleep(0.2)
        assert page.time == shown + step
        assert model.time == shown + step + 4
        page.click("Step")


def test_every_step_is_drawn_once(make_page):
    """Also when drawing is slow, and pause doesn't have to wait for more steps."""
    component = Sum(draw_time=0.05)
    page = make_page(lambda: Walkers(stop_at=30), component)
    page.click("Step")
    for _ in range(3):
        page.click("▶")
        time.sleep(0.2)
        shown = page.time
        page.click("❚❚")
        wait_until(lambda: page.button("▶"))
        assert page.time <= shown + 3
    page.play_to_the_end()

    model = Walkers()
    expected = [model.x_sum]
    for _ in range(30):
        model.run_for(1)
        expected.append(model.x_sum)
    assert component.drawn == expected


class Stuck(Model):
    """Its second step only ends when the test says so."""

    x_sum = 0

    def __init__(self):
        """Create the model."""
        super().__init__(rng=1)
        self.go_on = threading.Event()

    def step(self):
        """Wait in the second step."""
        if self.time == 2:
            self.go_on.wait(timeout=10)


def test_a_long_step_does_not_block_the_page(make_page):
    """Clicks still count, and Reset doesn't wait for the old model."""
    page = make_page(Stuck)
    old_threads = [t for t in threading.enumerate() if t.name == "mesa-model"]
    page.click("▶")
    page.wait_for_time(1)
    time.sleep(0.1)  # the model is in the long step then, and the page waits for it
    page.click("Reset")
    page.wait_for_time(0)
    for _ in range(3):
        page.click("Step")
    page.wait_for_time(1)
    assert page.models[0].time == 2
    for model in page.models:
        model.go_on.set()
    page.wait_for_time(3)
    wait_until(lambda: not any(thread.is_alive() for thread in old_threads))


def test_a_new_parameter_waits_for_a_reset(make_page):
    """The page ends with the last step, and Reset starts a new model."""
    slider = {"type": "SliderInt", "label": "Stop", "value": 3, "min": 1, "max": 9}
    page = make_page(model_params={"stop_at": slider, "step_time": 0})
    page.rc.find(vw.Slider).widget.v_model = 5
    page.play_to_the_end()
    assert page.time == 3
    assert page.button("Step").disabled

    page.click("Reset")
    page.wait_for_time(0)
    page.play_to_the_end()
    assert page.time == 5


def test_an_error_is_shown_on_the_page(make_page):
    """The page stays, with the last good step and the error."""
    page = make_page(lambda: Walkers(fail_at=3))
    page.play_to_the_end()
    assert page.time == 2
    assert "out of food" in str(page.rc.find(vw.Alert).widget.children)
