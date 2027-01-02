"""tests for matplotlib components."""

import ipyvuetify as vw
import pytest
import solara
from matplotlib.ticker import MaxNLocator, MultipleLocator

from mesa import Model
from mesa.time import Priority, Schedule
from mesa.visualization import make_plot_component
from mesa.visualization.components.matplotlib_components import PlotMatplotlib
from mesa.visualization.solara_viz import ComponentsView
from mesa.visualization.utils import get_plot_data


def test_plot_matplotlib_post_process_can_change_x_axis():
    """post_process runs after the default x label and ticks, so it can change them."""
    model = Model(rng=42)
    model.value = 1
    model.states.track_model("count", fields="value")

    axes = []
    every_five_steps = MultipleLocator(5)

    def keep_x_axis(ax):
        axes.append(ax)

    def change_x_axis(ax):
        axes.append(ax)
        ax.set_xlabel("Day")
        ax.xaxis.set_major_locator(every_five_steps)

    for post_process in (keep_x_axis, change_x_axis):
        solara.render(
            PlotMatplotlib(model, "count", post_process=post_process),
            handle_error=False,
        )

    default_ax, changed_ax = axes
    # the defaults still apply when post_process leaves the x axis alone;
    # exact type, because matplotlib's default AutoLocator subclasses MaxNLocator
    assert default_ax.get_xlabel() == "Time"
    assert type(default_ax.xaxis.get_major_locator()) is MaxNLocator
    # x axis changes made in post_process are kept
    assert changed_ax.get_xlabel() == "Day"
    assert changed_ax.xaxis.get_major_locator() is every_five_steps


def test_plot_matplotlib_uses_integer_ticks_before_the_first_step():
    """At the start of a run, time 0 is the only label on the x axis."""
    model = Model(rng=42)
    model.value = 1
    model.states.track_model("count", fields="value")

    axes = []
    solara.render(
        PlotMatplotlib(model, "count", post_process=axes.append),
        handle_error=False,
    )

    left, right = axes[0].get_xlim()
    assert [t for t in axes[0].get_xticks() if left <= t <= right] == [0]


class _Counter(Model):
    """Adds 1 to the value in each step, and 0.5 between two steps and after one."""

    def __init__(self, rng=None):
        super().__init__(rng=rng)
        self.value = 0.0
        self.states.track_model("count", fields="value")
        self.schedule_event(self.add_half, at=1.5)
        self.schedule_event(self.add_half, at=2, priority=Priority.LOW)

    def add_half(self):
        self.value += 0.5

    def step(self):
        self.value += 1


VALUES = {0: 0, 1: 1, 2: 3, 3: 4}


def _get_line(ax):
    (line,) = ax.lines
    return dict(zip(line.get_xdata(), line.get_ydata()))


def test_plot_has_the_value_at_every_time_unit():
    """A plot has the state after all events at each time that the model has left."""
    model = _Counter()
    axes = []
    plot, _ = make_plot_component("count", post_process=axes.append)

    for time in (0, 1, 1.5, 2, 2.5, 3):
        model.run_until(time)
        _, rc = solara.render(plot(model), handle_error=False)
        rc.close()
        expected = {t: v for t, v in VALUES.items() if t < time}
        assert _get_line(axes[-1]) == expected

    # The recorder also stores the time at which a run ends
    model.stop()
    solara.render(plot(model), handle_error=False)[1].close()
    assert _get_line(axes[-1]) == VALUES


def test_plot_on_a_closed_page_has_the_whole_run():
    """Opening another page later shows what happened before."""
    model = _Counter()
    axes = []
    components = [
        (lambda model: solara.Text("First page"), 0),
        make_plot_component("count", page=1, post_process=axes.append),
    ]
    _, rc = solara.render(ComponentsView(components, model), handle_error=False)
    try:
        model.run_for(3)
        model.stop()
        assert not axes
        rc.find(vw.Tabs).widget.v_model = 1
        assert _get_line(axes[-1]) == VALUES
    finally:
        rc.close()


def test_plot_records_on_its_schedule():
    """A schedule sets the times of the points, and each schedule has its own rows."""
    model = _Counter()
    every = Schedule()
    fifth = Schedule(interval=5)
    get_plot_data(model, "count", schedule=every)
    get_plot_data(model, "count", schedule=fifth)
    model.run_for(11)

    slow, _ = get_plot_data(model, "count", schedule=fifth)
    fast, _ = get_plot_data(model, "count", schedule=every)
    default, _ = get_plot_data(model, "count")

    assert list(slow.index) == [0, 5, 10]
    assert list(fast.index) == list(range(11))
    # No schedule means every time unit, and shares the rows of Schedule()
    assert list(default.index) == list(fast.index)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_plot_draws_the_times_of_its_schedule(backend):
    """The page records and draws the state at the times of the schedule."""
    model = _Counter()
    drawn = []

    def keep(plot):
        drawn.append(plot)
        return plot

    component, _ = make_plot_component(
        "count", backend=backend, post_process=keep, schedule=Schedule(interval=5)
    )
    component.connect(model)
    model.run_for(11)
    solara.render(component(model), handle_error=False)[1].close()

    if backend == "matplotlib":
        times = drawn[0].lines[0].get_xdata()
    else:
        times = drawn[0].data["Time"]
    assert list(times) == [0, 5, 10]
