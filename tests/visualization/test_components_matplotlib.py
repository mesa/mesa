"""tests for matplotlib components."""

import ipyvuetify as vw
import solara
from matplotlib.ticker import MaxNLocator, MultipleLocator

from mesa import Model
from mesa.time import Priority
from mesa.visualization import make_plot_component
from mesa.visualization.components.matplotlib_components import PlotMatplotlib
from mesa.visualization.solara_viz import ComponentsView
from mesa.visualization.utils import get_plot_data


def test_plot_matplotlib_post_process_can_change_x_axis():
    """post_process runs after the default x label and ticks, so it can change them."""
    model = Model(rng=42)
    model.value = 1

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
            PlotMatplotlib(model, "value", post_process=post_process),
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

    axes = []
    solara.render(
        PlotMatplotlib(model, "value", post_process=axes.append),
        handle_error=False,
    )

    left, right = axes[0].get_xlim()
    assert [t for t in axes[0].get_xticks() if left <= t <= right] == [0]


class _Counter(Model):
    """Adds 1 to the value in each step, and 0.5 between two steps and after one."""

    def __init__(self, rng=None):
        super().__init__(rng=rng)
        self.value = 0
        self.schedule_event(self.add_half, at=1.5)
        self.schedule_event(self.add_half, at=2, priority=Priority.LOW)

    def add_half(self):
        self.value += 0.5

    def step(self):
        self.value += 1


VALUES = {0: 0, 1: 1, 1.5: 1.5, 2: 3, 3: 4}


def _get_line(ax):
    (line,) = ax.lines
    return dict(zip(line.get_xdata(), line.get_ydata()))


def test_plot_has_the_value_at_every_time():
    """A plot has the state after all events at a time, also between the steps."""
    model = _Counter()
    axes = []
    plot, _ = make_plot_component("value", post_process=axes.append)

    for time in range(4):
        _, rc = solara.render(plot(model), handle_error=False)
        rc.close()
        assert _get_line(axes[-1]) == {t: v for t, v in VALUES.items() if t <= time}
        model.run_for(1)


def test_plot_on_a_closed_page_has_the_whole_run():
    """Opening another page later shows what happened before."""
    model = _Counter()
    axes = []
    components = [
        (lambda model: solara.Text("First page"), 0),
        make_plot_component("value", page=1, post_process=axes.append),
    ]
    _, rc = solara.render(ComponentsView(components, model), handle_error=False)
    try:
        model.run_for(3)
        assert not axes
        rc.find(vw.Tabs).widget.v_model = 1
        assert _get_line(axes[-1]) == VALUES
    finally:
        rc.close()


def test_plot_waits_for_the_end_of_a_run():
    """While the model runs, a plot only has the times that are complete."""
    model = _Counter()
    data = get_plot_data(model, "value")
    seen = []

    def look():
        seen.append(data.to_pandas()["value"].to_list())

    model.schedule_event(look, at=1, priority=Priority.LOW)
    model.run_for(1)

    assert seen == [[0]]
    assert data.to_pandas()["value"].to_list() == [0, 1]
