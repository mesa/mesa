"""Tests for plots that show a state of the model."""

import ipyvuetify as vw
import pytest
import solara

from mesa import DataCollector, Model
from mesa.time import Priority
from mesa.visualization import make_plot_component
from mesa.visualization.solara_viz import ComponentsView
from mesa.visualization.utils import get_plot_data


class Counter(Model):
    """Adds 1 to the value in each step, and 0.5 between two steps and after one."""

    def __init__(self):  # noqa: D107
        super().__init__(rng=42)
        self.value = 0
        self.double = 0
        self.states.track_model("count", ["value", "double"])
        self.datacollector = DataCollector({"Old value": "value"})
        self.schedule_event(self.add_half, at=1.5)
        self.schedule_event(self.add_half, at=2, priority=Priority.LOW)

    def add_half(self):  # noqa: D102
        self.value += 0.5

    def step(self):  # noqa: D102
        self.value += 1
        self.double = 2 * self.value
        self.datacollector.collect(self)


VALUES = {0: 0, 1: 1, 2: 3, 3: 4}


def draw(plot, model):
    """Render a plot, and close it again."""
    solara.render(plot(model), handle_error=False)[1].close()


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_plot_has_the_state_at_every_time_unit(backend):
    """A time is added once the model leaves it, and the last one when it stops."""
    drawn = []

    def keep(result):
        drawn.append(result)
        return result

    def get_values():
        if backend == "altair":
            data = drawn[-1].data
            return dict(zip(data["Time"], data["Value"]))
        (line,) = drawn[-1].lines
        return dict(zip(line.get_xdata(), line.get_ydata()))

    model = Counter()
    plot, _ = make_plot_component("count", "value", keep, backend=backend)
    for time in (0, 1, 1.5, 2, 2.5, 3):
        model.run_until(time)
        draw(plot, model)
        assert get_values() == {t: v for t, v in VALUES.items() if t < time}

    model.running = False
    draw(plot, model)
    assert get_values() == VALUES


def test_plot_on_a_closed_page_has_the_whole_run():
    """Opening another page later shows what happened before."""
    model = Counter()
    axes = []
    components = [
        (lambda model: solara.Text("First page"), 0),
        make_plot_component("count", post_process=axes.append, page=1),
    ]
    _, rc = solara.render(ComponentsView(components, model), handle_error=False)
    try:
        model.run_for(3)
        assert not axes
        rc.find(vw.Tabs).widget.v_model = 1
        assert [line.get_label() for line in axes[-1].lines] == ["value", "double"]
        assert list(axes[-1].lines[0].get_ydata()) == [0, 1, 3]
    finally:
        rc.close()


@pytest.mark.parametrize(
    ("args", "kwargs", "page"),
    [
        (["Old value"], {}, 0),
        ([["Old value"]], {}, 0),
        ([], {"measure": "Old value"}, 0),
        (["Old value", lambda chart: chart], {"backend": "altair"}, 0),
        (["Old value", None, "altair", 1], {}, 1),
        (["Old value", lambda chart: chart, "altair"], {"page": 1}, 1),
    ],
)
def test_reporters_still_work_with_a_warning(args, kwargs, page):
    """All ways to plot a DataCollector in 3.5 still work."""
    model = Counter()
    model.run_for(2)
    plot, plot_page = make_plot_component(*args, **kwargs)
    assert plot_page == page
    with pytest.warns(FutureWarning, match="The plot of Old value reads"):
        draw(plot, model)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["population", None], "no state 'population'"),
        (["Old value", "value"], "no state 'Old value'"),
        (["count", "missing"], "no field 'missing', only value, double"),
    ],
)
def test_plot_names_what_is_missing(args, message):
    """A typo gives an error that helps."""
    with pytest.raises(ValueError, match=message):
        get_plot_data(Counter(), *args)
