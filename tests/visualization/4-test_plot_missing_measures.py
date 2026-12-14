"""Plot components skip measures the collector never created, and log a warning about them."""

import logging

import matplotlib

matplotlib.use("Agg")

import pytest
import solara

import mesa
from mesa.datacollection import DataCollector
from mesa.visualization import make_plot_component


class _Model(mesa.Model):
    """Collects Wolves and Sheep, never Grass, like wolf_sheep with grass off."""

    def __init__(self):
        super().__init__(rng=42)
        self.wolves = 10
        self.sheep = 100
        self.datacollector = DataCollector(
            model_reporters={
                "Wolves": lambda m: m.wolves,
                "Sheep": lambda m: m.sheep,
            }
        )
        for _ in range(5):
            self.datacollector.collect(self)


@pytest.fixture
def model():
    """A model whose collector has no Grass column."""
    return _Model()


def _warnings(caplog):
    """The logged warnings raised while plotting."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "is not in the collected data" in record.getMessage()
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_single_missing_measure_logs_and_renders(model, backend, caplog):
    """A measure that was never collected is skipped, logged, and the plot renders."""
    plot, _ = make_plot_component("Grass", backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    messages = _warnings(caplog)
    assert len(messages) == 1
    assert (
        "Measure 'Grass' is not in the collected data and is not plotted" in messages[0]
    )


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_warning_lists_the_collected_measures(model, backend, caplog):
    """The warning names the measures that do exist, not just the missing one."""
    plot, _ = make_plot_component("Grass", backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    assert "Collected measures: Sheep, Wolves." in _warnings(caplog)[0]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_missing_measure_next_to_present_ones(model, backend, caplog):
    """The measures that exist are still plotted, and the missing one is logged."""
    plot, _ = make_plot_component(
        {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"},
        backend=backend,
    )
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    messages = _warnings(caplog)
    assert len(messages) == 1
    assert "Measure 'Grass'" in messages[0]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_list_of_measures_with_one_missing(model, backend, caplog):
    """A list with a missing measure plots the rest and logs once."""
    plot, _ = make_plot_component(["Wolves", "Grass"], backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_all_measures_missing_logs_and_does_not_raise(model, backend, caplog):
    """A plot of only missing measures renders empty and logs the measure."""
    plot, _ = make_plot_component({"Grass": "tab:green"}, backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    assert "Measure 'Grass'" in _warnings(caplog)[0]


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_no_warning_when_every_measure_is_collected(model, backend, caplog):
    """Nothing is logged about missing measures when they all exist."""
    plot, _ = make_plot_component(["Wolves", "Sheep"], backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(plot(model), handle_error=False)

    assert _warnings(caplog) == []


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_warning_logged_once_per_plot(model, backend, caplog):
    """A plot that re-renders every step logs each missing measure once."""
    plot, _ = make_plot_component("Grass", backend=backend)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            solara.render(plot(model), handle_error=False)

    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_new_plot_logs_again(model, backend, caplog):
    """A freshly built plot component reports the missing measure again."""
    first, _ = make_plot_component("Grass", backend=backend)
    second, _ = make_plot_component("Grass", backend=backend)
    with caplog.at_level(logging.WARNING):
        solara.render(first(model), handle_error=False)
        solara.render(first(model), handle_error=False)
        solara.render(second(model), handle_error=False)

    assert len(_warnings(caplog)) == 2


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_each_missing_measure_logged_once(model, backend, caplog):
    """Two missing measures give two lines, once each, however often it renders."""
    plot, _ = make_plot_component(["Wolves", "Grass", "Rain"], backend=backend)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            solara.render(plot(model), handle_error=False)

    messages = _warnings(caplog)
    assert len(messages) == 2
    assert any("Measure 'Grass'" in message for message in messages)
    assert any("Measure 'Rain'" in message for message in messages)
