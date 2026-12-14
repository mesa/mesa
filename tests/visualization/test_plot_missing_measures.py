"""Plot components skip measures that the collector never created."""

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


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_single_missing_measure_does_not_raise(model, backend):
    """A measure that was never collected is skipped, not a KeyError."""
    plot, _ = make_plot_component("Grass", backend=backend)
    solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_missing_measure_next_to_present_ones(model, backend):
    """The measures that exist are still plotted when one is missing."""
    plot, _ = make_plot_component(
        {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"},
        backend=backend,
    )
    solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_list_of_measures_with_one_missing(model, backend):
    """A list with a missing measure plots the rest."""
    plot, _ = make_plot_component(["Wolves", "Grass"], backend=backend)
    solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_all_measures_missing_does_not_raise(model, backend):
    """A plot of only missing measures renders empty instead of raising."""
    plot, _ = make_plot_component({"Grass": "tab:green"}, backend=backend)
    solara.render(plot(model), handle_error=False)
