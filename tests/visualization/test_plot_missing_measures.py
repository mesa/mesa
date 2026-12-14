"""Plot components skip measures the collector never created, and warn about them."""

import warnings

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
def test_single_missing_measure_warns_and_renders(model, backend):
    """A measure that was never collected is skipped with a warning."""
    plot, _ = make_plot_component("Grass", backend=backend)
    with pytest.warns(
        UserWarning,
        match=r"Measure 'Grass' is not in the collected data and is not plotted",
    ):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_warning_lists_the_collected_measures(model, backend):
    """The warning names the measures that do exist, not just the missing one."""
    plot, _ = make_plot_component("Grass", backend=backend)
    with pytest.warns(UserWarning, match=r"Collected measures: Sheep, Wolves\."):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_missing_measure_next_to_present_ones(model, backend):
    """The measures that exist are still plotted, and the missing one warns."""
    plot, _ = make_plot_component(
        {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"},
        backend=backend,
    )
    with pytest.warns(UserWarning, match=r"Measure 'Grass'"):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_list_of_measures_with_one_missing(model, backend):
    """A list with a missing measure plots the rest and warns once."""
    plot, _ = make_plot_component(["Wolves", "Grass"], backend=backend)
    with pytest.warns(UserWarning, match=r"Measure 'Grass'"):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_all_measures_missing_warns_and_does_not_raise(model, backend):
    """A plot of only missing measures renders empty and warns."""
    plot, _ = make_plot_component({"Grass": "tab:green"}, backend=backend)
    with pytest.warns(UserWarning, match=r"Measure 'Grass'"):
        solara.render(plot(model), handle_error=False)


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_no_warning_when_every_measure_is_collected(model, backend):
    """Nothing is warned about when the measures all exist."""
    plot, _ = make_plot_component(["Wolves", "Sheep"], backend=backend)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solara.render(plot(model), handle_error=False)
