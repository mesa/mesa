"""A measure the collector never created fails loudly, naming what exists."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import pytest

import mesa
from mesa.datacollection import DataCollector
from mesa.visualization import make_plot_component
from mesa.visualization.components.altair_components import PlotAltair
from mesa.visualization.components.matplotlib_components import PlotMatplotlib

PLOT_COMPONENTS = {"matplotlib": PlotMatplotlib, "altair": PlotAltair}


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
def test_missing_measure_raises(model, backend):
    """A measure that was never collected raises instead of being skipped."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass' is not in the collected data"):
        plot_component.f(model, "Grass")


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_error_lists_the_collected_measures(model, backend):
    """The error names the measures that do exist, not just the missing one."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match=r"Collected measures: Sheep, Wolves\."):
        plot_component.f(model, "Grass")


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_dict_with_one_missing_measure_raises(model, backend):
    """A dict of measures raises for the one that was never collected."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass'"):
        plot_component.f(
            model, {"Wolves": "tab:orange", "Sheep": "tab:cyan", "Grass": "tab:green"}
        )


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_list_with_one_missing_measure_raises(model, backend):
    """A list of measures raises for the one that was never collected."""
    plot_component = PLOT_COMPONENTS[backend]
    with pytest.raises(KeyError, match="Measure 'Grass'"):
        plot_component.f(model, ["Wolves", "Grass"])


@pytest.mark.parametrize("backend", ["matplotlib", "altair"])
def test_no_error_when_every_measure_is_collected(model, backend):
    """Nothing fails when the measures all exist."""
    plot_component = PLOT_COMPONENTS[backend]
    plot_component.f(model, ["Wolves", "Sheep"])


def test_plot_component_is_built_from_the_measures():
    """make_plot_component hands the measures to the plot component."""
    plot, _ = make_plot_component(["Wolves", "Sheep"], backend="matplotlib")
    assert plot(_Model()) is not None


def test_wolf_sheep_app_renders_with_grass_off_and_on():
    """The example renders with grass off, where the collector has no Grass.

    Rendered in its own process: a component that raises leaves the in-process
    solara renderer in a state that breaks unrelated tests that render after it.
    """
    script = """
import matplotlib

matplotlib.use("Agg")

import solara

from mesa.examples.advanced.wolf_sheep.app import lineplot_component
from mesa.examples.advanced.wolf_sheep.model import WolfSheep, WolfSheepScenario

for grass in (False, True):
    model = WolfSheep(scenario=WolfSheepScenario(grass=grass, rng=42))
    model.run_for(3)
    solara.render(lineplot_component(model), handle_error=False)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_wolf_sheep_app_picks_the_plot_for_its_measures():
    """The example builds its plot from the measures the model collects."""
    from mesa.examples.advanced.wolf_sheep.app import (  # noqa: PLC0415
        lineplot_component,
    )
    from mesa.examples.advanced.wolf_sheep.model import (  # noqa: PLC0415
        WolfSheep,
        WolfSheepScenario,
    )

    for grass in (False, True):
        model = WolfSheep(scenario=WolfSheepScenario(grass=grass, rng=42))
        assert lineplot_component.f(model) is not None
