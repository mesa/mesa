"""Test Solara visualizations with Scenarios."""

import functools

import ipyvuetify as vw
import numpy as np
import pytest
import solara

import mesa
from mesa.examples.basic.boltzmann_wealth_model.model import (
    BoltzmannScenario,
    BoltzmannWealth,
)
from mesa.experimental.scenarios import Scenario
from mesa.visualization.solara_viz import (
    ModelController,
    Slider,
    SolaraViz,
    _build_model_init_kwargs,
    _check_model_params,
)


class MyScenario(Scenario):
    """A mock scenario for testing."""

    density: float = 0.7
    vision: int = 7


class MyModel(mesa.Model):
    """A mock model for testing."""

    def __init__(self, height=40, width=40, scenario: MyScenario = MyScenario):
        """Initialize the mock model."""
        super().__init__(scenario=scenario)
        self.height = height
        self.width = width


def test_mixed_params_rendering():
    """Test that mixing model and scenario parameters renders correctly."""
    model = MyModel()
    model_params = {
        "height": 50,
        "density": Slider("Density", 0.8, 0.1, 1.0, 0.1),  # Scenario param
        "width": Slider("Width", 40, 10, 100, 10),  # Model param
    }

    # Check if it renders without error.
    solara.render(SolaraViz(model, model_params=model_params), handle_error=False)


def test_scenario_subclass_with_type_hints():
    """Test that scenario subclasses with type hints work correctly."""

    class TypedScenario(Scenario):
        agent_density: float = 0.8
        agent_vision: int = 7
        movement_enabled: bool = True
        speed: float = 1.0

    class TypedModel(mesa.Model):
        def __init__(self, grid_size=10, scenario: TypedScenario | None = None):
            super().__init__(scenario=scenario)
            self.grid_size = grid_size

    scenario = TypedScenario(agent_density=0.5, agent_vision=10)
    model = TypedModel(scenario=scenario)

    model_params = {
        "grid_size": 20,
        "agent_density": Slider("Density", 0.7, 0.0, 1.0, 0.1),
        "movement_enabled": Slider("Movement", False, True, True, True),
    }

    # Should render without error.
    solara.render(SolaraViz(model, model_params=model_params), handle_error=False)

    # Verify type hints are preserved.
    assert isinstance(scenario.agent_density, float)
    assert isinstance(scenario.agent_vision, int)
    assert isinstance(scenario.movement_enabled, bool)


def test_empty_scenario_params():
    """Test handling of empty scenario parameters."""

    class EmptyScenario(Scenario):
        pass

    class ModelWithEmptyScenario(mesa.Model):
        def __init__(self, height=20, scenario: EmptyScenario | None = None):
            super().__init__(scenario=scenario)
            self.height = height

    scenario = EmptyScenario()
    model = ModelWithEmptyScenario(scenario=scenario)

    model_params = {
        "height": 25,
    }

    # Should work without errors.
    solara.render(SolaraViz(model, model_params=model_params), handle_error=False)


def test_scenario_with_defaults():
    """Test scenario with default values."""

    class ScenarioWithDefaults(Scenario):
        density: float = 0.5
        vision: int = 5
        speed: float = 1.0

    class ModelWithDefaults(mesa.Model):
        def __init__(self, width=10, scenario: ScenarioWithDefaults | None = None):
            super().__init__(scenario=scenario)
            self.width = width

    # Test with default scenario values.
    scenario = ScenarioWithDefaults()
    ModelWithDefaults(scenario=scenario)

    assert scenario.density == 0.5
    assert scenario.vision == 5
    assert scenario.speed == 1.0

    # Test with overridden values.
    scenario = ScenarioWithDefaults(density=0.8, vision=10)
    ModelWithDefaults(scenario=scenario)

    assert scenario.density == 0.8
    assert scenario.vision == 10
    assert scenario.speed == 1.0  # Still default.


def test_reset_with_scenario():
    """Test reset init kwargs route scenario fields (including rng) to Scenario."""
    model = BoltzmannWealth(scenario=BoltzmannScenario(n=50, width=10, height=10))
    model_parameters = {
        "n": 60,
        "width": 12,
        "height": 11,
        "rng": 42,
    }

    kwargs = _build_model_init_kwargs(
        model,
        model_parameters,
        add_scenario_when_empty=False,
        require_model_accepts_scenario=False,
    )

    assert "scenario" in kwargs
    assert "rng" not in kwargs
    assert isinstance(kwargs["scenario"], BoltzmannScenario)
    assert kwargs["scenario"].n == 60
    assert kwargs["scenario"].width == 12
    assert kwargs["scenario"].height == 11
    assert (
        kwargs["scenario"].seed_sequence.entropy
        == np.random.default_rng(42).bit_generator.seed_seq.entropy
    )


def test_boltzmann_scenario_integration():
    """Integration test for Boltzmann Wealth model with scenario params in SolaraViz."""
    scenario = BoltzmannScenario(n=50, width=10, height=10)
    model = BoltzmannWealth(scenario=scenario)

    model_params = {
        "n": Slider("Agents", 60, 10, 100, 1),
        "width": Slider("Width", 12, 5, 20, 1),
        "height": Slider("Height", 11, 5, 20, 1),
        "rng": 42,
    }

    solara.render(SolaraViz(model, model_params=model_params), handle_error=False)


@pytest.mark.parametrize(
    ("model_parameters", "expected_n"),
    [
        ({"n": 60}, 60),
        ({}, 50),
    ],
    ids=["partial-parameters", "no-parameters"],
)
def test_reset_preserves_existing_scenario_parameters(model_parameters, expected_n):
    """Reset should preserve scenario parameters not exposed as controls."""
    model = solara.reactive(
        BoltzmannWealth(scenario=BoltzmannScenario(n=50, width=20, height=15))
    )

    @solara.component
    def Page():
        ModelController(
            model,
            model_parameters=solara.reactive(model_parameters),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)

    try:
        old_model = model.value
        rc.find(vw.Btn, children=["Reset"]).widget.click()

        assert model.value is not old_model
        assert model.value.scenario.n == expected_n
        assert model.value.scenario.width == 20
        assert model.value.scenario.height == 15
    finally:
        rc.close()


class PopulationScenario(Scenario):
    """A scenario that declares its population."""

    population: int = 100


class PopulationModel(mesa.Model):
    """A population model configured through a scenario."""

    def __init__(self, scenario):
        """Initialize agents using the scenario population."""
        super().__init__(scenario=scenario)
        mesa.Agent.create_agents(self, scenario.population)


@pytest.mark.parametrize("scenario_class", [Scenario, PopulationScenario])
def test_dynamic_scenario_parameter_validation(scenario_class):
    """Accept the parameters of a scenario, declared or not."""
    model = PopulationModel(scenario=scenario_class(rng=42, population=50))

    _check_model_params(
        model,
        {"population": Slider("Population", 50, 10, 100, 10)},
    )


@pytest.mark.parametrize("scenario_class", [Scenario, PopulationScenario])
def test_reset_with_dynamic_scenario_parameters(scenario_class):
    """Route the parameters of a scenario, declared or not, correctly on reset."""
    model = solara.reactive(
        PopulationModel(scenario=scenario_class(rng=42, population=50))
    )

    @solara.component
    def Page():
        ModelController(
            model,
            model_parameters=solara.reactive({"population": 60}),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)

    try:
        rc.find(vw.Btn, children=["Reset"]).widget.click()

        assert model.value.scenario.population == 60
        assert len(model.value.agents) == 60
    finally:
        rc.close()


class RandomWalker(mesa.Agent):
    """An agent performing a one-dimensional random walk."""

    def __init__(self, model):
        """Initialize the walker."""
        super().__init__(model)
        self.position = 0

    def step(self):
        """Move one unit in a randomly chosen direction."""
        self.position += self.random.choice([-1, 1])


class RandomWalkModel(mesa.Model):
    """A random-walk simulation with a fixed population."""

    def __init__(self, scenario):
        """Initialize the simulation."""
        super().__init__(scenario=scenario)
        RandomWalker.create_agents(self, 100)

    def step(self):
        """Advance all walkers."""
        self.agents.do("step")


@pytest.mark.parametrize("model_parameters", [{}, {"rng": 123}])
def test_reset_with_empty_scenario(model_parameters):
    """Reset must recognize scenarios without user-defined parameters."""
    model = solara.reactive(RandomWalkModel(Scenario(rng=42)))

    assert not model.value.scenario
    model.value.run_for(2)

    @solara.component
    def Page():
        ModelController(
            model,
            model_parameters=solara.reactive(model_parameters),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)

    try:
        old_model = model.value
        rc.find(vw.Btn, children=["Reset"]).widget.click()

        assert model.value is not old_model
        assert isinstance(model.value.scenario, Scenario)
        assert model.value.time == 0
        assert len(model.value.agents) == 100
        assert all(a.position == 0 for a in model.value.agents)

        if "rng" in model_parameters:
            assert model.value.scenario.seed_sequence.entropy == 123
    finally:
        rc.close()


class SeededRandomWalkModel(mesa.Model):
    """A model that forwards its seed and keyword arguments."""

    def __init__(self, rng=None, **kwargs):
        """Initialize the model."""
        super().__init__(rng=rng, **kwargs)
        RandomWalker.create_agents(self, 10)

    def step(self):
        """Advance the walkers."""
        self.agents.do("step")


@pytest.mark.parametrize("model_class", [mesa.Model, SeededRandomWalkModel])
def test_reset_with_explicit_rng_and_default_scenario(model_class):
    """Reset must not inject a conflicting scenario alongside an explicit rng."""
    model = solara.reactive(model_class(rng=42))
    old_model = model.value
    old_model.run_for(2)
    assert old_model.time == 2

    @solara.component
    def Page():
        ModelController(
            model,
            model_parameters=solara.reactive({"rng": 123}),
            render_interval=solara.reactive(1),
            play_interval=solara.reactive(100),
            use_threads=solara.reactive(False),
        )

    _, rc = solara.render(Page(), handle_error=False)

    try:
        rc.find(vw.Btn, children=["Reset"]).widget.click()

        assert model.value is not old_model
        assert model.value.time == 0
        assert model.value.scenario.seed_sequence.entropy == 123
        assert len(model.value.agents) == len(old_model.agents)
    finally:
        rc.close()


def test_reset_with_explicit_rng_and_custom_scenario():
    """Route an explicit rng into a parameterized scenario."""

    class CustomScenario(Scenario):
        """A scenario with a configurable parameter."""

        n: int = 3

    model = SeededRandomWalkModel(scenario=CustomScenario(rng=42))

    kwargs = _build_model_init_kwargs(
        model,
        {"rng": 7, "n": 9},
        add_scenario_when_empty=True,
        require_model_accepts_scenario=True,
    )

    assert "rng" not in kwargs

    reset_model = SeededRandomWalkModel(**kwargs)

    assert isinstance(reset_model.scenario, CustomScenario)
    assert reset_model.scenario.n == 9
    assert reset_model.scenario.seed_sequence.entropy == 7


def test_reset_computes_derived_attributes_again():
    """An attribute from __post_init__ follows the new parameters after a reset."""

    class AreaScenario(Scenario):
        size: int = 10

        def __post_init__(self):
            self.area = self.size**2

    class AreaModel(mesa.Model):
        def __init__(self, scenario):
            super().__init__(scenario=scenario)

    kwargs = _build_model_init_kwargs(
        AreaModel(scenario=AreaScenario(rng=42)),
        {"size": 20, "rng": 1},
        add_scenario_when_empty=False,
        require_model_accepts_scenario=False,
    )

    assert kwargs["scenario"].area == 400


@pytest.mark.parametrize("declares_parameter", [True, False])
def test_reset_computes_a_cached_property_again(declares_parameter):
    """A cached_property follows the new parameters after a reset."""

    class City(Scenario):
        if declares_parameter:
            people: int = 10

        @functools.cached_property
        def double(self):
            return 2 * self.people

    class Town(mesa.Model):
        def __init__(self, scenario):
            super().__init__(scenario=scenario)

    model = Town(City(rng=42, people=10))
    assert model.scenario.double == 20

    kwargs = _build_model_init_kwargs(
        model,
        {"people": 50, "rng": 1},
        add_scenario_when_empty=False,
        require_model_accepts_scenario=False,
    )
    assert kwargs["scenario"].double == 100
