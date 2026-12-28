"""configurations for benchmarks."""

from mesa.examples import (
    BoidFlockers,
    BoltzmannWealth,
    MultiLevelAllianceModel,
    Schelling,
    SugarscapeG1mt,
    WolfSheep,
)
from mesa.examples.advanced.alliance_formation.model import AllianceScenario
from mesa.examples.advanced.sugarscape_g1mt.model import SugarScapeScenario
from mesa.examples.advanced.wolf_sheep.model import WolfSheepScenario
from mesa.examples.basic.boid_flockers.model import BoidsScenario
from mesa.examples.basic.boltzmann_wealth_model.model import BoltzmannScenario
from mesa.examples.basic.schelling.model import SchellingScenario

configurations = {
    # BoltzmannWealth Model Configurations
    BoltzmannWealth: {
        "small": {
            "replications": 50,
            "iterations": 5,
            "steps": 125,
            "scenario": BoltzmannScenario(n=100, width=10, height=10, rng=42),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 10,
            "scenario": BoltzmannScenario(n=10000, width=100, height=100, rng=42),
        },
    },
    # Schelling Model Configurations
    Schelling: {
        "small": {
            "replications": 50,
            "iterations": 5,
            "steps": 20,
            "scenario": SchellingScenario(
                height=40, width=40, homophily=0.4, radius=1, density=0.625, rng=42
            ),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 10,
            "scenario": SchellingScenario(
                height=100, width=100, homophily=1, radius=2, density=0.8, rng=42
            ),
        },
    },
    WolfSheep: {
        "small": {
            "replications": 50,
            "iterations": 5,
            "steps": 80,
            "scenario": WolfSheepScenario(
                height=25,
                width=25,
                initial_sheep=60,
                initial_wolves=40,
                sheep_reproduce=0.2,
                wolf_reproduce=0.1,
                grass_regrowth_time=20,
                rng=42,
            ),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 20,
            "scenario": WolfSheepScenario(
                height=100,
                width=100,
                initial_sheep=1000,
                initial_wolves=500,
                sheep_reproduce=0.4,
                wolf_reproduce=0.2,
                grass_regrowth_time=10,
                rng=42,
            ),
        },
    },
    SugarscapeG1mt: {
        "small": {
            "replications": 50,
            "iterations": 5,
            "steps": 50,
            "scenario": SugarScapeScenario(
                initial_population=100,
                enable_trade=False,
                vision_min=1,
                vision_max=2,
                endowment_min=25,
                endowment_max=50,
                metabolism_min=1,
                metabolism_max=5,
                rng=42,
            ),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 50,
            "scenario": SugarScapeScenario(
                initial_population=250,
                enable_trade=True,
                vision_min=4,
                vision_max=5,
                endowment_min=25,
                endowment_max=50,
                metabolism_min=1,
                metabolism_max=5,
                rng=42,
            ),
        },
    },
    BoidFlockers: {
        "small": {
            "replications": 25,
            "iterations": 3,
            "steps": 20,
            "scenario": BoidsScenario(population_size=200, vision=5.0, rng=42),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 10,
            "scenario": BoidsScenario(
                population_size=400, width=150, height=150, vision=15.0, rng=42
            ),
        },
    },
    MultiLevelAllianceModel: {
        "small": {
            "replications": 25,
            "iterations": 3,
            "steps": 10,
            "scenario": AllianceScenario(n=50, mean=0.5, std_dev=0.1, rng=42),
        },
        "large": {
            "replications": 10,
            "iterations": 3,
            "steps": 10,
            "scenario": AllianceScenario(n=200, mean=0.5, std_dev=0.1, rng=42),
        },
    },
}
