"""
Wolf-Sheep Predation Model
================================

Replication of the model found in NetLogo:
    Wilensky, U. (1997). NetLogo Wolf Sheep Predation model.
    http://ccl.northwestern.edu/netlogo/models/WolfSheepPredation.
    Center for Connected Learning and Computer-Based Modeling,
    Northwestern University, Evanston, IL.

The animals move through a continuous meadow, and the grass grows on a grid
over the same area. Each animal's grid cell follows its position in the meadow,
using ``mesa.experimental.locations``.
"""

from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import OrthogonalVonNeumannGrid
from mesa.examples.advanced.wolf_sheep.agents import GrassPatch, Sheep, Wolf
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.scenarios import Scenario


class WolfSheepScenario(Scenario):
    """Scenario parameters for the Wolf-Sheep model.

    Args:
        height: Height of the grid
        width: Width of the grid
        initial_sheep: Number of sheep to start with
        initial_wolves: Number of wolves to start with
        sheep_reproduce: Probability of each sheep reproducing each step
        wolf_reproduce: Probability of each wolf reproducing each step
        wolf_gain_from_food: Energy a wolf gains from eating a sheep
        grass: Whether to have the sheep eat grass for energy
        grass_regrowth_time: How long it takes for a grass patch to regrow
                            once it is eaten
        sheep_gain_from_food: Energy sheep gain from grass, if enabled
        rng: Random rng
    """

    width: int = 51
    height: int = 51
    initial_sheep: int = 100
    initial_wolves: int = 50
    sheep_reproduce: float = 0.04
    wolf_reproduce: float = 0.05
    wolf_gain_from_food: float = 20.0
    grass: bool = True
    grass_regrowth_time: int = 30
    sheep_gain_from_food: float = 4.0


class WolfSheep(Model):
    """Wolf-Sheep Predation Model.

    A model for simulating wolf and sheep (predator-prey) ecosystem modelling.
    """

    description = (
        "A model for simulating wolf and sheep (predator-prey) ecosystem modelling."
    )

    def __init__(self, scenario: WolfSheepScenario = WolfSheepScenario):
        """Create a new Wolf-Sheep model with the given parameters.

        Args:
            scenario: WolfSheepScenario containing model parameters.
        """
        super().__init__(scenario=scenario)

        # Initialize model parameters
        self.height = self.scenario.height
        self.width = self.scenario.width
        self.grass = self.scenario.grass

        # The meadow the animals move through
        size = [self.width, self.height]
        self.meadow = ContinuousSpace(
            [[0, self.width], [0, self.height]], torus=True, random=self.random
        )
        # The cells of the meadow, in which the grass grows
        self.grid = OrthogonalVonNeumannGrid.covering(
            self.meadow, cell_size=1, random=self.random
        )

        # Set up data collection
        model_reporters = {
            "Wolves": "n_wolves",
            "Sheep": "n_sheep",
        }
        if self.grass:
            model_reporters["Grass"] = "n_grass"

        self.states.track_model("population", fields=list(model_reporters.values()))
        self.datacollector = DataCollector(model_reporters)

        # Create sheep:
        Sheep.create_agents(
            self,
            self.scenario.initial_sheep,
            energy=self.rng.random((self.scenario.initial_sheep,))
            * 2
            * self.scenario.sheep_gain_from_food,
            p_reproduce=self.scenario.sheep_reproduce,
            energy_from_food=self.scenario.sheep_gain_from_food,
            position=self.rng.random((self.scenario.initial_sheep, 2)) * size,
        )
        # Create Wolves:
        Wolf.create_agents(
            self,
            self.scenario.initial_wolves,
            energy=self.rng.random((self.scenario.initial_wolves,))
            * 2
            * self.scenario.wolf_gain_from_food,
            p_reproduce=self.scenario.wolf_reproduce,
            energy_from_food=self.scenario.wolf_gain_from_food,
            position=self.rng.random((self.scenario.initial_wolves, 2)) * size,
        )

        # Create grass patches if enabled
        if self.grass:
            possibly_fully_grown = [True, False]
            for cell in self.grid:
                fully_grown = self.random.choice(possibly_fully_grown)
                countdown = (
                    0
                    if fully_grown
                    else self.random.randrange(1, self.scenario.grass_regrowth_time + 1)
                )
                GrassPatch(self, countdown, self.scenario.grass_regrowth_time, cell)

        # Collect initial data
        self.datacollector.collect(self)

    def step(self):
        """Execute one step of the model."""
        # First activate all sheep, then all wolves, both in random order
        self.agents_by_type[Sheep].shuffle_do("step")
        self.agents_by_type[Wolf].shuffle_do("step")

        # Collect data
        self.datacollector.collect(self)

    @property
    def n_wolves(self):
        """Number of wolves."""
        return len(self.agents_by_type[Wolf])

    @property
    def n_sheep(self):
        """Number of sheep."""
        return len(self.agents_by_type[Sheep])

    @property
    def n_grass(self):
        """Number of patches with fully grown grass, if grass is enabled."""
        return len(self.agents_by_type[GrassPatch].select(lambda a: a.fully_grown))
