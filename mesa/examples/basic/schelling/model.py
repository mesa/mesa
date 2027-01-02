from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.examples.basic.schelling.agents import SchellingAgent
from mesa.scenarios import Scenario


class SchellingScenario(Scenario):
    """Scenario for the Schelling model.

    Args:
        width: Width of the grid
        height: Height of the grid
        density: Initial chance for a cell to be populated (0-1)
        minority_pc: Chance for an agent to be in minority class (0-1)
        homophily: Minimum fraction of similar neighbors needed for happiness (0-1)
        radius: Search radius for checking neighbor similarity
        rng: Seed for reproducibility
    """

    height: int = 20
    width: int = 20
    density: float = 0.8
    minority_pc: float = 0.5
    homophily: float = 0.4
    radius: int = 1


class Schelling(Model):
    """Model class for the Schelling segregation model."""

    def __init__(self, scenario: SchellingScenario = SchellingScenario):
        """Create a new Schelling model.

        Args:
            scenario: SchellingScenario containing model parameters.
        """
        super().__init__(scenario=scenario)

        # Model parameters
        self.density = self.scenario.density
        self.minority_pc = self.scenario.minority_pc

        # Initialize grid
        self.grid = OrthogonalMooreGrid(
            (self.scenario.width, self.scenario.height), random=self.random, capacity=1
        )

        # Track happiness
        self.happy = 0

        # Set up data collection
        self.states.track_model("segregation", fields=["pct_similar", "pct_happy"])
        self.datacollector = DataCollector(
            model_reporters={
                "happy": "happy",
                "pct_happy": "pct_happy",
                "pct_similar": "pct_similar",
                "population": lambda m: len(m.agents),
                "minority_pct": lambda m: (
                    sum(1 for agent in m.agents if agent.type == 1)
                    / len(m.agents)
                    * 100
                    if len(m.agents) > 0
                    else 0
                ),
            },
            agent_reporters={"agent_type": "type"},
        )

        # Create agents and place them on the grid
        for cell in self.grid.all_cells:
            if self.random.random() < self.density:
                agent_type = (
                    1 if self.random.random() < self.scenario.minority_pc else 0
                )
                SchellingAgent(
                    self,
                    cell,
                    agent_type,
                    homophily=self.scenario.homophily,
                    radius=self.scenario.radius,
                )

        # Collect initial state
        self.agents.do("assign_state")
        self.datacollector.collect(self)

    def step(self):
        """Run one step of the model."""
        self.happy = 0  # Reset counter of happy agents
        self.agents.shuffle_do("step")  # Activate all agents in random order
        self.agents.do("assign_state")
        self.datacollector.collect(self)  # Collect data
        if self.happy == len(self.agents):  # everyone is happy, the model is done
            self.stop()

    @property
    def pct_happy(self):
        """Percentage of the agents that are happy."""
        return self.happy / len(self.agents) * 100 if len(self.agents) > 0 else 0

    @property
    def pct_similar(self):
        """Percentage of all neighbors that are similar, a measure of segregation."""
        similar = self.agents.agg("num_similar", sum)
        return 100 * similar / max(self.agents.agg("num_neighbors", sum), 1)
