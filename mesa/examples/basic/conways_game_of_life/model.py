from mesa import Model
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.examples.basic.conways_game_of_life.agents import Cell
from mesa.scenarios import Scenario


class GameOfLifeScenario(Scenario):
    """Scenario parameters for Conway's Game of Life.

    Args:
        width: Width of the grid
        height: Height of the grid
        initial_fraction_alive: Chance for a cell to be alive at the start (0-1)
        rng: Seed for reproducibility
    """

    width: int = 50
    height: int = 50
    initial_fraction_alive: float = 0.2


class ConwaysGameOfLife(Model):
    """Represents the 2-dimensional array of cells in Conway's Game of Life."""

    def __init__(
        self,
        scenario: GameOfLifeScenario | type[GameOfLifeScenario] = GameOfLifeScenario,
    ):
        """Create a new playing area.

        Args:
            scenario: GameOfLifeScenario containing model parameters.
        """
        super().__init__(scenario=scenario)
        scenario = self.scenario
        # Use a simple grid, where edges wrap around.
        self.grid = OrthogonalMooreGrid(
            (scenario.width, scenario.height),
            capacity=1,
            random=self.random,
            torus=True,
        )

        # Place a cell at each location, with some initialized to
        # ALIVE and some to DEAD.
        for cell in self.grid.all_cells:
            Cell(
                self,
                cell,
                init_state=Cell.ALIVE
                if self.random.random() < scenario.initial_fraction_alive
                else Cell.DEAD,
            )

    def step(self):
        """Perform the model step in two stages:
        - First, all cells assume their next state (whether they will be dead or alive)
        - Then, all cells change state to their next state.
        """
        self.agents.do("determine_state")
        self.agents.do("assume_state")
