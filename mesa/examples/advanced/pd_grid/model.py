import typing
from typing import Literal

import mesa
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.examples.advanced.pd_grid.agents import PDAgent
from mesa.scenarios import Scenario


class PrisonersDilemmaScenario(Scenario):
    """Scenario for Prisoner's Dilemma model."""

    width: int = 50
    height: int = 50
    activation_order: Literal["Sequential", "Random", "Simultaneous"] = "Simultaneous"
    payoff: dict[tuple[str, str], float] | None = None
    torus: bool = True


class PdGrid(mesa.Model):
    """Model class for iterated, spatial prisoner's dilemma model."""

    activation_regimes: typing.ClassVar[list[str]] = [
        "Sequential",
        "Random",
        "Simultaneous",
    ]

    # This dictionary holds the payoff for this agent,
    # keyed on: (my_move, other_move). Below a defection bonus of 1.5, a block of
    # 2 x 2 cooperators can already grow.

    payoff: typing.ClassVar[dict[tuple[str, str], float]] = {
        ("C", "C"): 1,
        ("C", "D"): 0,
        ("D", "C"): 1.4,
        ("D", "D"): 0,
    }

    def __init__(
        self,
        scenario: PrisonersDilemmaScenario = PrisonersDilemmaScenario,
    ):
        """
        Create a new Spatial Prisoners' Dilemma Model.

        Args:
            scenario: PrisonersDilemmaScenario with the model parameters:
                width, height: Grid size. There will be one agent per grid cell.
                activation_order: Can be "Sequential", "Random", or "Simultaneous".
                               Determines the agent activation regime.
                payoff: (optional) Dictionary of (move, neighbor_move) payoffs.
                torus: Whether the grid wraps around at the edges.
        """
        super().__init__(scenario=scenario)
        self.activation_order = self.scenario.activation_order
        self.grid = OrthogonalMooreGrid(
            (self.scenario.width, self.scenario.height),
            torus=self.scenario.torus,
            random=self.random,
        )

        if self.scenario.payoff is not None:
            self.payoff = self.scenario.payoff

        PDAgent.create_agents(self, len(self.grid.all_cells), cell=self.grid.all_cells)
        # Score the starting moves, so the first update has payoffs to compare
        for agent in self.agents:
            agent.score = agent.increment_score()

        self.states.track_model("cooperation", fields="cooperating_agents")
        self.datacollector = mesa.DataCollector(
            {"Cooperating_Agents": "cooperating_agents"}
        )

        self.datacollector.collect(self)

    def step(self):
        # Activate all agents, based on the activation regime
        match self.activation_order:
            case "Sequential":
                self.agents.do(lambda a: (a.step(), a.advance()))
            case "Random":
                self.agents.shuffle_do(lambda a: (a.step(), a.advance()))
            case "Simultaneous":
                self.agents.do("step").do("advance")
            case _:
                raise ValueError(f"Unknown activation order: {self.activation_order}")

        # Collect data
        self.datacollector.collect(self)

    @property
    def cooperating_agents(self):
        """Number of agents that cooperate."""
        return len([a for a in self.agents if a.move == "C"])
