import math
from enum import StrEnum, auto

import mesa


class CitizenState(StrEnum):
    ACTIVE = auto()
    QUIET = auto()
    ARRESTED = auto()


class EpsteinAgent(mesa.discrete_space.CellAgent):
    vision: int

    def move(self, neighborhood):
        """Move to a random empty cell in the neighborhood if movement is enabled."""
        if self.scenario.movement:
            empty = [cell for cell in neighborhood if cell.is_empty]
            if empty:
                self.move_to(self.random.choice(empty))


class Citizen(EpsteinAgent):
    """
    A member of the general population, may or may not be in active rebellion.
    Summary of rule: If grievance - risk > threshold, rebel.

    Attributes:
        hardship: Agent's 'perceived hardship (i.e., physical or economic
            privation).' Exogenous, drawn from U(0,1).
        risk_aversion: Exogenous, drawn from U(0,1).
        state: Can be CitizenState.QUIET, ACTIVE, or ARRESTED
        jail_sentence: remaining jail time (0 if not in jail)
        grievance: deterministic function of hardship and regime_legitimacy;
            how aggrieved is agent at the regime?
        arrest_probability: agent's assessment of arrest probability, given rebellion

    Notes:
        Parameters accessed via model.scenario: legitimacy, active_threshold, citizen_vision, arrest_prob_constant
    """

    def __init__(self, model):
        """
        Create a new Citizen.

        Args:
            model: the model to which the agent belongs
        """
        super().__init__(model)
        self.hardship = self.random.random()
        self.risk_aversion = self.random.random()
        self.state = CitizenState.QUIET
        self.jail_sentence = 0
        self.grievance = self.hardship * (1 - self.scenario.legitimacy)
        self.arrest_probability = None

    @property
    def vision(self) -> int:
        """Vision radius of the citizen."""
        return self.scenario.citizen_vision

    def step(self):
        """
        Decide whether to activate, then move if applicable.
        """
        if self.jail_sentence:
            self.jail_sentence -= 1
            return  # no other changes or movements if agent is in jail.
        neighborhood = self.cell.get_neighborhood(radius=self.vision)
        self.update_estimated_arrest_probability(neighborhood.agents)

        net_risk = self.risk_aversion * self.arrest_probability
        if (self.grievance - net_risk) > self.scenario.active_threshold:
            self.state = CitizenState.ACTIVE
        else:
            self.state = CitizenState.QUIET

        self.move(neighborhood)

    def update_estimated_arrest_probability(self, neighbors):
        """
        Based on the ratio of cops to actives in my neighborhood, estimate the
        p(Arrest | I go active).

        Args:
            neighbors: the agents in the neighborhood seen this step
        """
        cops_in_vision = 0
        actives_in_vision = 1  # citizen counts herself
        for neighbor in neighbors:
            if isinstance(neighbor, Cop):
                cops_in_vision += 1
            elif neighbor.state == CitizenState.ACTIVE:
                actives_in_vision += 1

        # Epstein (2002) doesn't round this ratio, but then there are no outbursts.
        # As in NetLogo's Rebellion model, it is rounded down, so citizens no longer
        # fear arrest once there are more actives than cops. There is a body of
        # literature on this equation, see the Readme.
        self.arrest_probability = 1 - math.exp(
            -1
            * self.scenario.arrest_prob_constant
            * math.floor(cops_in_vision / actives_in_vision)
        )


class Cop(EpsteinAgent):
    """
    A cop for life. No defection.
    Summary of rule: Inspect local vision and arrest a random active agent.

    Notes:
        Parameters accessed via model.scenario: cop_vision, max_jail_term
    """

    def __init__(self, model):
        """
        Create a new Cop.

        Args:
            model: model instance
        """
        super().__init__(model)

    @property
    def vision(self) -> int:
        """Vision radius of the cop."""
        return self.scenario.cop_vision

    def step(self):
        """
        Inspect local vision and arrest a random active agent. Move if
        applicable.
        """
        neighborhood = self.cell.get_neighborhood(radius=self.vision)
        active_neighbors = []
        for agent in neighborhood.agents:
            if isinstance(agent, Citizen) and agent.state == CitizenState.ACTIVE:
                active_neighbors.append(agent)
        if active_neighbors:
            arrestee = self.random.choice(active_neighbors)
            arrestee.jail_sentence = self.random.randint(0, self.scenario.max_jail_term)
            arrestee.state = CitizenState.ARRESTED

        self.move(neighborhood)
