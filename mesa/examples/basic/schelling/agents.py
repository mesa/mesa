from mesa.discrete_space import CellAgent
from mesa.exceptions import SpaceException


class SchellingAgent(CellAgent):
    """Schelling segregation agent."""

    def __init__(
        self, model, cell, agent_type: int, homophily: float = 0.4, radius: int = 1
    ) -> None:
        """Create a new Schelling agent.
        Args:
            model: The model instance the agent belongs to
            agent_type: Indicator for the agent's type (minority=1, majority=0)
            homophily: Minimum fraction of similar neighbors needed for happiness (0-1)
            radius: Search radius for checking neighbor similarity
        """
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.homophily = homophily
        self.radius = radius
        self.happy = False

    def assign_state(self) -> None:
        """Determine if agent is happy and move if necessary."""
        neighbors = list(self.cell.get_neighborhood(radius=self.radius).agents)

        # Count all and similar neighbors
        self.num_neighbors = len(neighbors)
        self.num_similar = len([n for n in neighbors if n.type == self.type])

        # Calculate the fraction of similar neighbors
        if self.num_neighbors > 0:
            similarity_fraction = self.num_similar / self.num_neighbors
        else:
            # If there are no neighbors, the similarity fraction is 0
            similarity_fraction = 0.0

        if similarity_fraction < self.homophily:
            self.happy = False
        else:
            self.happy = True
            self.model.happy += 1

    def step(self) -> None:
        # Move if unhappy
        if not self.happy:
            try:
                self.cell = self.model.grid.select_random_empty_cell()
            except SpaceException:
                return  # the grid is full, so there is nowhere to move
