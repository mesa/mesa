import math

import networkx as nx

import mesa
from mesa import Model
from mesa.discrete_space import CellCollection, Network
from mesa.examples.basic.virus_on_network.agents import State, VirusAgent
from mesa.scenarios import Scenario


def number_state(model, state):
    return sum(1 for a in model.grid.all_cells.agents if a.state is state)


def number_infected(model):
    return number_state(model, State.INFECTED)


def number_susceptible(model):
    return number_state(model, State.SUSCEPTIBLE)


def number_resistant(model):
    return number_state(model, State.RESISTANT)


class VirusScenario(Scenario):
    """Scenario parameters for the Virus on a Network model.

    Args:
        num_nodes: Number of agents, each on its own node of the network
        avg_node_degree: Average number of connections of a node
        initial_outbreak_size: Number of agents infected at the start
        virus_spread_chance: Chance per step to infect a susceptible neighbor (0-1)
        virus_check_frequency: Chance per step that an infected agent checks for the virus (0-1)
        recovery_chance: Chance to recover after a check (0-1)
        gain_resistance_chance: Chance to become resistant after recovering (0-1)
        rng: Seed for reproducibility
    """

    num_nodes: int = 50
    avg_node_degree: int = 3
    initial_outbreak_size: int = 3
    virus_spread_chance: float = 0.4
    virus_check_frequency: float = 0.4
    recovery_chance: float = 0.3
    gain_resistance_chance: float = 0.5


class VirusOnNetwork(Model):
    """A virus model with some number of agents."""

    infected = property(number_infected)
    susceptible = property(number_susceptible)
    resistant = property(number_resistant)

    def __init__(self, scenario: VirusScenario = VirusScenario):
        """Create a new Virus on a Network model.

        Args:
            scenario: VirusScenario containing model parameters.
        """
        super().__init__(scenario=scenario)
        num_nodes = self.scenario.num_nodes
        prob = self.scenario.avg_node_degree / max(1, num_nodes - 1)
        graph = nx.erdos_renyi_graph(n=num_nodes, p=prob, seed=self.random)
        self.grid = Network(graph, capacity=1, random=self.random)

        self.initial_outbreak_size = min(self.scenario.initial_outbreak_size, num_nodes)

        self.states.track_model(
            "infection", fields=["infected", "susceptible", "resistant"]
        )
        self.datacollector = mesa.DataCollector(
            {
                "Infected": number_infected,
                "Susceptible": number_susceptible,
                "Resistant": number_resistant,
                "R over S": self.resistant_susceptible_ratio,
            }
        )

        VirusAgent.create_agents(
            self,
            num_nodes,
            State.SUSCEPTIBLE,
            self.scenario.virus_spread_chance,
            self.scenario.virus_check_frequency,
            self.scenario.recovery_chance,
            self.scenario.gain_resistance_chance,
            list(self.grid.all_cells),
        )

        # Infect some nodes
        infected_nodes = CellCollection(
            self.random.sample(list(self.grid.all_cells), self.initial_outbreak_size),
            random=self.random,
        )
        for a in infected_nodes.agents:
            a.state = State.INFECTED

        self.datacollector.collect(self)

    def resistant_susceptible_ratio(self):
        try:
            return number_state(self, State.RESISTANT) / number_state(
                self, State.SUSCEPTIBLE
            )
        except ZeroDivisionError:
            return math.inf

    def step(self):
        # Only agents infected at the start of the tick spread the virus, so a
        # new infection spreads from the next tick on, as in the NetLogo model.
        infected = self.agents.select(lambda a: a.state is State.INFECTED)
        infected.shuffle_do("try_to_infect_neighbors")
        self.agents.shuffle_do("step")
        # collect data
        self.datacollector.collect(self)
