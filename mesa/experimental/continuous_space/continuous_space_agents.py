"""Continuous space agents."""

from __future__ import annotations

from itertools import compress
from typing import Protocol

import numpy as np

from mesa.agent import Agent
from mesa.experimental.continuous_space import ContinuousSpace


class HasPositionProtocol(Protocol):
    """Protocol for continuous space position holders."""

    position: np.ndarray


class ContinuousSpaceAgent(Agent):
    """A continuous space agent.

    Attributes:
        space (ContinuousSpace): the continuous space in which the agent is located
        position (np.ndarray): the position of the agent

    """

    __slots__ = ["_mesa_index", "space"]

    @property
    def position(self) -> np.ndarray:
        """Position of the agent."""
        return self.space.agent_positions[self._mesa_index]

    @position.setter
    def position(self, value: np.ndarray) -> None:
        position = np.asarray(value)

        if position.shape != (self.space.ndims,):
            raise ValueError(f"Position must have {self.space.ndims} dimensions.")

        if not self.space.in_bounds(value):
            # NaN and inf are never in bounds, and a torus would wrap them to NaN.
            if not np.isfinite(position).all():
                raise ValueError(f"point {value} has a NaN or infinite coordinate")
            if self.space.torus:
                value = self.space.torus_correct(value)
            else:
                raise ValueError(f"point {value} is outside the bounds of the space")

        self.space.agent_positions[self._mesa_index] = value

    def __init__(self, space: ContinuousSpace, model):
        """Initialize a continuous space agent.

        Args:
            space: the continuous space in which the agent is located
            model: the model to which the agent belongs

        """
        super().__init__(model)
        self.space: ContinuousSpace = space
        self.space._add_agent(self)
        # self.position[:] = np.nan

    def remove(self) -> None:
        """Remove and delete the agent from the model and continuous space."""
        super().remove()
        self.space._remove_agent(self)
        self._mesa_index = None
        self.space = None

    def get_neighbors_in_radius(
        self, radius: float | int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get neighbors within radius.

        Args:
            radius: radius within which to look for neighbors

        """
        # the position setter keeps the position inside the space
        agents, dists = self.space.get_agents_in_radius(
            self.position, radius=radius, _in_bounds=True
        )
        logical = np.asarray([agent is not self for agent in agents])
        agents = list(compress(agents, logical))
        return agents, dists[logical]

    def get_nearest_neighbors(
        self, k: int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get neighbors within radius.

        Args:
            k: the number of nearest neighbors to return

        """
        # Pass exclude=self directly so k <= 0 returns empty and co-located ties
        # never require over-fetching k + 1 candidates.
        return self.space.get_k_nearest_agents(
            self.position, k=k, exclude=self, _in_bounds=True
        )
