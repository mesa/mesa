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
        position (np.ndarray): the position of the agent, set when the agent is created

    """

    __slots__ = ["_mesa_index", "space"]

    @property
    def position(self) -> np.ndarray:
        """Position of the agent, as a copy. Assign a new position to move the agent."""
        return self.space.agent_positions[self._mesa_index].copy()

    @position.setter
    def position(self, value: np.ndarray) -> None:
        self.space.agent_positions[self._mesa_index] = self._checked_position(
            self.space, value
        )

    @staticmethod
    def _checked_position(space: ContinuousSpace, value: np.ndarray) -> np.ndarray:
        """Return value as a valid position in space, or raise a ValueError."""
        position = np.asarray(value)

        if position.shape != (space.ndims,):
            raise ValueError(f"Position must have {space.ndims} dimensions.")

        if not space.in_bounds(value):
            # NaN and inf are never in bounds, and a torus would wrap them to NaN.
            if not np.isfinite(position).all():
                raise ValueError(f"point {value} has a NaN or infinite coordinate")
            if space.torus:
                return space.torus_correct(value)
            raise ValueError(f"point {value} is outside the bounds of the space")

        return position

    def __init__(self, space: ContinuousSpace, model, *, position: np.ndarray):
        """Initialize a continuous space agent.

        Args:
            space: the continuous space in which the agent is located
            model: the model to which the agent belongs
            position: the position of the agent. It is checked before the agent
                is created, so an invalid position raises a ValueError and leaves
                no agent and no row in the space behind.

        """
        position = self._checked_position(space, position)
        super().__init__(model)
        self.space: ContinuousSpace = space
        self.space._add_agent(self)
        self.space.agent_positions[self._mesa_index] = position

    def remove(self) -> None:
        """Remove and delete the agent from the model and continuous space."""
        if self._removed:
            return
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
        # the position setter keeps the position inside the space, and the
        # query only reads it, so it can skip the copy the getter makes
        agents, dists = self.space.get_agents_in_radius(
            self.space.agent_positions[self._mesa_index], radius=radius, _in_bounds=True
        )
        logical = np.asarray([agent is not self for agent in agents])
        agents = list(compress(agents, logical))
        return agents, dists[logical]

    def get_nearest_neighbors(
        self, k: int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get the k nearest neighbors.

        Args:
            k: the number of nearest neighbors to return

        """
        return self.space.get_k_nearest_agents(
            self.space.agent_positions[self._mesa_index],
            k=k,
            exclude=self,
            _in_bounds=True,
        )
