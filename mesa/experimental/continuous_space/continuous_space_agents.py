"""Continuous space agents."""

from __future__ import annotations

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
        position (np.ndarray): the position of the agent. It is NaN until it is set,
            and an agent without a position is not returned by any neighbor query.

    """

    __slots__ = ["_mesa_index", "space"]

    @property
    def position(self) -> np.ndarray:
        """Position of the agent, NaN until it is set."""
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
        # the position setter keeps the position inside the space
        return self.space.get_agents_in_radius(
            self.position, radius=radius, exclude=self, _in_bounds=True
        )

    def get_nearest_neighbors(
        self, k: int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get the k nearest neighbors.

        Args:
            k: the number of nearest neighbors to return

        """
        return self.space.get_k_nearest_agents(
            self.position, k=k, exclude=self, _in_bounds=True
        )
