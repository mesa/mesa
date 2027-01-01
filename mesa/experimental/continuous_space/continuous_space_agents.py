"""Continuous space agents."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mesa.agent import Agent
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import ContinuousLocation

if TYPE_CHECKING:
    from mesa.model import Model


class _AgentPosition(ContinuousLocation):
    """The location of an agent that is given its space, and is always in it."""

    def _space(self, agent: ContinuousSpaceAgent) -> ContinuousSpace:
        return agent.space

    def _set(self, agent: ContinuousSpaceAgent, value) -> None:
        # None would take the agent out of its space
        if value is None:
            raise ValueError("position can't be None, remove the agent instead.")
        super()._set(agent, value)

    def _remove(self, agent: ContinuousSpaceAgent) -> None:
        super()._set(agent, None)


class ContinuousSpaceAgent(Agent):
    """A continuous space agent.

    Attributes:
        space (ContinuousSpace): the continuous space in which the agent is located
        position (np.ndarray): the position of the agent, set when the agent is created

    """

    __slots__ = ["space"]

    # Not the name of a model attribute, because the agent gets the space itself
    position = _AgentPosition("<space of the agent>")

    def __init__(self, model: Model, space: ContinuousSpace, *, position: np.ndarray):
        """Initialize a continuous space agent.

        Args:
            model: the model to which the agent belongs
            space: the continuous space in which the agent is located
            position: the position of the agent. It is checked before the agent
                is created, so an invalid position raises a ValueError and leaves
                no agent and no row in the space behind.

        Raises:
            TypeError: If space is not a ContinuousSpace, for example because
                model and space are swapped.

        """
        if not isinstance(space, ContinuousSpace):
            raise TypeError(
                f"space must be a ContinuousSpace, got {type(space).__name__}. "
                "The arguments are (model, space, *, position)."
            )
        position = space._check_point(position)
        super().__init__(model)
        self.space: ContinuousSpace = space
        try:
            # Not self.position: a subclass may override the setter
            ContinuousSpaceAgent.position.fset(self, position)
        except Exception:
            # A follower refused the position, for example because its cell is full
            super().remove()
            raise

    def remove(self) -> None:
        """Remove and delete the agent from the model and continuous space."""
        if self._removed:
            return
        try:
            super().remove()
        finally:
            if self._removed:
                self.space = None

    def get_neighbors_in_radius(
        self, radius: float | int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get neighbors within radius.

        Args:
            radius: radius within which to look for neighbors

        Notes:
            The agent itself is excluded, and neighbors are not guaranteed
            to be sorted by distance (see ``ContinuousSpace.get_agents_in_radius``).

        """
        # the position setter keeps the position inside the space, and the
        # query only reads it, so it can skip the copy the getter makes
        return self.space.get_agents_in_radius(
            self.space._position_of(self),
            radius=radius,
            exclude=self,
            _in_bounds=True,
        )

    def get_nearest_neighbors(
        self, k: int = 1
    ) -> tuple[list[ContinuousSpaceAgent], np.ndarray]:
        """Get the k nearest neighbors.

        Args:
            k: the number of nearest neighbors to return

        Notes:
            The agent itself is excluded. Neighbors are returned nearest
            first, with ties broken by creation order (see
            ``ContinuousSpace.get_k_nearest_agents``).

        """
        return self.space.get_k_nearest_agents(
            self.space._position_of(self),
            k=k,
            exclude=self,
            _in_bounds=True,
        )
