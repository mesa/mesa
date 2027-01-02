"""Motion: which way an agent faces, and steps in that direction.

A motion is declared on an agent class, next to the location that it moves::

    class Bird(Agent):
        position = ContinuousLocation("air")
        flight = Motion(position)

        def __init__(self, model, position):
            super().__init__(model)
            self.position = position
            self.flight.heading = self.random.uniform(0, math.tau)

        def step(self):
            self.flight.turn(math.radians(5))
            self.flight.forward(1)

Angles are in radians, counterclockwise from the positive x-axis. An agent only moves
when you tell it to, and always by the distance you give. If its speed changes, keep
the speed on the agent: ``self.flight.forward(self.speed)``.

Every move assigns the location, so a torus wraps and followers come along. A move out
of a bounded space, or into a full cell, raises and changes nothing.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, overload

import numpy as np

from mesa.experimental.locations import ContinuousLocation

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from mesa.agent import Agent
    from mesa.experimental.continuous_space import ContinuousSpace

__all__ = ["AgentMotion", "Motion"]


class Motion:
    """Declares that agents have a heading, and can move a 2D ContinuousLocation.

    On an agent it gives an ``AgentMotion``, which has the methods to turn and move.

    Args:
        location: the ContinuousLocation to move, from the same class body, or
            ``Base.position`` for one of a base class.
    """

    def __init__(self, location: ContinuousLocation | property):
        """Bind the motion to a location."""
        if isinstance(location, property):  # what a location becomes on its class
            location = getattr(location.fset, "__self__", None)
        if not isinstance(location, ContinuousLocation):
            raise TypeError("Motion needs a ContinuousLocation to move.")
        self._location = location

    def __set_name__(self, owner: type, name: str) -> None:
        """Choose where agents keep their heading."""
        self._key = f"_mesa_heading_{name}"

    @overload
    def __get__(self, agent: None, owner: type) -> Motion: ...
    @overload
    def __get__(self, agent: Agent, owner: type | None = None) -> AgentMotion: ...
    def __get__(self, agent, owner=None):
        """Return the motion of an agent, or the declaration itself on the class."""
        return self if agent is None else AgentMotion(agent, self)

    def __set__(self, agent: Agent, value) -> None:
        """Refuse to replace the motion."""
        raise AttributeError("A motion can't be replaced; set its heading instead.")


class AgentMotion:
    """The heading of one agent, and ways to turn and move it.

    You get one by reading a ``Motion`` from an agent, such as ``bird.flight``.
    """

    # Made anew at each access, with only the heading kept on the agent. So there is
    # no reference cycle, and copying and pickling an agent need nothing extra.
    __slots__ = ("_agent", "_key", "_location")

    def __init__(self, agent: Agent, motion: Motion):
        """Create the motion of an agent."""
        self._agent = agent
        self._key = motion._key
        self._location = motion._location

    @property
    def heading(self) -> float:
        """The direction the agent faces, as an angle from -pi to pi.

        Assigning any other angle stores the same direction in that range.

        Raises:
            ValueError: If the heading is read before it is set, or if the new
                heading is not finite.
        """
        heading = self._agent.__dict__.get(self._key)
        if heading is None:
            raise ValueError(
                f"{type(self._agent).__name__} has no heading yet. Set one first, "
                "for example to self.random.uniform(0, math.tau)."
            )
        return heading

    @heading.setter
    def heading(self, angle: float) -> None:
        self._agent.__dict__[self._key] = _normalize(angle)

    def turn(self, angle: float, at_most: float = math.inf) -> None:
        """Turn by an angle, counterclockwise if it is positive.

        Args:
            angle: how far to turn. More than half a circle turns the other way.
            at_most: the largest turn the agent can make
        """
        if not at_most >= 0:
            raise ValueError(f"at_most must be 0 or more, got {at_most}")
        self.heading += max(-at_most, min(_normalize(angle), at_most))

    def turn_to(self, heading: float, at_most: float = math.inf) -> None:
        """Turn to a heading, the short way around.

        Args:
            heading: the heading to turn to, such as that of another agent
            at_most: the largest turn the agent can make
        """
        if at_most == math.inf:  # also works without a heading to start from
            self.heading = heading
        else:
            self.turn(heading - self.heading, at_most)

    def face(self, point: ArrayLike, at_most: float = math.inf) -> None:
        """Turn to a point, the shortest way on a torus. At the point, don't turn.

        The point can also be outside a bounded space.

        Args:
            point: the point to turn to
            at_most: the largest turn the agent can make
        """
        heading = self._heading_to(point)
        if heading is not None:
            self.turn_to(heading, at_most)

    def forward(self, distance: float) -> None:
        """Move in the direction of the heading, or backward if distance is negative."""
        space, position = self._place()
        heading = self.heading
        position += (distance * math.cos(heading), distance * math.sin(heading))
        if not space.torus and not space.in_bounds(position):
            # Rounding can put an agent that moves along a border just outside it
            inside = np.clip(position, *space.dimensions.T)
            if (abs(position - inside) <= 1e-12 * space.size).all():
                position = inside
        self._move(position)

    def go_towards(self, point: ArrayLike, distance: float) -> None:
        """Face a point and move to it, but never past it.

        Args:
            point: where to go
            distance: how far to go at most
        """
        space, position = self._place()
        target = space.calculate_point_towards(position, point, distance)
        heading = self._heading_to(point)
        self._move(target)
        # Only now, because the move can be refused
        if heading is not None:
            self.heading = heading

    def _heading_to(self, point: ArrayLike) -> float | None:
        """Return the heading to a point, or None if the agent is there."""
        space, position = self._place()
        if space.torus:
            point = space._check_point(point)
        x, y = point
        x, y = space._difference(position, np.array([x, y], dtype=float))
        return math.atan2(y, x) if x or y else None

    def _place(self) -> tuple[ContinuousSpace, np.ndarray]:
        """Return the space the agent is in, and a copy of its position."""
        position = getattr(self._agent, self._location.name)
        if position is None:
            raise ValueError(
                f"{type(self._agent).__name__}.{self._location.name} is None: an agent "
                "has to be in a space to move."
            )
        space = self._agent.__dict__[self._location._key].space
        if space.ndims != 2:
            raise ValueError(
                f"Motion needs a 2D space, but this one is {space.ndims}D."
            )
        return space, position

    def _move(self, position: np.ndarray) -> None:
        setattr(self._agent, self._location.name, position)


def _normalize(angle: float) -> float:
    """Return an angle as one from -pi to pi. Raises if it is not finite."""
    if not math.isfinite(angle):
        raise ValueError(f"an angle must be finite, got {angle}")
    return math.remainder(angle, math.tau)
