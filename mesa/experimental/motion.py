"""Motion: agents that keep moving between events (pathfinding, see #2967).

An agent has a point and a velocity, and moves in a straight line until either one
changes. Its position is calculated when it is read, so nothing runs while it moves::

    class Bird(Agent):
        position = ContinuousLocation("air")
        flight = Motion(position)

    bird.flight.velocity = (1, 0.5)  # keeps moving until this changes
    bird.flight.go_to(nest, speed=2, then=bird.land)

The space calculates all positions at once, for neighbor searches. Only three things
need an event, because something has to happen there: arriving, moving into another
cell of a follower, and being blocked by an edge or a full cell.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from mesa.discrete_space import Grid, HexGrid
from mesa.experimental.locations import ContinuousLocation, _commit, _enter
from mesa.time import Event, Priority
from mesa.utils import WeakRef

if TYPE_CHECKING:
    from mesa import Agent, Model
    from mesa.experimental.continuous_space import ContinuousSpace

__all__ = ["Motion"]


class Paths:
    """The last known point, velocity and time of every agent in a space.

    Positions always follow from these, never from the previous position. Otherwise
    rounding would depend on how often someone looks, and looking would change a run.
    """

    def __init__(self, space: ContinuousSpace, model: Model) -> None:
        """Start with every agent standing still."""
        self.space = space
        self.model = model
        self.now = model.time  # when space._agent_positions was last updated
        self.origin = space._agent_positions.copy()
        self.velocity = np.zeros_like(self.origin)
        self.since = np.full(len(self.origin), float(model.time))

    def at(self, index: int | slice, time: float) -> np.ndarray:
        """Return where one or more agents are at a time, before bounds or wrapping."""
        elapsed = time - self.since[index]
        if isinstance(index, slice):
            elapsed = elapsed[:, None]
        return self.origin[index] + self.velocity[index] * elapsed

    def update(self) -> None:
        """Bring the positions in the space up to date."""
        if self.now != self.model.time:
            self.now = self.model.time
            rows = slice(self.space._n_agents)
            self.space._agent_positions[rows] = self.space._into_bounds(
                self.at(rows, self.now)
            )

    def start(self, index: int, point: np.ndarray) -> None:
        """Let an agent go on from a point."""
        self.origin[index] = point
        self.since[index] = self.model.time

    def swap(self, index: int, last: int) -> None:
        """Move the last row into the place of a removed one."""
        for array in (self.origin, self.velocity, self.since):
            array[index] = array[last]

    def resize(self, n: int) -> None:
        """Make room for more agents."""
        extra = n - len(self.origin)
        self.origin = np.pad(self.origin, ((0, extra), (0, 0)))
        self.velocity = np.pad(self.velocity, ((0, extra), (0, 0)))
        self.since = np.pad(self.since, (0, extra))


class Motion:
    """Lets the point of a ContinuousLocation move by itself."""

    def __init__(self, location: ContinuousLocation) -> None:
        """Create a motion for a location declared above it in the same class."""
        if not isinstance(location, ContinuousLocation):
            raise TypeError(
                "Motion takes a ContinuousLocation from the same class body."
            )
        self.location = location

    def __set_name__(self, owner: type, name: str) -> None:
        """Record where each agent keeps its motion."""
        self._name = name
        self.location._motion_key = self._key = f"_mesa_motion_{name}"

    def __get__(self, agent: Agent | None, owner: type | None = None):
        """Return the agent's motion, created on first use."""
        if agent is None:
            return self
        motion = agent.__dict__.get(self._key)
        if motion is None:
            motion = agent.__dict__[self._key] = AgentMotion(agent, self._name)
        return motion

    def __set__(self, agent: Agent, value) -> None:
        """Refuse replacing the motion, as its events would keep running."""
        raise AttributeError("Set the velocity of a motion, not the motion itself.")


class AgentMotion:
    """How one agent moves."""

    def __init__(self, agent: Agent, name: str) -> None:
        """Start standing still; use a Motion on the class instead."""
        self._agent = WeakRef(agent)
        self._name = name  # not the declaration, which can't be copied or pickled
        self._event: Event | None = None  # the next thing that happens on the way
        self._target: tuple[float, np.ndarray, Event | None] | None = None
        self._blocked: Event | None = None
        self._plans = 0

    @property
    def velocity(self) -> np.ndarray:
        """The change in position per unit of time. Zero is standing still."""
        space, index = self._row()
        if space._paths is None:
            return np.zeros(space.ndims)
        return space._paths.velocity[index].copy()

    @velocity.setter
    def velocity(self, value) -> None:
        self._target = None
        self._set_velocity(value)

    def position_at(self, time: float) -> np.ndarray:
        """Return where the agent will be at a time, if nothing changes until then.

        Raises:
            ValueError: If the time is before the last change, or if the agent
                reaches the edge of the space before it.
        """
        space, index = self._row()
        if self._target is not None and time >= self._target[0]:
            return self._target[1].copy()
        if space._paths is None:
            return space._point(index)
        if time == space._paths.model.time:
            return space._point(index)
        if time < space._paths.since[index]:
            raise ValueError(f"The position at {time} isn't known anymore")
        return space._check_point(space._paths.at(index, time))

    def go_to(
        self, target, speed: float, then: Callable[[], None] | None = None
    ) -> None:
        """Move to a point in a straight line, stop there, and call ``then``.

        On a torus it takes the shortest way. A new velocity calls it off.
        """
        if not (speed > 0 and math.isfinite(speed)):
            raise ValueError(f"speed must be positive and finite, got {speed}")
        space, index = self._row()
        target = space._check_point(target)
        delta = target - space._point(index)
        if space.torus:
            delta -= space.size * np.round(delta / space.size)
        distance = math.hypot(*delta.tolist())
        model = self._agent().model
        then = None if then is None else Event(model.time, then)
        self._target = (model.time + distance / speed, target, then)
        self._set_velocity(delta / distance * speed if distance else delta)

    def when_blocked(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` when the agent can't go on: at an edge or a full cell.

        It has to change the velocity or the position. Without a callback, being
        blocked raises, like assigning a point there does.
        """
        self._blocked = Event(self._agent().model.time, callback)

    # ----------------------------------------------------------------------

    @property
    def _location(self) -> ContinuousLocation:
        return getattr(type(self._agent()), self._name).location

    def _row(self) -> tuple[ContinuousSpace, int]:
        handle = self._agent().__dict__.get(self._location._key)
        if handle is None:
            raise ValueError(f"The agent has no {self._location.name}, so can't move.")
        return handle.space, handle._mesa_index

    def _set_velocity(self, value) -> None:
        space, index = self._row()
        velocity = np.asarray(value, dtype=float)
        if velocity.shape != (space.ndims,) or not np.isfinite(velocity).all():
            raise ValueError(f"Expected {space.ndims} finite numbers, got {value}")
        if space._paths is None:
            space._paths = Paths(space, self._agent().model)
        space._paths.start(index, space._point(index))
        space._paths.velocity[index] = velocity
        self._plan()

    def _moved(self) -> None:
        """Go on from a point that was assigned, still to the same target."""
        if self._target is None:
            self._plan()
        else:
            _, target, then = self._target
            space, index = self._row()
            speed = math.hypot(*space._paths.velocity[index].tolist())
            self.go_to(target, speed)
            self._target = (self._target[0], target, then)

    def _cancel(self) -> None:
        if self._event is not None:
            self._event.cancel()
            self._event = None

    def _plan(self) -> None:
        """Schedule one event, for the next thing that happens on the way."""
        self._cancel()
        self._plans += 1
        space, index = self._row()
        if space._paths is None:
            return
        agent = self._agent()
        now = agent.model.time
        point = space._point(index).tolist()
        velocity = space._paths.velocity[index].tolist()

        # (time until, axis, coordinate there, the number of the follower or None)
        crossings = []
        followers = self._location._followers(agent)
        for axis, (x, v) in enumerate(zip(point, velocity)):
            if not v:
                continue
            if not space.torus:
                edge = (space._upper if v > 0 else space._lower)[axis]
                crossings.append((max((edge - x) / v, 0.0), axis, edge, None))
            for number, follower in enumerate(followers):
                # From the cell it is in, as a point on a border belongs to one side
                grid = follower._space(agent)
                if not isinstance(grid, Grid) or isinstance(grid, HexGrid):
                    raise TypeError(f"{follower.name} can't follow: not a square grid")
                origin, size = grid._mapping
                cell = agent.__dict__[follower._key].coordinate[axis]
                border = origin[axis] + (cell + (v > 0)) * size[axis]
                crossings.append((max((border - x) / v, 0.0), axis, border, number))
        delay = min((c[0] for c in crossings), default=math.inf)
        if self._target is not None:
            arrival = max(self._target[0] - now, 0.0)
            if arrival <= delay or math.isclose(arrival, delay, rel_tol=1e-9):
                delay, crossings = arrival, []
        if math.isfinite(delay) and not agent.model.stopped:
            due = [c for c in crossings if math.isclose(c[0], delay, abs_tol=1e-12)]
            # First everyone moves, then everyone decides
            self._event = agent.model.schedule_event(
                _fire, after=delay, priority=Priority.HIGH, function_args=[self, due]
            )

    def _fire(self, due: list) -> None:
        self._event = None
        if due:
            self._cross(due)
            return
        _, target, then = self._target
        self._target = None
        space, index = self._row()
        space._paths.velocity[index] = 0
        try:
            self._location._set(self._agent(), target)
        except Exception as error:  # the target is on the border of a full cell
            self._block(error)
            return
        if then is not None:
            then.execute()

    def _cross(self, due: list) -> None:
        """Move into the next cells, or be blocked."""
        agent = self._agent()
        space, index = self._row()
        velocity = space._paths.velocity[index]
        point = space._point(index)
        for _, axis, border, _ in due:
            point[axis] = border
        try:
            if any(number is None for *_, number in due):
                raise ValueError(
                    f"{type(agent).__name__} {agent.unique_id} moved to the edge of "
                    f"the space at {point.tolist()}. Use when_blocked to turn around."
                )
            targets = []
            followers = self._location._followers(agent)
            for number in dict.fromkeys(d[3] for d in due):
                follower = followers[number]
                grid = follower._space(agent)
                cell = list(agent.__dict__[follower._key].coordinate)
                for _, axis, _, other in due:
                    if other == number:
                        cell[axis] += 1 if velocity[axis] > 0 else -1
                        if grid.torus and not 0 <= cell[axis] < grid.dimensions[axis]:
                            cell[axis] %= grid.dimensions[axis]
                            point[axis] = (
                                space._lower if velocity[axis] > 0 else space._upper
                            )[axis]
                if tuple(cell) not in grid._cells:
                    raise ValueError(f"No cell of {follower.name} at {point.tolist()}")
                targets.append((follower, grid._cells[tuple(cell)]))
            _enter(agent, targets)
        except Exception as error:
            space._place(index, point)
            self._block(error)
            return
        _commit(agent, targets)
        space._place(index, point)
        self._plan()

    def _block(self, error: Exception) -> None:
        """Let the agent decide. If it changes nothing, it can't stay on course."""
        plans = self._plans
        if self._blocked is not None:
            self._blocked.execute()
        if self._plans == plans and not self._agent()._removed:
            raise error


def _fire(motion: AgentMotion, due: list) -> None:
    motion._fire(due)
