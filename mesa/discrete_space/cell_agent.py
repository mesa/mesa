"""Agents that understand how to exist in and move through cell spaces.

Provides specialized agent classes that handle cell occupation, movement, and
proper registration:
- CellAgent: Mobile agents that can move between cells
- FixedAgent: Immobile agents permanently fixed to cells
- Grid2DMovingAgent: Agents with grid-specific movement capabilities

These classes ensure consistent agent-cell relationships and proper state management
as agents move through the space. They can be used directly or as examples for
creating custom cell-aware agents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Protocol

from mesa.agent import Agent
from mesa.exceptions import SpaceException

if TYPE_CHECKING:
    from mesa.discrete_space import Cell


class HasCellProtocol(Protocol):
    """Protocol for discrete space cell holders."""

    cell: Cell | None


def _require_cell(agent: HasCellProtocol, action: str) -> Cell:
    """Return the agent's current cell or raise SpaceException if unplaced."""
    if agent.cell is None:
        agent_id = getattr(agent, "unique_id", None)
        label = (
            f"{type(agent).__name__} {agent_id}"
            if agent_id is not None
            else type(agent).__name__
        )
        raise SpaceException(
            f"Cannot {action} {label}: it is not in a cell. "
            f"Place the agent in a cell before trying to {action} it."
        )
    return agent.cell


def _reject_removed(agent) -> None:
    """Raise SpaceException if the agent has been removed from its model."""
    if getattr(agent, "_removed", False):
        raise SpaceException(
            f"Cannot place {type(agent).__name__} {agent.unique_id} in a cell: "
            "it has been removed from the model."
        )


class HasCell:
    """Descriptor for cell movement behavior."""

    _mesa_cell: Cell | None = None
    _mesa_locations: tuple = ()  # filled in by Agent for classes with locations

    @property
    def cell(self) -> Cell | None:  # noqa: D102
        return self._mesa_cell

    @cell.setter
    def cell(self, cell: Cell | None) -> None:
        old_cell = self._mesa_cell

        # No-op if assigning to same cell
        if cell is old_cell:
            return

        # Attempt to add first
        if cell is not None:
            _reject_removed(self)
            # on every move, since the new cell can be in another space
            if self._mesa_locations:
                from mesa.experimental.locations import (  # noqa: PLC0415
                    _check_cell_agent,
                )

                _check_cell_agent(self, cell)
            cell.add_agent(self)

        if old_cell is not None:
            old_cell.remove_agent(self)

        self._mesa_cell = cell


class BasicMovement:
    """Mixin for moving agents in discrete space."""

    def move_to(self: HasCellProtocol, cell: Cell) -> None:
        """Move to a new cell."""
        self.cell = cell

    def move_relative(self: HasCellProtocol, direction: tuple[int, ...]):
        """Move to a cell relative to the current cell.

        Args:
            direction: The direction to move in.

        Raises:
            SpaceException: If the agent is not in a cell.
            TypeError: If the agent's cell is not part of a grid.
            ValueError: If there is no cell in the given direction.
        """
        cell = _require_cell(self, "move")
        if cell._mesa_offsets is None:
            raise TypeError(
                f"move_relative needs a cell in a grid, but {type(cell).__name__} "
                "has no directions."
            )
        new_cell = cell.directions.get(direction)
        if new_cell is not None:
            self.cell = new_cell
        else:
            raise ValueError(f"No cell in direction {direction}")


class FixedCell(HasCell):
    """Mixin for agents that are fixed to a cell.

    The cell can be assigned once, after the agent is created. Until then the
    agent is unplaced and its cell is None; assigning None while unplaced does
    nothing. Once assigned to a cell, the agent cannot be moved to a different
    cell. The assignment is atomic: if cell.add_agent() raises (e.g. capacity
    reached), the agent's _mesa_cell reference is left unchanged.
    """

    @property
    def cell(self) -> Cell | None:
        """The cell the agent is fixed to."""
        return self._mesa_cell

    @cell.setter
    def cell(self, cell: Cell | None) -> None:
        if self._mesa_cell is not None:
            raise ValueError("Cannot move agent in FixedCell")
        if cell is None:
            return  # still unplaced, nothing to do
        _reject_removed(self)
        if self._mesa_locations:
            from mesa.experimental.locations import _check_cell_agent  # noqa: PLC0415

            _check_cell_agent(self, cell)
        cell.add_agent(self)
        self._mesa_cell = cell


class CellAgent(Agent, HasCell, BasicMovement):
    """Cell Agent is an extension of the Agent class and adds behavior for moving in discrete spaces.

    Attributes:
        cell (Cell): The cell the agent is currently in.
    """

    def remove(self):
        """Remove the agent from the model."""
        try:
            super().remove()
        finally:
            if self._removed:
                self.cell = None


class FixedAgent(Agent, FixedCell):
    """A patch in a 2D grid."""

    def remove(self):
        """Remove the agent from the model and from its cell.

        Raises:
            SpaceException: If the agent is not in a cell. An unplaced fixed agent is
                treated as an error. The check runs before anything is removed, so
                the agent is left untouched.
        """
        if self._removed:
            return
        cell = _require_cell(self, "remove")
        try:
            super().remove()
        finally:
            if self._removed:
                cell.remove_agent(self)
                self._mesa_cell = None


class Grid2DMovingAgent(CellAgent):
    """Mixin for moving agents in 2D grids.

    Directions follow the physical ``(x, y)`` axes: east increases ``x`` and
    north increases ``y``.
    """

    # fmt: off
    DIRECTION_MAP: ClassVar[dict[str, tuple[int, int]]] = {
        "n": (0, 1), "north": (0, 1), "up": (0, 1),
        "s": (0, -1), "south": (0, -1), "down": (0, -1),
        "e": (1, 0), "east": (1, 0), "right": (1, 0),
        "w": (-1, 0), "west": (-1, 0), "left": (-1, 0),
        "ne": (1, 1), "northeast": (1, 1), "upright": (1, 1),
        "nw": (-1, 1), "northwest": (-1, 1), "upleft": (-1, 1),
        "se": (1, -1), "southeast": (1, -1), "downright": (1, -1),
        "sw": (-1, -1), "southwest": (-1, -1), "downleft": (-1, -1)
    }
    # fmt: on

    def move(self, direction: str, distance: int = 1):
        """Move the agent in a cardinal direction.

        Args:
            direction: The cardinal or diagonal direction to move in. East/west
                change the first (x) coordinate; north/south change the second
                (y) coordinate.
            distance: The distance to move.

        Raises:
            SpaceException: If the agent is not in a cell.
            ValueError: If the direction is invalid or no cell exists in that direction.
        """
        _require_cell(self, "move")
        direction = direction.lower()  # Convert direction to lowercase

        if direction not in self.DIRECTION_MAP:
            raise ValueError(f"Invalid direction: {direction}")

        move_vector = self.DIRECTION_MAP[direction]
        for _ in range(distance):
            self.move_relative(move_vector)


class HexGridMovingAgent(CellAgent):
    """A specialized agent for moving on a HexGrid (Even-R / Pointy-Topped).

    This agent correctly handles the alternating connectivity of the HexGrid
    defined in mesa.discrete_space.grid, where the row index (y) determines parity.
    Direction names follow the physical axes: x increases east and y increases north.

    """

    # For even rows
    DIRECTION_MAP_EVEN: ClassVar[dict[str, tuple[int, int]]] = {
        "nw": (0, 1),
        "northwest": (0, 1),
        "ne": (1, 1),
        "northeast": (1, 1),
        "sw": (0, -1),
        "southwest": (0, -1),
        "se": (1, -1),
        "southeast": (1, -1),
        "w": (-1, 0),
        "west": (-1, 0),
        "e": (1, 0),
        "east": (1, 0),
        # Vertical aliases
        "n": (0, 1),
        "north": (0, 1),
        "s": (0, -1),
        "south": (0, -1),
    }

    # For odd rows
    DIRECTION_MAP_ODD: ClassVar[dict[str, tuple[int, int]]] = {
        "nw": (-1, 1),
        "northwest": (-1, 1),
        "ne": (0, 1),
        "northeast": (0, 1),
        "sw": (-1, -1),
        "southwest": (-1, -1),
        "se": (0, -1),
        "southeast": (0, -1),
        "w": (-1, 0),
        "west": (-1, 0),
        "e": (1, 0),
        "east": (1, 0),
        # Vertical aliases
        "n": (-1, 1),
        "north": (-1, 1),
        "s": (-1, -1),
        "south": (-1, -1),
    }

    def move(self, direction: str, distance: int = 1) -> None:
        """Move the agent in a hex direction respecting row parity.

        Args:
            direction: One of 'nw', 'ne', 'sw', 'se', 'w', 'e' (or aliases which are 'n' and 's').
            distance: Number of steps to take.

        Raises:
            SpaceException: If the agent is not in a cell.
            ValueError: If the direction is invalid or no cell exists in that direction.
        """
        _require_cell(self, "move")
        direction = direction.lower()
        if direction not in self.DIRECTION_MAP_EVEN:
            raise ValueError(f"Invalid hex direction: {direction}")

        for _ in range(distance):
            row_index = self.cell.coordinate[1]
            offset_map = (
                self.DIRECTION_MAP_EVEN
                if row_index % 2 == 0
                else self.DIRECTION_MAP_ODD
            )
            self.move_relative(offset_map[direction])
