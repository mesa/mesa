"""Continuous motion state and movement helpers bound to a ContinuousLocation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from mesa.agent import Agent
from mesa.experimental.locations import ContinuousLocation

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["Motion"]


def _normalize_heading(heading: ArrayLike, ndims: int | None = None) -> np.ndarray:
    """Validate and normalize a heading vector to unit length."""
    arr = np.asarray(heading, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"Heading must be a non-empty 1D vector, got shape {arr.shape}."
        )
    if ndims is not None and arr.shape != (ndims,):
        raise ValueError(f"Heading must have {ndims} dimensions, got {arr.shape[0]}.")
    if not np.isfinite(arr).all():
        raise ValueError("Heading must contain only finite values.")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Heading cannot be the zero vector.")
    return arr / norm


def _validate_speed(speed: float | int) -> float:
    """Validate that speed is a finite non-negative float."""
    value = float(speed)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Speed must be finite and non-negative, got {speed!r}.")
    return value


class _BoundMotion:
    """Per-agent motion state bound to a declared ContinuousLocation."""

    __slots__ = ("_agent", "_heading", "_loc_key", "_loc_name", "_speed")

    def __init__(
        self,
        agent: Agent,
        location: ContinuousLocation,
        *,
        speed: float,
        heading: np.ndarray | None,
    ) -> None:
        self._agent = agent
        self._loc_name = location.name
        self._loc_key = location._key
        self._speed = speed

        space = location._space(agent)
        ndims = space.ndims
        if heading is None:
            default = np.zeros(ndims, dtype=float)
            default[0] = 1.0
            self._heading = default
        else:
            self._heading = _normalize_heading(heading, ndims=ndims)

    @property
    def heading(self) -> np.ndarray:
        """Unit direction vector of motion."""
        return self._heading.copy()

    @heading.setter
    def heading(self, value: ArrayLike) -> None:
        self._heading = _normalize_heading(value, ndims=self._heading.shape[0])

    @property
    def speed(self) -> float:
        """Non-negative scalar speed."""
        return self._speed

    @speed.setter
    def speed(self, value: float | int) -> None:
        self._speed = _validate_speed(value)

    @property
    def velocity(self) -> np.ndarray:
        """Velocity vector (``heading * speed``)."""
        return self._heading * self._speed

    @velocity.setter
    def velocity(self, value: ArrayLike) -> None:
        arr = np.asarray(value, dtype=float)
        ndims = self._heading.shape[0]
        if arr.shape != (ndims,):
            raise ValueError(
                f"Velocity must have {ndims} dimensions, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Velocity must contain only finite values.")
        speed = float(np.linalg.norm(arr))
        if speed == 0.0:
            self._speed = 0.0
            return
        self._speed = speed
        self._heading = arr / speed

    def _require_2d(self, operation: str) -> None:
        ndims = self._heading.shape[0]
        if ndims != 2:
            raise ValueError(
                f"{operation} is only defined for 2D motion, got {ndims}D."
            )

    @property
    def angle(self) -> float:
        """Heading angle in radians counterclockwise from the +x axis (2D only)."""
        self._require_2d("angle")
        return float(math.atan2(self._heading[1], self._heading[0]))

    @angle.setter
    def angle(self, value: float | int) -> None:
        self._require_2d("angle")
        radians = float(value)
        if not math.isfinite(radians):
            raise ValueError(f"Angle must be finite, got {value!r}.")
        self._heading = np.array([math.cos(radians), math.sin(radians)], dtype=float)

    def turn(self, angle: float | int) -> np.ndarray:
        """Rotate the 2D heading counterclockwise by ``angle`` radians."""
        self._require_2d("turn")
        radians = float(angle)
        if not math.isfinite(radians):
            raise ValueError(f"Angle must be finite, got {angle!r}.")
        cos_a = math.cos(radians)
        sin_a = math.sin(radians)
        hx = self._heading[0]
        hy = self._heading[1]
        self._heading = np.array(
            [hx * cos_a - hy * sin_a, hx * sin_a + hy * cos_a], dtype=float
        )
        return self._heading.copy()

    def face(self, target: ArrayLike | Agent) -> np.ndarray:
        """Point heading toward ``target`` (coordinate or placed agent)."""
        loc_name = self._loc_name
        handle = self._agent.__dict__.get(self._loc_key)
        if handle is None:
            raise ValueError(
                f"{type(self._agent).__name__}.{loc_name} is not placed in a space."
            )

        if isinstance(target, Agent):
            target_pos = getattr(target, loc_name, None)
            if target_pos is None:
                target_pos = getattr(target, "position", None)
            if target_pos is None:
                raise ValueError(
                    f"{type(target).__name__} has no position at {loc_name!r}."
                )
        else:
            target_pos = target

        ndims = self._heading.shape[0]
        target_arr = np.asarray(target_pos, dtype=float)
        if target_arr.shape != (ndims,):
            raise ValueError(
                f"Target must have {ndims} dimensions, got shape {target_arr.shape}."
            )
        if not np.isfinite(target_arr).all():
            raise ValueError("Target must contain only finite values.")

        delta = -handle.space.calculate_difference_vector(
            target_arr, agents=[self._agent]
        )[0]
        norm = float(np.linalg.norm(delta))
        if norm == 0.0:
            return self.heading
        self._heading = delta / norm
        return self.heading

    def forward(self, distance: float | int | None = None) -> np.ndarray:
        """Move the agent along its heading by ``distance`` (defaults to ``speed``)."""
        step_distance = self._speed if distance is None else float(distance)
        if not math.isfinite(step_distance):
            raise ValueError(f"Distance must be finite, got {distance!r}.")
        handle = self._agent.__dict__.get(self._loc_key)
        if handle is None:
            raise ValueError(
                f"{type(self._agent).__name__}.{self._loc_name} is not placed in a space."
            )
        pos = handle.space._agent_positions[handle._mesa_index]
        setattr(self._agent, self._loc_name, pos + self._heading * step_distance)
        return handle.space._agent_positions[handle._mesa_index].copy()


class Motion:
    """Descriptor giving an agent continuous motion bound to a ContinuousLocation.

    Args:
        location: The ``ContinuousLocation`` attribute this motion updates.
        speed: Initial non-negative speed (defaults to ``0.0``).
        heading: Initial direction vector, normalized to unit length. Defaults to
            the first coordinate axis ``[1.0, 0.0, ...]``.
    """

    def __init__(
        self,
        location: ContinuousLocation | property,
        *,
        speed: float | int = 0.0,
        heading: ArrayLike | None = None,
    ) -> None:
        """Initialize a Motion descriptor bound to ``location``."""
        if not isinstance(location, (ContinuousLocation, property)):
            raise TypeError(
                "Motion requires a ContinuousLocation instance, "
                f"got {type(location).__name__}."
            )
        self.location = location
        self._default_speed = _validate_speed(speed)
        self._default_heading = None if heading is None else _normalize_heading(heading)
        self.name: str | None = None
        self._key: str | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        """Record the attribute name and resolve inherited location properties."""
        if isinstance(self.location, property):
            resolved = next(
                (
                    loc
                    for loc in getattr(owner, "_mesa_locations", ())
                    if isinstance(loc, ContinuousLocation)
                    and loc._installed is self.location
                ),
                None,
            )
            if resolved is None:
                raise TypeError(
                    f"{owner.__name__}.{name} must be bound to a ContinuousLocation on {owner.__name__}."
                )
            self.location = resolved
        self.name = name
        self._key = f"_mesa_motion_{name}"

    def __get__(self, instance: Agent | None, owner: type) -> Motion | _BoundMotion:
        """Return the descriptor on the class, or the bound motion handle on an agent."""
        if instance is None:
            return self
        bound = instance.__dict__.get(self._key)
        if bound is None:
            bound = _BoundMotion(
                instance,
                self.location,
                speed=self._default_speed,
                heading=self._default_heading,
            )
            instance.__dict__[self._key] = bound
        return bound

    def __set__(self, instance: Agent, value: object) -> None:
        """Reject direct assignment to the Motion attribute."""
        raise AttributeError(
            f"{type(instance).__name__}.{self.name} is read-only; "
            "update .speed, .heading, or .velocity instead."
        )
