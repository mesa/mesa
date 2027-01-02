"""A Continuous Space class."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from random import Random
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

from mesa.agent import Agent, AgentSet

_FLOAT64 = np.dtype(float)
_MIN_REDUCE = np.minimum.reduce
_MAX_REDUCE = np.maximum.reduce
_INF = math.inf

if TYPE_CHECKING:
    from .continuous_space_agents import ContinuousSpaceAgent


class ContinuousSpace[A: ContinuousSpaceAgent]:
    """Continuous space where each agent can have an arbitrary position."""

    @property
    def x_min(self):  # noqa: D102
        # compatibility with solara_viz
        return self.dimensions[0, 0]

    @property
    def x_max(self):  # noqa: D102
        # compatibility with solara_viz
        return self.dimensions[0, 1]

    @property
    def y_min(self):  # noqa: D102
        # compatibility with solara_viz
        return self.dimensions[1, 0]

    @property
    def y_max(self):  # noqa: D102
        # compatibility with solara_viz
        return self.dimensions[1, 1]

    @property
    def width(self):  # noqa: D102
        # compatibility with solara_viz
        return self.size[0]

    @property
    def height(self):  # noqa: D102
        # compatibility with solara_viz
        return self.size[1]

    def __init__(
        self,
        dimensions: ArrayLike,
        *,
        torus: bool = False,
        random: Random | None = None,
        n_agents: int = 100,
    ) -> None:
        """Create a new continuous space.

        Args:
            dimensions: a numpy array like object where each row specifies the minimum and maximum value of that dimension.
            torus: boolean for whether the space wraps around or not
            random: a seeded stdlib random.Random instance
            n_agents: the expected number of agents in the space

        Internally, a numpy array is used to store the positions of all agents. This is resized if needed,
        but you can control the initial size explicitly by passing n_agents.

        Raises:
            ValueError: If dimensions is not a non-empty (n_dims, 2) array-like, if a
                lower bound is not less than its upper bound, if torus is True with
                an infinite bound, or if n_agents is negative.
            TypeError: If n_agents is not an integer.

        """
        if random is None:
            warnings.warn(
                "Random number generator not specified, this can make models non-reproducible. Please pass a random number generator explicitly",
                UserWarning,
                stacklevel=2,
            )
            random = Random()
        self.random = random

        self.dimensions: np.array = np.array(dimensions, dtype=float, copy=True)
        self.dimensions.flags.writeable = False
        if (
            self.dimensions.ndim != 2
            or self.dimensions.shape[0] == 0
            or self.dimensions.shape[1] != 2
        ):
            raise ValueError(
                "dimensions must be a non-empty 2D array of shape (n_dims, 2), "
                f"got shape {self.dimensions.shape}"
            )
        self.ndims: int = self.dimensions.shape[0]
        # Every dimension needs a positive width: reversed bounds make no sense, and
        # zero width breaks torus wrapping (modulo zero) whether or not torus is set.
        lower, upper = self.dimensions[:, 0], self.dimensions[:, 1]
        if not np.all(lower < upper):
            raise ValueError(
                "each lower bound must be less than its upper bound, "
                f"got dimensions {self.dimensions.tolist()}"
            )
        # Wrapping needs a finite size; inf bounds make torus arithmetic produce NaN/inf.
        if torus and not np.all(np.isfinite(self.dimensions)):
            raise ValueError(
                "a torus requires finite bounds, "
                f"got dimensions {self.dimensions.tolist()}"
            )

        self.size: np.array = self.dimensions[:, 1] - self.dimensions[:, 0]
        self.size.flags.writeable = False
        self.center: np.array = np.sum(self.dimensions, axis=1) / 2
        self.center.flags.writeable = False

        # Plain Python copies of the bounds, used by _wrap_point for a cheap bounds check.
        self._lower: tuple[float, ...] = tuple(float(v) for v in self.dimensions[:, 0])
        self._upper: tuple[float, ...] = tuple(float(v) for v in self.dimensions[:, 1])
        self._min_half_size: float = float(self.size.min()) / 2

        self.torus: bool = torus

        # self._agent_positions is the array containing all agent positions
        # plus potential extra empty rows
        self._agent_positions: np.array = np.empty(
            (n_agents, self.dimensions.shape[0]), dtype=float
        )

        # the list of agents in the space
        self.active_agents = []
        self._n_agents = 0  # the number of active agents in the space

        #  a mapping from agents to index and vice versa
        self._index_to_agent: dict[int, Agent] = {}
        # Agents placed through a ContinuousLocation keep their index on a handle,
        # so that one agent can be in several spaces
        self._holders: dict[Agent, object] = {}

    def __setstate__(self, state):
        """Restore the state and the read-only geometry arrays.

        ``copy.deepcopy`` and pickle protocols below 5 restore NumPy arrays as
        writeable.
        """
        self.__dict__.update(state)
        self.dimensions.flags.writeable = False
        self.size.flags.writeable = False
        self.center.flags.writeable = False
        if not hasattr(self, "_min_half_size"):
            self._min_half_size = float(self.size.min()) / 2

    @property
    def agent_positions(self) -> np.ndarray:
        """The positions of all agents, in the order of ``active_agents``.

        This is a read-only view, so it changes when agents move. Get it again after
        adding or removing agents. Assign to ``agent.position`` to move an agent.
        """
        positions = self._agent_positions[: self._n_agents]
        positions.flags.writeable = False
        return positions

    @property
    def agents(self) -> AgentSet[A]:
        """Return an AgentSet with the agents in the space."""
        return AgentSet(self.active_agents, random=self.random)

    def _add_agent(self, agent: Agent, holder=None) -> int:
        """Helper method for adding an agent to the space.

        This method manages the numpy array with the agent positions and ensuring it is
        enlarged if and when needed. It is called automatically by ContinuousSpaceAgent when created.

        Args:
            agent: the agent to add
            holder: the object that keeps the agent's index, if not the agent itself

        """
        index = self._n_agents
        self._n_agents += 1

        current_capacity = self._agent_positions.shape[0]
        if current_capacity <= index:
            # expand using pre-allocation with a growth factor
            growth_factor = 0.2
            n = max(int(current_capacity * growth_factor), 20)
            new_capacity = current_capacity + n

            new_positions = np.empty(
                (new_capacity, self.dimensions.shape[0]), dtype=float
            )
            new_positions[:current_capacity] = self._agent_positions
            self._agent_positions = new_positions

        if holder is None:
            agent._mesa_index = index
        else:
            holder._mesa_index = index
            self._holders[agent] = holder
        self._index_to_agent[index] = agent

        self.active_agents.append(agent)

        return index

    def _remove_agent(self, agent: Agent) -> None:
        """Remove an agent from the space.

        This method is automatically called by ContinuousSpaceAgent.remove.

        """
        holders = self._holders
        index = holders.pop(agent, agent)._mesa_index
        last_index = self._n_agents - 1

        # If the removed agent isn't already the last one, swap the last one into its place
        if index != last_index:
            last_agent = self.active_agents[last_index]

            # Swap in active_agents list
            self.active_agents[index] = last_agent

            # Swap in numpy array
            self._agent_positions[index] = self._agent_positions[last_index]

            holders.get(last_agent, last_agent)._mesa_index = index
            self._index_to_agent[index] = last_agent

        # Pop the last elements
        self.active_agents.pop()
        self._index_to_agent.pop(last_index, None)
        self._n_agents -= 1

    def calculate_difference_vector(
        self, point: np.ndarray, agents=None, *, points: ArrayLike | None = None
    ) -> np.ndarray:
        """Calculate the difference vector from the point to agents or other points.

        Args:
            point: the point to calculate the difference vector for
            agents: the agents to calculate the difference vector of point with. By default,
                    all agents are considered.
            points: one point, or an array with a point per row, to use instead of
                    agents. The result has the same shape.

        Raises:
            ValueError: If any supplied agent is not in this space, if both agents and
                points are given, or if the points have the wrong number of coordinates.

        Notes:
            On a torus, points are wrapped into the space bounds before the
            difference is taken, so a point outside the bounds is equivalent to
            its wrapped counterpart.

        """
        point = np.asanyarray(point)
        self._validate_point(point)
        if self.torus:
            point = self._wrap_point(point)

        if points is not None:
            if agents is not None:
                raise ValueError("give either agents or points, not both")
            positions = np.asarray(points, dtype=float)
            if positions.size == 0:
                positions = positions.reshape(0, self.ndims)
            if positions.shape[-1:] != (self.ndims,):
                raise ValueError(
                    f"points must have {self.ndims} coordinates each, "
                    f"got an array of shape {positions.shape}"
                )
            if self.torus:
                # Like _wrap_point: a point on the upper bound stays there
                lower, upper = self.dimensions.T
                inside = ((positions >= lower) & (positions <= upper)).all(
                    axis=-1, keepdims=True
                )
                positions = np.where(inside, positions, self.torus_correct(positions))
        elif agents is None:
            positions = self._agent_positions[: self._n_agents]
        else:
            positions = self._agent_positions[self._indices(agents)]

        return self._difference(point, positions)

    def calculate_distances(
        self,
        point: ArrayLike,
        agents: Iterable[Agent] | None = None,
        *,
        _in_bounds: bool = False,
        _snapshot_agents: bool = True,
    ) -> tuple[list, np.ndarray]:
        """Return the agents and their distances to the point.

        By default, the returned agent list is a snapshot aligned with
        the calculated distances, even if space membership later changes.

        Args:
            point: the point the distances are calculated from
            agents: the agents to calculate the distances to. By default,
                    all agents are considered.
            _in_bounds: internal, True if the point is known to be inside the space, which
                    skips the bounds check on a torus. Agents use it with their own position.
            _snapshot_agents: internal, whether to copy the agent list.
                Internal queries that build their own result lists can skip this copy.

        Raises:
            ValueError: If any supplied agent is not in this space.

        Notes:
            On a torus, the point is wrapped into the space bounds before distances
            are taken, so a point outside the bounds is equivalent to its wrapped
            counterpart.

        """
        point = np.asanyarray(point)
        if not _in_bounds:
            self._validate_point(point)

        if agents is None:
            positions = self._agent_positions[: self._n_agents]
            agents = (
                self.active_agents.copy() if _snapshot_agents else self.active_agents
            )
        else:
            agents = list(agents)
            positions = self._agent_positions[self._indices(agents)]

        if self.torus:
            # The minimum image convention below only holds while the separation
            # is at most the space size on each axis, which an out-of-bounds
            # query point can break, so wrap the point into the bounds first.
            if not _in_bounds:
                point = self._wrap_point(point)

            delta = positions - point
            np.abs(delta, out=delta)
            np.minimum(delta, self.size - delta, out=delta)
            delta *= delta

            # + is much faster than np.sum or array.sum
            dists = delta[:, 0] + delta[:, 1] if self.ndims == 2 else delta.sum(axis=1)
            np.sqrt(dists, out=dists)
        else:
            dists = cdist(point[np.newaxis, :], positions)[0, :]
        return agents, dists

    def _indices(self, agents: Iterable[Agent]) -> list[int]:
        # Inline the membership check from _index_of for performance.
        # Keep the membership checks in both methods consistent.
        get_holder = self._holders.get
        get_agent = self._index_to_agent.get
        indices = []

        for agent in agents:
            try:
                index = get_holder(agent, agent)._mesa_index
            except AttributeError:
                raise ValueError("Agent is not in this space.") from None

            if index is None or get_agent(index) is not agent:
                raise ValueError("Agent is not in this space.")

            indices.append(index)

        return indices

    def _index_of(self, agent: Agent) -> int | None:
        """Return the agent's row in the position array, or None if it is not here."""
        index = getattr(self._holders.get(agent, agent), "_mesa_index", None)
        if index is None or self._index_to_agent.get(index) is not agent:
            return None
        return index

    def _position_of(self, agent: Agent) -> np.ndarray | None:
        """Return the agent's position in this space, or None if it is not here."""
        index = self._index_of(agent)
        return None if index is None else self._agent_positions[index]

    def get_agents_in_radius(
        self,
        point: ArrayLike,
        radius: float | int = 1,
        *,
        exclude: Agent | None = None,
        _in_bounds: bool = False,
    ) -> tuple[list, np.ndarray]:
        """Return the agents and their distances within a radius for the point.

        Args:
            point: the point to search around
            radius: the radius to search within
            exclude: an agent to leave out of the result, typically the one asking

        Notes:
            The order of the returned agents is unspecified; in
            particular, it is not guaranteed to be sorted by distance.

        """
        if not _in_bounds:
            point = np.asanyarray(point)
            self._validate_point(point)

        n = self._n_agents
        if n == 0 or radius < 0:
            if self.torus and not _in_bounds:
                self._wrap_point(point)
            return [], np.empty(0, dtype=float)

        positions = self._agent_positions[:n]
        if self.torus:
            if not _in_bounds:
                point = self._wrap_point(point)
            delta = positions - point
            np.abs(delta, out=delta)
            np.minimum(delta, self.size - delta, out=delta)
        else:
            delta = positions - point

        delta *= delta
        sq_dists = delta[:, 0] + delta[:, 1] if self.ndims == 2 else delta.sum(axis=1)

        radius_sq = 1.0 * radius * radius
        if (radius_sq == _INF and radius != _INF) or (radius_sq == 0.0 and radius > 0):
            distances = np.sqrt(sq_dists)
            logical = distances <= radius
            if exclude is not None and (index := self._index_of(exclude)) is not None:
                logical[index] = False
            indices = logical.nonzero()[0]
            agents = self.active_agents
            return [agents[i] for i in indices.tolist()], distances[indices]

        # Compare squared distances with a tiny relative slack so rounding in
        # sqrt(sq_dists) never misses points whose distance rounds down to radius,
        # then verify exact distance <= radius on the few surviving candidates.
        logical = sq_dists <= radius_sq * (1.0 + 1e-12)
        if exclude is not None and (index := self._index_of(exclude)) is not None:
            logical[index] = False
        indices = logical.nonzero()[0]
        distances = np.sqrt(sq_dists[indices])
        if distances.size and _MAX_REDUCE(distances) > radius:
            close = distances <= radius
            indices = indices[close]
            distances = distances[close]
        agents = self.active_agents
        return [agents[i] for i in indices.tolist()], distances

    def get_pairs_in_radius(
        self, radius: float | int = 1
    ) -> tuple[list[Agent], list[Agent], np.ndarray]:
        """Return all pairs of agents within a radius of each other, and their distances.

        Each pair is returned once. This is much faster than a query for every agent,
        for models in which all agents look around before anyone moves::

            for a, b, distance in zip(*space.get_pairs_in_radius(2)):
                ...

        Args:
            radius: the radius to search within

        Returns:
            The first agent of each pair, the second agent of each pair, and the
            distances between them.

        Notes:
            The pairs are a snapshot: they don't change when agents move or are removed.
            Their order is the same for the same seed, but not random. Shuffle them if
            it matters which pair comes first, like for collisions.
        """
        positions = points = self.agent_positions
        box = None
        if self.torus:
            # KDTree needs points from 0 up to, but not including, the size
            points, box = (positions - self.dimensions[:, 0]) % self.size, self.size
        # KDTree compares squares, so rounding can miss pairs exactly the radius apart.
        # Search slightly further, and filter on the distance below.
        pairs = KDTree(points, boxsize=box).query_pairs(
            radius * (1 + 1e-9), output_type="ndarray"
        )
        # The order that KDTree returns is not documented, so sort the pairs
        first, second = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].T
        difference = self._difference(positions[first], positions[second])
        distances = np.sqrt((difference**2).sum(axis=1))
        # KDTree squares the radius, so it also finds pairs for a negative one
        close = distances <= radius
        agents = self.active_agents
        return (
            [agents[i] for i in first[close]],
            [agents[i] for i in second[close]],
            distances[close],
        )

    def get_k_nearest_agents(
        self,
        point: ArrayLike,
        k: int = 1,
        *,
        exclude: Agent | None = None,
        _in_bounds: bool = False,
    ) -> tuple[list, np.ndarray]:
        """Return the k nearest agents and their distances to the point.

        Args:
            point: the point to search around
            k: the number of agents to return
            exclude: an agent to leave out of the result, typically the one asking

        Notes:
            This method returns exactly k agents, ignoring ties. The agents are
            returned in order of increasing distance. In case of ties, the
            earlier an agent is created the higher it will rank (lower unique_id).

            If fewer than k agents are present in the space, all agents are returned
            and a UserWarning is emitted to indicate that the requested k could not be
            satisfied. If the space is empty or k <= 0, an empty result is returned
            without a warning.

        """
        agents, dists = self.calculate_distances(
            point, _in_bounds=_in_bounds, _snapshot_agents=False
        )
        n = len(dists)
        if exclude is not None and (index := self._index_of(exclude)) is not None:
            dists[index] = np.inf
            n -= 1
        # Handle empty space or invalid k
        if n == 0 or k <= 0:
            return [], np.array([])

        # If fewer agents exist than requested, warn and return all available agents
        if k > n:
            warnings.warn(
                f"Requested k={k} nearest agents but only {n} agent(s) are present in the space. "
                f"Returning all {n} agent(s).",
                UserWarning,
                stacklevel=2,
            )
            k = n

        # A single nearest agent does not require partial sorting.
        if k == 1:
            index = np.argmin(dists)
            ties = np.flatnonzero(dists == dists[index])
            if ties.size:
                if ties.size > 1:
                    index = min(ties, key=lambda i: agents[i].unique_id)
                return [agents[index]], dists[[index]]

        # np.argpartition expects zero-based index (k-1) and returns the indices
        # of the k smallest distances.
        indices = np.argpartition(dists, k - 1)[:k]

        # argpartition may choose any agents tied at the cutoff. Keep all closer
        # agents, then fill the remaining places with the earliest created ties.
        cutoff = dists[indices].max()
        closer = np.flatnonzero(dists < cutoff)
        cutoff_ties = np.flatnonzero(dists == cutoff)
        if len(cutoff_ties) > k - len(closer):
            cutoff_indices = np.flatnonzero(dists[indices] == cutoff)
            cutoff_ties = sorted(cutoff_ties, key=lambda i: agents[i].unique_id)
            indices[cutoff_indices] = cutoff_ties[: k - len(closer)]

        # Return the selected agents nearest first. Agents at equal distances
        # are ordered by creation order (unique_id). np.lexsort uses the last
        # key as the primary sort key, so distance takes precedence over id.
        unique_ids = np.array([agents[i].unique_id for i in indices])
        indices = indices[np.lexsort((unique_ids, dists[indices]))]

        agents = [agents[i] for i in indices]
        return agents, dists[indices]

    def calculate_point_towards(
        self, point: ArrayLike, target: ArrayLike, distance: float
    ) -> np.ndarray:
        """Return the point you reach by going from a point straight to a target.

        It stops at the target, and on a torus it takes the shortest way. It doesn't
        move anyone, so assign the result::

            self.position = space.calculate_point_towards(self.position, target, 1)

        Args:
            point: where to start
            target: where to go
            distance: how far to go at most

        Raises:
            ValueError: If distance is negative or NaN, or if a point is not in the
                space. A torus wraps points instead.
        """
        if not distance >= 0:
            raise ValueError(f"distance must be 0 or more, got {distance}")
        point, target = self._check_point(point), self._check_point(target)
        difference = self._difference(point, target)
        length = math.sqrt(difference @ difference)
        # Without isclose, rounding can leave an agent just short of the target
        if length <= distance or math.isclose(length, distance):
            return target.copy()
        return self._check_point(point + difference * (distance / length))

    def _difference(self, point: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Return the shortest vector from a point to one or more others.

        On a torus, all points have to be inside the bounds.
        """
        delta = targets - point

        if self.torus:
            if not delta.size:
                return (
                    delta
                    if delta.dtype == _FLOAT64
                    else delta.astype(float, copy=False)
                )

            # Skip wrapping when every coordinate is strictly closer than half
            # the shortest side (the common case for local neighborhood queries).
            min_half = self._min_half_size
            if (
                _MIN_REDUCE(delta, axis=None) > -min_half
                and _MAX_REDUCE(delta, axis=None) < min_half
            ):
                return (
                    delta
                    if delta.dtype == _FLOAT64
                    else delta.astype(float, copy=False)
                )

            inverse_delta = delta - np.sign(delta) * self.size

            # we need to use the lowest absolute value from delta and inverse delta
            delta = np.where(
                np.abs(delta) < np.abs(inverse_delta),
                delta,
                inverse_delta,
            )
            if delta.dtype != _FLOAT64:
                delta = delta.astype(float, copy=False)

        return delta

    def clip(self, point: ArrayLike) -> np.ndarray:
        """Return the closest point inside the bounds. A torus wraps the point instead.

        It doesn't move anyone, so assign the result::

            self.position = space.clip(self.position + step)

        Raises:
            ValueError: If the point doesn't have one coordinate per dimension.
        """
        point = np.array(point, dtype=float)
        self._validate_point(point)
        if self.torus:
            return self._wrap_point(point)
        return np.clip(point, *self.dimensions.T)

    def in_bounds(self, point: np.ndarray) -> bool:
        """Check if a point, or every point in an array of points, is inside the bounds.

        Args:
            point: An array of shape ``(n_dims,)`` for one point or
                ``(n_points, n_dims)`` for several points. Use ``np.asarray``
                to convert other array-like values before calling this method.

        Returns:
            True if the point, or every one of the points, is inside the bounds.
            The bounds are included.

        Raises:
            ValueError: If a point doesn't have one coordinate per dimension.
        """
        if point.ndim != 1:
            n_coordinates = point.shape[-1] if point.ndim else 0
            if n_coordinates != self.ndims:
                subject = "points have" if point.ndim > 1 else "point has"
                raise ValueError(self._describe_dimension_error(n_coordinates, subject))
            return bool(
                (
                    (point >= self.dimensions[:, 0]) & (point <= self.dimensions[:, 1])
                ).all()
            )

        # A single point: Python numbers are faster than NumPy for so few values
        if len(point) != self.ndims:
            raise ValueError(self._describe_dimension_error(len(point), "point has"))
        for value, lower, upper in zip(point.tolist(), self._lower, self._upper):
            if not lower <= value <= upper:
                return False
        return True

    def _validate_point(self, point: np.ndarray) -> None:
        """Validate that a query point is 1D with one coordinate per space dimension."""
        if point.shape != (self.ndims,):
            if point.ndim == 1:
                raise ValueError(
                    self._describe_dimension_error(len(point), "point has")
                )
            raise ValueError(
                f"point must have shape ({self.ndims},), got {point.shape}"
            )

    def _describe_dimension_error(self, n_coordinates: int, subject: str) -> str:
        """Return the message for a point with the wrong number of coordinates."""
        coordinates = "coordinate" if n_coordinates == 1 else "coordinates"
        dimensions = "dimension" if self.ndims == 1 else "dimensions"
        return (
            f"{subject} {n_coordinates} {coordinates}, but the space has "
            f"{self.ndims} {dimensions}"
        )

    def _check_point(self, value: ArrayLike) -> np.ndarray:
        """Return value as one point in the space, wrapped on a torus.

        Agents and continuous locations both place agents through this, so they
        accept and reject the same points with the same messages.

        Args:
            value: the point, with one coordinate per dimension

        Returns:
            The point as a float array, wrapped into the space on a torus.

        Raises:
            ValueError: If value isn't one point with a coordinate per dimension,
                has a NaN or infinite coordinate, or lies outside a space that is
                not a torus.
        """
        point = np.asarray(value, dtype=float)
        if point.shape != (self.ndims,):
            if point.ndim > 1:
                raise ValueError(
                    f"expected one point with {self.ndims} coordinates, "
                    f"got an array of shape {point.shape}"
                )
            n_coordinates = len(point) if point.ndim else 0
            raise ValueError(self._describe_dimension_error(n_coordinates, "point has"))

        if not self.in_bounds(point):
            # NaN and inf are never in bounds, and a torus would wrap them to NaN.
            if not np.isfinite(point).all():
                raise ValueError(f"point {value} has a NaN or infinite coordinate")
            if not self.torus:
                raise ValueError(f"point {value} is outside the bounds of the space")
            point = self.torus_correct(point)
        return point

    def _wrap_point(self, point: np.ndarray) -> np.ndarray:
        """Wrap point into the bounds, skipping the numpy work if it is already inside."""
        for value, lower, upper in zip(point.tolist(), self._lower, self._upper):
            if value < lower or value > upper:
                return self.torus_correct(point)
        return point

    def torus_correct(self, point: ArrayLike) -> np.ndarray:
        """Apply a torus correction to the point."""
        point = np.asanyarray(point)
        lower, upper = self.dimensions.T
        wrapped = lower + np.mod(point - lower, self.size)
        # Rounding can put a wrapped coordinate just above the upper bound.
        wrapped = np.clip(wrapped, lower, upper)
        return np.where((point >= lower) & (point < upper), point, wrapped)
