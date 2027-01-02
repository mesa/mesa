"""Cell spaces based on Voronoi tessellation around seed points.

Creates irregular spatial divisions by building cells around seed points,
where each cell contains the area closer to its seed than any other.
Features:
- Organic-looking spaces from point sets
- Automatic neighbor determination
- Area-based cell capacities
- Natural regional divisions

Useful for models requiring irregular but mathematically meaningful spatial
divisions, like territories, service areas, or natural regions.
"""

from collections.abc import Callable, Sequence
from itertools import pairwise
from random import Random

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import Delaunay, KDTree, QhullError

from mesa.discrete_space.cell import Cell
from mesa.discrete_space.discrete_space import DiscreteSpace


def round_float(x: float) -> int:  # noqa
    return int(x * 500)


def _clip(polygon: list, p: Sequence, q: Sequence) -> list:
    """Clip a convex polygon to the half-plane that is closer to p than to q."""
    nx, ny = q[0] - p[0], q[1] - p[1]
    offset = (nx * (p[0] + q[0]) + ny * (p[1] + q[1])) / 2
    clipped = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        da = nx * a[0] + ny * a[1] - offset
        db = nx * b[0] + ny * b[1] - offset
        if da <= 0:
            clipped.append(a)
        if da * db < 0:
            t = da / (da - db)
            clipped.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return clipped


class VoronoiCell(Cell):
    """A cell in a Voronoi grid.

    Subclass this for a cell class of your own, and pass it to the grid as
    ``cell_klass``.

    Attributes:
        polygon (list[np.ndarray] | None): the vertices of the region of the cell,
            clipped to the bounds of the grid. The grid sets it.
        area (float | None): the area of that polygon
    """

    __slots__ = ["area", "polygon"]

    def __init__(
        self,
        coordinate: int,
        *,
        position: np.ndarray | None = None,
        capacity: int | None = None,
        random: Random | None = None,
    ) -> None:
        """Initialise the cell.

        Args:
            coordinate: the index of the centroid of the cell
            position: the centroid of the cell
            capacity: the capacity of the cell. If None, the capacity is infinite
            random: the random number generator to use
        """
        super().__init__(
            coordinate, position=position, capacity=capacity, random=random
        )
        self.polygon: list[np.ndarray] | None = None
        self.area: float | None = None


class VoronoiGrid(DiscreteSpace[VoronoiCell]):
    """Voronoi meshed GridSpace.

    See :class:`~mesa.discrete_space.discrete_space.DiscreteSpace` for the attributes that all
    discrete spaces share.

    """

    _cell_base = VoronoiCell

    def __init__(
        self,
        centroids_coordinates: ArrayLike,
        *,
        capacity: int | Callable | None = None,
        random: Random | None = None,
        cell_klass: type[VoronoiCell] = VoronoiCell,
        bounds: ArrayLike | None = None,
    ) -> None:
        """A Voronoi Tessellation Grid.

        Given a set of points, this class creates a grid where a cell is centered in each point,
        its neighbors are the cells whose regions share an edge with it inside the bounds,
        and the capacity by the polygon area. Regions that only touch at a point, such as
        diagonal cells of a regular lattice, are not neighbors.
        If the centroids are slightly off the lattice, such as measured coordinates, some
        diagonal cells share a very short edge, and are neighbors.

        Args:
            centroids_coordinates: the (x, y) centroids of the cells, as a list of
                lists or tuples, or a NumPy array of shape (n, 2)
            capacity (int | Callable): capacity of the cells in the discrete space, or a
                callable computing the capacity of a cell from its polygon area. The
                callable returns an integer, or None for no limit.
            random (Random): random number generator
            cell_klass (type[VoronoiCell]): the class to use for the cells, VoronoiCell or a
                subclass of it
            bounds: ``[[x_min, x_max], [y_min, y_max]]``, the area the cell polygons
                are clipped to. Defaults to the bounding box of the centroids.

        Raises:
            ValueError: if the centroids are not distinct (x, y) points, or if
                bounds does not contain every centroid.
            TypeError: if the capacity, or a capacity computed from an area, is
                not an integer or None.
        """
        # Separate callable capacity from numeric capacity before passing to base class
        if callable(capacity):
            capacity_function = capacity
            numeric_capacity = None
        else:
            capacity_function = None
            numeric_capacity = capacity

        super().__init__(
            capacity=numeric_capacity, random=random, cell_klass=cell_klass
        )
        try:
            # A copy, so making it read-only below doesn't freeze the caller's array
            self.centroids_coordinates = np.array(centroids_coordinates, dtype=float)
        except ValueError as e:
            raise ValueError(
                "Centroid coordinates should be a homogeneous array of numbers"
            ) from e
        self.centroids_coordinates.flags.writeable = False  # like grid cell positions
        self.capacity_function = capacity_function
        self._validate_parameters()

        # Create cells with Integer coordinates and physical positions
        # coordinate is now an integer index
        for i, centroid in enumerate(self.centroids_coordinates):
            self._register_cell(
                self.cell_klass(
                    coordinate=i,  # Integer index
                    capacity=self.capacity,
                    random=self.random,
                    position=centroid,  # Physical centroid position
                )
            )

        # Build KD-tree for fast nearest-centroid lookup
        self._kdtree = KDTree(self.centroids_coordinates)

        centroids = self.centroids_coordinates
        if bounds is None:
            bounds = np.column_stack((centroids.min(axis=0), centroids.max(axis=0)))
        self.bounds = np.array(bounds, dtype=float, copy=True)
        if self.bounds.shape != (2, 2) or not np.all(
            (self.bounds[:, 0] <= centroids) & (centroids <= self.bounds[:, 1])
        ):
            raise ValueError(
                "bounds must be [[x_min, x_max], [y_min, y_max]] and contain every centroid"
            )
        self.bounds.flags.writeable = False
        # Work around the center of the bounds: large absolute coordinates
        # (e.g. UTM) lose floating-point precision in the triangulation.
        self._offset = self.bounds.mean(axis=1)
        self._points = (centroids - self._offset).tolist()

        self._connect_cells()
        self._build_cell_polygons()

    def __setstate__(self, state: dict) -> None:
        """Restore connections and make geometry read-only after copying or unpickling."""
        super().__setstate__(state)
        self.centroids_coordinates.flags.writeable = False
        self.bounds.flags.writeable = False

    def find_nearest_cell(self, position: np.ndarray) -> VoronoiCell:
        """Find the Voronoi cell nearest to the given position.

        Args:
            position: Physical position [x, y]

        Returns:
            Cell: The Voronoi cell whose centroid is nearest to position
        """
        position = np.asarray(position)

        # Find nearest centroid using KD-tree
        _distance, index = self._kdtree.query(position)

        return self._cells[int(index)]

    def _connect_cells(self) -> None:
        """Connect cells whose Voronoi regions share an edge, using a Delaunay triangulation."""
        try:
            indptr, indices = Delaunay(self._points).vertex_neighbor_vertices
            neighbors = [indices[indptr[i] : indptr[i + 1]] for i in self._cells]
        except QhullError:
            # Fewer than three centroids, or all on one line: each region is a
            # strip that borders the next centroid along the line.
            points = np.asarray(self._points)
            order = np.argsort(points @ (points[-1] - points[0]))
            neighbors = [[] for _ in self._cells]
            for i, j in pairwise(order):
                neighbors[i].append(j)
                neighbors[j].append(i)

        for i, cell in self._cells.items():
            for j in neighbors[i]:
                cell._connect_one_way(self._cells[int(j)])

    def _validate_parameters(self) -> None:
        if self.centroids_coordinates.ndim != 2 or len(self.centroids_coordinates) == 0:
            raise ValueError(
                "Centroids should be a sequence of points, such as a list of lists"
            )
        if self.centroids_coordinates.shape[1] != 2:
            raise ValueError("Centroids should have two coordinates each")
        # Two identical centroids have no border between them, so the
        # triangulation fails or never finishes
        unique, counts = np.unique(
            self.centroids_coordinates, axis=0, return_counts=True
        )
        if (counts > 1).any():
            raise ValueError(
                f"Centroids must be distinct, {unique[counts > 1][0].tolist()} appears more than once"
            )

    def _disconnect_regions_apart(self, polygons: dict[int, list]) -> None:
        """Disconnect Delaunay neighbours whose regions don't share an edge inside the bounds.

        The border between two regions lies on the bisector of their centroids. A
        Delaunay neighbour on the hull can share a border only outside the bounds;
        clipping then leaves no vertex of either polygon on the bisector. Regions of
        centroids on one circle, such as diagonal cells of a regular lattice, meet
        in a single point, so their vertices on the bisector coincide.
        """
        sides = self.bounds[:, 1] - self.bounds[:, 0]
        tolerance = 1e-9 * float(sides.max())
        # With all centroids on a horizontal or vertical line, the default bounds
        # have no area, so there the borders are points
        flat = sides.min() <= tolerance

        def share_edge(i: int, j: int) -> bool:
            p, q = self._points[i], self._points[j]
            nx, ny = q[0] - p[0], q[1] - p[1]
            norm = (nx * nx + ny * ny) ** 0.5
            offset = (nx * (p[0] + q[0]) + ny * (p[1] + q[1])) / 2
            # Positions along the bisector of the vertices that lie on it
            along = [
                (nx * y - ny * x) / norm
                for x, y in polygons[i]
                if abs(nx * x + ny * y - offset) <= tolerance * norm
            ]
            return bool(along) and (flat or max(along) - min(along) > tolerance)

        for i, cell in self._cells.items():
            for j in [j for j in cell.connections if i < j]:
                if not (share_edge(i, j) or share_edge(j, i)):
                    other = self._cells[j]
                    cell.disconnect(other)

    @staticmethod
    def _compute_polygon_area(polygon: list) -> float:
        polygon = np.array(polygon)
        # The shoelace formula is translation-invariant, so recentre on the
        # first vertex before summing. At large absolute coordinates (e.g.
        # utm) the cross products reach ~1e13 and their cancellation loses
        # several digits of area precision.
        polygon = polygon - polygon[0]
        x = polygon[:, 0]
        y = polygon[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    def _build_cell_polygons(self):
        (x_min, x_max), (y_min, y_max) = self.bounds - self._offset[:, None]
        box = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        polygons = {}
        for i, cell in self._cells.items():
            # A Voronoi region is the part of the plane closer to its centroid
            # than to any other, and its Delaunay neighbours alone fix its edges.
            polygon = box
            for j in cell.connections:
                polygon = _clip(polygon, self._points[i], self._points[j])
            polygons[i] = polygon
        self._disconnect_regions_apart(polygons)

        for i, cell in self._cells.items():
            polygon = polygons[i]
            polygon_area = self._compute_polygon_area(polygon)
            cell.polygon = list(np.array(polygon) + self._offset)
            cell.area = polygon_area

            if self.capacity_function is not None:
                # The capacity of this cell is derived from its area
                capacity = self.capacity_function(polygon_area)
                try:
                    cell.capacity = (
                        None if capacity is None else self._check_capacity(capacity)
                    )
                except (TypeError, ValueError) as e:
                    raise type(e)(
                        f"The capacity function returned {capacity!r} for a cell "
                        f"with area {polygon_area}, which is not a valid capacity: {e}"
                    ) from e
