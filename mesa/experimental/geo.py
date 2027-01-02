"""Geographic data in Mesa's own spaces.

Needs ``pip install mesa[geo]``. There is no geographic agent class. An agent says
where it is with locations, as in any other model::

    class Person(Agent):
        position = ContinuousLocation("city")
        district = CellLocation("districts", follows=position, outside="leave")

    class City(Model):
        def __init__(self, gdf):
            super().__init__()
            self.districts = PolygonSpace.from_geodataframe(gdf, random=self.random)
            self.city = ContinuousSpace(
                self.districts.bounds, crs=gdf.crs, random=self.random
            )

Which one to use:

- ``PolygonSpace``: polygons that agents are in, such as districts.
- ``Raster``: values that agents look up at a point, such as elevation. Use
  ``Raster.to_grid`` if agents live in its cells.

Reproject data when you load it: all spaces of a model that belong together need the
same coordinate reference system (CRS), in a unit you can measure distances in, such
as meters. Nothing here reprojects, and locations refuse to combine spaces with a
different ``crs``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from random import Random
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

try:
    import shapely
except ImportError as e:  # pragma: no cover
    raise ImportError("mesa.experimental.geo needs: pip install mesa[geo]") from e

from mesa.discrete_space import Cell, Grid, OrthogonalMooreGrid
from mesa.discrete_space.discrete_space import DiscreteSpace
from mesa.exceptions import SpaceException

if TYPE_CHECKING:
    import geopandas as gpd
    from shapely import Geometry


__all__ = ["PolygonCell", "PolygonSpace", "Raster"]


class PolygonCell(Cell):
    """A cell with a polygon.

    Attributes:
        geometry: the shapely Polygon or MultiPolygon of the cell, which can't be
            replaced
    """

    __slots__ = ["_geometry"]

    @property
    def geometry(self) -> Geometry:
        """The polygon of the cell. Read-only, because the space has an index of it."""
        return self._geometry


class PolygonSpace(DiscreteSpace[PolygonCell]):
    """A discrete space whose cells are polygons, such as districts.

    Regions can leave gaps, but can't overlap: an agent is in one region at a time.
    For data with several levels, such as countries and their provinces, make a space
    for each level. Neighbors are regions that touch, also in a single point. A
    cell's ``position`` is a point that is certain to be inside it.

    The regions are fixed. If something spreads, such as a flood, let the regions stay
    the same and change a property layer. If the shapes themselves have to change,
    make a new space and assign the position of every agent again.

    Attributes:
        geometries (np.ndarray): the polygons, in the order of the cells
        bounds (np.ndarray): the lower and upper bound along x and y
        crs: the coordinate reference system of the polygons
    """

    _cell_base = PolygonCell

    def __init__(
        self,
        geometries: Iterable[Geometry],
        *,
        crs: Any = None,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[PolygonCell] = PolygonCell,
    ) -> None:
        """Create a space with a cell for each polygon.

        Args:
            geometries: shapely Polygons or MultiPolygons
            crs: the coordinate reference system, which is only compared
            capacity: the maximum number of agents in a cell, or None for no limit
            random: random number generator
            cell_klass: the class for the cells, PolygonCell or a subclass of it

        Raises:
            ValueError: if there are no geometries, if one is empty, invalid or not
                a polygon, or if two overlap by more than 5% of the smaller one.
                Real data often has small overlaps along borders.
        """
        super().__init__(
            capacity=capacity, random=random, cell_klass=cell_klass, crs=crs
        )
        self._index = None
        self.geometries = np.array(list(geometries), dtype=object)
        if not len(self.geometries):
            raise ValueError("A PolygonSpace needs at least one polygon.")
        polygon = np.isin(
            shapely.get_type_id(self.geometries),
            (shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON),
        )
        wrong = ~polygon | shapely.is_empty(self.geometries)
        if wrong.any():
            raise ValueError(
                "Regions must be polygons that aren't empty. These rows aren't: "
                f"{np.flatnonzero(wrong)[:10].tolist()}."
            )
        invalid = ~shapely.is_valid(self.geometries)
        if invalid.any():
            raise ValueError(
                "These rows are invalid polygons, for example because their outline "
                f"crosses itself: {np.flatnonzero(invalid)[:10].tolist()}. Repair "
                "them first, with shapely.make_valid or GeoDataFrame.make_valid."
            )

        bounds = shapely.total_bounds(self.geometries)
        self.bounds = np.array([bounds[[0, 2]], bounds[[1, 3]]])
        shapely.prepare(self.geometries)
        self._tree = shapely.STRtree(self.geometries)

        inside = shapely.get_coordinates(shapely.point_on_surface(self.geometries))
        for i, position in enumerate(inside):
            cell = self.cell_klass(
                i, position=position, capacity=self.capacity, random=self.random
            )
            cell._geometry = self.geometries[i]
            self._register_cell(cell)
        self._connect_cells()
        self._lock()

    def __setstate__(self, state: dict) -> None:
        """Restore the state, and make the geometry read-only again after copying."""
        super().__setstate__(state)
        self._lock()

    def _lock(self) -> None:
        self.geometries.flags.writeable = False
        self.bounds.flags.writeable = False

    @classmethod
    def from_geodataframe(
        cls, gdf: gpd.GeoDataFrame, columns: Iterable[str] = (), **kwargs
    ) -> PolygonSpace:
        """Create a space with a cell for each row.

        Args:
            gdf: a GeoDataFrame, already in the CRS of the model
            columns: columns to add as property layers, so that a column ``income``
                is ``cell.income`` and ``space.income``. The values are copied.
            **kwargs: arguments of PolygonSpace
        """
        space = cls(gdf.geometry, crs=gdf.crs, **kwargs)
        for name in columns:
            space.add_property_layer(name, gdf[name].to_numpy())
        space._index = gdf.index
        return space

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """Return the regions with their property layers, to plot or to save.

        The rows have the index of the GeoDataFrame that the space was made from.

        ``space.to_geodataframe().plot("income")`` draws a map, and ``explore``
        instead of ``plot`` an interactive one.
        """
        import geopandas as gpd  # noqa: PLC0415

        columns = {name: array.copy() for name, array in self.property_layers.items()}
        return gpd.GeoDataFrame(
            columns, index=self._index, geometry=self.geometries, crs=self.crs
        )

    def _connect_cells(self) -> None:
        a, b = self._tree.query(self.geometries, predicate="intersects")
        a, b = a[a < b], b[a < b]
        self._check_overlap(a, b)
        # Sorted, because the order of neighbors affects seeded runs
        for i, j in sorted(zip(a.tolist(), b.tolist(), strict=True)):
            self._cells[i].connect(self._cells[j])
            self._cells[j].connect(self._cells[i])

    def _check_overlap(self, a: np.ndarray, b: np.ndarray) -> None:
        """Raise if regions a[i] and b[i] overlap by more than a sliver."""
        more = ~shapely.touches(self.geometries[a], self.geometries[b])
        a, b = a[more], b[more]
        first, second = self.geometries[a], self.geometries[b]
        shared = shapely.area(shapely.intersection(first, second))
        smaller = np.minimum(shapely.area(first), shapely.area(second))
        overlap = shared > 0.05 * smaller
        if overlap.any():
            pairs = sorted(zip(a[overlap].tolist(), b[overlap].tolist(), strict=True))
            raise ValueError(
                f"{len(pairs)} pairs of regions overlap, such as rows {pairs[:5]}, but "
                "an agent can only be in one region of a space. If the data has "
                "several levels, such as countries and their provinces, make a "
                "PolygonSpace for each level. Otherwise remove duplicate rows, or cut "
                "the overlap out of one region with shapely.difference."
            )

    def find_nearest_cell(self, position: ArrayLike) -> PolygonCell:
        """Return the cell that contains a point.

        A point on a shared border, or in a small overlap, belongs to the first of
        the regions.

        Raises:
            ValueError: if the point is in no region
        """
        found = self._tree.query(shapely.Point(position), predicate="intersects")
        if not len(found):
            # As a list, because formatting an array takes longer than the lookup
            position = np.asarray(position).tolist()
            raise ValueError(f"Position {position} is in no region.")
        return self._cells[int(found.min())]

    def find_intersecting_cells(self, geometry: Geometry) -> list[PolygonCell]:
        """Return the cells that a geometry touches or overlaps, in order."""
        found = self._tree.query(geometry, predicate="intersects")
        return [self._cells[i] for i in np.sort(found).tolist()]

    def select_random_point(self, cell: PolygonCell) -> np.ndarray:
        """Return a uniformly random point in a cell.

        Without the parts of an overlap that belong to another cell.
        """
        x_min, y_min, x_max, y_max = cell.geometry.bounds
        while True:
            x = self.random.uniform(x_min, x_max)
            y = self.random.uniform(y_min, y_max)
            point = np.array((x, y))
            if (
                shapely.intersects_xy(cell.geometry, x, y)
                and self.find_nearest_cell(point) is cell
            ):
                return point

    def add_cell(self, cell: PolygonCell) -> None:
        """Not supported: the regions are fixed."""
        raise SpaceException("The regions of a PolygonSpace can't change.")

    def remove_cell(self, cell: PolygonCell) -> None:
        """Not supported: the regions are fixed."""
        raise SpaceException("The regions of a PolygonSpace can't change.")


class Raster:
    """Values on a regular grid that are looked up by position.

    A raster has no cells and no agents, so it can have many millions of values. To
    let agents live in the cells, use ``to_grid``.

    ``raster["elevation"]`` is a NumPy array indexed ``[x, y]`` from the lower left,
    like the property layers of a grid. Change it in place.

    Attributes:
        layers (dict[str, np.ndarray]): the arrays by name
        origin (np.ndarray): the position of the lower left corner
        cell_size (np.ndarray): the width and height of a cell
        crs: the coordinate reference system
    """

    def __init__(
        self,
        layers: Mapping[str, np.ndarray],
        *,
        origin: ArrayLike = (0, 0),
        cell_size: ArrayLike = (1, 1),
        crs: Any = None,
    ) -> None:
        """Create a raster from arrays indexed ``[x, y]`` from the lower left."""
        self.layers = dict(layers)
        shapes = {array.shape for array in self.layers.values()}
        if len(shapes) != 1 or len(shape := shapes.pop()) != 2:
            raise ValueError("A raster needs 2D arrays, all of the same shape.")
        self.shape: tuple[int, int] = shape
        self.origin = np.array(origin, dtype=float)
        self.cell_size = np.array(cell_size, dtype=float)
        self.crs = crs

    @classmethod
    def from_dataset(
        cls, dataset, *names: str, fill: float | None = None, crs: Any = None
    ) -> Raster:
        """Read all bands of an open rasterio dataset.

        Args:
            dataset: the result of ``rasterio.open``. Reproject or resample it
                there, for example with a ``WarpedVRT``.
            *names: a name for each band
            fill: the value to use where the file has none. By default that is NaN
                for floats. Integers have no NaN, so they need a ``fill``.
            crs: the coordinate reference system, for a file that doesn't have one

        Raises:
            ValueError: if the number of names isn't the number of bands, if the
                raster is rotated, if ``crs`` contradicts the file, or if a band of
                integers has missing values and there is no ``fill``
        """
        if len(names) != dataset.count:
            raise ValueError(f"Got {len(names)} names for {dataset.count} bands.")
        if crs is not None and dataset.crs is not None and dataset.crs != crs:
            raise ValueError(
                f"The file is in {dataset.crs}, not in {crs}. crs only names the CRS "
                "of a file that has none, it doesn't reproject."
            )
        t = dataset.transform
        if t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError(
                "The raster is rotated or flipped. Warp it north-up first."
            )
        layers = {}
        for band, name in enumerate(names, start=1):
            values = dataset.read(band, masked=True)
            if np.ma.is_masked(values):
                if fill is None and not np.issubdtype(values.dtype, np.floating):
                    raise ValueError(
                        f"Band {name!r} has missing values, and integers have no NaN. "
                        "Choose a value for them with fill, one that no band uses."
                    )
                values = values.filled(np.nan if fill is None else fill)
            # From rows, top to bottom, to [x, y] from the lower left
            layers[name] = np.array(np.asarray(values)[::-1].T)
        return cls(
            layers,
            origin=(t.c, t.f + t.e * dataset.height),
            cell_size=(t.a, -t.e),
            crs=dataset.crs if crs is None else crs,
        )

    def __getitem__(self, name: str) -> np.ndarray:
        """Return the array of a layer."""
        return self.layers[name]

    @property
    def bounds(self) -> np.ndarray:
        """The lower and upper bound along x and y, as ContinuousSpace takes them."""
        upper = self.origin + self.cell_size * self.shape
        return np.stack([self.origin, upper], axis=1)

    def sample(self, name: str, points: ArrayLike):
        """Return the value of a layer at a point, or at each row of an array.

        Raises:
            ValueError: if a point is outside the raster
        """
        points = np.asarray(points, dtype=float)
        # The same tolerance as Grid.find_nearest_cell, so both give the same cell
        index = (points - self.origin) / self.cell_size + 1e-9
        upper = self.bounds[:, 1] + 1e-9 * self.cell_size
        if not ((index >= 0) & (points <= upper)).all():
            raise ValueError("A point is outside the raster.")
        # The upper edge belongs to the last cell, as in a grid
        index = np.minimum(index.astype(np.intp), np.subtract(self.shape, 1))
        return self.layers[name][index[..., 0], index[..., 1]]

    def to_grid(self, grid_klass: type[Grid] = OrthogonalMooreGrid, **kwargs) -> Grid:
        """Return a grid with a cell for each value, for agents to live in.

        The layers are copied to property layers of the grid.
        """
        grid = grid_klass(
            self.shape,
            cell_size=self.cell_size,
            origin=self.origin,
            crs=self.crs,
            **kwargs,
        )
        for name, array in self.layers.items():
            grid.add_property_layer(name, array)
        return grid
