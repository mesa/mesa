"""Geographic data in Mesa's own spaces: regions, rasters and roads.

Needs ``pip install mesa[geo]``. There is no geographic agent class. An agent says
where it is with locations, as in any other model::

    class Person(Agent):
        position = ContinuousLocation("city")
        district = CellLocation("districts", follows=position, outside="leave")

    class City(Model):
        def __init__(self, gdf):
            super().__init__()
            self.districts = RegionSpace.from_geodataframe(gdf, random=self.random)
            self.city = ContinuousSpace(
                self.districts.dimensions, crs=gdf.crs, random=self.random
            )

Which one to use:

- ``RegionSpace``: polygons that agents are in, such as districts.
- ``Raster``: values that agents look up at a point, such as elevation. Use
  ``Raster.to_grid`` if agents live in its cells.
- ``road_graph``: a graph of roads, to make a ``Network`` with and to find routes in.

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
    import networkx as nx
    from shapely import Geometry


__all__ = ["Raster", "RegionCell", "RegionSpace", "road_graph"]


class RegionCell(Cell):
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


class RegionSpace(DiscreteSpace[RegionCell]):
    """A discrete space whose cells are polygons, such as districts.

    Regions can leave gaps. Neighbors are regions whose outlines meet, also in a
    single point. A cell's ``position`` is a point that is certain to be inside it.

    The regions are fixed. If something spreads, such as a flood, let the regions stay
    the same and change a property layer. If the shapes themselves have to change,
    make a new space and assign the position of every agent again.

    Attributes:
        geometries (np.ndarray): the polygons, in the order of the cells
        dimensions (np.ndarray): the lower and upper bound along x and y
        crs: the coordinate reference system of the polygons
    """

    _cell_base = RegionCell
    _mesa_kind = "region"

    def __init__(
        self,
        geometries: Iterable[Geometry],
        *,
        crs: Any = None,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[RegionCell] = RegionCell,
    ) -> None:
        """Create a space with a cell for each polygon.

        Args:
            geometries: shapely Polygons or MultiPolygons
            crs: the coordinate reference system, which is only compared
            capacity: the maximum number of agents in a cell, or None for no limit
            random: random number generator
            cell_klass: the class for the cells, RegionCell or a subclass of it

        Raises:
            ValueError: if there are no geometries, or if one is empty, invalid or
                not a polygon
        """
        super().__init__(capacity=capacity, random=random, cell_klass=cell_klass)
        self.crs = crs
        self._index = None
        self.geometries = np.array(list(geometries), dtype=object)
        if not len(self.geometries):
            raise ValueError("A RegionSpace needs at least one polygon.")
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
        self.dimensions = np.array([bounds[[0, 2]], bounds[[1, 3]]])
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
        self.dimensions.flags.writeable = False

    @classmethod
    def from_geodataframe(
        cls, gdf: gpd.GeoDataFrame, columns: Iterable[str] = (), **kwargs
    ) -> RegionSpace:
        """Create a space with a cell for each row.

        Args:
            gdf: a GeoDataFrame, already in the CRS of the model
            columns: columns to add as property layers, so that a column ``income``
                is ``cell.income`` and ``space.income``. The values are copied.
            **kwargs: arguments of RegionSpace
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
        a, b = a[a != b], b[a != b]
        # A region inside another one, away from its border, is not a neighbor
        outlines = shapely.boundary(self.geometries)
        meet = shapely.intersects(outlines[a], outlines[b])
        # Sorted, because the order of neighbors affects seeded runs
        for i, j in sorted(zip(a[meet].tolist(), b[meet].tolist(), strict=True)):
            self._cells[i].connect(self._cells[j])

    def find_nearest_cell(self, position: ArrayLike) -> RegionCell:
        """Return the cell that contains a point.

        A point on a shared border, or in regions that overlap, belongs to the first
        of them.

        Raises:
            ValueError: if the point is in no region
        """
        found = self._tree.query(shapely.Point(position), predicate="intersects")
        if not len(found):
            # As a list, because formatting an array takes longer than the lookup
            position = np.asarray(position).tolist()
            raise ValueError(f"Position {position} is in no region.")
        return self._cells[int(found.min())]

    def find_intersecting_cells(self, geometry: Geometry) -> list[RegionCell]:
        """Return the cells that a geometry touches or overlaps, in order."""
        found = self._tree.query(geometry, predicate="intersects")
        return [self._cells[i] for i in np.sort(found).tolist()]

    def random_point(self, cell: RegionCell) -> np.ndarray:
        """Return a uniformly random point in a cell."""
        x_min, y_min, x_max, y_max = cell.geometry.bounds
        while True:
            x = self.random.uniform(x_min, x_max)
            y = self.random.uniform(y_min, y_max)
            if shapely.intersects_xy(cell.geometry, x, y):
                return np.array((x, y))

    def add_cell(self, cell: RegionCell) -> None:
        """Not supported: the regions are fixed."""
        raise SpaceException("The regions of a RegionSpace can't change.")

    def remove_cell(self, cell: RegionCell) -> None:
        """Not supported: the regions are fixed."""
        raise SpaceException("The regions of a RegionSpace can't change.")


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
    def from_dataset(cls, dataset, *names: str, crs: Any = None) -> Raster:
        """Read all bands of an open rasterio dataset.

        Args:
            dataset: the result of ``rasterio.open``. Reproject or resample it
                there, for example with a ``WarpedVRT``.
            *names: a name for each band
            crs: the coordinate reference system, for a file that doesn't have one

        Notes:
            Missing values become NaN in bands of floats. Bands of integers keep
            the value that the file uses for them.

        Raises:
            ValueError: if the number of names isn't the number of bands, if the
                raster is rotated, or if ``crs`` contradicts the file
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
            if np.issubdtype(values.dtype, np.floating):
                values = values.filled(np.nan)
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
    def dimensions(self) -> np.ndarray:
        """The lower and upper bound along x and y, as ContinuousSpace takes them."""
        upper = self.origin + self.cell_size * self.shape
        return np.stack([self.origin, upper], axis=1)

    def sample(self, name: str, points: ArrayLike):
        """Return the value of a layer at a point, or at each row of an array.

        Raises:
            ValueError: if a point is outside the raster
        """
        index = (np.asarray(points, dtype=float) - self.origin) / self.cell_size
        # The upper edge belongs to the last cell, as in a grid
        inside = (index >= 0) & (index <= np.add(self.shape, 1e-9))
        if not inside.all():
            raise ValueError("A point is outside the raster.")
        index = np.minimum(index.astype(np.intp), np.subtract(self.shape, 1))
        return self.layers[name][index[..., 0], index[..., 1]]

    def to_grid(self, grid_klass: type[Grid] = OrthogonalMooreGrid, **kwargs) -> Grid:
        """Return a grid with a cell for each value, for agents to live in.

        The layers are copied to property layers of the grid.
        """
        grid = grid_klass(
            self.shape, cell_size=self.cell_size, origin=self.origin, **kwargs
        )
        grid.crs = self.crs
        for name, array in self.layers.items():
            grid.add_property_layer(name, array)
        return grid


def road_graph(lines: Iterable[Geometry]) -> nx.Graph:
    """Return a graph of roads, with a node where they meet, cross or end.

    A node is the ``(x, y)`` of that point, so the nodes are their own layout::

        graph = road_graph(gdf.geometry)
        self.roads = Network(graph, layout={n: n for n in graph}, random=self.random)

    An edge has its shape as ``line``, a LineString in either direction, and its
    ``length``. Use that to find routes, as in
    ``nx.shortest_path(graph, a, b, weight="length")``.

    Args:
        lines: shapely LineStrings or MultiLineStrings

    Notes:
        Lines that cross are connected, also where one is a bridge over the other.
        Roads only connect where they really meet, so a small gap in the data
        separates them. The graph is the largest part that is connected, and has the
        shortest of several roads between the same two nodes. Loops are left out.

    Raises:
        ValueError: if there are no roads
    """
    import networkx as nx  # noqa: PLC0415

    graph = nx.Graph()
    noded = shapely.node(shapely.union_all(np.array(list(lines), dtype=object)))
    for line in shapely.get_parts(noded):
        start, end = line.coords[0], line.coords[-1]
        old = graph.get_edge_data(start, end)
        if start != end and (old is None or line.length < old["length"]):
            graph.add_edge(start, end, line=line, length=line.length)
    if not graph:
        raise ValueError("There are no roads: a graph needs at least one line.")
    return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()
