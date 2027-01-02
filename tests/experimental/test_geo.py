"""Tests for geographic data in Mesa's spaces."""

import copy
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
gpd = pytest.importorskip("geopandas")

from shapely import LineString, Point, box  # noqa: E402

from mesa import Agent, Model  # noqa: E402
from mesa.exceptions import SpaceException  # noqa: E402
from mesa.experimental.continuous_space import ContinuousSpace  # noqa: E402
from mesa.experimental.geo import PolygonSpace, Raster  # noqa: E402
from mesa.experimental.locations import CellLocation, ContinuousLocation  # noqa: E402

RD = "EPSG:28992"
# Two that share a border, and one apart from them
POLYGONS = [box(0, 0, 40, 100), box(40, 0, 100, 50), box(60, 60, 90, 90)]


class City(Model):
    """A model with points and regions in one area."""

    def __init__(self, crs=RD, bounds=((0, 100), (0, 100)), torus=False):
        """Create the spaces, with the CRS and bounds of the points."""
        super().__init__(rng=1)
        self.city = ContinuousSpace(bounds, torus=torus, crs=crs, random=self.random)
        gdf = gpd.GeoDataFrame({"people": [1.0, 2.0, 3.0]}, geometry=POLYGONS, crs=RD)
        self.districts = PolygonSpace.from_geodataframe(
            gdf, ["people"], random=self.random
        )


class Person(Agent):
    """An agent that can walk out of all districts."""

    position = ContinuousLocation("city")
    district = CellLocation("districts", follows=position, outside="leave")


def test_follower_leaves_and_returns():
    """An agent in a gap has no district, and gets one again when it returns."""
    model = City()
    a, b, c = model.districts
    person = Person(model)
    person.position = (10, 10)
    assert person.district is a
    assert person in a.agents
    person.position = (50, 95)
    assert person.district is None
    assert not a.agents
    person.position = (70, 70)
    assert person.district is c
    person.district = b
    assert b.geometry.contains(Point(person.position))
    person.remove()
    assert not b.agents


def test_crs_must_match():
    """Spaces in another CRS can't be combined, however the CRS is written."""
    with pytest.raises(ValueError, match="different coordinate reference system"):
        Person(City(crs="EPSG:4326")).position = (10, 10)
    Person(City(crs=None)).position = (10, 10)


def test_spaces_must_overlap():
    """Without any overlap, all agents would be outside without an error."""
    with pytest.raises(ValueError, match="don't overlap"):
        Person(City(bounds=((1000, 1100), (0, 100)))).position = (1010, 10)


def test_torus():
    """A torus wraps a point before its region is looked up."""
    person = Person(City(torus=True))
    person.position = (110, 10)
    assert person.position.tolist() == [10, 10]
    assert person.district is person.model.districts[0]


def test_random_moves_match_brute_force():
    """Regions and their agents stay right over many moves."""
    model, rng = City(), random.Random(3)
    people = [Person(model) for _ in range(20)]
    for _ in range(2000):
        person = rng.choice(people)
        person.position = (rng.uniform(0, 100), rng.uniform(0, 100))
        point = Point(person.position)
        expected = [c for c in model.districts if c.geometry.intersects(point)]
        assert person.district is (expected[0] if expected else None)
    for cell in model.districts:
        assert set(cell.agents) == {p for p in people if p.district is cell}


def test_region_neighbors():
    """Regions that touch are neighbors, also in one point or with a small overlap."""
    ring = box(0, 0, 10, 10) - box(3, 3, 6, 6)
    regions = [
        ring,
        box(3, 3, 6, 6),  # an enclave
        box(10, 10, 20, 20),  # touches the ring in a corner
        box(19.9, 10, 30, 20),  # overlaps the one before by 1%
    ]
    a, b, c, d = PolygonSpace(regions, random=random.Random(1))
    assert list(a.neighborhood) == [b, c]
    assert list(b.neighborhood) == [a]
    assert list(c.neighborhood) == [a, d]


@pytest.mark.parametrize(
    "extra",
    [box(0, 0, 100, 100), box(10, 10, 20, 20), box(30, 0, 50, 50)],
    ids=["around", "inside", "partly"],
)
def test_regions_cannot_overlap(extra):
    """An agent would only be in the first of the regions, without an error."""
    with pytest.raises(ValueError, match=r"overlap, such as rows \[\(0, 3\)"):
        PolygonSpace([*POLYGONS, extra], random=random.Random(1))


def test_region_layers_and_export():
    """Columns are layers that cells write to, and that go back to a GeoDataFrame."""
    districts = City().districts
    districts[0].people += 5
    assert districts.people.tolist() == [6, 2, 3]
    gdf = districts.to_geodataframe()
    assert gdf.people.tolist() == [6, 2, 3]
    assert gdf.crs == RD
    assert gdf.geometry.tolist() == POLYGONS


def test_export_keeps_index():
    """A result can be put back into data that rows were removed from."""
    data = gpd.GeoDataFrame({"income": [1, 2, 3]}, geometry=POLYGONS, crs=RD).iloc[1:]
    space = PolygonSpace.from_geodataframe(data, ["income"], random=random.Random(1))
    space.income *= 10
    data["result"] = space.to_geodataframe()["income"]
    assert data["result"].tolist() == [20, 30]


def test_region_queries():
    """Cells are found by geometry."""
    districts = City().districts
    assert districts.find_intersecting_cells(LineString([(0, 70), (70, 70)])) == [
        districts[0],
        districts[2],
    ]


def test_random_point_in_overlap():
    """A random point is in its own cell, also if another cell overlaps it."""
    space = PolygonSpace(
        [box(0, 0, 100, 1), box(96, 0, 196, 1)], random=random.Random(1)
    )
    for cell in space:
        for _ in range(200):
            assert space.find_nearest_cell(space.select_random_point(cell)) is cell


@pytest.mark.parametrize(
    ("geometries", "message"),
    [
        ([], "at least one"),
        ([Point(0, 0)], "must be polygons"),
        ([shapely.Polygon()], "must be polygons"),
        ([None], "must be polygons"),
        ([shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])], "invalid polygons"),
    ],
)
def test_region_bad_geometries(geometries, message):
    """Geometries that would give wrong results later are refused."""
    with pytest.raises(ValueError, match=message):
        PolygonSpace(geometries, random=random.Random(1))


@pytest.mark.parametrize("copied", [False, True])
def test_regions_are_fixed(copied):
    """Cells can't be added, removed or get another shape, also in a copy."""
    districts = City().districts
    if copied:
        districts = copy.deepcopy(districts)
    with pytest.raises(AttributeError):
        districts[0].geometry = POLYGONS[1]
    with pytest.raises(ValueError, match="read-only"):
        districts.geometries[0] = POLYGONS[1]
    with pytest.raises(ValueError, match="read-only"):
        districts.bounds[0] = 0
    with pytest.raises(SpaceException):
        districts.add_cell(districts[0])
    with pytest.raises(SpaceException):
        districts.remove_cell(districts[0])


@pytest.mark.parametrize(
    "duplicate",
    [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],  # noqa: S301
)
def test_copy(duplicate):
    """A copied model has regions and agents of its own."""
    model = City()
    Person(model).position = (10, 10)
    other = duplicate(model)
    person = next(iter(other.agents_by_type[Person]))
    person.position = (70, 70)
    assert person.district is other.districts[2]
    other.districts[2].people = 9
    assert not model.districts[2].agents
    assert model.districts[2].people == 3


@pytest.fixture
def dataset(request):
    """An open rasterio dataset of 3 by 4 with a missing value in the last cell."""
    dtype = getattr(request, "param", "float32")
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415

    values = np.arange(12, dtype=dtype).reshape(3, 4)
    values[2, 3] = -9999
    with MemoryFile() as file:
        with file.open(
            driver="GTiff",
            height=3,
            width=4,
            count=1,
            dtype=dtype,
            crs=RD,
            nodata=-9999,
            transform=from_origin(100, 250, 10, 20),
        ) as writer:
            writer.write(values, 1)
        with file.open() as reader:
            yield reader


def test_raster_matches_rasterio(dataset):
    """A raster and its grid have the values and positions that rasterio gives."""
    raster = Raster.from_dataset(dataset, "elevation")
    rng = np.random.default_rng(0)
    points = rng.uniform(*raster.bounds.T, (500, 2))
    expected = np.array([v[0] for v in dataset.sample(points)])
    expected[expected == -9999] = np.nan
    np.testing.assert_array_equal(raster.sample("elevation", points), expected)

    grid = raster.to_grid(random=random.Random(1))
    for point, value in zip(points, expected, strict=True):
        np.testing.assert_equal(grid.find_nearest_cell(point).elevation, value)
    for cell in grid:
        x, y = cell.coordinate
        np.testing.assert_allclose(cell.position, dataset.xy(2 - y, x))
    grid[0, 0].elevation = 99
    assert raster["elevation"][0, 0] != 99  # the grid has its own copy


@pytest.mark.parametrize("dataset", ["int16"], indirect=True)
def test_raster_missing_integers(dataset):
    """A missing integer needs a value, so that its code isn't used as a real one."""
    with pytest.raises(ValueError, match="'elevation' has missing values"):
        Raster.from_dataset(dataset, "elevation")
    raster = Raster.from_dataset(dataset, "elevation", fill=0)
    assert raster["elevation"][3, 0] == 0
    assert raster["elevation"].dtype == np.int16


def test_raster_edges(dataset):
    """The upper edge belongs to the last cell, and other points outside raise."""
    raster = Raster.from_dataset(dataset, "elevation")
    assert raster.sample("elevation", (140, 250)) == 3
    for point in ((99.9, 200), (140.1, 200), (np.nan, 200)):
        with pytest.raises(ValueError, match="outside the raster"):
            raster.sample("elevation", point)


def test_raster_borders_match_grid():
    """Points on a border, or a rounding error past an edge, get the grid's cell."""
    values = np.arange(400).reshape(20, 20)
    raster = Raster({"v": values}, origin=(77.1, 28.4), cell_size=(1 / 3600, 0.2))
    grid = raster.to_grid(random=random.Random(1))
    points = raster.origin + np.arange(21)[:, None] * raster.cell_size
    points = np.vstack([points, points[0] - 1e-14, points[-1] + 1e-14])
    expected = [grid.find_nearest_cell(point).v for point in points]
    np.testing.assert_array_equal(raster.sample("v", points), expected)


def test_raster_arguments(dataset):
    """Wrong names, a contradicting CRS, a flipped file and wrong arrays raise."""
    with pytest.raises(ValueError, match="2 names for 1 bands"):
        Raster.from_dataset(dataset, "a", "b")
    with pytest.raises(ValueError, match="doesn't reproject"):
        Raster.from_dataset(dataset, "a", crs="EPSG:4326")
    south_up = SimpleNamespace(a=1, b=0, d=0, e=1)
    with pytest.raises(ValueError, match="rotated or flipped"):
        Raster.from_dataset(SimpleNamespace(count=1, crs=None, transform=south_up), "a")
    with pytest.raises(ValueError, match="same shape"):
        Raster({"a": np.zeros((2, 2)), "b": np.zeros((3, 2))})


def test_raster_grid_follows_point(dataset):
    """The CRS of rasterio, pyproj and text can be compared with each other."""

    class Drop(Agent):
        position = ContinuousLocation("area")
        cell = CellLocation("grid", follows=position)

    raster = Raster.from_dataset(dataset, "elevation")
    for crs in (RD, gpd.GeoSeries(crs=RD).crs, raster.crs):
        model = Model(rng=1)
        model.grid = raster.to_grid(random=model.random)
        model.area = ContinuousSpace(raster.bounds, crs=crs, random=model.random)
        drop = Drop(model)
        drop.position = (125, 240)
        assert drop.cell.coordinate == (2, 2)
    model.area = ContinuousSpace(raster.bounds, crs="EPSG:4326", random=model.random)
    with pytest.raises(ValueError, match="different coordinate"):
        Drop(model).position = (125, 240)
