"""Tests for geographic data in Mesa's spaces."""

import copy
import pickle
import random

import pytest

shapely = pytest.importorskip("shapely")
gpd = pytest.importorskip("geopandas")

from shapely import LineString, Point, box  # noqa: E402

from mesa import Agent, Model  # noqa: E402
from mesa.exceptions import SpaceException  # noqa: E402
from mesa.experimental.continuous_space import ContinuousSpace  # noqa: E402
from mesa.experimental.geo import PolygonSpace  # noqa: E402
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
