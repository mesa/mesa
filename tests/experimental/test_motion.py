"""Tests for mesa.experimental.motion."""

import copy
import math
import pickle

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import CellLocation, ContinuousLocation
from mesa.experimental.motion import Motion


class Flyer(Agent):
    """An agent that only has a point."""

    position = ContinuousLocation("air")
    flight = Motion(position)


class Bird(Agent):
    """A bird above a grid."""

    position = ContinuousLocation("air")
    cell = CellLocation("ground", follows=position)
    flight = Motion(position)


def make(position, heading=0, torus=False, capacity=None, cls=Bird):
    """Create an agent in a space of 10 by 10."""
    model = Model(rng=42)
    model.air = ContinuousSpace([[0, 10], [0, 10]], torus=torus, random=model.random)
    model.water = ContinuousSpace([[0, 10], [0, 10]], random=model.random)
    model.ground = OrthogonalMooreGrid(
        (10, 10), torus=torus, capacity=capacity, random=model.random
    )
    bird = cls(model)
    bird.position = position
    bird.flight.heading = heading
    return bird


def test_forward_and_turn():
    """An agent moves along its heading, and its cell follows."""
    bird = make((2, 2))
    bird.flight.forward(3)
    np.testing.assert_allclose(bird.position, (5, 2))
    bird.flight.turn(math.pi / 2)
    bird.flight.forward(3)
    np.testing.assert_allclose(bird.position, (5, 5))
    assert bird.cell.coordinate == (5, 5)
    bird.flight.forward(-1)
    np.testing.assert_allclose(bird.position, (5, 4))


def test_forward_wraps_on_a_torus():
    """On a torus, an agent comes back on the other side."""
    bird = make((9, 5), torus=True)
    bird.flight.forward(3)
    np.testing.assert_allclose(bird.position, (2, 5))


def test_heading_stays_in_one_range():
    """The same direction is always the same number."""
    bird = make((5, 5), heading=math.radians(350))
    assert bird.flight.heading == pytest.approx(math.radians(-10))
    for _ in range(100):
        bird.flight.turn(1)
    assert -math.pi <= bird.flight.heading <= math.pi


@pytest.mark.parametrize(
    ("start", "to", "at_most", "expected"),
    [
        (350, 10, math.inf, 10),
        (350, 10, 5, -5),  # the short way, across 0
        (10, 350, 5, 5),
        (10, 12, 5, 12),
        (10, 90, 0, 10),
    ],
)
def test_turn_to(start, to, at_most, expected):
    """An agent turns to a heading the short way around, at most so far."""
    bird = make((5, 5), heading=math.radians(start))
    bird.flight.turn_to(math.radians(to), at_most=math.radians(at_most))
    assert math.degrees(bird.flight.heading) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("torus", "at_most", "expected"),
    [(False, 180, 90), (True, 180, -90), (True, 30, -30)],
)
def test_face(torus, at_most, expected):
    """Facing uses the shortest way, and does nothing at the point itself."""
    bird = make((5, 1), torus=torus)
    bird.flight.face((5, 1))
    assert bird.flight.heading == 0
    bird.flight.face((5, 9), at_most=math.radians(at_most))
    assert math.degrees(bird.flight.heading) == pytest.approx(expected)


def test_face_a_point_outside_the_space():
    """An agent can face a point that it can't go to."""
    bird = make((5, 5))
    bird.flight.face((5, 20))
    assert math.degrees(bird.flight.heading) == pytest.approx(90)
    with pytest.raises(ValueError, match="outside the bounds"):
        bird.flight.go_towards((5, -20), 1)
    assert math.degrees(bird.flight.heading) == pytest.approx(90)


def test_forward_along_a_border():
    """Rounding doesn't put an agent outside the space."""
    bird = make((10, 10))
    bird.flight.face((0, 10))
    bird.flight.forward(10)  # sin(pi) is just above 0
    assert np.array_equal(bird.position, (0, 10))


def test_go_towards():
    """An agent faces its target, and stops there."""
    bird = make((5, 1), torus=True)
    bird.flight.go_towards((5, 8), 2)  # across the edge
    np.testing.assert_allclose(bird.position, (5, 9))
    assert math.degrees(bird.flight.heading) == pytest.approx(-90)
    for _ in range(2):  # arrives, and stays
        bird.flight.go_towards((5, 8), 2)
        assert np.array_equal(bird.position, (5, 8))
        assert math.degrees(bird.flight.heading) == pytest.approx(-90)


def test_refused_moves_change_nothing():
    """A move out of the space or into a full cell leaves everything as it was."""
    bird = make((9.5, 5), capacity=1)
    with pytest.raises(ValueError, match="outside the bounds"):
        bird.flight.forward(1)
    other = Bird(bird.model)
    other.position = (9.5, 7)
    with pytest.raises(Exception, match="full"):
        bird.flight.go_towards(other.position, 5)
    assert np.array_equal(bird.position, (9.5, 5))
    assert bird.cell.coordinate == (9, 5)
    assert bird.flight.heading == 0


def test_heading_has_to_be_set():
    """Without a heading, an agent can go to a point, but not forward."""
    model = make((5, 5)).model
    flyer = Flyer(model)
    flyer.position = (1, 1)
    with pytest.raises(ValueError, match="no heading yet"):
        flyer.flight.forward(1)
    flyer.flight.go_towards((1, 5), 1)
    assert flyer.flight.heading == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_invalid_values(value):
    """Invalid angles and limits raise, and don't change the heading."""
    flight = make((5, 5), heading=1).flight
    with pytest.raises(ValueError, match="finite"):
        flight.heading = value
    for turn in (flight.turn, flight.turn_to):
        with pytest.raises(ValueError, match="finite"):
            turn(value, at_most=0.1)
    for limit in (-1, math.nan):
        with pytest.raises(ValueError, match="at_most"):
            flight.turn(1, at_most=limit)
    assert flight.heading == 1


def test_agent_has_to_be_in_a_2d_space():
    """An agent that is in no space, or not in a 2D one, can't move."""
    bird = make((5, 5))
    bird.remove()
    with pytest.raises(ValueError, match="position is None"):
        bird.flight.forward(1)

    model = Model(rng=42)
    model.air = ContinuousSpace([[0, 10]] * 3, random=model.random)
    flyer = Flyer(model)
    flyer.position = (1, 2, 3)
    with pytest.raises(ValueError, match="2D"):
        flyer.flight.go_towards((1, 2, 4), 1)


def test_declaration():
    """A motion moves a continuous location, also of a base class."""
    with pytest.raises(TypeError, match="ContinuousLocation"):
        Motion(Bird.cell)
    assert isinstance(Bird.flight, Motion)
    with pytest.raises(AttributeError, match="heading"):
        make((5, 5)).flight = 1

    class Swimmer(Flyer):
        swim = Motion(Flyer.position)

    class Fish(Flyer):
        position = ContinuousLocation("water")

    swimmer = make((1, 1), cls=Swimmer)
    swimmer.swim.heading = 0
    swimmer.swim.forward(1)
    np.testing.assert_allclose(swimmer.position, (2, 1))

    fish = make((1, 1), cls=Fish)  # replaces the location that flight moves
    fish.flight.forward(1)
    np.testing.assert_allclose(fish.model.water.agent_positions, [(2, 1)])


@pytest.mark.parametrize(
    "duplicate",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],  # noqa: S301
)
def test_copies(duplicate):
    """A copy of a model has its own headings and positions."""
    bird = make((5, 5), heading=1)
    (twin,) = duplicate(bird.model).agents
    assert twin.flight.heading == 1
    twin.flight.turn(1)
    twin.flight.forward(1)
    assert bird.flight.heading == 1
    assert np.array_equal(bird.position, (5, 5))
