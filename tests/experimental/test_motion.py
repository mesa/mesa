"""Tests for Motion: agents that keep moving between events."""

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
from mesa.time import Schedule


class World(Model):
    """A 10 by 10 space, with a grid of the same size below it."""

    def __init__(self, torus=True, capacity=None, rng=1):
        """Create the spaces."""
        super().__init__(rng=rng)
        self.air = ContinuousSpace(
            [[0, 10], [0, 10]], torus=torus, random=self.random, n_agents=2
        )
        self.ground = OrthogonalMooreGrid(
            (10, 10), torus=torus, capacity=capacity, random=self.random
        )


class Bird(Agent):
    """An agent with only a point."""

    position = ContinuousLocation("air")
    flight = Motion(position)

    def __init__(self, model, position=(5, 5), velocity=None):
        """Place it, and set it off."""
        super().__init__(model)
        self.log = []
        self.position = position
        if velocity is not None:
            self.flight.velocity = velocity

    def note(self):
        """Record the time and place."""
        self.log.append((self.model.time, *self.position.tolist()))

    def bounce(self):
        """Turn around on the axis that is blocked."""
        self.note()
        p, v = self.position, self.flight.velocity
        self.flight.velocity = np.where((p <= 0) & (v < 0) | (p >= 10) & (v > 0), -v, v)


class Walker(Bird):
    """An agent with a cell that follows its point."""

    position = ContinuousLocation("air")
    flight = Motion(position)
    cell = CellLocation("ground", follows=position)


def test_moves_until_the_velocity_changes():
    """The position follows from the time, and wraps on a torus."""
    model = World()
    bird = Bird(model, velocity=(1, 0.5))
    model.run_for(2.5)
    assert bird.position.tolist() == [7.5, 6.25]
    assert bird.flight.position_at(4).tolist() == [9, 7]
    model.run_for(3.5)
    assert bird.position.tolist() == [1, 8]
    bird.flight.velocity = (0, 0)
    model.run_for(3)
    assert bird.position.tolist() == [1, 8]
    with pytest.raises(ValueError, match="isn't known"):
        bird.flight.position_at(1)


def test_looking_does_not_change_the_run():
    """Reading one or all positions in between gives bitwise the same positions."""

    def run(look):
        model = World(rng=3)
        birds = [
            Bird(model, model.rng.random(2) * 10, model.rng.normal(size=2))
            for _ in range(20)
        ]

        def turn():
            bird = model.random.choice(birds)
            bird.flight.velocity = model.rng.normal(size=2)

        def read():
            birds[0].position  # noqa: B018
            model.air.agent_positions  # noqa: B018

        model.schedule_recurring(turn, Schedule(interval=0.37))
        if look:
            model.schedule_recurring(read, Schedule(interval=0.0713))
        model.run_for(50)
        one_by_one = np.array([b.position for b in birds])
        np.testing.assert_array_equal(one_by_one, model.air.agent_positions)
        return one_by_one

    np.testing.assert_array_equal(run(False), run(True))


def test_standing_on_the_upper_edge_of_a_torus():
    """An agent that doesn't move stays exactly where it was put."""
    model = World()
    still = Bird(model, (10, 10))
    Bird(model, (10, 5), (1, 0))
    model.run_for(1)
    assert still.position.tolist() == [10, 10]
    assert model.air.agent_positions.tolist() == [[10, 10], [1, 5]]


def test_agents_come_and_go_while_others_move():
    """Rows are swapped and the arrays grow, without mixing up agents."""
    model = World()
    birds = [Bird(model, (i, 0), (0, i / 10)) for i in range(9)]
    model.run_for(1)
    birds.pop(0).remove()
    model.run_for(1)
    birds.append(Bird(model, (9, 9)))
    model.run_for(1)
    expected = [[i, 3 * i / 10] for i in range(1, 9)] + [[9, 9]]
    np.testing.assert_allclose([b.position for b in birds], expected)
    with pytest.raises(ValueError, match="read-only"):
        model.air.agent_positions[0] = 1


def test_go_to_arrives_exactly():
    """It takes the shortest way on a torus, and stops at the target."""
    model = World()
    bird = Bird(model, (9, 9))
    bird.flight.go_to((2, 3), speed=2, then=bird.note)
    model.run_for(10)
    assert bird.log == [(2.5, 2, 3)]
    bird.flight.go_to((2, 3), speed=2, then=bird.note)
    model.run_for(1)
    assert bird.log[1:] == [(10, 2, 3)]


def test_go_to_after_a_jump_or_a_new_velocity():
    """A jump keeps the target, a new velocity calls it off."""
    model = World()
    bird = Bird(model, (0, 0))
    bird.flight.go_to((4, 0), speed=1, then=bird.note)
    model.run_for(1)
    bird.position = (3, 0)
    model.run_for(3)
    assert bird.log == [(2, 4, 0)]
    bird.flight.go_to((0, 0), speed=1, then=bird.note)
    bird.flight.velocity = (0, 1)
    model.run_for(9)
    assert len(bird.log) == 1


@pytest.mark.parametrize("cls", [Bird, Walker])
def test_edge(cls):
    """Reaching the edge raises, unless the agent decides what to do."""
    model = World(torus=False)
    cls(model, velocity=(2, 0))
    with pytest.raises(ValueError, match="edge of the space"):
        model.run_for(10)
    assert model.time == 2.5

    model = World(torus=False)
    bird = cls(model, (5, 5), (2, -1))
    bird.flight.when_blocked(bird.bounce)
    model.run_for(30)
    # A path that bounces is a straight one, folded back
    fold = [10 - abs((5 + v * 30) % 20 - 10) for v in (2, -1)]
    np.testing.assert_allclose(bird.position, fold)
    assert [t for t, *_ in bird.log][:3] == [2.5, 5, 7.5]


def test_full_cell_blocks():
    """An agent stays out of a full cell, and can go another way."""
    model = World(capacity=1)
    Walker(model, (7.5, 5.5))
    walker = Walker(model, (5.5, 5.5), (1, 0))
    with pytest.raises(Exception, match=r"full|Full"):
        model.run_for(5)
    assert walker.position.tolist() == [7, 5.5]
    assert walker.cell.coordinate == (6, 5)


@pytest.mark.parametrize("torus", [True, False])
def test_cells_match_dense_sampling(torus):
    """The cell is the one below the point at any time, also after removal or a copy."""
    model = World(torus=torus)
    walkers = [
        Walker(model, model.rng.random(2) * 10, model.rng.normal(size=2))
        for _ in range(30)
    ]
    for walker in walkers:
        walker.flight.when_blocked(walker.bounce)
    for k in range(400):
        model.run_for(0.0517)
        if k % 7 == 0:
            model.random.choice(walkers).flight.velocity = model.rng.normal(size=2)
        for walker in walkers:
            assert walker.cell is model.ground.find_nearest_cell(walker.position)
            assert walker in walker.cell.agents
    walkers.pop().remove()
    clones = [copy.deepcopy(model), pickle.loads(pickle.dumps(model))]  # noqa: S301
    model.run_for(5)
    for clone in clones:
        clone.run_for(5)
        np.testing.assert_array_equal(
            clone.air.agent_positions, model.air.agent_positions
        )


def test_corner_goes_straight_to_the_diagonal_cell():
    """Two borders at once are one move, not a visit to a cell next to it."""
    model = World(capacity=1)
    Walker(model, (6.5, 5.5))
    Walker(model, (5.5, 6.5))
    walker = Walker(model, (5.5, 5.5), (1, 1))
    model.run_for(1)
    assert walker.cell.coordinate == (6, 6)


def test_velocity_is_checked():
    """Wrong velocities and speeds raise, and leave the motion as it was."""
    bird = Bird(World(), velocity=(1, 0))
    for wrong in ((1,), (math.nan, 0), 3):
        with pytest.raises(ValueError, match="finite numbers"):
            bird.flight.velocity = wrong
    with pytest.raises(ValueError, match="speed"):
        bird.flight.go_to((1, 1), 0)
    with pytest.raises(AttributeError):
        bird.flight = (1, 0)
    assert bird.flight.velocity.tolist() == [1, 0]
