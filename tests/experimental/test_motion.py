"""Tests for the continuous Motion descriptor."""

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


class Mover(Agent):
    """Agent with a ContinuousLocation and a bound Motion descriptor."""

    position = ContinuousLocation("space")
    motion = Motion(position)


class FastMover(Agent):
    """Agent with custom default speed and heading."""

    position = ContinuousLocation("space")
    motion = Motion(position, speed=2.5, heading=[0.0, 3.0])


class SubMover(Mover):
    """Subclass binding Motion via the inherited location property."""

    motion = Motion(Mover.position, speed=1.5)


class FollowerMover(Agent):
    """Agent whose grid cell follows its ContinuousLocation."""

    position = ContinuousLocation("space")
    cell = CellLocation("grid", follows=position)
    motion = Motion(position, speed=2.0)


@pytest.fixture
def bounded_model():
    """Model with a bounded 2D continuous space."""
    model = Model(rng=42)
    model.space = ContinuousSpace([[0, 10], [0, 10]], torus=False, random=model.random)
    return model


@pytest.fixture
def torus_model():
    """Model with a toroidal 2D continuous space."""
    model = Model(rng=42)
    model.space = ContinuousSpace([[0, 10], [0, 10]], torus=True, random=model.random)
    return model


@pytest.fixture
def model_3d():
    """Model with a 3D continuous space."""
    model = Model(rng=42)
    model.space = ContinuousSpace(
        [[0, 10], [0, 10], [0, 10]], torus=False, random=model.random
    )
    return model


def test_motion_defaults_and_custom_init(bounded_model):
    """Default and custom speed/heading are normalized and independent per agent."""
    assert isinstance(Mover.motion, Motion)

    a1 = Mover(bounded_model)
    a2 = FastMover(bounded_model)
    a3 = SubMover(bounded_model)

    assert a1.motion.speed == 0.0
    np.testing.assert_allclose(a1.motion.heading, [1.0, 0.0])
    np.testing.assert_allclose(a1.motion.velocity, [0.0, 0.0])

    assert a2.motion.speed == 2.5
    np.testing.assert_allclose(a2.motion.heading, [0.0, 1.0])
    np.testing.assert_allclose(a2.motion.velocity, [0.0, 2.5])

    assert a3.motion.speed == 1.5
    np.testing.assert_allclose(a3.motion.heading, [1.0, 0.0])

    a1.motion.speed = 4.0
    assert a2.motion.speed == 2.5


def test_motion_descriptor_validation_and_assignment_errors(bounded_model):
    """Invalid descriptor arguments, direct assignment, and bad property bindings fail."""
    with pytest.raises(TypeError, match="ContinuousLocation"):
        Motion("space")

    with pytest.raises(TypeError, match="must be bound to a ContinuousLocation"):

        class Unrelated(Agent):
            motion = Motion(Mover.position)

    agent = Mover(bounded_model)
    with pytest.raises(AttributeError, match="read-only"):
        agent.motion = None


def test_motion_rejects_invalid_speed_heading_velocity_and_distance(bounded_model):
    """Invalid speed, heading, velocity, and forward inputs raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        Motion(Mover.position, speed=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        Motion(Mover.position, speed=math.inf)
    with pytest.raises(ValueError, match="zero vector"):
        Motion(Mover.position, heading=[0.0, 0.0])
    with pytest.raises(ValueError, match="1D vector"):
        Motion(Mover.position, heading=[[1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        Motion(Mover.position, heading=[1.0, math.nan])

    agent = Mover(bounded_model)
    with pytest.raises(ValueError, match="non-negative"):
        agent.motion.speed = -0.5
    with pytest.raises(ValueError, match="zero vector"):
        agent.motion.heading = [0.0, 0.0]
    with pytest.raises(ValueError, match="2 dimensions"):
        agent.motion.heading = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="2 dimensions"):
        agent.motion.velocity = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="finite"):
        agent.motion.velocity = [1.0, math.inf]
    with pytest.raises(ValueError, match="finite"):
        agent.motion.forward(distance=math.nan)
    with pytest.raises(ValueError, match="not placed"):
        agent.motion.forward()


def test_motion_velocity_setter_and_zero_velocity_preserves_heading(bounded_model):
    """Setting velocity updates speed and heading; zero velocity keeps heading."""
    agent = Mover(bounded_model)
    agent.motion.velocity = [3.0, 4.0]

    assert agent.motion.speed == pytest.approx(5.0)
    np.testing.assert_allclose(agent.motion.heading, [0.6, 0.8])
    np.testing.assert_allclose(agent.motion.velocity, [3.0, 4.0])

    agent.motion.velocity = [0.0, 0.0]
    assert agent.motion.speed == 0.0
    np.testing.assert_allclose(agent.motion.heading, [0.6, 0.8])
    np.testing.assert_allclose(agent.motion.velocity, [0.0, 0.0])


def test_motion_forward_bounded_space(bounded_model):
    """forward() moves by speed or explicit distance and refuses out-of-bounds moves."""
    agent = Mover(bounded_model)
    agent.position = [2.0, 3.0]
    agent.motion.velocity = [3.0, 4.0]

    pos = agent.motion.forward()
    np.testing.assert_allclose(pos, [5.0, 7.0])
    np.testing.assert_allclose(agent.position, [5.0, 7.0])

    pos = agent.motion.forward(distance=1.0)
    np.testing.assert_allclose(pos, [5.6, 7.8])

    with pytest.raises(ValueError, match="outside the bounds"):
        agent.motion.forward(distance=10.0)
    np.testing.assert_allclose(agent.position, [5.6, 7.8])


def test_motion_forward_torus_space(torus_model):
    """forward() wraps around toroidal space bounds via ContinuousLocation."""
    agent = Mover(torus_model)
    agent.position = [9.0, 1.0]
    agent.motion.speed = 2.5
    agent.motion.heading = [1.0, 0.0]

    pos = agent.motion.forward()
    np.testing.assert_allclose(pos, [1.5, 1.0])
    np.testing.assert_allclose(agent.position, [1.5, 1.0])


def test_motion_angle_and_turn_2d(bounded_model, model_3d):
    """Angle and turn() operate in 2D radians CCW and reject non-2D or non-finite values."""
    agent = Mover(bounded_model)
    assert agent.motion.angle == pytest.approx(0.0)

    agent.motion.angle = math.pi / 2
    assert agent.motion.angle == pytest.approx(math.pi / 2)
    np.testing.assert_allclose(agent.motion.heading, [0.0, 1.0], atol=1e-12)

    new_heading = agent.motion.turn(math.pi / 2)
    assert agent.motion.angle == pytest.approx(math.pi)
    np.testing.assert_allclose(new_heading, [-1.0, 0.0], atol=1e-12)

    with pytest.raises(ValueError, match="finite"):
        agent.motion.angle = math.inf
    with pytest.raises(ValueError, match="finite"):
        agent.motion.turn(math.nan)

    agent_3d = Mover(model_3d)
    with pytest.raises(ValueError, match="2D motion"):
        _ = agent_3d.motion.angle
    with pytest.raises(ValueError, match="2D motion"):
        agent_3d.motion.angle = 0.0
    with pytest.raises(ValueError, match="2D motion"):
        agent_3d.motion.turn(0.5)


def test_motion_face_bounded_and_torus(bounded_model, torus_model):
    """face() aligns heading toward coordinates or agents, using shortest torus paths."""
    seeker = Mover(bounded_model)
    target = Mover(bounded_model)

    with pytest.raises(ValueError, match="not placed"):
        seeker.motion.face([5.0, 5.0])

    seeker.position = [1.0, 1.0]
    with pytest.raises(ValueError, match="no position"):
        seeker.motion.face(target)
    with pytest.raises(ValueError, match="2 dimensions"):
        seeker.motion.face([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        seeker.motion.face([1.0, math.nan])

    heading = seeker.motion.face([4.0, 5.0])
    np.testing.assert_allclose(heading, [0.6, 0.8])

    target.position = [1.0, 5.0]
    heading = seeker.motion.face(target)
    np.testing.assert_allclose(heading, [0.0, 1.0])

    # Zero-distance target preserves existing heading rather than producing NaN
    heading = seeker.motion.face([1.0, 1.0])
    np.testing.assert_allclose(heading, [0.0, 1.0])

    # Toroidal shortest path wraps across the boundary
    torus_seeker = Mover(torus_model)
    torus_seeker.position = [1.0, 5.0]
    torus_target = Mover(torus_model)
    torus_target.position = [9.0, 5.0]

    torus_heading = torus_seeker.motion.face(torus_target)
    np.testing.assert_allclose(torus_heading, [-1.0, 0.0])


def test_motion_forward_updates_followers_atomically():
    """forward() updates CellLocation followers and leaves them unchanged on failure."""
    model = Model(rng=42)
    model.space = ContinuousSpace([[0, 10], [0, 10]], torus=False, random=model.random)
    model.grid = OrthogonalMooreGrid((10, 10), cell_size=1.0, random=model.random)

    agent = FollowerMover(model)
    agent.position = [1.5, 1.5]
    assert agent.cell is model.grid[1, 1]

    agent.motion.heading = [1.0, 0.0]
    agent.motion.forward()
    assert agent.cell is model.grid[3, 1]
    assert agent in model.grid[3, 1].agents

    with pytest.raises(ValueError, match="outside the bounds"):
        agent.motion.forward(distance=20.0)
    assert agent.cell is model.grid[3, 1]
    np.testing.assert_allclose(agent.position, [3.5, 1.5])


def test_motion_deepcopy_isolates_copy_from_original(bounded_model):
    """Deep-copied agent motion updates the copy without mutating the original."""
    agent = Mover(bounded_model)
    agent.position = [2.0, 2.0]
    agent.motion.velocity = [3.0, 4.0]

    copied = copy.deepcopy(agent)
    assert copied.motion is not agent.motion

    copied.motion.turn(math.pi / 2)
    copied.motion.speed = 1.0
    copied.motion.forward()

    np.testing.assert_allclose(agent.motion.heading, [0.6, 0.8])
    assert agent.motion.speed == pytest.approx(5.0)
    np.testing.assert_allclose(agent.position, [2.0, 2.0])

    np.testing.assert_allclose(copied.motion.heading, [-0.8, 0.6], atol=1e-12)
    np.testing.assert_allclose(copied.position, [1.2, 2.6], atol=1e-12)


def test_motion_pickle_roundtrip(torus_model):
    """Agents with active Motion state survive pickle round-trips."""
    agent = Mover(torus_model)
    agent.position = [1.0, 2.0]
    agent.motion.velocity = [3.0, 4.0]

    restored = pickle.loads(pickle.dumps(agent))  # noqa: S301
    assert restored.motion.speed == pytest.approx(5.0)
    np.testing.assert_allclose(restored.motion.heading, [0.6, 0.8])
    np.testing.assert_allclose(restored.position, [1.0, 2.0])


def test_motion_boid_flocking_simulation():
    """A Motion-based Boid model runs cleanly with finite positions and unit headings."""

    class Boid(Agent):
        position = ContinuousLocation("space")
        motion = Motion(position, speed=1.0)

        def step(self):
            pos = self.position
            neighbors, distances = self.model.space.get_agents_in_radius(
                pos, radius=5.0, exclude=self
            )
            if neighbors:
                delta = self.model.space.calculate_difference_vector(
                    pos, agents=neighbors
                )
                cohere = delta.sum(axis=0) * 0.03
                separate = -delta[distances < 2.0].sum(axis=0) * 0.015
                align = (
                    np.asarray([n.motion.heading for n in neighbors]).sum(axis=0) * 0.05
                )
                self.motion.heading = self.motion.heading + (
                    cohere + separate + align
                ) / len(neighbors)
            self.motion.forward()

    model = Model(rng=42)
    model.space = ContinuousSpace([[0, 20], [0, 20]], torus=True, random=model.random)
    positions = model.rng.random((20, 2)) * 20.0
    headings = model.rng.uniform(-1, 1, size=(20, 2))
    headings[~headings.any(axis=1)] = (1.0, 0.0)
    for pos, heading in zip(positions, headings):
        b = Boid(model)
        b.position = pos
        b.motion.heading = heading

    for _ in range(20):
        model.agents.shuffle_do("step")

    for agent in model.agents:
        assert np.isfinite(agent.position).all()
        assert model.space.in_bounds(agent.position)
        assert np.linalg.norm(agent.motion.heading) == pytest.approx(1.0)


def test_motion_pursuit_model_and_removal(torus_model):
    """Predators face() nearest prey on a torus, capture them, and skip removed prey."""

    class Prey(Agent):
        position = ContinuousLocation("space")
        motion = Motion(position, speed=0.5)

        def step(self):
            self.motion.turn(0.1)
            self.motion.forward()

    class Predator(Agent):
        position = ContinuousLocation("space")
        motion = Motion(position, speed=1.5)

        def step(self):
            neighbors, distances = self.model.space.get_agents_in_radius(
                self.position, radius=10.0, exclude=self
            )
            prey = [(n, d) for n, d in zip(neighbors, distances) if isinstance(n, Prey)]
            if not prey:
                self.motion.forward()
                return
            target, dist = min(prey, key=lambda pair: pair[1])
            self.motion.face(target)
            self.motion.forward(min(self.motion.speed, float(dist)))
            if dist <= 1.0:
                target.remove()

    prey = Prey(torus_model)
    prey.position = [9.5, 5.0]
    pred = Predator(torus_model)
    pred.position = [0.5, 5.0]

    for _ in range(5):
        torus_model.agents_by_type.get(Prey, ()).__iter__()
        if prey in torus_model.agents:
            prey.step()
        pred.step()

    assert prey not in torus_model.agents
    assert torus_model.space.in_bounds(pred.position)


def test_motion_bounded_bounce_with_cell_follower():
    """Bounded SIR-style walkers reflect velocity at walls while updating CellLocation."""

    class BounceWalker(Agent):
        position = ContinuousLocation("space")
        cell = CellLocation("grid", follows=position)
        motion = Motion(position, speed=1.0)

        def step(self):
            next_pos = self.position + self.motion.velocity
            if not self.model.space.in_bounds(next_pos):
                vx, vy = self.motion.velocity
                xmin, xmax = self.model.space.dimensions[0]
                ymin, ymax = self.model.space.dimensions[1]
                if next_pos[0] < xmin or next_pos[0] > xmax:
                    vx = -vx
                if next_pos[1] < ymin or next_pos[1] > ymax:
                    vy = -vy
                self.motion.velocity = [vx, vy]
                if not self.model.space.in_bounds(self.position + self.motion.velocity):
                    return
            self.motion.forward()

    model = Model(rng=42)
    model.space = ContinuousSpace(
        [[0.0, 5.0], [0.0, 5.0]], torus=False, random=model.random
    )
    model.grid = OrthogonalMooreGrid(
        (5, 5), cell_size=1.0, torus=False, random=model.random
    )

    w = BounceWalker(model)
    w.position = [4.6, 2.5]
    w.motion.heading = [1.0, 0.0]

    w.step()
    assert w.motion.velocity[0] < 0.0
    assert model.space.in_bounds(w.position)
    assert w in w.cell.agents
