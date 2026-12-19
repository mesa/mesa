"""Tests for the continuous Motion descriptor."""

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import ContinuousLocation
from mesa.experimental.motion import Motion


class Mover(Agent):
    """Agent with a ContinuousLocation and a bound Motion descriptor."""

    position = ContinuousLocation("space")
    motion = Motion(position)


class FastMover(Agent):
    """Agent with custom default speed and heading."""

    position = ContinuousLocation("space")
    motion = Motion(position, speed=2.5, heading=[0.0, 3.0])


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


def test_motion_defaults_and_custom_init(bounded_model):
    """Default and custom speed/heading are normalized and independent per agent."""
    a1 = Mover(bounded_model)
    a2 = FastMover(bounded_model)

    assert a1.motion.speed == 0.0
    np.testing.assert_allclose(a1.motion.heading, [1.0, 0.0])
    np.testing.assert_allclose(a1.motion.velocity, [0.0, 0.0])

    assert a2.motion.speed == 2.5
    np.testing.assert_allclose(a2.motion.heading, [0.0, 1.0])
    np.testing.assert_allclose(a2.motion.velocity, [0.0, 2.5])

    a1.motion.speed = 4.0
    assert a2.motion.speed == 2.5


def test_motion_rejects_invalid_speed_and_heading(bounded_model):
    """Negative speed and zero-vector heading raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        Motion(Mover.position, speed=-1.0)
    with pytest.raises(ValueError, match="zero vector"):
        Motion(Mover.position, heading=[0.0, 0.0])

    agent = Mover(bounded_model)
    with pytest.raises(ValueError, match="non-negative"):
        agent.motion.speed = -0.5
    with pytest.raises(ValueError, match="zero vector"):
        agent.motion.heading = [0.0, 0.0]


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
