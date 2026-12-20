"""Regression tests for Boid movement."""

import numpy as np

from mesa import Model
from mesa.examples.basic.boid_flockers.agents import Boid
from mesa.experimental.continuous_space import ContinuousSpace


def test_isolated_boid_moves_with_default_direction():
    """An isolated boid moves using its default direction."""
    model = Model(rng=42)
    space = ContinuousSpace([[0, 10], [0, 10]], torus=True, random=model.random)
    boid = Boid(model, space, position=(2, 2), speed=1.0)

    boid.step()

    np.testing.assert_allclose(boid.position, [3, 3])
