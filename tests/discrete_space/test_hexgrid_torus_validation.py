"""Test validation for HexGrid torus configurations."""

import random

import pytest

from mesa.discrete_space import HexGrid


@pytest.mark.parametrize("dimensions", [(5, 5), (5, 6), (6, 5)])
def test_hexgrid_torus_odd_dimensions_error(dimensions):
    """A hexagonal grid can only wrap around if both dimensions are even."""
    with pytest.raises(ValueError, match="both width and height to be even"):
        HexGrid(dimensions, random=random.Random(42), torus=True)
    HexGrid(dimensions, random=random.Random(42), torus=False)
