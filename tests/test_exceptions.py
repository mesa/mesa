"""Tests for the Mesa exceptions."""

import pickle

import pytest

from mesa import Agent, Model
from mesa.discrete_space import Cell
from mesa.exceptions import (
    AgentMissingException,
    CellFullException,
    CellMissingException,
    CellNotEmptyException,
    ConnectionMissingException,
    DimensionException,
    TableMissingException,
)

model = Model(rng=42)
cell, other = Cell((0, 0), random=model.random), Cell((0, 1), random=model.random)
ERRORS = [
    CellFullException((1, 2)),
    CellNotEmptyException((1, 2), 3),
    AgentMissingException(Agent(model), (1, 2)),
    CellMissingException((1, 2)),
    ConnectionMissingException(cell, other),
    TableMissingException("wealth"),
    DimensionException("Dimensions must match."),
]


@pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
def test_exceptions_survive_pickle(error):
    """An exception raised in a worker process reaches the parent unchanged."""
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301

    assert type(restored) is type(error)
    assert str(restored) == str(error)
    assert restored.__dict__.keys() == error.__dict__.keys()
    for name in ("coordinate", "agent_count", "table_name"):
        assert getattr(restored, name, None) == getattr(error, name, None)
