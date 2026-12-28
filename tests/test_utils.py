"""Tests for the helpers in mesa.utils."""

import copy
import pickle

import pytest

from mesa.utils import WeakRef


class Sheep:
    """An object that refers to itself weakly."""

    def __init__(self):
        """Create the reference."""
        self.ref = WeakRef(self)


def pickle_copy(obj):
    """Copy an object with pickle."""
    return pickle.loads(pickle.dumps(obj))  # noqa: S301


@pytest.mark.parametrize("duplicate", [copy.deepcopy, pickle_copy])
def test_weak_ref(duplicate):
    """A copied reference refers to the copied object, or stays dead."""
    sheep = Sheep()
    for original in ([sheep, sheep.ref], [sheep.ref, sheep]):
        copied = duplicate(duplicate(original))  # a copy can be copied again
        new = next(obj for obj in copied if isinstance(obj, Sheep))
        assert new is not sheep
        assert new.ref() is new
        assert all(obj() is new for obj in copied if obj is not new)

    dead = Sheep().ref
    assert duplicate(duplicate(dead))() is None
