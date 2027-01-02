"""Tests for resources and claims."""

import copy
import pickle

import pytest

from mesa import Agent, Model
from mesa.experimental.resources import Resource


class Car(Agent):
    """Charges for a while when it gets a place, and records when it started."""

    def __init__(self, model, duration=10, priority=0):
        """Request a charger."""
        super().__init__(model)
        self.duration = duration
        self.started = None
        self.claim = model.chargers.request(self, self.charge, priority=priority)

    def charge(self):
        """Charge, and then release the charger."""
        self.started = self.model.time
        self.model.schedule_event(self.claim.release, after=self.duration)


@pytest.fixture
def model():
    """Create a model with one charger."""
    model = Model(rng=1)
    model.chargers = Resource(model)
    return model


def test_order(model):
    """The highest priority goes first, and then who came first."""
    cars = [Car(model, priority=priority) for priority in (0, 0, 1, 0, 1)]
    model.run_for(100)
    # The first car already had the charger when the others came
    assert [car.started for car in cars] == [0, 30, 10, 40, 20]
    assert model.chargers.waits == [(t, True) for t in (0, 10, 20, 30, 40)]
    assert model.chargers.granted == model.chargers.queue == []


def test_callback_runs_after_request(model):
    """The place is taken at once, but the callback runs as an event."""
    car = Car(model)
    assert model.chargers.granted == [car.claim]
    assert car.started is None


def test_release(model):
    """Releasing works in the queue, before the callback has run, and only once."""
    first, second, third = (Car(model) for _ in range(3))
    model.run_for(4)
    assert second.claim.release()
    assert model.chargers.waits == [(0, True), (4, False)]
    assert first.claim.release()
    assert third.claim.release()
    assert not third.claim.release()
    model.run_for(20)
    assert (second.started, third.started) == (None, None)


def test_remove_agent(model):
    """A removed agent releases all its claims, and the next one gets the place."""
    first, second, third = (Car(model) for _ in range(3))
    model.chargers.request(first, first.charge, priority=1)
    model.run_for(3)
    second.remove()
    first.remove()
    model.run_for(1)
    assert third.started == 3
    assert model.chargers.granted == [third.claim]
    assert model.chargers.queue == []


def test_change_capacity(model):
    """More places let agents in, and fewer don't send them away."""
    cars = [Car(model) for _ in range(4)]
    model.run_for(2)
    model.chargers.capacity = 3
    model.run_for(1)
    model.chargers.capacity = 1
    assert len(model.chargers.granted) == 3
    model.run_for(20)
    assert [car.started for car in cars] == [0, 2, 2, 12]
    with pytest.raises(ValueError, match="capacity must be 0 or more"):
        model.chargers.capacity = -1


def test_request_refused(model):
    """A removed agent or a stopped model can't make a claim."""
    first, second = Car(model), Car(model)
    second.remove()
    with pytest.raises(ValueError, match="not in the model"):
        model.chargers.request(second, second.charge)
    third = Car(model)
    model.stop()
    with pytest.raises(RuntimeError, match="stopped model"):
        model.chargers.request(third, third.charge)
    # Cleaning up still works, and gives no place that would never be used
    first.remove()
    assert model.chargers.granted == []


@pytest.mark.parametrize(
    "copy_model",
    [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],  # noqa: S301
)
def test_copy(model, copy_model):
    """A copy continues on its own, with a granted and a waiting claim."""
    for _ in range(2):
        Car(model)
    copied = copy_model(model)
    copied.run_for(15)
    assert [car.started for car in copied.agents] == [0, 10]
    assert [car.started for car in model.agents] == [None, None]
    assert len(model.chargers.queue) == 1
