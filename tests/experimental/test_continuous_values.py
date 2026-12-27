"""Tests for continuous values and their thresholds."""

import copy
import gc
import math
import pickle
import weakref
from functools import partial

import pytest

from mesa import Agent, Model
from mesa.experimental.continuous_values import ContinuousValue
from mesa.experimental.mesa_signals import ModelSignals


class Sheep(Agent):
    """Loses energy at a settable rate and records when it gets hungry."""

    def __init__(self, model, energy=100, rate=-1, limit=20):
        """Start with the given energy, rate and limit."""
        super().__init__(model)
        self.fired = []
        self.new_rate = None
        self.energy = ContinuousValue(self, energy, rate=rate)
        self.hungry = self.energy.when_below(limit, self.on_hungry)

    def on_hungry(self):
        """Record the time and energy, then change the rate if asked to."""
        self.fired.append((self.model.time, self.energy.value))
        if self.new_rate is not None:
            self.energy.rate = self.new_rate


@pytest.fixture
def model():
    """Create an independent model for each test."""
    return Model(rng=1)


def test_value_and_rate(model):
    """Changing the value keeps the rate, and the other way around."""
    model.run_for(3)
    energy = ContinuousValue(model, 10)
    model.run_for(3)
    assert energy.value == 10
    energy.rate = -1
    model.run_for(2)
    assert energy.value == 8
    energy.value += 12
    model.run_for(1)
    assert (energy.value, energy.rate) == (19, -1)


def test_value_at(model):
    """The value at another time follows from the last change."""
    energy = ContinuousValue(model, 10, rate=-2)
    model.run_for(1)
    assert [energy.value_at(time) for time in (0, 1.5, 4)] == [10, 7, 2]
    energy.rate = 1
    assert [energy.value_at(time) for time in (1 - 1e-15, 3)] == [pytest.approx(8), 10]
    with pytest.raises(ValueError, match="last changed at 1"):
        energy.value_at(0.5)


class Tide(ContinuousValue):
    """A value that doesn't follow a straight line, and turns around by itself."""

    def _value_at(self, time):
        """Return the height of the water, between -1 and 1."""
        return math.cos(math.pi * time)

    def _rate_at(self, time):
        """Return how fast the water rises."""
        return -math.pi * math.sin(math.pi * time)

    def _delay_to(self, limit, *, rising):
        """Return when the water next rises or falls to 0, the only limit used here."""
        return ((1.5 if rising else 0.5) - self._since) % 2 or 2


def test_other_equation(model):
    """A limit is reached again and again without a change, and changes keep the rate."""
    sheep = Sheep(model)
    tide = Tide(model, 1)
    tide.when_below(0, sheep.on_hungry)
    tide.when_below(0, sheep.on_hungry)
    tide.when_above(0, sheep.on_hungry)
    model.run_for(4.25)
    assert [time for time, _ in sheep.fired] == [0, 0.5, 0.5, 1.5, 2.5, 2.5, 3.5]
    tide.value = 0.5
    assert (tide.value, tide._rate) == (0.5, pytest.approx(-math.pi * math.sqrt(0.5)))


def test_fires_once_per_crossing(model):
    """A threshold fires again only after the value was back on the other side."""
    sheep = Sheep(model)
    model.run_for(90)
    assert sheep.fired == [(80, 20)]
    sheep.energy.rate = -2  # still below
    model.run_for(5)
    assert len(sheep.fired) == 1
    sheep.energy.rate = 10  # 0 -> 50 in 5
    model.run_for(5)
    sheep.energy.rate = -10
    model.run_for(10)
    assert sheep.fired == [(80, 20), (103, 20)]


def test_when_above(model):
    """A rising threshold ignores a falling value."""
    sheep = Sheep(model, limit=-math.inf)
    sheep.energy.when_above(110, sheep.on_hungry)
    model.run_for(10)
    sheep.energy.rate = 1
    model.run_for(30)
    assert sheep.fired == [(30, 110)]


@pytest.mark.parametrize("rate", [-1, 0, 1])
def test_jump_over_the_limit(model, rate):
    """Assigning a value past the limit fires once, with that value."""
    sheep = Sheep(model, energy=22, rate=rate)
    sheep.energy.value -= 5
    assert sheep.fired == []  # runs as an event, not inside the assignment
    model.run_for(1)
    sheep.energy.value -= 5
    model.run_for(1)
    assert sheep.fired == [(0, 17)]


def test_jump_undone_before_the_event(model):
    """Only the value at the end of the current event counts."""
    sheep = Sheep(model, energy=22, rate=0)
    sheep.energy.value = 10
    sheep.energy.value = 30
    model.run_for(1)
    assert sheep.fired == []


def test_past_the_limit_at_creation(model):
    """A threshold fires at creation, and again at the next crossing."""
    sheep = Sheep(model, energy=20)
    model.run_for(5)
    assert sheep.fired == [(0, 20)]
    sheep.energy.value = 30
    model.run_for(20)
    assert sheep.fired == [(0, 20), (15, 20)]


def test_created_later(model):
    """A threshold that is created past its limit leaves the value alone."""
    sheep = Sheep(model, limit=-math.inf)
    model.run_for(50)
    sheep.energy.when_below(60, sheep.on_hungry)
    model.run_for(1)
    assert sheep.fired == [(50, 50)]
    assert sheep.energy.value == 49


def test_change_limit(model):
    """A new limit moves the crossing, and fires if it passes the value."""
    sheep = Sheep(model)
    sheep.hungry.limit = 95
    model.run_for(10)
    assert sheep.fired == [(5, 95)]
    sheep.hungry.limit = -math.inf
    model.run_for(10)
    sheep.hungry.limit = 85
    model.run_for(10)
    assert sheep.fired == [(5, 95), (20, 80)]


def test_change_limit_when_it_is_reached(model):
    """The value stays where it is, and doesn't jump to the new limit."""

    class Hungrier(Sheep):
        def lower_limit(self):
            self.hungry.limit = 0.5
            assert self.energy.value == 1

    sheep = Hungrier(model, energy=3, rate=0, limit=1)
    model.schedule_event(sheep.lower_limit, at=4)
    sheep.energy.rate = -0.5
    model.run_for(8)
    assert sheep.fired == [(5, 0.5)]


def test_cancel(model):
    """A canceled threshold never fires and can't be changed."""
    sheep = Sheep(model)
    assert sheep.hungry.cancel()
    assert not sheep.hungry.cancel()
    with pytest.raises(ValueError, match="canceled"):
        sheep.hungry.limit = 50
    sheep.energy.value = 10
    model.run_for(100)
    assert sheep.fired == []


def test_callback_changing_the_rate_fires_once():
    """Rounding of the event time can't make one crossing fire twice."""
    for i in range(1, 50):
        model = Model(rng=1)
        model.run_for(i / 7)
        sheep = Sheep(model, energy=1, rate=-i / 11, limit=0.1)
        sheep.new_rate = -i / 22
        model.run_for(20)
        assert [energy for _, energy in sheep.fired] == [0.1]


@pytest.mark.parametrize("recharge_first", [True, False])
@pytest.mark.parametrize("rate", [-1, 0])
def test_thresholds_reached_together(model, rate, recharge_first):
    """All fire, by the rate or a jump, even if the first moves the value back."""
    robot = Sheep(model, rate=rate, limit=-math.inf)
    callbacks = [partial(setattr, robot.energy, "value", 100), robot.on_hungry]
    for callback in callbacks if recharge_first else reversed(callbacks):
        robot.energy.when_below(10, callback)
    for _ in range(100):
        if rate == 0:
            robot.energy.value -= 1
        model.run_for(1)
    assert len(robot.fired) == 1


@pytest.mark.parametrize("rate", [0, -0.2])
def test_rate_changes_at_the_crossing(rate):
    """It fires once, however the event time and the value are rounded."""
    for i in range(1, 100):
        model = Model(rng=1)
        sheep = Sheep(model, energy=20 + i * 0.7, rate=-0.7)
        model.schedule_event(setattr, at=i, function_args=[sheep.energy, "rate", rate])
        model.run_for(i + 1)
        assert sheep.fired == [(pytest.approx(i), 20)]


def test_removed_agent(model):
    """A removed agent isn't called, warned about, or kept in memory."""
    sheep = Sheep(model)
    sheep.remove()
    ref = weakref.ref(sheep)
    del sheep
    gc.collect()
    assert ref() is None
    model.run_for(100)

    kept = Sheep(model)
    kept.remove()
    model.run_for(100)
    assert kept.fired == []

    # Also when the callback belongs to another agent
    other = Sheep(model, rate=0)
    eaten = Sheep(model, limit=-math.inf)
    eaten.energy.when_below(20, other.on_hungry)
    eaten.remove()
    model.run_for(100)
    assert other.fired == []


def test_removed_agent_is_dropped(model):
    """A value doesn't keep the thresholds of agents that were removed."""
    model.temperature = ContinuousValue(model, 0)
    sheep = Sheep(model)
    model.temperature.when_above(30, sheep.on_hungry)
    sheep.remove()
    model.temperature.rate = 1
    assert model.temperature._thresholds == []


@pytest.mark.parametrize(
    "copy_model",
    [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],  # noqa: S301
)
def test_copy(model, copy_model):
    """A copied model runs on its own."""
    sheep = Sheep(model)
    model.run_for(10)
    other = copy_model(model)
    clone = next(iter(other.agents))
    clone.energy.rate = -2
    model.run_for(80)
    other.run_for(80)
    assert sheep.fired == [(80, 20)]
    assert clone.fired == [(45, 20)]


def test_stopped_model(model):
    """Values can be read and changed on a stopped model, but nothing is scheduled."""
    sheep = Sheep(model)
    model.run_for(10)
    model.stop()
    assert sheep.energy.value == 90

    sheep.energy.value = 50
    sheep.energy.rate = -2
    sheep.hungry.limit = 30
    assert (sheep.energy.value, sheep.energy.rate) == (50, -2)
    assert Sheep(model).energy.value == 100
    assert sheep.energy._event is None


def test_refused_while_time_advances(model):
    """A change that a TIME_ADVANCING handler can't make has no effect."""
    sheep = Sheep(model)
    changes = [
        lambda: setattr(sheep.energy, "value", 50),
        lambda: setattr(sheep.energy, "rate", -2),
        lambda: setattr(sheep.hungry, "limit", 30),
        lambda: sheep.energy.when_below(90, sheep.on_hungry),
        sheep.hungry.cancel,
    ]

    def change(signal):
        for refused in changes:
            with pytest.raises(RuntimeError):
                refused()
        assert (sheep.energy.value, sheep.energy.rate) == (100 - model.time, -1)
        assert sheep.hungry.limit == 20

    model.observe("model", ModelSignals.TIME_ADVANCING, change)
    model.run_for(100)
    assert sheep.fired == [(80, 20)]


def test_validation(model):
    """A rejected assignment changes nothing."""
    sheep = Sheep(model)
    with pytest.raises(ValueError, match="finite"):
        sheep.energy.rate = math.inf
    with pytest.raises(ValueError, match="finite"):
        sheep.energy.value = math.nan
    with pytest.raises(ValueError, match="NaN"):
        sheep.hungry.limit = math.nan
    with pytest.raises(ValueError, match="NaN"):
        sheep.energy.when_below(math.nan, sheep.on_hungry)
    model.run_for(100)
    assert sheep.fired == [(80, 20)]


@pytest.mark.parametrize("name", ["when_below", "when_above"])
def test_temporary_callback(model, name):
    """A callback that nothing else keeps alive is refused at creation."""
    energy = ContinuousValue(model, 10)
    with pytest.raises(ValueError, match="kept alive"):
        getattr(energy, name)(5, partial(setattr, energy, "rate", 0))
