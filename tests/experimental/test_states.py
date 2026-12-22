"""Tests for linear states and threshold events."""

import copy
import pickle

import pytest

from mesa import Agent, Model
from mesa.experimental.states import ContinuousState, Threshold


@pytest.fixture
def model():
    """Create an independent model for each test."""
    return Model(rng=1)


class Pond(Agent):
    """Warms or cools at a settable rate and records when it reaches 0 degrees."""

    temperature = ContinuousState()
    freezing = Threshold(state=temperature, limit=0.0, callback="on_freezing")

    def __init__(self, model: Model, temperature: float, heating: float) -> None:
        """Start at the given temperature, changing at the given rate."""
        super().__init__(model)
        self.temperature = temperature
        self.temperature_rate = heating
        self.fired: list[float] = []

    def on_freezing(self) -> None:
        """Record the time the pond reached 0 degrees."""
        self.fired.append(self.model.time)


class Weather(Model):
    """Changes the pond's heating in the step at time 10, as the pond reaches 0 degrees."""

    def __init__(self, heating: float, heating_at_10: float) -> None:
        """Create a pond that reaches 0 degrees at exactly time 10."""
        super().__init__(rng=1)
        self.heating_at_10 = heating_at_10
        self.pond = Pond(self, temperature=-10.0 * heating, heating=heating)

    def step(self) -> None:
        """Change the heating at time 10, before the threshold's own event runs."""
        if self.time == 10.0:
            self.pond.temperature_rate = self.heating_at_10


class TestThresholdCrossing:
    """Validates analytical intersection solving for thresholds."""

    @pytest.mark.parametrize(
        ("direction", "heating"),
        [("falling", -2.0), ("rising", 2.0), ("crossing", -2.0), ("crossing", 2.0)],
    )
    def test_crossing_due_at_a_step_fires_when_the_step_changes_the_rate(
        self, monkeypatch: pytest.MonkeyPatch, direction: str, heating: float
    ) -> None:
        """A crossing due at a step time fires even though that step changes the rate."""
        monkeypatch.setattr(Pond.__dict__["freezing"], "direction", direction)
        model = Weather(heating=heating, heating_at_10=2.0 * heating)
        model.run_until(15.0)
        assert model.pond.fired == [10.0]

    def test_second_threshold_due_now_fires_after_the_first_changes_the_rate(
        self, model: Model
    ) -> None:
        """Two thresholds due together both fire when the first callback changes the rate."""

        class Robot(Agent):
            battery = ContinuousState()
            _save = Threshold(battery, 20.0, "power_save", direction="falling")
            _alarm = Threshold(battery, 20.0, "alarm", direction="falling")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.battery = 100.0
                self.battery_rate = -2.0
                self.fired: list[tuple[str, float]] = []

            def power_save(self) -> None:
                self.fired.append(("power_save", self.model.time))
                self.battery_rate = -1.0

            def alarm(self) -> None:
                self.fired.append(("alarm", self.model.time))

        robot = Robot(model)
        model.run_until(50.0)
        assert robot.fired == [("power_save", 40.0), ("alarm", 40.0)]

    @pytest.mark.parametrize("direction", ["falling", "crossing"])
    @pytest.mark.parametrize("heating_at_10", [0.0, 2.0])
    def test_state_stopped_or_turned_back_on_the_limit_by_a_step_does_not_fire(
        self, monkeypatch: pytest.MonkeyPatch, direction: str, heating_at_10: float
    ) -> None:
        """Stopping or turning the state back on the limit in that step still cancels the crossing."""
        monkeypatch.setattr(Pond.__dict__["freezing"], "direction", direction)
        model = Weather(heating=-2.0, heating_at_10=heating_at_10)
        model.run_until(15.0)
        assert model.pond.temperature == 5.0 * heating_at_10
        assert model.pond.fired == []

    def test_callback_changing_the_rate_then_assigning_the_limit_fires_once(
        self, model: Model
    ) -> None:
        """A crossing put back at the same time by its own callback is not kept."""

        class Heater(Agent):
            temperature = ContinuousState()
            _hot = Threshold(temperature, 30.0, "on_hot", direction="rising")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                # 30 / 0.43 is rounded, so the state reads 29.999999999999996 when
                # the event fires and the doubled rate finds the crossing again
                # at that same time.
                self.temperature = 0.0
                self.temperature_rate = 0.43
                self.fired: list[float] = []

            def on_hot(self) -> None:
                self.fired.append(self.model.time)
                self.temperature_rate *= 2
                self.temperature = 30.0

        heater = Heater(model)
        model.run_until(80.0)
        assert heater.fired == [30.0 / 0.43]
        assert heater.temperature_rate == 0.86

    def test_callback_raising_the_rate_just_short_of_the_limit_fires_once(
        self, model: Model
    ) -> None:
        """A threshold fires at most once at a given time."""

        class Tank(Agent):
            level = ContinuousState()
            _full = Threshold(level, 3.0, "on_full", direction="rising")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.level = 0.0
                self.level_rate = 0.7
                self.fired: list[float] = []

            def on_full(self) -> None:
                # The level reads a hair under 3.0 here, so the faster inflow
                # finds the crossing again a fraction ahead, too small a
                # fraction to move the time.
                self.fired.append(self.model.time)
                self.level_rate = 4.0

        model.run_until(10.0)
        tank = Tank(model)
        model.run_until(20.0)
        assert tank.fired == [pytest.approx(10.0 + 3.0 / 0.7)]


class Tank(Agent):
    """Fill at a settable rate."""

    level = ContinuousState()
    full = Threshold(level, 100, "on_full", "rising")

    def __init__(self, model):
        """Start empty."""
        super().__init__(model)
        self.fired = []
        self.level = 0
        self.level_rate = 2

    def on_full(self):
        """Record the time and level before slowing down."""
        self.fired.append((self.model.time, self.level))
        self.level_rate /= 2


def test_initialization(model):
    """Only assignment starts a trajectory."""

    class Sheep(Agent):
        energy = ContinuousState()

    sheep = Sheep(model)
    for name in ("energy", "energy_rate"):
        with pytest.raises(AttributeError, match="Assign 'energy'"):
            getattr(sheep, name)
    with pytest.raises(AttributeError, match="Assign 'energy'"):
        sheep.energy_rate = -1
    model.run_for(4)
    sheep.energy = 10
    model.run_for(3)
    assert sheep.energy == 10
    sheep.energy_rate = -1
    model.run_for(2)
    assert sheep.energy == 8
    sheep.energy = 20
    model.run_for(1)
    assert sheep.energy == 19


def test_one_float_apart(model):
    """The callback must see the exact limit and never arm a second crossing."""
    model.run_for(1)
    tank = Tank(model)
    tank.full = 1
    tank.level_rate = 3
    model.run_for(100)
    assert tank.fired == [(1 + 1 / 3, 1)]
    assert tank.level_rate == 1.5


@pytest.mark.parametrize("limit_first", [True, False])
def test_auction(model, limit_first):
    """An auction slows down as the clock approaches the best bid."""

    class Clock(Agent):
        price = ContinuousState()
        bid = Threshold(price, None, "sell", "falling")
        sold = None

        def sell(self):
            self.sold = self.model.time

    clock = Clock(model)
    if limit_first:
        clock.bid = 0.4
    clock.price = 1
    if not limit_first:
        with pytest.raises(ValueError, match="Set 'bid' before changing price_rate"):
            clock.price_rate = -0.1
        assert clock.price_rate == 0
        clock.bid = 0.4
    clock.price_rate = -0.1
    model.run_for(5)
    assert clock.price == 0.5
    clock.price_rate = -0.02
    model.run_for(10)
    assert clock.sold == pytest.approx(10)


def test_disarm_and_rearm(model):
    """No crossing fires for a disabled limit or a jump across it."""
    tank = Tank(model)
    tank.full = float("inf")
    model.run_for(60)
    tank.full = 20
    tank.level_rate = -2
    model.run_for(60)
    assert not tank.fired
    tank.level_rate = 2
    model.run_for(11)
    assert tank.fired == [(130, 20)]


def test_removed_agent(model):
    """A pending event cannot wake a removed agent."""
    tank = Tank(model)
    tank.remove()
    model.run_for(60)
    assert not tank.fired


@pytest.mark.parametrize("serialize", [False, True])
def test_independent_copy(model, serialize):
    """Pending events and rate changes belong to the copied model."""
    tank = Tank(model)
    model.run_for(10)
    other = pickle.loads(pickle.dumps(model)) if serialize else copy.deepcopy(model)  # noqa: S301
    clone = next(iter(other.agents))
    clone.full = 40
    clone.level_rate = 4
    model.run_for(60)
    other.run_for(60)
    assert tank.fired == [(50, 100)]
    assert clone.fired == [(15, 40)]


def test_validation(model):
    """Invalid assignments leave the previous crossing intact."""
    tank = Tank(model)
    with pytest.raises(ValueError, match="finite"):
        tank.level_rate = float("inf")
    with pytest.raises(ValueError, match="NaN"):
        tank.full = float("nan")
    with pytest.raises(ValueError, match="direction"):
        Threshold(Tank.level, 0, "on_full", "up")
    model.run_for(60)
    assert tank.fired == [(50, 100)]


def test_rate_name_collision():
    """Reject a declaration that would overwrite a class attribute."""
    with pytest.raises((RuntimeError, AttributeError)) as exc:

        class Clash(Agent):
            energy = ContinuousState()
            energy_rate = 1

    assert "energy_rate" in str(exc.value.__cause__ or exc.value)
