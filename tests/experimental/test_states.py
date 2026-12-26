"""Tests for mesa.experimental.states.state.

Validates piecewise-linear extrapolation, piecewise-quadratic kinematics,
analytical threshold crossing detection, and initialization race condition safety.
"""

from __future__ import annotations

import copy
import math

import pytest

import mesa.experimental.mesa_signals.core as signals_core
from mesa import Agent, Model
from mesa.experimental.mesa_signals import (
    HasEmitters,
    ModelSignals,
    Observable,
    ObservableSignals,
    computed_property,
)
from mesa.experimental.mesa_signals.core import _hashable_signal
from mesa.experimental.states import (
    ContinuousState,
    Threshold,
)


class Tram(Agent, HasEmitters):
    """Mirrors the Tram from demo.py for testing.

    Validates chained continuous states (position' = speed, speed' = acceleration)
    and dynamic threshold limit overrides natively using Observables.
    """

    acceleration = Observable(fallback_value=0.0)
    speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.acceleration)
    position = ContinuousState(fallback_value=0.0, rate=lambda a: a.speed)
    brake_point = Observable(fallback_value=float("inf"))

    _cruise = Threshold(
        state=speed, limit=15.0, callback="start_coasting", direction="rising"
    )
    _brake_point = Threshold(
        state=position, limit=brake_point, callback="brake", direction="rising"
    )
    _stop = Threshold(
        state=speed, limit=0.0, callback="arrive_at_station", direction="falling"
    )

    def __init__(self, model: Model, initial_acceleration: float = 0.0) -> None:
        """Initialize the Tram agent.

        Args:
            model: The Mesa model instance.
            initial_acceleration: The starting acceleration rate.
        """
        super().__init__(model)
        self.acceleration = initial_acceleration
        self.speed = 0.0
        self.position = 0.0
        self.brake_point = float("inf")
        self.coasting_events: list[float] = []
        self.brake_events: list[float] = []
        self.stop_events: list[float] = []

    def depart(self) -> None:
        """Set acceleration to simulate departing a station."""
        self.acceleration = 2.0

    def brake(self) -> None:
        """Set deceleration to simulate applying brakes."""
        self.brake_events.append(self.model.time)
        self.acceleration = -3.0

    def start_coasting(self) -> None:
        """Set acceleration to zero to coast at a constant speed."""
        self.coasting_events.append(self.model.time)
        self.acceleration = 0.0

    def arrive_at_station(self) -> None:
        """Halt the tram upon reaching zero speed."""
        self.stop_events.append(self.model.time)
        self.acceleration = 0.0


class Wolf(Agent, HasEmitters):
    """A simple agent with a constant rate continuous state."""

    energy = ContinuousState(fallback_value=100.0, rate=-1.0)
    starvation = Threshold(state=energy, limit=0.0, callback="die", direction="falling")

    def __init__(self, model: Model, initial_energy: float = 100.0) -> None:
        """Initialize the Wolf agent.

        Args:
            model: The Mesa model instance.
            initial_energy: The starting energy level.
        """
        super().__init__(model)
        self.energy = initial_energy
        self.died_at: float | None = None

    def die(self) -> None:
        """Record death time and remove agent from the model."""
        self.died_at = self.model.time
        self.remove()


class Machine(Agent, HasEmitters):
    """Burns fuel while it runs; subclasses override the watched ``fuel`` state."""

    hours = ContinuousState(fallback_value=0.0, rate=1.0)
    fuel = ContinuousState(fallback_value=12.0, rate=-1.0)
    dry = Threshold(state=fuel, limit=0.0, callback="stop", direction="falling")

    def __init__(self, model: Model, fuel: float | None = None) -> None:
        """Initialize the Machine, assigning ``hours`` before ``fuel``.

        Args:
            model: The Mesa model instance.
            fuel: The starting fuel level, or None to keep the fallback value.
        """
        super().__init__(model)
        self.hours = 0.0
        if fuel is not None:
            self.fuel = fuel
        self.stopped_at: float | None = None

    def stop(self) -> None:
        """Record the time the machine ran dry."""
        self.stopped_at = self.model.time


class ThirstyMachine(Machine):
    """Burns fuel three times as fast as a Machine."""

    fuel = ContinuousState(fallback_value=12.0, rate=-3.0)


class SmallMachine(Machine):
    """Starts with half the fuel of a Machine."""

    fuel = ContinuousState(fallback_value=6.0, rate=-1.0)


class BadRateAgent(Agent, HasEmitters):
    """An agent designed to trigger a genuine AttributeError in a rate lambda."""

    acceleration = Observable(fallback_value=0.0)
    speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.a_cceleration)
    threshold = Threshold(state=speed, limit=10.0, callback="noop")

    def __init__(self, model: Model) -> None:
        """Initialize the BadRateAgent."""
        super().__init__(model)
        self.acceleration = 2.0
        self.speed = 0.0

    def noop(self) -> None:
        """Empty callback."""


class BadRateAgentNoThreshold(Agent, HasEmitters):
    """An agent with a rate bug, but no threshold to force eager evaluation."""

    acceleration = Observable(fallback_value=0.0)
    speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.a_cceleration)

    def __init__(self, model: Model) -> None:
        """Initialize the BadRateAgentNoThreshold."""
        super().__init__(model)
        self.acceleration = 2.0
        self.speed = 0.0


class TramModel(Model):
    """Minimal model for continuous state testing."""

    def __init__(self) -> None:
        """Initialize the model and master clock."""
        super().__init__()


@pytest.fixture
def model() -> TramModel:
    """Provide a fresh TramModel instance for tests."""
    return TramModel()


class TestInitOrderingRace:
    """Validates the handling of observable initialization race conditions."""

    def test_agent_construction_does_not_raise(self, model: TramModel) -> None:
        """Ensure eager rate evaluation during __init__ absorbs missing attributes."""
        tram = Tram(model)
        assert tram.speed == 0.0

    def test_rate_recovers_after_init_completes(self, model: TramModel) -> None:
        """Ensure rate evaluates correctly once initialization is complete."""
        tram = Tram(model, initial_acceleration=1.0)
        assert tram.__class__.speed.get_rate(tram) == 1.0

    def test_threshold_projects_correctly_with_nonzero_initial_rate(
        self, model: TramModel
    ) -> None:
        """Ensure crossing time is correct despite the initialization race absorption."""
        tram = Tram(model, initial_acceleration=1.0)
        assert tram._cruise == pytest.approx(15.0)

    def test_multiple_agents_each_survive_construction(self, model: TramModel) -> None:
        """Ensure racing condition absorption works cleanly across multiple agent instantiations."""
        trams = [Tram(model, initial_acceleration=float(i)) for i in range(4)]
        for i, tram in enumerate(trams):
            assert tram.speed == 0.0
            rate = tram.__class__.speed.get_rate(tram)
            assert rate == float(i)


class TestGenuineRateBugsStillRaise:
    """Validates that real user errors in rate functions are not swallowed."""

    def test_typo_raises_during_eager_bind(self, model: TramModel) -> None:
        """Ensure real attribute errors crash eager evaluations correctly."""
        with pytest.raises(AttributeError):
            BadRateAgent(model)

    def test_typo_error_message_mentions_missing_attribute(
        self, model: TramModel
    ) -> None:
        """Ensure error messages surface the correct misspelled attribute."""
        with pytest.raises(AttributeError) as exc_info:
            BadRateAgent(model)
        assert "a_cceleration" in str(exc_info.value)

    def test_typo_raises_without_a_threshold(self, model: TramModel) -> None:
        """A bad rate raises where the state is first assigned, naming the attribute."""
        with pytest.raises(AttributeError, match="a_cceleration"):
            BadRateAgentNoThreshold(model)


class TestChainedExtrapolationWithoutThreshold:
    """A chained state must extrapolate correctly with no Threshold watching it."""

    @staticmethod
    def _mover(threshold_on: str | None):
        """Build a position/speed/accel agent, optionally with a Threshold."""
        namespace: dict = {
            "accel": Observable(fallback_value=0.0),
            "speed": ContinuousState(fallback_value=0.0, rate=lambda a: a.accel),
        }
        namespace["position"] = ContinuousState(
            fallback_value=0.0, rate=lambda a: a.speed
        )
        if threshold_on is not None:
            namespace["_never"] = Threshold(
                state=namespace[threshold_on],
                limit=1e9,
                callback="noop",
                direction="rising",
            )

        def _noop(self):
            pass

        def _init(self, model):
            Agent.__init__(self, model)

        namespace["noop"] = _noop
        namespace["__init__"] = _init
        return type("Mover", (Agent, HasEmitters), namespace)

    @pytest.mark.parametrize("threshold_on", [None, "speed", "position"])
    def test_extrapolation_does_not_depend_on_a_threshold(self, threshold_on) -> None:
        """Position is 0.5 * a * t**2 whether or not a Threshold is declared (#3987)."""
        model = Model(rng=1)
        mover = self._mover(threshold_on)(model)
        mover.accel, mover.speed, mover.position = 2.0, 0.0, 0.0

        model.run_for(2.0)

        assert mover.position == pytest.approx(0.5 * 2.0 * 2.0**2)
        assert mover.speed == pytest.approx(2.0 * 2.0)

    @pytest.mark.parametrize("threshold_on", [None, "position"])
    def test_reassigning_a_state_keeps_the_speed_it_has_at_that_moment(
        self, threshold_on
    ) -> None:
        """Resetting position mid-run carries on at the speed reached by then."""
        model = Model(rng=1)
        mover = self._mover(threshold_on)(model)
        mover.accel, mover.speed, mover.position = 2.0, 0.0, 0.0
        model.run_for(3.0)

        mover.position = 100.0
        model.run_for(2.0)

        assert mover.position == pytest.approx(100.0 + 6.0 * 2.0 + 0.5 * 2.0 * 2.0**2)

    @pytest.mark.parametrize("threshold_on", [None, "speed", "position"])
    def test_reassigning_the_upstream_state_changes_the_downstream_trajectory(
        self, threshold_on
    ) -> None:
        """Resetting speed mid-run changes how position carries on from there."""
        model = Model(rng=1)
        mover = self._mover(threshold_on)(model)
        mover.accel, mover.speed, mover.position = 2.0, 0.0, 0.0
        model.run_for(1.0)

        mover.speed = 10.0
        model.run_for(1.0)

        # position at t=1 is 1; then 10 * 1 + 0.5 * 2 * 1**2 more
        assert mover.position == pytest.approx(12.0)


class TestContinuousStateExtrapolation:
    """Validates piecewise-linear and piecewise-quadratic trajectory logic."""

    def test_constant_rate_extrapolates_linearly(self, model: TramModel) -> None:
        """Ensure unchained states use 1st order extrapolation."""
        wolf = Wolf(model)
        assert wolf.energy == pytest.approx(100.0)
        model.run_until(10.0)
        assert wolf.energy == pytest.approx(90.0)
        model.run_until(30.0)
        assert wolf.energy == pytest.approx(70.0)

    def test_chained_rate_extrapolates_quadratically(self, model: TramModel) -> None:
        """Ensure chained states use 2nd order extrapolation (position = 0.5 * a * t^2)."""
        tram = Tram(model)
        tram.depart()  # acceleration = 2.0
        model.run_until(5.0)
        assert tram.speed == pytest.approx(10.0)  # v = 2 * 5
        assert tram.position == pytest.approx(25.0)  # p = 0.5 * 2 * 25

    def test_trajectory_continuous_across_rate_change(self, model: TramModel) -> None:
        """Ensure snapping the baseline prevents discontinuity in mathematical values."""
        tram = Tram(model)
        tram.depart()
        model.run_until(3.0)
        pos_before = tram.position
        tram.acceleration = 0.0  # rate changes here
        pos_immediately_after = tram.position
        assert pos_immediately_after == pytest.approx(pos_before)


class Pond(Agent, HasEmitters):
    """Warms or cools at a settable rate and records when it reaches 0 degrees."""

    heating = Observable(fallback_value=0.0)
    temperature = ContinuousState(fallback_value=0.0, rate=lambda a: a.heating)
    freezing = Threshold(state=temperature, limit=0.0, callback="on_freezing")

    def __init__(self, model: Model, temperature: float, heating: float) -> None:
        """Start at the given temperature, changing at the given rate."""
        super().__init__(model)
        self.heating = heating
        self.temperature = temperature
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
            self.pond.heating = self.heating_at_10


class TestThresholdCrossing:
    """Validates analytical intersection solving for thresholds."""

    def test_constant_rate_threshold_fires_at_correct_time(
        self, model: TramModel
    ) -> None:
        """Ensure pure linear intersections are calculated accurately."""
        wolf = Wolf(model)
        model.run_until(150.0)
        assert wolf.died_at == pytest.approx(100.0)
        assert wolf not in model.agents

    def test_quadratic_threshold_fires_at_correct_time(self, model: TramModel) -> None:
        """Ensure parabolic intersections (acceleration) are solved exactly."""
        tram = Tram(model)
        tram.brake_point = 25.0
        tram.depart()  # acc = 2.0
        model.run_until(10.0)

        # 0.5 * 2 * t^2 = 25 -> t = 5.0
        assert tram.brake_events == [pytest.approx(5.0)]

    def test_rising_threshold_ignored_while_rate_is_negative(
        self, model: TramModel
    ) -> None:
        """Ensure rising thresholds are blind to decreasing states."""
        tram = Tram(model)
        tram.brake()
        model.run_until(10.0)
        assert tram.coasting_events == []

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
        self, model: TramModel
    ) -> None:
        """Two thresholds due together both fire when the first callback changes the rate."""

        class Robot(Agent, HasEmitters):
            power = Observable(fallback_value=0.0)
            battery = ContinuousState(fallback_value=100.0, rate=lambda a: a.power)
            _save = Threshold(battery, 20.0, "power_save", direction="falling")
            _alarm = Threshold(battery, 20.0, "alarm", direction="falling")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.power = -2.0
                self.battery = 100.0
                self.fired: list[tuple[str, float]] = []

            def power_save(self) -> None:
                self.fired.append(("power_save", self.model.time))
                self.power = -1.0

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
        self, model: TramModel
    ) -> None:
        """A crossing put back at the same time by its own callback is not kept."""

        class Heater(Agent, HasEmitters):
            power = Observable(fallback_value=0.0)
            temperature = ContinuousState(fallback_value=0.0, rate=lambda a: a.power)
            _hot = Threshold(temperature, 30.0, "on_hot", direction="rising")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                # 30 / 0.43 is rounded, so the state reads 29.999999999999996 when
                # the event fires and the doubled rate finds the crossing again
                # at that same time.
                self.power = 0.43
                self.temperature = 0.0
                self.fired: list[float] = []

            def on_hot(self) -> None:
                self.fired.append(self.model.time)
                self.power = 2.0 * self.power
                self.temperature = 30.0

        heater = Heater(model)
        model.run_until(80.0)
        assert heater.fired == [30.0 / 0.43]
        assert heater.power == 0.86

    def test_callback_raising_the_rate_just_short_of_the_limit_fires_once(
        self, model: TramModel
    ) -> None:
        """A threshold fires at most once at a given time."""

        class Tank(Agent, HasEmitters):
            inflow = Observable(fallback_value=0.0)
            level = ContinuousState(fallback_value=0.0, rate=lambda a: a.inflow)
            _full = Threshold(level, 3.0, "on_full", direction="rising")

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.inflow = 0.7
                self.level = 0.0
                self.fired: list[float] = []

            def on_full(self) -> None:
                # The level reads a hair under 3.0 here, so the faster inflow
                # finds the crossing again a fraction ahead, too small a
                # fraction to move the time.
                self.fired.append(self.model.time)
                self.inflow = 4.0

        model.run_until(10.0)
        tank = Tank(model)
        model.run_until(20.0)
        assert tank.fired == [pytest.approx(10.0 + 3.0 / 0.7)]

    def test_tangent_touch_rejection(self, model: TramModel) -> None:
        """Ensure tangent trajectories that don't pass the boundary are rejected."""
        tram = Tram(model)
        tram.speed = 10.0
        tram.position = 0.0
        tram.brake_point = 25.0

        # Distance to stop: v^2 / 2a = 100 / 4 = 25.
        # Tram will exactly touch 25.0 as speed hits 0.0, then reverse.
        tram.acceleration = -2.0
        model.run_until(10.0)

        # Because direction='rising' requires strictly positive velocity
        # crossing the threshold, the v_cross == 0 tangent touch must not fire.
        assert tram.brake_events == []

    def test_dynamic_limit_rearming(self, model: TramModel) -> None:
        """Ensure setting a declarative limit properly recalculates and arms the threshold."""
        tram = Tram(model)
        tram.brake_point = 25.0
        tram.depart()
        model.run_until(10.0)
        assert len(tram.brake_events) == 1

        # Change limit to 100.0 and re-accelerate
        tram.brake_point = 100.0
        tram.speed = 0.0
        tram.position = 25.0
        tram.depart()
        model.run_until(20.0)

        assert len(tram.brake_events) == 2

        # The tram accelerates for 7.5s (hitting 15 m/s cruise speed at position 81.25),
        # then coasts the remaining 18.75m at 15 m/s, taking exactly 1.25s.
        # Total crossing time = 10.0 (start) + 7.5 (accelerating) + 1.25 (coasting) = 18.75
        assert tram.brake_events[1] == pytest.approx(18.75)

    def test_limit_change_mid_acceleration_uses_current_rate(
        self, model: TramModel
    ) -> None:
        """A limit rewritten while the state accelerates must project from the current rate.

        current_rate is cached at the trajectory's base time. Solving the crossing
        from the current value with that stale rate projects too late (here t=4.0
        instead of 1 + sqrt(10) - 1), and a later rate change can then disarm the
        threshold entirely because the limit is already behind the state.
        """
        tram = Tram(model)
        tram.depart()  # acceleration 2.0: position(t) = t^2, speed(t) = 2t
        model.run_until(1.0)  # position 1.0, speed 2.0

        tram.brake_point = 10.0
        model.run_until(10.0)

        # 1.0 + 2.0 t + 0.5 * 2.0 t^2 = 10.0  ->  t = -1 + sqrt(10), from t = 1.0
        assert tram.brake_events == [pytest.approx(math.sqrt(10.0))]

    def test_quadratic_callback_rate_change_does_not_refire_on_float_undershoot(
        self, model: TramModel
    ) -> None:
        """A callback changing acceleration must not re-fire when position undershoots limit by 1 ULP."""
        tram = Tram(model)
        # math.sqrt(3.0) ** 2 == 2.9999999999999996 < 3.0 in float64.
        tram.brake_point = 3.0
        tram.depart()  # acceleration = 2.0
        model.run_until(5.0)

        assert tram.brake_events == [pytest.approx(math.sqrt(3.0))]

    @pytest.mark.parametrize(
        ("start", "speed", "limit", "direction", "accel"),
        [
            (0.0, 1.0, 100.0, "rising", 1e-18),
            (0.0, 1.0, 100.0, "rising", 1e-17),
            (0.0, 1.0, 100.0, "rising", 3e-17),
            (0.0, 1.0, 100.0, "rising", -1e-17),
            (100.0, -1.0, 0.0, "falling", -1e-18),
            (100.0, -1.0, 0.0, "falling", 1e-17),
        ],
    )
    def test_tiny_acceleration_avoids_quadratic_cancellation(
        self,
        start: float,
        speed: float,
        limit: float,
        direction: str,
        accel: float,
    ) -> None:
        """Citardauq's formula avoids catastrophic cancellation when |4*qa*qc| << qb^2."""

        class Car(Agent, HasEmitters):
            accel = Observable(fallback_value=0.0)
            speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.accel)
            position = ContinuousState(fallback_value=start, rate=lambda a: a.speed)
            arrive = Threshold(
                state=position, limit=limit, callback="arrived", direction=direction
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.events: list[float] = []

            def arrived(self) -> None:
                self.events.append(self.model.time)

        model = Model()
        car = Car(model)
        car.position = start
        car.speed = speed
        car.accel = accel
        model.run_until(300.0)

        distance = limit - start
        # Exact cancellation-free root: t = 2*d / (v + sign(v)*sqrt(v^2 + 2*a*d)).
        sign = 1.0 if speed >= 0.0 else -1.0
        expected = (2.0 * distance) / (
            speed + sign * math.sqrt(speed**2 + 2.0 * accel * distance)
        )
        assert car.events == [pytest.approx(expected)]

    @pytest.mark.parametrize(
        ("limit", "expected"),
        [
            (9.0, [1.0, 9.0]),
            (10.0, [5.0 - math.sqrt(15.0), 5.0 + math.sqrt(15.0)]),
        ],
    )
    def test_crossing_threshold_reschedules_second_quadratic_crossing(
        self, limit: float, expected: list[float]
    ) -> None:
        """A non-mutating callback on a parabolic trajectory must still catch the return crossing."""

        class Ball(Agent, HasEmitters):
            velocity = ContinuousState(fallback_value=10.0, rate=-2.0)
            height = ContinuousState(fallback_value=0.0, rate=lambda a: a.velocity)
            pass_limit = Threshold(
                state=height, limit=limit, callback="record", direction="crossing"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.velocity = 10.0
                self.height = 0.0
                self.events: list[float] = []

            def record(self) -> None:
                self.events.append(self.model.time)

        model = Model()
        ball = Ball(model)
        model.run_until(12.0)

        assert ball.events == [pytest.approx(t) for t in expected]
        # Verify the parabolic trajectory remains intact after both crossings.
        assert ball.height == pytest.approx(10.0 * 12.0 - 12.0**2)

    def test_crossing_callback_mutating_rate_fires_once_and_catches_return_crossing(
        self,
    ) -> None:
        """Changing acceleration mid-callback on a crossing threshold skips t=0 and catches the return."""

        class CrossingTram(Agent, HasEmitters):
            acceleration = Observable(fallback_value=0.0)
            speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.acceleration)
            position = ContinuousState(fallback_value=0.0, rate=lambda a: a.speed)
            marker = Threshold(
                state=position, limit=3.0, callback="on_marker", direction="crossing"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.acceleration = 2.0
                self.speed = 0.0
                self.position = 0.0
                self.events: list[float] = []

            def on_marker(self) -> None:
                self.events.append(self.model.time)
                if len(self.events) == 1:
                    self.acceleration = -3.0

        model = Model()
        tram = CrossingTram(model)
        model.run_until(10.0)

        t1 = math.sqrt(3.0)
        # At t1, speed is 2*t1 and acceleration becomes -3.0 -> return crossing after dt = 2*(2*t1)/3.
        t2 = t1 + (4.0 * t1) / 3.0
        assert tram.events == [pytest.approx(t1), pytest.approx(t2)]

    def test_crossing_callback_reversing_velocity_on_overshoot_does_not_refire(
        self,
    ) -> None:
        """Reversing velocity at a float-overshoot crossing must not immediately re-fire."""

        class BounceAgent(Agent, HasEmitters):
            acceleration = Observable(fallback_value=0.0)
            speed = ContinuousState(fallback_value=0.0, rate=lambda a: a.acceleration)
            position = ContinuousState(fallback_value=0.0, rate=lambda a: a.speed)
            wall = Threshold(
                state=position, limit=10.0, callback="bounce", direction="crossing"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.acceleration = 2.0
                self.speed = 0.0
                self.position = 0.0
                self.events: list[float] = []

            def bounce(self) -> None:
                self.events.append(self.model.time)
                if len(self.events) > 5:
                    raise RuntimeError("Unexpected bounce refire loop")
                self.acceleration = 0.0
                self.speed = -self.speed

        model = Model()
        agent = BounceAgent(model)
        # math.sqrt(10.0) ** 2 == 10.000000000000002 > 10.0 in float64.
        model.run_until(10.0)

        assert agent.events == [pytest.approx(math.sqrt(10.0))]

    @pytest.mark.parametrize(
        ("start", "rate", "accel", "limit", "expected_time"),
        [
            (1e6 - 1e-10, 1e-11, 0.0, 1e6, (1e6 - (1e6 - 1e-10)) / 1e-11),
            (
                1e6 - 1e-10,
                0.0,
                1e-12,
                1e6,
                math.sqrt(2.0 * (1e6 - (1e6 - 1e-10)) / 1e-12),
            ),
            (math.nextafter(1.0, 0.0), 1.0, 0.0, 1.0, 1.0 - math.nextafter(1.0, 0.0)),
        ],
        ids=["slow_linear_near_1e6", "slow_quadratic_near_1e6", "one_ulp_below_1"],
    )
    def test_near_limit_approaching_threshold_still_fires(
        self,
        start: float,
        rate: float,
        accel: float,
        limit: float,
        expected_time: float,
    ) -> None:
        """Starting within 1 ULP of limit while moving toward it must still fire."""

        class ApproachAgent(Agent, HasEmitters):
            velocity = ContinuousState(fallback_value=rate, rate=accel)
            position = ContinuousState(fallback_value=start, rate=lambda a: a.velocity)
            hit = Threshold(
                state=position, limit=limit, callback="on_hit", direction="rising"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.velocity = rate
                self.position = start
                self.fired: list[float] = []

            def on_hit(self) -> None:
                self.fired.append(self.model.time)

        model = Model()
        agent = ApproachAgent(model)
        model.run_until(expected_time + 1.0)

        assert agent.fired == [pytest.approx(expected_time)]

    def test_nonzero_start_callback_rate_increase_does_not_refire_at_same_time(
        self,
    ) -> None:
        """Increasing rate mid-callback must not reschedule at the current timestamp."""

        class TankAgent(Agent, HasEmitters):
            inflow = Observable(fallback_value=0.0)
            level = ContinuousState(fallback_value=0.0, rate=lambda a: a.inflow)
            full = Threshold(
                state=level, limit=3.0, callback="on_full", direction="rising"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.inflow = 0.7
                self.level = 0.0
                self.fired: list[float] = []

            def on_full(self) -> None:
                self.fired.append(self.model.time)
                if len(self.fired) < 5:
                    self.inflow = 4.0

        model = Model()
        model.run_for(10.0)
        tank = TankAgent(model)
        model.run_for(5.0)

        assert tank.fired == [pytest.approx(10.0 + 3.0 / 0.7)]

    def test_crossing_removed_in_callback_does_not_reschedule_second_crossing(
        self,
    ) -> None:
        """Removing the agent during the first crossing must not schedule the return crossing."""

        class OneShotBall(Agent, HasEmitters):
            velocity = ContinuousState(fallback_value=10.0, rate=-2.0)
            height = ContinuousState(fallback_value=0.0, rate=lambda a: a.velocity)
            pass_nine = Threshold(
                state=height, limit=9.0, callback="on_pass", direction="crossing"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.velocity = 10.0
                self.height = 0.0
                self.events: list[float] = []

            def on_pass(self) -> None:
                self.events.append(self.model.time)
                self.remove()

        model = Model()
        ball = OneShotBall(model)
        model.run_until(12.0)

        assert ball.events == [pytest.approx(1.0)]
        assert vars(ball)["_pass_nine_event"] is None


class TestDemoIntegration:
    """Validates the full piecewise hybrid kinematics system end-to-end."""

    def test_demo_scenario_end_to_end(self, model: TramModel) -> None:
        """Recreates the exact demo.py kinematics route and checks timing."""
        tram = Tram(model)

        # Route logic
        tram.brake_point = 162.50  # 200 - 37.5 braking distance
        tram.depart()

        model.run_until(20.0)

        # 1. Cruise limit reached at 7.5s (15.0 / 2.0)
        assert tram.coasting_events == [pytest.approx(7.5)]

        # 2. Brake limit (162.50) reached.
        # Accel phase pos = 56.25. Coasting distance = 162.50 - 56.25 = 106.25.
        # Coasting time = 106.25 / 15.0 = 7.0833s.
        # Total time = 7.5 + 7.0833 = 14.5833s.
        assert tram.brake_events == [pytest.approx(14.583333333333334)]

        # 3. Stop limit (0.0) reached.
        # Braking time = 15.0 / 3.0 = 5.0s.
        # Total time = 14.5833 + 5.0 = 19.5833s.
        assert tram.stop_events == [pytest.approx(19.583333333333334)]

        # Ensure final mathematical state is accurate
        assert tram.speed == pytest.approx(0.0)
        assert tram.position == pytest.approx(200.0)


class TestNamespaceCollision:
    """Validates the shadow rate attribute guard in ContinuousState.__set_name__."""

    def test_colliding_class_attribute_raises(self) -> None:
        """Ensure a pre-existing `<name>_rate` attribute is rejected."""
        with pytest.raises(AttributeError, match="Namespace collision"):

            class Colliding(Agent, HasEmitters):
                speed_rate = 1.0
                speed = ContinuousState(fallback_value=0.0, rate=1.0)

    def test_colliding_slot_raises(self) -> None:
        """Ensure the guard inspects __slots__ as well as the class dict."""
        with pytest.raises(AttributeError, match="Namespace collision"):

            class SlottedColliding(Agent, HasEmitters):
                __slots__ = ("speed_rate",)

                speed = ContinuousState(fallback_value=0.0, rate=1.0)

    def test_colliding_instance_attribute_raises(self, model: TramModel) -> None:
        """Ensure assigning `self.<name>_rate` in `__init__` is rejected."""

        class Draining(Agent, HasEmitters):
            energy = ContinuousState(fallback_value=100.0, rate=lambda a: a.energy_rate)

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.energy_rate = -1.0

        with pytest.raises(
            AttributeError,
            match="Namespace collision: 'energy_rate' is a reserved shadow attribute",
        ):
            Draining(model)

    def test_colliding_assignment_with_constant_rate_raises(
        self, model: TramModel
    ) -> None:
        """Ensure assigning `<name>_rate` is rejected and stores nothing."""
        wolf = Wolf(model)

        with pytest.raises(
            AttributeError,
            match="Namespace collision: 'energy_rate' is a reserved shadow attribute",
        ):
            wolf.energy_rate = -2.0

        assert "_energy_rate" not in vars(wolf)
        assert type(wolf).energy.get_rate(wolf) == -1.0

    def test_colliding_inherited_attribute_raises(self) -> None:
        """Ensure a `<name>_rate` attribute inherited from a base class is rejected."""

        class Animal(Agent, HasEmitters):
            energy_rate = -1.0

        with pytest.raises(
            AttributeError,
            match="Namespace collision: 'energy_rate' is a reserved shadow attribute",
        ):

            class Sheep(Animal):
                energy = ContinuousState(
                    fallback_value=100.0, rate=lambda a: a.energy_rate
                )

    def test_overriding_a_state_in_a_subclass_is_not_a_collision(
        self, model: TramModel
    ) -> None:
        """Ensure a subclass can redeclare a ContinuousState of the same name."""

        class Walker(Agent, HasEmitters):
            position = ContinuousState(fallback_value=0.0, rate=1.0)

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.position = 0.0

        class Runner(Walker):
            pace = Observable(fallback_value=3.0)
            position = ContinuousState(fallback_value=0.0, rate=lambda a: a.pace)

        runner = Runner(model)
        model.run_for(2.0)
        assert runner.position == pytest.approx(6.0)

        runner.pace = 5.0
        model.run_for(2.0)
        assert runner.position == pytest.approx(16.0)

    def test_rate_change_is_still_signalled_as_name_rate(
        self, model: TramModel
    ) -> None:
        """Ensure `<name>_rate` still names the CHANGED signal of the rate."""

        class Runner(Agent, HasEmitters):
            pace = Observable(fallback_value=3.0)
            position = ContinuousState(fallback_value=0.0, rate=lambda a: a.pace)

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.position = 0.0

        assert ObservableSignals.CHANGED in set(Runner.observables["position_rate"])

        runner = Runner(model)
        received = []

        def on_rate_change(message) -> None:
            received.append((message.name, message.signal_type))

        runner.observe("position_rate", ObservableSignals.CHANGED, on_rate_change)
        runner.pace = 5.0

        assert received == [("position_rate", ObservableSignals.CHANGED)]


class TestRateResolutionFailures:
    """Validates which AttributeErrors are absorbed as init races and which propagate."""

    def test_unassigned_observable_is_absorbed_as_at_rest(
        self, model: TramModel
    ) -> None:
        """Ensure a rate reading a not-yet-assigned Observable resolves to 0.0."""
        tram = Tram(model, initial_acceleration=2.0)
        descriptor = type(tram).speed

        # Reproduce the window during __init__ where the backing store is absent.
        del tram._acceleration
        descriptor._get_state(tram)["rate_computed"].is_dirty = True

        assert descriptor.get_rate(tram) == 0.0

    def test_missing_private_non_observable_is_not_a_race(
        self, model: TramModel
    ) -> None:
        """Ensure a private name that is not an Observable is not absorbed."""
        tram = Tram(model)
        descriptor = type(tram).speed

        assert not descriptor._is_uninitialized_observable_race(
            tram, AttributeError("no attribute '_ghost'", name="_ghost")
        )


class TestCyclicalDependency:
    """Validates cycle detection when a computation writes the state it reads."""

    def test_write_from_dependent_computation_raises(
        self, model: TramModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ensure assigning a state that the active computation depends on raises."""
        tram = Tram(model)
        computed = type(tram).position._get_state(tram)["rate_computed"]

        # Stand in for being inside an evaluation that has already read position.
        monkeypatch.setattr(
            signals_core,
            "_EVALUATIONS",
            [(computed, {_hashable_signal(tram, "position")}, True)],
        )
        with pytest.raises(ValueError, match="Cyclical dependency"):
            tram.position = 1.0

    def test_chained_states_read_inside_a_computed_property(
        self, model: TramModel
    ) -> None:
        """Rates evaluated inside another computation are not mistaken for cycles."""

        class Reporter(Tram):
            @computed_property
            def distance_left(self) -> float:
                # reading position evaluates its rate, which reads speed, which
                # evaluates the rate of speed
                return 100.0 - self.position

        tram = Reporter(model, initial_acceleration=1.0)
        model.run_for(4)
        assert tram.distance_left == pytest.approx(92.0)
        tram.acceleration = 0.0
        model.run_for(1)
        assert tram.distance_left == pytest.approx(88.0)

    def test_computed_property_writes_a_state_twice(self, model: TramModel) -> None:
        """A computation may write a state twice while the state has a subscriber."""

        class Battery(Agent, HasEmitters):
            charge = ContinuousState(fallback_value=10.0, rate=-1.0)

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.changes = []
                self.observe("charge", ObservableSignals.CHANGED, self.record_change)

            def record_change(self, signal) -> None:
                self.changes.append(signal.additional_kwargs["new"])

            @computed_property
            def recharged(self) -> float:
                self.charge = 5.0
                self.charge = 8.0
                return self.charge

        battery = Battery(model)
        assert battery.recharged == 8.0
        assert battery.changes == [5.0, 8.0]


class TestThresholdRemoval:
    """Tests for removing an agent with a pending Threshold."""

    def test_removed_agent_does_not_trigger(self):
        """A removed wolf doesn't starve later, even while it is still referenced."""
        model = Model()
        wolf = Wolf(model, initial_energy=10.0)
        model.run_until(3)
        wolf.remove()
        model.run_until(20)
        assert wolf.died_at is None


class TestThresholdBinding:
    """Validates the threshold binding lifecycle and class-level registration."""

    def test_bind_is_idempotent(self, model: TramModel) -> None:
        """Ensure re-binding an already-bound threshold leaves the projection intact."""
        tram = Tram(model)
        tram.brake_point = 50.0
        tram.depart()
        projected = tram._brake_point

        type(tram)._brake_point.bind(tram)

        assert tram._brake_point == projected

    def test_registration_is_idempotent(self) -> None:
        """Ensure re-running __set_name__ does not duplicate the registry entry."""
        Tram.__dict__["_cruise"].__set_name__(Tram, "_cruise")

        assert Tram._continuous_thresholds.count("_cruise") == 1

    def test_inherited_threshold_uses_the_rate_a_subclass_overrides(
        self, model: TramModel
    ) -> None:
        """A subclass's rate applies even when another state is assigned first."""
        machine = ThirstyMachine(model, fuel=12.0)

        assert ThirstyMachine.fuel.get_rate(machine) == -3.0
        assert machine.dry == 4.0

        model.run_until(2.0)
        assert machine.fuel == 6.0

        model.run_until(20.0)
        assert machine.stopped_at == 4.0

    def test_inherited_threshold_uses_the_fallback_a_subclass_overrides(
        self, model: TramModel
    ) -> None:
        """A subclass's fallback value applies when the state is never assigned."""
        machine = SmallMachine(model)

        assert machine.fuel == 6.0
        assert machine.dry == 6.0

    def test_replacing_a_watched_state_with_something_else_raises(
        self, model: TramModel
    ) -> None:
        """A subclass cannot replace a watched state with something that is not a ContinuousState."""

        class Gauge(Machine):
            fuel = Observable(fallback_value=12.0)

        with pytest.raises(
            TypeError,
            match="Threshold 'dry' watches the ContinuousState 'fuel', but Gauge "
            "has no ContinuousState named 'fuel'",
        ):
            Gauge(model)

    def test_inherited_threshold_uses_the_limit_a_subclass_overrides(
        self, model: TramModel
    ) -> None:
        """An inherited Threshold reads the limit Observable the subclass declares."""

        class Tank(Machine):
            reserve = Observable(fallback_value=2.0)
            low = Threshold(
                state=Machine.fuel, limit=reserve, callback="stop", direction="falling"
            )

        class CautiousTank(Tank):
            reserve = Observable(fallback_value=4.0)

        assert Tank(model).low == 10.0
        assert CautiousTank(model).low == 8.0

    def test_replacing_a_limit_with_something_else_raises(
        self, model: TramModel
    ) -> None:
        """A subclass cannot replace a limit Observable with something that is not one."""

        class Tank(Machine):
            reserve = Observable(fallback_value=2.0)
            low = Threshold(
                state=Machine.fuel, limit=reserve, callback="stop", direction="falling"
            )

        class FixedTank(Tank):
            reserve = 4.0

        with pytest.raises(
            TypeError,
            match="Threshold 'low' takes its limit from the Observable 'reserve', "
            "but FixedTank has no Observable named 'reserve'",
        ):
            FixedTank(model)

    def test_threshold_binding_does_not_replace_continuous_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Threshold binding must reuse the state created during initialization."""

        class DynamicAgent(Agent, HasEmitters):
            drain_factor = Observable(fallback_value=1.0)
            energy = ContinuousState(
                fallback_value=100.0,
                rate=lambda agent: -agent.drain_factor,
            )
            low_energy = Threshold(
                state=energy,
                limit=20.0,
                callback="on_low_energy",
                direction="falling",
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.drain_factor = 1.0
                self.energy = 100.0
                self.triggered = False

            def on_low_energy(self) -> None:
                self.triggered = True

        descriptor = DynamicAgent.energy
        original_get_state = descriptor._get_state
        returned_states: list[dict] = []

        def recording_get_state(instance):
            state = original_get_state(instance)
            returned_states.append(state)
            return state

        monkeypatch.setattr(descriptor, "_get_state", recording_get_state)

        model = Model(rng=42)
        agent = DynamicAgent(model)
        final_state = getattr(agent, descriptor.private_state_name)

        assert returned_states
        assert all(state is final_state for state in returned_states), (
            "Re-entrant threshold binding created a state dictionary that was "
            "later replaced."
        )
        assert len(agent.subscribers[("energy_rate", ObservableSignals.CHANGED)]) == 1

        model.run_until(100.0)
        assert agent.triggered


class TestThresholdDirection:
    """Validates that a Threshold only accepts the documented directions."""

    @pytest.mark.parametrize("direction", ["up", "Rising", "rise", ""])
    def test_unknown_direction_raises(self, direction: str) -> None:
        """Ensure a misspelt direction is rejected where the Threshold is declared."""
        level = ContinuousState(fallback_value=0.0, rate=1.0)

        with pytest.raises(
            ValueError,
            match=f"direction must be 'rising', 'falling' or 'crossing', got {direction!r}",
        ):
            Threshold(state=level, limit=3.0, callback="on_full", direction=direction)


class TestApexRejection:
    """Validates that a tangent apex is rejected under the 'crossing' direction."""

    def test_crossing_direction_rejects_tangent(
        self, model: TramModel, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ensure a trajectory that only touches the limit never fires."""
        monkeypatch.setattr(Tram.__dict__["_brake_point"], "direction", "crossing")
        tram = Tram(model)

        # Arms a linear crossing at t=2.5, then re-solves to a tangent touch:
        # position peaks at exactly 25.0 at t=5.0 with zero velocity.
        tram.brake_point = 25.0
        tram.speed = 10.0
        tram.acceleration = -2.0

        model.run_until(5.0)
        assert tram.position == pytest.approx(25.0)

        model.run_until(10.0)
        assert tram.brake_events == []

    def test_infinite_limit_does_not_schedule_event(self, model: TramModel) -> None:
        """Thresholds with infinite limits should mark never-crosses cleanly."""
        tram = Tram(model, initial_acceleration=2.0)
        assert math.isinf(tram._brake_point)
        assert vars(tram)["__brake_point_event"] is None

        tram.brake_point = 100.0
        assert math.isfinite(tram._brake_point)
        assert vars(tram)["__brake_point_event"] is not None

        tram.brake_point = float("inf")
        assert math.isinf(tram._brake_point)
        assert vars(tram)["__brake_point_event"] is None

        # When model.time + time_to_cross overflows float64, mark as never-crosses.
        overflow_model = TramModel()
        overflow_model._set_time(1e308)
        overflow_tram = Tram(overflow_model)
        overflow_tram.speed = 1.0
        overflow_tram.brake_point = 1e308
        assert math.isinf(vars(overflow_tram)["__brake_point_projected_time"])
        assert vars(overflow_tram)["__brake_point_event"] is None


class Tank(Agent, HasEmitters):
    """Fills at a constant rate and records when it reaches its capacity."""

    level = ContinuousState(fallback_value=0.0, rate=2.0)
    cap = Observable(fallback_value=100.0)
    full = Threshold(state=level, limit=cap, callback="on_full", direction="rising")

    def __init__(self, model):
        """Start empty and arm the threshold."""
        super().__init__(model)
        self.fired = []
        _ = self.level

    def on_full(self):
        """Record the time the tank filled up."""
        self.fired.append(self.model.time)


class TestDeepcopy:
    """A deep-copied model's thresholds act on the copied agents."""

    def test_copy_threshold_fires_on_copy(self):
        """Changing only the copy's limit moves only the copy's crossing."""
        model = Model(rng=1)
        tank = Tank(model)
        model.run_for(10)

        copied = copy.deepcopy(model)
        tank_copy = next(iter(copied.agents))
        tank_copy.cap = 40.0

        model.run_for(60)
        copied.run_for(60)

        assert tank.fired == [50.0]
        assert tank_copy.fired == [20.0]

    def test_copy_rate_change_updates_copy(self):
        """Changing only the copy's rate updates only the copy's trajectory."""

        class Reservoir(Agent, HasEmitters):
            inflow = Observable(fallback_value=1.0)
            level = ContinuousState(fallback_value=0.0, rate=lambda self: self.inflow)

            def __init__(self, model):
                super().__init__(model)
                _ = self.level

        model = Model(rng=1)
        reservoir = Reservoir(model)
        model.run_for(10)

        copied = copy.deepcopy(model)
        reservoir_copy = next(iter(copied.agents))
        reservoir_copy.inflow = 3.0

        model.run_for(10)
        copied.run_for(10)

        assert reservoir.level == pytest.approx(20.0)
        assert reservoir_copy.level == pytest.approx(40.0)

    def test_copy_reschedules_second_quadratic_crossing(self) -> None:
        """A deep-copied agent between two parabolic crossings catches the return crossing."""

        class Ball(Agent, HasEmitters):
            velocity = ContinuousState(fallback_value=10.0, rate=-2.0)
            height = ContinuousState(fallback_value=0.0, rate=lambda a: a.velocity)
            pass_nine = Threshold(
                state=height, limit=9.0, callback="record", direction="crossing"
            )

            def __init__(self, model: Model) -> None:
                super().__init__(model)
                self.velocity = 10.0
                self.height = 0.0
                self.events: list[float] = []

            def record(self) -> None:
                self.events.append(self.model.time)

        model = Model(rng=1)
        ball = Ball(model)
        model.run_until(5.0)
        assert ball.events == [pytest.approx(1.0)]

        copied = copy.deepcopy(model)
        ball_copy = next(iter(copied.agents))

        model.run_until(12.0)
        copied.run_until(12.0)

        assert ball.events == [pytest.approx(1.0), pytest.approx(9.0)]
        assert ball_copy.events == [pytest.approx(1.0), pytest.approx(9.0)]


@pytest.mark.parametrize("cost", [-1.0, 2.0])
def test_threshold_cannot_change_while_time_advancing(cost):
    """A TIME_ADVANCING handler can't move or drop the event of a threshold.

    With a cost of -1 the level never reaches the limit, and with a cost of 2
    it reaches it earlier. Both would change the events.
    """

    class Tank(Agent, HasEmitters):
        cost = Observable(fallback_value=1.0)
        level = ContinuousState(fallback_value=10.0, rate=lambda self: -self.cost)
        empty = Threshold(level, 0.0, "on_empty", "falling")

        def __init__(self, model):
            super().__init__(model)
            self.level = 10.0

        def on_empty(self):
            pass

    model = Model(rng=1)
    tank = Tank(model)

    def change_cost(signal):
        if model.time == 3:
            tank.cost = cost

    model.observe("model", ModelSignals.TIME_ADVANCING, change_cost)
    with pytest.raises(RuntimeError, match="while TIME_ADVANCING is sent"):
        model.run_until(15)

    assert model.time == 3.0
    assert tank.empty == 10.0
    assert not tank._empty_event.CANCELED


def test_threshold_schedules_nothing_on_a_stopped_model():
    """States can be read and set on a stopped model, but no crossing is scheduled."""

    class Battery(Agent, HasEmitters):
        charge = ContinuousState(fallback_value=10.0, rate=-1.0)
        empty = Threshold(charge, 0.0, "on_empty", "falling")

        def on_empty(self):
            pass

    model = Model(rng=1)
    used = Battery(model)
    assert used.charge == 10.0
    assert used.empty == 10.0
    model.run_for(3)
    model.stop()

    # the first read of a state sets up its threshold
    unused = Battery(model)
    assert unused.charge == 10.0
    assert unused.empty == math.inf

    assert used.charge == 7.0
    used.charge = 5.0
    assert used.charge == 5.0
    assert used.empty == math.inf
    assert used._empty_event is None


class _Leak(Agent, HasEmitters):
    """Loses its level at a rate that can change."""

    drain = Observable(fallback_value=1.0)
    level = ContinuousState(100.0, rate=lambda agent: -agent.drain)


@pytest.mark.parametrize("read_inside", [False, True])
def test_rate_changed_inside_batch_applies_from_now(read_inside):
    """The old rate counts until the change, also if the state is read in the batch."""
    model = Model()
    agent = _Leak(model)
    assert agent.level == 100
    model.run_for(10)
    with agent.batch():
        agent.drain = 5.0
        if read_inside:
            assert agent.level == pytest.approx(90)

    assert agent.level == pytest.approx(90)
    model.run_for(2)
    assert agent.level == pytest.approx(80)


def test_handler_reads_a_state_whose_rate_changed():
    """The old rate counts until the change, also if a handler reads the state first."""
    model = Model()
    agent = _Leak(model)
    assert agent.level == 100
    seen = []

    def read(signal):
        seen.append(agent.level)

    agent.observe("drain", ObservableSignals.CHANGED, read)
    model.run_for(10)
    agent.drain = 5.0

    assert seen == [pytest.approx(90)]
    model.run_for(2)
    assert agent.level == pytest.approx(80)


def test_rate_applies_from_the_start_when_first_read_later():
    """A rate that wasn't evaluated yet counts from when the state was set up."""
    model = Model()
    agent = _Leak(model)
    _Leak.level._get_state(agent)
    model.run_for(10)
    assert agent.level == pytest.approx(90)
