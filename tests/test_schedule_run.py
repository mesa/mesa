"""Tests for Model public event scheduling and time advancement API."""
# ruff: noqa: D101 D102 D107

import gc
from functools import partial

import pytest

from mesa import Agent, Model
from mesa.time import Schedule


class StepAgent(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.steps_taken = 0

    def step(self):
        self.steps_taken += 1


class SimpleModel(Model):
    def __init__(self, n=3):
        super().__init__()
        StepAgent.create_agents(self, n)

    def step(self):
        self.agents.shuffle_do("step")


# --- run_for / run_until ---
class TestRunFor:
    def test_single_unit(self):
        model = SimpleModel()
        model.run_for(1)
        assert model.time == 1.0

    def test_multiple_units(self):
        model = SimpleModel()
        model.run_for(10)
        assert model.time == 10.0

    def test_agents_activated(self):
        model = SimpleModel(n=5)
        model.run_for(3)
        for agent in model.agents:
            assert agent.steps_taken == 3

    def test_equivalent_to_step(self):
        """run_for(1) should produce the same result as step()."""
        m1, m2 = SimpleModel(n=3), SimpleModel(n=3)
        for _ in range(5):
            m1.step()
            m2.run_for(1)
        assert m1.time == m2.time == 5.0

    def test_sequential_calls(self):
        model = SimpleModel()
        model.run_for(5)
        model.run_for(5)
        assert model.time == 10.0

    def test_negative_duration(self):
        """run_for with a negative duration should warn and leave time unchanged."""
        model = SimpleModel()
        model.run_for(5)
        with pytest.warns(
            RuntimeWarning, match=r"end time 4\.0 is earlier than current time 5\.0"
        ):
            model.run_for(-1)
        assert model.time == 5.0


class TestRunUntil:
    def test_basic(self):
        model = SimpleModel()
        model.run_until(5.0)
        assert model.time == 5.0

    def test_already_past(self):
        model = SimpleModel()
        model.run_for(10)
        with pytest.warns(
            RuntimeWarning, match=r"end_time 5\.0 is earlier than current time 10\.0"
        ):
            model.run_until(5.0)  # already past t=5
            assert model.time == 10

    def test_sequential(self):
        model = SimpleModel()
        model.run_until(3.0)
        model.run_until(7.0)
        assert model.time == 7.0

    def test_events_due_at_end_time_run(self, recwarn):
        """run_until at the current time should process events scheduled for that time."""
        model = SimpleModel()
        model.run_for(3)
        fired = []

        def fire():
            fired.append(model.time)

        model.schedule_event(fire, at=model.time)
        model.run_until(model.time)
        assert fired == [3.0]
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
    def test_non_finite_time_rejected(self, bad_value):
        """run_for, run_until, _advance_time, and schedule_* reject nan and inf."""
        model = SimpleModel()
        model.run_for(2.0)
        initial_events = len(model._event_list)

        def noop():
            pass

        with pytest.raises(ValueError, match="finite"):
            model.run_for(bad_value)
        assert model.time == 2.0

        with pytest.raises(ValueError, match="finite"):
            model.run_until(bad_value)
        assert model.time == 2.0

        with pytest.raises(ValueError, match="finite"):
            model._advance_time(bad_value)
        assert model.time == 2.0

        with pytest.raises(ValueError, match="finite"):
            model.schedule_event(noop, at=bad_value)
        assert len(model._event_list) == initial_events

        with pytest.raises(ValueError, match="finite"):
            model.schedule_event(noop, after=bad_value)
        assert len(model._event_list) == initial_events

        with pytest.raises(ValueError, match="finite"):
            model.schedule_recurring(noop, Schedule(start=bad_value))
        assert len(model._event_list) == initial_events

    def test_neg_inf_past_time_behavior(self):
        """-inf is handled as a past time in run_until and schedule_*, and rejected in _advance_time."""
        model = SimpleModel()
        model.run_for(2.0)
        initial_events = len(model._event_list)
        neg_inf = float("-inf")

        def noop():
            pass

        with pytest.raises(ValueError, match="finite"):
            model.run_for(neg_inf)
        assert model.time == 2.0

        with pytest.raises(ValueError, match="finite"):
            model._advance_time(neg_inf)
        assert model.time == 2.0

        with pytest.warns(RuntimeWarning, match="earlier than current time"):
            model.run_until(neg_inf)
        assert model.time == 2.0

        with pytest.raises(ValueError, match="Cannot schedule event in the past"):
            model.schedule_event(noop, at=neg_inf)
        assert len(model._event_list) == initial_events

        with pytest.raises(ValueError, match="Cannot schedule event in the past"):
            model.schedule_event(noop, after=neg_inf)
        assert len(model._event_list) == initial_events

        with pytest.raises(
            ValueError, match="Cannot start recurring schedule in the past"
        ):
            model.schedule_recurring(noop, Schedule(start=neg_inf))
        assert len(model._event_list) == initial_events

    def test_schedule_nan_start_and_end(self):
        """Schedule(end=nan) raises immediately, end=inf is allowed, and start=nan fails when scheduled."""
        with pytest.raises(ValueError, match="finite"):
            Schedule(end=float("nan"))

        sched_inf_end = Schedule(end=float("inf"))
        assert sched_inf_end.end == float("inf")

        model = SimpleModel()

        def noop():
            pass

        with pytest.raises(ValueError, match="finite"):
            model.schedule_recurring(noop, Schedule(start=float("nan")))


# --- schedule_event ---
class TestScheduleEvent:
    def test_at(self):
        model = SimpleModel()
        log = []

        def fire():
            log.append("fired")

        model.schedule_event(fire, at=2.5)
        model.run_for(3)
        assert "fired" in log

    def test_after(self):
        model = SimpleModel()
        log = []

        def fire():
            log.append("fired")

        model.run_for(5)
        model.schedule_event(fire, after=2.0)
        model.run_for(3)
        assert "fired" in log
        assert model.time == 8.0

    def test_not_yet_reached(self):
        model = SimpleModel()
        log = []

        def fire():
            log.append("fired")

        model.schedule_event(fire, at=10.0)
        model.run_for(3)
        assert log == []

    def test_cancel(self):
        model = SimpleModel()
        log = []

        def fire():
            log.append("fired")

        event = model.schedule_event(fire, at=2.0)
        event.cancel()
        model.run_for(5)
        assert log == []

    def test_at_and_after_exclusive(self):
        model = SimpleModel()

        def noop():
            pass

        with pytest.raises(ValueError):
            model.schedule_event(noop, at=1.0, after=1.0)
        with pytest.raises(ValueError):
            model.schedule_event(noop)

    def test_inline_lambda_with_strong_reference(self):
        model = SimpleModel()
        log = []

        def callback():
            log.append("fired")

        model.schedule_event(callback, at=1.0)
        model.run_for(2.0)
        assert log == ["fired"]

    def test_partial_callback_with_strong_reference(self):
        model = SimpleModel()
        log = []

        def fire(label):
            log.append(label)

        callback = partial(fire, "x")
        model.schedule_event(callback, at=1.0)
        model.run_for(2.0)
        assert log == ["x"]

    def test_rejects_past_time(self):
        """schedule_event should not allow scheduling in the past."""
        model = SimpleModel()
        model.run_until(10)

        def noop():
            pass

        with pytest.raises(ValueError, match="Cannot schedule event in the past"):
            model.schedule_event(noop, at=5)


# --- schedule_recurring ---
class TestScheduleRecurring:
    def test_fixed_interval(self):
        model = SimpleModel()
        log = []

        def record():
            log.append(model.time)

        model.schedule_recurring(record, Schedule(interval=2.0, start=2.0))
        model.run_for(10)
        assert log == [2.0, 4.0, 6.0, 8.0, 10.0]

    def test_fire_and_forget_survives_gc(self):
        """Generator must work even when user doesn't save the return value."""
        model = SimpleModel()
        log = []

        def record():
            log.append(model.time)

        model.schedule_recurring(record, Schedule(interval=2.0, start=2.0))
        gc.collect()  # Force GC — would kill the generator without the fix
        model.run_for(10)
        assert log == [2.0, 4.0, 6.0, 8.0, 10.0]

    def test_rejects_inline_partial(self):
        """An inline partial is already dead, so it must fail at scheduling time."""
        model = SimpleModel()
        log = []

        def record(value):
            log.append(value)

        with pytest.raises(ValueError, match="alive"):
            model.schedule_recurring(partial(record, "x"), Schedule(interval=1.0))

        callback = partial(record, "x")  # a partial kept in a variable still works
        model.schedule_recurring(callback, Schedule(interval=1.0))
        model.run_for(2)
        assert log == ["x", "x"]

    def test_cancel_generator(self):
        model = SimpleModel()
        log = []

        def record():
            log.append(model.time)

        gen = model.schedule_recurring(record, Schedule(interval=1.0, start=1.0))
        model.run_for(3)
        gen.cancel()
        model.run_for(3)
        assert len(log) == 3

    def test_with_count(self):
        model = SimpleModel()
        log = []

        def record():
            log.append(model.time)

        model.schedule_recurring(record, Schedule(interval=1.0, start=1.0, count=3))
        model.run_for(10)
        assert len(log) == 3

    def test_rejects_past_start(self):
        """schedule_recurring should not allow start time in the past."""
        model = SimpleModel()
        model.run_until(10)

        def noop():
            pass

        with pytest.raises(
            ValueError, match="Cannot start recurring schedule in the past"
        ):
            model.schedule_recurring(noop, Schedule(interval=1.0, start=3.0))


class TestEdgeCases:
    def test_schedule_event_at_zero(self):
        """Event scheduled at t=0 should fire during the first run."""
        model = SimpleModel()
        log = []

        def fire():
            log.append("fired")

        model.schedule_event(fire, at=0.0)
        model.run_for(1)
        assert "fired" in log

    def test_event_and_recurring_interact(self):
        """One-off and recurring events coexist correctly."""
        model = SimpleModel()
        log = []

        def one_off():
            log.append(("once", model.time))

        def recurring():
            log.append(("repeat", model.time))

        model.schedule_event(one_off, at=2.5)
        model.schedule_recurring(recurring, Schedule(interval=2.0, start=2.0))
        model.run_for(6)

        one_off_events = [t for label, t in log if label == "once"]
        recurring_events = [t for label, t in log if label == "repeat"]

        assert one_off_events == [2.5]
        assert recurring_events == [2.0, 4.0, 6.0]

    def test_time_stays_float_with_int_times(self):
        """model.time stays a float when run_until or schedule_event get ints."""
        model = SimpleModel()
        seen = []

        def fire():
            seen.append(model.time)

        model.schedule_event(fire, at=2)
        model.run_until(4)
        model.step()

        assert isinstance(seen[0], float)
        assert isinstance(model.time, float)
        assert model.time == 5.0


class TestRemovedAgent:
    def test_removed_agent_events_do_not_run(self):
        """A removed agent stops acting, even while it is still referenced."""
        model = Model()
        agent = StepAgent(model)
        model.schedule_event(agent.step, after=0.5)
        model.schedule_recurring(agent.step, Schedule(interval=1))
        model.run_until(2.5)

        agent.remove()
        model.schedule_event(agent.step, after=1)
        model.run_until(5)
        assert agent.steps_taken == 3
