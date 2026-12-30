"""Tests for model.py."""

import copy
import gc
import pickle
import weakref
from unittest.mock import Mock

import numpy as np
import pytest

from mesa.agent import Agent, AgentSet
from mesa.experimental.data_collection import AgentColumn, Recorder
from mesa.experimental.mesa_signals import (
    ModelSignals,
    ObservableSignals,
    computed_property,
)
from mesa.experimental.scenarios import Scenario
from mesa.model import Model
from mesa.time import EventGeneratorState, Priority, Schedule


def test_run_moves_time():
    """A run method that returns is a pause; only stop() ends the run."""
    model = Model()
    ended = []

    def on_ended(signal):
        ended.append(model.time)

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)
    assert model.time == 0.0
    model.run_for(3)
    assert model.time == 3.0
    model.run_until(5)
    assert model.time == 5.0
    assert not model.stopped
    assert ended == []

    model.stop()
    model.stop()
    assert ended == [5.0]


def test_stop_ends_the_run():
    """A stop inside a step returns from the run and blocks any later one."""

    class TestModel(Model):
        def step(self):
            """Stop at step 10."""
            if self.time == 10:
                self.stop()

    model = TestModel()
    model.run_for(20)
    assert model.time == 10.0
    assert model.stopped

    with pytest.raises(RuntimeError, match="stopped"):
        model.run_for(1)
    with pytest.raises(RuntimeError, match="stopped"):
        model.run_until(20)
    with pytest.raises(RuntimeError, match="stopped"):
        model.run_for(1)


def test_stop_followed_by_an_exception_ends_the_run():
    """A stop that is followed by an exception still ends the run.

    The exception reaches the caller and the model is left stopped, so a
    later stop() or run call does not find it half stopped. The stop is
    finished the way any other stop is, so RUN_ENDED is sent once, at the
    time the run ended and with the run no longer active, and a recorder keeps
    the state the run ended in.
    """

    class RaisingModel(Model):
        def step(self):
            self.stop()
            raise ValueError("boom")

    model = RaisingModel(rng=42)
    ended = []

    def on_ended(signal):
        ended.append(model._run_active)

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)

    with pytest.raises(ValueError, match="boom"):
        model.run_for(10)

    assert model.stopped is True
    assert model.time == 1.0
    assert ended == [False]

    # a second stop() on a model that already ended sends nothing more
    model.stop()
    assert model.stopped is True
    assert ended == [False]

    with pytest.raises(RuntimeError, match="Cannot advance a stopped model"):
        model.run_for(1)

    # a model stopped without an exception sends the same single signal
    other = Model(rng=42)
    other.observe("model", ModelSignals.RUN_ENDED, on_ended)
    other.stop()
    assert len(ended) == 2


def test_an_exception_without_a_stop_leaves_the_model_open():
    """An exception alone does not end the run; only a stop does."""

    class RaisingModel(Model):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.raised = False

        def step(self):
            if not self.raised:
                self.raised = True
                raise ValueError("boom")

    model = RaisingModel(rng=42)

    with pytest.raises(ValueError, match="boom"):
        model.run_for(10)

    assert model.stopped is False

    model.run_for(1)
    assert model.time == 2.0


def test_an_error_while_finishing_the_stop_is_raised_with_the_original_chained():
    """A handler that fails on RUN_ENDED is raised with the original error chained."""

    class RaisingModel(Model):
        def step(self):
            self.stop()
            raise ValueError("boom")

    model = RaisingModel(rng=42)

    def on_ended(signal):
        raise RuntimeError("recorder failed")

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)

    with pytest.raises(RuntimeError, match="recorder failed") as excinfo:
        model.run_for(10)

    assert isinstance(excinfo.value.__context__, ValueError)
    assert str(excinfo.value.__context__) == "boom"
    assert model.stopped is True


def test_stop_outside_a_run_ends_it_immediately():
    """Stopping a model that is not running ends the run at the current time."""
    model = Model()
    ended = []

    def on_ended(signal):
        ended.append(1)

    model.observe("model", ModelSignals.RUN_ENDED, on_ended)
    model.run_for(4)

    model.stop()

    assert model.time == 4.0
    assert model.stopped
    assert ended == [1]


def test_explicit_stop_after_step_requests_stop_and_raises():
    """A failed step must not disable an explicit stop."""

    class FailingModel(Model):
        def step(self):
            self.stop()
            raise ValueError("step failed")

    model = FailingModel()
    on_ended = Mock()
    model.observe("model", ModelSignals.RUN_ENDED, on_ended)

    with pytest.raises(ValueError, match="step failed"):
        model.run_for(10)

    model.stop()
    assert model.stopped
    assert model.time == 1.0
    model.stop()
    on_ended.assert_called_once()


def test_running_points_to_stop():
    """A Mesa 3 model that sets running to False raises instead of running on."""

    class SelfStopping(Model):
        def __init__(self):
            super().__init__()
            self.running = True

        def step(self):
            self.running = False

    model = SelfStopping()
    with pytest.raises(AttributeError, match=r"model\.stop\(\)"):
        model.run_for(10)
    assert model.time == 1
    with pytest.raises(AttributeError, match=r"model\.stopped"):
        _ = model.running


def test_stop_skips_the_rest_of_the_current_time():
    """An event still due at the stopping time does not run."""
    model = Model()
    other_event = Mock()

    model.schedule_event(model.stop, at=5, priority=Priority.HIGH)
    model.schedule_event(other_event, at=5)

    model.run_for(10)

    assert model.time == 5.0
    assert model.stopped
    other_event.assert_not_called()


def test_stop_from_a_time_advancing_handler():
    """A stop announced before time moves ends the run where it stands."""
    model = Model()

    def on_advancing(signal):
        model.stop()
        model.stop()  # a second stop while one is pending does nothing

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)

    model.run_for(5)

    assert model.time == 0.0
    assert model.stopped


def test_stopped_model_stays_readable():
    """A stopped model keeps its agents and its time."""
    model = Model(rng=1)
    Agent.create_agents(model, 3)

    model.run_for(2)
    model.stop()

    assert model.time == 2.0
    assert len(model.agents) == 3
    assert model.agents[0].model is model


def test_scheduling_on_a_stopped_model_raises():
    """Nothing can be scheduled on a stopped model, because it would never run."""
    model = Model()
    generator = model.schedule_recurring(model.remove_all_agents, Schedule(interval=5))
    generator.pause()
    model.stop()
    n_events = len(model._event_list)

    with pytest.raises(RuntimeError, match="stopped model"):
        model.schedule_event(model.remove_all_agents, after=1)
    with pytest.raises(RuntimeError, match="stopped model"):
        model.schedule_recurring(model.remove_all_agents, Schedule())
    with pytest.raises(RuntimeError, match="stopped model"):
        generator.resume()

    assert len(model._event_list) == n_events
    assert generator.is_paused
    generator.cancel()  # cleaning up still works
    model.remove_all_agents()


def test_event_that_stops_the_model_can_still_schedule():
    """The event that calls stop() finishes normally; what it schedules never runs."""
    model = Model()
    later = Mock()

    def last_event():
        model.stop()
        model.schedule_event(later, after=0)

    model.schedule_event(last_event, at=2)
    model.run_for(5)

    assert model.stopped
    assert model.time == 2.0
    later.assert_not_called()


def test_step_continues_after_exception():
    """An exception in step() reaches the caller, and later steps still run."""

    class FailOnce(Model):
        def __init__(self):
            super().__init__()
            self.steps_run = 0

        def step(self):
            self.steps_run += 1
            if self.steps_run == 2:
                raise RuntimeError("boom")

    model = FailOnce()
    model.run_for(1)
    with pytest.raises(RuntimeError, match="boom"):
        model.run_for(1)
    for _ in range(3):
        model.run_for(1)

    assert model.steps_run == 5
    assert model.time == 5.0


def test_rng(rng=23):
    """Test initialization of model with specific seed."""
    model = Model(rng=rng)
    assert model.scenario.seed_sequence.entropy == rng
    model2 = Model(rng=rng + 1)
    assert model2.scenario.seed_sequence.entropy == rng + 1
    assert model.scenario.seed_sequence.entropy == rng

    assert Model(rng=42).random.random() == Model(rng=42).random.random()
    assert np.all(
        Model(rng=42).rng.random(
            10,
        )
        == Model(rng=42).rng.random(
            10,
        )
    )


def test_seed_points_to_rng():
    """A Mesa 3 model that passes a seed raises an error that says to use rng."""

    class Mesa3Model(Model):
        def __init__(self, seed=None):
            super().__init__(seed=seed)

    for kwargs in ({}, {"seed": 42}):
        with pytest.raises(TypeError, match=r"no parameter 'seed'.*Use rng"):
            Mesa3Model(**kwargs)


def test_reusing_a_generator_or_scenario_gives_the_same_draws():
    """A model draws from a copy of its generator, so it doesn't advance it."""
    scenario = Scenario(rng=42)
    first, second = Model(scenario=scenario), Model(scenario=scenario)
    assert first.rng.random() == second.rng.random()

    generator = np.random.default_rng(42)
    first, second = Model(rng=generator), Model(rng=generator)
    assert first.rng.random() == second.rng.random()
    assert generator.random() == np.random.default_rng(42).random()


def test_agents_by_type():
    """A type stays listed, with an empty set, after its last agent is removed."""

    class Wolf(Agent):
        pass

    class Sheep(Agent):
        pass

    model = Model()
    wolf = Wolf(model)
    sheep = Sheep(model)
    assert model.agents_by_type[Wolf] == AgentSet([wolf], random=model.random)
    assert model.agents_by_type[Sheep] == AgentSet([sheep], random=model.random)

    sheep.remove()
    assert set(model.agent_types) == {Wolf, Sheep}
    assert len(model.agents_by_type[Sheep]) == 0
    assert len(model.agents_by_type[Wolf]) == 1


def test_remove_all_agents_keeps_datasets_open():
    """A model can replace its whole population each step and keep recording."""

    class Creature(Agent):
        def __init__(self, model):
            super().__init__(model)
            self.fitness = 1.0

    class Cell(Agent):
        energy = AgentColumn(float)

        def __init__(self, model):
            super().__init__(model)
            self.energy = 1.0

    model = Model(rng=42)
    model.count = 0
    registry = model.states
    registry.track_model("stats", fields=["count"])
    Creature.create_agents(model, 5)
    registry.track_agents(
        model.agents_by_type[Creature], "creatures", fields=["fitness"]
    )
    registry.track_agents_numpy(Cell, "cells", fields=["energy"])
    Cell.create_agents(model, 5)

    for _ in range(3):
        model.remove_all_agents()
        Creature.create_agents(model, 5)
        Cell.create_agents(model, 5)

    assert len(model.agents) == 10
    assert registry["stats"].data == {"count": 0}
    assert len(registry["creatures"].data) == 5
    assert len(registry["cells"]) == 5
    assert model.agent_tables[Cell]["energy"].tolist() == [1.0] * 5


def test_agents_hashed_by_unique_id():
    """Agents that hash by unique_id are found, stepped and removed like any other."""

    class Building(Agent):
        def __eq__(self, other):
            return isinstance(other, Building) and self.unique_id == other.unique_id

        def __hash__(self):
            return hash(self.unique_id)

        def step(self):
            self.model.stepped += 1

    model = Model(rng=42)
    model.stepped = 0
    buildings = Building.create_agents(model, 10).to_list()
    assert buildings[0] != buildings[1]  # each agent has its own id
    assert all(building in model.agents for building in buildings)

    model.agents.shuffle_do("step")
    assert model.stepped == 10

    buildings[0].remove()
    assert buildings[0] not in model.agents
    assert len(model.agents) == len(model.agents_by_type[Building]) == 9


def test_creating_a_model_sends_no_time_signal():
    """A class-level observer of time first hears from a model when time moves."""
    calls = []

    def on_time(message):
        calls.append((message.additional_kwargs, len(message.owner.agents)))

    class Pasture(Model):
        def __init__(self):
            super().__init__(rng=42)
            Agent(self)

    Pasture.observe_class("time", ObservableSignals.CHANGED, on_time)
    model = Pasture()
    assert model.time == 0.0
    model.run_for(1)

    assert calls == [({"old": 0.0, "new": 1.0}, 1)]


def test_model_time_cannot_be_set():
    """Assigning model.time raises, and leaves the time as it is."""

    class LateStart(Model):
        def __init__(self):
            super().__init__(rng=42)
            self.time = 100

    with pytest.raises(AttributeError, match="can't be set"):
        LateStart()

    model = Model()
    model.run_until(2)
    with pytest.raises(AttributeError, match="can't be set"):
        model.time = 0
    with pytest.raises(AttributeError, match="can't be set"):
        model.time += 1
    assert model.time == 2.0


def test_model_class_cannot_define_its_own_time():
    """A model class with its own time is refused, also if a parent class defines it."""

    class Dated:
        time = 0

    with pytest.raises(TypeError, match="can't define its own time"):

        class OwnAttribute(Model):
            time = 0

    with pytest.raises(TypeError, match="can't define its own time"):

        class OwnProperty(Model):
            @property
            def time(self):
                return 0

    with pytest.raises(TypeError, match="can't define its own time"):

        class FromParent(Dated, Model):
            pass

    class OnlyAnnotated(Model):
        time: float

    model = OnlyAnnotated(rng=1)
    model.run_for(2)
    assert model.time == 2


def test_model_cannot_have_states_of_its_own():
    """The name states is refused at once, not when the first agent is created."""

    class SetInInit(Model):
        def __init__(self):
            super().__init__(rng=1)
            self.states = ["susceptible", "infected"]

    class SetBeforeInit(Model):
        def __init__(self):
            self.states = ["susceptible", "infected"]
            super().__init__(rng=1)

    for model_class in (SetInInit, SetBeforeInit):
        with pytest.raises(AttributeError, match="use another name"):
            model_class()

    with pytest.raises(TypeError, match="can't define its own states"):

        class OnTheClass(Model):
            states = ("susceptible", "infected")

    model = Model(rng=1)
    model.value = 3
    assert model.states.track_model("own", "value").data == {"value": 3}


def test_computed_property_follows_model_time():
    """A computed property that reads model.time is updated when time moves."""

    class Clock(Model):
        @computed_property
        def year(self):
            return 2020 + self.time

    model = Clock()
    assert model.year == 2020.0
    model.run_until(3)
    assert model.year == 2023.0


def test_time_advancing_is_sent_before_time_changes():
    """TIME_ADVANCING is sent once per change of time, while model.time is unchanged."""
    model = Model()
    seen = []
    ran = []

    def on_advancing(signal):
        seen.append((model.time, signal.additional_kwargs["new_time"]))

    def record_time():
        ran.append(model.time)

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    for t in (0.5, 0.5, 2.0):  # two events at 0.5 give one announcement
        model.schedule_event(record_time, at=t)
    model.run_until(3.0)

    # the default step adds events at 1, 2 and 3
    assert seen == [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert ran == [0.5, 0.5, 2.0]
    assert model.time == 3.0


@pytest.mark.parametrize(
    "change",
    [
        "schedule_event",
        "cancel_event",
        "schedule_recurring",
        "pause_generator",
        "resume_generator",
        "cancel_generator",
        "clear",
    ],
)
def test_time_advancing_handler_cannot_change_the_events(change):
    """A handler of TIME_ADVANCING can't change the events, and nothing changes."""
    model = Model()
    model._default_schedule.pause()  # only the events scheduled here
    ran = []

    def record_time():
        ran.append(model.time)

    event = model.schedule_event(record_time, at=2)
    active = model.schedule_recurring(record_time, Schedule(interval=3, start=3))
    paused = model.schedule_recurring(record_time, Schedule(interval=3, start=4))
    paused.pause()

    changes = {
        "schedule_event": lambda: model.schedule_event(record_time, at=1),
        "cancel_event": event.cancel,
        "schedule_recurring": lambda: model.schedule_recurring(
            record_time, Schedule(interval=1)
        ),
        "pause_generator": active.pause,
        "resume_generator": paused.resume,
        "cancel_generator": active.cancel,
        "clear": model._event_list.clear,
    }

    def on_advancing(signal):
        changes[change]()

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    with pytest.raises(RuntimeError, match="while TIME_ADVANCING is sent"):
        model.run_until(5)

    assert model.time == 0.0
    assert not event.CANCELED
    assert active.state is EventGeneratorState.ACTIVE
    assert paused.state is EventGeneratorState.PAUSED

    # the event list is unlocked again, and the run continues as before
    model.unobserve("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.schedule_event(record_time, at=1)
    model.run_until(5)
    assert ran == [1.0, 2.0, 3.0]


def test_running_model_refuses_an_earlier_time_too():
    """An event can't run the model to an earlier time, however it asks for that."""
    model = Model()
    refused = []

    def run_back():
        with pytest.raises(RuntimeError, match="already running"):
            model.run_until(0.5)
        with pytest.raises(RuntimeError, match="already running"):
            model.run_for(-1)
        refused.append(model.time)

    model.schedule_event(run_back, at=1.5)
    model.run_until(3)
    assert refused == [1.5]

    # between runs it is a warning, which points to the line that made the call
    for run_back_later in (lambda: model.run_until(1), lambda: model.run_for(-1)):
        with pytest.warns(RuntimeWarning, match="earlier than current time") as caught:
            run_back_later()
        assert caught[0].filename == __file__
    assert model.time == 3


def test_calling_step_to_advance_raises():
    """An old loop with model.step() raises instead of running without the clock."""
    model = Model()
    with pytest.raises(RuntimeError, match=r"run_for\(1\)"):
        model.step()
    model.run_for(1)
    with pytest.raises(RuntimeError, match=r"run_for\(1\)"):
        model.step()
    assert model.time == 1


def test_step_can_be_scheduled():
    """While the model runs, step is an ordinary method that an event can call."""

    class ExtraStep(Model):
        def __init__(self):
            super().__init__()
            self.stepped_at = []
            self.schedule_event(self.step, at=1.5)

        def step(self):
            self.stepped_at.append(self.time)

    model = ExtraStep()
    model.run_until(3)
    assert model.stepped_at == [1, 1.5, 2, 3]


@pytest.mark.parametrize("call", ["run_for", "run_until"])
@pytest.mark.parametrize(
    "caller", ["event", "time advancing", "time changed", "end of run"]
)
def test_running_model_cannot_be_run_again(caller, call):
    """Running a model that is already running raises before any event runs.

    A nested run would share the event list and the clock with the outer run, so
    events could run late, twice or not at all, and time could go backwards.
    """
    model = Model()
    model._default_schedule.pause()  # only the events scheduled here
    ran = []
    refused_at = []

    def run_again(signal=None):
        if caller == "end of run" and model.time != 3:
            return
        if refused_at:
            return
        refused_at.append(model.time)
        calls = {
            "run_for": lambda: model.run_for(1.5),
            "run_until": lambda: model.run_until(model.time + 1.5),
        }
        with pytest.raises(RuntimeError, match="already running"):
            calls[call]()

    def record_time():
        ran.append(model.time)

    if caller == "event":
        model.schedule_event(run_again, at=0.5)
    elif caller == "time advancing":
        model.observe("model", ModelSignals.TIME_ADVANCING, run_again)
    else:
        model.observe("time", ObservableSignals.CHANGED, run_again)
    for time in (0.5, 0.7, 3.5):
        model.schedule_event(record_time, at=time)

    model.run_until(3)
    assert len(refused_at) == 1
    assert ran == [0.5, 0.7]
    assert model.time == 3.0

    # once the run has returned, the model can be run again
    model.run_until(4)
    assert ran == [0.5, 0.7, 3.5]


def test_model_can_run_again_after_an_error():
    """An error in an event ends the run, so it doesn't block the next one."""
    model = Model()

    def fail():
        raise ValueError("interrupted")

    model.schedule_event(fail, at=1)
    with pytest.raises(ValueError, match="interrupted"):
        model.run_until(2)
    model.run_until(2)
    assert model.time == 2.0


def test_stop_at_the_end_of_a_run_waits_for_the_other_handlers():
    """RUN_ENDED comes after all handlers of the last time change have run."""
    model = Model()
    calls = []

    def stop(signal):
        if model.time == 2:
            model.stop()

    def on_time(signal):
        calls.append(("time", model.time))

    def on_end(signal):
        calls.append(("ended", model.time))

    model.observe("time", ObservableSignals.CHANGED, stop)
    model.observe("time", ObservableSignals.CHANGED, on_time)
    model.observe("model", ModelSignals.RUN_ENDED, on_end)
    model._default_schedule.pause()
    model.run_until(2)

    assert calls == [("time", 2.0), ("ended", 2.0)]
    assert model.stopped


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_copy_made_during_a_run_is_not_running(method):
    """A copy made by an event can be run, and stopping it takes effect at once."""
    model = Model()
    copies = []

    def make_copies():
        for _ in range(2):
            if method == "deepcopy":
                copies.append(copy.deepcopy(model))
            else:
                copies.append(pickle.loads(pickle.dumps(model)))  # noqa: S301

    model.schedule_event(make_copies, at=1.5)
    model.run_until(3)
    to_run, to_stop = copies

    to_run.run_until(2)
    assert to_run.time == 2.0

    ended = Mock()
    to_stop.observe("model", ModelSignals.RUN_ENDED, ended)
    to_stop.stop()
    assert to_stop.stopped
    ended.assert_called_once()


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_copy_made_while_time_advancing_is_not_locked(method):
    """Events can be scheduled in a copy that a TIME_ADVANCING handler made."""
    model = Model()
    copies = []

    def make_copy(signal):
        # the handler itself is a local function, which can't be pickled
        model.unobserve("model", ModelSignals.TIME_ADVANCING, make_copy)
        if method == "deepcopy":
            copies.append(copy.deepcopy(model))
        else:
            copies.append(pickle.loads(pickle.dumps(model)))  # noqa: S301

    model.observe("model", ModelSignals.TIME_ADVANCING, make_copy)
    model.run_until(1)

    ran = []

    def record():
        ran.append(copies[0].time)

    copies[0].schedule_event(record, at=2)
    copies[0].run_until(3)
    assert ran == [2.0]


def test_time_advancing_to_end_of_run():
    """Moving to the end of a run is announced."""
    model = Model()
    model._default_schedule.pause()
    seen = []

    def on_advancing(signal):
        seen.append(signal.additional_kwargs["new_time"])

    model.observe("model", ModelSignals.TIME_ADVANCING, on_advancing)
    model.run_until(4)

    assert seen == [4.0]
    assert model.time == 4.0

    seen.clear()
    model.run_until(4)  # time doesn't change, so nothing is announced
    assert seen == []


def test_close_releases_events_and_agents():
    """close() cancels the schedules, drops pending events and removes agents."""

    class Creature(Agent):
        def __init__(self, model):
            super().__init__(model)

    model = Model(rng=42)
    Creature.create_agents(model, 3)
    ran = []

    def tick():
        ran.append(model.time)

    model.schedule_event(tick, at=0.5)
    generator = model.schedule_recurring(tick, Schedule(interval=1.0, start=0.5))
    model.schedule_event(model.remove_all_agents, at=5.0)
    model.run_until(0.6)

    assert ran == [0.5, 0.5]
    assert generator.is_active
    assert not model._event_list.is_empty()
    assert len(model.agents) == 3

    model.close()

    assert generator.state is EventGeneratorState.CANCELED
    assert len(model._event_generators) == 0
    assert model._event_list.is_empty()
    assert len(model.agents) == 0


def test_close_twice_does_nothing():
    """A second close() is a no-op: it does not touch the model again."""
    model = Model(rng=42)
    model.close()
    model.remove_all_agents = Mock()

    model.close()

    model.remove_all_agents.assert_not_called()
    assert model._closed is True


def test_closed_model_raises_at_the_call():
    """Every way of advancing a closed model fails where it is called."""
    model = Model(rng=42)
    model.close()

    with pytest.raises(RuntimeError, match="closed model"):
        model.step()
    with pytest.raises(RuntimeError, match="closed model"):
        model.run_for(1)
    with pytest.raises(RuntimeError, match="closed model"):
        model.run_until(5)


def test_closed_model_takes_no_new_events():
    """Scheduling on a closed model fails too, rather than queueing work."""
    model = Model(rng=42)
    model.close()

    with pytest.raises(
        RuntimeError, match="Cannot schedule an event on a closed model"
    ):
        model.schedule_event(model.remove_all_agents, at=1.0)


def test_closed_property():
    """``closed`` sits next to ``stopped``, and closing a model stops it."""
    model = Model(rng=42)

    assert model.closed is False
    assert model.stopped is False

    model.close()

    assert model.closed is True
    assert model.stopped is True
    with pytest.raises(AttributeError):
        model.closed = False


def test_close_ends_the_run_first():
    """RUN_ENDED sees the final state with all agents, before they are removed."""
    model = Model(rng=42)
    Agent.create_agents(model, 3)
    seen = []

    def on_run_ended(signal):
        seen.append((model.stopped, len(model.agents)))

    model.observe("model", ModelSignals.RUN_ENDED, on_run_ended)
    model.run_for(2)

    model.close()

    assert seen == [(True, 3)]
    assert model.stopped is True
    assert len(model.agents) == 0


def test_close_during_a_run_raises():
    """close() inside an event fails there instead of dropping the rest of the run."""
    model = Model(rng=42)
    seen = []

    def finish_the_run():
        seen.append(model.time)
        model.close()

    model.schedule_event(finish_the_run, at=2.0)

    with pytest.raises(RuntimeError, match="while it is running"):
        model.run_for(5)

    assert seen == [2.0]
    assert model.closed is False
    assert model.time == 2.0

    model.run_for(1)
    assert model.time == 3.0


def test_closed_model_is_collected():
    """Nothing in the model keeps it alive once it is closed and dropped."""
    model = Model(rng=42)
    model.run_for(1)
    ref = weakref.ref(model)

    model.close()
    del model
    gc.collect()

    assert ref() is None


def test_close_keeps_datasets_readable():
    """A recorder keeps writing into the datasets, so close() leaves them open."""
    model = Model(rng=42)
    state = model.states.track_model("stats", "agent_id_counter")
    Recorder(model).record(state, interval=1)
    Agent.create_agents(model, 3)
    model.run_until(2)

    model.close()

    assert model.states["stats"].data == {"agent_id_counter": 4}


def test_agent_removal_callbacks_dedupe():
    """Agent-removal callbacks run once per agent."""
    model = Model()
    calls = []

    def callback(agent):
        calls.append(agent)

    model._register_agent_removal_callback(callback)
    model._register_agent_removal_callback(callback)

    first = Agent(model)
    first.remove()
    assert calls == [first]


def test_stop_from_time_observer_skips_due_event():
    """Calling model.stop() in a time observer prevents the due event from running."""
    model = Model()
    model._default_schedule.pause()
    ran = []

    def on_time_changed(signal):
        if signal.additional_kwargs["new"] >= 2.0:
            model.stop()

    def scheduled():
        ran.append(model.time)

    model.observe("time", ObservableSignals.CHANGED, on_time_changed)
    model.schedule_event(scheduled, at=2.0)
    model.run_until(5.0)

    assert model.stopped
    assert model.time == 2.0
    assert ran == []
