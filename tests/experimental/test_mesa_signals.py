"""Tests for mesa_signals."""

import contextlib
import copy
import doctest
import enum
import gc
import pickle
import weakref
from functools import partial
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.mesa_signals import (
    ALL,
    HasEmitters,
    ListSignals,
    ModelSignals,
    Observable,
    ObservableList,
    ObservableSignals,
    SignalType,
    computed_property,
    core,
    emit,
    signal_types,
)
from mesa.experimental.mesa_signals.core import BaseObservable, ComputedState
from mesa.experimental.mesa_signals.signals_util import (
    Message,
    _AllSentinel,
    _has_changed,
)
from mesa.experimental.meta_agents import MetaAgents


def test_signal_type_docstrings():
    """Execute signal type examples in an isolated namespace."""
    result = doctest.testmod(signal_types, globs={})
    assert result.failed == 0


def test_core_docstrings():
    """Execute core examples in an isolated namespace."""
    result = doctest.testmod(core, globs={})
    assert result.attempted > 0
    assert result.failed == 0


def test_observables():
    """Test Observable."""

    class MyAgent(Agent, HasEmitters):
        some_attribute = Observable()

        def __init__(self, model, value):
            super().__init__(model)
            self.some_attribute = value

    handler = Mock()

    model = Model(rng=42)
    agent = MyAgent(model, 10)
    agent.observe("some_attribute", ObservableSignals.CHANGED, handler)

    agent.some_attribute = 10
    handler.assert_not_called()  # we change it to the same value so no signal

    agent.some_attribute = 20
    handler.assert_called_once()


def test_observable_class_level_access():
    """Accessing an Observable on the class returns the descriptor, not an error.

    Standard descriptors (like ``property``) return themselves when accessed via
    the class. Previously ``BaseObservable.__get__`` did ``getattr(None, ...)``,
    raising AttributeError and making ``hasattr(cls, name)`` return False.
    """

    class MyAgent(Agent, HasEmitters):
        value = Observable()

        def __init__(self, model):
            super().__init__(model)
            self.value = 10

    # Class-level access returns the descriptor itself.
    assert isinstance(MyAgent.value, Observable)
    # Introspection works.
    assert hasattr(MyAgent, "value")
    # Instance access is unchanged.
    model = Model(rng=42)
    agent = MyAgent(model)
    assert agent.value == 10


def test_HasEmitters():
    """Test Observable."""

    class MyAgent(Agent, HasEmitters):
        some_attribute = Observable()
        some_other_attribute = Observable()

        def __init__(self, model, value):
            super().__init__(model)
            self.some_attribute = value
            self.some_other_attribute = 5

    handler = Mock()

    model = Model(rng=42)
    agent = MyAgent(model, 10)
    agent.observe("some_attribute", ObservableSignals.CHANGED, handler)

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert handler in subscribers

    agent.unobserve("some_attribute", ObservableSignals.CHANGED, handler)
    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert handler not in subscribers

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 0

    agent.observe(ALL, ObservableSignals.CHANGED, handler)

    for attr in ["some_attribute", "some_other_attribute"]:
        subscribers = {
            entry()
            for entry in agent.subscribers[(attr, ObservableSignals.CHANGED)].values()
        }
        assert handler in subscribers

    agent.unobserve(ALL, ObservableSignals.CHANGED, handler)
    for attr in ["some_attribute", "some_other_attribute"]:
        subscribers = {
            entry()
            for entry in agent.subscribers[(attr, ObservableSignals.CHANGED)].values()
        }
        assert handler not in subscribers
        assert len(subscribers) == 0

    # testing for clear_all_subscriptions
    ## test single string
    nr_observers = 3
    handlers = [Mock() for _ in range(nr_observers)]
    for handler in handlers:
        agent.observe("some_attribute", ObservableSignals.CHANGED, handler)
        agent.observe("some_other_attribute", ObservableSignals.CHANGED, handler)

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == nr_observers

    agent.clear_all_subscriptions("some_attribute")
    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 0

    ## test All
    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 3

    agent.clear_all_subscriptions(ALL)
    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 0

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 0

    ## test list of strings
    nr_observers = 3
    handlers = [Mock() for _ in range(nr_observers)]
    for handler in handlers:
        agent.observe("some_attribute", ObservableSignals.CHANGED, handler)
        agent.observe("some_other_attribute", ObservableSignals.CHANGED, handler)

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ].values()
    }
    assert len(subscribers) == 3

    agent.clear_all_subscriptions(["some_attribute", "some_other_attribute"])
    assert len(agent.subscribers) == 0

    # test raises
    with pytest.raises(ValueError):
        agent.observe("some_attribute", "unknonw_signal", handler)

    with pytest.raises(ValueError):
        agent.observe("unknonw_attribute", ObservableSignals.CHANGED, handler)


def test_observe_all_on_an_object_with_emitters():
    """ALL picks the names that send the signal, and an error subscribes nothing."""

    class Economy(Model):
        tax_rate = Observable()

        def __init__(self):
            super().__init__(rng=42)
            self.tax_rate = 0.1

    model = Economy()
    handler = Mock()
    model.observe(ALL, ObservableSignals.CHANGED, handler)
    assert {key for key in model.subscribers if key[1] == "changed"} == {
        ("tax_rate", ObservableSignals.CHANGED),
        ("time", ObservableSignals.CHANGED),
    }

    model.tax_rate = 0.2
    handler.assert_called_once()

    other = Mock()
    with pytest.raises(ValueError, match="not supported by agents"):
        model.observe(["tax_rate", "agents"], ObservableSignals.CHANGED, other)
    with pytest.raises(ValueError, match="not supported by any Observable"):
        model.observe(ALL, "no_such_signal", other)
    model.tax_rate = 0.3
    other.assert_not_called()


@pytest.mark.parametrize("subscribers", [{}, 100])
def test_subscribers_can_not_be_set(subscribers):
    """A model that counts its subscribers needs another name, or nothing is recorded."""
    model = Model()
    handler = Mock()
    model.observe("time", ObservableSignals.CHANGED, handler)

    with pytest.raises(AttributeError, match="Use another name"):
        model.subscribers = subscribers

    model.run_for(2)
    assert handler.call_count == 2


@pytest.mark.parametrize(
    ("kind", "value"), [(Observable, {}), (Observable, 100), (ObservableList, [1])]
)
def test_model_with_an_observable_called_subscribers(kind, value):
    """An Observable is stored as ``_<name>``, which Mesa must not use itself."""

    class StreamingService(Model):
        subscribers = kind()

    model = StreamingService()
    handler = Mock()
    model.observe("time", ObservableSignals.CHANGED, handler)

    model.subscribers = value
    model.run_for(2)

    assert handler.call_count == 2
    assert model.subscribers == value


def test_ObservableList():
    """Test ObservableList."""

    class MyAgent(Agent, HasEmitters):
        my_list = ObservableList()

        def __init__(
            self,
            model,
        ):
            super().__init__(model)
            self.my_list = []

    model = Model(rng=42)
    agent = MyAgent(model)

    assert len(agent.my_list) == 0

    # add
    handler = Mock()
    agent.observe("my_list", ListSignals.APPENDED, handler)

    agent.my_list.append(1)
    assert len(agent.my_list) == 1
    handler.assert_called_once()
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.APPENDED,
            owner=agent,
            additional_kwargs={"index": 0, "new": 1},
        )
    )
    agent.unobserve("my_list", ListSignals.APPENDED, handler)

    # remove
    handler = Mock()
    agent.observe("my_list", ListSignals.REMOVED, handler)

    agent.my_list.remove(1)
    assert len(agent.my_list) == 0
    handler.assert_called_once()

    agent.unobserve("my_list", ListSignals.REMOVED, handler)

    # overwrite the existing list
    a_list = [1, 2, 3, 4, 5]
    handler = Mock()
    agent.observe("my_list", ListSignals.SET, handler)
    agent.my_list = a_list
    assert len(agent.my_list) == len(a_list)
    handler.assert_called_once()

    agent.my_list = a_list
    assert len(agent.my_list) == len(a_list)
    handler.assert_called()
    agent.unobserve("my_list", ListSignals.SET, handler)

    # pop
    handler = Mock()
    agent.observe("my_list", ListSignals.REMOVED, handler)

    index = 4
    entry = agent.my_list.pop(index)
    assert entry == a_list.pop(index)
    assert len(agent.my_list) == len(a_list)
    handler.assert_called_once()
    agent.unobserve("my_list", ListSignals.REMOVED, handler)

    # insert
    handler = Mock()
    agent.observe("my_list", ListSignals.INSERTED, handler)
    agent.my_list.insert(0, 5)
    handler.assert_called()
    agent.unobserve("my_list", ListSignals.INSERTED, handler)

    # overwrite
    handler = Mock()
    agent.observe("my_list", ListSignals.REPLACED, handler)
    agent.my_list[0] = 10
    assert agent.my_list[0] == 10
    handler.assert_called_once()
    agent.unobserve("my_list", ListSignals.REPLACED, handler)

    # combine two lists
    handler = Mock()
    agent.observe("my_list", ListSignals.APPENDED, handler)
    a_list = [1, 2, 3, 4, 5]
    agent.my_list = a_list
    assert len(agent.my_list) == len(a_list)
    agent.my_list += a_list
    assert len(agent.my_list) == 2 * len(a_list)
    handler.assert_called()

    # some more non signalling functionality tests
    assert 5 in agent.my_list
    assert agent.my_list.index(5) == 4


def test_Message():
    """Test Message."""

    class MyAgent(Agent, HasEmitters):
        some_attribute = Observable()

        def __init__(self, model, value):
            super().__init__(model)
            self.some_attribute = value

    def on_change(signal: Message):
        assert signal.name == "some_attribute"
        assert signal.signal_type == ObservableSignals.CHANGED
        assert signal.additional_kwargs["old"] == 10
        assert signal.additional_kwargs["new"] == 5
        assert signal.owner == agent
        assert signal.additional_kwargs == {
            "old": 10,
            "new": 5,
        }

        items = dir(signal)
        for entry in ["name", "signal_type", "owner", "additional_kwargs"]:
            assert entry in items

    model = Model(rng=42)
    agent = MyAgent(model, 10)
    agent.observe("some_attribute", ObservableSignals.CHANGED, on_change)
    agent.some_attribute = 5


def test_computed_property():
    """Test @computed_property."""

    class MyAgent(Agent, HasEmitters):
        some_other_attribute = Observable()

        def __init__(self, model, value):
            super().__init__(model)
            self.some_other_attribute = value

        @computed_property
        def some_attribute(self):
            return self.some_other_attribute * 2

    model = Model(rng=42)
    agent = MyAgent(model, 10)
    # Initial Access (Calculates 10 * 2)
    assert agent.some_attribute == 20

    # Dependency Tracking
    handler = Mock()
    agent.observe("some_attribute", ObservableSignals.CHANGED, handler)

    agent.some_other_attribute = 9  # Update Observable dependency

    # ComputedState._set_dirty triggers owner.notify immediately
    handler.assert_called_once()

    agent.unobserve("some_attribute", ObservableSignals.CHANGED, handler)

    # Value Update
    handler = Mock()
    agent.observe("some_attribute", ObservableSignals.CHANGED, handler)

    assert agent.some_attribute == 18  # Re-calculation happens here

    # Note: Accessing the value does NOT trigger 'change' again,
    # it was triggered when the dirty flag was set by the parent.
    handler.assert_not_called()

    agent.unobserve("some_attribute", ObservableSignals.CHANGED, handler)

    # Cyclical dependencies
    # Scenario: A computed property tries to modify an observable
    # that it also reads (or that is currently locked).
    class CyclicalAgent(Agent, HasEmitters):
        o1 = Observable()

        def __init__(self, model, value):
            super().__init__(model)
            self.o1 = value

        @computed_property
        def c1(self):
            # c1 depends on o1 (read) but also tries to write to it.
            # Writing to o1 triggers notify -> sets c1 dirty -> checks cycles.
            # But here we are *inside* c1 evaluation.
            self.o1 = self.o1 - 1
            return self.o1

    agent = CyclicalAgent(model, 10)

    # Error should be raised when we try to evaluate the property
    with pytest.raises(ValueError, match="cyclical dependency"):
        _ = agent.c1


@pytest.mark.parametrize("interruption", ["notification", "peek"])
def test_cycle_tracking_survives_an_interruption(interruption):
    """A notification or a peek() during an evaluation doesn't hide a cycle (#4234)."""

    class Pair(HasEmitters):
        a = Observable()
        b = Observable()

        @computed_property
        def helper(self):
            return self.b

        @computed_property
        def result(self):
            value = self.a
            if interruption == "notification":
                self.b = 10  # has a subscriber, so this sends CHANGED
            else:
                self.peek("helper")
            self.a = value + 1
            return value

    pair = Pair()
    pair.a, pair.b = 1, 2
    handler = Mock()  # kept alive here, as subscriptions are weak references
    pair.observe("b", ObservableSignals.CHANGED, handler)

    with pytest.raises(ValueError, match="cyclical dependency"):
        _ = pair.result
    assert core._EVALUATIONS == []


def test_reading_a_computed_property_keeps_no_reference():
    """After a read, nothing in the evaluation tracking keeps the object alive."""

    class Account(HasEmitters):
        balance = Observable()

        def __init__(self):
            super().__init__()
            self.balance = 100

        @computed_property
        def doubled(self):
            return self.balance * 2

    account = Account()
    assert account.doubled == 200
    assert core._EVALUATIONS == []
    ref = weakref.ref(account)
    del account
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize(
    ("batched", "seen"), [(False, [(1, 0), (2, 0)]), (True, [(2, 3)])]
)
def test_computation_writes_and_observers_read(batched, seen):
    """Writing twice is no cycle, and what observers read is no dependency.

    In a batch, the observer only runs once the batch ends, and the batch's own
    read of the written value doesn't count either.
    """

    class Triple(HasEmitters):
        a = Observable()
        b = Observable()
        c = Observable()

        @computed_property
        def result(self):
            self.b = self.a
            self.b = self.a + 1
            self.c = self.a + 2
            return self.a

    triple = Triple()
    triple.a, triple.b, triple.c = 1, 0, 0
    reads = []

    def read_b_and_c(signal):
        reads.append((triple.b, triple.c))

    triple.observe("b", ObservableSignals.CHANGED, read_b_and_c)

    with triple.batch() if batched else contextlib.nullcontext():
        assert triple.result == 1
    assert reads == seen
    assert dict(triple._computed_result.parents[triple]) == {"a": 1}


def test_observer_writing_what_the_computation_read_raises():
    """A write by an observer is still checked against the computation's reads."""

    class Loop(HasEmitters):
        a = Observable()
        b = Observable()

        @computed_property
        def result(self):
            self.b = self.a + 1
            return self.a

    loop = Loop()
    loop.a, loop.b = 1, 0

    def write_a(signal):
        loop.a = 5

    loop.observe("b", ObservableSignals.CHANGED, write_a)

    with pytest.raises(ValueError, match="cyclical dependency"):
        _ = loop.result


def test_computed_dynamic_dependencies():
    """Test that dependencies are correctly pruned (cleared) when code paths change.

    This ensures that if a computed property stops using a dependency (e.g. via an if/else),
    it stops listening to that dependency (Zombie Dependencies).
    """

    class DynamicAgent(Agent, HasEmitters):
        use_a = Observable()
        val_a = Observable()
        val_b = Observable()

        def __init__(self, model):
            super().__init__(model)
            self.use_a = True
            self.val_a = 10
            self.val_b = 20

        @computed_property
        def result(self):
            if self.use_a:
                return self.val_a
            else:
                return self.val_b

    model = Model(rng=42)
    agent = DynamicAgent(model)

    # Use Path A (depends on val_a)
    assert agent.result == 10

    # Switch to Path B (should now depend ONLY on val_b)
    agent.use_a = False
    assert agent.result == 20

    # Modify 'val_a'
    # Since we are on Path B, changes to val_a should be ignored.
    handler = Mock()
    agent.observe("result", ObservableSignals.CHANGED, handler)

    agent.val_a = 999  # Should NOT trigger 'result' change
    handler.assert_not_called()

    # Modify 'val_b'
    # This SHOULD trigger a notification
    agent.val_b = 30
    handler.assert_called_once()
    assert agent.result == 30


def test_chained_computations():
    """Test that a computed property can depend on another computed property."""

    class ChainedAgent(Agent, HasEmitters):
        base = Observable()

        def __init__(self, model, val):
            super().__init__(model)
            self.base = val

        @computed_property
        def intermediate(self):
            # When this runs, CURRENT_COMPUTED should be 'final'
            return self.base * 2

        @computed_property
        def final(self):
            # This sets CURRENT_COMPUTED = final_state
            # Then it accesses self.intermediate
            return self.intermediate + 1

    model = Model(rng=42)
    agent = ChainedAgent(model, 10)

    # Trigger the chain
    # Access final -> Sets CURRENT_COMPUTED = final -> Access intermediate
    # intermediate sees CURRENT_COMPUTED is final -> registers dependency
    assert agent.final == 21

    # Verify dependency flows through the chain
    # Changing 'base' should invalidate 'intermediate', which invalidates 'final'
    agent.base = 20
    assert agent.final == 41


def test_dead_parent_fallback():
    """Test defensive check for garbage collected parents."""

    class SimpleAgent(Agent, HasEmitters):
        @computed_property
        def prop(self):
            return 1

    model = Model(rng=42)
    agent = SimpleAgent(model)

    _ = agent.prop

    # Get the internal state object (name is _computed_{func_name})
    state = agent._computed_prop

    # Mark it dirty so it enters the re-evaluation check loop
    state.is_dirty = True

    # Mock parents.items() to simulate a dead parent (None key).
    # WeakKeyDictionary usually prevents this, so we must mock it to hit the defensive line.
    with patch.object(state.parents, "items", return_value=[(None, {})]):
        # Accessing the property calls the wrapper.
        # It sees is_dirty=True -> iterates parents -> finds None -> sets changed=True
        val = agent.prop

    # parents disappearing
    # Ensure it re-calculated
    assert val == 1


def test_list_support():
    """Test using list of strings for name and signal_type in observe/unobserve."""

    class MyAgent(Agent, HasEmitters):
        attr1 = Observable()
        attr2 = Observable()
        attr3 = Observable()

        def __init__(self, model):
            super().__init__(model)
            self.attr1 = 1
            self.attr2 = 2
            self.attr3 = 3

    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()

    # Test observe with list of names
    agent.observe(["attr1", "attr2"], ObservableSignals.CHANGED, handler)

    # Check subscriptions
    assert handler in [
        ref()
        for ref in agent.subscribers[("attr1", ObservableSignals.CHANGED)].values()
    ]
    assert handler in [
        ref()
        for ref in agent.subscribers[("attr2", ObservableSignals.CHANGED)].values()
    ]
    assert handler not in [
        ref()
        for ref in agent.subscribers[("attr3", ObservableSignals.CHANGED)].values()
    ]

    # Test unobserve with list of names
    agent.unobserve(["attr1", "attr2"], ObservableSignals.CHANGED, handler)
    assert handler not in [
        ref()
        for ref in agent.subscribers[("attr1", ObservableSignals.CHANGED)].values()
    ]
    assert handler not in [
        ref()
        for ref in agent.subscribers[("attr2", ObservableSignals.CHANGED)].values()
    ]


def test_emit():
    """Test emit decorator."""

    class TestSignals(SignalType):
        BEFORE = "before"
        AFTER = "after"

    class MyModel(Model):
        def __init__(self, rng=42):
            super().__init__(rng=rng)

        @emit("test", TestSignals.BEFORE, when="before")
        def test_before(self, value):
            pass

        @emit("test", TestSignals.AFTER, when="after")
        def test_after(self, some_value=None):
            pass

    model = MyModel()

    handler_before = Mock()
    model.observe("test", signal_type=TestSignals.BEFORE, handler=handler_before)

    handler_after = Mock()
    model.observe("test", signal_type=TestSignals.AFTER, handler=handler_after)

    model.test_before(10)
    handler_before.assert_called_once_with(
        Message(
            name="test",
            signal_type=TestSignals.BEFORE,
            owner=model,
            additional_kwargs={"args": (10,)},
        )
    )
    handler_after.assert_not_called()

    model.test_after(some_value=10)
    handler_after.assert_called_once_with(
        Message(
            name="test",
            signal_type=TestSignals.AFTER,
            owner=model,
            additional_kwargs={"args": (), "some_value": 10},
        )
    )


def test_computed_property_dependencies():
    """Test that @computed_property can use dependencies to track @emit."""

    class MockAgent(Agent, HasEmitters):
        def __init__(self, model):
            super().__init__(model)
            self.count = 0
            self.count_all = 0
            self.payload = None

        @emit("test", "test_signal")
        def fire_event(self, payload):
            self.payload = payload

        @emit("test", "other_signal")
        def fire_other_event(self, payload):
            self.payload = payload

        @computed_property(dependencies=[("test", "test_signal")])
        def reactive_state(self):
            self.count += 1
            return f"Processed: {self.payload}"

        @computed_property(dependencies=[("test",)])
        def reactive_state_all(self):
            self.count_all += 1
            return f"Processed ALL: {self.payload}"

    model = Model(rng=42)
    agent = MockAgent(model)

    # Triggers computation and wires dependencies
    assert agent.reactive_state == "Processed: None"
    assert agent.count == 1

    assert agent.reactive_state_all == "Processed ALL: None"
    assert agent.count_all == 1

    _ = agent.reactive_state
    assert agent.count == 1

    _ = agent.reactive_state_all
    assert agent.count_all == 1

    agent.fire_event("Hello")

    # Both properties should catch this and recalculate
    assert agent.reactive_state == "Processed: Hello"
    assert agent.count == 2

    assert agent.reactive_state_all == "Processed ALL: Hello"
    assert agent.count_all == 2

    agent.fire_other_event("World")
    assert agent.reactive_state == "Processed: Hello"
    assert agent.count == 2

    assert agent.reactive_state_all == "Processed ALL: World"
    assert agent.count_all == 3


class CrowdModel(Model):
    """A model with a computed property that has an explicit and a dynamic dependency."""

    capacity = Observable()

    def __init__(self):  # noqa: D107
        super().__init__()
        self.capacity = 10

    @computed_property(dependencies=[("agents", ModelSignals.AGENT_ADDED)])
    def pressure(self):  # noqa: D102
        return len(self.agents) / self.capacity


def test_explicit_emit_dependency_recomputes_with_dynamic_dependency():
    """Test recomputation with an explicit model signal and a dynamic Observable dependency."""
    model = CrowdModel()

    Agent.create_agents(model, 3)
    assert model.pressure == pytest.approx(0.3)

    Agent.create_agents(model, 2)
    assert model.pressure == pytest.approx(0.5)


def test_handler_reads_the_new_value_with_an_explicit_dependency():
    """An explicit dependency also reaches the computed property before the handlers."""
    model = CrowdModel()
    seen = []

    def on_change(signal):
        seen.append((signal.name, model.pressure))

    model.observe("agents", ModelSignals.AGENT_ADDED, on_change)
    assert model.pressure == 0
    model.observe("pressure", ObservableSignals.CHANGED, on_change)
    Agent(model)

    assert seen == [("agents", 0.1), ("pressure", 0.1)]


def test_dynamic_dependency_recomputes():
    """Test that changes to dynamically tracked dependencies trigger recomputation."""

    class Model(HasEmitters):
        a = Observable()
        b = Observable()

        @computed_property
        def total(self):
            return self.a + self.b

    model = Model()
    model.a = 1
    model.b = 2

    assert model.total == 3

    model.b = 5

    assert model.total == 6


def test_computed_property_skips_recompute_when_dependency_changes_back():
    """Test recomputation when a dependency changes and returns to its original value."""
    evaluations = []

    class Model(HasEmitters):
        a = Observable()

        @computed_property
        def total(self):
            evaluations.append(1)
            return self.a * 2

    model = Model()
    model.a = 1

    assert model.total == 2
    assert len(evaluations) == 1

    model.a = 2
    model.a = 1

    assert model.total == 2
    assert len(evaluations) == 1


def test_computed_property_chain_stops_at_unchanged_value():
    """A level that returns the same value doesn't cause a new evaluation above it."""
    evaluations = []

    class Chain(HasEmitters):
        a = Observable()

        @computed_property
        def first(self):
            evaluations.append("first")
            return self.a * 2

        @computed_property
        def second(self):
            evaluations.append("second")
            return self.first > 0

        @computed_property
        def third(self):
            evaluations.append("third")
            return not self.second

    chain = Chain()
    chain.a = 1
    assert chain.third is False
    assert sorted(evaluations) == ["first", "second", "third"]

    evaluations.clear()
    chain.a = 2
    assert chain.third is False
    assert evaluations == ["first", "second"]


def test_ObservableList_negative_index_normalization():
    """Test that __setitem__ with negative index emits normalized positive index."""

    class MyAgent(Agent, HasEmitters):
        my_list = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            self.my_list = [1, 2, 3]

    # replaced
    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()
    agent.observe("my_list", ListSignals.REPLACED, handler)

    # Replace last element with -1
    agent.my_list[-1] = 99
    assert agent.my_list[2] == 99
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={"index": 2, "old": 3, "new": 99},
        )
    )

    # Replace first element with -len
    handler.reset_mock()
    agent.my_list[-3] = 50
    assert agent.my_list[0] == 50
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={"index": 0, "old": 1, "new": 50},
        )
    )

    # removed
    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()
    agent.observe("my_list", ListSignals.REMOVED, handler)

    # Delete last element with -1
    del agent.my_list[-1]
    assert list(agent.my_list) == [1, 2]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REMOVED,
            owner=agent,
            additional_kwargs={"index": 2, "old": 3},
        )
    )

    # Delete first element with -2 (on now 2-element list)
    handler.reset_mock()
    del agent.my_list[-2]
    assert list(agent.my_list) == [2]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REMOVED,
            owner=agent,
            additional_kwargs={"index": 0, "old": 1},
        )
    )

    # inserted
    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()
    agent.observe("my_list", ListSignals.INSERTED, handler)

    # Insert with -1 (before last element, normalized to index 2)
    agent.my_list.insert(-1, 99)
    assert list(agent.my_list) == [1, 2, 99, 3]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.INSERTED,
            owner=agent,
            additional_kwargs={"index": 2, "new": 99},
        )
    )

    # Insert with large negative (clamped to 0)
    handler.reset_mock()
    agent.my_list.insert(-100, 50)
    assert agent.my_list[0] == 50
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.INSERTED,
            owner=agent,
            additional_kwargs={"index": 0, "new": 50},
        )
    )

    # Insert beyond length (clamped to len)
    handler.reset_mock()
    current_len = len(agent.my_list)
    agent.my_list.insert(100, 77)
    assert agent.my_list[-1] == 77
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.INSERTED,
            owner=agent,
            additional_kwargs={"index": current_len, "new": 77},
        )
    )


def test_ObservableList_slice_setitem():
    """Test that __setitem__ with a slice emits a REPLACED signal with normalized index."""

    class MyAgent(Agent, HasEmitters):
        my_list = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            self.my_list = [1, 2, 3, 4, 5]

    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()
    agent.observe("my_list", ListSignals.REPLACED, handler)

    # Replace a slice
    agent.my_list[1:3] = [20, 30]
    assert list(agent.my_list) == [1, 20, 30, 4, 5]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={
                "index": slice(1, 3, 1),
                "old": [2, 3],
                "new": [20, 30],
            },
        )
    )

    # Replace with different length (shrink)
    handler.reset_mock()
    agent.my_list[1:4] = [99]
    assert list(agent.my_list) == [1, 99, 5]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={
                "index": slice(1, 4, 1),
                "old": [20, 30, 4],
                "new": [99],
            },
        )
    )

    # Replace with a generator
    handler.reset_mock()
    agent.my_list[0:2] = (x * 10 for x in range(3))
    assert list(agent.my_list) == [0, 10, 20, 5]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={
                "index": slice(0, 2, 1),
                "old": [1, 99],
                "new": [0, 10, 20],
            },
        )
    )

    # Replace with negative slice
    handler.reset_mock()
    agent.my_list[-2:] = [10, 20, 30]
    assert list(agent.my_list) == [0, 10, 10, 20, 30]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REPLACED,
            owner=agent,
            additional_kwargs={
                "index": slice(2, 4, 1),
                "old": [20, 5],
                "new": [10, 20, 30],
            },
        )
    )


def test_overridden_observable_is_not_registered():
    """Test that a property overriding an inherited Observable is not registered."""

    class Parent(HasEmitters):
        value = Observable()

    class Child(Parent):
        @property
        def value(self):
            return 100

    assert "value" not in Child.observables


def test_inherited_observable_remains_registered():
    """Test that an inherited Observable remains registered when not overridden."""

    class Parent(HasEmitters):
        value = Observable()

    class Child(Parent):
        pass

    assert "value" in Child.observables


def test_overridden_observable_remains_registered():
    """Test that an Observable overriding an inherited Observable is registered."""

    class Parent(HasEmitters):
        value = Observable()

    class Child(Parent):
        value = Observable()

    assert "value" in Child.observables


def test_non_observable_attribute_overrides_inherited_observable():
    """Test that a regular class attribute overriding an inherited Observable is not registered."""

    class Parent(HasEmitters):
        value = Observable()

    class Child(Parent):
        value = 42

    assert "value" not in Child.observables


def test_overridden_emitter_remains_registered():
    """Test that a method overriding an @emit method keeps its signal observable."""

    class Parent(HasEmitters):
        @emit("value", "changed")
        def update(self):
            pass

    class Child(Parent):
        def update(self):
            super().update()

    child = Child()
    handler = Mock()
    child.observe("value", "changed", handler)
    child.update()
    handler.assert_called_once()

    class CountingModel(Model):
        def deregister_agent(self, agent):
            super().deregister_agent(agent)

    assert ModelSignals.AGENT_REMOVED in CountingModel.observables["agents"]


def test_emitted_signals_declares_signals_sent_with_notify():
    """A signal declared in emitted_signals can be observed and sent with notify."""

    class Sender(HasEmitters):
        emitted_signals: ClassVar[dict] = {"value": {"changed"}}

    sender = Sender()
    handler = Mock()
    sender.observe("value", "changed", handler)
    sender.notify("value", "changed", amount=3)

    handler.assert_called_once()
    assert handler.call_args.args[0].additional_kwargs == {"amount": 3}


def test_emitted_signals_combine_with_emit_and_are_inherited():
    """Declared signals combine with @emit signals and are inherited."""

    class Parent(HasEmitters):
        emitted_signals: ClassVar[dict] = {"value": {"declared"}}

        @emit("value", "decorated")
        def update(self):
            pass

    class Child(Parent):
        emitted_signals: ClassVar[dict] = {"other": {"declared"}}

    assert Parent.observables["value"] == frozenset({"declared", "decorated"})
    assert Child.observables["value"] == frozenset({"declared", "decorated"})
    assert Child.observables["other"] == frozenset({"declared"})


def test_undeclared_signal_cannot_be_observed():
    """A signal that is neither declared nor emitted cannot be observed."""

    class Sender(HasEmitters):
        emitted_signals: ClassVar[dict] = {"value": {"changed"}}

    with pytest.raises(ValueError):
        Sender().observe("value", "other", Mock())


@pytest.mark.parametrize(
    "signals",
    [
        ModelSignals.TIME_ADVANCING,
        "changed",
        [1],
        ["started"],
        ("started",),
        {"started": 1},
    ],
    ids=["enum", "str", "int", "list", "tuple", "dict"],
)
def test_emitted_signals_must_be_a_set_of_signals(signals):
    """A single signal or a value that isn't a signal fails when the class is made."""
    with pytest.raises(TypeError, match="emitted_signals of Sender"):

        class Sender(HasEmitters):
            emitted_signals: ClassVar[dict] = {"value": signals}


def test_emitted_signals_rejects_an_enum_of_numbers():
    """An enum whose members aren't strings is not a set of signal types."""

    class Numbers(enum.IntEnum):
        ONE = 1

    with pytest.raises(TypeError, match="emitted_signals of Sender"):

        class Sender(HasEmitters):
            emitted_signals: ClassVar[dict] = {"value": Numbers}


class PhaseSignals(SignalType):
    """Signals of a model with phases."""

    STARTED = "started"
    ENDED = "ended"


class ExtraPhaseSignals(SignalType):
    """More signals for the same phases."""

    PAUSED = "paused"


def test_emitted_signals_accepts_an_enum():
    """An enum declares all its members under one name, next to other names."""

    class Phased(Model):
        emitted_signals: ClassVar[dict] = {"phases": PhaseSignals}

    assert Phased.observables["phases"] == frozenset(PhaseSignals)
    # the names inherited from Model are kept
    assert ModelSignals.TIME_ADVANCING in Phased.observables["model"]

    model = Phased()
    handler = Mock()
    model.observe("phases", PhaseSignals.STARTED, handler)
    model.notify("phases", PhaseSignals.STARTED)
    handler.assert_called_once()


def test_emitted_signals_extends_a_name_with_another_enum():
    """A subclass adds signals to an inherited name by declaring a new enum."""

    class Phased(HasEmitters):
        emitted_signals: ClassVar[dict] = {"phases": PhaseSignals}

    class Pausing(Phased):
        emitted_signals: ClassVar[dict] = {"phases": ExtraPhaseSignals}

    assert Pausing.observables["phases"] == frozenset(PhaseSignals) | frozenset(
        ExtraPhaseSignals
    )
    assert Phased.observables["phases"] == frozenset(PhaseSignals)


def test_emitted_signals_reject_a_shared_value_under_one_name():
    """Members of two enums with the same value under one name raise."""

    class Checkpoint(SignalType):
        TIME_ADVANCING = "time_advancing"

    with pytest.raises(
        TypeError,
        match=r"Checkpoint\.TIME_ADVANCING and ModelSignals\.TIME_ADVANCING of Checked",
    ):

        class Checked(Model):
            emitted_signals: ClassVar[dict] = {"model": Checkpoint}

    class Finished(SignalType):
        ENDED = "ended"

    with pytest.raises(TypeError, match="the same value 'ended' under 'phases'"):

        class Sender(HasEmitters):
            emitted_signals: ClassVar[dict] = {"phases": PhaseSignals}

            @emit("phases", Finished.ENDED)
            def finish(self):
                pass


def test_emitted_signals_allow_the_same_signal_twice():
    """The same member twice, or a string next to its member, is one signal."""

    class Sender(HasEmitters):
        emitted_signals: ClassVar[dict] = {"phases": {PhaseSignals.ENDED, "started"}}

        @emit("phases", PhaseSignals.STARTED)
        def start(self):
            pass

    class Child(Sender):
        emitted_signals: ClassVar[dict] = {"phases": PhaseSignals}

    assert Child.observables["phases"] == frozenset(PhaseSignals)


def test_emitted_signals_error_shows_the_declared_enum():
    """The error for an enum that isn't a SignalType shows the enum itself."""

    class PlainPhases(enum.Enum):
        START = "start"

    with pytest.raises(TypeError, match=r"which are strings.*not <enum 'PlainPhases'>"):

        class Sender(HasEmitters):
            emitted_signals: ClassVar[dict] = {"phases": PlainPhases}


def test_observables_holds_frozensets():
    """Every name maps to a frozenset, which also finds the string value."""

    class Sender(HasEmitters):
        value = Observable()
        items = ObservableList()
        emitted_signals: ClassVar[dict] = {"phases": PhaseSignals}

        @computed_property
        def doubled(self):
            return self.value * 2

    for name in ["value", "items", "doubled", "phases"]:
        assert isinstance(Sender.observables[name], frozenset)
    assert "changed" in Sender.observables["value"]
    assert ListSignals.APPENDED in Sender.observables["items"]


@pytest.mark.parametrize("declared_with", ["emitted_signals", "emit"])
def test_emitter_name_cannot_be_an_observable(declared_with):
    """An emitter name that is also an observable raises when the class is made."""
    with pytest.raises(TypeError, match="'energy' of Battery can't be both"):
        if declared_with == "emitted_signals":

            class Battery(HasEmitters):
                energy = Observable()
                emitted_signals: ClassVar[dict] = {"energy": {"depleted"}}

        else:

            class Battery(HasEmitters):
                energy = Observable()

                @emit("energy", "depleted")
                def drain(self):
                    pass


def test_emitter_name_cannot_be_an_inherited_observable():
    """The clash is also found when the observable comes from a parent class."""

    class Base(HasEmitters):
        energy = Observable()

    with pytest.raises(TypeError, match="'energy' of Battery can't be both"):

        class Battery(Base):
            emitted_signals: ClassVar[dict] = {"energy": {"depleted"}}


def test_emit_and_notify_share_an_emitter_name():
    """A signal sent through emit and with notify under one name is declared once."""

    class Sender(HasEmitters):
        emitted_signals: ClassVar[dict] = {"phases": {PhaseSignals.ENDED}}

        @emit("phases", PhaseSignals.ENDED)
        def end(self):
            pass

        def end_quietly(self):
            self.notify("phases", PhaseSignals.ENDED)

    assert Sender.observables["phases"] == frozenset({PhaseSignals.ENDED})


def test_ObservableList_slice_delitem():
    """Test that __delitem__ with a slice emits a REMOVED signal with normalized index."""

    class MyAgent(Agent, HasEmitters):
        my_list = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            self.my_list = [1, 2, 3, 4, 5]

    model = Model(rng=42)
    agent = MyAgent(model)
    handler = Mock()
    agent.observe("my_list", ListSignals.REMOVED, handler)

    del agent.my_list[1:3]
    assert list(agent.my_list) == [1, 4, 5]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REMOVED,
            owner=agent,
            additional_kwargs={"index": slice(1, 3, 1), "old": [2, 3]},
        )
    )

    # Step slice
    handler.reset_mock()
    agent.my_list = [1, 2, 3, 4, 5]
    handler.reset_mock()
    del agent.my_list[::2]
    assert list(agent.my_list) == [2, 4]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REMOVED,
            owner=agent,
            additional_kwargs={"index": slice(0, 5, 2), "old": [1, 3, 5]},
        )
    )

    # Negative slice
    handler.reset_mock()
    agent.my_list = [1, 2, 3, 4, 5]
    handler.reset_mock()
    del agent.my_list[-3:-1]
    assert list(agent.my_list) == [1, 2, 5]
    handler.assert_called_once_with(
        Message(
            name="my_list",
            signal_type=ListSignals.REMOVED,
            owner=agent,
            additional_kwargs={"index": slice(2, 4, 1), "old": [3, 4]},
        )
    )


@pytest.mark.parametrize(
    ("values", "index"),
    [
        ([1, 2, 3, 4, 5], slice(None, None, -1)),
        ([1, 2, 3, 4, 5], slice(None, None, -2)),
        ([1, 2, 3, 4, 5], slice(3, None, -1)),
        ([1, 2, 3, 4, 5], slice(10, -10, -2)),
        ([1, 2, 3, 4, 5], slice(4, 0, -2)),
        ([1, 2, 3, 4, 5], slice(None, -1, -1)),
        ([1, 2, 3, 4, 5], slice(-99, None, -1)),
        ([], slice(None, None, -1)),
    ],
)
@pytest.mark.parametrize("delete", [False, True])
def test_observable_list_reverse_slice(values, index, delete):
    """Reverse slice mutations match lists and report the affected values."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = values
    expected = list(values)
    old = expected[index]
    start, stop, step = index.indices(len(values))
    if start < 0:
        normalized_index = slice(0, 0, step)
    else:
        normalized_index = slice(start, None if stop < 0 else stop, step)
    assert values[normalized_index] == old
    handler = Mock()
    signal_type = ListSignals.REMOVED if delete else ListSignals.REPLACED
    owner.observe("items", signal_type, handler)

    if delete:
        del expected[index]
        del owner.items[index]
        payload = {"index": normalized_index, "old": old}
    else:
        replacement = [value * 10 for value in old]
        expected[index] = replacement
        owner.items[index] = iter(replacement)
        payload = {"index": normalized_index, "old": old, "new": replacement}

    assert list(owner.items) == expected
    handler.assert_called_once_with(
        Message(
            name="items",
            signal_type=signal_type,
            owner=owner,
            additional_kwargs=payload,
        )
    )


def test_observable_list_reverse_slice_assignment_wrong_size():
    """Invalid extended slice assignments leave values and signals unchanged."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = [1, 2, 3]
    handler = Mock()
    owner.observe("items", ALL, handler)

    with pytest.raises(ValueError, match="attempt to assign sequence of size 0"):
        owner.items[::-1] = []

    assert list(owner.items) == [1, 2, 3]
    handler.assert_not_called()


@pytest.mark.parametrize("delete", [False, True])
def test_observable_list_reverse_slice_batch(delete):
    """Batched reverse slice mutations retain the complete original snapshot."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = [1, 2, 3]
    handler = Mock()
    owner.observe("items", ListSignals.SET, handler)

    with owner.batch():
        if delete:
            del owner.items[::-1]
        else:
            owner.items[::-1] = [4, 5, 6]
        handler.assert_not_called()

    expected = [] if delete else [6, 5, 4]
    assert list(owner.items) == expected
    handler.assert_called_once_with(
        Message(
            name="items",
            signal_type=ListSignals.SET,
            owner=owner,
            additional_kwargs={"old": [1, 2, 3], "new": expected},
        )
    )


@pytest.mark.parametrize("batched", [False, True])
def test_observable_list_set_payload_is_snapshot(batched):
    """Assigning a one-shot iterable emits the stored values, batched or not."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = [1, 2]
    handler = Mock()
    owner.observe("items", ListSignals.SET, handler)

    values = (x * 2 for x in range(3))
    if batched:
        with owner.batch():
            owner.items = values
    else:
        owner.items = values

    handler.assert_called_once_with(
        Message(
            name="items",
            signal_type=ListSignals.SET,
            owner=owner,
            additional_kwargs={"old": [1, 2], "new": [0, 2, 4]},
        )
    )

    # Later mutations of the stored list must not reach the delivered payload.
    owner.items.append(6)
    assert handler.call_args.args[0].additional_kwargs["new"] == [0, 2, 4]


def test_observable_list_set_old_payload_is_detached():
    """The SET old payload is neither the shared fallback nor the replaced list."""

    class Owner(HasEmitters):
        items = ObservableList()

    first, second = Owner(), Owner()
    handler = Mock()
    for owner in (first, second):
        owner.observe("items", ListSignals.SET, handler)
        owner.observe("items", ListSignals.APPENDED, handler)

    first.items = [1]
    old = handler.call_args.args[0].additional_kwargs["old"]
    assert old == []
    old.append("stale")
    second.items = [2]
    assert handler.call_args.args[0].additional_kwargs["old"] == []

    first.items = [3]
    old = handler.call_args.args[0].additional_kwargs["old"]
    assert old == [1]
    handler.reset_mock()
    old.append(4)
    handler.assert_not_called()
    assert list(first.items) == [3]


def test_observable_list_mutation():
    """Test that in-place mutations of ObservableList trigger computed property updates."""

    class ListAgent(Agent, HasEmitters):
        inventory = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            self.inventory = [1, 2]

        @computed_property
        def inventory_size(self):
            return len(self.inventory)

    model = Model(rng=42)
    agent = ListAgent(model)

    # Initial access builds the dependency graph and caches the value
    assert agent.inventory_size == 2

    # In-place mutation
    # Append
    agent.inventory.append(3)
    assert agent.inventory_size == 3

    # Remove
    agent.inventory.remove(1)
    assert agent.inventory_size == 2

    state = agent._computed_inventory_size
    value = state.parents[agent]["inventory"]
    assert value is None


def test_observable_list_out_of_range_negative_index():
    """Test that out-of-range negative indices raise IndexError like a plain list.

    Previously the index was wrapped once (index + len) without a bounds check,
    so e.g. ``lst[-4]`` on a 3-element list silently targeted ``lst[-1]``.
    """

    class ListAgent(Agent, HasEmitters):
        inventory = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            self.inventory = [1, 2, 3]

    model = Model(rng=42)
    agent = ListAgent(model)
    handler = Mock()
    agent.observe("inventory", ALL, handler)

    with pytest.raises(IndexError):
        agent.inventory[-4] = 99
    with pytest.raises(IndexError):
        del agent.inventory[-4]

    assert list(agent.inventory) == [1, 2, 3]
    handler.assert_not_called()

    # in-range negative indices still work
    agent.inventory[-1] = 30
    del agent.inventory[-3]
    assert list(agent.inventory) == [2, 30]


def test_all_sentinel():
    """Test the ALL sentinel."""
    import pickle  # noqa: PLC0415

    sentinel = _AllSentinel()

    assert sentinel == ALL
    assert sentinel is ALL
    assert str(sentinel) == str(ALL)
    assert repr(sentinel) == repr(ALL)
    assert hash(sentinel) == hash(ALL)

    a = pickle.loads(pickle.dumps(sentinel))  # noqa: S301
    assert a is ALL


def test_class_level_subscribe():
    """Test that subscriptions can be made at the class level and inherited by instances."""

    class DummyAgent(HasEmitters):
        state = Observable()

    handler_calls = []

    def my_handler(msg):
        old_val = msg.additional_kwargs.get("old")
        new_val = msg.additional_kwargs.get("new")
        handler_calls.append((old_val, new_val))

    DummyAgent.observe_class("state", ObservableSignals.CHANGED, my_handler)

    agent1 = DummyAgent()
    agent2 = DummyAgent()

    agent1.state = "active"
    assert len(handler_calls) == 1
    assert handler_calls[0] == (None, "active")

    agent2.state = "inactive"
    assert len(handler_calls) == 2
    assert handler_calls[1] == (None, "inactive")

    agent1.state = "done"
    assert len(handler_calls) == 3
    assert handler_calls[2] == ("active", "done")


def test_class_level_subscribe_covers_subclasses():
    """A subscription on a base class reaches instances of its subclasses, not of siblings."""

    class Animal(HasEmitters):
        energy = Observable()

    class Sheep(Animal):
        pass

    class Wolf(Animal):
        pass

    calls = []

    def on_energy(msg):
        calls.append((type(msg.owner).__name__, msg.additional_kwargs["new"]))

    sheep, wolf, animal = Sheep(), Wolf(), Animal()

    Animal.observe_class("energy", ObservableSignals.CHANGED, on_energy)
    sheep.energy = 1
    wolf.energy = 2
    animal.energy = 3
    assert calls == [("Sheep", 1), ("Wolf", 2), ("Animal", 3)]

    # Inside a batch, the flush finds the base-class subscription too
    with sheep.batch():
        sheep.energy = 4
        sheep.energy = 5
    assert calls[-1] == ("Sheep", 5)
    assert len(calls) == 4

    calls.clear()
    Animal.unobserve_class("energy", ObservableSignals.CHANGED, on_energy)
    Sheep.observe_class("energy", ObservableSignals.CHANGED, on_energy)
    sheep.energy = 6
    wolf.energy = 7
    animal.energy = 8
    assert calls == [("Sheep", 6)]

    # Subscribing on both a base and a subclass reaches a subclass instance twice
    Animal.observe_class("energy", ObservableSignals.CHANGED, on_energy)
    calls.clear()
    sheep.energy = 9
    assert calls == [("Sheep", 9), ("Sheep", 9)]
    Animal.clear_all_class_subscriptions("energy")
    calls.clear()
    wolf.energy = 10
    assert calls == []

    # Every user model subclasses Model
    class MyModel(Model):
        pass

    added = []

    def on_added(msg):
        added.append(type(msg.owner).__name__)

    Model.observe_class("agents", ModelSignals.AGENT_ADDED, on_added)
    try:
        Agent(MyModel(rng=1))
    finally:
        Model.unobserve_class("agents", ModelSignals.AGENT_ADDED, on_added)
    assert added == ["MyModel"]


def test_unobserve_class():
    """Test that class-level subscriptions can be unobserved."""

    class DummyAgent(HasEmitters):
        state = Observable()

    handler_calls = []

    def my_handler(msg):
        handler_calls.append(msg.additional_kwargs.get("new"))

    DummyAgent.observe_class("state", ObservableSignals.CHANGED, my_handler)
    agent1 = DummyAgent()
    agent1.state = "active"
    assert len(handler_calls) == 1

    DummyAgent.unobserve_class("state", ObservableSignals.CHANGED, my_handler)
    agent1.state = "inactive"
    assert len(handler_calls) == 1


def test_clear_all_class_subscriptions():
    """Test that all class-level subscriptions can be cleared."""

    class DummyAgent(HasEmitters):
        state = Observable()

    handler_calls = []

    def my_handler(msg):
        handler_calls.append(msg.additional_kwargs.get("new"))

    DummyAgent.observe_class("state", ObservableSignals.CHANGED, my_handler)
    agent1 = DummyAgent()
    agent1.state = "active"
    assert len(handler_calls) == 1

    DummyAgent.clear_all_class_subscriptions("state")
    agent1.state = "inactive"
    assert len(handler_calls) == 1


@pytest.mark.parametrize("level", ["instance", "class"])
def test_unobserve_inside_handler(level):
    """A handler can unsubscribe itself, and subscribe another, while a signal is sent."""

    class Farmer(HasEmitters):
        wealth = Observable()

    farmer = Farmer()
    if level == "instance":
        observe, unobserve = farmer.observe, farmer.unobserve
    else:
        observe, unobserve = Farmer.observe_class, Farmer.unobserve_class
    calls = []

    def later(signal):
        calls.append(("later", signal.additional_kwargs["new"]))

    def once(signal):
        calls.append(("once", signal.additional_kwargs["new"]))
        unobserve("wealth", ObservableSignals.CHANGED, once)
        observe("wealth", ObservableSignals.CHANGED, later)

    observe("wealth", ObservableSignals.CHANGED, once)
    for wealth in (1, 2, 3):
        farmer.wealth = wealth

    assert calls == [("once", 1), ("later", 2), ("later", 3)]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("unobserve", [("first", 1), ("other", 1), ("first", 2)]),
        ("observe", [("first", 1), ("first", 2), ("other", 2)]),
    ],
)
@pytest.mark.parametrize("target_level", ["instance", "class"])
def test_handler_changing_another_subscription(change, expected, target_level):
    """A handler that (un)subscribes another one changes it from the next signal."""

    class Farmer(HasEmitters):
        wealth = Observable()

    farmer = Farmer()
    calls = []

    if target_level == "instance":
        observe, unobserve = farmer.observe, farmer.unobserve
    else:
        observe, unobserve = Farmer.observe_class, Farmer.unobserve_class

    def other(signal):
        calls.append(("other", signal.additional_kwargs["new"]))

    def first(signal):
        calls.append(("first", signal.additional_kwargs["new"]))
        if signal.additional_kwargs["new"] == 1:
            (observe if change == "observe" else unobserve)(
                "wealth", ObservableSignals.CHANGED, other
            )

    farmer.observe("wealth", ObservableSignals.CHANGED, first)
    if change == "unobserve":
        observe("wealth", ObservableSignals.CHANGED, other)
    farmer.wealth = 1
    farmer.wealth = 2

    assert calls == expected


@pytest.mark.parametrize("with_live_handler", [False, True])
def test_dead_handlers_pruned_without_undoing_unobserve(with_live_handler):
    """Pruning a dead handler keeps an unobserve made while the signal was sent."""

    class Farmer(HasEmitters):
        wealth = Observable()

    class Listener:
        def handler(self, signal):
            """Never called: the listener is gone before the signal."""

    farmer = Farmer()
    once_calls, live_calls = [], []

    def once(signal):
        once_calls.append(signal.additional_kwargs["new"])
        farmer.unobserve("wealth", ObservableSignals.CHANGED, once)

    def live(signal):
        live_calls.append(signal.additional_kwargs["new"])

    # Keep listener alive for subscription, then drop it before emitting
    listener = Listener()
    farmer.observe("wealth", ObservableSignals.CHANGED, listener.handler)
    farmer.observe("wealth", ObservableSignals.CHANGED, once)
    if with_live_handler:
        farmer.observe("wealth", ObservableSignals.CHANGED, live)
    del listener
    gc.collect()

    farmer.wealth = 1
    farmer.wealth = 2

    assert once_calls == [1]
    assert live_calls == ([1, 2] if with_live_handler else [])
    key = ("wealth", ObservableSignals.CHANGED)
    remaining = [ref() for ref in farmer.subscribers.get(key, {}).values()]
    assert remaining == ([live] if with_live_handler else [])


def test_peek():
    """Test that peek safely retrieves Observables, computed properties, and standard attributes."""

    class PeekAgent(Agent, HasEmitters):
        acceleration = Observable(fallback_value=2.0)

        def __init__(self, model):
            super().__init__(model)
            self.acceleration = 2.0
            self.target_station = 100.0  # standard float

        @computed_property
        def speed(self):
            return self.acceleration * 5.0

        @computed_property
        def tracked_state(self):
            # Standard access registers a dependency
            return self.speed

        @computed_property
        def untracked_state(self):
            # Peek access should NOT register a dependency
            return self.peek("speed")

    model = Model(rng=42)
    agent = PeekAgent(model)

    # Case 1: Standard attribute lookup degrades gracefully
    assert agent.peek("target_station") == 100.0

    # Case 2: Standard Observable lookup works
    assert agent.peek("acceleration") == 2.0

    # Case 3: Computed Property natively evaluates through descriptor
    assert agent.peek("speed") == 10.0

    # Case 4: Verify Dependency Blinding
    # Eagerly evaluate both properties to construct the dependency graph
    _ = agent.tracked_state
    _ = agent.untracked_state

    # Access the internal ComputedState objects
    tracked_comp_state = agent._computed_tracked_state
    untracked_comp_state = agent._computed_untracked_state

    # tracked_state should have 'speed' as a recorded parent
    assert agent in tracked_comp_state.parents
    assert "speed" in tracked_comp_state.parents[agent]

    # untracked_state should have NO parents because peek suspended CURRENT_COMPUTED
    assert not untracked_comp_state.parents

    # Mutate the root dependency
    agent.acceleration = 4.0

    # tracked_state is flagged dirty because its dependency (speed) was updated
    assert tracked_comp_state.is_dirty is True

    # untracked_state remains clean because the framework does not know it looked at speed
    assert untracked_comp_state.is_dirty is False


class CopyEmitter(HasEmitters):
    """Emitter for the copy and pickle tests; defined here so pickle can find it."""

    value = Observable()

    def __init__(self):
        """Create the emitter."""
        super().__init__()
        self.value = 0


class SlottedCopyEmitter(CopyEmitter):
    """Emitter with __slots__, which changes the state returned by __getstate__."""

    __slots__ = ("extra",)

    def __init__(self):
        """Create the emitter."""
        super().__init__()
        self.extra = "kept"


class CopyListener:
    """Records the values it is notified of through a weakly referenced handler."""

    def __init__(self, emitter):
        """Subscribe to the emitter."""
        self.emitter = emitter
        self.received = []
        emitter.observe("value", ObservableSignals.CHANGED, self.on_change)

    def on_change(self, signal):
        """Record the new value."""
        self.received.append(signal.additional_kwargs["new"])


def _pickle_round_trip(obj):
    return pickle.loads(pickle.dumps(obj))  # noqa: S301


@pytest.mark.parametrize("copy_model", [copy.deepcopy, _pickle_round_trip])
@pytest.mark.parametrize("signal_before_copy", [True, False])
def test_explicit_dependency_after_copy(copy_model, signal_before_copy):
    """A copy recomputes for an explicit dependency that signals before or after copying."""
    model = CrowdModel()
    Agent.create_agents(model, 3)
    assert model.pressure == pytest.approx(0.3)

    if signal_before_copy:
        Agent.create_agents(model, 2)
    copied = copy_model(model)
    if not signal_before_copy:
        Agent.create_agents(copied, 2)

    assert copied.pressure == pytest.approx(0.5)


copiers = pytest.mark.parametrize(
    "copier", [copy.deepcopy, _pickle_round_trip], ids=["deepcopy", "pickle"]
)


@copiers
@pytest.mark.parametrize("emitter_class", [CopyEmitter, SlottedCopyEmitter])
def test_has_emitters_subscribers_survive_copy(copier, emitter_class):
    """Copies of an emitter notify the copied subscribers, not the originals."""
    emitter = emitter_class()
    listener = CopyListener(emitter)

    emitter_copy, listener_copy = copier((emitter, listener))

    emitter_copy.value = 1
    assert listener_copy.received == [1]
    assert listener.received == []

    # Copying must leave the live emitter and its weak references untouched.
    emitter.value = 2
    assert listener.received == [2]
    assert listener_copy.received == [1]


@copiers
def test_has_emitters_slots_survive_copy(copier):
    """State kept in __slots__ is restored next to the subscribers."""
    emitter = SlottedCopyEmitter()
    emitter.extra = "changed"
    listener = CopyListener(emitter)

    emitter_copy, listener_copy = copier((emitter, listener))

    assert emitter_copy.extra == "changed"
    emitter_copy.value = 1
    assert listener_copy.received == [1]


@copiers
def test_has_emitters_copy_drops_dead_subscribers(copier):
    """Subscribers that were already garbage collected are not copied."""
    emitter = CopyEmitter()
    listener = CopyListener(emitter)
    assert emitter._has_subscribers("value", ObservableSignals.CHANGED)

    del listener
    gc.collect()

    emitter_copy = copier(emitter)

    assert not emitter_copy._has_subscribers("value", ObservableSignals.CHANGED)


@copiers
def test_has_emitters_copy_keeps_live_and_drops_dead_subscribers(copier):
    """Only the subscribers that are still alive are carried over to the copy."""
    emitter = CopyEmitter()
    dead = CopyListener(emitter)
    alive = CopyListener(emitter)

    del dead
    gc.collect()

    emitter_copy, alive_copy = copier((emitter, alive))

    refs = emitter_copy.subscribers[("value", ObservableSignals.CHANGED)].values()
    assert [ref() for ref in refs] == [alive_copy.on_change]


@copiers
def test_has_emitters_bound_method_is_rebound_to_the_copy(copier):
    """A bound-method handler follows its owner into the copy."""
    emitter = CopyEmitter()
    listener = CopyListener(emitter)

    emitter_copy, listener_copy = copier((emitter, listener))

    key = ("value", ObservableSignals.CHANGED)
    (copy_ref,) = emitter_copy.subscribers[key].values()
    assert copy_ref().__self__ is listener_copy
    assert listener_copy.emitter is emitter_copy

    # The original stays bound to the original listener.
    (original_ref,) = emitter.subscribers[key].values()
    assert original_ref().__self__ is listener


@pytest.mark.parametrize("factory", [list, dict, set])
@pytest.mark.parametrize("subscribed", [False, True])
def test_observable_collections(factory, subscribed):
    """Collections remain assignable and equal values do not notify."""

    class Holder(HasEmitters):
        data = Observable()

    obj = Holder()
    obj.data = factory()
    handler = Mock()
    if subscribed:
        obj.observe("data", ObservableSignals.CHANGED, handler)
    obj.data = factory()
    handler.assert_not_called()
    new = factory([("a", 1)] if factory is dict else [1])
    obj.data = new
    assert obj.data is new
    assert handler.call_count == int(subscribed)


@pytest.mark.parametrize("kind", ["list", "array", "object"])
def test_observable_in_place_changes_are_not_observed(kind):
    """Only assignment signals, not mutations of the stored object."""

    class Holder(HasEmitters):
        data = Observable()

    class Mutable:
        value = 0

    obj = Holder()
    obj.data = {"list": [0, 0], "array": np.array([0, 0]), "object": Mutable()}[kind]
    handler = Mock()
    obj.observe("data", ObservableSignals.CHANGED, handler)
    if kind == "object":
        obj.data.value = 1
    else:
        obj.data[0] = 1
    handler.assert_not_called()


@pytest.mark.parametrize("subscribed", [False, True])
def test_observable_array_assignment(subscribed):
    """Multi-element arrays always count as changed on assignment."""

    class Holder(HasEmitters):
        data = Observable()

    obj = Holder()
    obj.data = np.array([1, 2])
    handler = Mock()
    if subscribed:
        obj.observe("data", ObservableSignals.CHANGED, handler)
    for values in ([1, 2], [3, 4], [float("nan"), 4]):
        previous = obj.data
        new = np.array(values)
        obj.data = new
        assert obj.data is new
        if subscribed:
            assert handler.call_args[0][0].additional_kwargs["old"] is previous
            assert handler.call_args[0][0].additional_kwargs["new"] is new
    assert handler.call_count == 3 * int(subscribed)


@pytest.mark.parametrize("batched", [False, True])
def test_observable_array_computed_dependency(batched):
    """Array dependencies invalidate and recompute, including after batching."""

    class Holder(HasEmitters):
        data = Observable()

        @computed_property
        def total(self):
            return self.data.sum()

    obj = Holder()
    obj.data = np.array([1, 2])
    assert obj.total == 3
    if batched:
        with obj.batch():
            obj.data = np.array([3, 4])
            obj.data = np.array([5, 6])
        assert obj.total == 11
    else:
        obj.data = np.array([3, 4])
        assert obj.total == 7
        obj.data = np.array([3, 4])
        assert obj.total == 7


def test_observable_list_batches_array_values():
    """ObservableList's net-change comparison also tolerates array elements."""

    class Holder(HasEmitters):
        data = ObservableList()

    obj = Holder()
    obj.data = [np.array([1, 2])]
    handler = Mock()
    obj.observe("data", ListSignals.SET, handler)
    with obj.batch():
        obj.data[0] = np.array([3, 4])
    handler.assert_called_once()


@pytest.mark.parametrize(
    ("old", "new", "changed"),
    [
        (1, 1, False),
        (1, 2, True),
        (None, None, False),
        ("a", "a", False),
        ((1, 2), (1, 2), False),
        ([1], [1], False),
        ([1], [2], True),
        ({"a": 1}, {"a": 1}, False),
        ({1}, {1}, False),
        (np.array(1), np.array(1), False),
        (np.array([1]), np.array([1]), False),
        (np.array([1, 2]), np.array([1, 2]), True),
        (np.array([float("nan"), 2]), np.array([float("nan"), 2]), True),
        (float("nan"), float("nan"), True),
    ],
)
def test_has_changed(old, new, changed):
    """Keep ordinary comparison semantics and handle ambiguous arrays."""
    assert _has_changed(old, new) is changed


@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_has_changed_ambiguous_comparison(error):
    """Both comparison and truth conversion errors count as changed."""

    class AmbiguousTruth:
        def __bool__(self):
            raise error("no single truth value")

    class AmbiguousComparison:
        def __ne__(self, other):
            return AmbiguousTruth()

    class InvalidComparison:
        def __ne__(self, other):
            raise error("comparison unavailable")

    assert _has_changed(AmbiguousComparison(), 1)
    assert _has_changed(InvalidComparison(), 1)


def test_has_changed_propagates_other_errors():
    """Do not hide errors unrelated to ambiguous comparison."""

    class Broken:
        def __ne__(self, other):
            raise RuntimeError("broken comparison")

    with pytest.raises(RuntimeError, match="broken comparison"):
        _has_changed(Broken(), 1)


class FallbackModel(HasEmitters):
    """A HasEmitters with an Observable with and one without a fallback value."""

    with_fallback = Observable(fallback_value=5)
    without_fallback = Observable()

    @computed_property
    def doubled(self):
        """Return twice the Observable with a fallback value."""
        return 2 * self.with_fallback


def test_observable_fallback_value_before_assignment():
    """Reading an Observable before assignment returns its fallback value."""
    model = FallbackModel()
    assert model.with_fallback == 5
    assert model.doubled == 10


def test_observable_without_fallback_value_raises_before_assignment():
    """Without a fallback value, reading before assignment raises AttributeError."""
    model = FallbackModel()
    with pytest.raises(AttributeError):
        _ = model.without_fallback


def test_observable_fallback_value_is_old_value_of_first_assignment():
    """The first assignment reports the fallback value as old value."""
    model = FallbackModel()
    handler = Mock()
    model.observe("with_fallback", ObservableSignals.CHANGED, handler)

    model.with_fallback = 5  # equal to the fallback value: no change
    handler.assert_not_called()

    model.with_fallback = 6
    handler.assert_called_once()
    assert handler.call_args.args[0].additional_kwargs == {"old": 5, "new": 6}
    assert model.doubled == 12


def test_observable_without_fallback_value_first_old_value_is_none():
    """Without a fallback value, the first assignment reports None as old value."""
    model = FallbackModel()
    handler = Mock()
    model.observe("without_fallback", ObservableSignals.CHANGED, handler)

    model.without_fallback = 1
    assert handler.call_args.args[0].additional_kwargs == {"old": None, "new": 1}


def test_base_observable_set_raises():
    """BaseObservable leaves storing values and emitting signals to subclasses."""

    class Incomplete(BaseObservable):
        pass

    class Holder(HasEmitters):
        value = Incomplete()

    with pytest.raises(NotImplementedError, match="Incomplete"):
        Holder().value = 1


def test_generator_signal_types_register_observer():
    """Verify that generator-based signal types register observers properly."""

    class Model(HasEmitters):
        value = Observable()

    model = Model()
    calls = []

    def handler(signal):
        calls.append(signal)

    signal_types = (signal for signal in [ObservableSignals.CHANGED])

    model.observe("value", signal_types, handler)
    model.value = 10

    assert len(calls) == 1


@pytest.mark.parametrize("use_class", [False, True])
def test_observe_rejects_lambda_handler(use_class):
    """observe() and observe_class() fail fast when passed an inline lambda."""

    class TrackedModel(HasEmitters):
        value = Observable()

        def __init__(self):
            super().__init__()
            self.value = 0

    model = TrackedModel()
    subscribe = TrackedModel.observe_class if use_class else model.observe

    with pytest.raises(ValueError, match="alive"):
        subscribe("value", ObservableSignals.CHANGED, lambda m: None)

    assert not model._has_subscribers("value", ObservableSignals.CHANGED)


@pytest.mark.parametrize("use_class", [False, True])
def test_observe_rejects_inline_partial_and_dead_bound_method(use_class):
    """Handlers already collected at subscription raise ValueError; live ones work."""

    class TrackedModel(HasEmitters):
        value = Observable()

        def __init__(self):
            super().__init__()
            self.value = 0

    class TemporaryReceiver:
        def on_change(self, msg):
            seen.append(("method", msg.additional_kwargs["new"]))

    seen = []

    def record(tag, msg):
        seen.append((tag, msg.additional_kwargs["new"]))

    model = TrackedModel()
    subscribe = TrackedModel.observe_class if use_class else model.observe

    with pytest.raises(ValueError, match="alive"):
        subscribe("value", ObservableSignals.CHANGED, partial(record, "dead"))

    with pytest.raises(ValueError, match="alive"):
        subscribe(
            "value",
            ObservableSignals.CHANGED,
            TemporaryReceiver().on_change,
        )

    assert not model._has_subscribers("value", ObservableSignals.CHANGED)

    kept_partial = partial(record, "kept")
    kept_receiver = TemporaryReceiver()
    subscribe("value", ObservableSignals.CHANGED, kept_partial)
    subscribe("value", ObservableSignals.CHANGED, kept_receiver.on_change)
    model.value = 5
    assert seen == [("kept", 5), ("method", 5)]

    del kept_partial, kept_receiver
    gc.collect()
    model.value = 6
    assert seen == [("kept", 5), ("method", 5)]
    assert not model._has_subscribers("value", ObservableSignals.CHANGED)


@pytest.mark.parametrize("use_class", [False, True])
def test_observe_rejects_non_callable_and_non_weakrefable(use_class):
    """Non-callable and non-weakrefable handlers raise TypeError."""

    class TrackedModel(HasEmitters):
        value = Observable()

    class NoWeakRef:
        __slots__ = ()

        def __call__(self, msg):
            pass

    model = TrackedModel()
    subscribe = TrackedModel.observe_class if use_class else model.observe

    with pytest.raises(TypeError, match="callable"):
        subscribe("value", ObservableSignals.CHANGED, None)

    no_weakref = NoWeakRef()
    assert no_weakref(None) is None

    with pytest.raises(TypeError, match="weak referenceable"):
        subscribe("value", ObservableSignals.CHANGED, no_weakref)


def test_computed_property_deepcopy_and_pickle_track_copied_owner():
    """Deepcopy and pickle preserve reactive recomputation on the copied object."""
    orig = FallbackModel()
    assert orig.doubled == 10

    deep_copied = copy.deepcopy(orig)
    deep_copied.with_fallback = 12
    assert deep_copied.doubled == 24
    assert orig.doubled == 10

    unpickled = pickle.loads(pickle.dumps(orig))  # noqa: S301
    unpickled.with_fallback = 20
    assert unpickled.doubled == 40
    assert orig.doubled == 10


def _manual_computation(owner):
    """Computation for a manually created ComputedState; module-level so it pickles."""
    return owner.value * 2


class ManualStateHolder(HasEmitters):
    """Holder carrying a manually created ComputedState (no @computed_property)."""

    value = Observable()

    def __init__(self):
        """Create the holder."""
        super().__init__()
        self.value = 3


def test_computed_state_pickle_without_computed_property():
    """A manually created ComputedState restores its func from the pickle."""
    holder = ManualStateHolder()
    state = ComputedState(holder, "manual", _manual_computation)
    assert state.evaluate() == 6

    # A state doesn't keep its owner alive, so the owner is pickled along with it
    restored_holder, restored = pickle.loads(pickle.dumps((holder, state)))  # noqa: S301
    assert restored.func is _manual_computation
    assert restored.value == 6
    assert restored.owner is restored_holder

    restored_holder.value = 4
    assert restored.evaluate() == 8


class ListHolder(HasEmitters):
    """Holder of a list; defined here so pickle can find it."""

    items = ObservableList()

    def __init__(self):
        """Create the holder."""
        super().__init__()
        self.items = [1]


@copiers
def test_observable_list_follows_the_copy_of_its_owner(copier):
    """The list of a copied object sends its signals through the copy."""
    holder = ListHolder()
    holder_copy = copier(holder)
    holder_copy.items.append(2)

    assert holder.items == [1]
    assert holder_copy.items == [1, 2]
    assert holder_copy.items.owner is holder_copy


@pytest.mark.parametrize("uses", ["computed_property", "ObservableList"])
def test_removed_agent_stops_reacting_without_garbage_collector(uses):
    """Mesa itself doesn't keep a removed agent alive, so its handlers stop.

    Otherwise they are called until Python's garbage collector runs, and the results
    of a model depend on when that happens.
    """

    class Citizen(Agent, HasEmitters):
        trips = ObservableList()

        def __init__(self, model):
            super().__init__(model)
            model.observe("news", ObservableSignals.CHANGED, self.react)
            if uses == "ObservableList":
                self.trips = []
            else:
                assert self.mood == 0

        @computed_property
        def mood(self):
            return self.model.news * 2

        def react(self, signal):
            reactions.append(self.unique_id)

    class Country(Model):
        news = Observable(fallback_value=0)

    reactions = []
    model = Country(rng=42)
    Citizen.create_agents(model, 2)

    gc.disable()
    try:
        next(iter(model.agents)).remove()
        model.news = 1
    finally:
        gc.enable()
    assert reactions == [2]


@pytest.mark.parametrize("batched", [False, True])
def test_handler_removes_agent_before_its_computed_property_is_marked(batched):
    """An agent can be freed between its handler and its computed property."""

    class Citizen(Agent, HasEmitters):
        def __init__(self, model):
            super().__init__(model)
            model.observe("legitimacy", ObservableSignals.CHANGED, self.leave)
            assert self.grievance == 0

        @computed_property
        def grievance(self):
            return 1 - self.model.legitimacy

        def leave(self, signal):
            self.remove()

    class Country(Model):
        legitimacy = Observable(fallback_value=1)

    model = Country(rng=42)
    Citizen.create_agents(model, 2)
    with model.batch() if batched else contextlib.nullcontext():
        model.legitimacy = 0.5
    assert len(model.agents) == 0


class Firm(Agent, HasEmitters):
    """Agent with a computed property; defined here so pickle can find it."""

    @computed_property
    def profit(self):
        """Depends on two values of the model."""
        return self.model.price - self.model.wage


class Economy(Model):
    """Model whose handler removes agents and then does something else."""

    price = Observable(fallback_value=2)
    wage = Observable(fallback_value=1)

    def close_firms(self, signal):
        """Remove the firms with a loss, and change a value they depended on."""
        self.agents.select(lambda firm: firm.profit < 0).do("remove")
        self.wage = 0

    def close_and_save(self, signal):
        """Remove a firm and pickle the model."""
        next(iter(self.agents)).remove()
        self.saved = pickle.dumps(self)


def test_handler_removes_agents_and_changes_another_value():
    """The computed property of a freed agent can still get a signal."""
    model = Economy(rng=42)
    Firm.create_agents(model, 2)
    model.observe("price", ObservableSignals.CHANGED, model.close_firms)
    assert model.agents.get("profit") == [1, 1]
    model.price = 0
    assert len(model.agents) == 0


def test_handler_removes_agent_and_pickles_the_model():
    """The computed property of a freed agent doesn't get in the way of pickle."""
    model = Economy(rng=42)
    Firm.create_agents(model, 2)
    model.observe("price", ObservableSignals.CHANGED, model.close_and_save)
    assert model.agents.get("profit") == [1, 1]
    model.price = 0
    restored = pickle.loads(model.saved)  # noqa: S301
    assert restored.agents.get("profit") == [-1]


class _Firm(HasEmitters):
    """Pays its budget to its staff."""

    budget = Observable()
    staff = Observable()

    @computed_property
    def pay(self):
        self.calculated.append("pay")
        return self.budget / self.staff

    @computed_property
    def offer(self):
        try:
            return self.pay
        except ZeroDivisionError:
            return 0

    @computed_property
    def is_rich(self):
        return self.budget > 50

    @computed_property
    def plan(self):
        self.calculated.append("plan")
        return self.staff, self.is_rich

    def __init__(self):
        super().__init__()
        self.calculated = []
        self.budget = 100
        self.staff = 1


class _Worker(HasEmitters):
    """Only needs to know what the firm pays while it has a job there."""

    employed = Observable()

    @computed_property
    def wage(self):
        if self.firm.budget > 0 and self.employed:
            return self.firm.pay
        return 0

    def __init__(self, firm):
        super().__init__()
        self.firm = firm
        self.employed = True


@pytest.mark.parametrize("copier", [lambda obj: obj, copy.deepcopy, _pickle_round_trip])
def test_computed_property_does_not_compute_what_it_no_longer_needs(copier):
    """What it has read is checked in the order of reading, up to the first change."""
    worker = _Worker(_Firm())
    assert worker.wage == 100
    worker = copier(worker)
    firm = worker.firm

    # The last worker leaves, so the firm can't calculate what it pays per worker
    firm.calculated.clear()
    worker.employed = False
    firm.staff = 0
    assert worker.wage == 0
    assert firm.calculated == []

    # With a worker again it is needed, so the error is raised every time
    worker.employed = True
    for _ in range(2):
        with pytest.raises(ZeroDivisionError):
            _ = worker.wage
    firm.staff = 2
    assert worker.wage == 50


@pytest.mark.parametrize("copier", [lambda obj: obj, copy.deepcopy, _pickle_round_trip])
def test_computed_property_handles_an_error(copier):
    """It follows a value that can't be computed for a while."""
    firm = _Firm()
    for staff, offer in [(0, 0), (4, 25), (0, 0), (0, 0), (5, 20)]:
        firm.staff = staff
        assert firm.offer == offer
        firm = copier(firm)


@pytest.mark.parametrize("name", ["pay", "offer"])
def test_observer_hears_about_changes_after_an_error(name):
    """Also when nothing but the observer reads the computed property."""
    firm = _Firm()
    heard = []

    def read(signal):
        try:
            heard.append(getattr(firm, name))
        except ZeroDivisionError:
            heard.append(0)

    firm.observe(name, ObservableSignals.CHANGED, read)
    assert getattr(firm, name) == 100
    for staff in (0, 4, 0, 5):
        firm.staff = staff
    assert heard == [0, 25, 0, 20]


def test_computed_property_reads_attributes_that_are_not_set_yet():
    """It changes when they are set, and may set one itself."""

    class Robot(HasEmitters):
        target = Observable()
        tasks = ObservableList()
        plan = Observable()

        @computed_property
        def is_busy(self):
            return getattr(self, "target", None) is not None or hasattr(self, "tasks")

        @computed_property
        def next_step(self):
            if not hasattr(self, "plan"):
                self.plan = "start"
            return self.plan

    robots = Robot(), Robot()
    assert not any(robot.is_busy for robot in robots)
    robots[0].target = (3, 4)
    robots[1].tasks = ["clean"]
    assert all(robot.is_busy for robot in robots)

    assert robots[0].next_step == "start"
    robots[0].plan = "go"
    assert robots[0].next_step == "go"


def test_computed_property_repairs_a_value_that_failed():
    """The error from checking for changes isn't raised once the value is fine again."""

    class Investor(HasEmitters):
        invests = False

        @computed_property
        def pay(self):
            if self.invests:
                self.firm.staff = 2
            return self.firm.pay

    investor = Investor()
    investor.firm = _Firm()
    assert investor.pay == 100
    investor.firm.staff = 0
    investor.invests = True
    assert investor.pay == 50


def test_computed_property_reads_a_failed_value_again():
    """The error from checking for changes is raised once, then the value is computed."""

    class Farm(HasEmitters):
        workers = Observable()
        helpers = 0  # not an Observable, so changing it sends no signal

        @computed_property
        def share(self):
            return 100 / (self.workers + self.helpers)

    class Owner(HasEmitters):
        @computed_property
        def share(self):
            try:
                return self.farm.share
            except ZeroDivisionError:
                self.farm.helpers = 2
                return self.farm.share

    owner = Owner()
    owner.farm = Farm()
    owner.farm.workers = 4
    assert owner.share == 25
    owner.farm.workers = 0
    assert owner.share == 50


def test_computed_property_raises_the_error_of_what_it_reads():
    """Not the error of what it read before, if it doesn't read that anymore."""

    class Worker(HasEmitters):
        firm = None  # not an Observable

        @computed_property
        def pay(self):
            return self.firm.pay

    worker = Worker()
    worker.firm = _Firm()
    assert worker.pay == 100
    worker.firm.staff = 0

    other = _Firm()
    other.budget = None
    with pytest.raises(TypeError):
        _ = other.pay
    # Keep the first firm, so that Mesa checks it first
    first, worker.firm = worker.firm, other
    with pytest.raises(TypeError):
        _ = worker.pay
    with pytest.raises(ZeroDivisionError):
        _ = first.pay


def test_computed_property_after_an_object_is_gone():
    """What it read from that object can't change anymore, so only the rest is checked."""

    class Worker(HasEmitters):
        hours = Observable()

        @computed_property
        def wage(self):
            firm = self.firm()
            return (firm.pay if firm else 0) + self.hours

    firm = _Firm()
    worker = Worker()
    worker.firm = weakref.ref(firm)
    worker.hours = 8
    assert worker.wage == 108
    del firm
    gc.collect()
    worker.hours = 7
    assert worker.wage == 7


def test_handled_error_does_not_keep_an_object_alive():
    """Python frees it right away, also without its garbage collector."""

    class Worker(HasEmitters):
        @computed_property
        def offer(self):
            try:
                return self.firm().pay
            except ZeroDivisionError:
                return 0

    firm = _Firm()
    worker = Worker()
    worker.firm = weakref.ref(firm)
    assert worker.offer == 100
    gc.disable()
    try:
        firm.staff = 0
        assert worker.offer == 0
        del firm
        assert worker.firm() is None
    finally:
        gc.enable()


def test_computed_property_chain_computes_a_failing_value_once():
    """Each step may handle the error, but the value isn't computed again for it."""
    calculated = []

    class Firm(HasEmitters):
        staff = Observable()

        @computed_property
        def price(self):
            calculated.append(self)
            return (self.supplier.price if self.supplier else 0) + 1 / self.staff

        def __init__(self, supplier=None):
            super().__init__()
            self.supplier = supplier
            self.staff = 1

    firms = [Firm()]
    for _ in range(4):
        firms.append(Firm(supplier=firms[-1]))
    assert firms[-1].price == 5

    calculated.clear()
    firms[0].staff = 0
    with pytest.raises(ZeroDivisionError):
        _ = firms[-1].price
    assert calculated == firms

    calculated.clear()
    firms[0].staff = 2
    assert firms[-1].price == 4.5
    assert calculated == firms[::-1]  # after an error, the last one starts


def test_computed_property_only_depends_on_what_it_reads():
    """Not on what those values depend on, also if both have changed."""
    firm = _Firm()
    assert firm.plan == (1, True)
    firm.staff, firm.budget = 2, 200
    assert firm.plan == (2, True)

    firm.calculated.clear()
    firm.budget = 300  # still rich
    assert firm.plan == (2, True)
    assert firm.calculated == []
    firm.budget = 0
    assert firm.plan == (2, False)


def test_computed_property_dirty_check_with_unchanged_parents_skips_recompute():
    """A dirty computed property whose parents are unchanged is not recomputed."""
    calls = []

    class Source(HasEmitters):
        v = Observable(fallback_value=1)

    class Tracked(HasEmitters):
        x = Observable(fallback_value=1)

        def __init__(self, source):
            """Create the tracked object reading from ``source``."""
            super().__init__()
            self.source = source

        @computed_property
        def total(self):
            """Sum both parents' values, recording the call."""
            calls.append((self.x, self.source.v))
            return self.x + self.source.v

    obj = Tracked(Source())
    assert obj.total == 2

    # Dirty without any parent changing (e.g. a batched net-zero change):
    # the dirty check must walk every parent, find no change, and skip
    # recomputation while clearing the dirty flag.
    obj._computed_total.is_dirty = True
    assert obj.total == 2
    assert calls == [(1, 1)]
    assert obj._computed_total.is_dirty is False


@pytest.mark.parametrize("level", ["instance", "class"])
def test_empty_callable_observer_stays_subscribed(level):
    """A live callable buffer must not be treated as a collected observer."""

    class Emitter(HasEmitters):
        value = Observable()

    class Recorder:
        def __init__(self):
            self.pending = []
            self.recorded = []

        def __len__(self):
            return len(self.pending)

        def __call__(self, signal):
            self.pending.append(signal.additional_kwargs["new"])
            self.recorded.extend(self.pending)
            self.pending.clear()

    emitter = Emitter()
    recorder = Recorder()

    if level == "instance":
        observe, unobserve = emitter.observe, emitter.unobserve
    else:
        observe, unobserve = Emitter.observe_class, Emitter.unobserve_class

    def other(signal):
        pass

    observe("value", ObservableSignals.CHANGED, recorder)
    observe("value", ObservableSignals.CHANGED, other)
    unobserve("value", ObservableSignals.CHANGED, other)

    dead = Recorder()
    observe("value", ObservableSignals.CHANGED, dead)
    del dead
    gc.collect()

    emitter.value = 1
    emitter.value = 2

    assert recorder.recorded == [1, 2]

    unobserve("value", ObservableSignals.CHANGED, recorder)
    emitter.value = 3

    assert recorder.recorded == [1, 2]


@pytest.mark.parametrize("batched", [False, True])
def test_observable_list_inplace_add_preserves_reference(batched):
    """Augmented assignment extends the same observable list."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = [1]
    items = owner.items
    handler = Mock()
    owner.observe("items", ALL, handler)

    if batched:
        with owner.batch():
            owner.items += [2]
        handler.assert_called_once_with(
            Message(
                name="items",
                signal_type=ListSignals.SET,
                owner=owner,
                additional_kwargs={"old": [1], "new": [1, 2]},
            )
        )
    else:
        owner.items += [2]
        handler.assert_called_once_with(
            Message(
                name="items",
                signal_type=ListSignals.APPENDED,
                owner=owner,
                additional_kwargs={"index": 1, "new": 2},
            )
        )

    assert owner.items is items
    items.append(3)
    assert list(owner.items) == [1, 2, 3]


def test_signaling_list_equality():
    """SignalingList compares by contents with plain lists and other SignalingLists."""

    class Bag(HasEmitters):
        items = ObservableList()

        def __init__(self, initial):
            super().__init__()
            self.items = initial

    a = Bag([1, 2])
    b = Bag([1, 2])
    c = Bag([1, 3])

    expected = [1, 2]
    assert a.items == [1, 2]
    assert expected == a.items
    assert a.items == b.items
    assert a.items != [1, 3]
    assert a.items != c.items
    assert a.items != (1, 2)


def test_signaling_list_sorts_and_copies_like_a_list():
    """SignalingList has sort and copy like a list."""

    class Bag(HasEmitters):
        items = ObservableList()

        def __init__(self, initial):
            super().__init__()
            self.items = initial

    bag = Bag([3, 1, 2])
    handler = Mock()
    bag.observe("items", ALL, handler)

    bag.items.sort(reverse=True)
    assert bag.items == [3, 2, 1]
    handler.assert_called_once_with(
        Message(
            name="items",
            signal_type=ListSignals.REPLACED,
            owner=bag,
            additional_kwargs={
                "index": slice(0, 3, 1),
                "old": [3, 1, 2],
                "new": [3, 2, 1],
            },
        )
    )

    for copied in (bag.items.copy(), copy.copy(bag.items)):
        copied.append(0)
        assert type(copied) is list
        assert bag.items == [3, 2, 1]
    handler.assert_called_once()


def test_signaling_list_concatenates_and_repeats_like_a_list():
    """SignalingList supports + and * like a list, giving plain lists."""

    class Bag(HasEmitters):
        items = ObservableList()

        def __init__(self, initial):
            super().__init__()
            self.items = initial

    bag = Bag([1, 2])
    other = Bag([3])
    handler = Mock()
    bag.observe("items", ALL, handler)

    for result, expected in [
        (bag.items + [3], [1, 2, 3]),  # noqa: RUF005
        ([0] + bag.items, [0, 1, 2]),  # noqa: RUF005
        (bag.items + other.items, [1, 2, 3]),
        (bag.items * 2, [1, 2, 1, 2]),
        (2 * bag.items, [1, 2, 1, 2]),
    ]:
        assert type(result) is list
        assert result == expected
    with pytest.raises(TypeError):
        bag.items + (3,)  # noqa: RUF005
    handler.assert_not_called()

    items = bag.items
    bag.items *= 2
    assert bag.items is items
    assert bag.items == [1, 2, 1, 2]
    handler.assert_called_once_with(
        Message(
            name="items",
            signal_type=ListSignals.REPLACED,
            owner=bag,
            additional_kwargs={
                "index": slice(0, 2, 1),
                "old": [1, 2],
                "new": [1, 2, 1, 2],
            },
        )
    )


@pytest.mark.parametrize("batched", [False, True])
def test_replaced_observable_list_no_longer_emits(batched):
    """Mutations of an old list cannot notify or taint its owner's current list."""

    class Owner(HasEmitters):
        items = ObservableList()

    owner = Owner()
    owner.items = [1, 2]
    previous = owner.items
    owner.items = [3]
    handler = Mock()
    owner.observe("items", ALL, handler)

    def mutate_previous():
        previous.append(4)
        previous.insert(0, 5)
        previous[0] = 6
        previous[1:2] = [7]
        del previous[1]

    if batched:
        with owner.batch():
            mutate_previous()
            owner.items.append(8)
        handler.assert_called_once_with(
            Message(
                name="items",
                signal_type=ListSignals.SET,
                owner=owner,
                additional_kwargs={"old": [3], "new": [3, 8]},
            )
        )
    else:
        mutate_previous()
        handler.assert_not_called()
        owner.items.append(8)
        handler.assert_called_once_with(
            Message(
                name="items",
                signal_type=ListSignals.APPENDED,
                owner=owner,
                additional_kwargs={"index": 1, "new": 8},
            )
        )

    assert list(previous) == [6, 2, 4]
    assert list(owner.items) == [3, 8]


def test_signaling_list_atomic_reverse_and_clear():
    """Reverse and clear emit a single atomic signal and preserve list identity."""

    class Bag(HasEmitters):
        items = ObservableList()

        def __init__(self, initial):
            super().__init__()
            self.items = initial

    bag = Bag([1, 2, 3, 4])
    items = bag.items
    seen_states = []

    def on_signal(msg):
        seen_states.append((msg.signal_type, msg.additional_kwargs, list(bag.items)))

    bag.observe("items", ALL, on_signal)

    bag.items.reverse()
    assert bag.items is items
    assert bag.items == [4, 3, 2, 1]
    assert seen_states == [
        (
            ListSignals.REPLACED,
            {"index": slice(0, 4, 1), "old": [1, 2, 3, 4], "new": [4, 3, 2, 1]},
            [4, 3, 2, 1],
        )
    ]

    seen_states.clear()
    bag.items.clear()
    assert bag.items is items
    assert bag.items == []
    assert seen_states == [
        (
            ListSignals.REMOVED,
            {"index": slice(0, 4, 1), "old": [4, 3, 2, 1]},
            [],
        )
    ]

    seen_states.clear()
    bag.items.clear()
    assert seen_states == []


class _Listener:  # noqa: PLW1641, it is meant to be unhashable
    """Records the signals it gets; defining __eq__ makes it unhashable."""

    def __init__(self, log=None):
        self.calls = [] if log is None else log

    def __eq__(self, other):
        return self is other

    def handler(self, signal):
        self.calls.append((self, signal.additional_kwargs["new"]))


def test_observing_a_handler_twice_calls_it_once():
    """A second observe keeps one subscription, which one unobserve removes."""
    emitter = CopyEmitter()
    listener = _Listener()

    emitter.observe("value", ObservableSignals.CHANGED, listener.handler)
    emitter.observe("value", ObservableSignals.CHANGED, listener.handler)
    emitter.value = 1
    emitter.unobserve("value", ObservableSignals.CHANGED, listener.handler)
    emitter.value = 2

    assert listener.calls == [(listener, 1)]


def test_unobserve_keeps_the_order_of_the_other_handlers():
    """Handlers are called in the order they subscribed, also after an unobserve."""
    emitter = CopyEmitter()
    log = []
    listeners = [_Listener(log) for _ in range(4)]
    for listener in listeners:
        emitter.observe("value", ObservableSignals.CHANGED, listener.handler)

    emitter.unobserve("value", ObservableSignals.CHANGED, listeners[1].handler)
    emitter.value = 1

    assert [listener for listener, _ in log] == [
        listeners[0],
        listeners[2],
        listeners[3],
    ]


def test_handler_of_an_unhashable_object_can_be_observed_and_unobserved():
    """An object that defines __eq__ without __hash__ can still subscribe."""
    emitter = CopyEmitter()
    listener = _Listener()
    with pytest.raises(TypeError):
        hash(listener)

    emitter.observe("value", ObservableSignals.CHANGED, listener.handler)
    emitter.value = 1
    emitter.unobserve("value", ObservableSignals.CHANGED, listener.handler)
    emitter.value = 2

    assert listener.calls == [(listener, 1)]


def test_observe_replaces_a_dead_handler_under_the_same_key():
    """A new object can get the id of a collected one; it is still subscribed.

    It is called after the handlers that subscribed after the dead one, since
    handlers are called in the order they subscribed.
    """
    emitter = CopyEmitter()
    log = []
    listener = _Listener(log)
    later = _Listener(log)
    emitter.observe("value", ObservableSignals.CHANGED, listener.handler)
    key = ("value", ObservableSignals.CHANGED)
    (handler_key,) = emitter.subscribers[key]
    emitter.observe("value", ObservableSignals.CHANGED, later.handler)

    # What is left under that key once a listener with this id was collected
    gone = _Listener()
    dead_ref = weakref.WeakMethod(gone.handler)
    del gone
    gc.collect()
    assert dead_ref() is None
    emitter.subscribers[key][handler_key] = dead_ref

    emitter.observe("value", ObservableSignals.CHANGED, listener.handler)
    emitter.value = 1

    assert log == [(later, 1), (listener, 1)]


class _Taxpayer(HasEmitters):
    """Two computed properties that depend on the same Observable."""

    income = Observable()

    @computed_property
    def tax(self):
        return self.income * 0.5

    @computed_property
    def savings(self):
        return self.income - self.tax

    rent = Observable()

    @computed_property
    def left(self):
        return self.savings - self.rent

    def __init__(self):
        super().__init__()
        self.income = 100
        self.rent = 0
        self.seen = []

    def on_change(self, signal):
        self.seen.append((signal.name, self.income, self.tax, self.savings))


@pytest.mark.parametrize("read_between", [False, True])
@pytest.mark.parametrize("observed", ["income", "tax", "savings"])
def test_handler_reads_the_new_value_of_computed_properties(observed, read_between):
    """A handler never reads an outdated value, whoever read or subscribed first."""
    person = _Taxpayer()
    person.observe(observed, ObservableSignals.CHANGED, person.on_change)
    expected = []
    for income in (200, 300, 400):
        if read_between or observed != "income":
            assert person.savings == person.income * 0.5
        person.income = income
        expected.append((observed, income, income * 0.5, income * 0.5))

    assert person.seen == expected


def test_computed_property_sends_one_signal_with_the_old_value():
    """Also when a handler that ran earlier has read the new value already."""
    person = _Taxpayer()
    assert person.savings == 50
    signals = []

    def on_computed(signal):
        signals.append((signal.name, signal.additional_kwargs["old"]))

    person.observe("income", ObservableSignals.CHANGED, person.on_change)
    for name in ("tax", "savings"):
        person.observe(name, ObservableSignals.CHANGED, on_computed)
    person.income = 200

    assert person.seen == [("income", 200, 100, 100)]
    assert sorted(signals) == [("savings", 50), ("tax", 50)]


def test_change_while_a_batch_is_sent():
    """The older signals still come first, and their handlers read the new values."""
    person = _Taxpayer()
    person.rent = 10
    assert (person.savings, person.left) == (50, 40)

    def raise_income(signal):
        if person.income == 200:
            assert (person.savings, person.left) == (100, 80)
            person.income = 300

    seen = []

    def on_change(signal):
        old = signal.additional_kwargs["old"]
        seen.append((signal.name, old, person.savings, person.left))

    person.observe("rent", ObservableSignals.CHANGED, raise_income)
    for name in ("income", "left"):
        person.observe(name, ObservableSignals.CHANGED, on_change)
    with person.batch():
        person.rent = 20
        person.income = 200

    assert seen == [
        ("income", 100, 150, 130),
        ("income", 200, 150, 130),
        ("left", 40, 150, 130),
        ("left", 80, 150, 130),
    ]


def test_suppressed_object_sends_no_signal_for_its_computed_property():
    """Its computed property is still recalculated when another object changes."""
    person = _Taxpayer()

    class Office(HasEmitters):
        @computed_property
        def revenue(self):
            return person.tax

    office = Office()
    handler = Mock()
    office.observe("revenue", ObservableSignals.CHANGED, handler)
    assert office.revenue == 50
    with office.suppress():
        person.income = 200

    handler.assert_not_called()
    assert office.revenue == 100


def test_computed_property_signals_keep_order_when_handler_changes_dependency():
    """Older computed CHANGED signals still arrive before newer ones triggered in a handler."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_income(signal):
        _ = person.left
        person.rent = 10

    def on_left(signal):
        seen.append((signal.additional_kwargs["old"], person.left))

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 90), (100, 90)]


def test_computed_property_signals_keep_order_across_computed_handler():
    """An upstream computed handler mutating another dependency keeps downstream order."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_tax(signal):
        _ = person.left
        person.rent = 10

    def on_left(signal):
        seen.append((signal.additional_kwargs["old"], person.left))

    person.observe("tax", ObservableSignals.CHANGED, on_tax)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 90), (100, 90)]


def test_computed_property_signals_keep_order_with_batch_in_handler():
    """A handler opening a batch during notification flushes older computed signals first."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_income(signal):
        _ = person.left
        with person.batch():
            person.rent = 10
            person.rent = 20

    def on_left(signal):
        seen.append((signal.additional_kwargs["old"], person.left))

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 80), (100, 80)]


def test_computed_property_handler_exception_clears_queued_signals():
    """An exception in a handler still keeps prior order and clears unsent signals."""
    person = _Taxpayer()
    assert person.left == 50
    seen_left = []
    seen_tax = []

    def on_income(signal):
        _ = person.left
        person.rent = 10
        raise RuntimeError("handler failed")

    def on_left(signal):
        seen_left.append((signal.additional_kwargs["old"], person.left))

    def on_tax(signal):
        seen_tax.append((signal.additional_kwargs["old"], person.tax))

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("left", ObservableSignals.CHANGED, on_left)
    person.observe("tax", ObservableSignals.CHANGED, on_tax)

    with pytest.raises(RuntimeError, match="handler failed"):
        person.income = 200

    assert seen_left == [(50, 90), (100, 90)]
    assert seen_tax == []
    assert not person._unsent

    person.unobserve("income", ObservableSignals.CHANGED, on_income)
    assert person.tax == 100
    person.income = 300

    assert seen_tax == [(100, 150)]


def test_computed_property_caught_nested_exception_keeps_outer_signal():
    """Discarding a failed nested signal preserves the outer queued signal."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_rent(signal):
        if person.rent == 10:
            raise RuntimeError("rent failed")

    def on_income(signal):
        _ = person.left
        with pytest.raises(RuntimeError, match="rent failed"):
            person.rent = 10
        _ = person.left
        person.rent = 20

    def on_left(signal):
        seen.append((signal.additional_kwargs["old"], person.left))

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("rent", ObservableSignals.CHANGED, on_rent)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 80), (90, 80)]
    assert not person._unsent


def test_cross_object_computed_exception_during_batch_clears_queued_signals():
    """A raising cross-object computed handler during batch() clears unsent signals."""
    person = _Taxpayer()

    class Office(HasEmitters):
        cost = Observable()

        def __init__(self):
            super().__init__()
            self.cost = 0

        @computed_property
        def revenue(self):
            return person.tax

        @computed_property
        def net(self):
            return self.revenue - self.cost

        @computed_property
        def bonus(self):
            return person.tax * 0.1

    office = Office()
    assert (office.revenue, office.net, office.bonus) == (50, 50, 5)
    seen_net = []

    def on_revenue(signal):
        _ = office.net
        office.cost = 10
        raise RuntimeError("office failed")

    def on_net(signal):
        seen_net.append((signal.additional_kwargs["old"], office.net))

    office.observe("revenue", ObservableSignals.CHANGED, on_revenue)
    office.observe("net", ObservableSignals.CHANGED, on_net)
    on_bonus = Mock()
    office.observe("bonus", ObservableSignals.CHANGED, on_bonus)

    with pytest.raises(RuntimeError, match="office failed"), person.batch():
        person.income = 200

    assert seen_net == [(50, 90), (100, 90)]
    assert not office._unsent


def test_computed_property_signals_keep_order_across_nested_changes():
    """Multiple nested dependency changes deliver computed signals in order."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_income(signal):
        _ = person.left
        person.rent = 10

    def on_rent(signal):
        if person.rent == 10:
            _ = person.left
            person.rent = 20

    def on_left(signal):
        seen.append((signal.additional_kwargs["old"], person.left))

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("rent", ObservableSignals.CHANGED, on_rent)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 80), (100, 80), (90, 80)]
    assert not person._unsent


def test_computed_property_signals_keep_order_during_flush_mutation():
    """Mutating a dependency inside a computed handler keeps remaining signals FIFO."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_income(signal):
        _ = person.left
        person.rent = 10

    def on_left(signal):
        old = signal.additional_kwargs["old"]
        seen.append((old, person.left))
        if old == 50:
            person.rent = 20

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [(50, 90), (100, 80), (90, 80)]
    assert not person._unsent


def test_computed_property_signals_keep_order_when_batch_handler_mutates_dependency():
    """A batch in a handler queues its signals before draining waiting ones."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_income(signal):
        if person.rent == 0:
            _ = person.left
            with person.batch():
                person.rent = 10
                _ = person.left

    def on_left(signal):
        seen.append(signal.additional_kwargs["old"])
        if person.rent == 10:
            person.rent = 20

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [50, 100, 90]
    assert not person._unsent


def test_computed_property_caught_batch_exception_keeps_outer_signal():
    """An exception while flushing a handler's batch does not drop outer queued signals."""
    person = _Taxpayer()
    assert person.left == 50
    seen = []

    def on_rent(signal):
        raise RuntimeError("rent failed")

    def on_income(signal):
        _ = person.left
        with pytest.raises(RuntimeError, match="rent failed"), person.batch():
            person.rent = 10

    def on_left(signal):
        seen.append(signal.additional_kwargs["old"])

    person.observe("income", ObservableSignals.CHANGED, on_income)
    person.observe("rent", ObservableSignals.CHANGED, on_rent)
    person.observe("left", ObservableSignals.CHANGED, on_left)

    person.income = 200

    assert seen == [50]
    assert not person._unsent


def test_net_zero_batch_leaves_no_empty_unsent_entries():
    """A batch whose changes cancel out does not leave empty keys in _unsent."""
    person = _Taxpayer()
    seen = []

    def on_change(signal):
        seen.append(signal.name)

    person.observe("income", ObservableSignals.CHANGED, on_change)

    with person.batch():
        person.income = 200
        person.income = 100

    assert seen == []
    assert not person._unsent

    class Bag(HasEmitters):
        items = ObservableList()

        def __init__(self):
            super().__init__()
            self.items = [1, 2]

    bag = Bag()
    list_seen = []

    def on_list_change(signal):
        list_seen.append(signal)

    bag.observe("items", ALL, on_list_change)

    with bag.batch():
        bag.items.append(3)
        bag.items.pop()

    assert list_seen == []
    assert not bag._unsent


class _Employee(HasEmitters):
    """Base class with a computed property that _Manager extends with super()."""

    hours = Observable()

    @computed_property
    def income(self):
        return self.hours * 10

    def __init__(self):
        super().__init__()
        self.hours = 0


class _Manager(_Employee):
    """Defined here so pickle can find it."""

    bonus = Observable()

    @computed_property
    def income(self):
        if self.hours == 0:
            return self.bonus
        return super().income + self.bonus

    def __init__(self):
        super().__init__()
        self.bonus = 5


@pytest.mark.parametrize(
    "copier",
    [lambda x: x, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))],  # noqa: S301
    ids=["original", "deepcopy", "pickle"],
)
def test_computed_property_extends_its_parent_with_super(copier):
    """A computed property can use the one it overrides, and depends on what that reads."""
    manager = _Manager()
    assert manager.income == 5
    manager = copier(manager)

    seen = []

    def on_income(signal):
        seen.append(signal.additional_kwargs["old"])

    manager.observe("income", ObservableSignals.CHANGED, on_income)
    manager.hours = 8
    assert manager.income == 85
    manager.hours = 9
    assert manager.income == 95
    manager.bonus = 7
    assert manager.income == 97
    assert seen == [5, 85, 95]

    employee = _Employee()
    employee.hours = 3
    assert employee.income == 30


def test_overridden_computed_property_keeps_explicit_dependencies():
    """super() also brings the explicit dependencies of the overridden property."""

    class Crowd(HasEmitters):
        moved = Observable(fallback_value=0)
        size = 1  # not observable, so it needs an explicit dependency

        @computed_property(dependencies=[("moved", ObservableSignals.CHANGED)])
        def pressure(self):
            return self.size

    class Panic(Crowd):
        @computed_property
        def pressure(self):
            return super().pressure * 2

    panic = Panic()
    assert panic.pressure == 2
    panic.size = 4
    panic.moved += 1
    assert panic.pressure == 8


def test_computed_properties_made_by_a_function_keep_their_own_value():
    """The name of the attribute counts, not the name of the decorated function."""

    def value_of(good, price):
        @computed_property
        def value(self):
            return getattr(self, good) * price

        return value

    class Trader(HasEmitters):
        sugar = Observable(fallback_value=10)
        spice = Observable(fallback_value=10)
        sugar_value = value_of("sugar", price=1)
        spice_value = value_of("spice", price=5)

    trader = Trader()
    assert (trader.sugar_value, trader.spice_value) == (10, 50)

    seen = []

    def on_change(signal):
        seen.append(signal.name)

    trader.observe("spice_value", ObservableSignals.CHANGED, on_change)
    trader.spice = 20
    assert (trader.sugar_value, trader.spice_value) == (10, 100)
    assert seen == ["spice_value"]


@pytest.mark.parametrize(
    "dependencies", [["grain"], "grain", ("grain", ObservableSignals.CHANGED)]
)
def test_computed_property_asks_for_tuples(dependencies):
    """A dependency given as a string raises in the decorator, so when the class is made."""
    with pytest.raises(TypeError, match=r"has to be a tuple.* Got 'grain'"):
        computed_property(dependencies=dependencies)


def test_computed_property_follows_several_signals_of_a_dependency():
    """Each signal in the tuple counts, and the other signals of that name don't."""

    class Shop(HasEmitters):
        queue = ObservableList()

        def __init__(self):
            super().__init__()
            self.queue = []
            self.times_counted = 0

        @computed_property(
            dependencies=[("queue", ListSignals.APPENDED, ListSignals.REMOVED)]
        )
        def count(self):
            self.times_counted += 1
            return self.times_counted

    shop = Shop()
    assert shop.count == 1
    shop.queue.append("Ana")
    assert shop.count == 2
    shop.queue[0] = "Ben"  # sends REPLACED
    assert shop.count == 2
    shop.queue.remove("Ben")
    assert shop.count == 3


def test_replaced_computed_property_drops_explicit_dependencies():
    """Without super(), the dependencies of the replaced property don't count."""

    class Household(HasEmitters):
        price = Observable(fallback_value=1)
        income = 50

        @computed_property(dependencies=[("price", ObservableSignals.CHANGED)])
        def budget(self):
            return self.income / self.price

    class Subsidized(Household):
        @computed_property
        def budget(self):
            return 100

    class Fixed(Subsidized):
        price = 1  # not an Observable, so nothing can depend on its signals

    home = Subsidized()
    handler = Mock()
    home.observe("budget", ObservableSignals.CHANGED, handler)
    assert home.budget == 100
    home.price = 2
    handler.assert_not_called()
    assert Fixed().budget == 100


def test_computed_property_reads_another_one_with_super():
    """The explicit dependencies count for the property that reads it with super()."""

    class Crowd(HasEmitters):
        moved = Observable(fallback_value=0)
        size = 1

        @computed_property(dependencies=[("moved", ObservableSignals.CHANGED)])
        def pressure(self):
            return self.size

    class Panic(Crowd):
        @computed_property
        def pressure(self):
            return super().pressure * 2

        @computed_property
        def calm_pressure(self):
            return super().pressure

    panic = Panic()
    assert (panic.pressure, panic.calm_pressure) == (2, 1)
    panic.size = 4
    panic.moved += 1
    assert (panic.pressure, panic.calm_pressure) == (8, 4)


def test_second_name_of_computed_property_keeps_the_first():
    """A property with two names sends its signals under the first one."""

    class Farm(HasEmitters):
        grain = Observable(fallback_value=1)

        @computed_property
        def wealth(self):
            return self.grain * 10

        gold = wealth

        @computed_property
        def tax(self):
            return self.wealth / 5

    class Bank(Farm):
        reserves = Farm.wealth

    farm = Farm()
    handler = Mock()
    farm.observe("wealth", ObservableSignals.CHANGED, handler)
    assert (farm.wealth, farm.gold, farm.tax) == (10, 10, 2)
    farm.grain = 2
    assert (farm.wealth, farm.gold, farm.tax) == (20, 20, 4)
    handler.assert_called_once()
    assert Bank().reserves == 10


def test_another_class_uses_a_computed_property_under_another_name():
    """The class that defined it keeps its name, and so the signals of that name."""

    class Person(HasEmitters):
        hours = Observable(fallback_value=1)

        @computed_property
        def income(self):
            return self.hours * 10

    class Shop(HasEmitters):
        hours = Observable(fallback_value=2)
        revenue = Person.income

    person, shop = Person(), Shop()
    handler = Mock()
    person.observe("income", ObservableSignals.CHANGED, handler)
    assert (person.income, shop.revenue) == (10, 20)
    person.hours = shop.hours = 3
    handler.assert_called_once()
    assert (person.income, shop.revenue) == (30, 30)


class _Owner(_Employee):
    """An ordinary property extends a computed one; defined here so pickle can find it."""

    @property
    def income(self):
        return super().income + 5

    @computed_property
    def tax(self):
        return self.income / 5


@pytest.mark.parametrize(
    "copier",
    [lambda x: x, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))],  # noqa: S301
    ids=["original", "deepcopy", "pickle"],
)
def test_ordinary_property_extends_computed_property(copier):
    """An ordinary property can use super() too, and others can depend on it."""
    owner = _Owner()
    assert (owner.income, owner.tax) == (5, 1)
    owner = copier(owner)
    owner.hours = 2
    assert (owner.income, owner.tax) == (25, 5)


def _record_meta_team_signal(self, message):
    self.model._meta_signal_calls.append(self.name)


def test_meta_method_subscribers_all_receive_signals():
    """Multiple meta-agents subscribing with a meta method each receive signals."""
    calls = []

    def on_time(self, message):
        calls.append(self.name)

    model = Model(rng=42)
    groups = MetaAgents(model)
    teams = [
        groups.create(f"Team{i}", [Agent(model)], meta_methods={"on_time": on_time})
        for i in range(5)
    ]
    for team in teams:
        model.observe("time", ObservableSignals.CHANGED, team.on_time)

    model.run_for(1)
    assert calls == [f"Team{i}" for i in range(5)]


def test_meta_method_deduplicate_and_unobserve():
    """Subscribing a meta method twice calls it once, and unobserve removes it."""
    calls = []

    def on_time(self, message):
        calls.append(self.name)

    model = Model(rng=42)
    groups = MetaAgents(model)
    teams = [
        groups.create(f"Team{i}", [Agent(model)], meta_methods={"on_time": on_time})
        for i in range(3)
    ]

    model.observe("time", ObservableSignals.CHANGED, teams[0].on_time)
    model.observe("time", ObservableSignals.CHANGED, teams[0].on_time)
    model.observe("time", ObservableSignals.CHANGED, teams[1].on_time)
    model.observe("time", ObservableSignals.CHANGED, teams[2].on_time)

    model.run_for(1)
    assert calls == ["Team0", "Team1", "Team2"]

    calls.clear()
    model.unobserve("time", ObservableSignals.CHANGED, teams[1].on_time)
    model.run_for(1)
    assert calls == ["Team0", "Team2"]


def test_meta_method_observe_class_and_unobserve_class():
    """Class-level subscriptions deduplicate and unobserve meta methods."""

    class ObservedModel(Model):
        pass

    calls = []

    def on_time(self, message):
        calls.append(self.name)

    model = ObservedModel(rng=42)
    groups = MetaAgents(model)
    teams = [
        groups.create(f"Team{i}", [Agent(model)], meta_methods={"on_time": on_time})
        for i in range(4)
    ]

    try:
        for team in teams:
            ObservedModel.observe_class("time", ObservableSignals.CHANGED, team.on_time)
        ObservedModel.observe_class("time", ObservableSignals.CHANGED, teams[0].on_time)

        model.run_for(1)
        assert calls == [f"Team{i}" for i in range(4)]

        calls.clear()
        ObservedModel.unobserve_class(
            "time", ObservableSignals.CHANGED, teams[2].on_time
        )
        model.run_for(1)
        assert calls == ["Team0", "Team1", "Team3"]
    finally:
        ObservedModel.clear_all_class_subscriptions("time")


def test_meta_method_subscribers_survive_copy_and_pickle():
    """Deepcopy and pickle preserve subscriptions for all meta-agent methods."""
    model = Model(rng=42)
    model._meta_signal_calls = []
    groups = MetaAgents(model)
    teams = [
        groups.create(
            f"Team{i}",
            [Agent(model)],
            meta_methods={"on_time": _record_meta_team_signal},
        )
        for i in range(5)
    ]
    model._teams = teams
    for team in teams:
        model.observe("time", ObservableSignals.CHANGED, team.on_time)

    for restored in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):  # noqa: S301
        restored.run_for(1)
        assert restored._meta_signal_calls == [f"Team{i}" for i in range(5)]
        restored.unobserve(
            "time", ObservableSignals.CHANGED, restored._teams[0].on_time
        )
        restored._meta_signal_calls.clear()
        restored.run_for(1)
        assert restored._meta_signal_calls == [f"Team{i}" for i in range(1, 5)]
