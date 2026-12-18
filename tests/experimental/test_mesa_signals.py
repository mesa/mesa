"""Tests for mesa_signals."""

import copy
import doctest
import gc
import pickle
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mesa import Agent, Model
from mesa.experimental.mesa_signals import (
    ALL,
    HasObservables,
    ListSignals,
    ModelSignals,
    Observable,
    ObservableList,
    ObservableSignals,
    SignalType,
    computed_property,
    emit,
    signal_types,
)
from mesa.experimental.mesa_signals.signals_util import (
    Message,
    _AllSentinel,
    _has_changed,
)


def test_signal_type_docstrings():
    """Execute signal type examples in an isolated namespace."""
    result = doctest.testmod(signal_types, globs={})
    assert result.failed == 0


def test_observables():
    """Test Observable."""

    class MyAgent(Agent, HasObservables):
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

    class MyAgent(Agent, HasObservables):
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


def test_HasObservables():
    """Test Observable."""

    class MyAgent(Agent, HasObservables):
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
        for entry in agent.subscribers[("some_attribute", ObservableSignals.CHANGED)]
    }
    assert handler in subscribers

    agent.unobserve("some_attribute", ObservableSignals.CHANGED, handler)
    subscribers = {
        entry()
        for entry in agent.subscribers[("some_attribute", ObservableSignals.CHANGED)]
    }
    assert handler not in subscribers

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ]
    }
    assert len(subscribers) == 0

    agent.observe(ALL, ObservableSignals.CHANGED, handler)

    for attr in ["some_attribute", "some_other_attribute"]:
        subscribers = {
            entry() for entry in agent.subscribers[(attr, ObservableSignals.CHANGED)]
        }
        assert handler in subscribers

    agent.unobserve(ALL, ObservableSignals.CHANGED, handler)
    for attr in ["some_attribute", "some_other_attribute"]:
        subscribers = {
            entry() for entry in agent.subscribers[(attr, ObservableSignals.CHANGED)]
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
        for entry in agent.subscribers[("some_attribute", ObservableSignals.CHANGED)]
    }
    assert len(subscribers) == nr_observers

    agent.clear_all_subscriptions("some_attribute")
    subscribers = {
        entry()
        for entry in agent.subscribers[("some_attribute", ObservableSignals.CHANGED)]
    }
    assert len(subscribers) == 0

    ## test All
    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ]
    }
    assert len(subscribers) == 3

    agent.clear_all_subscriptions(ALL)
    subscribers = {
        entry()
        for entry in agent.subscribers[("some_attribute", ObservableSignals.CHANGED)]
    }
    assert len(subscribers) == 0

    subscribers = {
        entry()
        for entry in agent.subscribers[
            ("some_other_attribute", ObservableSignals.CHANGED)
        ]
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
        ]
    }
    assert len(subscribers) == 3

    agent.clear_all_subscriptions(["some_attribute", "some_other_attribute"])
    assert len(agent.subscribers) == 0

    # test raises
    with pytest.raises(ValueError):
        agent.observe("some_attribute", "unknonw_signal", handler)

    with pytest.raises(ValueError):
        agent.observe("unknonw_attribute", ObservableSignals.CHANGED, handler)


def test_ObservableList():
    """Test ObservableList."""

    class MyAgent(Agent, HasObservables):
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

    class MyAgent(Agent, HasObservables):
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

    class MyAgent(Agent, HasObservables):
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
    class CyclicalAgent(Agent, HasObservables):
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


def test_computed_dynamic_dependencies():
    """Test that dependencies are correctly pruned (cleared) when code paths change.

    This ensures that if a computed property stops using a dependency (e.g. via an if/else),
    it stops listening to that dependency (Zombie Dependencies).
    """

    class DynamicAgent(Agent, HasObservables):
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

    class ChainedAgent(Agent, HasObservables):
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

    class SimpleAgent(Agent, HasObservables):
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

    class MyAgent(Agent, HasObservables):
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
        ref() for ref in agent.subscribers[("attr1", ObservableSignals.CHANGED)]
    ]
    assert handler in [
        ref() for ref in agent.subscribers[("attr2", ObservableSignals.CHANGED)]
    ]
    assert handler not in [
        ref() for ref in agent.subscribers[("attr3", ObservableSignals.CHANGED)]
    ]

    # Test unobserve with list of names
    agent.unobserve(["attr1", "attr2"], ObservableSignals.CHANGED, handler)
    assert handler not in [
        ref() for ref in agent.subscribers[("attr1", ObservableSignals.CHANGED)]
    ]
    assert handler not in [
        ref() for ref in agent.subscribers[("attr2", ObservableSignals.CHANGED)]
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


def test_ObservableList_negative_index_normalization():
    """Test that __setitem__ with negative index emits normalized positive index."""

    class MyAgent(Agent, HasObservables):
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

    class MyAgent(Agent, HasObservables):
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

    class Parent(HasObservables):
        value = Observable()

    class Child(Parent):
        @property
        def value(self):
            return 100

    assert "value" not in Child.observables


def test_inherited_observable_remains_registered():
    """Test that an inherited Observable remains registered when not overridden."""

    class Parent(HasObservables):
        value = Observable()

    class Child(Parent):
        pass

    assert "value" in Child.observables


def test_overridden_observable_remains_registered():
    """Test that an Observable overriding an inherited Observable is registered."""

    class Parent(HasObservables):
        value = Observable()

    class Child(Parent):
        value = Observable()

    assert "value" in Child.observables


def test_non_observable_attribute_overrides_inherited_observable():
    """Test that a regular class attribute overriding an inherited Observable is not registered."""

    class Parent(HasObservables):
        value = Observable()

    class Child(Parent):
        value = 42

    assert "value" not in Child.observables


def test_overridden_emitter_remains_registered():
    """Test that a method overriding an @emit method keeps its signal observable."""

    class Parent(HasObservables):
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


def test_ObservableList_slice_delitem():
    """Test that __delitem__ with a slice emits a REMOVED signal with normalized index."""

    class MyAgent(Agent, HasObservables):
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
        ([], slice(None, None, -1)),
    ],
)
@pytest.mark.parametrize("delete", [False, True])
def test_observable_list_reverse_slice(values, index, delete):
    """Reverse slice mutations match lists and report the affected values."""

    class Owner(HasObservables):
        items = ObservableList()

    owner = Owner()
    owner.items = values
    expected = list(values)
    old = expected[index]
    normalized_index = slice(*index.indices(len(values)))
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

    class Owner(HasObservables):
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

    class Owner(HasObservables):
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


def test_observable_list_out_of_range_negative_index():
    """Test that out-of-range negative indices raise IndexError like a plain list.

    Previously the index was wrapped once (index + len) without a bounds check,
    so e.g. ``lst[-4]`` on a 3-element list silently targeted ``lst[-1]``.
    """

    class ListAgent(Agent, HasObservables):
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


@pytest.mark.parametrize("batched", [False, True])
def test_observable_list_set_payload_is_snapshot(batched):
    """Assigning a one-shot iterable emits the stored values, batched or not."""

    class Owner(HasObservables):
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

    class Owner(HasObservables):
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

    class ListAgent(Agent, HasObservables):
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


class CopyEmitter(HasObservables):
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

    refs = emitter_copy.subscribers[("value", ObservableSignals.CHANGED)]
    assert [ref() for ref in refs] == [alive_copy.on_change]


@copiers
def test_has_emitters_bound_method_is_rebound_to_the_copy(copier):
    """A bound-method handler follows its owner into the copy."""
    emitter = CopyEmitter()
    listener = CopyListener(emitter)

    emitter_copy, listener_copy = copier((emitter, listener))

    key = ("value", ObservableSignals.CHANGED)
    (copy_ref,) = emitter_copy.subscribers[key]
    assert copy_ref().__self__ is listener_copy
    assert listener_copy.emitter is emitter_copy

    # The original stays bound to the original listener.
    (original_ref,) = emitter.subscribers[key]
    assert original_ref().__self__ is listener


@pytest.mark.parametrize("factory", [list, dict, set])
@pytest.mark.parametrize("subscribed", [False, True])
def test_observable_collections(factory, subscribed):
    """Collections remain assignable and equal values do not notify."""

    class Holder(HasObservables):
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

    class Holder(HasObservables):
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

    class Holder(HasObservables):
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

    class Holder(HasObservables):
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

    class Holder(HasObservables):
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


def test_generator_signal_types_register_observer():
    """Verify that generator-based signal types register observers properly."""

    class Model(HasObservables):
        value = Observable()

    model = Model()
    calls = []

    def handler(signal):
        calls.append(signal)

    signal_types = (signal for signal in [ObservableSignals.CHANGED])

    model.observe("value", signal_types, handler)
    model.value = 10

    assert len(calls) == 1


@pytest.mark.parametrize("batched", [False, True])
def test_observable_list_inplace_add_preserves_reference(batched):
    """Augmented assignment extends the same observable list."""

    class Owner(HasObservables):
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

    class Bag(HasObservables):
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

    class Bag(HasObservables):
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

    class Bag(HasObservables):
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
