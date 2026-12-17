"""Tests for batch and suppress context managers and singledispatch aggregation."""

from unittest.mock import Mock

import pytest

from mesa.experimental.mesa_signals import (
    HasEmitters,
    ListSignals,
    Observable,
    ObservableList,
    ObservableSignals,
    SignalType,
    aggregate,
    computed_property,
)
from mesa.experimental.mesa_signals.signals_util import Message


class MyObj(HasEmitters):  # noqa: D101
    value = Observable()

    def __init__(self, val=0):  # noqa: D107
        super().__init__()
        self.value = val


class MultiObj(HasEmitters):  # noqa: D101
    x = Observable()
    y = Observable()

    def __init__(self, x=0, y=0):  # noqa: D107
        super().__init__()
        self.x = x
        self.y = y


class ListObj(HasEmitters):  # noqa: D101
    items = ObservableList()

    def __init__(self):  # noqa: D107
        super().__init__()
        self.items = []


class ComputedObj(HasEmitters):  # noqa: D101
    base = Observable()

    def __init__(self, val=0):  # noqa: D107
        super().__init__()
        self.base = val

    @computed_property
    def doubled(self):
        """Test."""
        return self.base * 2


class LinkedObj(HasEmitters):  # noqa: D101
    def __init__(self, source):  # noqa: D107
        super().__init__()
        self.source = source

    @computed_property
    def doubled(self):
        """Test."""
        return self.source.value * 2


def test_batch_observable_basic():
    """Batch two CHANGED signals on one Observable, verify single aggregated signal."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.value = 20
        obj.value = 30

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 30
    assert signal.signal_type == ObservableSignals.CHANGED


def test_batch_observable_no_net_change():
    """Change value and change back, verify no signal emitted."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.value = 20
        obj.value = 10  # back to original

    handler.assert_not_called()


@pytest.mark.parametrize("instance_observer", [False, True])
@pytest.mark.parametrize(
    ("descriptor", "signal_type", "initial", "intermediate", "final"),
    [
        (Observable, ObservableSignals.CHANGED, 10, 20, 30),
        (Observable, ObservableSignals.CHANGED, 10, 20, 10),
        (ObservableList, ListSignals.SET, [1], [1, 2], [1, 2, 3]),
        (ObservableList, ListSignals.SET, [1], [1, 2], [1]),
    ],
)
def test_batch_class_observer(
    instance_observer, descriptor, signal_type, initial, intermediate, final
):
    """Class observers receive aggregated signals, including from nested batches."""

    class Owner(HasEmitters):
        value = descriptor()

    obj = Owner()
    obj.value = initial
    class_handler = Mock()
    instance_handler = Mock()
    Owner.observe_class("value", signal_type, class_handler)
    if instance_observer:
        obj.observe("value", signal_type, instance_handler)

    with obj.batch():
        obj.value = intermediate
        with obj.batch():
            obj.value = final
        class_handler.assert_not_called()
        instance_handler.assert_not_called()

    if initial == final:
        class_handler.assert_not_called()
        instance_handler.assert_not_called()
    else:
        class_handler.assert_called_once()
        signal = class_handler.call_args.args[0]
        assert signal.owner is obj
        assert signal.name == "value"
        assert signal.signal_type == signal_type
        assert signal.additional_kwargs == {"old": initial, "new": final}
        if instance_observer:
            instance_handler.assert_called_once_with(signal)
        else:
            instance_handler.assert_not_called()


def test_batch_suppress_basic():
    """Suppress signals, verify handler never called."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.suppress():
        obj.value = 20
        obj.value = 30

    handler.assert_not_called()
    assert obj.value == 30  # value still changed


def test_batch_list_aggregation():
    """Append/remove/insert during batch, verify single SET signal."""
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.append(4)
        obj.items.append(5)
        obj.items.remove(2)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ListSignals.SET
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 3, 4, 5]


def test_batch_nesting():
    """Nested batch merges into outer, only outermost dispatches."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.value = 20
        handler.assert_not_called()

        with obj.batch():
            obj.value = 30
            handler.assert_not_called()

        # Inner batch exited, but outer still active
        handler.assert_not_called()

    # Outer batch exited, now signal should fire
    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 30

    # test if only signal in inner loop is properly
    # transferred to outer loop
    handler.reset_mock()
    with obj.batch():
        with obj.batch():
            # only change inside inner batch
            obj.value = 10
            handler.assert_not_called()

        # Inner batch exited, but outer still active
        handler.assert_not_called()

    # Outer batch exited, now signal should fire
    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == 30
    assert signal.additional_kwargs["new"] == 10


def test_suppress_nesting():
    """Nested suppress, outer exit restores."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.suppress():
        obj.value = 20
        with obj.suppress():
            obj.value = 30
        # Inner suppress exited, but outer still active
        obj.value = 40
        handler.assert_not_called()
    handler.assert_not_called()

    # Outer suppress exited, signals should work again
    obj.value = 50
    handler.assert_called_once()


def test_batch_error_discards():
    """Exception inside batch, verify no signals dispatched."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    try:
        with obj.batch():
            obj.value = 20
            raise ValueError("test error")
    except ValueError:
        pass

    handler.assert_not_called()
    assert obj.value == 20  # value was still set


def test_suppress_inside_batch():
    """Suppress inside batch, signals during suppress are dropped."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.value = 20
        with obj.suppress():
            obj.value = 30  # dropped by suppress
        obj.value = 40

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 40


def test_batch_inside_suppress():
    """Batch inside suppress, all signals dropped."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.suppress(), obj.batch():
        obj.value = 20
        obj.value = 30

    handler.assert_not_called()


def test_batch_computed_staleness():
    """Computed returns stale value during batch, correct value after flush."""
    obj = ComputedObj(10)

    # Access to initialize the computed
    assert obj.doubled == 20

    handler = Mock()
    obj.observe("doubled", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.base = 20
        # During batch, computed may be stale
        # (dirty notification hasn't fired yet)

    # After batch, computed should be updated
    handler.assert_called_once()
    assert obj.doubled == 40


def test_batch_computed_read_mid_batch_then_dependency_returns_to_original():
    """A mid-batch computed read is invalidated after a net-zero scalar change."""

    class Forager(HasEmitters):
        energy = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10

        @computed_property
        def hungry(self):
            return self.energy < 5

    forager = Forager()
    handler = Mock()
    forager.observe("hungry", ObservableSignals.CHANGED, handler)
    assert forager.hungry is False

    # Leave the computed property dirty when the batch starts.
    forager.energy = 9
    forager.energy = 10
    assert forager._computed_hungry.is_dirty
    handler.assert_called_once()
    handler.reset_mock()

    with forager.batch():
        forager.energy -= 6
        assert forager.hungry is True
        forager.energy += 6

    # The mid-batch evaluation must be invalidated even though energy has no
    # net change and its own aggregated signal is therefore dropped.
    handler.assert_called_once()
    assert handler.call_args.args[0].additional_kwargs == {"old": True}
    assert forager.energy == 10
    assert forager.hungry is False


def test_batch_computed_read_then_net_change_uses_aggregated_invalidation():
    """A non-zero aggregate invalidates a computed read exactly once."""

    class Forager(HasEmitters):
        energy = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10

        @computed_property
        def hungry(self):
            return self.energy < 5

    forager = Forager()
    handler = Mock()
    forager.observe("hungry", ObservableSignals.CHANGED, handler)
    assert forager.hungry is False

    forager.energy = 9
    forager.energy = 10
    handler.reset_mock()

    with forager.batch():
        forager.energy -= 6
        assert forager.hungry is True
        forager.energy += 5

    handler.assert_called_once()
    assert handler.call_args.args[0].additional_kwargs == {"old": True}
    assert forager.energy == 9
    assert forager.hungry is False


def test_batch_computed_read_net_zero_and_net_change_dependencies_notify_once():
    """A net-zero dependency does not duplicate another dependency's invalidation."""

    class Forager(HasEmitters):
        energy = Observable()
        temperature = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10
            self.temperature = 20

        @computed_property
        def hungry(self):
            return self.energy < 5 and self.temperature < 10

    forager = Forager()
    assert forager.hungry is False
    forager.energy = 9
    forager.energy = 10

    observed_values = []

    def read_after_invalidation(_signal):
        observed_values.append(forager.hungry)

    forager.observe("hungry", ObservableSignals.CHANGED, read_after_invalidation)

    with forager.batch():
        forager.energy -= 6
        forager.temperature = 5
        assert forager.hungry is True
        forager.energy += 6
        forager.temperature += 1

    assert observed_values == [False]
    assert forager.energy == 10
    assert forager.temperature == 6
    assert forager.hungry is False


def test_batch_invalidation_precedes_unrelated_notifications_without_duplicates():
    """Net-zero and net-change dependencies invalidate before other observers run."""

    class Forager(HasEmitters):
        energy = Observable()
        temperature = Observable()
        trigger = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10
            self.temperature = 20
            self.trigger = 0

        @computed_property
        def total(self):
            return self.energy + self.temperature

    forager = Forager()
    assert forager.total == 30

    # Leave the computed property dirty when the batch starts.
    forager.energy = 9
    forager.energy = 10

    computed_handler = Mock()
    forager.observe("total", ObservableSignals.CHANGED, computed_handler)
    values_read_by_trigger = []

    def read_total_on_trigger(_signal):
        values_read_by_trigger.append(forager.total)

    forager.observe("trigger", ObservableSignals.CHANGED, read_total_on_trigger)

    with forager.batch():
        # Buffer this unrelated signal first so its callback runs before the
        # real aggregate for temperature during the flush.
        forager.trigger = 1
        forager.energy = 5
        assert forager.total == 25
        forager.energy = 10  # net-zero dependency
        forager.temperature = 21  # dependency with a non-empty aggregate

    # The trigger callback must see the final value, not the mid-batch value.
    assert values_read_by_trigger == [31]
    # Pre-invalidation and the later temperature aggregate produce one notice.
    computed_handler.assert_called_once()
    assert computed_handler.call_args.args[0].additional_kwargs == {"old": 25}
    assert forager.total == 31


def test_batch_observable_list_first_computed_read_then_net_zero_mutation():
    """A first in-batch computed read is invalidated after a later list mutation."""

    class Basket(HasEmitters):
        items = ObservableList()

        def __init__(self):
            super().__init__()
            self.items = [1]

        @computed_property
        def total(self):
            return sum(self.items)

    basket = Basket()

    with basket.batch():
        basket.items.append(10)
        assert basket.total == 11
        basket.items.pop()

    assert list(basket.items) == [1]
    assert basket.total == 1


def test_batch_computed_read_with_explicit_list_dependency_then_net_zero_change():
    """Explicit ListSignals.SET dependencies track raw list mutations."""

    class Basket(HasEmitters):
        items = ObservableList()

        def __init__(self):
            super().__init__()
            self.items = [1]

        @computed_property(dependencies=[("items", ListSignals.SET)])
        def total(self):
            # Read the backing list directly so this test exercises only the
            # explicit dependency, not dynamic dependency tracking.
            return sum(self._items)

    basket = Basket()

    with basket.batch():
        basket.items.append(10)
        assert basket.total == 11
        basket.items.pop()

    assert list(basket.items) == [1]
    assert basket.total == 1


def test_batch_computed_read_with_explicit_dependency_then_net_zero_change():
    """Explicit computed dependencies are tracked when evaluated inside a batch."""

    class ExplicitForager(HasEmitters):
        energy = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10

        @computed_property(dependencies=[("energy", ObservableSignals.CHANGED)])
        def hungry(self):
            return self._energy < 5

    forager = ExplicitForager()
    assert forager.hungry is False
    forager.energy = 9
    forager.energy = 10
    assert forager._computed_hungry.is_dirty

    with forager.batch():
        forager.energy -= 6
        assert forager.hungry is True
        forager.energy += 6

    assert forager.hungry is False


def test_batch_computed_read_in_nested_batch_is_invalidated_after_parent_mutation():
    """Computed reads in nested batches retain their position in the parent buffer."""

    class Forager(HasEmitters):
        energy = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10

        @computed_property
        def hungry(self):
            return self.energy < 5

    forager = Forager()
    assert forager.hungry is False
    forager.energy = 9
    forager.energy = 10
    assert forager._computed_hungry.is_dirty

    with forager.batch():
        forager.energy -= 6
        with forager.batch():
            assert forager.hungry is True
        forager.energy += 6

    assert forager.hungry is False


def test_batch_computed_on_other_object():
    """Computed that depends on another object's Observable updates after the batch."""
    source = MyObj(10)
    reader = LinkedObj(source)
    assert reader.doubled == 20

    handler = Mock()
    reader.observe("doubled", ObservableSignals.CHANGED, handler)

    with reader.batch():
        source.value = 20
        source.value = 30

    handler.assert_called_once()
    assert handler.call_args[0][0].additional_kwargs == {"old": 20}
    assert reader.doubled == 60


def test_suppress_computed_staleness():
    """Computed returns stale value during and after suppress."""
    obj = ComputedObj(10)

    # Access to initialize the computed
    assert obj.doubled == 20

    handler = Mock()
    obj.observe("doubled", ObservableSignals.CHANGED, handler)

    with obj.suppress():
        obj.base = 20
        # During batch, computed may be stale
        # (dirty notification hasn't fired yet)

    # After suppress, computed should still be stale
    handler.assert_not_called()
    assert obj.doubled == 20


def test_aggregate_register_custom():
    """User registers custom aggregator via @aggregate.register, verify it's used."""

    class CustomSignals(SignalType):
        TICK = "tick"

    class CustomObj(HasEmitters):
        def __init__(self):
            super().__init__()
            self.observables["counter"] = frozenset([CustomSignals.TICK])

    @aggregate.register(CustomSignals)
    def _aggregate_custom(signal_type, signals, value=None):
        """Aggregate custom signals: count them."""
        if not signals:
            return []
        return [
            Message(
                name=signals[0].name,
                owner=signals[0].owner,
                signal_type=CustomSignals.TICK,
                additional_kwargs={"count": len(signals)},
            )
        ]

    obj = CustomObj()
    handler = Mock()
    obj.observe("counter", CustomSignals.TICK, handler)

    with obj.batch():
        obj.notify("counter", CustomSignals.TICK)
        obj.notify("counter", CustomSignals.TICK)
        obj.notify("counter", CustomSignals.TICK)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["count"] == 3


def test_aggregate_default_keep_all():
    """Signals with unregistered SignalType pass through unchanged."""

    class UnknownSignals(SignalType):
        FOO = "foo"

    signals = [
        Message(
            name="test",
            owner=None,
            signal_type=UnknownSignals.FOO,
            additional_kwargs={"a": 1},
        ),
        Message(
            name="test",
            owner=None,
            signal_type=UnknownSignals.FOO,
            additional_kwargs={"a": 2},
        ),
    ]

    result = aggregate(UnknownSignals.FOO, signals)
    assert result == signals
    assert len(result) == 2


def test_batch_multiple_observables():
    """Batch with multiple observables on same instance, each aggregated independently."""
    obj = MultiObj(x=1, y=10)
    handler_x = Mock()
    handler_y = Mock()
    obj.observe("x", ObservableSignals.CHANGED, handler_x)
    obj.observe("y", ObservableSignals.CHANGED, handler_y)

    with obj.batch():
        obj.x = 2
        obj.y = 20
        obj.x = 3
        obj.y = 30

    handler_x.assert_called_once()
    handler_y.assert_called_once()

    signal_x = handler_x.call_args[0][0]
    assert signal_x.additional_kwargs["old"] == 1
    assert signal_x.additional_kwargs["new"] == 3

    signal_y = handler_y.call_args[0][0]
    assert signal_y.additional_kwargs["old"] == 10
    assert signal_y.additional_kwargs["new"] == 30


def test_aggregate_original_list_reconstruction():
    """Verify pre-batch list state is correctly reconstructed."""
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.append(4)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 2, 3, 4]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.insert(1, 99)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 99, 2, 3]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.remove(2)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 3]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[1] = 99

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 99, 3]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items = [4, 5, 6]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [4, 5, 6]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.append(4)
        obj.items.remove(4)

    handler.assert_not_called()

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[1::] = [1, 1]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 1, 1]

    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[:] = obj.items[::-1]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [3, 2, 1]


def test_batch_list_negative_indices():
    """Batch with negative index operations produces correct aggregated SET signal."""
    obj = ListObj()
    obj.items = [1, 2, 3, 4, 5]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[-1] = 99  # replace last: [1, 2, 3, 4, 99]
        del obj.items[-2]  # delete index 3: [1, 2, 3, 99]
        obj.items.insert(-1, 77)  # insert before last: [1, 2, 3, 77, 99]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ListSignals.SET
    assert signal.additional_kwargs["old"] == [1, 2, 3, 4, 5]
    assert signal.additional_kwargs["new"] == [1, 2, 3, 77, 99]


def test_aggregate_custom_uses_value():
    """Custom aggregator receives captured value and uses it for aggregation."""

    class AccumSignals(SignalType):
        ADDED = "added"

    class AccumObj(HasEmitters):
        def __init__(self):
            super().__init__()
            self._total = 0
            self.observables["total"] = frozenset([AccumSignals.ADDED])

    @aggregate.register(AccumSignals)
    def _aggregate_accum(signal_type, signals, value=None):
        """Aggregate AccumSignals: sum all deltas, use first signal's old as baseline."""
        if not signals:
            return []
        total_delta = sum(s.additional_kwargs.get("delta", 0) for s in signals)
        if total_delta == 0:
            return []
        old = signals[0].additional_kwargs.get("old", value)
        return [
            Message(
                name=signals[0].name,
                owner=signals[0].owner,
                signal_type=AccumSignals.ADDED,
                additional_kwargs={
                    "old": old,
                    "delta": total_delta,
                },
            )
        ]

    obj = AccumObj()
    handler = Mock()
    obj.observe("total", AccumSignals.ADDED, handler)

    with obj.batch():
        obj.notify("total", AccumSignals.ADDED, old=0, delta=5)
        obj.notify("total", AccumSignals.ADDED, old=5, delta=3)
        obj.notify("total", AccumSignals.ADDED, old=8, delta=2)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == 0
    assert signal.additional_kwargs["delta"] == 10


def test_batch_list_slice_replacement():
    """Batch with length-changing slice replacement reconstructs old correctly."""
    # Shrink: replace 3 elements with 1
    obj = ListObj()
    obj.items = [1, 2, 3, 4, 5]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[1:4] = [99]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3, 4, 5]
    assert signal.additional_kwargs["new"] == [1, 99, 5]

    # Grow: replace 1 element with 3
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[1:2] = [10, 20, 30]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 10, 20, 30, 3]

    # Insert via empty slice
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items[1:1] = [10, 20]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 10, 20, 2, 3]


def test_batch_list_inherited_methods():
    """MutableSequence inherited methods (extend, pop, clear, +=) emit correct signals in batch."""
    # extend
    obj = ListObj()
    obj.items = [1, 2]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.extend([3, 4, 5])

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2]
    assert signal.additional_kwargs["new"] == [1, 2, 3, 4, 5]

    # pop
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        val = obj.items.pop()

    assert val == 3
    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 2]

    # clear
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.clear()

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == []

    # +=
    obj = ListObj()
    obj.items = [1]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items += [2, 3]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1]
    assert signal.additional_kwargs["new"] == [1, 2, 3]


def test_suppress_inside_nested_batch_snapshot():
    """Suppressed mutation snapshots into outer batch; nested inner batch must not overwrite it."""
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        with obj.suppress():
            obj.items.append(4)  # suppressed, but snapshots [1,2,3] into outer
        with obj.batch():
            obj.items.append(
                5
            )  # inner snapshot [1,2,3,4] must NOT overwrite outer's [1,2,3]

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 2, 3, 4, 5]


def test_batch_preinvalidation_ignores_duplicate_explicit_and_dynamic_subscriptions():
    """The same aggregate is ignored by every subscription for a computed state."""

    class Forager(HasEmitters):
        energy = Observable()

        def __init__(self):
            super().__init__()
            self.energy = 10

        @computed_property(dependencies=[("energy", ObservableSignals.CHANGED)])
        def hungry(self):
            return self.energy < 5

    forager = Forager()
    read_during_dispatch = False
    values_read = []

    # Register before the computed property subscribes. This handler recomputes
    # the property between its explicit and dynamic dependency callbacks.
    def read_hungry_on_energy(_signal):
        if read_during_dispatch:
            values_read.append(forager.hungry)

    forager.observe("energy", ObservableSignals.CHANGED, read_hungry_on_energy)
    assert forager.hungry is False

    # Leave the computed property dirty before entering the batch.
    forager.energy = 9
    forager.energy = 10

    changed_handler = Mock()
    forager.observe("hungry", ObservableSignals.CHANGED, changed_handler)
    read_during_dispatch = True

    with forager.batch():
        forager.energy = 4
        assert forager.hungry is True
        forager.energy = 8

    # The earlier dependency handler reads the recomputed value. Both
    # subscriptions must continue ignoring the same aggregate message.
    assert values_read == [False]
    changed_handler.assert_called_once()
    assert changed_handler.call_args.args[0].additional_kwargs == {"old": True}
    assert forager.hungry is False


def test_batch_preinvalidation_ignores_aggregates_for_dependencies_read_earlier():
    """Pre-invalidation suppresses aggregates for all dependencies read by the state."""

    class Mixed(HasEmitters):
        first = Observable()
        second = Observable()

        def __init__(self):
            super().__init__()
            self.first = 1
            self.second = 0

        @computed_property
        def total(self):
            return self.first + self.second

    obj = Mixed()
    assert obj.total == 1

    # Make the computed property dirty before the batch so it is recomputed
    # after the first dependency changes inside the batch.
    obj.first = 2
    observed = []

    def read_after_invalidation(signal):
        observed.append((signal.additional_kwargs["old"], obj.total))

    obj.observe("total", ObservableSignals.CHANGED, read_after_invalidation)

    with obj.batch():
        obj.second = 1  # Nonzero aggregate, observed by the computed read.
        assert obj.total == 3
        obj.first = 3
        obj.first = 2  # Net-zero after the read, causing pre-invalidation.

    # The callback recomputes using final values. The earlier second aggregate
    # must not invalidate the state again after that recomputation.
    assert observed == [(3, 3)]
    assert obj.total == 3


def test_batch_preinvalidation_suppresses_aggregate_for_new_dynamic_dependency():
    """Pre-invalidation also covers dependencies discovered by callback recomputation."""

    class Conditional(HasEmitters):
        use_first = Observable()
        first = Observable()
        second = Observable()

        def __init__(self):
            super().__init__()
            self.use_first = False
            self.first = 1
            self.second = 10

        @computed_property
        def selected(self):
            return self.first if self.use_first else self.second

    obj = Conditional()
    assert obj.selected == 10

    # Dirty the state without changing the final branch.
    obj.use_first = True
    obj.use_first = False
    assert obj._computed_selected.is_dirty

    observed = []

    def read_after_invalidation(signal):
        observed.append((signal.additional_kwargs["old"], obj.selected))

    obj.observe("selected", ObservableSignals.CHANGED, read_after_invalidation)

    with obj.batch():
        obj.use_first = True
        obj.second = 11
        assert obj.selected == 1  # Recomputes onto the first branch.
        obj.use_first = False  # Net-zero after the read; selects second again.

    # The invalidation callback recomputes onto second (11). Its aggregate
    # must not invalidate the new dependency a second time.
    assert observed == [(1, 11)]
    assert obj.selected == 11


def test_batch_computed_property_tracks_another_instances_batch():
    """A computed property tracks a batched dependency owned by another instance."""

    class Source(HasEmitters):
        value = Observable()

        def __init__(self):
            super().__init__()
            self.value = 1

    class Derived(HasEmitters):
        def __init__(self, source):
            super().__init__()
            self.source = source

        @computed_property
        def doubled(self):
            return self.source.value * 2

    source = Source()
    derived = Derived(source)
    assert derived.doubled == 2

    # Leave the computed property dirty before entering the batch, matching
    # the reported scenario where the property is normally stale between steps.
    source.value = 2
    source.value = 1
    assert derived._computed_doubled.is_dirty

    with source.batch():
        source.value = 2
        assert derived.doubled == 4
        source.value = 1

    assert derived.doubled == 2
