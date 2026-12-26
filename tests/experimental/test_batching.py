"""Tests for batch and suppress context managers and singledispatch aggregation."""

from unittest.mock import Mock

import pytest

from mesa import Model
from mesa.experimental.data_collection import DataRecorder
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
from mesa.experimental.mesa_signals.batching import _BatchContext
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


def test_batch_error_still_dispatches():
    """Changes made before an exception in a batch are kept, so they are signaled."""

    class Doubler(HasEmitters):
        value = Observable()
        items = ObservableList()

        def __init__(self):
            super().__init__()
            self.value = 10
            self.items = [1]

        @computed_property
        def double(self):
            return self.value * 2

        @computed_property
        def total(self):
            return sum(self.items)

    obj = Doubler()
    assert (obj.double, obj.total) == (20, 1)
    value_handler, list_handler = Mock(), Mock()
    obj.observe("value", ObservableSignals.CHANGED, value_handler)
    obj.observe("items", ListSignals.SET, list_handler)

    with pytest.raises(ValueError, match="test error"), obj.batch():
        obj.value = 15
        obj.value = 20
        obj.items.append(2)
        raise ValueError("test error")

    # One aggregated signal per name, as for a batch that exits normally
    value_handler.assert_called_once()
    assert value_handler.call_args[0][0].additional_kwargs == {"old": 10, "new": 20}
    list_handler.assert_called_once()
    assert list_handler.call_args[0][0].additional_kwargs == {
        "old": [1],
        "new": [1, 2],
    }
    # Computed properties follow the values instead of keeping stale ones
    assert (obj.value, obj.double) == (20, 40)
    assert (obj.items, obj.total) == ([1, 2], 3)


def test_nested_batch_error_dispatches_at_outer_exit():
    """An inner batch that raises merges into the outer one, which dispatches once."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        with pytest.raises(ValueError), obj.batch():
            obj.value = 20
            raise ValueError("test error")
        handler.assert_not_called()  # still inside the outer batch
        obj.value = 30

    handler.assert_called_once()
    assert handler.call_args[0][0].additional_kwargs == {"old": 10, "new": 30}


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


def test_batch_computed_during_batch():
    """Computed is current during a batch and after one that ends where it started."""
    obj = ComputedObj(10)

    # Access to initialize the computed
    assert obj.doubled == 20

    handler = Mock()
    obj.observe("doubled", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.base = 20
        # marked dirty right away, so this read is current
        assert obj.doubled == 40

    # one signal, though doubled was clean again when the batch ended
    handler.assert_called_once()
    assert handler.call_args[0][0].additional_kwargs == {"old": 20}
    assert obj.doubled == 40

    # doubled is dirty when the next batch starts. It was last computed for
    # base == 20, so the read inside marks it clean without evaluating it.
    obj.base = 11
    with obj.batch():
        obj.base = 20
        assert obj.doubled == 40
        obj.base = 11

    assert obj.doubled == 22


def test_batch_computed_list_after_net_zero_change():
    """A computed over an ObservableList, first read inside a net-zero batch, is current after it."""

    class Basket(ListObj):
        @computed_property
        def total(self):
            return sum(self.items)

    obj = Basket()
    obj.items.append(10)

    with obj.batch():
        obj.items.append(1)
        assert obj.total == 11
        obj.items.pop()

    assert obj.total == 10


def test_batch_does_not_evaluate_computed():
    """A batch doesn't evaluate a computed itself, so its inputs may pass through values it can't handle."""

    class Ratio(HasEmitters):
        a = Observable()
        b = Observable()

        def __init__(self):
            super().__init__()
            self.a = 6
            self.b = 3

        @computed_property
        def ratio(self):
            return self.a / self.b

    obj = Ratio()
    assert obj.ratio == 2
    handler = Mock()
    obj.observe("ratio", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.b = 0  # nothing reads ratio here
        obj.b = 2

    handler.assert_called_once()
    assert obj.ratio == 3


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

    # A batch on source marks doubled dirty right away. reader isn't batching,
    # so it signals as it would without the batch on source.
    handler.reset_mock()
    with source.batch():
        source.value = 40
        assert reader.doubled == 80
        source.value = 50

    olds = [call.args[0].additional_kwargs for call in handler.call_args_list]
    assert olds == [{"old": 60}, {"old": 80}]
    assert reader.doubled == 100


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

    # reverse
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.reverse()
        obj.items.reverse()

    handler.assert_not_called()
    assert obj.items == [1, 2, 3]

    with obj.batch():
        obj.items.reverse()

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [3, 2, 1]

    # clear rollback
    obj = ListObj()
    obj.items = [1, 2, 3]

    handler = Mock()
    obj.observe("items", ListSignals.SET, handler)

    with obj.batch():
        obj.items.clear()
        obj.items.extend([1, 2, 3])

    handler.assert_not_called()
    assert obj.items == [1, 2, 3]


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


def test_batch_copies_a_list_only_before_its_first_change(mocker):
    """The list is copied once per batch, not on every change (#4968)."""

    class Market(HasEmitters):
        orders = ObservableList()

        def __init__(self):
            super().__init__()
            self.orders = [0]

    market = Market()
    handler = mocker.Mock()
    market.observe("orders", ListSignals.SET, handler)
    copies = mocker.spy(_BatchContext, "capture_original_value_once")

    with market.batch():
        for i in range(1, 50):
            market.orders.append(i)
        market.orders[0] = -1
        del market.orders[1]

    assert copies.call_count == 1
    assert copies.call_args.args[2] == [0]
    assert list(market.orders) == [-1, *range(2, 50)]
    # The batch still reports the change against the list it started from
    handler.assert_called_once()
    assert handler.call_args.args[0].additional_kwargs == {
        "old": [0],
        "new": [-1, *range(2, 50)],
    }


def test_batch_observable_string_signal_type():
    """Two plain-string "changed" notifications in a batch aggregate into one."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", "changed", handler)

    with obj.batch():
        obj.notify("value", "changed", old=10, new=20)
        obj.notify("value", "changed", old=20, new=30)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ObservableSignals.CHANGED
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 30


def test_batch_list_string_signal_type():
    """Plain-string "set" notifications in a batch aggregate into one."""
    obj = ListObj()
    obj.items = [1, 2, 3]
    handler = Mock()
    obj.observe("items", "set", handler)  # plain-string subscription

    with obj.batch():
        obj.notify("items", "set")  # plain-string notification (first buffered signal)
        obj.items.append(4)  # mutate so old != new at flush
        obj.notify("items", "set")  # second plain-string notification

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ListSignals.SET
    assert signal.additional_kwargs["old"] == [1, 2, 3]
    assert signal.additional_kwargs["new"] == [1, 2, 3, 4]


def test_batch_undeclared_string_signal_type_keeps_all():
    """An undeclared plain-string signal type is not aggregated (existing behavior)."""

    class CustomSignals(SignalType):
        TICK = "tick"

    class CustomObj(HasEmitters):
        def __init__(self):
            super().__init__()
            self.observables["counter"] = frozenset([CustomSignals.TICK])

    obj = CustomObj()
    handler = Mock()
    obj.observe("counter", CustomSignals.TICK, handler)

    with obj.batch():
        obj.notify("counter", CustomSignals.TICK)
        obj.notify("counter", CustomSignals.TICK)
        obj.notify("counter", CustomSignals.TICK)

    assert handler.call_count == 3


def test_batch_observable_enum_signal_type_unchanged():
    """Enum-based signal types still aggregate (existing behavior preserved)."""
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.notify("value", ObservableSignals.CHANGED, old=10, new=20)
        obj.notify("value", ObservableSignals.CHANGED, old=20, new=30)

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ObservableSignals.CHANGED
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 30


def test_batch_string_signal_type_observable_not_in_observables():
    """Plain-string signal for an undeclared observable does not break valid signals.

    notify() during a batch does not validate the observable name, so a signal
    for an unknown observable is buffered. _flush() resolves the signal type
    against observables, finds nothing (declared is None), and passes the plain
    string through unchanged. No subscriber exists for the unknown observable,
    so nothing is dispatched. Crucially, a valid signal for a different,
    declared observable still aggregates and dispatches normally — the invalid
    signal does not interfere.
    """
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.notify("nonexistent_observable", "changed", old=10, new=20)
        obj.value = 20  # valid signal on a declared observable

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ObservableSignals.CHANGED
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 20


def test_batch_string_signal_type_no_matching_declared_member():
    """Plain-string signal with no matching declared member does not break valid signals.

    notify() during a batch does not validate the signal type, so an
    unrecognized plain-string signal is buffered. _flush() resolves it against
    observables["value"], finds no matching member, and passes the plain string
    through unchanged. No subscriber exists for the unrecognized signal, so
    nothing is dispatched. Crucially, a valid signal for the same observable
    still aggregates and dispatches normally — the invalid signal does not
    interfere.
    """
    obj = MyObj(10)
    handler = Mock()
    obj.observe("value", ObservableSignals.CHANGED, handler)

    with obj.batch():
        obj.notify("value", "nonexistent_signal", old=10, new=20)
        obj.value = 20  # valid signal on the same declared observable

    handler.assert_called_once()
    signal = handler.call_args[0][0]
    assert signal.signal_type == ObservableSignals.CHANGED
    assert signal.additional_kwargs["old"] == 10
    assert signal.additional_kwargs["new"] == 20


def test_batch_flush_handler_write_preserves_order():
    """Writes made by a handler during batch flush are delivered after the batch."""
    obj = MultiObj(x=0, y=0)
    seen_y = []

    def on_x(msg):
        obj.y = 99

    def on_y(msg):
        seen_y.append((msg.additional_kwargs["old"], msg.additional_kwargs["new"]))

    obj.observe("x", ObservableSignals.CHANGED, on_x)
    obj.observe("y", ObservableSignals.CHANGED, on_y)

    with obj.batch():
        obj.x = 1
        obj.y = 2

    assert obj.y == 99
    assert seen_y == [(0, 2), (2, 99)]


def test_batch_flush_handler_list_mutation_does_not_corrupt_snapshot():
    """List mutations in a flush handler do not leak into the batch SET snapshot."""

    class MixedObj(HasEmitters):
        x = Observable()
        items = ObservableList()

        def __init__(self):
            super().__init__()
            self.x = 0
            self.items = [1]

    obj = MixedObj()
    events = []

    def on_x(msg):
        obj.items.append(99)

    def on_items(msg):
        events.append((msg.signal_type, dict(msg.additional_kwargs)))

    obj.observe("x", ObservableSignals.CHANGED, on_x)
    obj.observe("items", ListSignals.SET, on_items)
    obj.observe("items", ListSignals.APPENDED, on_items)

    with obj.batch():
        obj.x = 1
        obj.items.append(2)

    assert list(obj.items) == [1, 2, 99]
    assert events == [
        (ListSignals.SET, {"old": [1], "new": [1, 2]}),
        (ListSignals.APPENDED, {"index": 2, "new": 99}),
    ]


def test_batch_flush_handler_nested_batch_preserves_order():
    """A handler opening its own batch during flush delivers after the outer batch."""
    obj = MultiObj(x=0, y=0)
    seen_y = []

    def on_x(msg):
        with obj.batch():
            obj.y = 50
            obj.y = 99

    def on_y(msg):
        seen_y.append((msg.additional_kwargs["old"], msg.additional_kwargs["new"]))

    obj.observe("x", ObservableSignals.CHANGED, on_x)
    obj.observe("y", ObservableSignals.CHANGED, on_y)

    with obj.batch():
        obj.x = 1
        obj.y = 2

    assert seen_y == [(0, 2), (2, 99)]


def test_batch_flush_handler_write_updates_computed_immediately():
    """A handler writing an observable during flush invalidates computed properties right away."""

    class TriggerComputedObj(ComputedObj):
        trigger = Observable()

        def __init__(self):
            super().__init__(val=0)
            self.trigger = 0

    obj = TriggerComputedObj()
    seen_base = []
    seen_doubled_in_handler = []

    # Prime the computed property cache before the batch
    assert obj.doubled == 0

    def on_trigger(msg):
        obj.base = 99
        seen_doubled_in_handler.append(obj.doubled)

    def on_base(msg):
        seen_base.append((msg.additional_kwargs["old"], msg.additional_kwargs["new"]))

    obj.observe("trigger", ObservableSignals.CHANGED, on_trigger)
    obj.observe("base", ObservableSignals.CHANGED, on_base)

    with obj.batch():
        obj.trigger = 1
        obj.base = 2

    assert seen_doubled_in_handler == [198]
    assert seen_base == [(0, 2), (2, 99)]


def test_batch_flush_handler_exception_resets_flush_state():
    """An exception in a flush handler does not leave the emitter stuck queueing."""
    obj = MultiObj(x=0, y=0)
    seen_y = []

    def on_x(msg):
        obj.y = 99
        raise RuntimeError("handler boom")

    def on_y(msg):
        seen_y.append((msg.additional_kwargs["old"], msg.additional_kwargs["new"]))

    obj.observe("x", ObservableSignals.CHANGED, on_x)
    obj.observe("y", ObservableSignals.CHANGED, on_y)

    with pytest.raises(RuntimeError, match="handler boom"), obj.batch():
        obj.x = 1
        obj.y = 2

    # Subsequent writes must dispatch normally
    seen_y.clear()
    obj.y = 100
    assert seen_y == [(99, 100)]


def test_batch_flush_handler_cycle_raises_recursion_error():
    """Mutually triggering handlers during flush fail with RecursionError and recover."""
    obj = MultiObj(x=0, y=0)

    def on_x(msg):
        obj.y += 1

    def on_y(msg):
        obj.x += 1

    obj.observe("x", ObservableSignals.CHANGED, on_x)
    obj.observe("y", ObservableSignals.CHANGED, on_y)

    with pytest.raises(RecursionError), obj.batch():
        obj.x = 1

    # Unsubscribe cycle and confirm normal dispatch still works
    obj.unobserve("x", ObservableSignals.CHANGED, on_x)
    obj.unobserve("y", ObservableSignals.CHANGED, on_y)
    handler = Mock()
    obj.observe("y", ObservableSignals.CHANGED, handler)
    obj.y = obj.y + 1
    handler.assert_called_once()


def test_batch_flush_handler_runs_model_without_missing_recorder_times():
    """A handler calling model.run_for() during a batch flush records every time step."""

    class TrackedModel(Model):
        x = Observable(fallback_value=0)

        def __init__(self):
            super().__init__()
            self.recorder = DataRecorder(self)
            self.data_registry.track_model(self, "model_data", "x").record(
                self.recorder
            )

    model = TrackedModel()

    def on_x(msg):
        model.run_for(3)
        model.stop()

    model.observe("x", ObservableSignals.CHANGED, on_x)

    with model.batch():
        model.x = 1

    df = model.recorder.get_table_dataframe("model_data")
    assert df["time"].tolist() == [0.0, 1.0, 2.0, 3.0]
