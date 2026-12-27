"""Observable collection types that emit signals when modified.

This module extends Mesa's reactive programming capabilities to collection types like
lists. Observable collections emit signals when items are added, removed, or modified,
allowing other components to react to changes in the collection's contents.

The module provides:
- ListSignals: Enum defining signal types for list collections
- ObservableList: A list descriptor that emits signals on modifications
- SignalingList: The underlying list implementation that manages signal emission

These classes enable building models where components need to track and react to
changes in collections of agents, resources, or other model elements.
"""

from collections.abc import Iterable, MutableSequence
from typing import Any

from .core import BaseObservable, HasEmitters, _HasOwner
from .signal_types import ListSignals
from .signals_util import SignalType

__all__ = [
    "ObservableList",
]


def _slice_signal_index(index: slice, length: int) -> slice:
    """Return a slice that selects the same items as ``index`` on a list of ``length``.

    ``slice.indices`` rewrites a reverse slice that reaches the first item so
    that its stop is -1. Using that rewritten slice again reads -1 as the last
    item, so the signal would report an index that selects nothing. A stop of
    ``None`` keeps those items. An empty reverse slice is rewritten with a
    start of -1, which is also read as the last item, so it becomes an empty
    slice instead.
    """
    start, stop, step = index.indices(length)
    if start < 0:
        return slice(0, 0, step)
    return slice(start, None if stop < 0 else stop, step)


class ObservableList(BaseObservable):
    """An ObservableList that emits signals on changes to the underlying list."""

    signal_types: type[SignalType] = ListSignals

    def __init__(self):
        """Initialize the ObservableList."""
        super().__init__(fallback_value=[])

    def __set__(self, instance: "HasEmitters", value: Iterable):
        """Set the value of the descriptor attribute.

        Args:
            instance: The instance on which to set the attribute.
            value: The value to set the attribute to.

        """
        old_list = getattr(instance, self.private_name, None)
        # Augmented assignment has already mutated the SignalingList in place.
        if old_list is not None and value is old_list:
            return
        new_list = SignalingList(value, instance, self.public_name)
        setattr(instance, self.private_name, new_list)
        if old_list is not None:
            old_list.owner = None

        ctx = instance._batch_context
        if ctx is None and not instance._has_subscribers(
            self.public_name, ListSignals.SET
        ):
            return

        # Emit plain list snapshots, like the batched SET signal does. `value`
        # may be a generator that SignalingList has already consumed.
        old_value = [] if old_list is None else list(old_list.data)
        if ctx is not None:
            ctx.capture_original_value_once(self.public_name, old_value)
        instance.notify(
            self.public_name,
            ListSignals.SET,
            old=old_value,
            new=list(new_list.data),
        )


class SignalingList(_HasOwner, MutableSequence[Any]):
    """A standard list that emits signals on changes to the underlying list."""

    __slots__ = ["data", "name"]
    __hash__ = None

    def __init__(self, iterable: Iterable, owner: HasEmitters, name: str):
        """Initialize a SignalingList.

        Args:
            iterable: initial values in the list
            owner: the HasEmitters instance on which this list is defined
            name: the attribute name to which this list is assigned

        """
        self.owner = owner
        self.name: str = name
        self.data = list(iterable)

    def _snapshot_if_batching(self):
        """Snapshot list state into the batch context before the first mutation."""
        owner = self.owner
        ctx = owner._batch_context if owner is not None else None
        # Copy only before the first change: later copies would be thrown away,
        # and copying on every change makes a batch quadratic in the list length.
        if ctx is not None and self.name not in ctx._captured_values:
            ctx.capture_original_value_once(self.name, list(self.data))

    def _notify(self, signal_type, **kwargs):
        """Emit a mutation only while this list is attached to its owner."""
        owner = self.owner
        if owner is not None:
            owner.notify(self.name, signal_type, **kwargs)

    def __setitem__(self, index: int | slice, value: Any) -> None:
        """Set item(s) by index or slice.

        Args:
            index: the index or slice to set
            value: the item (or iterable for slices) to set

        """
        self._snapshot_if_batching()
        if isinstance(index, slice):
            # The signal index must select the same items on the list as it was.
            normalized_index = _slice_signal_index(index, len(self.data))
            old_value = self.data[index]
            new_value = list(value)
            self.data[index] = new_value
            self._notify(
                ListSignals.REPLACED,
                index=normalized_index,
                old=old_value,
                new=new_value,
            )
        else:
            if index < 0:
                index += len(self.data)
            if not 0 <= index < len(self.data):
                raise IndexError("list assignment index out of range")
            old_value = self.data[index]
            self.data[index] = value
            self._notify(ListSignals.REPLACED, index=index, old=old_value, new=value)

    def __delitem__(self, index: int | slice) -> None:
        """Delete item(s) by index or slice.

        Args:
            index: the index or slice to delete

        """
        self._snapshot_if_batching()
        if isinstance(index, slice):
            normalized_index = _slice_signal_index(index, len(self.data))
            old_value = self.data[index]
        else:
            if index < 0:
                index += len(self.data)
            if not 0 <= index < len(self.data):
                raise IndexError("list assignment index out of range")
            old_value = self.data[index]
            normalized_index = index
        del self.data[index]
        self._notify(ListSignals.REMOVED, index=normalized_index, old=old_value)

    def __getitem__(self, index) -> Any:
        """Get item at index.

        Args:
            index: The index of the item to retrieve

        Returns:
            the item at index
        """
        return self.data[index]

    def __len__(self) -> int:
        """Return the length of the list."""
        return len(self.data)

    def insert(self, index, value):
        """Insert value at index.

        Args:
            index: the index to insert value into
            value: the value to insert

        """
        self._snapshot_if_batching()
        # Normalize before insert: clamp to [0, len] to match list.insert behavior
        if index < 0:
            index = max(0, index + len(self.data))
        elif index > len(self.data):
            index = len(self.data)
        self.data.insert(index, value)
        self._notify(ListSignals.INSERTED, index=index, new=value)

    def append(self, value):
        """Append value to list.

        Args:
            value: the value to append

        """
        self._snapshot_if_batching()
        index = len(self.data)
        self.data.append(value)
        self._notify(ListSignals.APPENDED, index=index, new=value)

    def sort(self, *, key=None, reverse=False):
        """Sort the list in place, as one REPLACED signal for the whole list.

        Args:
            key: function that gives the value to sort each item by
            reverse: sort from largest to smallest if True

        """
        self[:] = sorted(self.data, key=key, reverse=reverse)

    def reverse(self):
        """Reverse the list in place, as one REPLACED signal for the whole list."""
        self[:] = reversed(self.data)

    def clear(self):
        """Remove all items from the list, as one REMOVED signal."""
        if self.data:
            del self[:]

    def copy(self) -> list:
        """Return a shallow copy as a plain list, like slicing does."""
        return self.data.copy()

    # For copy.copy() too, which otherwise gives a SignalingList sharing this one's data
    __copy__ = copy

    @staticmethod
    def _as_list(other: object) -> list | None:
        """The plain list behind another SignalingList or plain list, else None."""
        if isinstance(other, SignalingList):
            return other.data
        if isinstance(other, list):
            return other
        return None

    def __eq__(self, other: object) -> bool:
        """Compare list contents with another SignalingList or plain list."""
        other = self._as_list(other)
        return NotImplemented if other is None else self.data == other

    def __add__(self, other: object) -> list:
        """Concatenate with another SignalingList or plain list, as a plain list."""
        other = self._as_list(other)
        return NotImplemented if other is None else self.data + other

    def __radd__(self, other: object) -> list:
        """Concatenate a plain list with this one, as a plain list."""
        other = self._as_list(other)
        return NotImplemented if other is None else other + self.data

    def __mul__(self, n: int) -> list:
        """Repeat the list n times, as a plain list."""
        return self.data * n

    __rmul__ = __mul__

    def __imul__(self, n: int) -> "SignalingList":
        """Repeat the list n times in place, as one REPLACED signal."""
        self[:] = self.data * n
        return self

    def __str__(self):
        return self.data.__str__()

    def __repr__(self):
        return self.data.__repr__()
