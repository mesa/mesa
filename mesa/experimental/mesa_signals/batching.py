"""Batching and suppression of signals for mesa signals.

This module provides context managers for controlling signal dispatch:

- batch(): Buffers signals and dispatches aggregated results on exit
- suppress(): Silently drops all signals during the context

Both batch() and suppress() are used as context managers within HasEmitters. They only
batch or suppress signals emitted by the instance within which they are invoked.

It also provides a functools.singledispatch aggregation system for different signal types, making
it easy for users to add aggregations for their own custom signal types::

    @aggregate.register(MySignalType)
    def _my_aggregate(signal_type, signals, value=None):
        ...

Notes:
    During a batch, computed properties are marked dirty as soon as a value
    they depend on changes; only the signals to subscribers are deferred.

    During suppress, computed properties may become permanently stale because
    their triggering signals are dropped entirely.]]

    @aggregate.register is global to the python process, and it's non-trivial
    to remove it, although you can overwrite it. See also functools.singledispatch for
    more details.

"""

from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING, Any

from .signal_types import ListSignals, ObservableSignals
from .signals_util import Message, SignalType, _has_changed

if TYPE_CHECKING:
    from .core import HasEmitters

__all__ = ["aggregate"]


@functools.singledispatch
def aggregate(
    signal_type: SignalType, signals: list[Message], value: Any = None
) -> list[Message]:
    """Default aggregation: keep all signals as-is.

    Users can register custom aggregators for their own signal types::

        @aggregate.register(MySignalType)
        def _my_aggregate(signal_type, signals, value=None):
            ...

    Notes:
        we need signal_type as the first argument because that is
        how singledispatch can determine which handler to call.

    Args:
        signal_type: the type of signal (used for dispatch)
        signals: list of buffered Message objects
        value: the attribute value captured at the time of the first signal, or None if not captured

    Returns:
        list of Message objects to dispatch

    """
    return signals


@aggregate.register(ObservableSignals)
def _aggregate_observable(
    signal_type: ObservableSignals,
    signals: list[Message],
    value: Any = None,
) -> list[Message]:
    """Aggregate ObservableSignals: keep old from first, new from last.

    A computed property sends only old, since its new value is not known
    until it is read, so its signals aggregate to the first one.
    If old == new after aggregation, return empty list (no net change).
    """
    if not signals:
        return []

    first = signals[0]
    last = signals[-1]

    if "new" not in last.additional_kwargs:
        return [first]

    old = first.additional_kwargs["old"]
    new = last.additional_kwargs["new"]

    if not _has_changed(old, new):
        return []

    return [
        Message(
            name=first.name,
            owner=first.owner,
            signal_type=ObservableSignals.CHANGED,
            additional_kwargs={"old": old, "new": new},
        )
    ]


@aggregate.register(ListSignals)
def _aggregate_list(
    signal_type: ListSignals,
    signals: list[Message],
    value: Any = None,
) -> list[Message]:
    """Aggregate ListSignals: collapse into a single SET signal.

    ``value`` is the pre-batch list state, captured by SignalingList before
    the first mutation. Reads the current list state at flush time for ``new``.

    If old == new after aggregation, return empty list.
    """
    if not signals:
        return []

    old = list(value) if value is not None else []

    # Current list state at flush time
    owner = signals[-1].owner
    name = signals[-1].name
    new = list(getattr(owner, name))

    if not _has_changed(old, new):
        return []

    return [
        Message(
            name=name,
            owner=owner,
            signal_type=ListSignals.SET,
            additional_kwargs={"old": old, "new": new},
        )
    ]


# -- Context managers ---------------------------------------------------------


class _BatchContext:
    """Context manager that batches signals for a HasEmitters instance.

    Signals emitted during the batch are buffered. On exit, they are
    aggregated per observable name and dispatched as consolidated signals.

    Nesting is supported: inner batches merge their buffers into the outer
    batch, and only the outermost batch aggregates and dispatches.
    """

    __slots__ = ["_captured_values", "_previous", "buffer", "instance"]

    def __init__(self, instance: HasEmitters):
        self.instance = instance
        self._previous: _BatchContext | None = None
        self.buffer: dict[
            str, list[Message]
        ] = {}  # we cannot use defaultdict here because of snapshot on first entry
        self._captured_values: dict[str, Any] = {}

    def __enter__(self):
        self._previous = self.instance._batch_context
        self.instance._batch_context = self
        return self

    def capture(self, signal: Message):
        """Capture a signal and add it to the buffer.

        On the first signal for a given observable name, stores the current
        attribute value for later use by ``aggregate`` (unless already
        snapshotted before mutation, e.g. by SignalingList).

        Args:
            signal: the Message to buffer

        """
        name = signal.name

        if name not in self.buffer:
            self.buffer[name] = []
            # Only capture if not already snapshotted before mutation. A computed
            # property sends only old, so it needs none, and reading it here
            # would evaluate it in the middle of the batch.
            computed = "new" not in signal.additional_kwargs and (
                signal.signal_type == ObservableSignals.CHANGED
            )
            if name not in self._captured_values and not computed:
                # peek, so this bookkeeping read isn't a read by a computation
                # being evaluated
                current_value = signal.owner.peek(name)
                try:
                    self._captured_values[name] = list(current_value)
                except TypeError:
                    self._captured_values[name] = current_value

        self.buffer[name].append(signal)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.instance._batch_context = self._previous

        # Dispatch even when the batch body raised: the changes it made stay,
        # so subscribers and computed properties must still learn about them.
        if self._previous is not None:
            # Nested batch: merge buffer into parent
            for name, signals in self.buffer.items():
                if name not in self._previous.buffer:
                    self._previous.buffer[name] = []
                    # Transfer captured value if parent doesn't have one yet
                    if (
                        name in self._captured_values
                        and name not in self._previous._captured_values
                    ):
                        self._previous._captured_values[name] = self._captured_values[
                            name
                        ]
                self._previous.buffer[name].extend(signals)
        else:
            # Outermost batch: aggregate and dispatch
            self._flush()

        return False

    def _aggregate_buffer(self) -> list[Message]:
        """Aggregate all buffered signals before any subscriber runs."""
        pending: list[Message] = []
        for name, signals in self.buffer.items():
            if not signals:
                continue

            signal_type = signals[0].signal_type
            value = self._captured_values.get(name, None)

            # A plain string is replaced by the declared member with the same
            # value, so it is aggregated the same way. A signal type that isn't
            # declared stays a string.
            if not isinstance(signal_type, SignalType):
                for member in type(self.instance).observables.get(name, ()):
                    if member == signal_type:
                        signal_type = member
                        break

            pending.extend(aggregate(signal_type, signals, value=value))
        return pending

    def _flush(self):
        """Aggregate buffered signals and dispatch them in wave order."""
        pending = self._aggregate_buffer()
        if not pending:
            return

        # If a handler opens its own batch while an outer flush is already
        # running, append its signals to the next wave so ordering is preserved.
        if self.instance._flush_queue is not None:
            self.instance._flush_queue.extend(pending)
            return

        max_waves = sys.getrecursionlimit()
        waves = 0
        try:
            while pending:
                waves += 1
                if waves > max_waves:
                    raise RecursionError(
                        "Maximum signal dispatch depth exceeded while flushing batch"
                    )
                next_wave: list[Message] = []
                self.instance._flush_queue = next_wave
                for signal in pending:
                    if self.instance._has_subscribers(signal.name, signal.signal_type):
                        self.instance._mesa_notify(signal, skip_computed=True)
                pending = next_wave
        finally:
            self.instance._flush_queue = None

    def capture_original_value_once(self, name, value):
        """Store the original value of an observable while batching.

        Args:
            name: the name of the observable
            value: the original value

        The value will be passed to the aggregator function on flushing and
        can then be used to determine if there has been a change from old to new
        while batching.
        """
        if name not in self._captured_values:
            self._captured_values[name] = value


class _SuppressContext:
    """Context manager that suppresses all signals for a HasEmitters instance.

    No signals are emitted, buffered, or dispatched during suppress.

    Nesting is supported: only the outermost exit restores signal dispatch.
    """

    __slots__ = ["_previous", "instance"]

    def __init__(self, instance: HasEmitters):
        self.instance = instance
        self._previous: bool = False

    def __enter__(self):
        self._previous = self.instance._suppress
        self.instance._suppress = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.instance._suppress = self._previous
        return False
