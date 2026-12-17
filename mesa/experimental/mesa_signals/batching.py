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
    During a batch, computed properties may return stale cached values because
    their triggering signals are deferred. At flush, aggregated signals dispatch
    normally and mark computed properties dirty.

    During suppress, computed properties may become permanently stale because
    their triggering signals are dropped entirely.]]

    @aggregate.register is global to the python process, and it's non-trivial
    to remove it, although you can overwrite it. See also functools.singledispatch for
    more details.

"""

from __future__ import annotations

import contextvars
import functools
from typing import TYPE_CHECKING, Any

from .signal_types import ListSignals, ObservableSignals
from .signals_util import ALL, Message, SignalType, _has_changed

if TYPE_CHECKING:
    from .core import ComputedState, HasEmitters

__all__ = ["aggregate"]


_ACTIVE_BATCH_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "mesa_signal_batch_depth", default=0
)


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

    __slots__ = [
        "_active_batch_token",
        "_captured_values",
        "_computed_reads",
        "_previous",
        "buffer",
        "instance",
    ]

    def __init__(self, instance: HasEmitters):
        self.instance = instance
        self._active_batch_token = None
        self._previous: _BatchContext | None = None
        self.buffer: dict[
            str, list[Message]
        ] = {}  # we cannot use defaultdict here because of snapshot on first entry
        self._captured_values: dict[str, Any] = {}
        # Computed states evaluated during the batch, with the number of
        # buffered signals already observed for each dependency at evaluation.
        self._computed_reads: dict[
            str, dict[ComputedState, dict[SignalType | None, int]]
        ] = {}

    def __enter__(self):
        self._active_batch_token = _ACTIVE_BATCH_DEPTH.set(
            _ACTIVE_BATCH_DEPTH.get() + 1
        )
        self._previous = self.instance._batch_context
        self.instance._batch_context = self
        return self

    def _signal_count(self, name: str, signal_type: SignalType | None) -> int:
        """Return the buffered signal count for a dependency."""
        signals = self.buffer.get(name, ())
        if signal_type is None:
            return len(signals)
        if signal_type == ListSignals.SET:
            # List mutations are aggregated into SET, regardless of their
            # individual raw signal types (APPENDED, REMOVED, and so on).
            return sum(
                isinstance(signal.signal_type, ListSignals) for signal in signals
            )
        return sum(signal.signal_type == signal_type for signal in signals)

    def register_computed_read(
        self,
        name: str,
        state: ComputedState,
        signal_type: SignalType | None = None,
    ) -> None:
        """Record how many buffered changes a computed state has observed.

        If another matching signal for this dependency arrives later in the
        batch, the computed state must be invalidated at flush even when the
        dependency's aggregate has no net change. ``None`` means all signal types.
        """
        reads = self._computed_reads.setdefault(name, {}).setdefault(state, {})
        reads[signal_type] = self._signal_count(name, signal_type)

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
            # Only capture if not already snapshotted before mutation
            if name not in self._captured_values:
                current_value = getattr(signal.owner, name, None)
                try:
                    self._captured_values[name] = list(current_value)
                except TypeError:
                    self._captured_values[name] = current_value

        self.buffer[name].append(signal)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.instance._batch_context = self._previous

        try:
            if exc_type is not None:
                # On exception, discard buffer
                return False

            if self._previous is not None:
                # Nested batch: merge computed reads, adjusting their signal counts
                # by the signals already buffered in the parent context.
                for name, reads in self._computed_reads.items():
                    parent_reads = self._previous._computed_reads.setdefault(name, {})
                    for state, signal_reads in reads.items():
                        parent_signal_reads = parent_reads.setdefault(state, {})
                        for signal_type, observed_count in signal_reads.items():
                            offset = self._previous._signal_count(name, signal_type)
                            parent_signal_reads[signal_type] = offset + observed_count

                # Merge buffered signals into parent.
                for name, signals in self.buffer.items():
                    if name not in self._previous.buffer:
                        self._previous.buffer[name] = []
                        # Transfer captured value if parent doesn't have one yet
                        if (
                            name in self._captured_values
                            and name not in self._previous._captured_values
                        ):
                            self._previous._captured_values[name] = (
                                self._captured_values[name]
                            )
                    self._previous.buffer[name].extend(signals)
            else:
                # Outermost batch: aggregate and dispatch
                self._flush()

            return False
        finally:
            _ACTIVE_BATCH_DEPTH.reset(self._active_batch_token)

    def _flush(self):
        """Aggregate buffered signals, invalidating reads missed by net-zero changes."""
        aggregated_by_name = {}
        for name, signals in self.buffer.items():
            if not signals:
                continue

            signal_type = signals[0].signal_type
            value = self._captured_values.get(name, None)
            aggregated_by_name[name] = aggregate(signal_type, signals, value=value)

        # A computed property may be evaluated after an intermediate mutation.
        # If another matching mutation follows, it must be invalidated even when
        # the dependency's aggregate is empty because the batch has no net change.
        # All affected states are invalidated before dispatch so callbacks cannot
        # read an intermediate cached value while other aggregates are pending.
        states_with_later_changes: dict[ComputedState, None] = {}
        for name, reads in self._computed_reads.items():
            for state, signal_reads in reads.items():
                dynamic_dependencies = state.parents.get(self.instance, {})
                explicit_dependencies = {
                    signal_type
                    for dependency_name, signal_type in state.dependencies
                    if dependency_name == name
                }
                changed_after_read = any(
                    self._signal_count(name, signal_type) > observed_count
                    and (
                        (
                            signal_type is None
                            and (
                                name in dynamic_dependencies
                                or ALL in explicit_dependencies
                            )
                        )
                        or signal_type in explicit_dependencies
                    )
                    for signal_type, observed_count in signal_reads.items()
                )
                if changed_after_read:
                    states_with_later_changes.setdefault(state, None)

        # A pre-invalidation callback can recompute a state and discover a
        # different set of dynamic dependencies. That recomputation sees the
        # final values of the entire batch, so suppress every buffered aggregate.
        all_aggregated_signal_ids = {
            id(signal)
            for aggregated in aggregated_by_name.values()
            for signal in aggregated
        }
        previous_ignored_signals = {}
        if all_aggregated_signal_ids:
            for state in states_with_later_changes:
                previous = state._batch_signals_to_ignore
                previous_ignored_signals[state] = previous
                state._batch_signals_to_ignore = (
                    all_aggregated_signal_ids
                    if previous is None
                    else previous | all_aggregated_signal_ids
                )

        invalidated_states = [
            state for state in states_with_later_changes if not state.is_dirty
        ]

        # Mark every affected state before notifying anyone: an observer of one
        # computed property may read another property affected by this batch.
        for state in invalidated_states:
            state.is_dirty = True

        try:
            for state in invalidated_states:
                state.owner.notify(
                    state.name, ObservableSignals.CHANGED, old=state.value
                )

            for aggregated in aggregated_by_name.values():
                for signal in aggregated:
                    if self.instance._has_subscribers(signal.name, signal.signal_type):
                        self.instance._mesa_notify(signal)
        finally:
            # Ignore only the exact buffered aggregate messages already covered
            # by pre-invalidation. New signals emitted by callbacks must still
            # invalidate computed states normally.
            for state, previous in previous_ignored_signals.items():
                state._batch_signals_to_ignore = previous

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
