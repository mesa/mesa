"""Signals let objects react to changes in other objects.

An :class:`Observable` sends a signal when it gets a new value, and a method decorated
with :func:`emit` sends one when it's called. Other objects subscribe to these signals
with :meth:`HasEmitters.observe`.

Of the methods of :class:`HasEmitters`, only ``observe``, ``unobserve`` and ``notify`` are
stable. The others can still change, just like the names in
:mod:`mesa.experimental.signals`.
"""

from .core import HasEmitters, Observable, emit
from .signal_types import ModelSignals, ObservableSignals
from .signals_util import ALL, Message, SignalType

__all__ = [
    "ALL",
    "HasEmitters",
    "Message",
    "ModelSignals",
    "Observable",
    "ObservableSignals",
    "SignalType",
    "emit",
]
