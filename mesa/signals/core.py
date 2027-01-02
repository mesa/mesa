"""Core implementation of Mesa's reactive programming system.

This module provides the foundational classes for Mesa's observable/reactive programming
functionality:

- BaseObservable: Abstract base class defining the interface for all observables
- Observable: Main class for creating observable properties that emit change signals
- computed_property: Decorator for creating properties that automatically update based on dependencies
- HasEmitters: Mixin class that enables an object to contain and manage observables
- emit: Decorator for methods that emit signals

The module implements a robust reactive system where changes to observable properties
automatically trigger updates to dependent computed values and notify subscribed
observers. This enables building models with complex interdependencies while maintaining
clean separation of concerns.
"""

from __future__ import annotations

import copy
import enum
import functools
import weakref
from collections import defaultdict, namedtuple
from collections.abc import (
    Callable,
    Generator,
    Hashable,
    Iterable,
    MutableSequence,
    Set,
)
from types import MethodType
from typing import Any, ClassVar, Literal

from mesa.signals.signals_util import (
    ALL,
    Message,
    SignalType,
    _has_changed,
)
from mesa.utils import WeakRef, _SerializableMethod, create_callable_reference

from .signal_types import ObservableSignals

# A handler is held by weak reference, so it must be kept alive by something else
_DEAD_HANDLER_MESSAGE = (
    "handler must stay alive after subscription; a lambda or an inline partial "
    "is collected right away, so use a method or a named function"
)

__all__ = [
    "BaseObservable",
    "HasEmitters",
    "Observable",
    "computed_property",
    "emit",
]


ObservableName = str | type(ALL) | Iterable[str]
SignalSpec = str | SignalType | type(ALL) | Iterable[str | SignalType]
DependencySpec = tuple[str, *tuple[str | SignalType | type(ALL), ...]]


_hashable_signal = namedtuple("_HashableSignal", "instance name")

_NO_FALLBACK = object()  # sentinel: no fallback value was given


class _Failed:
    """Recorded for a read that raised an error, in place of the value."""


# The computations being evaluated, innermost last. Each entry is the computed
# state, the observables it has read so far, and whether reads are recorded.
# peek() adds an entry without a computed state, so reads made through it are not
# recorded. Sending a signal adds an entry with the computed state and its reads
# but without recording, so what observers read doesn't count as read by the
# computation, while what they write is still checked against it. There is one
# stack per process, so computed properties must not be evaluated in several
# threads at the same time.
_EVALUATIONS: list[tuple[ComputedState | None, set[_hashable_signal], bool]] = []


def _record_read(instance: HasEmitters, name: str, value: Any) -> None:
    """Record a read of ``instance.name`` by the computation being evaluated."""
    if _EVALUATIONS:
        computed, reads, recording = _EVALUATIONS[-1]
        if recording:
            computed._record_access(instance, name, value)
            reads.add(_hashable_signal(instance, name))


def _record_failed_read(instance: HasEmitters, name: str) -> None:
    """Record that reading ``instance.name`` raised an error.

    The computation may handle the error, so it depends on this as well. It got no
    value, so it may still write to it.
    """
    if _EVALUATIONS and _EVALUATIONS[-1][2]:
        _EVALUATIONS[-1][0]._record_access(instance, name, _Failed)


def _find_dependent_computation(
    instance: HasEmitters, name: str
) -> ComputedState | None:
    """Return the computation being evaluated if it has read ``instance.name``.

    Writing ``instance.name`` from within that computation would change a value
    it depends on while it is being calculated.
    """
    if _EVALUATIONS:
        computed, reads, _ = _EVALUATIONS[-1]
        if computed is not None and _hashable_signal(instance, name) in reads:
            return computed
    return None


class BaseObservable:
    """Base class for all Observables.

    An Observable is a descriptor declared as a class attribute of a
    HasEmitters subclass. It stores its value on the instance as ``_<name>``
    and defines the signal types it can emit (``signal_types``). Subclasses
    decide when to emit them.
    """

    signal_types: type[SignalType] = SignalType

    def __init__(self, fallback_value=None):
        """Initialize a BaseObservable.

        Args:
            fallback_value: value to use before the attribute has been
                assigned. What that means is up to the subclass. Observable
                returns it on read and reports it as ``old`` for the first
                assignment; ObservableList ignores it, so reading an
                unassigned ObservableList raises AttributeError.
        """
        super().__init__()
        self.public_name: str
        self.private_name: str
        self.fallback_value = fallback_value

    def __get__(self, instance: HasEmitters, owner):  # noqa: D105
        # Class-level access (e.g. ``MyAgent.value``) returns the descriptor
        # itself, following the standard descriptor protocol used by ``property``.
        if instance is None:
            return self

        try:
            value = self._get_value(instance)
        except Exception:
            _record_failed_read(instance, self.public_name)
            raise

        if _EVALUATIONS and _EVALUATIONS[-1][2]:
            # Record None for mutable sequences to prevent memory leaks and
            # ensure in-place mutations bypass the `old != new` check.
            _record_read(
                instance,
                self.public_name,
                None if isinstance(value, MutableSequence) else value,
            )

        return value

    def _get_value(self, instance: HasEmitters):
        """Return the stored value; raises AttributeError if never assigned."""
        return getattr(instance, self.private_name)

    def __set_name__(self, owner: HasEmitters, name: str):  # noqa: D105
        self.public_name = name
        self.private_name = f"_{name}"

    def __set__(self, instance: HasEmitters, value):  # noqa: D105
        raise NotImplementedError(
            f"{type(self).__name__} must implement __set__ to store values and "
            "emit its signals"
        )

    def __str__(self):  # noqa: D105
        return f"{self.__class__.__name__}: {self.public_name}"


class Observable(BaseObservable):
    """Observable descriptor.

    Assigning a value to an Observable emits ObservableSignals.CHANGED to its
    subscribers if the new value differs from the current one, compared with
    ``!=``. Assigning an equal value emits nothing. If the comparison has no
    single truth value, as for NumPy arrays with more than one element, the
    assignment is treated as a change.

    Observables signal on assignment only. Changes made in place to a mutable
    value are not observed: appending to a list, setting an element of a NumPy
    array, or changing an attribute of an object held in the Observable. To
    signal such a change, assign a new value. For lists, use ObservableList,
    which also signals changes made in place.

    Assign an initial value in ``__init__``. Reading an Observable before it
    has been assigned raises AttributeError, unless it was created with a
    ``fallback_value``, which is returned instead. The fallback is shared by
    all instances, so use an immutable value. The value is stored on the
    instance as ``_<name>``; setting that attribute directly bypasses the
    signal.

    Subscribers receive a Message whose ``additional_kwargs`` hold the ``old``
    and ``new`` values. For the first assignment, ``old`` is the
    ``fallback_value``, or None if there is none. Assigning a value equal to
    the fallback therefore emits nothing.

    Examples:
        >>> from mesa.signals import (
        ...     HasEmitters, Observable, ObservableSignals
        ... )
        >>> class Wallet(HasEmitters):
        ...     balance = Observable()
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.balance = 0
        >>> def report(message):
        ...     print(message.name, message.additional_kwargs)
        >>> wallet = Wallet()
        >>> wallet.observe("balance", ObservableSignals.CHANGED, report)
        >>> wallet.balance = 5
        balance {'old': 0, 'new': 5}
        >>> wallet.balance = 5  # an equal value emits nothing

        With a ``fallback_value``, an unassigned Observable can be read, and
        the fallback is the ``old`` value of the first assignment:

        >>> class Meter(HasEmitters):
        ...     reading = Observable(fallback_value=0)
        >>> meter = Meter()
        >>> meter.reading
        0
        >>> meter.observe("reading", ObservableSignals.CHANGED, report)
        >>> meter.reading = 3
        reading {'old': 0, 'new': 3}

    """

    # fixme: when we go to 3.13, we might explore changing this into a property
    #    instead of descriptor, which is likely to be more performant
    signal_types = ObservableSignals

    def __init__(self, fallback_value=_NO_FALLBACK):
        """Initialize an Observable.

        Args:
            fallback_value: value returned when the Observable is read before
                it has been assigned, and the old value for the first
                assignment. It is shared by all instances, so use an immutable
                value. Without it, reading before assignment raises
                AttributeError.
        """
        super().__init__(fallback_value=fallback_value)

    def _get_value(self, instance: HasEmitters):
        if self.fallback_value is _NO_FALLBACK:
            return getattr(instance, self.private_name)
        return getattr(instance, self.private_name, self.fallback_value)

    def __set__(self, instance: HasEmitters, value):  # noqa D103
        if _EVALUATIONS and (
            computed := _find_dependent_computation(instance, self.public_name)
        ):
            raise ValueError(
                f"cyclical dependency detected: Computed({computed.name}) tries to change "
                f"{instance.__class__.__name__}.{self.public_name} while also being dependent on it"
            )

        send_notify = False
        old_value = None
        try:
            has_subscribers = instance._has_subscribers(
                self.public_name, ObservableSignals.CHANGED
            )
        except AttributeError:
            # Checked here and not when the class is defined, because a mixin with
            # an Observable doesn't have to be a HasEmitters itself
            if isinstance(instance, HasEmitters):
                raise
            raise TypeError(
                f"{type(instance).__name__} has the Observable "
                f"{self.public_name!r}, so it must also inherit from HasEmitters"
            ) from None
        if has_subscribers:
            fallback = (
                None if self.fallback_value is _NO_FALLBACK else self.fallback_value
            )
            old_value = getattr(instance, self.private_name, fallback)
            if _has_changed(old_value, value):
                send_notify = True
        setattr(instance, self.private_name, value)

        if send_notify:
            instance.notify(
                self.public_name,
                ObservableSignals.CHANGED,
                old=old_value,
                new=value,
            )


class _HasOwner:
    """Refers to the object that holds it, without keeping that object alive.

    A normal reference back to the owner would make a cycle. Python then doesn't free a
    removed agent until its garbage collector runs. Until then, the agent's handlers are
    still called, so the results of a model would depend on when that happens.
    """

    __slots__ = ["_owner_ref"]

    @property
    def owner(self) -> HasEmitters | None:
        """The object that holds this, or None if there is none (anymore)."""
        return self._owner_ref() if self._owner_ref is not None else None

    @owner.setter
    def owner(self, owner: HasEmitters | None) -> None:
        self._owner_ref = WeakRef(owner) if owner is not None else None


class ComputedState(_HasOwner):
    """Internal class to hold the state of a computed property for a specific instance."""

    __slots__ = [
        "__weakref__",
        "dependencies",
        "explicit_dependency_changed",
        "failed_read",
        "func",
        "has_failed",
        "is_dirty",
        "name",
        "parents",
        "reads",
        "value",
    ]

    def __init__(
        self,
        owner: HasEmitters,
        name: str,
        func: Callable,
        dependencies: Iterable[DependencySpec] | None = None,
    ):
        """Initialize a ComputedState.

        Args:
            owner: the HasEmitters instance on which this state is defined
            name: the name of the computed property
            func: the computation function
            dependencies: optional iterable of explicit dependencies to track
        """
        self.owner = owner
        self.name = name
        self.func = func
        self.value = None
        self.is_dirty = True
        self.has_failed = False
        # The owner, name and error of the read that failed while checking for changes
        self.failed_read: tuple[HasEmitters, str, Exception] | None = None
        self.explicit_dependency_changed = False
        self.parents: weakref.WeakKeyDictionary[HasEmitters, dict[str, Any]] = (
            weakref.WeakKeyDictionary()
        )
        # What was read, in order: the owner and the name. Their values are in parents
        self.reads: list[tuple[WeakRef, str]] = []
        self.dependencies: list[tuple[str, SignalType]] = []
        self._add_dependencies(owner, dependencies or ())

    def _add_dependencies(
        self, owner: HasEmitters, dependencies: Iterable[DependencySpec]
    ) -> None:
        """Depend on signals of owner, next to the Observables that are read."""
        for obs_name, *signal_types in dependencies:
            for signal_type in signal_types or [ALL]:
                owner.observe(
                    obs_name, signal_type, self._set_dirty_from_explicit_dependency
                )
                if (obs_name, signal_type) not in self.dependencies:
                    self.dependencies.append((obs_name, signal_type))

    def _set_dirty(self) -> list[tuple[ComputedState, Any]]:
        """Mark this state, and every state that depends on it, as dirty.

        Sends no signals, so that all of them are marked before a handler runs.

        Returns:
            The states that were not dirty yet, each with its old value.
        """
        owner = self.owner
        # A handler may have removed the owner while a signal still has to reach this
        if self.is_dirty or owner is None:
            return []
        self.is_dirty = True
        dependents = owner._mark_computed_dirty(self.name, ObservableSignals.CHANGED)
        return [(self, self.value), *dependents]

    def _set_dirty_from_explicit_dependency(self) -> list[tuple[ComputedState, Any]]:
        # There is no recorded value to compare for an explicit dependency, so its
        # signal always leads to a new evaluation.
        self.explicit_dependency_changed = True
        return self._set_dirty()

    def _record_access(
        self, parent: HasEmitters, name: str, current_value: Any
    ) -> None:
        """Records access to a parent Observable.

        Args:
            parent: the HasEmitters instance to which the Observable belongs
            name: the public name of the Observable
            current_value: the current value of the Observable

        """
        observations = self.parents.setdefault(parent, {})
        if name not in observations:
            self.reads.append((WeakRef(parent), name))
        observations[name] = current_value

    def _has_changed_reads(self) -> bool:
        """Return whether one of the values that were read has changed.

        They are checked in the order in which they were read, up to the first change.
        The values after that may not be needed anymore, so they aren't computed.
        """
        _EVALUATIONS.append((None, set(), False))  # this isn't a read, see peek
        try:
            for ref, name in self.reads:
                parent = ref()
                if parent is None:
                    continue
                old_value = self.parents[parent][name]
                # Only func knows if it handles an error, so then it has to run
                if old_value is _Failed:
                    return True
                try:
                    value = getattr(parent, name)
                except Exception as error:
                    self.failed_read = parent, name, error
                    return True
                if _has_changed(old_value, value):
                    return True
        finally:
            _EVALUATIONS.pop()
        return False

    def raise_known_error(self) -> None:
        """Raise the error that the reader just got from this when it checked for changes.

        Computing the value again would double the work with every step of a chain.
        """
        reader = _EVALUATIONS[-1][0] if _EVALUATIONS else None
        if reader is None or not reader.failed_read or self.is_dirty:
            return
        parent, name = reader.failed_read[:2]
        if parent is self.owner and name == self.name:
            # Not in a local variable, as the error would then make a cycle with its
            # own traceback. It is only used once, the reader may solve the problem.
            try:
                raise reader.failed_read[2]
            finally:
                reader.failed_read = None

    def evaluate(self) -> Any:
        """Recompute the value by calling self.func, tracking dependencies as it runs.

        Any Observable read during the call is recorded as a dependency, and
        subscriptions are updated so this state is marked dirty again when
        one of them changes. This is also done after an error, as that may be
        gone after such a change.

        Raises:
            Exception: Any exception raised by self.func propagates
                unchanged. value stays as it was, and has_failed is set.

        Returns:
            The newly computed value.
        """
        old_parents = self.parents
        self.parents, self.reads = weakref.WeakKeyDictionary(), []

        # This evaluation only checks writes against its own reads.
        _EVALUATIONS.append((self, set(), True))
        self.has_failed = True
        try:
            self.value = self.func(self.owner)
            self.has_failed = False
        finally:
            _, reads, _ = _EVALUATIONS.pop()
            # The outer computation depends on what this one read.
            if _EVALUATIONS and _EVALUATIONS[-1][2]:
                _EVALUATIONS[-1][1].update(reads)

            # Diffing engine: subscribe/unsubscribe as dependencies come and go.
            old_deps = {(p, attr) for p, attrs in old_parents.items() for attr in attrs}
            new_deps = {
                (p, attr) for p, attrs in self.parents.items() for attr in attrs
            }

            for p, attr in old_deps - new_deps:
                p.unobserve(attr, ALL, self._set_dirty)
            for p, attr in new_deps - old_deps:
                p.observe(attr, ALL, self._set_dirty)

            self.failed_read = None
            self.is_dirty = False
            self.explicit_dependency_changed = False
        return self.value

    def __deepcopy__(self, memo: dict[int, Any]) -> ComputedState:
        """Deep-copy state while remapping weak-keyed parents through ``memo``."""
        cls = self.__class__
        copied = cls.__new__(cls)
        memo[id(self)] = copied
        copied.owner = copy.deepcopy(self.owner, memo)
        copied.name = self.name
        copied.func = self.func
        copied.value = copy.deepcopy(self.value, memo)
        copied.is_dirty = self.is_dirty
        copied.has_failed = self.has_failed
        copied.failed_read = None
        copied.explicit_dependency_changed = self.explicit_dependency_changed
        copied.dependencies = copy.deepcopy(self.dependencies, memo)
        copied.parents = weakref.WeakKeyDictionary(
            {
                copy.deepcopy(parent, memo): copy.deepcopy(attrs, memo)
                for parent, attrs in self.parents.items()
            }
        )
        copied.reads = copy.deepcopy(self.reads, memo)
        return copied

    def __getstate__(self) -> dict[str, Any]:
        """Prepare state for pickling without WeakKeyDictionary or shadowed func."""
        descriptor = getattr(type(self.owner), self.name, None)
        is_computed_prop = isinstance(descriptor, ComputedProperty)
        return {
            "owner": self.owner,
            "name": self.name,
            # Without an owner, the function is never called again
            "func": None if is_computed_prop or self.owner is None else self.func,
            "_from_computed_property": is_computed_prop,
            "value": self.value,
            "is_dirty": self.is_dirty,
            "has_failed": self.has_failed,
            "explicit_dependency_changed": self.explicit_dependency_changed,
            "dependencies": self.dependencies,
            "parents": list(self.parents.items()),
            "reads": self.reads,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and weak-keyed parent tracking after unpickling."""
        self.owner = state["owner"]
        self.name = state["name"]
        if state.pop("_from_computed_property", False):
            descriptor = getattr(type(self.owner), self.name)
            self.func = descriptor.fget.__wrapped__
        else:
            self.func = state["func"]
        self.value = state["value"]
        self.is_dirty = state["is_dirty"]
        self.has_failed = state["has_failed"]
        self.failed_read = None
        self.explicit_dependency_changed = state["explicit_dependency_changed"]
        self.dependencies = state["dependencies"]
        self.parents = weakref.WeakKeyDictionary(state["parents"])
        self.reads = state["reads"]


def _handler_key(handler: Callable) -> Hashable:
    """Return the key under which a handler is subscribed.

    Two bound methods of the same object and function are the same handler, as
    are two references to one function. The key uses identities rather than the
    weak reference itself, because hashing a reference hashes its object, which
    fails for an object that defines __eq__ without __hash__. A subscriber is
    held only weakly, so an identity may be reused once its object is gone;
    observe then replaces the dead entry under that key.
    """
    if isinstance(handler, (MethodType, _SerializableMethod)):
        return id(handler.__self__), handler.__func__
    return id(handler)


def _marks_computed_dirty(handler: Callable | None) -> bool:
    """Return whether handler belongs to a computed property, which only marks it dirty."""
    return isinstance(getattr(handler, "__self__", None), ComputedState)


class ComputedProperty(property):
    """A custom property class to identify computed properties."""

    signal_types = ObservableSignals

    def __set_name__(self, owner: type, name: str) -> None:
        """Use the name of the attribute, which can differ from that of the function."""
        super().__set_name__(owner, name)
        # Only the first name counts, also if another class uses the same property under
        # another name. On the function, as a property with a setter is a new object.
        if not self.fget.is_named:
            self.fget.name, self.fget.key = name, f"_computed_{name}"
            self.fget.is_named = True


def computed_property(
    func: Callable | None = None,
    *,
    dependencies: Iterable[DependencySpec] | None = None,
) -> property:
    """Decorator to create a computed property.

    Acts like @property, but the value is cached. The Observables read while
    computing it become its dependencies. When a dependency signals a change,
    the cached value is marked stale and ObservableSignals.CHANGED is emitted
    for the computed property, with only ``old`` in the message: the new value
    is computed the next time the property is read, not when the dependency
    changes.

    So the signal means that a value you have read may have changed. To be told
    about every change, a handler has to read the property each time it is called.
    Also read it once before that, when everything it uses exists. Otherwise the
    handler is only called again after something else has read the property, such as
    a data recorder, and then recording the property changes what the model does::

        class Sheep(Agent, HasEmitters):
            energy = Observable()

            @computed_property
            def hungry(self):
                return self.energy < 5

            def __init__(self, model):
                super().__init__(model)
                self.energy = 10
                self.observe("hungry", ObservableSignals.CHANGED, self.eat)
                self.hungry  # read it once

            def eat(self, signal):
                if self.hungry:  # and in the handler
                    self.energy += 6

    A computed property must not assign to an Observable it depends on; doing
    so raises ValueError (cyclical dependency).

    Only the computation's own reads count as dependencies, also those that raise
    an error, so it can handle errors. A value read through ``peek()``, and anything
    an observer reads while the computation sends a signal, does not.

    Args:
        func: The function to be decorated.
        dependencies: Signals to depend on, next to the Observables that are read.
            Each one is a tuple with the name of an Observable or emitter, followed
            by the signals to follow. Without a signal, all of them are followed.

            - ``("items", ListSignals.APPENDED)`` follows one signal
            - ``("items", ListSignals.APPENDED, ListSignals.REMOVED)`` follows both
            - ``("items",)`` or ``("items", ALL)`` follows every signal of ``items``

    Raises:
        TypeError: If a dependency is a string instead of a tuple.
    """
    if isinstance(dependencies, str):
        dependencies = (dependencies,)
    dependencies = tuple(dependencies or ())
    for dependency in dependencies:
        if isinstance(dependency, str):
            raise TypeError(
                "Each dependency of a computed property has to be a tuple, such as "
                f'[("price", ObservableSignals.CHANGED)]. Got {dependency!r}.'
            )

    def decorator(computation_func):
        @functools.wraps(computation_func)
        def wrapper(self: HasEmitters):
            state = getattr(self, wrapper.key, None)
            if state is None or state.func is not computation_func:
                current = getattr(type(self), wrapper.name, None)
                if getattr(current, "fget", None) is not wrapper:
                    # Read with super() by what overrides this property. This is part of
                    # that computation, so what it depends on counts for that one.
                    if dependencies and _EVALUATIONS and _EVALUATIONS[-1][2]:
                        _EVALUATIONS[-1][0]._add_dependencies(self, dependencies)
                    return computation_func(self)
                state = ComputedState(
                    self, wrapper.name, computation_func, dependencies=dependencies
                )
                setattr(self, wrapper.key, state)

            if state.is_dirty or state.has_failed:
                # This isn't a method, as another call for each property in a chain
                # makes Python reach its recursion limit earlier.
                try:
                    state.raise_known_error()
                    # Check if an explicit dependency or a parent actually changed.
                    # After an error it is computed again in any case, so the error is
                    # raised again.
                    if (
                        state.has_failed
                        or state.explicit_dependency_changed
                        or not state.parents
                        or state._has_changed_reads()
                    ):
                        state.evaluate()
                except Exception:
                    _record_failed_read(self, wrapper.name)
                    raise

                state.is_dirty = False

            if _EVALUATIONS:
                _record_read(self, wrapper.name, state.value)

            return state.value

        wrapper.name = computation_func.__name__
        wrapper.key = f"_computed_{wrapper.name}"
        wrapper.is_named = False
        return ComputedProperty(wrapper)

    if func is None:
        # Called with arguments: @computed_property(dependencies=...)
        return decorator
    else:
        # Called without arguments: @computed_property
        return decorator(func)


class HasEmitters:
    """Mixin that lets an object hold Observables and emit signals.

    Declare Observables, ObservableLists and computed properties as class
    attributes; HasEmitters discovers them when the subclass is created. A
    subclass's ``__init__`` must call ``super().__init__()``.

    A class declares the signals it sends in the class attribute
    ``emitted_signals``. It maps an emitter name to an enum of signal types, or
    to a set of signal types, for example
    ``emitted_signals = {"phases": PhaseSignals, "model": {ModelSignals.RUN_ENDED}}``.
    The name groups related signals, and a class can declare several names.
    A signal sent directly with ``notify`` must be declared there. A method
    decorated with ``emit`` sends a signal each time it is called, and declares
    that signal itself. Only declared signals can be observed.

    Declarations under the same emitter name are combined, whether they come
    from ``emitted_signals``, from ``emit``, or from a parent class. So a
    subclass adds signals by declaring a new enum, either under a new name or
    under a name it inherits. Signals are compared by their value, so two
    enums under one name can't have members with the same value. An emitter
    name can't also be the name of an Observable or computed property, because
    the name then no longer says what sent the signal.

    Other code subscribes with ``observe`` (one instance) or ``observe_class``
    (all instances of the class). Handlers are called with a Message
    describing the signal.

    Subscriptions hold their handlers by weak reference, so subscribing does
    not keep a handler alive. A bound method stays subscribed as long as its
    object exists. A function defined inside another function is dropped as soon
    as nothing else refers to it, and is then no longer called; keep a
    reference to such a handler, or use a method or a module-level function
    instead. Passing a ``lambda`` or an already-collected handler (such as an
    inline ``functools.partial``) raises ``ValueError``.

    Subscriptions are kept when the object is deep-copied or pickled, as far
    as their handlers come along. A bound method is re-bound to a copy of its
    object, so it stays subscribed only if that object is copied along with
    this one, for example because it is held in one of its attributes;
    otherwise the copy loses the subscription. A module-level function stays
    subscribed as the same function; for pickle it must be importable by name.

    Attributes:
        subscribers: mapping of observables/emitters and signal type to subscribers
        observables: mapping of every observable and emitter name to the frozenset
            of signal types it sends, combined over the class and its parents

    """

    # (observable_name, signal_type) -> {handler key: weak reference to handler}.
    # A dict keeps the order handlers subscribed in and makes unobserve a lookup;
    # see _handler_key for why the key is not the weak reference itself.
    _mesa_subscribers: dict[tuple[str, SignalType], dict[Hashable, weakref.ref]]
    observables: dict[str, frozenset[SignalType]]

    _class_subscribers: ClassVar[
        dict[tuple[str, SignalType], dict[Hashable, weakref.ref]]
    ] = defaultdict(dict)
    # The class-level subscribers of this class and of its bases, most derived first
    _class_subscriber_chain: ClassVar[tuple[dict, ...]] = (_class_subscribers,)
    # Set by observe_class on the class it is called on, so its subclasses see it too
    _observed_by_class: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        """Initialize a HasEmitters subclass."""
        super().__init_subclass__(**kwargs)
        cls.observables = dict(descriptor_generator(cls))
        cls._class_subscribers = defaultdict(dict)
        # A subscription on a base class also covers instances of its subclasses
        cls._class_subscriber_chain = tuple(
            klass.__dict__["_class_subscribers"]
            for klass in cls.__mro__
            if "_class_subscribers" in klass.__dict__
        )

    def __init__(self, *args, **kwargs) -> None:
        """Initialize a HasEmitters."""
        super().__init__(*args, **kwargs)
        self._mesa_subscribers = defaultdict(dict)
        self._batch_context = None
        self._unsent: dict[str, list[Message]] = {}
        self._suppress = False
        # Set by observe once a computed property depends on this object
        self._observed_by_computed = False

    @property
    def subscribers(self) -> dict[tuple[str, SignalType], dict[Hashable, weakref.ref]]:
        """The subscribed handlers, by name and signal type. Only for inspection."""
        return self._mesa_subscribers

    @subscribers.setter
    def subscribers(self, value) -> None:
        raise AttributeError(
            f"subscribers of a {type(self).__name__} can't be set, it holds the "
            "handlers that listen to its signals. Use another name for your own "
            "attribute."
        )

    def __getstate__(self):
        """Return the state for pickle and deepcopy.

        Subscribers are stored as weak references, which can be neither pickled nor
        deep-copied. Live subscribers are therefore replaced by strong references to
        their handlers, and subscribers that have already been collected are dropped.
        ``__setstate__`` turns the handlers back into weak references.

        Notes:
            A bound method of an object that is copied along with the emitter is
            re-bound to the copy. A plain function or closure is not copied by
            ``deepcopy`` and, for ``pickle``, has to be importable by name, so
            handlers that must follow a copy should be bound methods.
        """
        state = super().__getstate__()
        # A subclass with __slots__ returns a (dict, slots) tuple. The subscribers
        # always live in the instance dict, which is copied so that the live object
        # keeps its weak references.
        instance_state, slot_state = (
            state if isinstance(state, tuple) else (state, None)
        )
        instance_state = dict(instance_state)
        instance_state["_mesa_subscribers"] = {
            key: [handler for ref in refs.values() if (handler := ref()) is not None]
            for key, refs in instance_state.get("_mesa_subscribers", {}).items()
        }
        instance_state["_unsent"] = {}
        return instance_state if slot_state is None else (instance_state, slot_state)

    def __setstate__(self, state) -> None:
        """Restore the state and re-create the weak references to the subscribers."""
        instance_state, slot_state = (
            state if isinstance(state, tuple) else (state, None)
        )
        # The handlers in the state keep the subscribers alive while this runs.
        instance_state["_mesa_subscribers"] = defaultdict(
            dict,
            {
                key: {
                    _handler_key(handler): create_callable_reference(
                        handler, error_message=_DEAD_HANDLER_MESSAGE
                    )
                    for handler in handlers
                }
                for key, handlers in instance_state.get("_mesa_subscribers", {}).items()
            },
        )
        self.__dict__.update(instance_state)
        for name, value in (slot_state or {}).items():
            setattr(self, name, value)

    def _has_subscribers(self, name: str, signal_type: str | SignalType) -> bool:
        """Check if there are any subscribers for a given observable and signal type."""
        key = (name, signal_type)

        if self._mesa_subscribers.get(key):
            return True
        # Hot path: the chain is only walked once observe_class was used on this
        # class or a base. An empty dict skips hashing the key, and a plain loop
        # is about twice as fast as any() with a generator here.
        if not self._observed_by_class:
            return False
        for subs in self._class_subscriber_chain:  # noqa: SIM110
            if subs and subs.get(key):
                return True
        return False

    def observe(
        self,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler: Callable,
    ):
        """Subscribe to the Observable <name> for signal_type.

        The handler is called with a Message for every matching signal. It is
        held by weak reference, so it must stay alive by other means (see
        HasEmitters). Subscribing the same handler again for a signal changes
        nothing, so it is still called once per signal.

        Args:
            observable_name: name of the Observable to subscribe to, an iterable
                of names, or ALL for every Observable of this object
            signal_type: the type of signal to subscribe to (a SignalType member
                or its string value), an iterable of these, or ALL
            handler: the callable to call with a Message

        Raises:
            ValueError: if the Observable <name> is not registered, if the
                Observable does not emit the given signal_type, or if ``handler``
                is a ``lambda`` or already dead at subscription.
            TypeError: if ``handler`` is not callable or cannot be weak-referenced.

        """
        if _marks_computed_dirty(handler):
            self._observed_by_computed = True
        handler_ref = create_callable_reference(
            handler, error_message=_DEAD_HANDLER_MESSAGE
        )
        handler = None
        self._register_observer(
            self._mesa_subscribers, observable_name, signal_type, handler_ref
        )

    @classmethod
    def _unregister_observer(
        cls,
        subs_dict: dict,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler: Callable,
    ):
        """Shared logic to validate and unregister an observer from a dictionary."""
        handler_key = _handler_key(handler)
        for key in cls._subscription_keys(observable_name, signal_type):
            handlers = subs_dict.get(key)
            if handlers is not None:
                handlers.pop(handler_key, None)
                if not handlers:
                    del subs_dict[key]

    def unobserve(
        self,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler: Callable,
    ):
        """Unsubscribe to the Observable <name> for signal_type.

        Args:
            observable_name: name of the Observable to unsubscribe from
            signal_type: the type of signal on the Observable to unsubscribe to
            handler: the handler that is unsubscribing

        Raises:
            ValueError: if the Observable <name> is not registered, or if it does
                not emit the given signal_type. A handler that isn't subscribed is
                not an error.

        """
        self._unregister_observer(
            self._mesa_subscribers, observable_name, signal_type, handler
        )

    @classmethod
    def unobserve_class(
        cls,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler: Callable,
    ):
        """Unsubscribe at the class level to the Observable <name> for signal_type.

        Args:
            observable_name: name of the Observable to unsubscribe from
            signal_type: the type of signal on the Observable to unsubscribe to
            handler: the handler that is unsubscribing
        """
        cls._unregister_observer(
            cls._class_subscribers, observable_name, signal_type, handler
        )

    @classmethod
    def _clear_all_subscriptions(cls, subs_dict: dict, name: ObservableName):
        """Shared logic to clear all subscriptions for an observable."""
        if name is ALL:
            subs_dict.clear()
        elif isinstance(name, str):
            keys_to_remove = [k for k in subs_dict if k[0] == name]
            for k in keys_to_remove:
                del subs_dict[k]
        else:
            for n in name:
                keys_to_remove = [k for k in subs_dict if k[0] == n]
                for k in keys_to_remove:
                    del subs_dict[k]

    def clear_all_subscriptions(self, name: ObservableName):
        """Clears all instance-level subscriptions for the observable <name>.

        if name is ALL, all subscriptions are removed

        Args:
            name: name of the Observable to unsubscribe for all signal types

        """
        self._clear_all_subscriptions(self._mesa_subscribers, name)

    @classmethod
    def clear_all_class_subscriptions(cls, name: ObservableName):
        """Clears all class-level subscriptions for the observable <name>.

        if name is ALL, all subscriptions are removed

        Args:
            name: name of the Observable to unsubscribe for all signal types
        """
        cls._clear_all_subscriptions(cls._class_subscribers, name)

    def notify(
        self,
        observable_name: str,
        signal_type: str | SignalType,
        /,
        **kwargs,
    ):
        """Emit a signal.

        Args:
            observable_name: the public name of the observable emitting the signal
            signal_type: the type of signal to emit
            kwargs: additional keyword arguments to include in the signal, under any name

        Raises:
            ValueError: if the class doesn't declare this signal

        """
        if signal_type not in self.observables.get(observable_name, ()):
            raise ValueError(
                f"{type(self).__name__} doesn't declare the signal {signal_type!r} "
                f"for {observable_name!r}. Add it to emitted_signals to send it."
            )

        if self._suppress:
            return

        if self._batch_context is not None:
            signal = Message(
                name=observable_name,
                owner=self,
                signal_type=signal_type,
                additional_kwargs=kwargs,
            )
            self._batch_context.capture(signal)
            # Marking a computed property dirty only clears its cached value, so
            # it is not delayed: the batch combines the signals to subscribers.
            if self._observed_by_computed and (
                queued := self._queue_marked(
                    self._mark_computed_dirty(observable_name, signal_type)
                )
            ):
                self._send_marked(queued)
            return

        # because we are using a list of subscribers
        # we should update this list to subscribers that are still alive
        if not self._unsent and not self._has_subscribers(observable_name, signal_type):
            return

        signal = Message(
            name=observable_name,
            owner=self,
            signal_type=signal_type,
            additional_kwargs=kwargs,
        )

        self._mesa_notify(signal)

    def _send_batched(self, name: str) -> None:
        """Send unsent signals for this name before anything newer."""
        while signals := self._unsent.get(name):
            signal = signals.pop(0)
            if not signals:
                del self._unsent[name]
            if self._has_subscribers(name, signal.signal_type):
                self._mesa_notify(signal, skip_computed=True)

    def _mark_computed_dirty(
        self, observable: str, signal_type: str | SignalType
    ) -> list[tuple[ComputedState, Any]]:
        """Mark the computed properties that depend on a signal as dirty.

        Returns:
            The states that were not dirty yet, each with its old value.
        """
        marked = []
        for ref in self._mesa_subscribers.get((observable, signal_type), {}).values():
            if _marks_computed_dirty(handler := ref()):
                marked.extend(handler())
        return marked

    @staticmethod
    def _queue_marked(
        marked: list[tuple[ComputedState, Any]],
    ) -> list[tuple[HasEmitters, str, Message]]:
        """Queue CHANGED signals for marked computed properties before handlers run."""
        queued: list[tuple[HasEmitters, str, Message]] = []
        for state, old in marked:
            owner = state.owner
            # A handler that ran just before may have removed the owner
            if owner is None or owner._suppress:
                continue
            batch = owner._batch_context
            if batch is None and not owner._has_subscribers(
                state.name, ObservableSignals.CHANGED
            ):
                continue
            signal = Message(
                name=state.name,
                owner=owner,
                signal_type=ObservableSignals.CHANGED,
                additional_kwargs={"old": old},
            )
            if batch is not None:
                batch.capture(signal)
            else:
                owner._unsent.setdefault(state.name, []).append(signal)
                queued.append((owner, state.name, signal))
        return queued

    @staticmethod
    def _discard_queued(queued: list[tuple[HasEmitters, str, Message]]) -> None:
        """Remove any still-pending signals queued by an aborted notification."""
        for owner, name, signal in queued:
            if pending := owner._unsent.get(name):
                remaining = [msg for msg in pending if msg is not signal]
                if remaining:
                    owner._unsent[name] = remaining
                else:
                    del owner._unsent[name]

    @staticmethod
    def _send_marked(queued: list[tuple[HasEmitters, str, Message]]) -> None:
        """Send queued CHANGED signals for computed properties."""
        try:
            for owner, name, _ in queued:
                owner._send_batched(name)
        except BaseException:
            HasEmitters._discard_queued(queued)
            raise

    def _mesa_notify(self, signal: Message, *, skip_computed: bool = False):
        """Send out the signal.

        Args:
        signal: the signal
        skip_computed: don't mark the computed properties that depend on it as
            dirty, because that was done already

        Notes:
        signal must contain name and type attributes because this is how observers are stored.

        """
        queued = None
        if (
            not skip_computed
            and self._observed_by_computed
            # Before any observer runs, so that none of them reads an outdated value
            and (marked := self._mark_computed_dirty(signal.name, signal.signal_type))
        ):
            queued = self._queue_marked(marked)

        try:
            if not skip_computed and self._unsent:
                self._send_batched(signal.name)

            # we put this into a helper method, so we can emit signals with other fields
            # than the default ones in notify.
            if _EVALUATIONS:
                # Observers run while a computation is being evaluated. Their reads
                # are not the computation's, but their writes are still checked.
                computed, reads, _ = _EVALUATIONS[-1]
                _EVALUATIONS.append((computed, reads, False))
                try:
                    self._call_observers(signal)
                finally:
                    _EVALUATIONS.pop()
            else:
                self._call_observers(signal)

            if queued:
                for owner, name, _ in queued:
                    owner._send_batched(name)
        except BaseException:
            if queued:
                self._discard_queued(queued)
            raise

    def _call_observers(self, signal: Message):
        """Call the observers of a signal, except computed properties.

        Args:
            signal: the signal
        """
        observable = signal.name
        signal_type = signal.signal_type
        key = (observable, signal_type)

        # Snapshot both levels before dispatch: changes made by any handler
        # take effect from the next signal.
        subscriptions = [
            (
                self._mesa_subscribers,
                tuple(self._mesa_subscribers.get(key, {}).values()),
            )
        ]
        # As in _has_subscribers, the class level is only looked at once
        # observe_class was used, and a loop is faster than a generator here.
        if self._observed_by_class:
            for subs in self._class_subscriber_chain:
                if subs and (observers := subs.get(key)):
                    subscriptions.append((subs, tuple(observers.values())))
        for subs_dict, observers in subscriptions:
            if not observers:
                continue

            has_dead = False
            for observer in observers:
                if (active_observer := observer()) is not None:
                    if self._observed_by_computed and _marks_computed_dirty(
                        active_observer
                    ):
                        continue
                    active_observer(signal)
                else:
                    has_dead = True

            # Prune the current list, not the copy, to keep those changes
            if has_dead:
                if alive := {
                    handler_key: ref
                    for handler_key, ref in subs_dict.get(key, {}).items()
                    if ref() is not None
                }:
                    subs_dict[key] = alive
                else:
                    subs_dict.pop(key, None)

    def batch(self):
        """Return a context manager that batches signals.

        Signals emitted during the batch are buffered and aggregated on exit.
        Nested batches merge into the outer batch; only the outermost dispatches.

        Note:
            Computed properties are marked dirty as soon as a value they depend
            on changes, so reading one during the batch gives its current value.

        """
        from .batching import _BatchContext  # noqa: PLC0415

        return _BatchContext(self)

    def suppress(self):
        """Return a context manager that suppresses all signals.

        No signals are emitted, buffered, or dispatched during suppression.

        Note:
            Computed properties may become permanently stale because their
            triggering signals are dropped entirely.

        """
        from .batching import _SuppressContext  # noqa: PLC0415

        return _SuppressContext(self)

    @classmethod
    def _process_name(cls, name: ObservableName) -> Iterable[str]:
        """Convert name to an iterable of observable names."""
        if name is ALL:
            return cls.observables.keys()
        elif isinstance(name, str):
            return [name]
        else:
            return name

    @classmethod
    def _process_signal_type(
        cls, signal_type: SignalSpec
    ) -> Iterable[SignalType] | None:
        """Convert signal_type to an iterable of signal types."""
        if signal_type is ALL:
            return None  # None is used to indicate all signal types
        if isinstance(signal_type, (str, SignalType)):
            return [signal_type]
        else:
            return tuple(signal_type)

    @classmethod
    def _subscription_keys(
        cls, observable_name: ObservableName, signal_type: SignalSpec
    ) -> list[tuple[str, SignalType]]:
        """Return the (name, signal type) pairs to subscribe to or unsubscribe from.

        Raises:
            ValueError: if a name is not registered or doesn't emit a signal type
        """
        names = cls._process_name(observable_name)
        target_signals = cls._process_signal_type(signal_type)

        keys = []
        for name in names:
            if name not in cls.observables:
                raise ValueError(
                    f"{cls.__name__} has no Observable or emitter {name!r}"
                )

            current_signals = (
                target_signals if target_signals is not None else cls.observables[name]
            )
            if observable_name is ALL:
                # ALL also covers emitters, which send their own signal types
                current_signals = [
                    st for st in current_signals if st in cls.observables[name]
                ]

            for st in current_signals:
                if st not in cls.observables[name]:
                    raise ValueError(f"Signal {st} not supported by {name}")
            keys.extend((name, st) for st in current_signals)

        if observable_name is ALL and names and not keys:
            raise ValueError(f"Signal {signal_type} not supported by any Observable")
        return keys

    @classmethod
    def observe_class(
        cls,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler: Callable,
    ):
        """Subscribe at the class level to the Observable <name> for signal_type.

        All instances of this class and of its subclasses will trigger the
        handler when they emit this signal. Class-level handlers run after the
        ones subscribed on the instance itself, first those on the instance's
        own class and then those on its bases, in method resolution order. A
        handler subscribed on both a base and a subclass runs twice for
        instances of the subclass.
        The handler is held by weak reference, so it must stay alive by other
        means (see HasEmitters).

        Args:
            observable_name: name of the Observable to subscribe to, an iterable
                of names, or ALL for every Observable of this class
            signal_type: the type of signal to subscribe to (a SignalType member
                or its string value), an iterable of these, or ALL
            handler: the callable to call with a Message

        Raises:
            ValueError: if the Observable <name> is not registered, if the
                Observable does not emit the given signal_type, or if ``handler``
                is a ``lambda`` or already dead at subscription.
            TypeError: if ``handler`` is not callable or cannot be weak-referenced.
        """
        handler_ref = create_callable_reference(
            handler, error_message=_DEAD_HANDLER_MESSAGE
        )
        handler = None
        cls._register_observer(
            cls._class_subscribers, observable_name, signal_type, handler_ref
        )
        cls._observed_by_class = True

    @classmethod
    def _register_observer(
        cls,
        subs_dict: dict,
        observable_name: ObservableName,
        signal_type: SignalSpec,
        handler_ref: weakref.ref,
    ):
        """Shared logic to validate and register an observer reference to a dictionary."""
        if handler_ref() is None:
            raise ValueError(_DEAD_HANDLER_MESSAGE)
        # All keys are checked first, so an error leaves no subscriptions
        keys = cls._subscription_keys(observable_name, signal_type)
        # Subscribing a handler again keeps one subscription, so it is called once.
        # An entry whose handler is gone is replaced, as its key may be reused. It
        # is deleted first, because a dict keeps a reassigned key in its old place,
        # and handlers are called in the order they subscribed.
        handler_key = _handler_key(handler_ref())
        for key in keys:
            handlers = subs_dict[key]
            existing = handlers.get(handler_key)
            if existing is not None and existing() is None:
                del handlers[handler_key]
                existing = None
            if existing is None:
                handlers[handler_key] = handler_ref

    def peek(self, name: str, default: Any = None) -> Any:
        """Retrieve an attribute without registering it in the dependency graph."""
        _EVALUATIONS.append((None, set(), False))
        try:
            return getattr(self, name, default)
        finally:
            _EVALUATIONS.pop()


def descriptor_generator(
    cls,
) -> Generator[tuple[str, frozenset[SignalType]]]:
    """Yield the name and signal types of each observable and emitter of cls.

    Observables are Observable descriptors, observable collections, and computed
    properties. Emitters are declared in ``emitted_signals`` or through ``emit``.
    Signal types are yielded as a frozenset, which is quicker to search than
    an enum.

    Raises:
        TypeError: if a value in ``emitted_signals`` is not an enum or a set of
            signal types, if members of different enums have the same value
            under one emitter name, or if an emitter name is also the name of
            an observable
    """
    # A list rather than a set, so members with the same value are all kept
    # until _check_shared_values has looked at them
    emitters = defaultdict(list)
    observables = {}
    seen = set()

    for base in cls.__mro__:
        base_dict = vars(base)

        # Signals sent with notify() rather than through @emit
        for observable_name, signals in base_dict.get("emitted_signals", {}).items():
            emitters[observable_name].extend(
                _declared_signals(base, observable_name, signals)
            )

        for name, entry in base_dict.items():
            # Not shadowed, since an override can still emit through super()
            if hasattr(entry, "_mesa_signal_emitter"):
                observable_name, signal = entry._mesa_signal_emitter
                emitters[observable_name].append(signal)

            if name in seen:
                continue

            seen.add(name)

            if isinstance(entry, ComputedProperty):
                observables[name] = frozenset(entry.signal_types)
            elif isinstance(entry, BaseObservable):
                observables[entry.public_name] = frozenset(entry.signal_types)

    if clashes := sorted(emitters.keys() & observables.keys()):
        raise TypeError(
            f"{', '.join(map(repr, clashes))} of {cls.__name__} can't be both an "
            "observable and an emitter name in emitted_signals or emit"
        )

    for name, signals in emitters.items():
        _check_shared_values(cls, name, signals)

    yield from observables.items()
    for name, signals in emitters.items():
        yield name, frozenset(signals)


def _check_shared_values(cls: type, observable_name: str, signals: list) -> None:
    """Check that no two enums declare a signal with the same value under one name.

    Signals are compared by value, so such members would silently become one
    signal. The same member declared twice, or a string next to the member
    with that value, is still a single signal.

    Raises:
        TypeError: if members of different enums have the same value
    """
    by_value = {}
    for signal in signals:
        if not isinstance(signal, enum.Enum):
            continue
        known = by_value.setdefault(signal.value, signal)
        if type(known) is not type(signal):
            raise TypeError(
                f"{type(known).__name__}.{known.name} and "
                f"{type(signal).__name__}.{signal.name} of {cls.__name__} have "
                f"the same value {signal.value!r} under '{observable_name}'"
            )


def _declared_signals(base: type, observable_name: str, signals) -> Iterable[str]:
    """Return the signal types declared for one emitter name in emitted_signals.

    Raises:
        TypeError: if signals is not an enum or a set of signal types
    """
    if isinstance(signals, type) and issubclass(signals, enum.Enum):
        members = list(signals)
    elif isinstance(signals, Set):
        members = signals
    else:
        # A dict, list, or single signal would otherwise be taken apart silently
        members = None

    if members is None or not all(isinstance(s, str) for s in members):
        raise TypeError(
            f"emitted_signals of {base.__name__} must map '{observable_name}' "
            "to a SignalType enum or a set of signal types, which are strings, "
            f"such as {{ModelSignals.TIME_ADVANCING}}, not {signals!r}"
        )
    return members


def emit(observable_name, signal_type, when: Literal["before", "after"] = "after"):
    """Decorator to emit a signal before or after the call to method.

    Args:
        observable_name: the name of the observable that emits the signal
        signal_type: the type of signal to emit
        when: whether to emit the signal before or after the function call.

    This only works on HasEmitters subclasses.

    """

    def inner(method):
        """Wrap func."""
        if when == "before":

            @functools.wraps(method)
            def wrapper(self, *args, **kwargs):
                self.notify(observable_name, signal_type, args=args, **kwargs)
                return method(self, *args, **kwargs)
        else:

            @functools.wraps(method)
            def wrapper(self, *args, **kwargs):
                ret = method(self, *args, **kwargs)
                self.notify(observable_name, signal_type, args=args, **kwargs)
                return ret

        wrapper._mesa_signal_emitter = observable_name, signal_type

        return wrapper

    return inner
