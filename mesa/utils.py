"""Helpers shared across Mesa's modules.

This module is for Mesa's internal use. It is not exposed through ``mesa`` and
is not part of the public API, so its contents can change without notice.

It contains:

- Number checks: accepting Python and numpy numbers alike for counts and
  fractions, and converting numpy scalars to plain Python values.
- A check that a time value is not NaN or infinite.
- Type aliases for seeds and random number generators.
- Weak references to objects and callbacks, as used by events and signals.

It only depends on the standard library and numpy, so any Mesa module can
import it without creating an import cycle.
"""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import partial
from types import MethodType
from typing import Any
from weakref import ReferenceType, ref

import numpy as np

__all__ = [
    "FLOAT_TYPES",
    "INT_TYPES",
    "NUMPY_NUMBER_TYPES",
    "RNGLike",
    "SeedLike",
    "WeakRef",
    "check_time",
    "convert_numpy_scalar",
    "create_callable_reference",
    "fraction_to_count",
    "get_owner",
    "normalize_count",
    "normalize_integer",
    "resolve_at_most",
]

# Seeds and random number generators accepted by models and scenarios
SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
RNGLike = np.random.Generator | np.random.BitGenerator

# numpy scalars (other than np.float64) are not subclasses of int / float
INT_TYPES = (int, np.integer)
FLOAT_TYPES = (float, np.floating)
# numpy scalars whose arithmetic differs from Python's: fixed-width numbers
# overflow, and numpy bools add as logical OR (True + True is True)
NUMPY_NUMBER_TYPES = (np.integer, np.floating, np.bool_)


def normalize_count(value: Any, name: str) -> int | float:
    """Check that value is a real number and return it as a plain Python int or float.

    Accepts Python and numpy integers and floats. Booleans (Python and numpy) are rejected.

    Args:
        value: the value to check
        name: the name of the argument, used in the error message

    Raises:
        TypeError: If value is not an integer or float, or is a boolean.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, INT_TYPES + FLOAT_TYPES
    ):
        raise TypeError(
            f"{name} must be an integer or float, got {type(value).__name__}."
        )
    return int(value) if isinstance(value, INT_TYPES) else float(value)


def normalize_integer(value: Any, name: str) -> int:
    """Check that value is an integer and return it as a plain Python int."""
    if isinstance(value, bool) or not isinstance(value, INT_TYPES):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def check_time(
    value: float | int, name: str = "time", *, allow_inf: bool = False
) -> None:
    """Raise ValueError if value is NaN, or infinite unless allow_inf is True."""
    if math.isnan(value) or (not allow_inf and math.isinf(value)):
        raise ValueError(f"{name} must be a finite number, got {value}")


def fraction_to_count(fraction: float, size: int) -> int:
    """Turn a fraction of ``size`` items into a whole number of items, rounding down.

    ``size * fraction`` can come out just below a whole number in floating point,
    for example ``100 * 0.29`` is ``28.999999999999996``. A result that close to a
    whole number counts as that number, so 0.29 of 100 is 29 and not 28. Any
    other result is rounded down, so the count never exceeds the fraction.

    Args:
        fraction: The fraction, in (0.0, 1.0].
        size: The number of items the fraction applies to.

    Returns:
        The number of items.
    """
    product = size * fraction
    nearest = round(product)
    # size * fraction is off by at most a few units in the last place
    if math.isclose(product, nearest, rel_tol=4 * sys.float_info.epsilon):
        return nearest
    return math.floor(product)


def resolve_at_most(at_most: Any, size: int, name: str = "at_most") -> int | float:
    """Turn an argument such as ``at_most`` into a maximum count.

    Args:
        at_most: a non-negative integer, a fraction in (0.0, 1.0], or infinity
        size: the number of items the fraction applies to
        name: the name of the argument, used in the error messages

    Returns:
        The maximum number of items to select; infinity if there is no limit.

    Raises:
        TypeError: If at_most is not an integer or float, or is a boolean.
        ValueError: If at_most is a negative integer, or a float not in the range (0.0, 1.0].
    """
    at_most = normalize_count(at_most, name)

    if isinstance(at_most, int):
        if at_most < 0:
            raise ValueError(f"Integer {name} must be non-negative, got {at_most}.")
        return at_most

    if at_most == float("inf"):
        return at_most

    if not (0.0 < at_most <= 1.0):  # also rejects NaN
        raise ValueError(
            f"Fractional {name} must be in the range (0.0, 1.0], got {at_most}."
        )
    return fraction_to_count(at_most, size)


def convert_numpy_scalar(value: Any) -> int | float | bool:
    """Return a numpy integer, float or bool as the matching plain Python value.

    np.integer and np.floating cover every width (e.g. int8..int64, uint*,
    float16/float32/float64), so narrower dtypes are not missed.

    Raises:
        TypeError: If value is not a numpy integer, float or bool.
    """
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"{type(value).__name__} is not a numpy scalar")


class WeakRef(ref):
    """A weak reference that refers to the copied object after deepcopy or pickle."""

    __slots__ = ()

    def __reduce__(self):
        """Copy or pickle the object itself."""
        return _restore_weak_ref, (self(),)


def _restore_weak_ref(obj: Any) -> Callable[[], Any]:
    return WeakRef(obj) if obj is not None else _dead_ref


def _dead_ref() -> None:
    """Stand in for a dead reference, which Python can't create."""


class _SerializableMethod:
    """Bind a callable immutably while pickling its function and owner directly."""

    __slots__ = ("__func__", "__self__", "__weakref__")

    def __init__(self, function: Callable, owner: Any):
        """Store the callable and its bound owner."""
        if not callable(function):
            raise TypeError("first argument must be callable")
        self.__func__ = function
        self.__self__ = owner

    def __setattr__(self, name, value):
        """Allow slots to be initialized once, preserving the binding's hash."""
        if hasattr(self, name):
            raise AttributeError("_SerializableMethod is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        raise AttributeError("_SerializableMethod is immutable")

    def __call__(self, /, *args, **kwargs):
        """Call the function with its bound owner."""
        return self.__func__(self.__self__, *args, **kwargs)

    def __eq__(self, other):
        if not isinstance(other, (MethodType, _SerializableMethod)):
            return NotImplemented
        return self.__self__ is other.__self__ and self.__func__ == other.__func__

    def __hash__(self):
        # Native methods remain hashable even when their owner is unhashable.
        return hash(MethodType(self.__func__, self.__self__))

    def __reduce__(self):
        return type(self), (self.__func__, self.__self__)

    def __deepcopy__(self, memo):
        """Copy the owner while preserving the underlying callable."""
        owner = deepcopy(self.__self__, memo)
        if id(self) not in memo:
            memo[id(self)] = type(self)(self.__func__, owner)
        return memo[id(self)]


class _MethodRef:
    """A weak reference to the object of a method, which makes the method again.

    ``weakref.WeakMethod`` also holds the function weakly, and marks itself as dead once
    the object or the function is gone. That takes seven objects per reference
    instead of two, which costs a lot of time when many events are scheduled.
    """

    __slots__ = ("_function", "_method_type", "_owner")

    def __init__(self, method: MethodType | _SerializableMethod) -> None:
        """Take the method apart into its function and its object."""
        self._function = method.__func__
        self._method_type = type(method)
        self._owner = ref(method.__self__)

    def __call__(self) -> MethodType | _SerializableMethod | None:
        """Return the method, or None if its object is gone."""
        if (owner := self._owner()) is None:
            return None
        return self._method_type(self._function, owner)


def create_callable_reference(
    function: Callable[..., None],
    error_message: str = "function must be alive at Event creation.",
) -> ReferenceType[Any] | _MethodRef:
    """Validate and create a weak-reference wrapper for a callback.

    Args:
        function: the callback to reference
        error_message: the message of the ValueError raised for a lambda

    Returns:
        A _MethodRef for a native bound method or _SerializableMethod binding,
        otherwise a weak reference.

    Raises:
        TypeError: if function is not callable or cannot be weak-referenced
        ValueError: if function is a lambda, which nothing else keeps alive
    """
    if not callable(function):
        raise TypeError("function must be a callable")

    if isinstance(function, types.FunctionType) and function.__name__ == "<lambda>":
        raise ValueError(error_message)

    if isinstance(function, (MethodType, _SerializableMethod)):
        function_ref = _MethodRef(function)
    else:
        try:
            function_ref = ref(function)
        except TypeError as exc:
            raise TypeError("function must be weak referenceable") from exc

    return function_ref


def get_owner(function: Callable[..., Any]) -> tuple[Callable[..., Any], Any]:
    """Unwrap partials and return the underlying callable and its ``__self__``.

    A callable counts as owned by an agent when that ``__self__`` has ``_removed``,
    so a method of the agent itself or a partial of one. A method of an object the
    agent holds (e.g. ``self.brain.decide``) is owned by that object, not the agent.
    """
    while type(function) is partial:
        function = function.func
    return function, getattr(function, "__self__", None)
