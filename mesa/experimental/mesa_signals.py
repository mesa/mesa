"""Old location of :mod:`mesa.signals` and :mod:`mesa.experimental.signals`."""

import warnings

import mesa.signals
from mesa.experimental import signals


def __getattr__(name):
    for module in (mesa.signals, signals):
        if name in module.__all__:
            warnings.warn(
                f"Importing {name} from mesa.experimental.mesa_signals is deprecated. "
                f"Import it from {module.__name__} instead.",
                FutureWarning,
                stacklevel=2,
            )
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
