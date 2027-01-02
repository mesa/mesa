"""Tools to run many scenarios.

:class:`~mesa.scenarios.Scenario` itself is stable, and is in :mod:`mesa.scenarios`.
"""

import warnings

import mesa.scenarios
from mesa.scenarios.scenario import rescale_samples

from .disk_store import DiskStore
from .exceptions import (
    FailureInfo,
    FailureOrigin,
    ModelInstantiationException,
    ModelRunException,
    OutcomeExtractionException,
    ScenarioAbortedException,
    ScenarioDataMissingException,
    ScenarioFailedException,
    ScenarioNotFoundException,
    ScenarioNotReadyException,
    TooManyFailuresException,
)
from .runner import RunConfiguration, resume_scenarios, run_scenarios
from .store import InMemoryStore, RunId, RunRecord, Status, Store

__all__ = [
    "DiskStore",
    "FailureInfo",
    "FailureOrigin",
    "InMemoryStore",
    "ModelInstantiationException",
    "ModelRunException",
    "OutcomeExtractionException",
    "RunConfiguration",
    "RunId",
    "RunRecord",
    "ScenarioAbortedException",
    "ScenarioDataMissingException",
    "ScenarioFailedException",
    "ScenarioNotFoundException",
    "ScenarioNotReadyException",
    "Status",
    "Store",
    "TooManyFailuresException",
    "rescale_samples",
    "resume_scenarios",
    "run_scenarios",
]


def __getattr__(name):
    if name == "Scenario":
        warnings.warn(
            "Importing Scenario from mesa.experimental.scenarios is deprecated. "
            "Import it from mesa.scenarios instead.",
            FutureWarning,
            stacklevel=2,
        )
        return mesa.scenarios.Scenario
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
