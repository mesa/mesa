"""Experimental features package for Mesa.

This package contains modules that are under active development and testing. These
features are provided to allow early access and feedback from the Mesa community, but
their APIs may change between releases without following semantic versioning.

Current experimental modules:
    mesa_signals: Reactive programming capabilities for tracking state changes
    threaded_viz: Solara page for a model that runs on its own thread. Needs the
        ``viz`` extra, so it has to be imported explicitly

Notes:
    - Features in this package may be changed or removed without notice
    - APIs are not guaranteed to be stable between releases
    - Features graduate from experimental status once their APIs are stabilized
"""

from mesa.experimental import (
    actions,
    continuous_space,
    locations,
    mesa_signals,
    meta_agents,
)

__all__ = ["actions", "continuous_space", "locations", "mesa_signals", "meta_agents"]
