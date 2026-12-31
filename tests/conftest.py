"""Shared pytest fixtures for the Mesa test suite."""

import logging

import pytest

from mesa import mesa_logging


def _reset_mesa_logging() -> None:
    """Reset MESA root and module loggers so tests stay isolated."""
    mesa_logging._logger = None
    mesa_logging._rootlogger = None
    mesa_logger = logging.getLogger(mesa_logging.LOGGER_NAME)
    mesa_logger.handlers.clear()
    mesa_logger.setLevel(logging.DEBUG)
    mesa_logger.propagate = True
    for mod_logger in mesa_logging._module_loggers.values():
        mod_logger.setLevel(logging.NOTSET)


@pytest.fixture(autouse=True)
def reset_mesa_logging():
    """Reset MESA logging state around each test.

    Importing examples such as ``boltzmann_wealth_model.app`` calls
    ``log_to_stderr(INFO)``, which sets ``propagate = False`` and attaches a
    stderr handler on the ``MESA`` root logger. Resetting it around every test
    keeps ``caplog`` and later tests isolated without removing the logging
    example from the app.
    """
    _reset_mesa_logging()
    yield
    _reset_mesa_logging()
