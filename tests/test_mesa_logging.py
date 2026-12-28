"""Unit tests for mesa_logging."""

import logging

import pytest

from mesa import Agent, Model, mesa_logging
from mesa.mesa_logging import method_logger


def _reset_logging():
    mesa_logging._logger = None
    mesa_logging._rootlogger = None
    mesa_logger = logging.getLogger(mesa_logging.LOGGER_NAME)
    mesa_logger.handlers = []
    mesa_logger.setLevel(logging.DEBUG)
    mesa_logger.propagate = True


@pytest.fixture(autouse=True)
def reset_logging():
    """Reset all logging state before and after each test.

    Before, because importing an example app calls log_to_stderr().
    """
    _reset_logging()
    yield
    _reset_logging()


def test_get_logger():
    """Test get_logger."""
    mesa_logging._rootlogger = None
    logger = mesa_logging.get_rootlogger()
    assert logger == logging.getLogger(mesa_logging.LOGGER_NAME)
    # Handlers attached by others (pytest's capture handlers, a log panel) are kept,
    # so check Mesa's own: exactly one NullHandler and no stderr handler.
    assert _own_handlers(logger) == [logging.NullHandler]

    logger = mesa_logging.get_rootlogger()
    assert logger == logging.getLogger(mesa_logging.LOGGER_NAME)
    assert _own_handlers(logger) == [logging.NullHandler]


def _own_handlers(logger):
    """Types of the handlers Mesa itself adds to the MESA logger."""
    return [
        type(h)
        for h in logger.handlers
        if isinstance(h, logging.NullHandler) or mesa_logging._is_stderr_handler(h)
    ]


def test_log_to_stderr():
    """Test log_to_stderr."""
    mesa_logging._rootlogger = None
    logger = mesa_logging.log_to_stderr(mesa_logging.DEBUG)
    assert len(logger.handlers) == 2
    assert logger.level == mesa_logging.DEBUG

    mesa_logging._rootlogger = None
    logger = mesa_logging.log_to_stderr()
    assert len(logger.handlers) == 2
    assert logger.level == mesa_logging.DEFAULT_LEVEL

    logger = mesa_logging.log_to_stderr()
    assert len(logger.handlers) == 2
    assert logger.level == mesa_logging.DEFAULT_LEVEL


def test_log_to_stderr_notset_level():
    """Ensure NOTSET is preserved as an explicit handler level."""
    mesa_logging._rootlogger = None
    logger = mesa_logging.log_to_stderr(logging.NOTSET)

    stream_handler = next(
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.StreamHandler)
    )
    assert stream_handler.level == logging.NOTSET


def test_log_to_stderr_propagation():
    """Test log_to_stderr with propagate parameter."""
    mesa_logging._rootlogger = None
    logger = mesa_logging.log_to_stderr(propagate=True)
    assert logger.propagate is True

    mesa_logging._rootlogger = None
    logger = mesa_logging.log_to_stderr(propagate=False)
    assert logger.propagate is False


def test_caplog_capture_after_teardown(caplog):
    """Verify that logger propagation allows caplog to capture records."""
    logger = mesa_logging.get_module_logger("test_propagation")
    logger.setLevel(logging.INFO)
    logger.info("testing caplog propagation")
    assert "testing caplog propagation" in caplog.text


def test_method_logger_logs_qualname(caplog):
    """Test that method_logger logs the class and method qualname rather than outer frame."""

    class SampleAgent:
        @method_logger("mesa")
        def step(self, value, flag=False):
            return value

    agent = SampleAgent()
    with caplog.at_level(logging.DEBUG, logger="MESA.mesa"):
        result = agent.step(42, flag=True)

    assert result == 42
    assert any(
        "calling test_method_logger_logs_qualname.<locals>.SampleAgent.step with (42,) and {'flag': True}"
        in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("level", [logging.INFO, "INFO"])
def test_log_to_stderr_does_not_make_debug_records_it_will_not_show(level):
    """log_to_stderr(INFO) leaves DEBUG off, so DEBUG records are never built."""
    mesa_logging._rootlogger = None
    mesa_logging.log_to_stderr(level)
    events_logger = logging.getLogger(f"{mesa_logging.LOGGER_NAME}.mesa.time.events")
    assert events_logger.isEnabledFor(logging.INFO)
    assert not events_logger.isEnabledFor(logging.DEBUG)


def test_log_to_stderr_leaves_debug_on_for_a_debug_handler_attached_earlier():
    """A DEBUG handler attached before log_to_stderr(INFO) still gets DEBUG records."""
    mesa_logging._rootlogger = None
    logger = logging.getLogger(mesa_logging.LOGGER_NAME)
    earlier = logging.StreamHandler()
    earlier.setLevel(logging.DEBUG)
    logger.addHandler(earlier)
    mesa_logging.log_to_stderr(logging.INFO)
    events_logger = logging.getLogger(f"{mesa_logging.LOGGER_NAME}.mesa.time.events")
    assert events_logger.isEnabledFor(logging.DEBUG)


def test_log_to_stderr_called_again_applies_the_new_level():
    """A second call changes the first handler's level, and DEBUG comes back on."""
    mesa_logging._rootlogger = None
    logger = logging.getLogger(mesa_logging.LOGGER_NAME)
    mesa_logging.log_to_stderr(logging.INFO)
    mesa_logging.log_to_stderr(logging.DEBUG)
    stderr = [h for h in logger.handlers if mesa_logging._is_stderr_handler(h)]
    assert [h.level for h in stderr] == [logging.DEBUG]
    events_logger = logging.getLogger(f"{mesa_logging.LOGGER_NAME}.mesa.time.events")
    assert events_logger.isEnabledFor(logging.DEBUG)


def test_log_to_stderr_with_propagate_leaves_debug_on():
    """With propagate, handlers further up may want DEBUG, so it stays on."""
    mesa_logging._rootlogger = None
    mesa_logging.log_to_stderr(logging.INFO, propagate=True)
    events_logger = logging.getLogger(f"{mesa_logging.LOGGER_NAME}.mesa.time.events")
    assert events_logger.isEnabledFor(logging.DEBUG)


def test_agent_registration_is_logged_with_the_model_time(caplog):
    """Adding and removing an agent both log the time it happened."""
    model = Model(rng=1)
    model.run_until(3)
    with caplog.at_level(logging.DEBUG, logger=mesa_logging.LOGGER_NAME):
        agent = Agent(model)
        agent.remove()
    records = [r for r in caplog.records if "registered" in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        f"t=3.0 registered Agent with agent_id {agent.unique_id}",
        f"t=3.0 deregistered agent with agent_id {agent.unique_id}",
    ]
    assert [r.model_time for r in records] == [3.0, 3.0]


def test_log_to_stderr_keeps_handlers_attached_earlier():
    """A handler attached to the MESA logger before log_to_stderr stays attached."""
    mesa_logging._rootlogger = None
    logger = logging.getLogger(mesa_logging.LOGGER_NAME)
    earlier = logging.StreamHandler()  # e.g. a log panel, not one of Mesa's
    logger.addHandler(earlier)
    mesa_logging.log_to_stderr(logging.INFO)
    assert earlier in logger.handlers
