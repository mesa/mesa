"""Tests for the IPython-backed CommandConsole engine."""

import gc
import subprocess
import sys
import warnings
import weakref

import pytest

import mesa
from mesa.visualization.command_console import ConsoleManager


def test_console_multiline_block_with_blank_line():
    """Multi-line blocks containing internal blank lines execute cleanly."""
    console = ConsoleManager(model=mesa.Model(rng=42))
    block = "if True:\n    a = 10\n\n    b = a + 5"
    console.execute_code(block, lambda _: None)
    console.execute_code("", lambda _: None)

    entries = console.get_entries()
    assert len(entries) == 1
    assert not entries[0].is_continuation
    assert not entries[0].is_error
    assert console.locals_dict["b"] == 15


def test_console_warnings_are_not_errors():
    """Warnings emitted on stderr must not mark the console entry as an error."""
    console = ConsoleManager()
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        with pytest.warns(UserWarning, match="non-fatal warning"):
            console.execute_code(
                "import warnings; warnings.warn('non-fatal warning', UserWarning)",
                lambda _: None,
            )

    entry = console.get_entries()[-1]
    assert not entry.is_error


def test_console_ipython_introspection_and_magic(monkeypatch):
    """IPython object introspection (?) and line magics (%) work without hanging."""
    monkeypatch.setenv("TERM", "xterm-256color")
    console = ConsoleManager(model=mesa.Model(rng=42))
    console.execute_code("model?", lambda _: None)
    doc_entry = console.get_entries()[-1]
    assert "Model" in doc_entry.output
    assert not doc_entry.is_error

    console.execute_code("%timeit -n 1 -r 1 1 + 1", lambda _: None)
    magic_entry = console.get_entries()[-1]
    assert not magic_entry.is_error

    console.execute_code("5", lambda _: None)
    expr_entry = console.get_entries()[-1]
    assert not expr_entry.is_error
    assert expr_entry.output == "5\n"

    console.execute_code("'''a\nb'''", lambda _: None)
    multiline_entry = console.get_entries()[-1]
    assert not multiline_entry.is_error
    assert not multiline_entry.output.startswith("\n")

    console.execute_code("print('before'); exit()", lambda _: None)
    exit_entry = console.get_entries()[-1]
    assert exit_entry.is_error
    assert (
        exit_entry.output
        == "before\nSystemExit: exit() and quit() are disabled in the browser console.\n"
    )


def test_console_stdin_does_not_hang_on_input():
    """Calling input() receives an immediate EOF instead of hanging."""
    console = ConsoleManager()
    console.execute_code("input('prompt: ')", lambda _: None)

    entry = console.get_entries()[-1]
    assert entry.is_error
    assert "EOFError" in entry.output


def test_console_session_isolation_nocolor_and_no_disk_history():
    """Each ConsoleManager has an isolated shell, NoColor tracebacks, and disabled history."""
    c1 = ConsoleManager()
    c2 = ConsoleManager()

    assert c1.console is not c2.console
    assert c1.console.history_manager.enabled is False

    c1.execute_code("secret = 99", lambda _: None)
    c2.execute_code("secret", lambda _: None)

    err_entry = c2.get_entries()[-1]
    assert err_entry.is_error
    assert "NameError" in err_entry.output
    assert "\x1b[" not in err_entry.output


def test_console_preserves_stdout_stderr_chronological_order():
    """Interleaved stdout and stderr output appears in chronological order."""
    console = ConsoleManager()
    console.execute_code(
        "import sys; print('1 out'); print('2 err', file=sys.stderr); print('3 out')",
        lambda _: None,
    )

    entry = console.get_entries()[-1]
    assert not entry.is_error
    assert entry.output == "1 out\n2 err\n3 out\n"


def test_console_shells_and_model_freed_on_cls_and_gc():
    """IPython shells and bound models are reclaimed across cls resets and GC."""
    shell_refs = []
    model_refs = []

    for _ in range(5):
        model = mesa.Model(rng=42)
        cm = ConsoleManager(model=model)
        shell_refs.append(weakref.ref(cm.console))
        model_refs.append(weakref.ref(model))
        cm.execute_code("cls", lambda _: None)
        shell_refs.append(weakref.ref(cm.console))
        del model, cm

    gc.collect()

    assert sum(ref() is not None for ref in shell_refs) == 0
    assert sum(ref() is not None for ref in model_refs) == 0


def test_console_cls_preserves_model_and_variables():
    """Clearing the console with cls preserves model and user-defined variables."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)
    console.execute_code("x = 123", lambda _: None)
    console.execute_code("cls", lambda _: None)
    console.execute_code("print(model is not None, x)", lambda _: None)

    entry = console.get_entries()[-1]
    assert not entry.is_error
    assert entry.output == "True 123\n"


def test_console_does_not_replace_main_module():
    """Creating a ConsoleManager must leave sys.modules['__main__'] unchanged."""
    main_before = sys.modules["__main__"]
    console = ConsoleManager()
    assert sys.modules["__main__"] is main_before
    del console


def test_console_clean_process_exit():
    """A script that creates a ConsoleManager and exits prints no stderr traceback."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mesa.visualization.command_console import ConsoleManager; cm = ConsoleManager()",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""
