"""A command console interface for interactive Python code execution in the browser.

This module provides a set of classes and functions to create an interactive Python console
that can be embedded in a web browser. It supports command history, multi-line code blocks,
and special commands for console management.

Notes:
    - The console supports multi-line code blocks with proper indentation
    - Output is captured and displayed with appropriate formatting
    - Error messages are displayed in red with distinct styling
    - The console maintains a history of commands and their outputs
"""

import atexit
import contextlib
import html
import io
import sys
import unittest.mock
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import solara
from IPython.core import page as ipython_page
from IPython.core.interactiveshell import InteractiveShell
from solara.components.input import use_change
from traitlets.config import Config

from mesa.visualization.utils import force_update


@dataclass
class ConsoleEntry:
    """A class to store command console entries.

    Attributes:
        command (str): The command entered
        output (str): The output of the command
        is_error (bool): Whether the entry represents an error
        is_continuation (bool): Whether the entry is a continuation of previous command
    """

    command: str
    output: str = ""
    is_error: bool = False
    is_continuation: bool = False

    def __repr__(self):
        """Return a string representation of the ConsoleEntry."""
        return f"ConsoleEntry({self.command}, {self.output}, {self.is_error}, {self.is_continuation})"


class _ConsoleExitError(SystemExit):
    """Exception raised when exit() or quit() is called inside the browser console."""


def _reject_console_exit(code=None):
    """Raise _ConsoleExitError instead of terminating the Solara server process."""
    raise _ConsoleExitError(code)


class _MesaInteractiveShell(InteractiveShell):
    """Per-console IPython shell isolated from the global singleton."""

    def __init__(self, user_ns: dict):
        config = Config()
        config.HistoryManager.enabled = False
        config.HistoryManager.hist_file = ":memory:"
        config.InteractiveShell.colors = "nocolor"
        config.InteractiveShell.banner1 = ""
        config.InteractiveShell.banner2 = ""
        super().__init__(config=config, user_ns=user_ns)
        self._closed = False
        self.user_ns["exit"] = _reject_console_exit
        self.user_ns["quit"] = _reject_console_exit
        self.builtin_trap.auto_builtins["exit"] = _reject_console_exit
        self.builtin_trap.auto_builtins["quit"] = _reject_console_exit

    @property
    def locals(self) -> dict:
        """Expose the user namespace under ``locals`` for compatibility."""
        return self.user_ns

    def init_displayhook(self):
        """Show results without the Out[0] in front of them."""
        super().init_displayhook()
        self.displayhook.write_output_prompt = lambda: None
        self.displayhook.prompt_end_newline = True

    def showtraceback(
        self,
        exc_tuple=None,
        filename=None,
        tb_offset=None,
        exception_only=False,
        running_compiled_code=False,
    ):
        """Show a concise message for exit()/quit() instead of IPython's internal path."""
        etype = exc_tuple[0] if exc_tuple is not None else sys.exc_info()[0]
        if etype is _ConsoleExitError:
            sys.stderr.write(
                "SystemExit: exit() and quit() are disabled in the browser console.\n"
            )
            return
        super().showtraceback(
            exc_tuple=exc_tuple,
            filename=filename,
            tb_offset=tb_offset,
            exception_only=exception_only,
            running_compiled_code=running_compiled_code,
        )

    def init_sys_modules(self):
        """Leave ``__main__`` alone, so the user's own classes can still be pickled."""

    def close(self, *, clear_ns: bool = True) -> None:
        """Let the shell be collected."""
        if self._closed:
            return
        self._closed = True
        # Not called here, because it empties the namespace
        atexit.unregister(self.atexit_operations)
        magics = self.magics_manager.registry.get("ScriptMagics")
        if magics is not None:
            atexit.unregister(magics.kill_bg_processes)
        if clear_ns:
            self.user_ns.clear()

    def run_snippet(self, code: str) -> tuple[str, bool]:
        """Execute a complete snippet and return ``(combined_output, is_error)``."""
        old_stdin = sys.stdin
        sys.stdin = io.StringIO("")
        output_buffer = io.StringIO()
        try:
            with (
                contextlib.redirect_stdout(output_buffer),
                contextlib.redirect_stderr(output_buffer),
                unittest.mock.patch.object(
                    ipython_page,
                    "page",
                    lambda data, *args, **kwargs: print(
                        data.get("text/plain", "") if isinstance(data, dict) else data
                    ),
                ),
            ):
                result = self.run_cell(code)
        finally:
            sys.stdin = old_stdin

        if isinstance(result.error_in_exec, _ConsoleExitError):
            return (
                "SystemExit: exit() and quit() are disabled in the browser console.\n",
                True,
            )

        is_error = (
            result.error_before_exec is not None or result.error_in_exec is not None
        )
        return output_buffer.getvalue(), is_error


def _finalize_console_manager(
    shell_ref: weakref.ReferenceType[_MesaInteractiveShell], locals_dict: dict
) -> None:
    """Release shell hooks and user namespace references when ConsoleManager is collected."""
    shell = shell_ref()
    if shell is not None:
        shell.close(clear_ns=True)
    locals_dict.clear()


class ConsoleManager:
    """A console manager for executing Python code interactively.

    This class provides functionality to execute Python code in an interactive console environment,
    maintain command history, and handle multi-line code blocks.

    Attributes:
        locals_dict (dict): Dictionary containing local variables available to the console
        console (_MesaInteractiveShell): Per-instance IPython shell
        buffer (list): Buffer for storing multi-line code blocks
        history (list[ConsoleEntry]): List of console entries containing commands and their outputs

    Special Commands:
        1. `history` : Shows the command history
        2. `cls` : Clears the console screen
        3. `tips` : Shows available console commands and usage tips

    Example:
        >>> console = ConsoleManager(model=my_model)  # doctest: +SKIP
        >>> console.execute_code("print('hello world')", set_input_callback)  # doctest: +SKIP
    """

    def __init__(self, model=None, additional_imports=None):
        """Initialize the console manager with the provided model and imports."""
        # Create locals dictionary with model and imports
        locals_dict = {}
        if model is not None:
            locals_dict["model"] = model
        if additional_imports:
            locals_dict.update(additional_imports)

        self.locals_dict = locals_dict
        self.console = _MesaInteractiveShell(user_ns=locals_dict)
        self._finalizer = weakref.finalize(
            self,
            _finalize_console_manager,
            weakref.ref(self.console),
            self.locals_dict,
        )
        self.buffer: list[str] = []
        self.history: list[ConsoleEntry] = []
        self.history_index = -1
        self.current_input = ""

    def _check_complete(self, source: str) -> str:
        """Return IPython's completeness status ('complete', 'incomplete', 'invalid')."""
        status, _ = self.console.input_transformer_manager.check_complete(source)
        return status

    def _finish_buffered_block(self, full_code: str) -> None:
        """Execute ``full_code``, refresh the UI, and collapse buffered history entries."""
        output, is_error = self.console.run_snippet(full_code)
        force_update()

        for _ in range(len(self.buffer) - 1):
            self.history.pop()

        if self.history:
            self.history[-1].command = full_code
            self.history[-1].output = output
            self.history[-1].is_error = is_error
            self.history[-1].is_continuation = False
        self.buffer = []

    def execute_code(
        self, code_line: str, set_input_text: Callable[[str], None]
    ) -> None:
        """Execute the provided code line and update the console history."""
        self.history_index = -1
        self.current_input = ""
        # Custom Commands
        # A. History
        if not self.buffer and code_line == "history":
            # Get the current history except the custom commands
            cur_his = [
                f"Command: {entry.command}, \nOutput: {entry.output if entry.output else None}\n"
                for entry in self.history
                if entry.command not in ("[history]", "[tips]", "")
            ]
            self.history.append(
                ConsoleEntry(
                    command="[history]",
                    output="\n".join(cur_his) if cur_his else "No history",
                    is_error=False,
                    is_continuation=False,
                )
            )
            set_input_text("")
            return

        # B. Clear
        if not self.buffer and code_line == "cls":
            self.clear_console()
            set_input_text("")
            return

        # C. Tips
        if not self.buffer and code_line == "tips":
            self.history.append(
                ConsoleEntry(
                    command="[tips]",
                    output="Available Console Commands:\n1. Press Enter to execute a command\n2. Type 'cls' to clear the console screen (it doesn't delete past variables and functions)\n3. Type 'history' to view previous commands\n4. Press Enter on an empty line to complete a multiline block\n5. Use proper indentation for multiline blocks\n6. The console will show '..: ' for continuation lines",
                    is_error=False,
                    is_continuation=False,
                )
            )
            set_input_text("")
            return

        # Handle empty lines
        if not code_line.strip():
            if self.buffer:
                full_code = "\n".join(self.buffer)
                if self._check_complete(full_code + "\n" + code_line) == "incomplete":
                    self.buffer.append(code_line)
                    self.history.append(
                        ConsoleEntry(command=code_line, is_continuation=True)
                    )
                    set_input_text("")
                    return
                self._finish_buffered_block(full_code)
            else:
                self.history.append(ConsoleEntry(command=""))
            set_input_text("")
            return

        candidate = "\n".join([*self.buffer, code_line])
        if self._check_complete(candidate) == "incomplete":
            self.buffer.append(code_line)
            self.history.append(
                ConsoleEntry(
                    command=code_line,
                    output="",
                    is_error=False,
                    is_continuation=True,
                )
            )
            set_input_text("")
            return

        if not self.buffer:
            output, is_error = self.console.run_snippet(code_line)
            force_update()
            self.history.append(
                ConsoleEntry(
                    command=code_line,
                    output=output,
                    is_error=is_error,
                    is_continuation=False,
                )
            )
        else:
            full_code = "\n".join([*self.buffer, code_line])
            self._finish_buffered_block(full_code)

        set_input_text("")

    def set_model(self, model) -> None:
        """Make ``model`` in the console refer to the given model."""
        self.locals_dict["model"] = model

    def clear_console(self) -> None:
        """Clear the console history and reset the console state."""
        self.history.clear()
        self.buffer.clear()
        self.history_index = -1
        self.current_input = ""
        self.console.close(clear_ns=False)
        self.console = _MesaInteractiveShell(user_ns=self.locals_dict)
        self._finalizer.detach()
        self._finalizer = weakref.finalize(
            self,
            _finalize_console_manager,
            weakref.ref(self.console),
            self.locals_dict,
        )

    def get_entries(self) -> list[ConsoleEntry]:
        """Get the list of console entries."""
        return self.history

    def prev_command(
        self, current_text: str, set_input_text: Callable[[str], None]
    ) -> None:
        """Navigate to previous command in history."""
        if not self.history:
            return

        # Save the current input
        if self.history_index == -1:
            self.current_input = current_text

        # Move up in history
        if self.history_index == -1:
            self.history_index = len(self.history) - 1
        elif self.history_index > 0:
            self.history_index -= 1

        # Set text to the historical command
        if 0 <= self.history_index < len(self.history):
            set_input_text(self.history[self.history_index].command)

    def next_command(self, set_input_text: Callable[[str], None]) -> None:
        """Navigate to next command in history."""
        if self.history_index == -1:
            return  # Not in history navigation mode

        # Move down in history
        self.history_index += 1

        # If we've moved past the end of history, restore the saved input
        if self.history_index >= len(self.history):
            self.history_index = -1
            set_input_text(self.current_input)
        else:
            set_input_text(self.history[self.history_index].command)


def _escape_html(text: str) -> str:
    """Escape HTML special characters and preserve spaces and newlines."""
    return html.escape(text, quote=False).replace(" ", "&nbsp;").replace("\n", "<br>")


def format_command_html(entry):
    """Format the command part of a console entry as HTML."""
    prompt = "..: " if entry.is_continuation else ">>> "
    prompt_color = "#6c757d" if entry.is_continuation else "#2196F3"

    # Handle multi-line commands with proper formatting
    command_lines = entry.command.split("\n")
    formatted_lines = []

    for i, line in enumerate(command_lines):
        line_prompt = prompt if i == 0 else "..: "
        line_prompt_color = prompt_color if i == 0 else "#6c757d"
        stripped_line = line.removeprefix(">>> ").removeprefix("..: ")
        formatted_lines.append(
            f'<span style="color: {line_prompt_color};">{_escape_html(line_prompt)}</span>'
            f"<span>{_escape_html(stripped_line)}</span>"
        )

    command_html = "<br>".join(formatted_lines)

    return f"""
    <div style="margin: 0px 0 0 0;">
        <div style="background-color: rgba(128, 128, 128, 0.15); padding: 6px 8px; border-radius: 4px; font-family: 'Consolas', monospace; font-size: 0.9em;">
        {command_html}
        </div>
    """


def format_output_html(entry):
    """Format the output part of a console entry as HTML."""
    if not entry.output:
        return "</div>"

    escaped_output = _escape_html(entry.output)

    return f"""
    <div style="padding: 6px 8px; border-left: 3px solid {"#ff3860" if entry.is_error else "#2196F3"}; margin-top: 2px; font-family: 'Consolas', monospace; font-size: 0.9em; {"color: #ff3860;" if entry.is_error else ""}">
    {escaped_output}
    </div>
    </div>
    """


@solara.component
def ConsoleInput(on_submit, on_up, on_down):
    """A solara component for handling console input."""
    input_text, set_input_text = solara.use_state("")

    def handle_submit(*ignore_args):
        on_submit(input_text, set_input_text)

    def handle_up(*ignore_args):
        on_up(input_text, set_input_text)

    def handle_down(*ignore_args):
        on_down(set_input_text)

    input_elem = solara.v.TextField(
        v_model=input_text,
        on_v_model=set_input_text,
        flat=True,
        hide_details=True,
        dense=True,
        height="auto",
        background_color="transparent",
        style_="font-family: monospace; border: none; box-shadow: none; padding: 0; margin: 0; background-color: transparent; flex-grow: 1;",
        placeholder="",
        solo=False,
        filled=False,
        outlined=False,
        id="console-input",
        attributes={
            "spellcheck": "false",
            "autocomplete": "off",
        },
    )

    # Bind key events with the input element
    use_change(input_elem, handle_submit, update_events=["keypress.enter"])
    use_change(input_elem, handle_up, update_events=["keyup.38"])  # 38 -> Up arrow
    use_change(
        input_elem, handle_down, update_events=["keydown.40"]
    )  # 40 -> Down arrow

    return input_elem


@solara.component
def CommandConsole(model=None, additional_imports=None):
    """A solara component for executing Python code interactively in the browser."""
    # Initialize state for the console manager
    console_ref = solara.use_ref(None)
    if console_ref.current is None:
        console_ref.current = ConsoleManager(
            model=model, additional_imports=additional_imports
        )

    def follow_model():
        # SolaraViz passes a new model instance after Reset
        if model is not None:
            console_ref.current.set_model(model)

    solara.use_effect(follow_model, [model])

    # State to trigger re-renders
    refresh, set_refresh = solara.use_state(0)

    def handle_code_execution(code, set_input_text):
        console_ref.current.execute_code(code, set_input_text)
        set_refresh(refresh + 1)

    def handle_up(current_text, set_input_text):
        console_ref.current.prev_command(current_text, set_input_text)
        set_refresh(refresh + 1)

    def handle_down(set_input_text):
        console_ref.current.next_command(set_input_text)
        set_refresh(refresh + 1)

    with solara.Column(
        style={
            "height": "300px",
            "overflow-y": "auto",
            "gap": "0px",
            "box-shadow": "inset 0 0 10px rgba(0,0,0,0.1)",
            "border": "3px solid #e0e0e0",
            "border-radius": "6px",
            "padding": "8px",
        }
    ):
        console_entries = console_ref.current.get_entries()

        # Display history entries with auto-scrolling
        with solara.v.ScrollYTransition(group=True):
            for entry in console_entries:
                with solara.Div():
                    command_html = format_command_html(entry)
                    output_html = format_output_html(entry)
                    solara.Markdown(command_html + output_html)

        # Input row that adapts to content above it
        with solara.Row(
            style={"align-items": "center", "margin": "0", "width": "94.5%"}
        ):
            solara.Text(">>> ", style={"color": "#0066cc"})
            ConsoleInput(
                on_submit=handle_code_execution, on_up=handle_up, on_down=handle_down
            )

    solara.Markdown(
        "*Type 'tips' for usage instructions.*",
        style="font-size: 0.8em; color: #666;",
    )
