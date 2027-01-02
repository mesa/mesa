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
from dataclasses import dataclass, field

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
        figures (dict[int, bytes]): A PNG of each figure this command changed,
            by figure number
        model_time (float | None): The model time before the command ran
        model_time_after (float | None): The model time after it ran
    """

    command: str
    output: str = ""
    is_error: bool = False
    is_continuation: bool = False
    figures: dict[int, bytes] = field(default_factory=dict)
    model_time: float | None = None
    model_time_after: float | None = None

    @property
    def model_time_label(self) -> str:
        """The model time of the command, or the range it moved through."""
        if self.model_time is None:
            return "no model"
        if self.model_time_after is None or self.model_time_after == self.model_time:
            return f"model time {self.model_time}"
        return f"model time {self.model_time} to {self.model_time_after}"

    def __repr__(self):
        """Return a string representation of the ConsoleEntry."""
        return f"ConsoleEntry({self.command}, {self.output}, {self.is_error}, {self.is_continuation})"


class _ConsoleExitError(Exception):
    """Raised by exit() and quit(), which can't end the server from the console."""

    def _render_traceback_(self):
        """Let IPython show only this message, without a traceback."""
        return ["SystemExit: exit() and quit() are disabled in the browser console."]


def _reject_console_exit(code=None):
    """Raise _ConsoleExitError instead of terminating the Solara server process."""
    raise _ConsoleExitError(code)


def _figure_png(figure) -> bytes:
    """Render a figure to PNG bytes, as the browser will show it."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def _changed_figures(
    shown: dict[int, bytes],
) -> tuple[list[tuple[int, bytes]], list[int], str]:
    """Render the open figures that changed since they were last shown.

    The figures are left open, so a plot built over several commands keeps
    building. A figure that cannot be drawn is closed, so the commands after it
    are not given the same error again.

    Args:
        shown: The PNG last shown for each figure, by figure number. It gains the
            figures that changed, and loses the ones that are no longer open.

    Returns:
        The figures that changed with their PNG, the numbers of the figures that
        were closed, and the message of a figure that could not be drawn, empty
        when there was none.
    """
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return [], [], ""

    numbers = set(plt.get_fignums())
    closed = [number for number in shown if number not in numbers]
    for number in closed:
        del shown[number]
    if not numbers:
        return [], closed, ""

    # Rendering a figure makes it current, which would change where a later
    # ``plt`` command draws, so the current figure is put back at the end.
    current = plt.gcf().number
    changed = []
    error = ""
    try:
        for number in sorted(numbers):
            figure = plt.figure(number)
            try:
                png = _figure_png(figure)
            except Exception as exc:  # a figure that cannot be drawn
                error = f"{type(exc).__name__}: {exc}"
                plt.close(figure)
                shown.pop(number, None)
                closed.append(number)
                continue
            if shown.get(number) != png:
                shown[number] = png
                changed.append((number, png))
    finally:
        if current in plt.get_fignums():
            plt.figure(current)
    return changed, closed, error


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

    def run_snippet(
        self, code: str, shown: dict[int, bytes]
    ) -> tuple[str, bool, list[tuple[int, bytes]], list[int]]:
        """Execute a complete snippet.

        Args:
            code: The code to run.
            shown: The PNG last shown for each open figure, by figure number.

        Returns:
            The combined output, whether the snippet failed, the figures that
            changed with their PNG, and the numbers of the figures that were
            closed. A figure that cannot be drawn is an error of the snippet.
        """
        old_stdin = sys.stdin
        sys.stdin = io.StringIO("")
        output_buffer = io.StringIO()
        changed: list[tuple[int, bytes]] = []
        closed: list[int] = []
        figure_error = ""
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
            changed, closed, figure_error = _changed_figures(shown)
        finally:
            sys.stdin = old_stdin

        if figure_error:
            output_buffer.write(f"{figure_error}\n")
        is_error = (
            result.error_before_exec is not None
            or result.error_in_exec is not None
            or bool(figure_error)
        )
        return output_buffer.getvalue(), is_error, changed, closed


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
        self._figure_pngs: dict[int, bytes] = {}
        self._figure_entries: dict[int, ConsoleEntry] = {}

    def _check_complete(self, source: str) -> str:
        """Return IPython's completeness status ('complete', 'incomplete', 'invalid')."""
        status, _ = self.console.input_transformer_manager.check_complete(source)
        return status

    def _finish_buffered_block(self, full_code: str) -> None:
        """Execute ``full_code``, refresh the UI, and collapse buffered history entries."""
        model_time = self._model_time()
        output, is_error, changed, closed = self.console.run_snippet(
            full_code, self._figure_pngs
        )
        model_time_after = self._model_time()
        force_update()

        for _ in range(len(self.buffer) - 1):
            self.history.pop()

        if self.history:
            self.history[-1].command = full_code
            self.history[-1].output = output
            self.history[-1].is_error = is_error
            self.history[-1].is_continuation = False
            self.history[-1].model_time = model_time
            self.history[-1].model_time_after = model_time_after
            self._show_figures(self.history[-1], changed, closed)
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
            model_time = self._model_time()
            output, is_error, changed, closed = self.console.run_snippet(
                code_line, self._figure_pngs
            )
            model_time_after = self._model_time()
            force_update()
            entry = ConsoleEntry(
                command=code_line,
                output=output,
                is_error=is_error,
                is_continuation=False,
                model_time=model_time,
                model_time_after=model_time_after,
            )
            self.history.append(entry)
            self._show_figures(entry, changed, closed)
        else:
            full_code = "\n".join([*self.buffer, code_line])
            self._finish_buffered_block(full_code)

        set_input_text("")

    def set_model(self, model) -> None:
        """Make ``model`` in the console refer to the given model."""
        self.locals_dict["model"] = model

    def _model_time(self) -> float | None:
        """The time of the model the console runs against, if it has one."""
        model = self.locals_dict.get("model")
        return getattr(model, "time", None)

    def _show_figures(
        self,
        entry: ConsoleEntry,
        changed: list[tuple[int, bytes]],
        closed: list[int],
    ) -> None:
        """Put each changed figure on the entry of the command that changed it.

        A figure has one popup, on the command that last changed it, so a plot
        built over several commands ends with a single popup of the whole figure.
        """
        for number in closed:
            self._drop_figure(number)
        for number, png in changed:
            self._drop_figure(number)
            entry.figures[number] = png
            self._figure_entries[number] = entry

    def _drop_figure(self, number: int) -> None:
        """Take a figure's popup off the entry that holds it."""
        old = self._figure_entries.pop(number, None)
        if old is not None:
            old.figures.pop(number, None)

    def _close_figures(self) -> None:
        """Close the figures the console showed, so they don't pile up in the server."""
        if self._figure_pngs:
            try:
                import matplotlib.pyplot as plt  # noqa: PLC0415
            except ImportError:
                pass
            else:
                for number in list(self._figure_pngs):
                    plt.close(number)
        self._figure_pngs.clear()
        self._figure_entries.clear()

    def clear_console(self) -> None:
        """Clear the console history and reset the console state."""
        self._close_figures()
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
def FigurePopup(entry: ConsoleEntry):
    """Show the figures a command changed in a popup, stamped with the model time.

    A popup is a snapshot: the figure is never redrawn, so it always shows the
    model as it was when the command ran, and the label says which time that was.
    """
    show, set_show = solara.use_state(False)
    when = entry.model_time_label

    solara.Button(
        f"Show figure ({when})",
        on_click=lambda: set_show(True),
        text=True,
        small=True,
    )
    with (
        solara.v.Dialog(v_model=show, on_v_model=set_show, max_width="80%"),
        solara.Card(f"Figure at {when}"),
    ):
        for png in entry.figures.values():
            solara.Image(png, format="png")
        solara.Button("Close", on_click=lambda: set_show(False))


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
                    # Not Markdown, which removes inline styles since Solara 1.67. The
                    # text of the entry is escaped by the two functions above.
                    solara.HTML(unsafe_innerHTML=command_html + output_html)
                    if entry.figures:
                        FigurePopup(entry)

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
