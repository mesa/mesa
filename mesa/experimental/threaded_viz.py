"""Run a model on its own thread and show it in Solara through a small queue.

The design comes from https://github.com/mesa/mesa/discussions/4484.

Only the model thread uses the model. Each time the model's time is about to move on,
it puts an entry in the queue with what each component needs to draw that time. Solara
takes the entries at its own pace. When the queue is full, the model waits, so pausing
only means that Solara stops taking entries.

A component has two halves, one for each thread:

- ``connect(model)`` is called once on the model thread. It returns a function that is
  called for every entry and returns what to keep for it, such as a snapshot. That may
  not refer to anything the model still changes.
- ``draw(history)`` is called by Solara with what was kept for the last ``window``
  entries, or for all of them if ``window`` is None. All browser sessions use the same
  component, so it shouldn't keep a chart or a widget on ``self``.

Example:
    >>> from mesa.examples.basic.boltzmann_wealth_model.model import (
    ...     BoltzmannScenario,
    ...     BoltzmannWealth,
    ... )
    >>> from mesa.visualization import Slider
    >>> from mesa.visualization.components import AgentPortrayalStyle
    >>> def agent_portrayal(agent):
    ...     return AgentPortrayalStyle(color=agent.wealth)
    >>> page = ThreadedViz(  # doctest: +SKIP
    ...     lambda **params: BoltzmannWealth(scenario=BoltzmannScenario(**params)),
    ...     [SpaceView(agent_portrayal, "wealth"), LinePlot("gini")],
    ...     {"n": Slider("Number of agents", value=50, min=10, max=100, step=1)},
    ... )
"""

from __future__ import annotations

import functools
import queue
import threading
import traceback
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Protocol

import pyarrow as pa
import solara
from matplotlib.figure import Figure

from mesa.discrete_space import Network
from mesa.experimental.data_collection import BaseState, ModelState
from mesa.experimental.mesa_signals import ModelSignals
from mesa.model import Model
from mesa.visualization import SpaceRenderer
from mesa.visualization.backends import MatplotlibBackend
from mesa.visualization.solara_viz import UserInputs, split_model_params
from mesa.visualization.space_drawers import NetworkSpaceDrawer

__all__ = ["Component", "LinePlot", "ModelRun", "SpaceView", "ThreadedViz"]


class Component(Protocol):
    """Something ``ThreadedViz`` can show, see the module's docstring."""

    window: int | None

    def connect(self, model: Model) -> Callable[[], Any]:
        """Return the function that takes this component's part of an entry."""

    def draw(self, history: list[Any]) -> None:
        """Draw the parts of the entries that were shown, oldest first."""


class LinePlot:
    """A line for each of the given model attributes, over time."""

    def __init__(self, *attributes: str, window: int | None = None):
        """Create the plot.

        Args:
            attributes: names of the model attributes to plot, which are numbers.
            window: how many of the last entries to show, or None for all.
        """
        self.attributes = attributes
        self.window = window

    def connect(self, model):
        """Take a snapshot of the attributes for each entry."""
        # Without a type, an attribute that is 0 first could not be 0.5 later
        schema = dict.fromkeys(self.attributes, float)
        state = ModelState("plot", model, list(self.attributes), schema=schema)
        return lambda: state.take_snapshot(model.time)

    def draw(self, history):
        """Draw the lines."""
        data = pa.Table.from_batches(history).to_pandas()
        ax = Figure().add_subplot()
        for name in self.attributes:
            ax.plot(data["time"], data[name], label=name)
        ax.set_xlabel("time")
        ax.legend()
        solara.FigureMatplotlib(ax.figure, format="png")


class _DrawnAgents(BaseState):
    """The agents in a space: where to draw them, their type and some attributes."""

    def __init__(self, renderer: SpaceRenderer, attributes: tuple[str, ...]):
        types = {"x": float, "y": float, "agent_type": str}
        super().__init__("agents", fields=[*types, *attributes], schema=types)
        self.renderer = renderer
        self.attributes = attributes

    def _collect_columns(self):
        space = self.renderer.space
        position = self.renderer.backend_renderer._get_agent_pos
        rows = [
            # An agent of another type may not have the attribute
            (
                *position(agent, space),
                type(agent).__name__,
                *(getattr(agent, name, None) for name in self.attributes),
            )
            for agent in space.agents
        ]
        if not rows:
            return dict.fromkeys(self.columns, ())
        return dict(zip(self.columns, zip(*rows)))


class SpaceView:
    """The agents in the model's space, drawn with Matplotlib.

    Property layers are not shown yet.
    """

    window = 1

    def __init__(self, agent_portrayal: Callable, *attributes: str):
        """Create the view.

        Args:
            agent_portrayal: returns an AgentPortrayalStyle for an agent. It gets a row
                of a snapshot instead of the agent itself, with ``x``, ``y``, the name
                of the class as ``agent_type``, and the ``attributes``.
            attributes: names of the agent attributes that the portrayal uses. They are
                None for agents that don't have them.
        """
        self.agent_portrayal = agent_portrayal
        self.attributes = attributes

    def connect(self, model):
        """Take a snapshot of the agents for each entry."""
        renderer = SpaceRenderer(model, backend="matplotlib")

        def take():
            structure = renderer.space_drawer
            if isinstance(renderer.space, Network):
                # The model can change the graph while an entry waits
                structure = NetworkSpaceDrawer(renderer.space)
                structure.graph = structure.graph.copy()
            # A new state, because the first snapshot of a state fixes its types, and an
            # attribute can be 0 first and 0.5 later
            agents = _DrawnAgents(renderer, self.attributes)
            return structure, agents.take_snapshot(model.time)

        return take

    def draw(self, history):
        """Draw the space and the agents of the last entry."""
        structure, snapshot = history[-1]
        rows = [SimpleNamespace(**row) for row in snapshot.to_pylist()]
        # The backend asks a space for its agents and their positions
        space = SimpleNamespace(agents=rows, _position_of=lambda row: (row.x, row.y))
        backend = MatplotlibBackend(structure)
        backend.initialize_canvas()
        backend.draw_structure()
        backend.draw_agents(
            backend.collect_agent_data(
                space, self.agent_portrayal, default_size=structure.s_default
            )
        )
        solara.FigureMatplotlib(backend.fig, format="png")


class ModelRun:
    """A model on its own thread, and the queue between it and the display.

    Attributes:
        time: the model time of the entry that is shown, or None before the first.
        taken: how many entries were taken from the queue.
        drawn: set once the entry that is shown has been drawn, or when the run is closed.
        history: what to draw for each component.
        finished: whether the model has ended and all its entries were taken.
        error: the exception that ended the model, if any.
    """

    def __init__(
        self,
        make_model: Callable[[], Model],
        components: list[Component],
        queue_size: int = 4,
    ):
        """Prepare a run. Nothing happens until ``start``.

        Args:
            make_model: creates the model. It is called on the model thread.
            components: the components that need data from the model.
            queue_size: how many entries the model can be ahead of the display.
        """
        self.time: float | None = None
        self.taken = 0
        self.drawn = threading.Event()
        self.history: list[list[Any]] = [[] for _ in components]
        self.finished = False
        self.error: Exception | None = None
        self._make_model = make_model
        self._components = components
        self._lock = threading.Lock()
        self._queue = queue.SimpleQueue()  # ends with None
        self._room = threading.Semaphore(queue_size - 1)
        self._closed = False

    def start(self) -> Callable[[], None]:
        """Start the model thread and return the function that ends it."""
        threading.Thread(target=self._run, name="mesa-model", daemon=True).start()
        return self.close

    def close(self) -> None:
        """Stop the model at its next entry, and don't let ``take`` wait for it."""
        self._closed = True
        self.drawn.set()
        self._room.release()
        self._queue.put(None)

    def _run(self) -> None:
        try:
            model = self._make_model()
            takes = [component.connect(model) for component in self._components]

            def put_entry(signal=None):
                # A copy that the model makes of itself has this handler too
                if signal is not None and signal.owner is not model:
                    return
                if not self._closed:
                    self._queue.put((model.time, [take() for take in takes]))
                    self._room.acquire()
                if self._closed:
                    model.stop()

            # Everything at the current time has run then, and time hasn't moved yet
            model.observe("model", ModelSignals.TIME_ADVANCING, put_entry)
            while not model.stopped:
                model.run_for(1)
            put_entry()  # time doesn't move on from the last state
        except Exception as error:
            traceback.print_exception(error)
            self.error = error
        self._queue.put(None)

    def take(self) -> bool:
        """Wait for the next entry and show it, or return False if there is none."""
        with self._lock:  # so that two clicks can't change the order of the entries
            entry = self._queue.get()
            if entry is None:
                self.finished = True
                self._queue.put(None)  # for the next take
                return False
            self.time, parts = entry
            self.taken += 1
            # A new list, because Solara may be drawing the old one
            self.history = [
                [*old, part][-(component.window or 0) :]
                for component, old, part in zip(self._components, self.history, parts)
            ]
            self.drawn = threading.Event()
            if self._closed:
                self.drawn.set()
        self._room.release()
        return True


@solara.component
def _Entries(run: ModelRun, components: list[Component], taken: int):
    """Draw the components again when ``taken`` changes, and not for every click."""
    drawn = run.drawn  # before the history, which can only be newer
    solara.use_effect(drawn.set, [drawn])
    with solara.Columns():
        for component, history in zip(components, run.history):
            component.draw(history)


@solara.component
def ThreadedViz(
    make_model: Callable[..., Model],
    components: list[Component],
    model_params: dict[str, Any] | None = None,
    *,
    play_interval: int = 100,
):
    """Show a model that runs on its own thread.

    Args:
        make_model: creates the model, at the start and on every reset, with the value
            of each of the ``model_params`` as keyword arguments. After a reset the old
            model still finishes its step, so two models can run at the same time.
        components: what to show.
        model_params: parameters of the model, in the same form as for ``SolaraViz``.
            A changed value is used from the next reset.
        play_interval: milliseconds to wait between two entries.
    """
    inputs, fixed = split_model_params(model_params or {})
    values, set_values = solara.use_state(
        {**fixed, **{name: options.get("value") for name, options in inputs.items()}}
    )
    resets, set_resets = solara.use_state(0)
    playing = solara.use_reactive(False)
    _, redraw = solara.use_state(0)

    run = solara.use_memo(
        lambda: ModelRun(functools.partial(make_model, **values), components), [resets]
    )
    solara.use_effect(run.start, [run])

    def show_next():
        run.take()
        redraw(lambda count: count + 1)

    def step():
        # Waiting for the model here would block the whole page, also Reset
        threading.Thread(target=show_next, daemon=True).start()

    def play(cancel: threading.Event):
        if run.time is None:
            show_next()
        while playing.value and not run.finished:
            # A click waits until Solara has nothing left to draw, so don't take the
            # next entry before this one is drawn
            show_next()
            run.drawn.wait(timeout=5)
            cancel.wait(play_interval / 1000)

    solara.use_thread(play, dependencies=[run, playing.value], intrusive_cancel=False)

    def change(name, value):
        set_values(lambda values: {**values, name: value})

    def reset():
        playing.value = False
        set_resets(resets + 1)

    if inputs:
        with solara.Sidebar(), solara.Card("Model Parameters"):
            UserInputs(inputs, on_change=change)

    with solara.Row():
        solara.Button("Reset", color="primary", on_click=reset)
        solara.Button(
            "❚❚" if playing.value and not run.finished else "▶",
            color="primary",
            on_click=lambda: playing.set(not playing.value),
            disabled=run.finished,
        )
        solara.Button(
            "Step",
            color="primary",
            on_click=step,
            disabled=playing.value or run.finished,
        )
        if run.time is not None:
            solara.Text(f"Time: {run.time:g}")

    if run.finished and run.error is not None:
        solara.Error(f"error in model: {run.error}")

    if run.time is not None:
        _Entries(run, components, run.taken)
