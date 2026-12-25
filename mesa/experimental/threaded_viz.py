"""Run a model on its own thread and show it in Solara through a small queue.

Pathfinding for https://github.com/mesa/mesa/discussions/4484.

The model thread is the only one that touches the model. Each time the model's time
is about to move on, it puts one entry in a bounded queue, with what each component
needs to draw the state at that time. Solara takes entries from the queue at its own
pace and draws them, so all components always show the same time, and none is drawn
while events at that time still have to run.

When the queue is full, the model waits. Pausing therefore only means that Solara
stops taking entries, and a single step means that it takes one. There is an entry at
the start and after each time unit, and one for each time in between at which something
happened.

Stepping back shows an entry that was shown before. The model doesn't go back with it.
Going forward again first shows the entries that were kept, and then takes new ones.

A parameter that is changed during a run takes effect after the entries that are
already in the queue. The model thread sets it at the next time, before the events at
that time, so they already use the new value. The model's own handlers of ``time`` run
before that and use it from the time after.

A model can make a copy of itself and run it, for example to compare two plans. The
copy isn't shown, and doesn't wait for Solara or get changed parameters.

A component has two halves, so that it can work on both threads:

- ``connect(model)`` is called once on the model thread. It returns a function
  without arguments that is called for every entry and returns the component's
  part of it. This part may not refer to anything the model still changes.
  The function is called once all events at a time have run, not for each event.
  It can be called twice for the last time, so it shouldn't count its own calls.
- ``draw(history)`` is called by Solara with the parts of the last ``window``
  entries up to the one that is shown, or of all of them if ``window`` is None. All
  parts of a run are then kept, so they should be small. It can get the same part
  again, so it shouldn't change it. All browser sessions draw with the same
  component, so it shouldn't keep a chart or a widget on ``self`` either.

Example:
    >>> from mesa.examples import BoltzmannWealth
    >>> from mesa.visualization.components import AgentPortrayalStyle
    >>> page = ThreadedViz(  # doctest: +SKIP
    ...     lambda: BoltzmannWealth(),
    ...     [SpaceView(lambda agent: AgentPortrayalStyle()), LinePlot("gini")],
    ... )
"""

from __future__ import annotations

import collections
import copy
import functools
import threading
import traceback
from collections.abc import Callable, Collection
from typing import Any, Protocol

import solara
from matplotlib.figure import Figure

from mesa.discrete_space import Network, VoronoiGrid
from mesa.experimental.data_collection import ModelDataSet
from mesa.experimental.data_collection.basedatarecorder import _concat_snapshots
from mesa.experimental.mesa_signals import ModelSignals, ObservableSignals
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
        dataset = ModelDataSet("plot", model, list(self.attributes), schema=schema)
        return lambda: dataset.take_snapshot(model.time)

    def draw(self, history):
        """Draw the lines."""
        data = _concat_snapshots(history).to_pandas()
        ax = Figure().add_subplot()
        for name in self.attributes:
            ax.plot(data["time"], data[name], label=name)
        ax.set_xlabel("time")
        ax.legend()
        solara.FigureMatplotlib(ax.figure, format="png")


class SpaceView:
    """The agents in the model's space, drawn with Matplotlib.

    Property layers are not shown yet.
    """

    window = 1

    def __init__(self, agent_portrayal: Callable):
        """Create the view.

        Args:
            agent_portrayal: returns an AgentPortrayalStyle for an agent. It is
                called on the model thread.
        """
        self.agent_portrayal = agent_portrayal

    def connect(self, model):
        """Collect the position and style of every agent for each entry."""
        renderer = SpaceRenderer(model, backend="matplotlib")
        seen = shared = None

        def take():
            nonlocal seen, shared
            agents = renderer.backend_renderer.collect_agent_data(
                renderer.space,
                self.agent_portrayal,
                default_size=renderer.space_drawer.s_default,
            )
            structure = renderer.space_drawer
            if isinstance(renderer.space, Network):
                # The model can change the graph, so draw a copy, shared until it does
                current = [*renderer.space.all_cells.cells, *renderer.space.G.edges]
                if current != seen:
                    seen = current
                    shared = NetworkSpaceDrawer(renderer.space)
                    shared.graph = shared.graph.copy()
                structure = shared
            elif isinstance(renderer.space, VoronoiGrid):
                # The model can remove cells, so draw a copy, shared until it does
                current = list(renderer.space.all_cells.cells)
                if current != seen:
                    seen = current
                    shared = copy.copy(renderer.space_drawer)
                    edges = shared._get_unique_segments()
                    shared._get_unique_segments = lambda edges=edges: edges
                structure = shared
            return structure, renderer._map_coordinates(agents)

        return take

    def draw(self, history):
        """Draw the space and the agents of the last entry."""
        structure, agents = history[-1]
        backend = MatplotlibBackend(structure)
        backend.initialize_canvas()
        backend.draw_structure()
        # a copy, because drawing removes keys from it
        backend.draw_agents(dict(agents))
        solara.FigureMatplotlib(backend.fig, format="png")


class ModelRun:
    """A model on its own thread, and the queue between it and the display.

    Attributes:
        error: the exception that ended the run, if any.
    """

    def __init__(
        self,
        make_model: Callable[[], Model],
        components: list[Component],
        queue_size: int = 4,
        steps_back: int = 100,
    ):
        """Prepare a run. Nothing happens until ``start``.

        Args:
            make_model: creates the model. It is called on the model thread.
            components: the components that need data from the model.
            queue_size: how many entries the model can be ahead of the display.
            steps_back: how many entries before the last one are kept.
        """
        if queue_size < 1:
            raise ValueError(f"queue_size must be at least 1, got {queue_size}")
        if steps_back < 0:
            raise ValueError(f"steps_back can't be negative, got {steps_back}")
        self.error: Exception | None = None
        self._make_model = make_model
        self._components = components
        self._queue_size = queue_size
        self._times: collections.deque[float] = collections.deque(maxlen=steps_back + 1)
        self._history = [
            collections.deque(maxlen=c.window and c.window + steps_back)
            for c in components
        ]
        self._back = 0  # how far the entry that is shown is behind the last one
        # Not a queue.Queue, because closing one while a thread waits for it
        # needs Python 3.13. The condition guards everything below.
        self._changed = threading.Condition()
        self._queue: collections.deque[tuple[float, list[Any]]] = collections.deque()
        self._new_values: dict[str, Any] = {}
        self._closed = False
        self._ended = False

    def start(self) -> Callable[[], None]:
        """Start the model thread and return the function that ends it."""
        threading.Thread(target=self._run, name="mesa-model", daemon=True).start()
        return self.close

    def close(self) -> None:
        """Stop the model at the next entry, which ends its thread."""
        with self._changed:
            self._closed = True
            self._queue.clear()
            self._changed.notify_all()

    def set_parameter(self, name: str, value: Any) -> None:
        """Set an attribute of the model, after the entries already in the queue."""
        with self._changed:
            self._new_values[name] = value

    def _run(self) -> None:
        try:
            model = self._make_model()
            takes = [component.connect(model) for component in self._components]

            def put_entry(signal=None):
                # A copy of the model has these handlers too, and isn't shown
                if signal is not None and signal.owner is not model:
                    return
                if not self._put(model.time, [take() for take in takes]):
                    model.stop()

            # The model waits in here when the queue is full. Everything at the
            # current time has run and time hasn't moved yet, so its state is complete.
            model.observe("model", ModelSignals.TIME_ADVANCING, put_entry)

            def set_new_values(signal):
                if signal.owner is not model:
                    return
                with self._changed:
                    new_values, self._new_values = self._new_values, {}
                for name, value in new_values.items():
                    if not hasattr(model, name):
                        raise AttributeError(
                            f"{name!r} can't change during a run, because "
                            f"{type(model).__name__} has no attribute with that name"
                        )
                    setattr(model, name, value)

            # Time has just moved on and no event has run yet at the new time. A
            # handler of TIME_ADVANCING would be too early: others may still have to
            # record the state at the old time.
            model.observe("time", ObservableSignals.CHANGED, set_new_values)
            while not model.stopped:
                model.run_for(1)
            put_entry()  # time doesn't move on from the last state
        except Exception as error:
            traceback.print_exception(error)
            self.error = error
        finally:
            with self._changed:
                self._ended = True
                self._changed.notify_all()

    def _put(self, time: float, parts: list[Any]) -> bool:
        """Add an entry and wait for room for the next, or return False if closed."""
        with self._changed:
            if self._closed:
                return False
            self._queue.append((time, parts))
            self._changed.notify_all()
            self._changed.wait_for(
                lambda: self._closed or len(self._queue) < self._queue_size
            )
            return not self._closed

    def take(self, wait: bool = False) -> bool:
        """Show the next entry, from the queue unless a later one was shown before.

        Args:
            wait: wait for the model if the queue is empty.

        Returns:
            Whether there was an entry.
        """
        with self._changed:
            if self._back:
                self._back -= 1
                return True
            if wait:
                self._changed.wait_for(
                    lambda: self._queue or self._ended or self._closed
                )
            if not self._queue:
                return False
            time, parts = self._queue.popleft()
            # A handler of TIME_ADVANCING can stop the model, and then there are two
            # entries for the last time. The page can have stepped back during the wait.
            replace = bool(self._times) and time == self._times[-1]
            for history, part in zip([self._times, *self._history], [time, *parts]):
                if replace:
                    history.pop()
                history.append(part)
            self._changed.notify_all()
            return True

    def step_back(self) -> None:
        """Show the entry before the one that is shown, if there is one."""
        with self._changed:
            if self.can_step_back:
                self._back += 1

    @property
    def can_step_back(self) -> bool:
        """Whether an entry before the one that is shown was kept."""
        with self._changed:
            return self._back + 1 < len(self._times)

    @property
    def time(self) -> float | None:
        """The model time of the entry that is shown, or None before the first."""
        with self._changed:
            return self._times[-1 - self._back] if self._times else None

    def get_history(self) -> list[list[Any]]:
        """Return the parts to draw for each component, all up to the same entry."""
        with self._changed:
            shown = []
            for component, history in zip(self._components, self._history):
                parts = list(history)[: len(history) - self._back]
                shown.append(parts[-component.window :] if component.window else parts)
            return shown

    @property
    def finished(self) -> bool:
        """Whether the model has ended and its last entry is shown."""
        with self._changed:
            return self._ended and not self._queue and not self._back


@solara.component
def _Entries(run: ModelRun, components: list[Component], time: float):
    """Draw what was shown so far.

    Separate from the controls, because Solara only draws a component again when an
    argument changes. ``time`` changes with every entry, a click on a button doesn't.
    """
    with solara.Columns():
        for component, history in zip(components, run.get_history()):
            component.draw(history)


@solara.component
def ThreadedViz(
    make_model: Callable[..., Model],
    components: list[Component],
    model_params: dict[str, Any] | None = None,
    *,
    live_params: Collection[str] = (),
    play_interval: int = 100,
    queue_size: int = 4,
    steps_back: int = 100,
):
    """Show a model that runs on its own thread.

    Args:
        make_model: creates the model, at the start and on every reset. Each
            browser session gets its own model. It is called with the current value
            of each of the ``model_params``. After a reset the old model still
            finishes the step it is in, so more than one model can run at the same
            time. They shouldn't write to the same file.
        components: what to show.
        model_params: parameters of the model, in the same form as for ``SolaraViz``.
            A changed value is used from the next reset.
        live_params: names of the inputs in ``model_params`` that also change the
            running model. Each has to be an attribute of the model that can be set.
        play_interval: how long to wait after drawing an entry before showing the
            next, in milliseconds.
        queue_size: how many entries the model can be ahead of the display.
        steps_back: how many entries the page can go back. Each one is kept in memory,
            for ``SpaceView`` about 90 KB for 1,000 agents.
    """
    inputs, fixed = split_model_params(model_params or {})
    if unknown := set(live_params) - set(inputs):
        raise ValueError(f"live_params without an input: {sorted(unknown)}")
    values, set_values = solara.use_state(
        {**fixed, **{name: options.get("value") for name, options in inputs.items()}}
    )
    resets, set_resets = solara.use_state(0)
    playing = solara.use_reactive(False)
    _, redraw = solara.use_state(0)

    run = solara.use_memo(
        lambda: ModelRun(
            functools.partial(make_model, **values),
            components,
            queue_size,
            steps_back,
        ),
        [resets],
    )
    solara.use_effect(run.start, [run])
    drawn = solara.use_memo(threading.Event, [])
    solara.use_effect(drawn.set)  # after every render

    def show_next(wait=False):
        run.take(wait)
        redraw(lambda count: count + 1)

    def step():
        # In a thread, because waiting for the model here would block the whole page,
        # also for Reset
        threading.Thread(target=show_next, args=(True,), daemon=True).start()

    def show_previous():
        run.step_back()
        redraw(lambda count: count + 1)

    def play(cancel: threading.Event):
        if run.time is None:
            show_next(wait=True)
        while playing.value and not cancel.wait(play_interval / 1000):
            if run.finished:
                playing.value = False
                break
            # Solara keeps drawing for as long as there is something new, and a click
            # waits for that. So only take the next entry once this one is drawn.
            drawn.clear()
            show_next()
            drawn.wait(timeout=5)

    # Starts only after the previous one has returned, so there is never more than
    # one, also after pausing and playing quickly.
    solara.use_thread(play, dependencies=[run, playing.value], intrusive_cancel=False)

    def change(name, value):
        set_values(lambda values: {**values, name: value})
        if name in live_params:
            run.set_parameter(name, value)

    def reset():
        playing.value = False
        set_resets(resets + 1)

    if inputs:
        with solara.Sidebar(), solara.Card("Model Parameters"):
            UserInputs(inputs, on_change=change)

    finished = run.finished
    with solara.Row():
        solara.Button("Reset", color="primary", on_click=reset)
        solara.Button(
            "Back",
            color="primary",
            on_click=show_previous,
            disabled=playing.value or not run.can_step_back,
        )
        solara.Button(
            "❚❚" if playing.value else "▶",
            color="primary",
            on_click=lambda: playing.set(not playing.value),
            disabled=finished,
        )
        solara.Button(
            "Step",
            color="primary",
            on_click=step,
            disabled=playing.value or finished,
        )
        if run.time is not None:
            solara.Text(f"Time: {run.time:g}")

    if finished and run.error is not None:
        solara.Error(f"error in model: {run.error}")

    if run.time is not None:
        _Entries(run, components, run.time)
