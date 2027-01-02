"""Runs of a model that you can look at, and make again (pathfinding, not for merging).

A run follows from its recipe: the parameters, the seed, and what was changed at which
time. ``Run`` is a sequence of frames, computed when you ask for them. A frame is a
snapshot of every state in ``model.states`` at one time.

``to_lines`` gives a run as text, one line per frame. That text is all that a viewer
outside Python needs. It is the same for a saved run and for a run that is computed now.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import json
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from mesa.experimental.data_collection import Snapshot
from mesa.experimental.scenarios import Scenario

Frame = dict[str, Snapshot]


class Run(Sequence):
    """A run of a model, as a sequence of frames.

    Args:
        model: the model class
        params: the parameters of the model or of its scenario, by name
        seed: the seed
        changes: what to change during the run, as ``(time, name, value)``. The name is
            that of an attribute, which gets the value, or of a method, which is called
            with it, or without arguments if the value is None. A change happens after
            all events at its time.
        watch: a function that gets the new model and adds states to ``model.states``,
            for a model that doesn't do that itself
        interval: the time between two frames

    ``run[20]`` runs the model up to frame 20, and ``len(run)`` is the number of frames
    so far. If the model stops or raises, the frames before it stay, and ``ended`` says
    what happened.
    """

    def __init__(
        self,
        model: type,
        params: Mapping[str, Any] | None = None,
        seed: int = 42,
        changes: Iterable[tuple[float, str, Any]] = (),
        *,
        watch: Callable[[Any], None] | None = None,
        interval: float = 1,
    ):
        """Describe the run. Nothing runs yet."""
        self.model_class = model
        self.params = dict(params or {})
        self.seed = seed
        self.changes = sorted(changes, key=lambda change: change[0])
        self.watch = watch
        self.interval = interval
        self.ended: str | None = None
        self._error: Exception | None = None
        self._model: Any = None
        self._frames: list[Frame] = []
        self._todo = list(self.changes)

    @property
    def recipe(self) -> dict[str, Any]:
        """All that is needed to make this run again."""
        return {"params": self.params, "seed": self.seed, "changes": self.changes}

    def but(self, **recipe: Any) -> Run:
        """Return another run that differs in ``params``, ``seed`` or ``changes``."""
        recipe["params"] = self.params | recipe.get("params", {})
        kwargs = {"watch": self.watch, "interval": self.interval}
        return Run(self.model_class, **(self.recipe | recipe), **kwargs)

    def model_at(self, time: float) -> Any:
        """Return the model as it was at a time, by running the recipe again."""
        run = self.but()
        run._advance(time)
        return run._model

    def __len__(self) -> int:
        """Return the number of frames computed so far."""
        return len(self._frames)

    def __getitem__(self, index):
        """Return a frame, after computing it and all frames before it."""
        if isinstance(index, slice):
            raise TypeError("a run has no slices, because it can be endless")
        while 0 <= len(self._frames) <= index and self.ended is None:
            self._add_frame()
        if index >= len(self._frames):
            raise IndexError(
                f"there is no frame {index}, because the run ended after "
                f"{len(self._frames)} frames: {self.ended}"
            ) from self._error
        return self._frames[index]

    def _add_frame(self) -> None:
        try:
            self._advance(len(self._frames) * self.interval)
            time = float(self._model.time)
            frame = {s.name: s.take_snapshot(time) for s in self._model.states}
        except Exception as error:
            self.ended = f"{type(error).__name__}: {error}"
            self._error = error
            return
        self._frames.append(frame)
        if self._model.stopped:
            self.ended = "stopped"

    def _advance(self, time: float) -> None:
        if self._model is None:
            self._model = create_model(self.model_class, self.params, self.seed)
            if self.watch is not None:
                self.watch(self._model)
        while self._todo and self._todo[0][0] <= time:
            at, name, value = self._todo.pop(0)
            self._run_until(at)
            self._change(name, value)
        self._run_until(time)

    def _run_until(self, time: float) -> None:
        if not self._model.stopped and time > self._model.time:
            self._model.run_until(time)

    def _change(self, name: str, value: Any) -> None:
        target = getattr(self._model, name)  # raises if the model doesn't have it
        if not callable(target):
            setattr(self._model, name, value)
        elif value is None:
            target()
        else:
            target(value)

    def to_lines(self, stop: int | None = None) -> Iterator[str]:
        """Give the run as text: a line about the run, and then a line per frame.

        If the run stopped, or the model raised an error, the last line says so.

        Args:
            stop: the frame to stop before. None gives all frames until the run ends.
        """
        yield _dump({"run": 1, **describe(self.model_class), **self.recipe})
        index = 0
        while (stop is None or index < stop) and self._has(index):
            yield _dump({"time": index * self.interval, **_to_columns(self[index])})
            index += 1
        if self.ended is not None and index >= len(self):
            yield _dump({"error" if self._error else "ended": self.ended})

    def _has(self, index: int) -> bool:
        try:
            self[index]
        except IndexError:
            return False
        return True


def _to_columns(frame: Frame) -> dict[str, dict[str, list]]:
    return {
        name: {k: v.to_pylist() for k, v in zip(s.schema.names[1:], s.columns[1:])}
        for name, s in frame.items()
    }


def _dump(line: dict) -> str:
    def default(value):
        if isinstance(value, enum.Enum):
            return value.name
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"{value!r} can't be written as JSON")

    return json.dumps(line, separators=(",", ":"), allow_nan=False, default=default)


def _find_scenario(model: type) -> type | None:
    parameter = inspect.signature(model.__init__).parameters.get("scenario")
    default = None if parameter is None else parameter.default
    is_scenario = isinstance(default, type) and issubclass(default, Scenario)
    return default if is_scenario else None


def create_model(model: type, params: Mapping[str, Any], seed: int) -> Any:
    """Create a model from its parameters and a seed, with a scenario if it has one."""
    if (scenario := _find_scenario(model)) is None:
        return model(**params, rng=seed)
    return model(scenario=scenario(**params, rng=seed))


def describe(model: type) -> dict[str, Any]:
    """Return the name of a model, and the default and type of each parameter."""
    scenario = _find_scenario(model)
    if scenario is None:
        given = inspect.signature(model.__init__).parameters.values()
        defaults = {p.name: p.default for p in given if p.default is not p.empty}
        hints = typing.get_type_hints(model.__init__)
    else:
        fields = dataclasses.fields(scenario)
        missing = dataclasses.MISSING
        defaults = {f.name: f.default for f in fields if f.default is not missing}
        hints = typing.get_type_hints(scenario)
    parameters = {}
    for name, default in defaults.items():
        if name in ("rng", "scenario"):
            continue
        parameters[name] = {"default": default, "type": type(default).__name__}
        if typing.get_origin(hints.get(name)) is typing.Literal:
            parameters[name]["values"] = list(typing.get_args(hints[name]))
    return {"model": model.__name__, "parameters": parameters}
