"""Solara related utils."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pandas as pd
import solara

from mesa.experimental.data_collection import DataRecorder
from mesa.experimental.data_collection.dataset import ModelDataSet

if TYPE_CHECKING:
    from mesa.model import Model

update_counter = solara.reactive(0)


def force_update():  # noqa: D103
    update_counter.value += 1


def get_plot_recorder(model: Model, state: str | None) -> DataRecorder | None:
    """Return the recorder of a state, or None if the model doesn't have the state.

    The first call starts the recorder. All plots of the state share it.
    """
    dataset = model.data_registry.get(state)
    if not isinstance(dataset, ModelDataSet):
        return None
    recorders = vars(model).setdefault("_plot_recorders", {})
    if state not in recorders:
        recorders[state] = DataRecorder(model)
        dataset.record(recorders[state])
    return recorders[state]


def get_plot_data(
    model: Model, state: str | None, measure: str | dict | list | tuple | None
) -> tuple[pd.DataFrame, str | dict | list | tuple]:
    """Return the data for a plot, and which columns to plot.

    Args:
        model: The model to plot.
        state: The name of a state, or of a model reporter if there is no such state.
        measure: The field(s) of the state. Without a state, the model reporter(s).
    """
    recorder = get_plot_recorder(model, state)
    if recorder is None:
        reporters = pd.DataFrame()
        if state is None or hasattr(model, "datacollector"):
            reporters = model.datacollector.get_model_vars_dataframe()
        if state is not None:
            if measure is not None or state not in reporters:
                raise ValueError(
                    f"The model has no state {state!r} to plot. Add one with the names "
                    "of attributes or properties of the model, for example "
                    'self.states.track_model("population", ["n_wolves", "n_sheep"])'
                )
            measure = state
        names = measure if isinstance(measure, str) else ", ".join(measure)
        warnings.warn(
            f"The plot of {names} reads a DataCollector, which is deprecated and won't "
            "work in Mesa 4.0. Use self.states.track_model() in the model, and plot "
            "that state instead. "
            "See: https://mesa.readthedocs.io/latest/migration_guide.html#plots-show-a-state-of-the-model",
            FutureWarning,
            stacklevel=2,
        )
        return reporters.rename_axis(None), measure

    dataset = model.data_registry[state]
    fields = dataset._attributes
    if measure is None:
        measure = fields if len(fields) > 1 else fields[0]
    names = [measure] if isinstance(measure, str) else list(dict.fromkeys(measure))
    for name in names:
        if name not in fields:
            raise ValueError(
                f"The state {state!r} has no field {name!r}, only {', '.join(fields)}."
            )

    history = recorder.get_table_dataframe(state)
    if not model.running:  # time won't change anymore, so add the final state
        history = pd.concat(
            [history, pd.DataFrame([dataset.data | {"time": model.time}])]
        )
    history = history.reindex(columns=["time", *names]).astype(float)
    return history.set_index("time").rename_axis("Time"), measure
