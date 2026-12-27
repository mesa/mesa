"""Altair components for ``ThreadedViz``, see ``mesa.experimental.threaded_viz``.

A chart is sent to the browser once. After that only the rows of its data that changed
are sent, and Vega updates the chart that is already there.
"""

from __future__ import annotations

import collections
import functools
import itertools
from typing import Any

import altair as alt
import numpy as np
import pyarrow as pa
import solara
from altair.utils import sanitize_pandas_dataframe
from matplotlib.colors import Normalize, to_hex

from mesa.discrete_space import DiscreteSpace
from mesa.experimental.threaded_viz import LinePlot, SpaceView
from mesa.visualization.backends import AltairBackend
from mesa.visualization.backends.abstract_renderer import get_colormap

__all__ = ["AltairLinePlot", "AltairSpaceView"]


class AltairLinePlot(LinePlot):
    """A line for each of the given model attributes, over time, drawn with Altair.

    Takes the same arguments as ``LinePlot``. An update doesn't get bigger as the run
    gets longer.
    """

    def draw(self, history):
        """Draw the lines."""
        _StreamingChart(_LineUpdates, self._spec, history)

    @functools.cached_property
    def _spec(self) -> dict[str, Any]:
        """Return the chart, with the name of a dataset in place of the data."""
        single = len(self.attributes) == 1
        return (
            alt.Chart(alt.NamedData("rows"))
            .transform_fold(list(self.attributes), as_=["attribute", "value"])
            .mark_line()
            .encode(
                x=alt.X("time:Q", scale=alt.Scale(zero=False)),
                y=alt.Y("value:Q", title=self.attributes[0] if single else None),
                color=alt.Color(
                    "attribute:N",
                    sort=list(self.attributes),
                    legend=None if single else alt.Legend(title=None),
                ),
                tooltip=["time:Q", "attribute:N", "value:Q"],
            )
            .properties(width=450, height=350)
            .interactive()
            .to_dict()
        )


class AltairSpaceView(SpaceView):
    """The agents in the model's space, drawn with Altair.

    Takes the same arguments as ``SpaceView``. Only agents that look different or are
    in another place are sent. Property layers are not shown yet.
    """

    backend = "altair"

    def draw(self, history):
        """Draw the space and the agents of the last entry."""
        _StreamingChart(_SpaceUpdates, *history[-1])


class _Updates:
    """Works out what the browser has to change to show an entry.

    Attributes:
        message: the last update. It stays the same object as long as the rows do,
            so that nothing is sent when the page is drawn again without a change.
    """

    def __init__(self):
        self.message: dict[str, Any] = {"number": 0}
        self.resends = -1

    def _send(self, spec: dict | None, remove: list, add: list) -> dict[str, Any]:
        """Make the next message. With a chart, the browser starts again with it."""
        if spec or remove or add:
            number = self.message["number"] + 1
            self.message = {
                "number": number,
                "spec": spec,
                "remove": remove,
                "add": add,
            }
        return self.message


class _LineUpdates(_Updates):
    """The updates of a line plot, with one row for each entry."""

    def __init__(self):
        super().__init__()
        # Holds the snapshots too, so that no id is reused while it is in here
        self._shown: dict[int, Any] = {}

    def update(self, spec: dict, history: list, resends: int) -> dict[str, Any]:
        """Return the message that makes the browser show ``history``.

        Args:
            spec: the chart.
            history: the snapshots to show.
            resends: how often the browser asked for the whole chart. When it
                changed, the message has all of it.
        """
        everything = resends != self.resends
        self.resends = resends
        before = {} if everything else self._shown
        self._shown = {id(snapshot): snapshot for snapshot in history}
        added = [s for key, s in self._shown.items() if key not in before]
        removed = [s for key, s in before.items() if key not in self._shown]
        add = []
        if added:
            table = pa.Table.from_batches(added).to_pandas()
            table["key"] = table["time"]
            add = sanitize_pandas_dataframe(table).to_dict("records")
        remove = [s["time"][0].as_py() for s in removed]
        return self._send(spec if everything else None, remove, add)


class _SpaceUpdates(_Updates):
    """The updates of a space, with one row for each agent."""

    def __init__(self):
        super().__init__()
        self._agents = self._structure = self._encoding = None
        self._numbers = itertools.count()
        # The keys of the rows in the browser. Agents that look the same and are in
        # the same place have equal rows.
        self._keys: dict[tuple, list[int]] = {}

    def update(self, structure: Any, agents: dict, resends: int) -> dict[str, Any]:
        """Return the message that makes the browser show the agents.

        Args:
            structure: the drawer of the space.
            agents: what ``AltairBackend.collect_agent_data`` returned.
            resends: how often the browser asked for the whole chart. When it
                changed, the message has all of it.
        """
        everything = resends != self.resends
        if agents is self._agents and not everything:
            return self.message
        self.resends, self._agents = resends, agents

        backend = AltairBackend(structure)
        width, height = structure.get_chart_size()
        size = {"chart_width": width, "chart_height": height}
        # Colors that are numbers become hex colors. A scale for them would depend on
        # the agents, so the chart would change with every entry.
        chart = backend.draw_agents(
            agents | {"color": _to_hex(agents["color"])}, **size
        )
        names, rows, encoding = [], [], None
        by_cell = isinstance(structure.space, DiscreteSpace)
        if chart is not None:
            # The chart doesn't use what the backend made its colors from
            unused = ["original_color", "original_stroke", "is_filled"]
            data = sanitize_pandas_dataframe(chart.data.drop(columns=unused))
            if by_cell:
                # Agents in the same cell are painted in this order
                data["rank"] = data.groupby(["x", "y"]).cumcount()
            names = list(data)
            rows = zip(*(data[name].tolist() for name in names))
            chart.data = alt.NamedData("rows")
            encoding = chart.encoding

        spec = None
        # The encoding depends on the shapes and the tooltips that the agents have
        if everything or structure is not self._structure or encoding != self._encoding:
            self._structure, self._encoding = structure, encoding
            layers = [backend.draw_structure(**size), *([chart] if chart else [])]
            view = alt.layer(*layers).configure_view(stroke="black", strokeWidth=1.5)
            # Agents with the same zorder are painted cell by cell, and in a cell in the
            # same order as in a drawing of the whole space
            sort = ["order", "x", "y", "rank"] if by_cell else ["order", "key"]
            spec = view.to_dict() | {"usermeta": {"sort": sort}}

        before = {} if spec else self._keys
        self._keys = collections.defaultdict(list)
        add = []
        for row in rows:
            if keys := before.get(row):
                key = keys.pop()
            else:
                key = next(self._numbers)
                add.append(dict(zip(names, row)) | {"key": key})
            self._keys[row].append(key)
        # What is left are the agents that changed or are gone
        return self._send(spec, [key for keys in before.values() for key in keys], add)


def _to_hex(colors: np.ndarray) -> np.ndarray:
    """Return the colors, with those that are numbers taken from the colormap."""
    is_number = np.array([not isinstance(color, str) for color in colors], dtype=bool)
    if not is_number.any():
        return colors
    numbers = np.ma.masked_invalid(colors[is_number].astype(float))
    low, high = AltairBackend._resolve_value_range(numbers.filled(np.nan))
    rgba = get_colormap("viridis", "agents")(Normalize(low, high)(numbers))
    different, places = np.unique(rgba, axis=0, return_inverse=True)
    names = [to_hex(color) if color[3] else "none" for color in different]
    colors = colors.astype(object)
    colors[is_number] = [names[place] for place in places]
    return colors


@solara.component_vue("threaded_altair.vue")
def _VegaRows(message: dict, event_resend=None):
    """Show the Vega-Lite chart in a message, and apply the next messages to its rows."""


@solara.component
def _StreamingChart(updates_class: type[_Updates], *shown: Any):
    """Keep track of what this page has sent, separately for each session."""
    updates = solara.use_memo(updates_class, [])
    resends, set_resends = solara.use_state(0)
    _VegaRows(
        message=updates.update(*shown, resends),
        event_resend=lambda _: set_resends(lambda count: count + 1),
    )
