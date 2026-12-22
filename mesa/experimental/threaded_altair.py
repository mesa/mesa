"""Altair components for ``ThreadedViz``, see ``mesa.experimental.threaded_viz``."""

from __future__ import annotations

import functools
import math
from typing import Any

import altair as alt
import solara

from mesa.experimental.data_collection.basedatarecorder import _concat_snapshots
from mesa.experimental.threaded_viz import LinePlot

__all__ = ["AltairLinePlot"]


class AltairLinePlot(LinePlot):
    """A line for each of the given model attributes, over time, drawn with Altair.

    Takes the same arguments as ``LinePlot``. The chart is sent to the browser once.
    After that only the rows that changed are sent, so an update doesn't get bigger
    as the run gets longer.
    """

    def draw(self, history):
        """Draw the lines."""
        _StreamingChart(self._spec, history)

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


class _Updates:
    """Works out which rows the browser has to remove and add.

    Attributes:
        message: the last update. It stays the same object as long as the rows do,
            so that nothing is sent when the page is drawn again without a change.
    """

    def __init__(self):
        self.message: dict[str, Any] = {"number": 0}
        # Holds the snapshots too, so that no id is reused while it is in here
        self._shown: dict[int, Any] = {}
        self._resends = -1

    def update(self, history: list[Any], resends: int) -> dict[str, Any]:
        """Return the message that makes the browser show ``history``.

        Args:
            history: the snapshots to show.
            resends: how often the browser asked for all rows. When it changed, the
                message has all of them.
        """
        everything = resends != self._resends
        self._resends = resends
        before = {} if everything else self._shown
        self._shown = {id(snapshot): snapshot for snapshot in history}
        added = [s for key, s in self._shown.items() if key not in before]
        removed = [s for key, s in before.items() if key not in self._shown]
        if everything or added or removed:
            self.message = {
                "number": self.message["number"] + 1,
                "everything": everything,
                "remove": [s["time"][0].as_py() for s in removed],
                "add": _rows(added),
            }
        return self.message


def _rows(snapshots: list[Any]) -> list[dict[str, Any]]:
    """Return a row for each snapshot, with None for what JSON has no number for."""
    if not snapshots:
        return []
    return [
        {
            name: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
            for name, value in row.items()
        }
        for row in _concat_snapshots(snapshots).to_pylist()
    ]


@solara.component_vue("threaded_altair.vue")
def _VegaRows(spec: dict, message: dict, event_resend=None):
    """Show a Vega-Lite chart and apply each message to its rows."""


@solara.component
def _StreamingChart(spec: dict, history: list):
    """Keep track of what this page has sent, separately for each session."""
    updates = solara.use_memo(_Updates, [])
    resends, set_resends = solara.use_state(0)
    _VegaRows(
        spec=spec,
        message=updates.update(history, resends),
        event_resend=lambda _: set_resends(lambda count: count + 1),
    )
