"""Piecewise-linear agent states and events at their crossings."""

import math
from typing import Literal

from mesa import Agent


class _Rate:
    """Expose the current slope as a writable attribute on the agent."""

    def __init__(self, state):
        self.state = state

    def __get__(self, agent, owner=None):
        if agent is None:
            return self
        return self.state._trajectory(agent)[2]

    def __set__(self, agent, rate):
        value = self.state.__get__(agent)
        self.state._update(agent, value, float(rate), changing_rate=True)


class ContinuousState:
    """An agent attribute with a constant rate between explicit changes.

    Declare ``energy = ContinuousState()`` on the agent class. Assign
    ``self.energy = 100`` to start it at the current model time with rate zero.
    Setting ``self.energy_rate = -1`` then consumes one unit per unit of time.
    Assigning a new value preserves the rate. Changing the rate preserves
    the current value. Reading either attribute before initialization raises
    AttributeError. Reads never schedule events.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        """Reserve the rate attribute without overwriting an existing member."""
        self.name = name
        self.key = f"_{name}_trajectory"
        rate_name = f"{name}_rate"
        if hasattr(owner, rate_name) and not isinstance(
            getattr(owner, rate_name), _Rate
        ):
            raise AttributeError(f"Rename {rate_name!r}, reserved by {name!r}")
        setattr(owner, rate_name, _Rate(self))

    def _trajectory(self, agent):
        try:
            return vars(agent)[self.key]
        except KeyError:
            raise AttributeError(
                f"Assign {self.name!r} before using it or its rate"
            ) from None

    def __get__(self, agent, owner=None):
        """Read the value at the current model time."""
        if agent is None:
            return self
        value, since, rate = self._trajectory(agent)
        return value + rate * (agent.model.time - since)

    def __set__(self, agent, value):
        """Start or reset the trajectory, retaining any existing rate."""
        rate = vars(agent).get(self.key, (0, 0, 0.0))[2]
        self._update(agent, float(value), rate)

    def _update(self, agent, value, rate, *, changing_rate=False):
        if not math.isfinite(value) or not math.isfinite(rate):
            raise ValueError(f"{self.name} and its rate must be finite")
        thresholds = []
        for name in getattr(type(agent), "_continuous_thresholds", ()):
            threshold = getattr(type(agent), name)
            if isinstance(threshold, Threshold) and threshold.state.name == self.name:
                if rate and threshold.__get__(agent) is None:
                    raise ValueError(f"Set {name!r} before changing {self.name}_rate")
                thresholds.append(threshold)

        previous_rate = vars(agent).get(self.key, (0, 0, 0.0))[2]
        vars(agent)[self.key] = (value, agent.model.time, rate)
        keep_due = changing_rate and (previous_rate > 0) == (rate > 0) and rate != 0
        for threshold in thresholds:
            threshold._schedule(agent, value, rate, keep_due)


class Threshold:
    """Schedule an agent method when a state crosses a numeric limit.

    A threshold watches continuous motion. Assigning the state or limit
    directly schedules future crossings only. A change of rate at a due
    crossing preserves it if motion continues in the same direction.
    Stopping or reversing at the limit counts as touching it.

    Read or assign the threshold attribute on an agent to get or change
    its limit. Declare a limit of None to set it per agent before
    motion starts. An infinite limit disables the threshold.
    """

    def __init__(
        self,
        state: ContinuousState,
        limit: float | None,
        callback: str,
        direction: Literal["rising", "falling", "crossing"] = "crossing",
    ) -> None:
        """Declare a limit, callback method name and direction of travel."""
        if direction not in ("rising", "falling", "crossing"):
            raise ValueError(
                f"direction must be 'rising', 'falling' or 'crossing', got {direction!r}"
            )
        self.state = state
        self.limit = self._limit(limit)
        self.callback = callback
        self.direction = direction

    @staticmethod
    def _limit(value):
        if value is None:
            return None
        value = float(value)
        if math.isnan(value):
            raise ValueError("Threshold limit cannot be NaN")
        return value

    def __set_name__(self, owner: type, name: str) -> None:
        """Register this threshold without modifying any parent class."""
        self.name = name
        self.event_key = f"_{name}_event"
        names = getattr(owner, "_continuous_thresholds", ())
        if name not in names:
            owner._continuous_thresholds = (*names, name)

    def __get__(self, agent, owner=None):
        """Read the current limit for this agent."""
        if agent is None:
            return self
        return vars(agent).get(self.name, self.limit)

    def __set__(self, agent, limit):
        """Change the limit and reschedule any pending crossing."""
        if limit is None:
            raise ValueError(
                "Assign a numeric limit or use infinity to disable the threshold"
            )
        vars(agent)[self.name] = self._limit(limit)
        if self.state.key in vars(agent):
            self._schedule(
                agent, self.state.__get__(agent), self.state._trajectory(agent)[2]
            )

    def _schedule(self, agent, value, rate, keep_due=False):
        event = vars(agent).get(self.event_key)
        if event is not None:
            if keep_due and event.time == agent.model.time:
                return
            event.cancel()
            del vars(agent)[self.event_key]

        limit = self.__get__(agent)
        if limit is None or rate == 0:
            return
        if self.direction != "crossing" and (rate > 0) != (self.direction == "rising"):
            return
        delay = (limit - value) / rate
        if delay > 0 and math.isfinite(agent.model.time + delay):
            vars(agent)[self.event_key] = agent.model.schedule_event(
                _fire, after=delay, function_args=[agent, self.name]
            )


def _fire(agent: Agent, name: str) -> None:
    """Anchor exactly at the limit before a callback can change the rate."""
    threshold = getattr(type(agent), name)
    del vars(agent)[threshold.event_key]
    if agent._removed:
        return
    state = threshold.state
    rate = state._trajectory(agent)[2]
    vars(agent)[state.key] = (threshold.__get__(agent), agent.model.time, rate)
    getattr(agent, threshold.callback)()
