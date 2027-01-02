"""Snapshots of a space, so that a page draws it without reading the model.

They are two states: the agents, with one row for each of them, and the property
layers, with one row for each cell. ``SolaraViz`` records both with a normal
``Recorder``, like the states that its plots show. So the space and the plots show the
same moment.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from mesa.discrete_space import (
    DiscreteSpace,
    Network,
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
)
from mesa.experimental.data_collection.state import _AttributeState


def get_agent_position(agent, space, viz_dims=None) -> tuple[float, float]:
    """Return where to draw an agent, for all types of spaces."""
    if isinstance(space, DiscreteSpace):
        cell = space._cell_of(agent)
        # Orthogonal grids are drawn in cell coordinates
        if isinstance(space, OrthogonalMooreGrid | OrthogonalVonNeumannGrid):
            return cell.coordinate
        return cell.position

    position_of = getattr(space, "_position_of", None)
    pos = None if position_of is None else position_of(agent)
    if pos is None:
        pos = agent.position
    if len(pos) < 2:
        raise ValueError(
            "Continuous space visualization requires at least 2 dimensions"
        )

    if (
        isinstance(viz_dims, tuple)
        and len(viz_dims) == 2
        and all(isinstance(dim, int) for dim in viz_dims)
    ):
        i, j = viz_dims
    else:
        i, j = (0, 1)

    try:
        return pos[i], pos[j]
    except IndexError as err:
        raise ValueError(
            "Agent position does not have enough dimensions for the selected "
            "visualization projection"
        ) from err


class AgentRow(SimpleNamespace):
    """An agent in a snapshot, which a portrayal gets instead of the agent itself."""

    def __getattr__(self, name):
        """Explain how to get an attribute that isn't in the snapshot."""
        raise AttributeError(
            f"The snapshot of this agent has no {name!r}, only {', '.join(vars(self))}. "
            "If the agent has this attribute, add it to the attributes in setup_agents, "
            f"for example setup_agents(agent_portrayal, [{name!r}])."
        )


class DrawnAgents(_AttributeState):
    """The agents in a space: where to draw them, their class, and some attributes.

    Args:
        name: the name of the state
        space: the space with the agents
        attributes: the names of the attributes. ``_missing`` has the names of those
            that an agent doesn't have, because their value is None in the snapshot.
        viz_dims: the two dimensions to draw of a continuous space
    """

    def __init__(self, name, space, attributes: list[str], viz_dims=None):
        """Initialize the state."""
        types = {"x": float, "y": float, "agent_type": str, "_missing": str}
        super().__init__(name, fields=[*types, *attributes], schema=types)
        self.space = space
        self.attributes = attributes
        self.viz_dims = viz_dims
        self._first_schema = self.schema

    def take_snapshot(self, time):
        """Return a snapshot, with the types that the attributes have now."""
        # Snapshots are drawn one by one, so an attribute can be 0 first and 0.5 later
        self._set_schema(self._first_schema, "the space view")
        return super().take_snapshot(time)

    def _collect_columns(self):
        rows = []
        for agent in self.space.agents:
            position = get_agent_position(agent, self.space, self.viz_dims)
            values = [getattr(agent, name, None) for name in self.attributes]
            missing = [
                name
                for name, value in zip(self.attributes, values)
                if value is None and not hasattr(agent, name)
            ]
            rows.append((*position, type(agent).__name__, " ".join(missing), *values))
        if not rows:
            return dict.fromkeys(self.columns, ())
        return dict(zip(self.columns, zip(*rows)))


class DrawnLayers:
    """The property layers of a space. For a network, also where its nodes are.

    This isn't a ``BaseState``, because layers can be added and removed during a run.

    Args:
        name: the name of the state
        space: the space with the layers
    """

    def __init__(self, name, space):
        """Initialize the state."""
        self.name = name
        self.space = space

    @property
    def schema(self) -> pa.Schema:
        """The types of the columns, without ``time``."""
        return self.take_snapshot(0.0).schema.remove(0)

    def take_snapshot(self, time) -> pa.RecordBatch:
        """Return a snapshot of the layers that the space has now."""
        columns = {
            f"layer {name}": layer.flatten()  # a copy, because the model changes it
            for name, layer in self.space.property_layers.items()
            if layer.dtype.kind in "biuf"  # the others can't be drawn
        }
        if isinstance(self.space, Network):
            positions = [cell.position for cell in self.space.all_cells]
            columns["x"], columns["y"] = np.reshape(positions, (-1, 2)).T
        times = np.full(len(self.space.all_cells), time, dtype=float)
        return pa.RecordBatch.from_pydict({"time": times, **columns})

    def read(self, snapshot) -> dict[str, np.ndarray]:
        """Return the layers in a snapshot, in the shape that they have in the space."""
        layers = {}
        for name, layer in self.space.property_layers.items():
            if f"layer {name}" in snapshot.schema.names:
                values = snapshot[f"layer {name}"].to_numpy(zero_copy_only=False)
                # A network can have had another number of nodes
                layers[name] = (
                    values if layer.ndim == 1 else values.reshape(layer.shape)
                )
        return layers

    def close(self):
        """Do nothing, but a state needs this method."""
