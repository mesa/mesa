"""Abstract base class for visualization backends in Mesa.

This module provides the foundational interface for implementing various
visualization backends for Mesa agent-based models.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap

import mesa
from mesa.discrete_space import (
    DiscreteSpace,
    OrthogonalMooreGrid,
    OrthogonalVonNeumannGrid,
)
from mesa.utils import NUMPY_NUMBER_TYPES, convert_numpy_scalar

if TYPE_CHECKING:
    from mesa.visualization.components import PropertyLayerStyle

OrthogonalGrid = OrthogonalMooreGrid | OrthogonalVonNeumannGrid
HexGrid = mesa.discrete_space.HexGrid
Network = mesa.discrete_space.Network
VoronoiGrid = mesa.discrete_space.VoronoiGrid

# Vega's names for the shapes Matplotlib also has, so a portrayal can use either.
_VEGA_MARKERS = {
    "circle": "o",
    "square": "s",
    "diamond": "D",
    "cross": "P",
    "triangle": "^",
    "triangle-up": "^",
    "triangle-down": "v",
    "triangle-left": "<",
    "triangle-right": ">",
}


def get_marker(marker):
    """Return the Matplotlib marker for a Vega shape name, and any other marker unchanged.

    Both backends read markers through it, so either name draws the same shape.

    Args:
        marker: A Matplotlib marker or one of Vega's shape names, such as "triangle-up".
    """
    return _VEGA_MARKERS.get(marker, marker) if isinstance(marker, str) else marker


def get_colormap(colormap: str | list | Colormap, name: str) -> Colormap:
    """Return the Matplotlib colormap for a colormap name, a Colormap or a list of colors.

    Both backends take their colors from it, so a colormap looks the same in each.

    Args:
        colormap: A Matplotlib colormap name, a Colormap, or a list of colors.
        name: The name for a colormap made from a list of colors.
    """
    if isinstance(colormap, list):
        return LinearSegmentedColormap.from_list(name, colormap)
    return colormaps.get_cmap(colormap)


class AbstractRenderer(ABC):
    """Abstract base class for visualization backends.

    This class defines the interface for rendering Mesa spaces and agents.
    For details on the methods checkout specific backend implementations.
    """

    def __init__(self, space_drawer):
        """Initialize the renderer.

        Args:
            space_drawer: Object responsible for drawing space elements. Checkout `SpaceDrawer`
            for more details on the detailed implementations of the drawing functions.
        """
        self.space_drawer = space_drawer
        self._canvas = None

    @staticmethod
    def _get_value_range(
        data: np.ndarray, portrayal: "PropertyLayerStyle"
    ) -> tuple[float, float]:
        """Return explicit limits or finite-data extrema, defaulting to 0 and 1.

        Args:
            data: Property-layer values.
            portrayal: Layer style with optional vmin and vmax overrides.

        Returns:
            The lower and upper normalization limits.
        """
        return AbstractRenderer._resolve_value_range(
            data, portrayal.vmin, portrayal.vmax
        )

    @staticmethod
    def _resolve_value_range(
        data: np.ndarray, vmin: float | None = None, vmax: float | None = None
    ) -> tuple[float, float]:
        """Fill in a missing vmin or vmax from the data so that vmin <= vmax.

        A bound left out takes the extreme of the finite data, or 0 and 1 without
        any. If a single given bound would collapse or reverse the range,
        place the missing bound one unit away so colors saturate at the given end.

        Args:
            data: Values to be colored. NaN and infinity are ignored.
            vmin: Given lower bound, or None.
            vmax: Given upper bound, or None.

        Returns:
            The lower and upper normalization limits.
        """
        # Plain Python numbers, so that adding or taking 1 can't overflow
        if isinstance(vmin, NUMPY_NUMBER_TYPES):
            vmin = convert_numpy_scalar(vmin)
        if isinstance(vmax, NUMPY_NUMBER_TYPES):
            vmax = convert_numpy_scalar(vmax)

        finite_mask = np.isfinite(data)
        finite_data = data if finite_mask.all() else data[finite_mask]

        lower = finite_data.min().item() if finite_data.size else 0.0
        upper = finite_data.max().item() if finite_data.size else 1.0
        if vmin is None:
            if vmax is None:
                return lower, upper
            return (vmax - 1 if lower >= vmax else lower), vmax
        if vmax is None:
            return vmin, (vmin + 1 if upper <= vmin else upper)
        return vmin, vmax

    @staticmethod
    def _get_layer_shape(space) -> tuple[int, ...]:
        """Return the shape of the property layers that can be drawn for this space."""
        if isinstance(space, OrthogonalGrid | HexGrid):
            return (space.width, space.height)
        return (len(space.all_cells),)

    def _get_cell_polygons(self) -> list:
        """Return the vertices of each cell, in the order of a raveled layer."""
        if isinstance(self.space_drawer.space, HexGrid):
            return self.space_drawer.hexagons
        return [cell.polygon for cell in self.space_drawer.space.all_cells]

    def _get_agent_pos(self, agent, space):
        """Get agent position based on space type."""
        if isinstance(space, DiscreteSpace):
            cell = space._cell_of(agent)
            # Orthogonal grids are drawn in cell coordinates
            if isinstance(space, OrthogonalGrid):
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

        viz_dims = getattr(self.space_drawer, "viz_dims", None)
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

    @abstractmethod
    def initialize_canvas(self):
        """Set up the drawing canvas."""

    @abstractmethod
    def draw_structure(self, **kwargs):
        """Draw the space structure.

        Args:
            **kwargs: Structure drawing configuration options.
        """

    @abstractmethod
    def collect_agent_data(self, space, agent_portrayal, default_size=None):
        """Collect plotting data for all agents in the space.

        Args:
            space: The Mesa space containing agents.
            agent_portrayal (Callable): Function that returns AgentPortrayalStyle for each agent.
            default_size (float, optional): Default marker size if not specified in portrayal.

        Returns:
            dict: Dictionary containing agent plotting data arrays with keys:
        """

    @abstractmethod
    def draw_agents(self, arguments, **kwargs):
        """Drawing agents on space.

        Args:
            arguments (dict): Dictionary containing agent data.
            **kwargs: Additional drawing configuration options.
        """

    @abstractmethod
    def draw_property_layer(self, space, property_layers, property_layer_portrayal):
        """Draw property layers on the visualization.

        Args:
            space: The model's space object.
            property_layers (dict): Dictionary of property layers to visualize.
            property_layer_portrayal (Callable): Function that returns PropertyLayerStyle.
        """
