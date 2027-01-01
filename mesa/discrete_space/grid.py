"""Grid-based cell space implementations with different connection patterns.

Provides several grid types for organizing cells:
- OrthogonalMooreGrid: 8 neighbors in 2D, (3^n)-1 in nD
- OrthogonalVonNeumannGrid: 4 neighbors in 2D, 2n in nD
- HexGrid: 6 neighbors in hexagonal pattern (2D only)

Each grid type supports optional wrapping (torus) and cell capacity limits.
Choose based on how movement and connectivity should work in your model -
Moore for unrestricted movement, Von Neumann for orthogonal-only movement,
or Hex for more uniform distances.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import product
from random import Random
from typing import TYPE_CHECKING, Any, Self, TypeVar

import numpy as np
from scipy.spatial import KDTree

from mesa.discrete_space.cell import Cell, Coordinate
from mesa.discrete_space.cell_collection import CellCollection
from mesa.discrete_space.discrete_space import DiscreteSpace
from mesa.exceptions import SpaceException
from mesa.utils import FLOAT_TYPES, INT_TYPES, normalize_count

if TYPE_CHECKING:
    from mesa.experimental.continuous_space import ContinuousSpace

T = TypeVar("T", bound="GridCell")


class GridCell(Cell):
    """A cell in a grid.

    Subclass this for a cell class of your own, and pass it to the grid as
    ``cell_klass``.
    """

    __slots__ = ["_directions"]  # built on first use from connections

    # How a grid maps cell coordinates to positions. Grid sets these on the class
    # it creates for its cells, so cells need no reference to their space.
    _mesa_scale = None
    _mesa_offset = None

    # The relative offsets of a grid's neighbors, its dimensions and whether it
    # wraps. Grid sets these on the cell class it creates. Cells use them to work
    # out which neighbor lies in which direction. Offsets is a tuple of offset
    # lists: one list, or, for a hex grid, one list per row parity.
    _mesa_offsets = None
    _mesa_dimensions = None
    _mesa_torus = False

    # The values of the empty layer, of which the grid itself has a read-only view
    _mesa_empty = None

    def __init__(
        self,
        coordinate: Coordinate,
        *,
        position: np.ndarray | None = None,
        capacity: int | None = None,
        random: Random | None = None,
    ) -> None:
        """Initialise the cell.

        Args:
            coordinate: coordinates of the cell
            position: physical coordinates of the cell. A grid leaves this out, and
                the cell then works out its center when it is needed.
            capacity: the capacity of the cell. If None, the capacity is infinite
            random: the random number generator to use

        """
        super().__init__(
            coordinate, position=position, capacity=capacity, random=random
        )
        self._directions: dict[Coordinate, Cell] | None = None

    @property
    def position(self) -> np.ndarray:
        """Get the physical position of the cell, which is its center.

        Returns:
            np.ndarray: Physical position of the cell
        """
        if self._position is None:
            # Computed on first use, so cellular automata never pay for it
            position = np.asarray(self.coordinate, dtype=float)
            position = (position + 0.5) * self._mesa_scale + self._mesa_offset
            position.flags.writeable = False
            self._position = position
        return self._position

    @property
    def directions(self) -> dict[Coordinate, Cell]:
        """Returns the neighbors of the cell, keyed by their direction.

        A direction is the offset from this cell to the neighbor, such as
        ``(0, 1)``. On a torus, the neighbor across the edge is included. A
        connection that is not one of the grid's offsets has no direction.

        The mapping is built on first use and rebuilt after the connections of
        this cell change.

        Raises:
            AttributeError: if the cell is not part of a grid.
        """
        if self._directions is None:
            self._directions = self._build_directions()
        return self._directions

    def _build_directions(self) -> dict[Coordinate, Cell]:
        offsets = self._mesa_offsets
        if offsets is None:
            raise AttributeError(
                "a cell only has directions once it is part of a grid."
            )
        coordinate = self.coordinate
        # hex grids have different offsets for even and odd rows
        offsets = (
            offsets[0] if len(offsets) == 1 else offsets[coordinate[1] % len(offsets)]
        )
        dimensions = self._mesa_dimensions
        torus = self._mesa_torus
        connections = self.connections

        directions = {}
        for offset in offsets:
            target = tuple(c + d for c, d in zip(coordinate, offset))
            if torus:
                target = tuple(t % n for t, n in zip(target, dimensions))
            neighbor = connections.get(target)
            if neighbor is not None:
                directions[offset] = neighbor
        return directions

    def __getstate__(self):
        """Return state of the cell, without the directions."""
        state = super().__getstate__()
        state[1]["_directions"] = None  # rebuilt on first use
        return state

    def _set_empty(self, value: bool) -> None:
        if self._mesa_empty is not None:
            self._mesa_empty[self.layer_index] = value

    def _clear_cache(self) -> None:
        """Also reset the directions, as they follow from the connections."""
        self._directions = None
        self._neighborhood_radius1 = None
        # Checked here as well, since this runs for every connection of a new grid
        if self._neighborhood_cache or self._cells_with_cache:
            super()._clear_cache()


class Grid(DiscreteSpace[T]):
    """Base class for all grid classes.

    See :class:`~mesa.discrete_space.discrete_space.DiscreteSpace` for the attributes that all
    discrete spaces share.

    Attributes:
        dimensions (Sequence[int]): the dimensions of the grid
        torus (bool): whether the grid is a torus
        _try_random (bool): whether to get empty cell be repeatedly trying random cell

    Notes:
        The width and height of a two-dimensional grid are accessible via
        ``width`` and ``height``. All dimensions are available via ``dimensions``.

    """

    @property
    def width(self) -> int:
        """Convenience access to the width of the grid."""
        return self.dimensions[0]

    @property
    def height(self) -> int:
        """Convenience access to the height of the grid."""
        return self.dimensions[1]

    _cell_base = GridCell
    _built_in_layers = frozenset({"empty"})

    # Number of random cells tried before select_random_empty_cell and
    # select_random_cell_with_capacity fall back to an O(n) scan.
    _MAX_RANDOM_PROBES: int = 50

    def __init__(
        self,
        dimensions: Sequence[int],
        *,
        torus: bool = False,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[T] = GridCell,
        cell_size: float | Sequence[float] = 1.0,
        origin: Sequence[float] | None = None,
    ) -> None:
        """Initialise the grid class.

        Args:
            dimensions: the dimensions of the space
            torus: whether the space wraps
            capacity: capacity of the grid cell
            random: a random number generator
            cell_klass: the class to use for the cells, GridCell or a subclass of it
            cell_size: the size of a cell, as one number or one per dimension. A 50
                by 50 grid with ``cell_size=2.0`` covers the same area as a
                continuous space of 100 by 100.
            origin: the position of the corner of cell (0, 0, ...), by default
                all zeros
        """
        super().__init__(capacity=capacity, random=random, cell_klass=cell_klass)
        self.torus = torus
        # A copy, so changing the caller's list later doesn't resize the grid
        self.dimensions = dimensions[:]
        self._try_random = True
        self._ndims = len(dimensions)
        self._validate_parameters()
        self._set_mapping(cell_size, origin)
        self._set_cell_constants()

        coordinates = product(*(range(dim) for dim in self.dimensions))

        self._cells = {
            coord: self.cell_klass(coord, capacity=self.capacity, random=self.random)
            for coord in coordinates
        }
        for coord, cell in self._cells.items():
            cell.layer_index = coord  # a layer has the dimensions of the grid
        self._celllist = list(self._cells.values())
        self._connect_cells()
        empty = self._protect_empty(np.ones(self._layer_shape, dtype=bool))
        self._attach_property_layer("empty", empty, read_only=True)

    @classmethod
    def covering(
        cls, space: ContinuousSpace, cell_size: float | Sequence[float], **kwargs
    ) -> Self:
        """Create a grid that covers a continuous space.

        The grid gets its bounds and its torus setting from the space, so the two
        always line up. You only choose the size of the cells::

            model.air = ContinuousSpace([[-50, 50], [0, 100]], torus=True, random=rng)
            model.ground = OrthogonalMooreGrid.covering(model.air, 2, random=rng)

        Args:
            space: the ContinuousSpace to cover. The grid doesn't refer to it later.
            cell_size: the size of a cell, as one number or one per dimension
            **kwargs: other arguments of the grid: capacity, random and cell_klass

        Raises:
            ValueError: if a whole number of cells doesn't fit the space exactly
        """
        with np.errstate(divide="ignore"):
            counts = space.size / np.array(cell_size)
        dimensions = np.rint(counts)
        # The tolerance is for a size such as 100 / 3
        whole = np.isclose(counts, dimensions, rtol=1e-9, atol=0)
        if not np.all(whole & (counts > 0) & np.isfinite(counts)):
            raise ValueError(
                f"A space of {' by '.join(f'{size:g}' for size in space.size)} can't "
                f"be divided into a whole number of cells of {cell_size}."
            )
        return cls(
            [int(n) for n in dimensions],
            torus=bool(space.torus),
            cell_size=space.size / dimensions,
            origin=space.dimensions[:, 0],
            **kwargs,
        )

    def _protect_empty(self, values: np.ndarray) -> np.ndarray:
        """Let only the cells change these values, and return a read-only view."""
        self.cell_klass._mesa_empty = values
        view = values.view()
        view.flags.writeable = False
        return view

    def _set_cell_constants(self) -> None:
        """Tell the cells what they need to know about the grid.

        This is set on the class of the cells, so they need no reference to their
        space.
        """
        cell_klass = self.cell_klass
        cell_klass._mesa_scale = self.cell_size
        cell_klass._mesa_offset = self.origin
        cell_klass._mesa_offsets = self._get_offsets()
        cell_klass._mesa_dimensions = tuple(self.dimensions)
        cell_klass._mesa_torus = self.torus

    @property
    def _layer_shape(self) -> tuple[int, ...]:
        return tuple(self.dimensions)

    def _set_mapping(
        self, cell_size: float | Sequence[float], origin: Sequence[float] | None
    ) -> None:
        """Store how cell coordinates map to positions.

        The mapping is a scale and an offset per dimension. Only ``Cell.position``
        and ``find_nearest_cell`` use it, so it can grow into an affine transform.
        """
        n = self._ndims
        if isinstance(cell_size, INT_TYPES + FLOAT_TYPES):
            cell_size = [cell_size] * n
        sizes = [float(normalize_count(size, "cell_size")) for size in cell_size]
        origins = [0.0] * n if origin is None else [float(o) for o in origin]
        if len(sizes) != n or len(origins) != n:
            raise ValueError(
                f"cell_size and origin must be a number or have one value for each of "
                f"the {n} dimensions."
            )
        if not all(math.isfinite(size) and size > 0 for size in sizes):
            raise ValueError("cell_size must be finite and positive.")
        if not all(math.isfinite(o) for o in origins):
            raise ValueError("origin must be finite.")
        # Plain floats keep find_nearest_cell fast for the handful of values involved
        self._mapping = (origins, sizes)
        self._cell_size = np.array(sizes)
        self._origin = np.array(origins)
        self._freeze_mapping()

    def _freeze_mapping(self) -> None:
        # Lookups use _mapping, so changing these in place would move cell centers
        # away from the cells that find_nearest_cell returns
        self._cell_size.flags.writeable = False
        self._origin.flags.writeable = False

    @property
    def cell_size(self) -> np.ndarray:
        """The size of a cell in each dimension (read-only)."""
        return self._cell_size

    @property
    def origin(self) -> np.ndarray:
        """The position of the corner of cell (0, 0, ...) (read-only)."""
        return self._origin

    def find_nearest_cell(self, position: np.ndarray) -> T:
        """Find the cell containing the given position.

        Args:
            position: Physical position [x, y]

        Returns:
            Cell: The cell containing the position

        Raises:
            ValueError: If position is outside grid bounds and not a torus

        Notes:
            A bounded grid includes its upper edge, like ``ContinuousSpace``: a
            position on it belongs to the last cell. Positions within a billionth
            of a cell of an edge count as on the next cell, so that rounding in
            a cell size such as ``1 / 49`` or ``100 / 11`` doesn't push them
            into the previous cell or out of the grid.
        """
        if isinstance(position, np.ndarray):
            position = position.tolist()
        origin, cell_size = self._mapping
        # Floor with a small tolerance so rounded edges land on the next cell;
        # plain floats are several times faster than numpy for a handful of values
        coord = [
            math.floor((p - o) / s + 1e-9)
            for p, o, s in zip(position, origin, cell_size, strict=True)
        ]

        # Handle torus wrapping
        if self.torus:
            coord = [c % d for c, d in zip(coord, self.dimensions)]
        else:
            for i, (c, d) in enumerate(zip(coord, self.dimensions)):
                if (
                    c == d
                    and abs(position[i] - (origin[i] + d * cell_size[i]))
                    <= 1e-9 * cell_size[i]
                ):
                    coord[i] = d - 1
                elif not 0 <= c < d:
                    raise ValueError(
                        f"Position {position} is outside grid bounds. "
                        f"Dimensions: {self.dimensions}"
                    )

        return self._cells[tuple(coord)]

    def _get_offsets(self) -> tuple[list[tuple[int, ...]], ...]:
        """Return the offsets from a cell to its neighbors.

        Returns a tuple with one list of offsets or, if the offsets depend on the
        row, one list per row parity (as in a hex grid).
        """
        raise NotImplementedError(  # pragma: no cover
            f"{type(self).__name__} does not implement _get_offsets()."
        )

    def _connect_cells(self) -> None:
        offsets = self.cell_klass._mesa_offsets
        connect = (
            self._connect_single_cell_2d
            if self._ndims == 2
            else self._connect_single_cell_nd
        )
        for cell in self.all_cells:
            cell_offsets = (
                offsets[0]
                if len(offsets) == 1
                else offsets[cell.coordinate[1] % len(offsets)]
            )
            connect(cell, cell_offsets)

    def _validate_parameters(self):
        if len(self.dimensions) == 0 or not all(
            isinstance(dim, INT_TYPES)
            and not isinstance(dim, bool | np.bool_)
            and dim > 0
            for dim in self.dimensions
        ):
            raise ValueError("Dimensions must be a list of positive integers.")
        # Store plain ints as a tuple, as DiscreteSpace does for capacity, so
        # NumPy integer dimensions behave exactly like Python ones downstream
        # and cannot be changed in place.
        self.dimensions = tuple(int(dim) for dim in self.dimensions)
        if not isinstance(self.torus, bool):
            raise TypeError("Torus must be a boolean.")

    def select_random_empty_cell(self) -> T:  # noqa
        # Use a heuristic: try random sampling first for performance (O(1))
        # Fast path: probe up to ``_MAX_RANDOM_PROBES`` random cells. Each probe is O(1).
        # If a fraction p of the cells is empty, all probes miss with probability
        # (1 - p) ** 50: about 0.5% at p = 10% and about 1e-5 at p = 20%. Grids that
        # are not nearly full therefore practically never pay for the O(n) fallback
        # below, which matters for models such as Schelling (~20% empty). On nearly
        # full grids the budget bounds the wasted work: one fallback scan costs about
        # as much as 10 to 30 probes on grids up to ~1e5 cells, so a handful of
        # probes is cheap compared to scanning but unbounded probing is not.
        # Smaller budgets speed up near-full grids but make the scan fire far too
        # often at p >= 10%, so do not lower this without re-running
        # benchmarks/grid_empty_cell_cutoff_benchmark.py and the model benchmarks.
        # This method is based on Agents.jl's random_empty() implementation. See
        # https://github.com/JuliaDynamics/Agents.jl/pull/541. For the discussion, see
        # https://github.com/mesa/mesa/issues/1052, https://github.com/mesa/mesa/pull/1565,
        # https://github.com/mesa/mesa/issues/3626 and https://github.com/mesa/mesa/issues/3999.
        random = self.random
        cells = self._celllist

        if self._try_random:
            # Limit attempts to avoid infinite loops on full grids
            for _ in range(self._MAX_RANDOM_PROBES):
                cell = random.choice(cells)
                if cell.is_empty:
                    return cell

        empty_layer = self.property_layers["empty"]
        empty_indices = np.flatnonzero(empty_layer)
        try:
            random_index = self.random.choice(empty_indices)
        except IndexError as e:
            raise SpaceException(
                f"{type(self).__name__} is completely full. No empty cells "
                "available. Cannot select a random empty cell."
            ) from e
        return self._cells[np.unravel_index(random_index, empty_layer.shape)]

    @property
    def empties(self) -> CellCollection[T]:
        """Return all empty cells in the grid."""
        celllist = self._celllist
        empty_indices = np.flatnonzero(self.property_layers["empty"])
        return CellCollection(
            {celllist[i]: celllist[i]._agents for i in empty_indices},
            random=self.random,
        )

    @property
    def cells_with_capacity(self) -> CellCollection[T]:
        """Return all cells that have available capacity (i.e. are not full).

        A cell is considered *available* if ``not cell.is_full``.

        This is meaningfully different from :attr:`~DiscreteSpace.empties`:
        ``empties`` only includes cells with **zero** agents. If a cell has
        ``capacity=5`` and currently holds 3 agents it is **not** empty, but it
        **is** still available. ``cells_with_capacity`` is therefore the correct
        API for models where agents share cells up to a finite limit.

        For cells with ``capacity=None`` (unlimited), every cell is always
        available regardless of how many agents it holds.

        Returns:
            CellCollection[T]: All cells where ``len(agents) < capacity``
            (or all cells when capacity is None).

        Example::

            # Place an agent in any non-full cell
            agent.move_to(grid.select_random_cell_with_capacity())

            # Count how many cells still have room
            len(list(grid.cells_with_capacity))
        """
        if self.capacity is None:
            return self.all_cells
        return self.all_cells.select(lambda cell: not cell.is_full)

    def select_random_cell_with_capacity(self) -> Cell:
        """Select a random cell that has remaining capacity.

        Raises:
            IndexError: If every cell in the grid is at full capacity.

        Example::

            # Safe placement that respects capacity limits
            free_cell = grid.select_random_cell_with_capacity()
            agent.move_to(free_cell)
        """
        random = self.random
        cells = self._celllist
        # Fast path: up to ``_MAX_RANDOM_PROBES`` random samples, O(1) average when
        # the grid is sparse.
        # Fallback: build explicit list, O(n) worst case (mirrors select_random_empty_cell
        # heuristic, see https://github.com/JuliaDynamics/Agents.jl/pull/541).

        if self._try_random:
            for _ in range(self._MAX_RANDOM_PROBES):
                cell = random.choice(cells)
                if not cell.is_full:
                    return cell

        available = list(self.cells_with_capacity)
        if not available:
            raise IndexError(
                "No available cells exist in the grid: all cells are at full capacity."
            )
        return random.choice(available)

    def _connect_single_cell_nd(self, cell: T, offsets: list[tuple[int, ...]]) -> None:
        coord = cell.coordinate

        for d_coord in offsets:
            n_coord = tuple(c + dc for c, dc in zip(coord, d_coord))
            if self.torus:
                n_coord = tuple(nc % d for nc, d in zip(n_coord, self.dimensions))
            if all(0 <= nc < d for nc, d in zip(n_coord, self.dimensions)):
                cell._connect_one_way(self._cells[n_coord])

    def _connect_single_cell_2d(self, cell: T, offsets: list[tuple[int, int]]) -> None:
        i, j = cell.coordinate
        height, width = self.dimensions

        for di, dj in offsets:
            ni, nj = (i + di, j + dj)
            if self.torus:
                ni, nj = ni % height, nj % width
            if 0 <= ni < height and 0 <= nj < width:
                cell._connect_one_way(self._cells[ni, nj])

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the grid, and what its cells need to know about it."""
        super().__setstate__(state)
        # The view is restored as an array of its own
        empty = self._protect_empty(np.array(self.property_layers["empty"]))
        self._replace_layers({"empty": empty})
        self._freeze_mapping()  # pickling doesn't keep arrays read-only
        self._set_cell_constants()


class OrthogonalMooreGrid(Grid[T]):
    """Grid where cells are connected to their 8 neighbors.

    Example for two dimensions:
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1),
    ]
    """

    def _get_offsets(self) -> tuple[list[tuple[int, ...]], ...]:
        if self._ndims == 2:
            # fmt: off
            offsets = [
                (-1, -1), (-1, 0), (-1, 1),
                ( 0, -1),          ( 0, 1),
                ( 1, -1), ( 1, 0), ( 1, 1),
            ]
            # fmt: on
        else:
            offsets = list(product([-1, 0, 1], repeat=self._ndims))
            offsets.remove((0,) * self._ndims)  # Remove the central cell
        return (offsets,)


class OrthogonalVonNeumannGrid(Grid[T]):
    """Grid where cells are connected to their 4 neighbors.

    Example for two dimensions:
    directions = [
                (0, -1),
        (-1, 0),         ( 1, 0),
                (0,  1),
    ]
    """

    def _get_offsets(self) -> tuple[list[tuple[int, ...]], ...]:
        if self._ndims == 2:
            # fmt: off
            offsets = [
                        (-1, 0),
                (0, -1),         (0, 1),
                        ( 1, 0),
            ]
            # fmt: on
            return (offsets,)

        offsets: list[tuple[int, ...]] = []
        for dim in range(self._ndims):
            # Move one step in each direction for the current dimension
            for delta in [-1, 1]:
                offset = [0] * self._ndims
                offset[dim] = delta
                offsets.append(tuple(offset))
        return (offsets,)


class HexGrid(Grid[T]):
    """A Grid with hexagonal tilling of the space.

    Functions according to even-r rules.
    See https://www.redblobgames.com/grids/hexagons/#neighbors-offset for more.

    Note:
        When torus=True, both width and height must be even.

    Raises:
        ValueError: If torus=True and either width or height is odd.
    """

    def __init__(
        self,
        dimensions: Sequence[int],
        *,
        torus: bool = False,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[T] = GridCell,
    ) -> None:
        """Initialize the hex grid.

        Args:
            dimensions: the dimensions of the space
            torus: whether the space wraps
            capacity: capacity of the grid cell
            random: a random number generator
            cell_klass: the class to use for the cells, GridCell or a subclass of it
        """
        super().__init__(
            dimensions=dimensions,
            torus=torus,
            capacity=capacity,
            random=random,
            cell_klass=cell_klass,
        )
        self._init_hex_geometry()

    def _init_hex_geometry(self) -> None:
        """Calculate physical positions for all cells and build KD-Tree.

        Refer https://www.redblobgames.com/grids/hexagons/#hex-to-pixel for more detail
        """
        size = 1.0
        # even-r: even rows are shifted right, matching _connect_cells_2d
        positions = np.array(
            [
                (size * math.sqrt(3) * (col + 0.5 * ((row + 1) % 2)), size * 1.5 * row)
                for col, row in self._cells
            ]
        )
        positions.flags.writeable = False
        for cell, position in zip(self._cells.values(), positions):
            cell._position = position
        self._kdtree_coords = list(self._cells)

        # On a torus, the nearest cell may lie across an edge, so the tree must be periodic.
        boxsize = (self.dimensions[0] * math.sqrt(3), self.dimensions[1] * 1.5)
        self._kdtree = KDTree(positions, boxsize=boxsize if self.torus else None)

    def find_nearest_cell(self, position: np.ndarray) -> T:
        """Find the hex cell at the given position.

        Raises:
            ValueError: If position is outside grid bounds and not a torus
        """
        position = np.asarray(position)

        # Physical extents of the hex layout: cell centers are spaced
        # sqrt(3) apart horizontally and 1.5 apart vertically (see
        # _init_hex_geometry), matching the torus wrapping below.
        cell_sizes = (math.sqrt(3), 1.5)
        extents = (
            self.dimensions[0] * cell_sizes[0],
            self.dimensions[1] * cell_sizes[1],
        )

        if self.torus:
            position = np.array([position[0] % extents[0], position[1] % extents[1]])
        else:
            # Cell centers start at y = 0 and, on odd rows, x = 0, so the
            # hexagons reach half a cell width left (only if there is an odd
            # row) and one radius below and above the layout.
            lower = (
                0.0 if self.dimensions[1] == 1 else -cell_sizes[0] / 2,
                -1.0,
            )
            upper = (extents[0], extents[1] - cell_sizes[1] + 1.0)
            for value, low, high, size in zip(
                position, lower, upper, cell_sizes, strict=True
            ):
                # Like Grid.find_nearest_cell, a position within a
                # billionth of a cell past an edge counts as on it.
                tolerance = 1e-9 * size
                if value < low - tolerance or value > high + tolerance:
                    raise ValueError(
                        f"Position {position.tolist()} is outside grid bounds. "
                        f"Dimensions: {self.dimensions}"
                    )

        _, index = self._kdtree.query(position)
        coord = self._kdtree_coords[index]
        return self._cells[coord]

    def _get_offsets(self) -> tuple[list[tuple[int, ...]], ...]:
        # fmt: off
        odd_offsets = [
                        (-1, -1), (0, -1),
                    ( -1, 0),        ( 1, 0),
                        ( -1, 1), (0, 1),
                ]
        even_offsets = [
                        (0, -1), (1, -1),
                    ( -1, 0),       ( 1, 0),
                        ( 0, 1), ( 1, 1),
                ]
        # fmt: on
        # indexed by the parity of the row, coordinate[1]
        return (even_offsets, odd_offsets)

    def _validate_parameters(self):
        super()._validate_parameters()
        if len(self.dimensions) != 2:
            raise ValueError("HexGrid must have exactly 2 dimensions.")
        if self.torus and (self.width % 2 != 0 or self.height % 2 != 0):
            raise ValueError(
                "HexGrid with torus=True requires both width and height to be even."
            )
