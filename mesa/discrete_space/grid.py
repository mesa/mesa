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
from itertools import chain, product
from random import Random
from typing import TYPE_CHECKING, Any, Self, TypeVar

import numpy as np
from scipy.spatial import KDTree

from mesa.discrete_space import Cell, DiscreteSpace
from mesa.discrete_space.cell_collection import CellCollection
from mesa.exceptions import SpaceException
from mesa.utils import FLOAT_TYPES, INT_TYPES, normalize_count

if TYPE_CHECKING:
    from mesa.experimental.continuous_space import ContinuousSpace

T = TypeVar("T", bound=Cell)


def _new_gridcell(base):
    """Allocate a Cell without rerunning its constructor during restoration."""
    return base.__new__(base)


def pickle_gridcell(obj):
    """Reduce a GridCell for pickle or deepcopy without a global registration."""
    # Restore state after memoizing the cell so agent references reuse it.
    return _new_gridcell, (obj.__class__.__bases__[0],), obj.__getstate__()


def unpickle_gridcell(parent, fields):
    """Helper function for unpickling GridCell instances from older pickles.

    The cell is restored as an instance of ``parent``, the base cell class of the
    grid. ``Grid.__setstate__`` then moves all restored cells to a single, freshly
    created GridCell class and re-attaches the property_layer accessors to it.
    """
    instance = _new_gridcell(parent)

    # __getstate__ returns a (dict, slots) tuple. The slots part holds Cell's own
    # attributes; the dict part is only non-empty for a user-supplied cell class
    # without __slots__, whose instance attributes would otherwise be lost.
    if fields[0]:
        instance.__dict__.update(fields[0])
    for k, v in fields[1].items():
        setattr(instance, k, v)

    return instance


class Grid(DiscreteSpace[T]):
    """Base class for all grid classes.

    Attributes:
        dimensions (Sequence[int]): the dimensions of the grid
        torus (bool): whether the grid is a torus
        capacity (int): the capacity of a grid cell
        random (Random): the random number generator
        _try_random (bool): whether to get empty cell be repeatedly trying random cell

    Notes:
        width and height are accessible via property_layers, higher dimensions can be retrieved via dimensions

    """

    @property
    def width(self) -> int:
        """Convenience access to the width of the grid."""
        return self.dimensions[0]

    @property
    def height(self) -> int:
        """Convenience access to the height of the grid."""
        return self.dimensions[1]

    # Number of random cells tried before select_random_empty_cell and
    # select_random_cell_with_capacity fall back to an O(n) scan.
    _MAX_RANDOM_PROBES: int = 50

    def __init__(
        self,
        dimensions: Sequence[int],
        torus: bool = False,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[T] = Cell,
        cell_size: float | Sequence[float] = 1.0,
        origin: Sequence[float] | None = None,
    ) -> None:
        """Initialise the grid class.

        Args:
            dimensions: the dimensions of the space
            torus: whether the space wraps
            capacity: capacity of the grid cell
            random: a random number generator
            cell_klass: the base class to use for the cells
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
        self.cell_klass = self._create_cell_class(self.cell_klass)
        self.property_layers: dict[str, np.ndarray] = {}
        # Track which property layers are read-only so the constraint survives
        # pickling and deepcopy (see __getstate__/__setstate__).
        self._read_only_layers: set[str] = set()

        coordinates = product(*(range(dim) for dim in self.dimensions))

        self._cells = {
            coord: self.cell_klass(coord, capacity=self.capacity, random=self.random)
            for coord in coordinates
        }
        self._celllist = list(self._cells.values())
        self._connect_cells()
        self.create_property_layer("empty", default_value=True, dtype=bool)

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

    def _create_cell_class(self, base: type[T]) -> type[T]:
        """Create the cell class for this grid.

        The class carries what cells need to know about the grid, so cells need
        no reference to their space. A class-local reducer avoids copyreg
        retaining the class and its layers.
        """
        return type(
            "GridCell",
            (base,),
            {
                "property_layers": set(),
                "__slots__": (),
                "_mesa_scale": self.cell_size,
                "_mesa_offset": self.origin,
                "_mesa_offsets": self._get_offsets(),
                "_mesa_dimensions": tuple(self.dimensions),
                "_mesa_torus": self.torus,
                "__reduce__": pickle_gridcell,
            },
        )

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

    def create_property_layer(
        self,
        name: str,
        default_value=0.0,
        dtype=float,
        read_only: bool = False,
    ) -> np.ndarray:
        """Create a property layer array and attach it to cells.

        Warning:
        Do not reassign `grid.name` directly — this will detach it from
        `property_layers` and break cell-level access. Use in-place operations.

            grid.sugar[:] = 0    # correct
            grid.sugar = array   # wrong — breaks cell access

        Only grid and cell-class attributes are checked for collisions; a layer
        with the same name as an attribute stored in a custom cell's
        ``__dict__`` will shadow it until the layer is removed.
        """
        array = np.full(self.dimensions, default_value, dtype=dtype)
        self._attach_property_layer(name, array, read_only=read_only)
        return array

    def add_property_layer(
        self, name: str, array: np.ndarray, read_only: bool = False
    ) -> None:
        """Attach an existing array as a property layer.  Shape must match `self.dimensions`.

        Warning:
        Do not reassign `grid.name` directly — this will detach it from
        `property_layers` and break cell-level access. Use in-place operations.

            grid.sugar[:] = 0    # correct
            grid.sugar = array   # wrong — breaks cell access

        Only grid and cell-class attributes are checked for collisions; a layer
        with the same name as an attribute stored in a custom cell's
        ``__dict__`` will shadow it until the layer is removed.
        """
        if tuple(array.shape) != tuple(self.dimensions):
            raise ValueError(
                f"Array shape {array.shape} does not match grid dimensions {self.dimensions}."
            )
        self._attach_property_layer(name, array, read_only=read_only)

    def remove_property_layer(self, name: str) -> None:
        """Remove a property_layer and its grid and cell attributes.

        Args:
            name: property_layer name.

        Raises:
            ValueError: If attempting to remove the built-in 'empty' property layer.
            KeyError: If no property layer with the given name exists.
        """
        if name == "empty":
            raise ValueError("Cannot remove the built-in 'empty' property layer.")
        if name not in self.property_layers:
            raise KeyError(f"No property_layer named '{name}'.")
        del self.property_layers[name]
        delattr(self, name)
        delattr(self.cell_klass, name)
        self.cell_klass.property_layers.discard(name)
        self._read_only_layers.discard(name)

    def _attach_property_layer(
        self, name: str, array: np.ndarray, read_only: bool = False
    ) -> None:
        if name in self.property_layers:
            raise ValueError(f"property_layer '{name}' already exists.")

        if name in self.__dict__ or any(name in c.__dict__ for c in type(self).__mro__):
            raise ValueError(
                f"property_layer '{name}' conflicts with an existing Grid attribute."
            )

        # Attaching a layer installs an accessor on cell_klass via setattr, so any
        # name already defined on that class would be silently shadowed. Walking
        # __mro__ __dict__ covers @property accessors, methods, plain class vars,
        # and __slots__ members alike (a slot is a member_descriptor living in the
        # class __dict__). "empty" is exempt: Grid.__init__ itself installs it as
        # a property layer backing Cell.empty.
        cell_attrs = set(
            chain.from_iterable(c.__dict__ for c in self.cell_klass.__mro__)
        )
        if name != "empty" and name in cell_attrs:
            raise ValueError(
                f"property_layer '{name}' conflicts with an existing "
                f"{self.cell_klass.__name__} attribute."
            )
        self.property_layers[name] = array
        setattr(self, name, array)

        def getter(self_cell):
            return array[self_cell.coordinate]

        def setter(self_cell, value):
            array[self_cell.coordinate] = value

        accessor = (
            property(getter, doc=f"property_layer '{name}'")
            if read_only
            else property(getter, setter, doc=f"property_layer '{name}'")
        )
        setattr(self.cell_klass, name, accessor)
        self.cell_klass.property_layers.add(name)
        if read_only:
            self._read_only_layers.add(name)

    def get_neighborhood_mask(
        self, coordinate, include_center: bool = True, radius: int = 1
    ) -> np.ndarray:
        """Return a boolean mask shaped like ``self.dimensions`` for a neighborhood."""
        cell = self._cells[coordinate]
        neighborhood = cell.get_neighborhood(
            include_center=include_center, radius=radius
        )
        mask = np.zeros(self.dimensions, dtype=bool)
        for c in neighborhood:
            mask[c.coordinate] = True
        return mask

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
            of a cell of the edge count as on it, so that rounding in a cell size
            such as ``1 / 49`` doesn't push the edge out of the grid.
        """
        if isinstance(position, np.ndarray):
            position = position.tolist()
        origin, cell_size = self._mapping
        # Floor to get cell coordinate; plain floats are several times faster than
        # numpy for the handful of values involved
        coord = [
            math.floor((p - o) / s)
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
        if not all(
            isinstance(dim, INT_TYPES)
            and not isinstance(dim, bool | np.bool_)
            and dim > 0
            for dim in self.dimensions
        ):
            raise ValueError("Dimensions must be a list of positive integers.")
        # Store plain ints, as DiscreteSpace does for capacity, so NumPy
        # integer dimensions behave exactly like Python ones downstream.
        self.dimensions = [int(dim) for dim in self.dimensions]
        if not isinstance(self.torus, bool):
            raise TypeError("Torus must be a boolean.")

    def add_cell(self, cell: T):
        """Not supported: a grid has a fixed set of cells.

        Raises:
            TypeError: always. Use a Network or VoronoiGrid if you need to add
                or remove cells.
        """
        raise TypeError(
            f"{type(self).__name__} does not support add_cell: a grid has a fixed "
            "set of cells. Use a Network or VoronoiGrid if you need to add or "
            "remove cells."
        )

    def remove_cell(self, cell: T):
        """Not supported: a grid has a fixed set of cells.

        Raises:
            TypeError: always. Use a Network or VoronoiGrid if you need to add
                or remove cells.
        """
        raise TypeError(
            f"{type(self).__name__} does not support remove_cell: a grid has a fixed "
            "set of cells. Use a Network or VoronoiGrid if you need to add or "
            "remove cells."
        )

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
                cell.connect(self._cells[n_coord])

    def _connect_single_cell_2d(self, cell: T, offsets: list[tuple[int, int]]) -> None:
        i, j = cell.coordinate
        height, width = self.dimensions

        for di, dj in offsets:
            ni, nj = (i + di, j + dj)
            if self.torus:
                ni, nj = ni % height, nj % width
            if 0 <= ni < height and 0 <= nj < width:
                cell.connect(self._cells[ni, nj])

    def __getstate__(self) -> dict[str, Any]:
        """Custom __getstate__ for handling dynamic GridCell class and property_layer accessors."""
        state = dict(super().__getstate__())
        # GridCell is created dynamically, so it cannot be pickled by reference. Store
        # its base class instead; __setstate__ recreates GridCell from it.
        state["cell_klass"] = self.cell_klass.__bases__[0]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and re-attach property_layer accessors to the cell class.

        Cells are restored as instances of the base cell class, so a single
        GridCell class is recreated here, exactly as in
        ``__init__``, and all cells are moved to it before the accessors are
        attached. Read-only layers (tracked in ``_read_only_layers``) are restored
        without a setter so the read-only constraint survives the round trip.
        """
        super().__setstate__(state)
        self._freeze_mapping()  # pickling doesn't keep arrays read-only
        base_klass = self.cell_klass
        self.cell_klass = self._create_cell_class(base_klass)
        for cell in self._cells.values():
            # cells of other classes added at runtime are left untouched
            if type(cell) is base_klass:
                cell.__class__ = self.cell_klass

        # Older pickles may predate _read_only_layers; default to no read-only layers.
        read_only_layers = getattr(self, "_read_only_layers", set())
        self._read_only_layers = read_only_layers
        for name, array in self.property_layers.items():
            if name in read_only_layers:
                accessor = property(
                    lambda self_cell, a=array: a[self_cell.coordinate],
                    doc=f"property_layer '{name}'",
                )
            else:
                accessor = property(
                    lambda self_cell, a=array: a[self_cell.coordinate],
                    lambda self_cell, v, a=array: a.__setitem__(
                        self_cell.coordinate, v
                    ),
                    doc=f"property_layer '{name}'",
                )
            setattr(self.cell_klass, name, accessor)
            self.cell_klass.property_layers.add(name)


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
        torus: bool = False,
        capacity: int | None = None,
        random: Random | None = None,
        cell_klass: type[T] = Cell,
    ) -> None:
        """Initialize the hex grid.

        Args:
            dimensions: the dimensions of the space
            torus: whether the space wraps
            capacity: capacity of the grid cell
            random: a random number generator
            cell_klass: the base class to use for the cells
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
