"""Property layers for all discrete spaces.

A property layer is a NumPy array that holds a number or a boolean for every cell of a
space. The layer index of a cell says where its values are in the array, so
``cell.sugar`` reads and writes ``space.sugar[cell.layer_index]``.

This module is for internal use. Users create layers with the methods of a space.
"""

from __future__ import annotations

from itertools import chain
from typing import Any, ClassVar
from weakref import WeakSet

import numpy as np

from mesa.exceptions import SpaceException


def _new_cell(base):
    """Allocate a cell without running its constructor, to restore it."""
    return base.__new__(base)


def _check_default_value(name: str, default_value: Any, dtype: np.dtype) -> None:
    """Raise a ValueError if a layer can't hold its default value.

    NumPy itself turns 2.7 into 2, and nan into some integer, without an error.
    """
    message = f"The default value {default_value!r} of '{name}' doesn't fit in {dtype}."
    try:
        with np.errstate(invalid="ignore"):
            stored = np.full((), default_value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(message) from e
    # A float is rounded to the precision of the layer, which is fine
    if dtype.kind in "biu" and stored != default_value:
        raise ValueError(message)


def _reduce_cell(cell):
    """Reduce a cell for pickle or deepcopy.

    The class of the cell belongs to one space and can't be imported, so the cell
    is restored as an instance of the class it is based on. The space then moves
    its cells to a new class of its own, see ``DiscreteSpace.__setstate__``.
    """
    # Restore state after memoizing the cell so agent references reuse it.
    return _new_cell, (type(cell).__bases__[0],), cell.__getstate__()


class PropertyLayersMixin:
    """Gives a discrete space its property layers.

    Each space has its own class for its cells, a subclass of the class the user
    passes. The accessors of the layers are set on that class, so a cell needs no
    reference to its space and layers of different spaces don't mix.

    A space that uses this sets ``cell_klass`` with ``_create_cell_class``, and
    gives the shape of its layers with ``_layer_shape``.

    Attributes:
        property_layers (dict[str, np.ndarray]): the property layers by name
    """

    # Layers the space itself makes, which can't be removed. Such a layer may
    # replace an attribute of the cell class.
    _built_in_layers: ClassVar[frozenset[str]] = frozenset()

    _cells: dict[Any, Any]
    cell_klass: type
    property_layers: dict[str, np.ndarray]
    # Tracked separately, so it survives pickling and deepcopy
    _read_only_layers: set[str]
    # The value that a new cell gets, for the layers that have one
    _layer_defaults: dict[str, Any]

    @property
    def _layer_shape(self) -> tuple[int, ...]:
        """The shape of a property layer of this space."""
        raise NotImplementedError

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, but don't let another array replace a layer.

        The cells would still use the old array. In-place operators such as ``+=``
        assign the same array again, so those work.
        """
        layer = self.__dict__.get("property_layers", {}).get(name)
        if layer is not None and value is not layer:
            raise AttributeError(
                f"Another array can't take the place of the property layer '{name}'. "
                f"Use {name}[:] = ... to give the cells new values."
            )
        super().__setattr__(name, value)

    @staticmethod
    def _create_cell_class(base: type) -> type:
        """Create the class for the cells of one space, based on the given class.

        It has no slots of its own, so an existing cell can be moved to it by
        setting its ``__class__``.
        """
        return type(
            base.__name__,
            (base,),
            {
                "__slots__": (),
                "__module__": base.__module__,
                "__qualname__": base.__qualname__,
                "__doc__": base.__doc__,
                # On the class rather than in copyreg, which would keep the
                # class and its layers in memory
                "__reduce__": _reduce_cell,
                "property_layers": set(),
                "_cells_with_cache": WeakSet(),
            },
        )

    def create_property_layer(
        self,
        name: str,
        *,
        default_value=0.0,
        dtype=float,
        read_only: bool = False,
    ) -> np.ndarray:
        """Create a property layer array and attach it to cells.

        A layer holds numbers or booleans. For categories, use an ``IntEnum`` and
        ``dtype=int``. Other values, such as text or an agent, can be an attribute of
        a cell class of your own.

        The value of a cell is at ``array[cell.layer_index]``. A cell that is added
        to a ``Network`` later gets the default value as well.

        Change the values of the array to change those of the cells. Another array
        can't take its place.

            space.sugar[:] = 0          # correct
            space.sugar[:] = new_array  # correct, copies the values
            space.sugar += 1            # correct, changes the array itself
            space.sugar = new_array     # raises an AttributeError

        Note:
            Adding or removing a cell of a ``Network`` makes a new array for every
            layer. An array that you kept from before, such as the one this method
            returns, then no longer belongs to the network. Reading it gives old
            values, and changing it raises a ``ValueError``. In a network whose cells
            can change, use ``network.sugar`` each time instead of keeping the array.

        Only space and cell-class attributes are checked for collisions; a layer
        with the same name as an attribute stored in a custom cell's
        ``__dict__`` will shadow it until the layer is removed.

        Raises:
            TypeError: If the layer would hold anything but numbers or booleans.
            ValueError: If the name is already in use.
        """
        array = np.full(self._layer_shape, default_value, dtype=dtype)
        self._attach_property_layer(name, array, read_only=read_only)
        if np.ndim(default_value) == 0:  # an array gives each cell its own value
            self._layer_defaults[name] = default_value
        return array

    def add_property_layer(
        self,
        name: str,
        array: np.ndarray,
        *,
        read_only: bool = False,
        default_value: float | None = None,
    ) -> None:
        """Add a property layer with the values of an existing array.

        The layer is a copy, so a run never changes the array you pass, and you can
        use it again for the next run.

        The value of a cell is at ``array[cell.layer_index]``. The array must have
        the shape of a layer of this space, which is the dimensions of a grid, or
        the number of cells of any other space. It has to be a NumPy array, because
        others can look up a value by a label instead of its position. For a pandas
        Series in the order of the cells, use ``series.to_numpy()``.

        Change the values of the layer to change those of the cells. Another array
        can't take its place.

            space.sugar[:] = 0          # correct
            space.sugar[:] = new_array  # correct, copies the values
            space.sugar += 1            # correct, changes the array itself
            space.sugar = new_array     # raises an AttributeError

        Note:
            Adding or removing a cell of a ``Network`` makes a new array for every
            layer. An array that you already got from the network no longer belongs to
            it after that. Reading it gives old values, and changing it raises a
            ``ValueError``. In a network whose cells can change, use ``network.sugar``
            each time instead of keeping the array.

        Only space and cell-class attributes are checked for collisions; a layer
        with the same name as an attribute stored in a custom cell's
        ``__dict__`` will shadow it until the layer is removed.

        Args:
            name: the name of the layer
            array: the values of the cells
            read_only: whether the cells can only read their value
            default_value: the value for a cell that is added to a ``Network`` later.
                Without it, adding a cell raises an error. Other spaces don't use it.

        Raises:
            TypeError: If the array isn't a NumPy array of numbers or booleans.
            ValueError: If the name is already in use, if the array has another shape,
                or if the default value doesn't fit in the array.
        """
        if not isinstance(array, np.ndarray):
            raise TypeError(
                f"A property layer has to be a NumPy array, got {type(array).__name__}."
            )
        shape = self._layer_shape
        if array.shape != shape:
            raise ValueError(
                f"Array shape {array.shape} does not match {shape}, the shape of the "
                f"property layers of this {type(self).__name__}."
            )
        if default_value is not None:
            _check_default_value(name, default_value, array.dtype)
        self._attach_property_layer(name, array.copy(), read_only=read_only)
        if default_value is not None:
            self._layer_defaults[name] = default_value

    def remove_property_layer(self, name: str) -> None:
        """Remove a property_layer and its space and cell attributes.

        Args:
            name: property_layer name.

        Raises:
            ValueError: If attempting to remove a built-in property layer, such as
                'empty' on a grid.
            KeyError: If no property layer with the given name exists.
        """
        if name in self._built_in_layers:
            raise ValueError(f"Cannot remove the built-in '{name}' property layer.")
        if name not in self.property_layers:
            raise KeyError(f"No property_layer named '{name}'.")
        del self.property_layers[name]
        delattr(self, name)
        delattr(self.cell_klass, name)
        self.cell_klass.property_layers.discard(name)
        self._read_only_layers.discard(name)
        self._layer_defaults.pop(name, None)

    def get_neighborhood_mask(
        self, coordinate: Any, *, include_center: bool = True, radius: int = 1
    ) -> np.ndarray:
        """Return a boolean mask, shaped like a property layer, for a neighborhood."""
        neighborhood = self[coordinate].get_neighborhood(
            include_center=include_center, radius=radius
        )
        mask = np.zeros(self._layer_shape, dtype=bool)
        for cell in neighborhood:
            mask[cell.layer_index] = True
        return mask

    def _attach_property_layer(
        self, name: str, array: np.ndarray, read_only: bool = False
    ) -> None:
        if name in self.property_layers:
            raise ValueError(f"property_layer '{name}' already exists.")
        if array.dtype.kind not in "biuf":
            raise TypeError(
                f"property_layer '{name}' can't have the type {array.dtype}: a layer "
                "holds numbers or booleans. For categories, use an IntEnum."
            )

        if name in self.__dict__ or any(name in c.__dict__ for c in type(self).__mro__):
            raise ValueError(
                f"property_layer '{name}' conflicts with an existing "
                f"{type(self).__name__} attribute."
            )

        # Attaching a layer installs an accessor on cell_klass via setattr, so any
        # name already defined on that class would be silently shadowed. Walking
        # __mro__ __dict__ covers @property accessors, methods, plain class vars,
        # and __slots__ members alike (a slot is a member_descriptor living in the
        # class __dict__).
        cell_attrs = chain.from_iterable(c.__dict__ for c in self.cell_klass.__mro__)
        if name not in self._built_in_layers and name in cell_attrs:
            raise ValueError(
                f"property_layer '{name}' conflicts with an existing "
                f"{self.cell_klass.__name__} attribute."
            )
        self.property_layers[name] = array
        setattr(self, name, array)
        if read_only:
            self._read_only_layers.add(name)
        self._set_layer_accessor(name)

    def _layers_with_new_cell(self) -> dict[str, np.ndarray]:
        """Return new arrays for all layers, with a default value for one more cell.

        This changes nothing yet, so it can raise before the cell is added.
        """
        missing = self.property_layers.keys() - self._layer_defaults.keys()
        if missing:
            raise SpaceException(
                f"The property layers {sorted(missing)} have no default value for the "
                "new cell. Set one when you make the layer, for example with "
                "add_property_layer(name, array, default_value=0)."
            )
        return {
            name: np.concatenate(
                [array, np.full(1, self._layer_defaults[name], dtype=array.dtype)]
            )
            for name, array in self.property_layers.items()
        }

    def _replace_layers(self, layers: dict[str, np.ndarray]) -> None:
        """Let new arrays take the place of those of the layers, and tell the cells."""
        for name, array in layers.items():
            # So that changing an array someone kept raises, instead of doing nothing
            self.property_layers[name].flags.writeable = False
            self.property_layers[name] = array
            self.__dict__[name] = array  # __setattr__ protects it from users
            self._set_layer_accessor(name)

    def _set_layer_accessor(self, name: str) -> None:
        """Let the cells of this space read, and unless read-only write, a layer."""
        array = self.property_layers[name]

        def getter(cell):
            return array[cell.layer_index]

        def setter(cell, value):
            array[cell.layer_index] = value

        if name in self._read_only_layers:
            setter = None
        accessor = property(getter, setter, doc=f"property_layer '{name}'")
        setattr(self.cell_klass, name, accessor)
        self.cell_klass.property_layers.add(name)
