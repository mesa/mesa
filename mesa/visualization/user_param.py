"""Solara visualization related helper classes."""

import numpy as np

from mesa.utils import NUMPY_NUMBER_TYPES, convert_numpy_scalar


class UserParam:
    """UserParam."""

    _ERROR_MESSAGE = "Missing or malformed inputs for '{}' Option '{}'"

    def maybe_raise_error(self, param_type, valid):  # noqa: D102
        if valid:
            return
        msg = self._ERROR_MESSAGE.format(param_type, self.label)
        raise ValueError(msg)


class Slider(UserParam):
    """A number-based slider with settable increment.

    Accepts Python and NumPy integers and floating-point numbers.

    Example:
    slider_option = Slider("My Slider", value=123, min=10, max=200, step=0.1)

    Args:
        label: The displayed label in the UI
        value: Initial value (Python or NumPy integer or floating-point number)
        min: Minimum value (Python or NumPy integer or floating-point number)
        max: Maximum value (Python or NumPy integer or floating-point number)
        step: Step size (Python or NumPy integer or floating-point number).
            Defaults to 1 for an integer slider and to a hundredth of the range
            for a float slider.
        dtype: either int or float
    """

    def __init__(
        self,
        label: str = "",
        value: int | float | np.integer | np.floating | None = None,
        min: int | float | np.integer | np.floating | None = None,
        max: int | float | np.integer | np.floating | None = None,
        step: int | float | np.integer | np.floating | None = None,
        dtype: type[int] | type[float] | None = None,
    ):
        """Initializes a slider accepting Python and NumPy numeric values.

        Args:
            label: The displayed label in the UI
            value: Initial value (Python or NumPy integer or floating-point number)
            min: Minimum value (Python or NumPy integer or floating-point number)
            max: Maximum value (Python or NumPy integer or floating-point number)
            step: Step size (Python or NumPy integer or floating-point number).
                Defaults to 1 for an integer slider and to a hundredth of the
                range for a float slider.
            dtype: either int or float
        """
        value, min, max, step = (
            convert_numpy_scalar(number)
            if isinstance(number, NUMPY_NUMBER_TYPES)
            else number
            for number in (value, min, max, step)
        )

        self.label = label
        self.value = value
        self.min = min
        self.max = max
        self.step = step

        # Validate option type to make sure values are supplied properly
        valid = not (self.value is None or self.min is None or self.max is None)
        self.maybe_raise_error("slider", valid)

        if dtype is None:
            self.is_float_slider = self._check_values_are_float(value, min, max, step)
        else:
            self.is_float_slider = dtype is float

        if step is None:
            # A step of 1 would leave a range such as 0.0 to 1.0 with only its ends
            self.step = (
                float(f"{(max - min) / 100:.12g}") if self.is_float_slider else 1
            )

    def _check_values_are_float(self, value, min, max, step):  # D103
        return any(isinstance(n, float) for n in (value, min, max, step))

    def get(self, attr):  # noqa: D102
        return getattr(self, attr)
