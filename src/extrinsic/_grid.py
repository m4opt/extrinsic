"""Grids over which integrals are tabulated."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ("Asinh", "Grid", "Linear", "Log", "Scale")


@dataclass(frozen=True)
class Linear:
    """Space grid points evenly in the variable itself."""

    def forward(self, value: ArrayLike) -> NDArray[np.float64]:
        """Map values of the variable to grid coordinates."""
        return np.asarray(value, dtype=float)

    def inverse(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        """Map grid coordinates to values of the variable."""
        return np.asarray(coordinate, dtype=float)

    def validate(self, start: float, stop: float) -> None:
        """Check that the scale can cover a range."""


@dataclass(frozen=True)
class Log:
    """Space grid points evenly in the logarithm of a positive variable."""

    def forward(self, value: ArrayLike) -> NDArray[np.float64]:
        """Map values of the variable to grid coordinates."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.asarray(value, dtype=float))

    def inverse(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        """Map grid coordinates to values of the variable."""
        return np.exp(np.asarray(coordinate, dtype=float))

    def validate(self, start: float, stop: float) -> None:
        """Check that the scale can cover a range."""
        if not start > 0:
            raise ValueError("a logarithmic grid must start above zero")


@dataclass(frozen=True)
class Asinh:  # numpydoc ignore=PR02
    """
    Space grid points evenly in asinh(value / width).

    The spacing is nearly even below ``width`` and nearly logarithmic above
    it, which suits a variable such as reddening that is usually small but
    has a long tail.

    Parameters
    ----------
    width
        Value at which the spacing turns from even to logarithmic.
    """

    width: float

    def __post_init__(self):
        if not self.width > 0:
            raise ValueError("width must be positive")

    def forward(self, value: ArrayLike) -> NDArray[np.float64]:
        """Map values of the variable to grid coordinates."""
        return np.arcsinh(np.asarray(value, dtype=float) / self.width)

    def inverse(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        """Map grid coordinates to values of the variable."""
        return self.width * np.sinh(np.asarray(coordinate, dtype=float))

    def validate(self, start: float, stop: float) -> None:
        """Check that the scale can cover a range."""


type Scale = Linear | Log | Asinh


@dataclass(frozen=True)
class Grid:  # numpydoc ignore=PR02
    """
    Points along one variable at which to tabulate integrals.

    Parameters
    ----------
    start, stop
        Range of the variable that the grid covers. Values outside it cannot
        be interpolated.
    num
        Number of grid points. Interpolation is cubic with at least 4 points
        and linear with fewer.
    scale
        How the points are spaced: :class:`Linear`, :class:`Log`, or
        :class:`Asinh`.

    Examples
    --------
    >>> from extrinsic import Grid, Log
    >>> Grid(1, 100, 3, Log()).values()
    array([  1.,  10., 100.])
    """

    start: float
    stop: float
    num: int = 32
    scale: Scale = Linear()

    def __post_init__(self):
        if not self.stop > self.start:
            raise ValueError("stop must be greater than start")
        if self.num < 2:
            raise ValueError("a grid needs at least 2 points")
        self.scale.validate(self.start, self.stop)

    def coordinates(self) -> NDArray[np.float64]:
        """Return the grid points in the coordinates used for interpolation."""
        return np.linspace(
            self.scale.forward(self.start), self.scale.forward(self.stop), self.num
        )

    def values(self) -> NDArray[np.float64]:
        """Return the grid points as values of the variable."""
        values = self.scale.inverse(self.coordinates())
        # Exact ends, so that values at the edge of the range are inside it.
        values[0], values[-1] = self.start, self.stop
        return values
