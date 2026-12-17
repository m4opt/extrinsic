"""Interpolation tables of integrals over grids of variables."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

from ._grid import Grid
from ._variable import Variable

__all__ = ("Table",)


class Table:
    """
    An integral tabulated over a grid of its variables, for interpolation.

    Parameters
    ----------
    variables
        The variables, one per axis of ``data``, each with a grid.
    data
        The integral at every point of the grids' outer product.
    """

    def __init__(self, variables: Sequence[Variable], data: NDArray[np.float64]):
        grids = [_grid(v) for v in variables]
        data = np.asarray(data, dtype=float)
        if data.shape != tuple(g.num for g in grids):
            raise ValueError("data does not match the shape of the grids")
        if not np.all(np.isfinite(data)):
            raise ValueError(
                "the integral is not finite at every point of the grid of "
                + ", ".join(v.name for v in variables)
            )
        # Extinction makes integrals exponential in their variables, so the
        # logarithm is the smoother thing to interpolate wherever it exists.
        # An integral that underflows to zero is dark either way, so floor it.
        self.log = bool(np.all(data >= 0))
        z = np.log(np.maximum(data, np.finfo(float).tiny)) if self.log else data
        if all(g.num >= 4 for g in grids):
            # The default iterative solver stops short of an exact fit, with
            # errors near 1e-4; a direct sparse solve is exact.
            self._interp = RegularGridInterpolator(
                [g.coordinates() for g in grids], z, method="cubic", solver=spsolve
            )
        else:
            self._interp = RegularGridInterpolator(
                [g.coordinates() for g in grids], z, method="linear"
            )
        self.variables = tuple(variables)
        self.grids = tuple(grids)
        self.size = data.size

    def __call__(self, values: Mapping[Variable, NDArray[np.float64]]):
        """
        Interpolate the integral.

        Parameters
        ----------
        values
            Values of the variables, which broadcast against each other.

        Returns
        -------
        numpy.ndarray
            The interpolated integral, NaN wherever a variable is NaN.
        """
        arrays = np.broadcast_arrays(
            *(np.asarray(values[v], dtype=float) for v in self.variables)
        )
        shape = arrays[0].shape
        missing = np.zeros(shape, dtype=bool)
        coordinates = []
        for variable, grid, array in zip(self.variables, self.grids, arrays):
            missing |= np.isnan(array)
            # Tolerate round-off at the ends of the range.
            tolerance = 1e-9 * (grid.stop - grid.start)
            with np.errstate(invalid="ignore"):
                outside = (array < grid.start - tolerance) | (
                    array > grid.stop + tolerance
                )
            if np.any(outside):
                bad = array[outside]
                raise ValueError(
                    f"values of {variable.name!r} from {bad.min():g} to "
                    f"{bad.max():g} are outside its grid, which spans "
                    f"{grid.start:g} to {grid.stop:g}"
                )
            coordinates.append(
                grid.scale.forward(np.clip(array, grid.start, grid.stop))
            )
        out = np.full(shape, np.nan)
        present = ~missing
        if np.any(present):
            points = np.stack([c[present] for c in coordinates], axis=-1)
            result = self._interp(points)
            out[present] = np.exp(result) if self.log else result
        return out


def _grid(variable: Variable) -> Grid:
    if variable.grid is None:
        raise ValueError(f"variable {variable.name!r} has no grid to tabulate over")
    return variable.grid
