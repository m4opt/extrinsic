"""Integrals of factored models over wavelength."""

from collections.abc import Mapping
from math import prod
from typing import Any, Literal

import numpy as np
from astropy.modeling import Model
from numpy.typing import ArrayLike, NDArray

from ._context import resolve
from ._expression import Factor, Term, factorize, product
from ._grid import Grid
from ._table import Table
from ._variable import Variable

__all__ = ("Integral", "trapezoid_weights")

type Method = Literal["auto", "direct", "tabulate"]
type Kernel = tuple[tuple[Factor, int], ...]


def trapezoid_weights(x: ArrayLike) -> NDArray[np.float64]:
    """
    Return quadrature weights for the trapezoidal rule.

    Parameters
    ----------
    x
        Increasing sample points.

    Returns
    -------
    numpy.ndarray
        Weights ``w`` such that ``f @ w`` is the trapezoidal integral of
        samples ``f`` at ``x``.

    Examples
    --------
    >>> from extrinsic import trapezoid_weights
    >>> trapezoid_weights([0, 1, 3])
    array([0.5, 1.5, 1. ])
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("x must be one-dimensional with at least two points")
    half = 0.5 * np.diff(x)
    weights = np.zeros_like(x)
    weights[:-1] += half
    weights[1:] += half
    return weights


def _grids(variables: tuple[Variable, ...]) -> list[Grid] | None:
    """Return the variables' grids, or None if any of them has none."""
    grids = [v.grid for v in variables if v.grid is not None]
    return grids if len(grids) == len(variables) else None


class Integral:
    """
    Integral of a model times weights over wavelength, factored by variable.

    The model is rearranged by :func:`~extrinsic.factorize` into terms. Each term is an
    achromatic coefficient times the integral of a kernel that depends on
    only some of the model's variables. A kernel's integral is evaluated
    either directly, once for every target, or by interpolating a table of it
    over a grid of only its own variables. The table is computed the first
    time it is needed and reused for every later evaluation.

    Parameters
    ----------
    model
        A model of wavelength, possibly compound.
    x
        Wavelengths at which to sample the model, as a one-dimensional array.
    weights
        Quadrature weights at ``x``, including any bandpass, so that the
        integral is ``model(x) @ weights``. See :func:`trapezoid_weights`.
    chunk_size
        Largest number of samples of the model to hold in memory at once when
        integrating directly.

    Examples
    --------
    A source behind an atmosphere whose extinction depends on airmass, at a
    distance that scales it by a factor independent of wavelength:

    >>> import numpy as np
    >>> from astropy.modeling import Fittable1DModel
    >>> from extrinsic import (
    ...     Achromatic, Extrinsic, Grid, Integral, Variable, trapezoid_weights)
    >>> AIRMASS = Variable(
    ...     "airmass",
    ...     resolve=lambda c: 1 / np.sin(np.radians(c["altitude"])),
    ...     grid=Grid(1, 4, 16),
    ... )
    >>> DISTANCE = Variable("distance", resolve=lambda c: c["distance"])
    >>> class Atmosphere(Fittable1DModel):
    ...     airmass = Extrinsic(AIRMASS)
    ...
    ...     @staticmethod
    ...     def evaluate(x, airmass):
    ...         return 10 ** (-0.4 * 0.1 * airmass / x**4)
    >>> class InverseSquare(Achromatic):
    ...     distance = Extrinsic(DISTANCE)
    ...
    ...     @staticmethod
    ...     def value(distance):
    ...         return distance**-2
    >>> x = np.linspace(0.4, 0.6, 201)
    >>> integral = Integral(
    ...     InverseSquare() * Atmosphere(), x, trapezoid_weights(x))
    >>> print(integral)
    1 * InverseSquare * integral(Atmosphere)  [airmass: 16 points]
    >>> integral({"altitude": [90, 30], "distance": [1, 2]})
    array([0.04770576, 0.00386217])
    """

    def __init__(
        self,
        model: Model,
        x: ArrayLike,
        weights: ArrayLike,
        *,
        chunk_size: int = 2**22,
    ):
        x = np.asarray(x, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if x.ndim != 1:
            raise ValueError("x must be one-dimensional")
        if weights.shape != x.shape:
            raise ValueError("weights must have the same shape as x")
        self.model = model
        self.x = x
        self.weights = weights
        self.chunk_size = chunk_size
        self.terms = factorize(model)
        self._tables: dict[Kernel, Table] = {}
        self._kernels: dict[Kernel, tuple[NDArray[np.float64], Kernel]] = {}

    @property
    def variables(self) -> tuple[Variable, ...]:
        """All variables that the integral depends on."""
        return tuple(
            dict.fromkeys(
                v
                for term in self.terms
                for v in (*term.scalar_variables, *term.variables)
            )
        )

    def __call__(
        self,
        context: Any = None,
        *,
        values: Mapping[Variable, ArrayLike] | None = None,
        method: Method = "auto",
    ) -> NDArray[np.float64]:
        """
        Evaluate the integral for every target in a context.

        Parameters
        ----------
        context
            Observing context from which to compute the variables. Defaults
            to the context of the enclosing :func:`~extrinsic.using` block.
        values
            Values of variables, which take precedence over the context.
        method
            How to integrate each term: ``"direct"`` integrates once for
            every target, ``"tabulate"`` interpolates a table over a grid of
            the term's variables, and ``"auto"`` tabulates a term when its
            variables all have grids and there are at least as many targets
            as grid points.

        Returns
        -------
        numpy.ndarray
            The integral, with the broadcast shape of the variables.
        """
        if method not in ("auto", "direct", "tabulate"):
            raise ValueError(f"unknown method {method!r}")
        resolved = resolve(self.variables, context, values)
        shape = np.broadcast_shapes(*(a.shape for a in resolved.values()))
        total: NDArray[np.float64] = np.zeros(shape)
        for term in self.terms:
            coefficient = term.number * np.asarray(
                product(term.scalars, 1.0, resolved), dtype=float
            )
            total = total + coefficient * self._integrate(term, resolved, method)
        return total

    def tabulate(self) -> None:
        """Compute the table of every term that depends on variables."""
        for term in self.terms:
            if term.variables:
                self._table(term)

    @property
    def tables(self) -> dict[Term, Table]:
        """The tables computed so far, by term."""
        return {
            term: self._tables[term.kernel]
            for term in self.terms
            if term.kernel in self._tables
        }

    def __str__(self):
        lines = []
        for term in self.terms:
            if not term.variables:
                note = "constant"
            elif (grids := _grids(term.variables)) is not None:
                note = ", ".join(
                    f"{v.name}: {g.num} points" for v, g in zip(term.variables, grids)
                )
            else:
                note = "direct only: " + ", ".join(v.name for v in term.variables)
            lines.append(f"{term}  [{note}]")
        return "\n".join(lines)

    def _integrate(
        self, term: Term, values: Mapping[Variable, NDArray[np.float64]], method: Method
    ) -> NDArray[np.float64]:
        if not term.variables:
            return self._direct(term, values)
        grids = _grids(term.variables)
        if method == "tabulate" and grids is None:
            missing = [v.name for v in term.variables if v.grid is None]
            raise ValueError(
                f"cannot tabulate {term}: variables {missing} have no grids"
            )
        if method == "auto":
            size = prod(np.broadcast_shapes(*(values[v].shape for v in term.variables)))
            tabulate = grids is not None and size >= prod(g.num for g in grids)
            method = "tabulate" if tabulate else "direct"
        if method == "tabulate":
            return self._table(term)(values)
        return self._direct(term, values)

    def _table(self, term: Term) -> Table:
        if term.kernel not in self._tables:
            grids = _grids(term.variables)
            assert grids is not None
            mesh = np.meshgrid(*(g.values() for g in grids), indexing="ij")
            data = self._direct(term, dict(zip(term.variables, mesh)))
            self._tables[term.kernel] = Table(term.variables, data)
        return self._tables[term.kernel]

    def _prepare(self, kernel: Kernel) -> tuple[NDArray[np.float64], Kernel]:
        """Fold the kernel's factors that depend on no variables into the weights."""
        if kernel not in self._kernels:
            static = tuple((f, e) for f, e in kernel if not f.variables)
            dynamic = tuple((f, e) for f, e in kernel if f.variables)
            weights = self.weights * np.broadcast_to(
                np.asarray(product(static, self.x, {}), dtype=float), self.x.shape
            )
            self._kernels[kernel] = (weights, dynamic)
        return self._kernels[kernel]

    def _direct(
        self, term: Term, values: Mapping[Variable, NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        weights, dynamic = self._prepare(term.kernel)
        variables = term.variables
        if not variables:
            return np.asarray(weights.sum())
        arrays = np.broadcast_arrays(*(np.asarray(values[v]) for v in variables))
        shape = arrays[0].shape
        flat = [np.ravel(a) for a in arrays]
        n = flat[0].size
        step = max(1, self.chunk_size // self.x.size)
        out = np.empty(n)
        for start in range(0, n, step):
            stop = min(start + step, n)
            chunk = {v: f[start:stop, np.newaxis] for v, f in zip(variables, flat)}
            integrand = np.asarray(product(dynamic, self.x, chunk), dtype=float)
            out[start:stop] = (
                np.broadcast_to(integrand, (stop - start, self.x.size)) @ weights
            )
        return out.reshape(shape)
