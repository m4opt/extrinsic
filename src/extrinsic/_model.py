"""Evaluation of leaf models, and base classes for them."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.modeling import Fittable1DModel, Model
from numpy.typing import ArrayLike, NDArray

from ._context import resolve
from ._parameter import Extrinsic, deferred_variables
from ._variable import Variable

__all__ = ("Achromatic", "ExtrinsicModel", "evaluate_leaf")


def evaluate_leaf(
    model: Model, x: ArrayLike, values: Mapping[Variable, NDArray[Any]]
) -> NDArray[Any]:
    """Evaluate a model that is not compound, with its variables' values."""
    params: list[Any] = []
    deferred: list[int] = []
    for name in model.param_names:
        param = getattr(model, name)
        if isinstance(param, Extrinsic) and param.deferred:
            # deferred_variables has already rejected unbound parameters.
            variable = param.variable
            assert variable is not None
            deferred.append(len(params))
            params.append(values[variable])
        else:
            params.append(np.asarray(param.value, dtype=float))
    if getattr(model, "vectorized", True) or not deferred:
        return np.asarray(model.evaluate(x, *params))
    return _evaluate_pointwise(model, np.asarray(x), params, deferred)


def _evaluate_pointwise(
    model: Model, x: NDArray[Any], params: list[Any], deferred: list[int]
) -> NDArray[Any]:
    """Evaluate a model that accepts only one value of each parameter at once."""
    shape = np.broadcast_shapes(*(np.shape(params[i]) for i in deferred))
    # Trailing axes of the parameters line up with the wavelength and have
    # length 1; loop over the rest.
    lead = shape[: len(shape) - x.ndim] if x.ndim else shape
    broadcast = {i: np.broadcast_to(params[i], shape) for i in deferred}
    out: NDArray[Any] | None = None
    for index in np.ndindex(lead):
        args = [
            np.reshape(broadcast[i][index], ()) if i in broadcast else param
            for i, param in enumerate(params)
        ]
        y = np.asarray(model.evaluate(x, *args))
        if out is None:
            out = np.empty(lead + y.shape, dtype=y.dtype)
        out[index] = y
    assert out is not None
    return out


class ExtrinsicModel(Fittable1DModel):
    """
    Base class for models that can be called directly in an observing context.

    Astropy cannot call a model whose parameters are arrays shaped like the
    targets of an observing context. Within a :func:`using` block, calling a
    model derived from this class instead passes the values of its deferred
    parameters straight to ``evaluate``, which must broadcast them against
    the wavelength. A model with no deferred parameters is called as usual.

    A model need not derive from this class to be used by :class:`Integral`
    or :func:`evaluate`; it only has to for calling it directly.

    Examples
    --------
    >>> import numpy as np
    >>> from extrinsic import ExtrinsicModel, Extrinsic, Variable, using
    >>> SCALE = Variable("scale", resolve=lambda context: context["scale"])
    >>> class Ramp(ExtrinsicModel):
    ...     slope = Extrinsic(SCALE)
    ...
    ...     @staticmethod
    ...     def evaluate(x, slope):
    ...         return slope * x
    >>> with using({"scale": np.array([[1.0], [10.0]])}):
    ...     Ramp()(np.array([1.0, 2.0]))
    array([[ 1.,  2.],
           [10., 20.]])
    """

    def __call__(self, *args, **kwargs):
        variables = deferred_variables(self)
        if not variables:
            return super().__call__(*args, **kwargs)
        if len(args) != 1 or kwargs:
            raise TypeError(
                "a model with deferred parameters takes exactly one positional "
                "argument, the wavelength"
            )
        return evaluate_leaf(self, args[0], resolve(variables.values()))


class Achromatic(ExtrinsicModel):
    """
    Base class for a factor that does not depend on wavelength.

    An achromatic factor is pulled out of every integral, so that only the
    variables of the remaining factors have to be tabulated. Subclasses
    define their parameters and a ``value`` method that takes them and
    returns the factor. Any model can instead declare itself achromatic with
    a class attribute ``achromatic = True``, provided that its ``evaluate``
    broadcasts its result against the wavelength.

    Examples
    --------
    >>> import numpy as np
    >>> from extrinsic import Achromatic, Extrinsic, Variable
    >>> DISTANCE = Variable("distance")
    >>> class InverseSquare(Achromatic):
    ...     distance = Extrinsic(DISTANCE)
    ...
    ...     @staticmethod
    ...     def value(distance):
    ...         return distance**-2
    >>> InverseSquare(distance=2)(np.array([1.0, 2.0]))
    array([0.25, 0.25])
    """

    achromatic = True

    def evaluate(self, x, *params):
        """
        Broadcast the factor against the wavelength.

        Parameters
        ----------
        x
            Wavelength.
        *params
            Parameter values, passed to ``value``.

        Returns
        -------
        numpy.ndarray
            The factor, broadcast against ``x``.
        """
        value = np.asarray(self.value(*params), dtype=float)
        return np.broadcast_to(value, np.broadcast_shapes(np.shape(x), value.shape))

    def value(self, *params):
        """
        Compute the factor from the parameters.

        Parameters
        ----------
        *params
            Parameter values.

        Returns
        -------
        numpy.ndarray
            The factor.
        """
        raise NotImplementedError
