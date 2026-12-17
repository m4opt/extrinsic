"""Model parameters bound to variables."""

from typing import Any

import numpy as np
from astropy.modeling import Fittable1DModel, Model, Parameter

from ._variable import Variable

__all__ = ("Achromatic", "Extrinsic", "deferred_variables")


class Extrinsic(Parameter):
    """
    A model parameter whose value is supplied by a variable at evaluation.

    Declare it on an astropy model class in place of
    :class:`~astropy.modeling.Parameter`. Instances of the model then take
    the parameter's value from ``variable`` whenever they are evaluated by
    this package. An instance that was given a value of its own when it was
    constructed keeps that value instead. An instance can be bound to a
    different variable by setting the ``variable`` attribute of its
    parameter.

    Parameters
    ----------
    variable
        The variable that supplies the value.
    **kwargs
        Passed to :class:`~astropy.modeling.Parameter`. The default value is
        NaN, which marks the parameter as deferred to its variable, and the
        parameter is fixed for fitting.

    Examples
    --------
    >>> from astropy.modeling import Fittable1DModel
    >>> from extrinsic import Extrinsic, Variable
    >>> AIRMASS = Variable("airmass")
    >>> class Atmosphere(Fittable1DModel):
    ...     airmass = Extrinsic(AIRMASS)
    ...
    ...     @staticmethod
    ...     def evaluate(x, airmass):
    ...         return 10 ** (-0.4 * 0.2 * airmass / x)
    >>> Atmosphere().airmass.deferred
    True
    >>> Atmosphere(airmass=1.2).airmass.deferred
    False
    """

    def __init__(self, variable: Variable, **kwargs: Any):
        kwargs.setdefault("default", np.nan)
        kwargs.setdefault("fixed", True)
        kwargs.setdefault("description", variable.description)
        super().__init__(**kwargs)
        self.variable = variable

    @property
    def deferred(self) -> bool:
        """Whether the value is left to the variable."""
        return bool(np.all(np.isnan(self.value)))


def deferred_variables(model: Model) -> dict[str, Variable]:
    """
    Map the names of a model's deferred parameters to their variables.

    Parameters
    ----------
    model
        A model that is not compound.

    Returns
    -------
    dict
        Variables by parameter name, in the order of the parameters.
    """
    return {
        name: param.variable
        for name in model.param_names
        if isinstance(param := getattr(model, name), Extrinsic) and param.deferred
    }


class Achromatic(Fittable1DModel):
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
