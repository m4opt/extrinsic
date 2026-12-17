"""Model parameters bound to variables."""

from typing import Any

import numpy as np
from astropy.modeling import Model, Parameter

from ._variable import Variable

__all__ = ("Extrinsic", "deferred_variables")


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
        The variable that supplies the value. If omitted, each instance of
        the model must be bound to a variable before it is evaluated.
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

    def __init__(self, variable: Variable | None = None, **kwargs: Any):
        kwargs.setdefault("default", np.nan)
        kwargs.setdefault("fixed", True)
        if variable is not None:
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
    result = {}
    for name in model.param_names:
        param = getattr(model, name)
        if isinstance(param, Extrinsic) and param.deferred:
            if param.variable is None:
                raise ValueError(
                    f"parameter {name!r} of {type(model).__name__} is deferred "
                    "but is not bound to a variable"
                )
            result[name] = param.variable
    return result
