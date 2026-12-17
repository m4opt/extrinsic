"""Variables that models share and that are known only at evaluation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._grid import Grid

__all__ = ("Variable",)


@dataclass(frozen=True, eq=False)
class Variable:  # numpydoc ignore=PR02
    """
    A quantity that models share and that is known only at evaluation time.

    Airmass, reddening, and the distance to a source are examples: a model is
    written in terms of them long before anyone knows where it will be
    pointed. Any number of models may use the same variable, and it is then
    computed once per evaluation and tabulated along a single axis. Variables
    are compared by identity.

    Parameters
    ----------
    name
        Name for display.
    resolve
        Function that computes the variable from an observing context, which
        may be any object, such as a dictionary of arrays. It returns the
        values for every target in the context, as an array. Optional if
        values are always passed explicitly.
    grid
        Grid over which to tabulate integrals that depend on the variable.
        Optional for a variable that only enters through achromatic factors,
        or whose integrals are always evaluated directly.
    description
        Longer description, which also becomes the default description of
        parameters bound to the variable.
    missing
        Message of the error raised when the variable is needed but there is
        no context to compute it from. A library can use it to say how its
        own users supply the context.

    Examples
    --------
    >>> import numpy as np
    >>> from extrinsic import Grid, Variable
    >>> airmass = Variable(
    ...     "airmass",
    ...     resolve=lambda context: 1 / np.sin(np.radians(context["altitude"])),
    ...     grid=Grid(1, 3),
    ... )
    >>> airmass({"altitude": [90, 30]})
    array([1., 2.])
    """

    name: str
    resolve: Callable[[Any], ArrayLike] | None = None
    grid: Grid | None = None
    description: str = ""
    missing: str | None = None

    def __call__(self, context: Any) -> NDArray[np.float64]:
        """
        Compute the variable for an observing context.

        Parameters
        ----------
        context
            The observing context, passed to ``resolve``.

        Returns
        -------
        numpy.ndarray
            The variable's values.
        """
        if self.resolve is None:
            raise ValueError(
                f"variable {self.name!r} has no resolve function; "
                "pass its values explicitly"
            )
        return np.asarray(self.resolve(context), dtype=float)

    def __repr__(self):
        return f"Variable({self.name!r})"

    # A variable is shared by identity, so copies of the models and parameters
    # that refer to it must refer to the same one. Astropy deep-copies a
    # model's parameters whenever the model is instantiated.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self
