"""The observing context that applies within a block of code."""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._variable import Variable

__all__ = ("active_context", "resolve", "using")


@dataclass
class _Active:
    context: Any
    cache: dict[Variable, NDArray[np.float64]] = field(default_factory=dict)


_active: ContextVar[_Active | None] = ContextVar("extrinsic_context", default=None)


@contextmanager
def using(context: Any) -> Iterator[Any]:
    """
    Make an observing context apply within a block of code.

    Within the block, :class:`Integral` and :func:`evaluate` use the context
    when they are not given one, and models derived from
    :class:`ExtrinsicModel` can be called directly. Each variable is computed
    from the context at most once in the block, however many models use it.

    Parameters
    ----------
    context
        The observing context, passed to the variables' ``resolve``
        functions.

    Yields
    ------
    object
        The context.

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
    >>> with using({"scale": 3.0}):
    ...     Ramp()(np.array([1.0, 2.0]))
    array([3., 6.])
    """
    token = _active.set(_Active(context))
    try:
        yield context
    finally:
        _active.reset(token)


def active_context() -> Any:
    """
    Return the observing context that applies, if any.

    Returns
    -------
    object
        The context of the innermost :func:`using` block, or None outside
        any block.
    """
    active = _active.get()
    return None if active is None else active.context


def resolve(
    variables: Iterable[Variable],
    context: Any = None,
    values: Mapping[Variable, ArrayLike] | None = None,
) -> dict[Variable, NDArray[np.float64]]:
    """Gather the values of variables, from explicit values or a context."""
    values = values or {}
    active = _active.get() if context is None else None
    resolved = {}
    for variable in variables:
        if variable in values:
            resolved[variable] = np.asarray(values[variable], dtype=float)
        elif context is not None:
            resolved[variable] = variable(context)
        elif active is not None:
            if variable not in active.cache:
                active.cache[variable] = variable(active.context)
            resolved[variable] = active.cache[variable]
        else:
            raise ValueError(
                variable.missing
                or f"no value for variable {variable.name!r}: pass a context or "
                "its values, or evaluate within a `with extrinsic.using(context):` "
                "block"
            )
    return resolved
