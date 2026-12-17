"""
Deferred astropy model parameters and factored integrals.

Models declare parameters as :class:`Extrinsic`, bound to shared
:class:`Variable` objects whose values come from an observing context at
evaluation time. An :class:`Integral` rearranges a compound model into terms
that each depend on as few variables as possible, and tabulates each term's
integral over a grid of only its own variables.
"""

from ._expression import Factor, Term, evaluate, factorize, variables
from ._grid import Asinh, Grid, Linear, Log
from ._integral import Integral, trapezoid_weights
from ._parameter import Achromatic, Extrinsic, deferred_variables
from ._table import Table
from ._variable import Variable

try:
    from ._version import __version__
except ImportError:  # pragma: no cover
    __version__ = "unknown"

__all__ = (
    "Achromatic",
    "Asinh",
    "Extrinsic",
    "Factor",
    "Grid",
    "Integral",
    "Linear",
    "Log",
    "Table",
    "Term",
    "Variable",
    "deferred_variables",
    "evaluate",
    "factorize",
    "trapezoid_weights",
    "variables",
)
