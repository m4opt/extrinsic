"""Algebraic factoring of compound models by the variables they depend on."""

import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import sympy
from astropy.modeling import Model
from astropy.modeling.functional_models import Const1D
from numpy.typing import ArrayLike, NDArray

from ._parameter import Extrinsic, deferred_variables
from ._variable import Variable

__all__ = ("Factor", "Term", "evaluate", "factorize", "variables")

# Operators that sympy can rearrange. Anything else is kept whole.
_ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
}

type Values = Mapping[Variable, NDArray[np.float64]]


def _unique(variables: Iterable[Variable]) -> tuple[Variable, ...]:
    return tuple(dict.fromkeys(variables))


def _is_leaf(model: Model) -> bool:
    return getattr(model, "op", None) is None


def _leaves(model: Model) -> list[Model]:
    if _is_leaf(model):
        return [model]
    return _leaves(model.left) + _leaves(model.right)


def variables(model: Model) -> tuple[Variable, ...]:
    """
    List the variables that a model depends on.

    Parameters
    ----------
    model
        A model, possibly compound.

    Returns
    -------
    tuple of Variable
        The variables of the model's deferred parameters, in order of first
        appearance.
    """
    return _unique(
        variable
        for leaf in _leaves(model)
        for variable in deferred_variables(leaf).values()
    )


def _evaluate_leaf(model: Model, x: ArrayLike, values: Values) -> NDArray[Any]:
    params: list[Any] = []
    deferred: list[int] = []
    for name in model.param_names:
        param = getattr(model, name)
        if isinstance(param, Extrinsic) and param.deferred:
            deferred.append(len(params))
            params.append(values[param.variable])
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


def _evaluate_tree(model: Model, x: ArrayLike, values: Values) -> NDArray[Any]:
    op = getattr(model, "op", None)
    if op is None:
        return _evaluate_leaf(model, x, values)
    if op in _ARITHMETIC:
        return _ARITHMETIC[op](
            _evaluate_tree(model.left, x, values),
            _evaluate_tree(model.right, x, values),
        )
    if op == "|":
        return _evaluate_tree(
            model.right, _evaluate_tree(model.left, x, values), values
        )
    raise NotImplementedError(f"operator {op!r} is not supported")


def _check_supported(model: Model) -> None:
    if _is_leaf(model):
        if len(model) != 1:
            raise ValueError("model sets are not supported")
        if model.n_inputs != 1 or model.n_outputs != 1:
            raise ValueError("models must have one input and one output")
        return
    if model.op not in _ARITHMETIC and model.op != "|":
        raise NotImplementedError(f"operator {model.op!r} is not supported")
    _check_supported(model.left)
    _check_supported(model.right)


class Factor(sympy.Dummy):
    """
    A part of a model that is evaluated as a whole.

    Factors are the symbols of the algebraic expression into which a model is
    rearranged. Each knows the variables that it depends on and whether it
    depends on wavelength.

    Attributes
    ----------
    variables : tuple of Variable
        Variables that the factor depends on.
    achromatic : bool
        Whether the factor is independent of wavelength.
    """

    variables: tuple[Variable, ...]
    achromatic: bool

    def _sympystr(self, printer):
        # Print the plain name, without the underscore that marks a Dummy.
        return self.name

    def evaluate(self, x: ArrayLike, values: Values) -> NDArray[Any]:
        """
        Evaluate the factor.

        Parameters
        ----------
        x
            Wavelength.
        values
            Values of the variables, broadcastable against ``x``.

        Returns
        -------
        numpy.ndarray
            The factor.
        """
        raise NotImplementedError


class ModelFactor(Factor):
    """A leaf model."""

    def __new__(cls, model: Model):
        obj = super().__new__(cls, model.name or type(model).__name__)
        obj.model = model
        obj.variables = _unique(deferred_variables(model).values())
        obj.achromatic = bool(getattr(model, "achromatic", False))
        return obj

    def evaluate(self, x, values):
        return _evaluate_leaf(self.model, x, values)


class SubtreeFactor(Factor):
    """A compound model joined by an operator that cannot be rearranged."""

    def __new__(cls, model: Model):
        obj = super().__new__(cls, f"({model.name or 'compound'})")
        obj.model = model
        obj.variables = variables(model)
        obj.achromatic = False
        return obj

    def evaluate(self, x, values):
        return _evaluate_tree(self.model, x, values)


class ExpressionFactor(Factor):
    """An expression in other factors that does not expand, such as 1 / (a + b)."""

    def __new__(cls, expr: sympy.Expr):
        obj = super().__new__(cls, f"[{expr}]")
        obj.expr = expr
        obj.parts = sorted(expr.atoms(Factor), key=str)
        obj.function = sympy.lambdify(obj.parts, expr, "numpy")
        obj.variables = _unique(v for part in obj.parts for v in part.variables)
        obj.achromatic = all(part.achromatic for part in obj.parts)
        return obj

    def evaluate(self, x, values):
        return np.asarray(
            self.function(*(part.evaluate(x, values) for part in self.parts))
        )


def _to_sympy(model: Model, cache: dict[int, sympy.Expr]) -> sympy.Expr:
    if id(model) in cache:
        return cache[id(model)]
    op = getattr(model, "op", None)
    expr: sympy.Expr
    if op is None:
        expr = _leaf_to_sympy(model)
    elif op in _ARITHMETIC:
        expr = _ARITHMETIC[op](
            _to_sympy(model.left, cache), _to_sympy(model.right, cache)
        )
    else:
        expr = SubtreeFactor(model)
    cache[id(model)] = expr
    return expr


def _leaf_to_sympy(model: Model) -> sympy.Expr:
    # A constant is a number, so that terms differing only by constants
    # combine.
    if isinstance(model, Const1D) and not deferred_variables(model):
        value = float(model.amplitude.value)
        return sympy.Integer(int(value)) if value.is_integer() else sympy.Float(value)
    return ModelFactor(model)


@dataclass(frozen=True)
class Term:
    """
    One term of a factored model.

    The term is ``number`` times the product of its achromatic factors
    ``scalars`` times the product of its wavelength-dependent factors
    ``kernel``. Only the kernel is integrated over wavelength, and its
    integral depends only on the kernel's variables.

    Attributes
    ----------
    number : float
        Numerical coefficient.
    scalars : tuple
        Achromatic factors, as pairs of factor and integer exponent.
    kernel : tuple
        Wavelength-dependent factors, as pairs of factor and integer
        exponent.
    """

    number: float
    scalars: tuple[tuple[Factor, int], ...]
    kernel: tuple[tuple[Factor, int], ...]

    @property
    def variables(self) -> tuple[Variable, ...]:
        """The variables that the integral of the kernel depends on."""
        return _unique(v for f, _ in self.kernel for v in f.variables)

    @property
    def scalar_variables(self) -> tuple[Variable, ...]:
        """The variables that the achromatic factors depend on."""
        return _unique(v for f, _ in self.scalars for v in f.variables)

    def __str__(self):
        def product(items):
            return " * ".join(f"{f}" if e == 1 else f"{f}**{e}" for f, e in items)

        parts = [f"{self.number:g}"] + ([product(self.scalars)] if self.scalars else [])
        kernel = product(self.kernel) or "1"
        return f"{' * '.join(parts)} * integral({kernel})"


def factorize(model: Model) -> tuple[Term, ...]:
    """
    Rearrange a model into a sum of terms that each need few variables.

    The model's compound expression is expanded into a sum of products of
    its leaf models. In each product, the achromatic factors are separated
    from the rest, so that what remains to be integrated over wavelength
    depends on as few variables as possible. Leaf models are factors unless
    they are constants, which become numbers. Parts of the model that cannot
    be expanded, such as the reciprocal of a sum or a composition with
    ``|``, are kept whole as single factors.

    Parameters
    ----------
    model
        A model of one input and one output, possibly compound.

    Returns
    -------
    tuple of Term
        The terms, whose sum is the model.

    Examples
    --------
    >>> from astropy.modeling.models import Const1D, Gaussian1D
    >>> from extrinsic import factorize
    >>> a, b = Gaussian1D(name="a"), Gaussian1D(name="b")
    >>> for term in factorize(Const1D(2) * (a + b) * a):
    ...     print(term)
    2 * integral(a**2)
    2 * integral(a * b)
    """
    _check_supported(model)
    cache: dict[int, sympy.Expr] = {}
    expressions: dict[sympy.Expr, ExpressionFactor] = {}
    terms = []
    for monomial in sympy.Add.make_args(sympy.expand(_to_sympy(model, cache))):
        if monomial == 0:
            continue
        number, rest = monomial.as_coeff_Mul()
        factors = sympy.Mul.make_args(rest)
        scalars: list[tuple[Factor, int]] = []
        kernel: list[tuple[Factor, int]] = []
        for f in factors:
            base, exp = f.as_base_exp()
            if isinstance(base, Factor) and exp.is_number and float(exp).is_integer():
                item = (base, int(exp))
            else:
                if f not in expressions:
                    expressions[f] = ExpressionFactor(f)
                item = (expressions[f], 1)
            (scalars if item[0].achromatic else kernel).append(item)
        terms.append(
            Term(
                float(number),
                tuple(sorted(scalars, key=lambda item: str(item[0]))),
                tuple(sorted(kernel, key=lambda item: str(item[0]))),
            )
        )
    return tuple(terms)


def resolve(
    variables: Iterable[Variable],
    context: Any = None,
    values: Mapping[Variable, ArrayLike] | None = None,
) -> dict[Variable, NDArray[np.float64]]:
    """Gather the values of variables, from explicit values or a context."""
    values = values or {}
    resolved = {}
    for variable in variables:
        if variable in values:
            resolved[variable] = np.asarray(values[variable], dtype=float)
        elif context is not None:
            resolved[variable] = variable(context)
        else:
            raise ValueError(
                f"no value for variable {variable.name!r}: pass a context or its values"
            )
    return resolved


def evaluate(
    model: Model,
    x: ArrayLike,
    context: Any = None,
    *,
    values: Mapping[Variable, ArrayLike] | None = None,
) -> NDArray[np.float64]:
    """
    Evaluate a model for every target in a context.

    This evaluates the whole model directly, without factoring it, which is
    useful for plotting a spectrum or for checking an :class:`Integral`.

    Parameters
    ----------
    model
        A model, possibly compound.
    x
        Wavelengths, as a scalar or one-dimensional array.
    context
        Observing context from which to compute the variables.
    values
        Values of variables, which take precedence over the context.

    Returns
    -------
    numpy.ndarray
        The model, with the broadcast shape of the variables followed by the
        shape of ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.modeling import Fittable1DModel
    >>> from extrinsic import Extrinsic, Variable, evaluate
    >>> SCALE = Variable("scale")
    >>> class Ramp(Fittable1DModel):
    ...     slope = Extrinsic(SCALE)
    ...
    ...     @staticmethod
    ...     def evaluate(x, slope):
    ...         return slope * x
    >>> evaluate(Ramp(), [1.0, 2.0], values={SCALE: [1, 10]})
    array([[ 1.,  2.],
           [10., 20.]])
    """
    _check_supported(model)
    x = np.asarray(x, dtype=float)
    resolved = resolve(variables(model), context, values)
    shape = np.broadcast_shapes(*(a.shape for a in resolved.values()))
    trailing = (np.newaxis,) * x.ndim
    expanded = {v: a[(..., *trailing)] for v, a in resolved.items()}
    result = _evaluate_tree(model, x, expanded)
    return np.array(np.broadcast_to(result, shape + x.shape), dtype=float)


def product(
    items: Iterable[tuple[Factor, int]], x: ArrayLike, values: Values
) -> NDArray[Any] | float:
    """Evaluate a product of factors raised to powers."""
    return prod(
        (np.asarray(f.evaluate(x, values), dtype=float) ** e for f, e in items),
        start=1.0,
    )
