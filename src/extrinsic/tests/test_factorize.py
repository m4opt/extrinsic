import numpy as np
import pytest
from astropy.modeling.models import (
    Const1D,
    Gaussian1D,
    Gaussian2D,
    Multiply,
    Scale,
    Shift,
)

from .. import Term, factorize
from .._expression import ExpressionFactor, SubtreeFactor, _evaluate_tree, product
from .models import (
    AIRMASS,
    DISTANCE,
    EBV,
    MOON_SEPARATION,
    Airglow,
    Atmosphere,
    Blackbody,
    Dust,
    EclipticBrightening,
    InverseSquare,
    Moonlight,
    Zodiacal,
    sky,
    source,
)


def names(items):
    return [(str(f), e) for f, e in items]


def test_achromatic_factors_leave_the_integral():
    (term,) = factorize(source())
    assert term.number == 1
    assert names(term.scalars) == [("InverseSquare", 1)]
    assert names(term.kernel) == [("Atmosphere", 1), ("Blackbody", 1), ("Dust", 1)]
    assert term.variables == (AIRMASS, EBV)
    assert term.scalar_variables == (DISTANCE,)


def test_each_term_has_only_its_own_variables():
    terms = factorize(sky() + Moonlight())
    assert [t.variables for t in terms] == [
        (AIRMASS,),
        (AIRMASS,),
        (MOON_SEPARATION, AIRMASS),
    ]


def test_products_distribute_over_sums():
    """(a + b) * c expands to a * c + b * c, each with its own variables."""
    terms = factorize((Airglow() + Zodiacal()) * Dust())
    kernels = sorted(tuple(names(t.kernel)) for t in terms)
    assert kernels == [
        (("Airglow", 1), ("Dust", 1)),
        (("Dust", 1), ("Zodiacal", 1)),
    ]
    variables = sorted(tuple(v.name for v in t.variables) for t in terms)
    assert variables == [("airmass", "ebv"), ("ebv",)]


def test_constants_become_numbers():
    a = Blackbody()
    (term,) = factorize(Const1D(2) * a + Const1D(0.5) * a)
    assert term.number == 2.5
    assert names(term.kernel) == [("Blackbody", 1)]


def test_subtraction():
    a, b = Gaussian1D(name="a"), Gaussian1D(name="b")
    terms = {str(t.kernel[0][0]): t.number for t in factorize(a - b)}
    assert terms == {"a": 1, "b": -1}
    assert factorize(a - a) == ()


def test_repeated_instance_is_a_power():
    a = Atmosphere()
    (term,) = factorize(a * a)
    assert names(term.kernel) == [("Atmosphere", 2)]


def test_division():
    (term,) = factorize(Blackbody() / Atmosphere() / InverseSquare())
    assert names(term.kernel) == [("Atmosphere", -1), ("Blackbody", 1)]
    assert names(term.scalars) == [("InverseSquare", -1)]


def test_power_of_a_sum_expands():
    a, b = Gaussian1D(name="a"), Gaussian1D(name="b")
    terms = factorize((a + b) ** Const1D(2))
    assert sorted((tuple(names(t.kernel)), t.number) for t in terms) == [
        ((("a", 1), ("b", 1)), 2.0),
        ((("a", 2),), 1.0),
        ((("b", 2),), 1.0),
    ]


def test_reciprocal_of_a_sum_is_kept_whole():
    (term,) = factorize(Blackbody() / (Airglow() + Dust()))
    (whole,) = [f for f, _ in term.kernel if isinstance(f, ExpressionFactor)]
    assert set(whole.variables) == {AIRMASS, EBV}
    assert not whole.achromatic


def test_achromatic_expression_stays_out_of_the_integral():
    (term,) = factorize(Blackbody() / (InverseSquare() + EclipticBrightening()))
    (whole,) = [f for f, _ in term.scalars]
    assert isinstance(whole, ExpressionFactor)
    assert whole.achromatic
    assert term.variables == ()


def test_composition_is_kept_whole():
    (term,) = factorize((Shift(0.1) | Atmosphere()) * Blackbody())
    (whole,) = [f for f, _ in term.kernel if isinstance(f, SubtreeFactor)]
    assert whole.variables == (AIRMASS,)


def test_unsupported_models():
    with pytest.raises(NotImplementedError, match="'&'"):
        factorize(Gaussian1D() & Gaussian1D())
    with pytest.raises(ValueError, match="one input and one output"):
        factorize(Gaussian2D())
    with pytest.raises(ValueError, match="model sets"):
        factorize(Gaussian1D([1, 2], [0, 0], [1, 1], n_models=2))


def test_term_str():
    (term,) = factorize(source())
    assert str(term) == ("1 * InverseSquare * integral(Atmosphere * Blackbody * Dust)")
    assert str(Term(3, (), ())) == "3 * integral(1)"


def test_factor_evaluation_matches_model():
    """The expression rebuilt from its terms evaluates to the model."""
    a, b = Atmosphere(), Airglow()
    model = (a + Const1D(2) * b) / (b + Zodiacal())
    x = np.linspace(0.4, 0.9, 7)
    values = {AIRMASS: np.array([[1.3]])}
    expected = _evaluate_tree(model, x, values)
    total = sum(
        t.number * product(t.scalars, x, values) * product(t.kernel, x, values)
        for t in factorize(model)
    )
    np.testing.assert_allclose(total, expected)


def test_instances_with_the_same_name_stay_distinct():
    a, b = Atmosphere(), Atmosphere(airmass=2.0)
    model = Blackbody() / (Const1D(1) + a + b)
    (term,) = factorize(model)
    x = np.linspace(0.4, 0.9, 7)
    values = {AIRMASS: np.array([[1.3]])}
    np.testing.assert_allclose(
        term.number * product(term.kernel, x, values),
        _evaluate_tree(model, x, values),
    )


@pytest.mark.parametrize("scale", [Scale, Multiply])
def test_constant_scale_is_multiplication(scale):
    """Synphot scales a spectrum by a number with `| Scale(number)`."""
    (term,) = factorize((Blackbody() * InverseSquare() * Atmosphere()) | scale(3))
    assert term.number == 3
    assert names(term.scalars) == [("InverseSquare", 1)]
    assert names(term.kernel) == [("Atmosphere", 1), ("Blackbody", 1)]


def test_other_compositions_are_kept_whole():
    (term,) = factorize(Blackbody() | Scale([1, 2]))
    assert isinstance(term.kernel[0][0], SubtreeFactor)
    (term,) = factorize(Atmosphere() | Shift(1))
    assert isinstance(term.kernel[0][0], SubtreeFactor)


class ConstFlux(Const1D):
    """A subclass of Const1D that is not constant, like synphot's ConstFlux1D."""

    def evaluate(self, x, amplitude):
        return amplitude / x**2


def test_only_plain_constants_become_numbers():
    (term,) = factorize(ConstFlux(2) * Atmosphere())
    assert names(term.kernel) == [("Atmosphere", 1), ("ConstFlux", 1)]
    (term,) = factorize(Const1D([1, 2]) * Atmosphere())
    assert len(term.kernel) == 2
