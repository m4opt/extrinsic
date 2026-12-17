import numpy as np
import pytest
from astropy.modeling import Fittable1DModel
from astropy.modeling.models import Const1D, Scale

from .. import Extrinsic, Grid, Integral, Table, Variable, evaluate, trapezoid_weights
from .models import (
    AIRMASS,
    EBV,
    WAVELENGTH,
    WEIGHTS,
    Atmosphere,
    Blackbody,
    Dust,
    Moonlight,
    Redshift,
    ScalarDust,
    VariableBlackbody,
    context,
    sky,
    source,
)
from .test_factorize import ConstFlux

MODELS = {
    "source": source,
    "sky": sky,
    "sky with moonlight": lambda: sky() + Moonlight(),
    "quotient": lambda: Blackbody() / (Const1D(1) + Atmosphere()) * Dust(),
    "redshifted": lambda: (Redshift() | Blackbody(temperature=9000)) * Atmosphere(),
    "scaled": lambda: (sky() + Moonlight()) | Scale(2.5),
    "flux": lambda: ConstFlux(3) * Dust(),
}


def brute_force(model, ctx):
    return evaluate(model, WAVELENGTH, ctx) @ WEIGHTS


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("method", ["direct", "tabulate", "auto"])
def test_matches_brute_force(name, method):
    model = MODELS[name]()
    ctx = context((300, 4))
    result = Integral(model, WAVELENGTH, WEIGHTS)(ctx, method=method)
    expected = brute_force(model, ctx)
    assert result.shape == expected.shape == (300, 4)
    rtol = 1e-12 if method == "direct" else 1e-5
    np.testing.assert_allclose(result, expected, rtol=rtol)


def test_targets_by_times():
    """Per-target and per-visit variables broadcast against each other."""
    model = source()
    ctx = context((50, 1))
    ctx["altitude"] = np.linspace(20, 90, 6)
    result = Integral(model, WAVELENGTH, WEIGHTS)(ctx)
    assert result.shape == (50, 6)
    np.testing.assert_allclose(result, brute_force(model, ctx), rtol=1e-5)


def test_scalar_context():
    ctx = {k: v[0] for k, v in context(1).items()}
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    result = integral(ctx)
    assert result.shape == ()
    np.testing.assert_allclose(result, brute_force(source(), ctx))


def test_auto_tabulates_only_when_it_pays():
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    (term,) = integral.terms
    table_size = AIRMASS.grid.num * EBV.grid.num

    integral(context(table_size - 1))
    assert integral.tables == {}

    integral(context(table_size))
    assert integral.tables[term].size == table_size


def test_a_target_does_not_depend_on_the_others():
    """The grid is fixed, so other targets do not change a target's result."""
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    probe = context(10, seed=1)

    def with_others(seed):
        others = context(3000, seed=seed)
        combined = {k: np.concatenate([probe[k], others[k]]) for k in probe}
        return Integral(source(), WAVELENGTH, WEIGHTS)(combined)[:10]

    np.testing.assert_array_equal(with_others(2), with_others(3))
    np.testing.assert_allclose(
        with_others(2), integral(probe, method="direct"), rtol=1e-5
    )


class Counting(Fittable1DModel):
    calls = 0
    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, airmass):
        Counting.calls += 1
        return Atmosphere.evaluate(x, airmass)


def test_tables_are_computed_once():
    integral = Integral(Blackbody() * Counting(), WAVELENGTH, WEIGHTS)
    Counting.calls = 0
    integral.tabulate()
    calls = Counting.calls
    for seed in range(3):
        integral(context(100, seed), method="tabulate")
    assert Counting.calls == calls


def test_values_take_precedence_over_context():
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    ctx = context(5)
    airmass = np.full(5, 1.7)
    result = integral(ctx, values={AIRMASS: airmass})
    expected = integral({**ctx, "altitude": np.full(5, np.degrees(np.arcsin(1 / 1.7)))})
    np.testing.assert_allclose(result, expected)


def test_values_alone():
    integral = Integral(Blackbody() * Atmosphere(), WAVELENGTH, WEIGHTS)
    result = integral(values={AIRMASS: [1, 2]})
    expected = (
        evaluate(Blackbody() * Atmosphere(), WAVELENGTH, values={AIRMASS: [1, 2]})
        @ WEIGHTS
    )
    np.testing.assert_allclose(result, expected)


def test_missing_values():
    with pytest.raises(ValueError, match="no value for variable 'airmass'"):
        Integral(Atmosphere(), WAVELENGTH, WEIGHTS)()


def test_variable_without_grid():
    model = VariableBlackbody() * Atmosphere()
    integral = Integral(model, WAVELENGTH, WEIGHTS)
    ctx = context(5000)
    np.testing.assert_allclose(integral(ctx), brute_force(model, ctx), rtol=1e-12)
    assert integral.tables == {}
    with pytest.raises(ValueError, match=r"variables \['temperature'\] have no grids"):
        integral(ctx, method="tabulate")


def test_outside_the_grid():
    integral = Integral(Atmosphere(), WAVELENGTH, WEIGHTS)
    with pytest.raises(ValueError, match="'airmass' from 12 to 12 are outside"):
        integral(values={AIRMASS: [1, 12]}, method="tabulate")
    # Direct integration has no grid to stay inside.
    assert np.all(integral(values={AIRMASS: [1, 12]}, method="direct") > 0)


def test_nan_propagates():
    integral = Integral(Atmosphere(), WAVELENGTH, WEIGHTS)
    for method in ["direct", "tabulate"]:
        result = integral(values={AIRMASS: [1.5, np.nan]}, method=method)
        assert np.isfinite(result[0])
        assert np.isnan(result[1])


def test_scalar_only_model():
    """A model that takes one parameter value at a time is looped over."""
    ctx = context(200)
    expected = Integral(Blackbody() * Dust(), WAVELENGTH, WEIGHTS)(ctx, method="direct")
    integral = Integral(Blackbody() * ScalarDust(), WAVELENGTH, WEIGHTS)
    for method in ["direct", "tabulate"]:
        np.testing.assert_allclose(integral(ctx, method=method), expected, rtol=1e-5)


def test_constant_term():
    integral = Integral(Blackbody() + Atmosphere(), WAVELENGTH, WEIGHTS)
    result = integral(values={AIRMASS: [1, 2]})
    expected = (
        evaluate(Blackbody() + Atmosphere(), WAVELENGTH, values={AIRMASS: [1, 2]})
        @ WEIGHTS
    )
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(
        Integral(Const1D(3), WAVELENGTH, WEIGHTS)(), 3 * WEIGHTS.sum()
    )


def test_small_chunks():
    ctx = context(37)
    expected = Integral(source(), WAVELENGTH, WEIGHTS)(ctx, method="direct")
    chunked = Integral(source(), WAVELENGTH, WEIGHTS, chunk_size=3 * WAVELENGTH.size)
    np.testing.assert_allclose(chunked(ctx, method="direct"), expected, rtol=1e-14)


def test_linear_interpolation_on_a_coarse_grid():
    coarse = Variable("coarse", grid=Grid(1, 2, 3))

    class Coarse(Fittable1DModel):
        airmass = Extrinsic(coarse)

        @staticmethod
        def evaluate(x, airmass):
            return Atmosphere.evaluate(x, airmass)

    integral = Integral(Coarse(), WAVELENGTH, WEIGHTS)
    values = {coarse: np.linspace(1, 2, 11)}
    np.testing.assert_allclose(
        integral(values=values, method="tabulate"),
        integral(values=values, method="direct"),
        rtol=1e-2,
    )


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown method"):
        Integral(Atmosphere(), WAVELENGTH, WEIGHTS)(values={AIRMASS: 1}, method="fast")


def test_invalid_wavelengths():
    with pytest.raises(ValueError, match="one-dimensional"):
        Integral(Atmosphere(), WAVELENGTH[np.newaxis], WEIGHTS[np.newaxis])
    with pytest.raises(ValueError, match="same shape"):
        Integral(Atmosphere(), WAVELENGTH, WEIGHTS[:-1])
    with pytest.raises(ValueError, match="at least two points"):
        trapezoid_weights([1.0])


def test_describe():
    integral = Integral(
        source() + VariableBlackbody() + Blackbody(), WAVELENGTH, WEIGHTS
    )
    assert sorted(str(integral).splitlines()) == [
        (
            "1 * InverseSquare * integral(Atmosphere * Blackbody * Dust)"
            "  [airmass: 32 points, ebv: 48 points]"
        ),
        "1 * integral(Blackbody)  [constant]",
        "1 * integral(VariableBlackbody)  [direct only: temperature]",
    ]
    names = [v.name for v in integral.variables]
    assert sorted(names) == ["airmass", "distance", "ebv", "temperature"]


def test_trapezoid_weights_integrate_exactly_linear_functions():
    x = np.sort(np.random.default_rng(0).uniform(0, 1, 50))
    exact = x[-1] ** 2 + x[-1] - x[0] ** 2 - x[0]
    np.testing.assert_allclose((2 * x + 1) @ trapezoid_weights(x), exact)


def test_table_validation():
    with pytest.raises(ValueError, match="does not match"):
        Table([AIRMASS], np.ones(3))
    with pytest.raises(ValueError, match="not finite"):
        Table([AIRMASS], np.full(AIRMASS.grid.num, np.inf))
    with pytest.raises(ValueError, match="no grid"):
        Table([Variable("gridless")], np.ones(4))
    signed = Table([AIRMASS], np.linspace(-1, 1, AIRMASS.grid.num))
    assert not signed.log
    # Data linear in the grid coordinate, log(airmass), vanish at its middle.
    np.testing.assert_allclose(signed({AIRMASS: np.sqrt(10)}), 0, atol=1e-12)


def test_each_variable_is_resolved_once_per_call():
    calls = []
    airmass = Variable(
        "airmass",
        resolve=lambda c: calls.append(1) or np.full(3, 1.5),
        grid=AIRMASS.grid,
    )
    a, b = Atmosphere(), Atmosphere()
    a.airmass.variable = b.airmass.variable = airmass
    Integral(a + b * Dust(), WAVELENGTH, WEIGHTS)({"ebv": np.zeros(3)})
    assert len(calls) == 1
