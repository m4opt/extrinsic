import numpy as np
import pytest
from astropy.modeling.models import Const1D

from .. import Extrinsic, Integral, Variable, active_context, evaluate, using
from .models import (
    AIRMASS,
    WAVELENGTH,
    WEIGHTS,
    Airglow,
    Atmosphere,
    Blackbody,
    Dust,
    InverseSquare,
    context,
    source,
)


def test_integral_uses_the_active_context():
    ctx = context(20)
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    with using(ctx) as active:
        assert active is ctx
        assert active_context() is ctx
        result = integral()
    assert active_context() is None
    np.testing.assert_array_equal(result, integral(ctx))


def test_explicit_context_overrides_the_active_one():
    integral = Integral(source(), WAVELENGTH, WEIGHTS)
    with using(context(5, seed=1)):
        result = integral(context(5, seed=2))
    np.testing.assert_array_equal(result, integral(context(5, seed=2)))


def test_nested_blocks():
    with using("outer"):
        with using("inner"):
            assert active_context() == "inner"
        assert active_context() == "outer"


def test_each_variable_is_resolved_once_per_block():
    calls = []
    airmass = Variable(
        "airmass",
        resolve=lambda c: calls.append(1) or np.full((3, 1), 1.5),
        grid=AIRMASS.grid,
    )
    a, b = Atmosphere(), Airglow()
    a.airmass.variable = b.airmass.variable = airmass
    with using({}):
        Integral(a, WAVELENGTH, WEIGHTS)()
        Integral(a + b, WAVELENGTH, WEIGHTS)()
        a(WAVELENGTH)
    assert len(calls) == 1
    with using({}):
        a(WAVELENGTH)
    assert len(calls) == 2


def test_evaluate_uses_the_active_context():
    ctx = context(4)
    with using(ctx):
        result = evaluate(source(), WAVELENGTH)
    np.testing.assert_array_equal(result, evaluate(source(), WAVELENGTH, ctx))


def test_no_context():
    with pytest.raises(ValueError, match=r"extrinsic\.using"):
        Integral(Atmosphere(), WAVELENGTH, WEIGHTS)()
    with pytest.raises(ValueError, match=r"extrinsic\.using"):
        Atmosphere()(WAVELENGTH)


def test_message_for_a_missing_context():
    model = Atmosphere()
    model.airmass.variable = Variable("airmass", missing="Say where you are.")
    with pytest.raises(ValueError, match="^Say where you are.$"):
        model(WAVELENGTH)


def test_calling_a_model_directly():
    """Context arrays broadcast against the wavelength as given."""
    ctx = context((3, 1))
    with using(ctx):
        result = Atmosphere()(WAVELENGTH)
    expected = evaluate(Atmosphere(), WAVELENGTH, ctx)[:, 0]
    assert result.shape == (3, WAVELENGTH.size)
    np.testing.assert_allclose(result, expected)


def test_calling_a_compound_model_directly():
    """Compound models call their leaves, which take values from the context."""
    model = Const1D(2) * Blackbody() * InverseSquare() * Dust() * Atmosphere()
    ctx = context((3, 1))
    with using(ctx):
        result = model(WAVELENGTH)
    np.testing.assert_allclose(result, evaluate(model, WAVELENGTH, ctx)[:, 0])


def test_calling_a_model_without_deferred_parameters():
    """Such a model is called by astropy as usual, with no context needed."""
    np.testing.assert_allclose(
        Atmosphere(airmass=2)(WAVELENGTH),
        Atmosphere.evaluate(WAVELENGTH, 2),
    )


def test_calling_a_model_with_extra_arguments():
    with using(context(1)), pytest.raises(TypeError, match="exactly one"):
        Atmosphere()(WAVELENGTH, with_bounding_box=True)


def test_unbound_parameter():
    class Unbound(Atmosphere):
        airmass = Extrinsic()

    model = Unbound()
    with pytest.raises(ValueError, match="not bound to a variable"):
        Integral(model, WAVELENGTH, WEIGHTS)
    model.airmass.variable = AIRMASS
    np.testing.assert_allclose(
        Integral(model, WAVELENGTH, WEIGHTS)(values={AIRMASS: 1.2}),
        Integral(Atmosphere(), WAVELENGTH, WEIGHTS)(values={AIRMASS: 1.2}),
    )
    assert Unbound().airmass.variable is None
