import copy

import numpy as np
import pytest
from astropy.modeling import Fittable1DModel

from .. import Achromatic, Extrinsic, Variable, deferred_variables, variables
from .models import AIRMASS, Airglow, Atmosphere, InverseSquare, Moonlight, sky


def test_variable_resolves_a_context():
    altitude = Variable("altitude", resolve=lambda c: c["alt"])
    result = altitude({"alt": [10, 20]})
    assert result.dtype == float
    np.testing.assert_array_equal(result, [10, 20])


def test_variable_without_resolve():
    with pytest.raises(ValueError, match="pass its values explicitly"):
        Variable("x")({})


def test_variables_compare_by_identity():
    assert Variable("x") != Variable("x")
    x = Variable("x")
    assert len({x, x, Variable("x")}) == 2
    assert repr(x) == "Variable('x')"


def test_copies_of_a_variable_are_the_variable():
    assert copy.copy(AIRMASS) is AIRMASS
    assert copy.deepcopy(AIRMASS) is AIRMASS
    assert copy.deepcopy({"a": [AIRMASS]})["a"][0] is AIRMASS


def test_extrinsic_parameter_keeps_its_variable():
    """Instances, compound models and copies all refer to the same variable."""
    model = Atmosphere()
    assert isinstance(model.airmass, Extrinsic)
    assert model.airmass.variable is AIRMASS
    assert copy.deepcopy(model).airmass.variable is AIRMASS
    assert model.copy().airmass.variable is AIRMASS
    assert (Atmosphere() * Airglow()).left.airmass.variable is AIRMASS


def test_extrinsic_parameter_defaults():
    param = Atmosphere().airmass
    assert param.deferred
    assert param.fixed
    assert np.isnan(param.value)

    named = Variable("named", description="A described variable.")

    class Model(Fittable1DModel):
        p = Extrinsic(named)

        @staticmethod
        def evaluate(x, p):
            return x * p

    assert Model().p.__doc__ == "A described variable."


def test_a_given_value_fixes_the_parameter():
    assert not Atmosphere(airmass=1.5).airmass.deferred
    assert deferred_variables(Atmosphere(airmass=1.5)) == {}
    assert variables(Atmosphere(airmass=1.5) * Airglow()) == (AIRMASS,)


def test_rebinding_one_instance():
    other = Variable("other")
    model = Atmosphere()
    model.airmass.variable = other
    assert deferred_variables(model) == {"airmass": other}
    assert Atmosphere().airmass.variable is AIRMASS


def test_variables_of_a_compound_model():
    """Each variable is listed once, in order of first appearance."""
    assert [v.name for v in variables(sky())] == ["airmass", "ecliptic_latitude"]
    names = [v.name for v in variables(sky() + Moonlight())]
    assert names == ["airmass", "ecliptic_latitude", "moon_separation"]


def test_achromatic_broadcasts_against_wavelength():
    result = InverseSquare(distance=5)(np.linspace(1, 2, 3))
    np.testing.assert_array_equal(result, [4, 4, 4])
    assert InverseSquare.achromatic


def test_achromatic_needs_value():
    class Incomplete(Achromatic):
        pass

    with pytest.raises(NotImplementedError):
        Incomplete()(1.0)
