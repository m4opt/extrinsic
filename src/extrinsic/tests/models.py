"""Toy spectral models of a source and the night sky, shared by the tests."""

import numpy as np
from astropy.modeling import Fittable1DModel, Parameter

from .. import (
    Achromatic,
    Asinh,
    Extrinsic,
    ExtrinsicModel,
    Grid,
    Log,
    Variable,
    trapezoid_weights,
)

AIRMASS = Variable(
    "airmass",
    resolve=lambda c: 1 / np.clip(np.sin(np.radians(c["altitude"])), 0.1, None),
    # Scattered light grows like log(airmass) near the zenith, so space the
    # grid logarithmically.
    grid=Grid(1, 10, 32, Log()),
)
EBV = Variable("ebv", resolve=lambda c: c["ebv"], grid=Grid(0, 3, 48, Asinh(0.3)))
MOON_SEPARATION = Variable(
    "moon_separation", resolve=lambda c: c["moon_separation"], grid=Grid(0, 180, 48)
)
DISTANCE = Variable("distance", resolve=lambda c: c["distance"])
ECLIPTIC_LATITUDE = Variable(
    "ecliptic_latitude", resolve=lambda c: c["ecliptic_latitude"]
)
REDSHIFT = Variable("redshift", resolve=lambda c: c["redshift"], grid=Grid(0, 0.5, 24))
# A variable that changes the shape of a spectrum but has no grid.
TEMPERATURE = Variable("temperature", resolve=lambda c: c["temperature"])

WAVELENGTH = np.linspace(0.3, 1.1, 801)  # micron
BANDPASS = np.exp(-0.5 * ((WAVELENGTH - 0.48) / 0.05) ** 4)
WEIGHTS = trapezoid_weights(WAVELENGTH) * BANDPASS


class Blackbody(Fittable1DModel):
    """Planck spectrum, in arbitrary units."""

    temperature = Parameter(default=6000)

    @staticmethod
    def evaluate(x, temperature):
        """Evaluate the model."""
        return 1 / (x**5 * np.expm1(14388 / (x * temperature)))


class VariableBlackbody(Blackbody):
    """Planck spectrum whose temperature is a variable with no grid."""

    temperature = Extrinsic(TEMPERATURE)


class Redshift(Fittable1DModel):
    """Map observed wavelength to rest wavelength."""

    redshift = Extrinsic(REDSHIFT)

    @staticmethod
    def evaluate(x, redshift):
        """Evaluate the model."""
        return x / (1 + redshift)


class InverseSquare(Achromatic):
    """Dimming with distance."""

    distance = Extrinsic(DISTANCE)

    @staticmethod
    def value(distance):
        """Compute the factor."""
        return (10 / distance) ** 2


class Dust(ExtrinsicModel):
    """Interstellar extinction."""

    ebv = Extrinsic(EBV)

    @staticmethod
    def evaluate(x, ebv):
        """Evaluate the model."""
        return 10 ** (-0.4 * ebv * 3.1 * (0.55 / x) ** 1.3)


class ScalarDust(Dust):
    """Interstellar extinction that accepts only one reddening at a time."""

    vectorized = False

    @staticmethod
    def evaluate(x, ebv):
        """Evaluate the model."""
        assert np.ndim(ebv) == 0
        return Dust.evaluate(x, ebv)


class Atmosphere(ExtrinsicModel):
    """Rayleigh and aerosol extinction in the atmosphere."""

    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, airmass):
        """Evaluate the model."""
        return 10 ** (-0.4 * airmass * (0.12 * (0.55 / x) ** 4 + 0.05))


class Airglow(Fittable1DModel):
    """Emission lines and continuum from the upper atmosphere."""

    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, airmass):
        """Evaluate the model."""
        lines = sum(
            a * np.exp(-0.5 * ((x - mu) / 0.004) ** 2)
            for a, mu in ((3, 0.5577), (2, 0.6300), (5, 0.7600), (8, 0.8650))
        )
        return airmass * (0.2 * x**2 + lines)


class Zodiacal(Fittable1DModel):
    """Sunlight scattered by interplanetary dust."""

    @staticmethod
    def evaluate(x):
        """Evaluate the model."""
        return Blackbody.evaluate(x, 5800) * 1e3


class EclipticBrightening(Achromatic):
    """Brightening of zodiacal light toward the ecliptic."""

    ecliptic_latitude = Extrinsic(ECLIPTIC_LATITUDE)

    @staticmethod
    def value(ecliptic_latitude):
        """Compute the factor."""
        return 1 + 2 * np.cos(np.radians(ecliptic_latitude)) ** 4


class Moonlight(Fittable1DModel):
    """Moonlight scattered into the line of sight."""

    moon_separation = Extrinsic(MOON_SEPARATION)
    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, moon_separation, airmass):
        """Evaluate the model."""
        rayleigh = (0.55 / x) ** 4 * (1 + np.cos(np.radians(moon_separation)) ** 2)
        mie = 3 * np.exp(-moon_separation / 40)
        return (rayleigh + mie) * (1 - 10 ** (-0.4 * 0.15 * airmass)) * 50


def source():
    """Return a reddened source at a distance, seen through the atmosphere."""
    return Blackbody(temperature=9000) * InverseSquare() * Dust() * Atmosphere()


def sky():
    """Return airglow plus zodiacal light seen through the atmosphere."""
    return Airglow() + Zodiacal() * EclipticBrightening() * Atmosphere()


def context(shape, seed=0):
    """Return random observing conditions for targets of a given shape."""
    rng = np.random.default_rng(seed)
    return {
        "altitude": rng.uniform(15, 90, shape),
        "ebv": rng.uniform(0, 3, shape),
        "moon_separation": rng.uniform(5, 175, shape),
        "distance": rng.uniform(40, 400, shape),
        "ecliptic_latitude": rng.uniform(-90, 90, shape),
        "temperature": rng.uniform(4000, 20000, shape),
        "redshift": rng.uniform(0, 0.5, shape),
    }
