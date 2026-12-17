"""
Count rates of a source and of the night sky for many targets and times.

A reddened source at a distance, seen through the atmosphere, and a sky of
airglow, zodiacal light, and scattered moonlight. The count rates through a
blue bandpass are computed for 4000 targets at 6 times, both by integrating
the whole model for every target-time and by factoring it into tabulated
integrals. Wavelengths are in micron.
"""

import time

import numpy as np
from astropy.modeling import Fittable1DModel, Parameter

from extrinsic import (
    Achromatic,
    Asinh,
    Extrinsic,
    Grid,
    Integral,
    Log,
    Variable,
    trapezoid_weights,
)

# The observing context is a dictionary of arrays: per-target quantities have
# shape (targets, 1) and per-visit quantities have shape (targets, times).
AIRMASS = Variable(
    "airmass",
    resolve=lambda c: 1 / np.sin(np.radians(c["altitude"])),
    grid=Grid(1, 4, 32, Log()),
    description="Airmass of the line of sight.",
)
EBV = Variable(
    "ebv",
    resolve=lambda c: np.minimum(0.03 / np.abs(np.sin(np.radians(c["b"]))), 3),
    grid=Grid(0, 3, 48, Asinh(0.3)),
    description="Reddening E(B-V) from a slab of Galactic dust.",
)
MOON_SEPARATION = Variable(
    "moon_separation",
    resolve=lambda c: c["moon_separation"],
    grid=Grid(0, 180, 48),
    description="Angle between the target and the Moon, in degrees.",
)
DISTANCE = Variable("distance", resolve=lambda c: c["distance"])
ECLIPTIC_LATITUDE = Variable("ecliptic_latitude", resolve=lambda c: c["beta"])


class Blackbody(Fittable1DModel):
    temperature = Parameter(default=6000)

    @staticmethod
    def evaluate(x, temperature):
        return 1 / (x**5 * np.expm1(14388 / (x * temperature)))


class InverseSquare(Achromatic):
    distance = Extrinsic(DISTANCE)

    @staticmethod
    def value(distance):
        return (10 / distance) ** 2


class Dust(Fittable1DModel):
    ebv = Extrinsic(EBV)

    @staticmethod
    def evaluate(x, ebv):
        return 10 ** (-0.4 * ebv * 3.1 * (0.55 / x) ** 1.3)


class Atmosphere(Fittable1DModel):
    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, airmass):
        return 10 ** (-0.4 * airmass * (0.12 * (0.55 / x) ** 4 + 0.05))


class Airglow(Fittable1DModel):
    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, airmass):
        lines = sum(
            a * np.exp(-0.5 * ((x - mu) / 0.004) ** 2)
            for a, mu in ((3, 0.5577), (2, 0.6300), (5, 0.7600), (8, 0.8650))
        )
        return airmass * (0.2 * x**2 + lines)


class Zodiacal(Fittable1DModel):
    @staticmethod
    def evaluate(x):
        return Blackbody.evaluate(x, 5800) * 1e3


class EclipticBrightening(Achromatic):
    ecliptic_latitude = Extrinsic(ECLIPTIC_LATITUDE)

    @staticmethod
    def value(ecliptic_latitude):
        return 1 + 2 * np.cos(np.radians(ecliptic_latitude)) ** 4


class Moonlight(Fittable1DModel):
    """Scattered moonlight: bluer and brighter near the Moon and low down."""

    moon_separation = Extrinsic(MOON_SEPARATION)
    airmass = Extrinsic(AIRMASS)

    @staticmethod
    def evaluate(x, moon_separation, airmass):
        rayleigh = (0.55 / x) ** 4 * (1 + np.cos(np.radians(moon_separation)) ** 2)
        mie = 3 * np.exp(-moon_separation / 20)
        return (rayleigh + mie) * (1 - 10 ** (-0.4 * 0.15 * airmass)) * 50


def main():
    rng = np.random.default_rng(0)
    wavelength = np.linspace(0.30, 1.10, 2000)
    bandpass = np.exp(-0.5 * ((wavelength - 0.48) / 0.05) ** 4)
    weights = trapezoid_weights(wavelength) * bandpass

    n_targets, n_times = 4000, 6
    context = {
        "altitude": rng.uniform(15, 90, (n_targets, n_times)),
        "moon_separation": rng.uniform(5, 175, (n_targets, n_times)),
        "b": rng.uniform(-90, 90, (n_targets, 1)),
        "beta": rng.uniform(-90, 90, (n_targets, 1)),
        "distance": rng.uniform(40, 400, (n_targets, 1)),
    }

    models = {
        "source": Blackbody(temperature=9000) * InverseSquare() * Dust() * Atmosphere(),
        "sky": Airglow()
        + Zodiacal() * EclipticBrightening() * Atmosphere()
        + Moonlight(),
    }
    for name, model in models.items():
        integral = Integral(model, wavelength, weights)
        print(f"{name}:")
        print("  " + str(integral).replace("\n", "\n  "))

        start = time.perf_counter()
        direct = integral(context, method="direct")
        direct_time = time.perf_counter() - start

        start = time.perf_counter()
        integral.tabulate()
        tabulate_time = time.perf_counter() - start

        start = time.perf_counter()
        tabulated = integral(context, method="tabulate")
        interpolate_time = time.perf_counter() - start

        error = np.max(np.abs(tabulated / direct - 1))
        tables = sum(table.size for table in integral.tables.values())
        print(
            f"  {direct.size} target-times: direct {direct_time:.2f} s; "
            f"{tables} tabulated integrals {tabulate_time:.2f} s, "
            f"then {interpolate_time:.3f} s per evaluation; "
            f"max relative error {error:.1e}\n"
        )


if __name__ == "__main__":
    main()
