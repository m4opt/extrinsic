#########
extrinsic
#########

Astropy model parameters that get their values at evaluation time from shared
variables (airmass, reddening, sky position, time), with automatic factoring of
spectral models into fast, tabulated count-rate integrals.

An exposure time calculator for a survey integrates a spectral model through a
bandpass for every target at every time. The model is a compound of a source
and of things between it and the detector: dust, the atmosphere, scattered
moonlight, zodiacal light. Most of those parts depend on quantities that are
not known when the model is built, and each part depends on only a few of
them. ``extrinsic`` lets models declare those quantities as shared variables,
rearranges the compound model into a sum of terms that each depend on as few
variables as possible, and tabulates each term's integral over a grid of only
its own variables. Evaluating the count rate for a million target-times then
costs a handful of small interpolations.

.. code-block:: python

    import numpy as np
    from astropy.modeling import Fittable1DModel
    from extrinsic import (
        Achromatic, Extrinsic, Grid, Integral, Log, Variable, trapezoid_weights)

    AIRMASS = Variable(
        "airmass",
        resolve=lambda context: 1 / np.sin(np.radians(context["altitude"])),
        grid=Grid(1, 4, 32, Log()),
    )
    DISTANCE = Variable("distance", resolve=lambda context: context["distance"])


    class Atmosphere(Fittable1DModel):
        airmass = Extrinsic(AIRMASS)

        @staticmethod
        def evaluate(x, airmass):
            return 10 ** (-0.4 * airmass * 0.1 * (0.55 / x) ** 4)


    class InverseSquare(Achromatic):
        distance = Extrinsic(DISTANCE)

        @staticmethod
        def value(distance):
            return distance**-2


    x = np.linspace(0.4, 0.6, 201)  # micron
    bandpass = np.exp(-0.5 * ((x - 0.5) / 0.03) ** 2)
    integral = Integral(
        InverseSquare() * Atmosphere(), x, trapezoid_weights(x) * bandpass)
    integral({"altitude": [90, 30], "distance": [1, 2]})

See the `documentation <https://extrinsic.readthedocs.io/>`_ for a guide and
the API, and `examples/night_sky.py <examples/night_sky.py>`_ for a source and
a night sky with moonlight, evaluated for 24,000 target-times.

*******
License
*******

``extrinsic`` is licensed under a 3-clause BSD style license. See
`LICENSE.rst <LICENSE.rst>`_.
