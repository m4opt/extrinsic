#####
Guide
#####

The problem
===========

An exposure time calculator needs the count rate of a source and of the sky
background through a bandpass,

.. math::

    C = \int f(\lambda; \theta) \, T(\lambda) \, d\lambda,

for every target at every time that a scheduler might consider: often
thousands of fields times dozens of visits. The spectral model :math:`f` is a
compound of many parts. A source is dimmed by distance, reddened by dust, and
extinguished by the atmosphere; the sky is airglow, zodiacal light, and
scattered moonlight, each extinguished or brightened in its own way. The
parameters :math:`\theta` of those parts, such as airmass, reddening, and the
separation from the Moon, are not known when the model is built. They depend
on where and when the telescope points.

Integrating the whole model once per target-time costs a full spectrum per
target-time. But each part of the model depends on only a few of the
parameters, and the integral is linear. Expanding the model into a sum of
products and pulling out the factors that do not depend on wavelength leaves
integrals that each depend on one or two parameters. Each of those can be
tabulated once over a modest grid of its own parameters and interpolated for
every target-time.

``extrinsic`` does this for any compound :mod:`astropy.modeling` model. Models
declare which of their parameters are left to evaluation time and which
shared variable supplies each of them; :class:`~extrinsic.Integral` does the
algebra and the tabulation.

Variables
=========

A :class:`~extrinsic.Variable` is a quantity that models share and that is
known only at evaluation time. It has a function that computes it from an
*observing context*, which can be any object: here, a dictionary of arrays.
It also has a :class:`~extrinsic.Grid` over which integrals that depend on it
will be tabulated.

>>> import numpy as np
>>> from extrinsic import Asinh, Grid, Log, Variable
>>> AIRMASS = Variable(
...     "airmass",
...     resolve=lambda context: 1 / np.sin(np.radians(context["altitude"])),
...     grid=Grid(1, 4, 32, Log()),
... )
>>> EBV = Variable(
...     "ebv", resolve=lambda context: context["ebv"], grid=Grid(0, 2, 48, Asinh(0.2))
... )
>>> DISTANCE = Variable("distance", resolve=lambda context: context["distance"])

A variable that only scales a model by a factor independent of wavelength,
like ``DISTANCE`` here, is never tabulated, so it needs no grid. Variables are
compared by identity: two models that use ``AIRMASS`` share one axis of any
table, and its value is computed once per evaluation.

Extrinsic parameters
====================

A model refers to a variable through an :class:`~extrinsic.Extrinsic`
parameter, declared on the model class in place of
:class:`~astropy.modeling.Parameter`. Deriving the model from
:class:`~extrinsic.ExtrinsicModel`, a
:class:`~astropy.modeling.Fittable1DModel`, also lets it be called directly
within an observing context, as described below:

>>> from extrinsic import Extrinsic, ExtrinsicModel
>>> class Atmosphere(ExtrinsicModel):
...     """Rayleigh scattering, with wavelength in micron."""
...
...     airmass = Extrinsic(AIRMASS)
...
...     @staticmethod
...     def evaluate(x, airmass):
...         return 10 ** (-0.4 * airmass * 0.1 * (0.55 / x) ** 4)
>>> class Dust(ExtrinsicModel):
...     ebv = Extrinsic(EBV)
...
...     @staticmethod
...     def evaluate(x, ebv):
...         return 10 ** (-0.4 * 3.1 * ebv * (0.55 / x) ** 1.3)

An instance leaves the parameter to its variable unless it is given a value:

>>> Atmosphere().airmass.deferred
True
>>> Atmosphere(airmass=1.2).airmass.deferred
False

An instance can be bound to a different variable without affecting the
class or other instances, for example to model the atmosphere at a second
site:

>>> OTHER_AIRMASS = Variable("other_airmass", grid=Grid(1, 4, 32, Log()))
>>> elsewhere = Atmosphere()
>>> elsewhere.airmass.variable = OTHER_AIRMASS
>>> Atmosphere().airmass.variable
Variable('airmass')

A parameter declared as ``Extrinsic()``, with no variable, has to be bound to
one on each instance before it is evaluated. This suits a class whose
instances each stand for a different quantity.

``evaluate`` receives the variable's values as arrays that broadcast against
the wavelength, so it should be written with NumPy operations that
broadcast. A model that can only take one value at a time can say so with a
class attribute ``vectorized = False``, and will be called in a loop.

Achromatic factors
==================

A factor that does not depend on wavelength comes out of every integral, so
its variables never need to be tabulated. Derive it from
:class:`~extrinsic.Achromatic` and define ``value`` instead of ``evaluate``:

>>> from extrinsic import Achromatic
>>> class InverseSquare(Achromatic):
...     distance = Extrinsic(DISTANCE)
...
...     @staticmethod
...     def value(distance):
...         return distance**-2

Any other model can declare itself achromatic with a class attribute
``achromatic = True``.

Factoring
=========

:func:`~extrinsic.factorize` rearranges a compound model into a sum of
:class:`~extrinsic.Term`. It expands products of sums, gathers constants into
a number, and separates achromatic factors from the *kernel* that has to be
integrated:

>>> from astropy.modeling import Fittable1DModel
>>> from astropy.modeling.models import Const1D
>>> from extrinsic import factorize
>>> class Source(Fittable1DModel):
...     @staticmethod
...     def evaluate(x):
...         return x**-2
>>> class Airglow(Fittable1DModel):
...     airmass = Extrinsic(AIRMASS)
...
...     @staticmethod
...     def evaluate(x, airmass):
...         return airmass * np.exp(-0.5 * ((x - 0.5577) / 0.002) ** 2)
>>> model = (Const1D(2) * InverseSquare() * Source() * Dust() + Airglow()) * Atmosphere()
>>> for term in factorize(model):
...     print(term, term.variables)
1 * integral(Airglow * Atmosphere) (Variable('airmass'),)
2 * InverseSquare * integral(Atmosphere * Dust * Source) (Variable('airmass'), Variable('ebv'))

The source term depends on airmass and reddening, and the airglow term on
airmass alone; neither table has a distance axis.

Factoring handles ``+``, ``-``, ``*``, ``/``, and ``**`` with a constant
exponent. Parts that do not expand into products, such as the reciprocal of a
sum, are kept whole as a single factor. So is a composition with ``|``, such
as a redshift applied to a rest-frame spectrum, except a composition with
:class:`~astropy.modeling.functional_models.Scale` or
:class:`~astropy.modeling.functional_models.Multiply` by a constant, which is
how synphot scales a spectrum by a number and which counts as multiplication.
Note that astropy does not allow a bare number in a compound model, so a
constant is written as :class:`~astropy.modeling.functional_models.Const1D`.
Only :class:`~astropy.modeling.functional_models.Const1D` itself is taken as
a constant; a subclass may override ``evaluate``, as synphot's
``ConstFlux1D`` does to convert units.

Integrals
=========

An :class:`~extrinsic.Integral` takes the model, the wavelengths at which to
sample it, and quadrature weights that include the bandpass. Here, a top-hat
bandpass and the trapezoidal rule:

>>> from extrinsic import Integral, trapezoid_weights
>>> x = np.linspace(0.45, 0.6, 1501)
>>> bandpass = ((x > 0.5) & (x < 0.58)).astype(float)
>>> integral = Integral(model, x, trapezoid_weights(x) * bandpass)
>>> print(integral)
1 * integral(Airglow * Atmosphere)  [airmass: 32 points]
2 * InverseSquare * integral(Atmosphere * Dust * Source)  [airmass: 32 points, ebv: 48 points]

Calling it with a context returns the integral for every target. Variables
broadcast against each other, so a context with targets along one axis and
times along another gives a result for every pair:

>>> rng = np.random.default_rng(0)
>>> context = {
...     "altitude": np.linspace(20, 90, 6),  # one per time
...     "ebv": rng.uniform(0, 1, (2000, 1)),  # one per target
...     "distance": rng.uniform(1, 2, (2000, 1)),
... }
>>> integral(context).shape
(2000, 6)

Values of variables can also be given directly, and take precedence over the
context:

>>> integral(context, values={AIRMASS: 1.0}).shape
(2000, 1)

Each term is either integrated directly, once per target, or interpolated
from a table over a grid of its variables. With ``method="auto"``, the
default, a term is tabulated when all of its variables have grids and there
are at least as many targets as points in its table. A table is computed the
first time it is needed and kept for every later call, so the cost of
tabulating is paid once per :class:`~extrinsic.Integral`. The direct method
is always available and is the reference for checking accuracy:

>>> direct = integral(context, method="direct")
>>> tabulated = integral(context, method="tabulate")
>>> bool(np.max(np.abs(tabulated / direct - 1)) < 1e-5)
True

To see a whole spectrum, rather than its integral, use
:func:`~extrinsic.evaluate`, which evaluates the model without factoring it:

>>> from extrinsic import evaluate
>>> evaluate(model, x, context).shape
(2000, 6, 1501)

Observing contexts
==================

Within a ``with`` block, :func:`~extrinsic.using` makes a context apply to
every :class:`~extrinsic.Integral` and :func:`~extrinsic.evaluate` that is not
given one. Each variable is computed from the context once in the block,
however many integrals use it:

>>> from extrinsic import using
>>> with using(context):
...     integral().shape
(2000, 6)

Within the block, a model derived from :class:`~extrinsic.ExtrinsicModel` can
also be called with the wavelength alone, as other libraries such as synphot
call models. The values of its variables go to ``evaluate`` as they are, so
they have to broadcast against the wavelength; :func:`~extrinsic.evaluate`
instead appends an axis for the wavelength.

>>> with using({"altitude": np.array([[90.0], [30.0]])}):
...     Atmosphere()(np.array([0.4, 0.55]))
array([[0.71948457, 0.91201084],
       [0.51765805, 0.83176377]])

Outside any block, calling the model raises an error:

>>> Atmosphere()(0.55)
Traceback (most recent call last):
    ...
ValueError: no value for variable 'airmass': pass a context or its values, or evaluate within a `with extrinsic.using(context):` block

A library that wraps :func:`~extrinsic.using` in its own function can give
each variable a ``missing`` message that tells its users how to supply the
context.

Accuracy
========

Tables interpolate with cubic splines in the grids' coordinates. Integrals
that are never negative, which is almost all of them, are interpolated in
their logarithm, which makes extinction, an exponential in airmass and
reddening, nearly linear. The best grid scale is the one in which the
logarithm of the integral is smoothest:

* :class:`~extrinsic.Linear` for a variable that enters an exponent, such as
  airmass in an extinction.
* :class:`~extrinsic.Log` for a variable that enters as a power, such as
  airmass in scattered light, which grows like :math:`1 - 10^{-kX}`.
* :class:`~extrinsic.Asinh` for a variable that is usually near zero but has
  a long tail, such as reddening.

With 32 to 48 points per axis, these give relative errors of a few parts in a
million for the models in the tests. A grid covers a fixed range, and the
result for a target never depends on the other targets. Values outside a
grid's range raise an error rather than extrapolate; NaN values give NaN.

Limitations
===========

* Wavelengths and parameters are plain floats in units that the models agree
  on. Models with :class:`~astropy.units.Quantity` inputs are not supported.
* Every leaf model must take one input and return one output. Model sets and
  the ``&`` operator are not supported.
* The weights are fixed when the :class:`~extrinsic.Integral` is created. A
  bandpass that itself depends on a variable can be written as a factor of the
  model instead.
