"""Fits do not depend on the units of ``x`` and ``y``.

Fitting ``(a*x + b, s*y + t)`` must give the fit of ``(x, y)`` in the new units: evaluated
at ``a*x + b`` it returns ``s*f(x) + t``.  A fitter that solves in the raw numbers it is
handed fails this as soon as ``x`` is a temperature in kelvin or ``y`` an energy in J/mol.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.polynomial import Polynomial, chebyshev

from landau.interpolate import (
    SGTE,
    PolyFit,
    RedlichKister,
    SGTEInterpolation,
    SoftplusFit,
    SplineFit,
    StitchedFit,
    WhitneyTemperatureInterpolator,
)
from landau.interpolate.basic import PolynomialInterpolation
from landau.interpolate.softplus import _softplus

RTOL = 1e-9
"""Deviation allowed between a fit and the same fit in other units, relative to the range of ``y``."""

U = np.linspace(0.0, 1.0, 30)
DENSE = np.linspace(0.0, 1.0, 301)


def _shape(u):
    """A smooth curve on the unit interval that none of the fitters reproduces exactly."""
    return np.exp(1.5 * u) - 2.0 * u**2 + 0.3 * np.sin(4.0 * u)


# (scale, shift) of x and of y
X_UNITS = {
    "kelvin": (1700.0, 300.0),
    "narrow window far from zero": (100.0, 1000.0),
    "volume": (2.0, 11.0),
    "small numbers": (1e-3, 0.0),
    "reversed": (-1.0, 1.0),
}
Y_UNITS = {
    "J/mol": (96485.0, 0.0),
    "meV": (1e-3, 0.0),
    "offset": (1.0, -1e3),
    "J/mol with offset": (96485.0, -3e5),
}

# every 1-D fitter whose model is the same in any affine coordinate
AFFINE_X = {
    "PolyFit(4)": PolyFit(4),
    "PolyFit(8)": PolyFit(8),
    "PolyFit('auto')": PolyFit("auto"),
    "SplineFit": SplineFit(),
    "StitchedFit(PolyFit(4))": StitchedFit(PolyFit(4)),
    "SoftplusFit(linear)": SoftplusFit(loss="linear"),
    "WhitneyTemperatureInterpolator": WhitneyTemperatureInterpolator(),
}


def _deviation(interpolator, x_units, y_units, x=U, dense=DENSE, shape=_shape):
    (a, b), (s, t) = x_units, y_units
    reference = interpolator.fit(x, shape(x))(dense)
    transformed = interpolator.fit(a * x + b, s * shape(x) + t)(a * dense + b)
    return np.abs(transformed - (s * reference + t)).max() / (abs(s) * np.ptp(shape(x)))


@pytest.mark.parametrize("y_units", list(Y_UNITS))
@pytest.mark.parametrize("x_units", list(X_UNITS))
@pytest.mark.parametrize("name", list(AFFINE_X))
def test_fit_is_independent_of_the_units_of_x_and_y(name, x_units, y_units):
    assert _deviation(AFFINE_X[name], X_UNITS[x_units], Y_UNITS[y_units]) < RTOL


@pytest.mark.parametrize("y_units", list(Y_UNITS))
@pytest.mark.parametrize("nparam", [2, 3, 4, 6, 8])
def test_sgte_is_independent_of_the_energy_unit(nparam, y_units):
    # T ln T ties the model to the zero of temperature, so only y may change
    T = 300.0 + 1700.0 * U

    def shape(T):
        return -3.0 + 2e-4 * T - 3e-5 * T * np.log(T) - 1e-8 * T**2 + 1e-4 * np.sin(T / 300.0)

    assert _deviation(SGTE(nparam), (1.0, 0.0), Y_UNITS[y_units], x=T, dense=300.0 + 1700.0 * DENSE, shape=shape) < RTOL


@pytest.mark.parametrize("y_units", list(Y_UNITS))
@pytest.mark.parametrize("nparam", [1, 3, 6])
def test_redlich_kister_is_independent_of_the_energy_unit(nparam, y_units):
    (s, t), c = Y_UNITS[y_units], U
    reference = RedlichKister(nparam).fit(c.copy(), _shape(c))(DENSE)
    transformed = RedlichKister(nparam).fit(c.copy(), s * _shape(c) + t)(DENSE)
    assert np.abs(transformed - (s * reference + t)).max() / (s * np.ptp(_shape(c))) < RTOL


def test_softplus_default_loss_is_independent_of_an_energy_offset():
    # its f_scale is a residual size in the units of y, so a rescaled y is a different fit by design
    assert _deviation(SoftplusFit(), (1.0, 0.0), (1.0, -1e3)) < RTOL
    assert _deviation(SoftplusFit(), X_UNITS["kelvin"], (1.0, -1e3)) < RTOL


@pytest.mark.parametrize("scale", [1.0, 1e-3, 96485.0])
def test_softplus_default_loss_recovers_a_two_term_curve_in_any_energy_unit(scale):
    x = np.linspace(-1.0, 1.0, 201)
    y = scale * (2.0 * _softplus(2.25 * x) + 2.0 * _softplus(-2.0 * (x + 1.0)))
    fit = SoftplusFit(n_softplus=2, max_nfev=2000).fit(x, y)
    # in J/mol the residuals are far above f_scale and the robust loss converges less tightly
    assert np.sqrt(np.mean((fit(x) - y) ** 2)) < 1e-2 * np.ptp(y)


# --- PolyFit and the polynomial it returns ---------------------------------------------------


def test_polyfit_reaches_least_squares_accuracy_on_a_narrow_window_far_from_zero():
    T = np.linspace(1000.0, 1100.0, 40)
    dense = np.linspace(1000.0, 1100.0, 400)

    def einstein(T):
        return -3.5 + 3 * 8.617333e-5 * T * np.log(2 * np.sinh(300.0 / (2 * T)))

    for nparam in (3, 5):
        fit = PolyFit(nparam).fit(T, einstein(T))
        least_squares = chebyshev.Chebyshev.fit(T, einstein(T), nparam - 1)
        error = np.abs(fit(dense) - einstein(dense)).max()
        assert error < 2.0 * np.abs(least_squares(dense) - einstein(dense)).max()


def _scaled(coefficients, shift, scale):
    """The polynomial with ascending ``coefficients`` in ``(x - shift) / scale``."""
    return PolynomialInterpolation(
        Polynomial(coefficients, domain=[shift - scale, shift + scale], window=[-1.0, 1.0])
    )


@settings(deadline=None)
@given(
    scaled=arrays(float, st.integers(1, 6), elements=st.floats(-1.0, 1.0)),
    shift=st.floats(-2000.0, 2000.0),
    scale=st.floats(0.5, 2000.0),
)
def test_scaled_polynomial_agrees_with_its_expansion_in_x(scaled, shift, scale):
    """``coefficients``, ``poly``, ``deriv`` and the call describe one polynomial in ``x``."""
    p = _scaled(scaled, shift, scale)
    x = shift + scale * np.linspace(-1.0, 1.0, 7)
    expected = np.polynomial.polynomial.polyval((x - shift) / scale, scaled)
    np.testing.assert_allclose(p(x), expected, atol=1e-12)
    assert len(p.coefficients) == len(scaled)  # vanishing leading coefficients are kept
    # the expansion in x cancels, by up to (|shift| / scale + 1)**degree
    cancellation = (abs(shift) / scale + 1.0) ** (len(scaled) - 1)
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(x, p.coefficients), expected, atol=1e-13 * cancellation)
    np.testing.assert_allclose(p.poly(x), expected, atol=1e-13 * cancellation)
    slope = np.polynomial.polynomial.polyval((x - shift) / scale, np.polynomial.polynomial.polyder(scaled)) / scale
    np.testing.assert_allclose(p.deriv()(x), slope, atol=1e-12)
    assert isinstance(p.deriv(), PolynomialInterpolation)


def test_roots_are_in_x():
    # (u - 0.5) * (u + 0.25) * (u**2 + 1) in u = (x - 1050) / 50
    scaled = np.polynomial.polynomial.polyfromroots([0.5, -0.25, 1j, -1j]).real
    roots = _scaled(scaled, 1050.0, 50.0).roots()
    real = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
    np.testing.assert_allclose(real, [1037.5, 1075.0], atol=1e-9)
    assert np.count_nonzero(np.abs(roots.imag) > 1.0) == 2


def test_poly1d_constructor_is_the_unscaled_polynomial():
    p = PolynomialInterpolation(np.poly1d([2.0, 3.0, 1.0]))
    np.testing.assert_array_equal(p.coefficients, [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(p.poly.coeffs, [2.0, 3.0, 1.0])
    np.testing.assert_allclose(np.sort(p.roots()), [-1.0, -0.5], atol=1e-12)


def test_polyfit_of_a_constant_keeps_its_parameter_count():
    fit = PolyFit(3).fit(np.linspace(300.0, 900.0, 10), np.full(10, -3.5))
    np.testing.assert_allclose(fit.coefficients, [-3.5, 0.0, 0.0], atol=1e-12)


def test_polyfit_of_one_sample_is_that_value():
    fit = PolyFit(1).fit(np.array([500.0]), np.array([-3.5]))
    assert fit(500.0) == pytest.approx(-3.5, abs=1e-12)


# --- SGTE --------------------------------------------------------------------------------------


@settings(deadline=None)
@given(
    signs=arrays(float, 5, elements=st.sampled_from([-1.0, 1.0])),
    sizes=arrays(float, 5, elements=st.floats(0.3, 1.0)),
    nparam=st.integers(2, 5),
)
def test_sgte_recovers_its_parameters(signs, sizes, nparam):
    """Parameters of physical size in, the same parameters out."""
    T = np.linspace(300.0, 2000.0, 30)
    # each term contributes of order 1 eV at 1000 K
    parameters = tuple((signs * sizes * [1e-4, 1.0, 1e-3, 1e-6, 1e-9])[:nparam])
    y = SGTEInterpolation(parameters)(T)
    fit = SGTE(nparam).fit(T, y)
    np.testing.assert_allclose(fit(T), y, atol=1e-11)
    np.testing.assert_allclose(fit.parameters, parameters, rtol=1e-6)
