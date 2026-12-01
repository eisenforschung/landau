"""``"auto"`` parameter counts: the leave-one-out selection and each interpolator that offers it."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.polynomial import chebyshev

from landau.interpolate import (
    SGTE,
    CalphadSurface2DInterpolator,
    PolyFit,
    RedlichKister,
    SGTEInterpolation,
)
from landau.interpolate.basic import (
    _AUTO_MAX_NPARAM,
    _loo_errors,
    _loo_tolerance,
    _redlich_kister_loo,
    _select_nparam,
    _unit_interval,
)

ATOL = 1e-9
"""Agreement asked of quantities that are equal up to rounding."""

# sample ranges an interpolator meets: concentrations, kelvin, a centred scaled volume
RANGES = {"unit": (0.0, 1.0), "kelvin": (300.0, 2000.0), "centred": (-0.5, 0.5)}


def _polynomial(x, cheb_coefficients):
    """A polynomial given by its Chebyshev coefficients on the interval ``x`` covers."""
    return chebyshev.chebval(_unit_interval(x), cheb_coefficients)


def _coefficients(count):
    """``count`` Chebyshev coefficients, each of magnitude 0.3 to 1 so the last one is no rounding error."""
    return arrays(
        float,
        count,
        elements=st.tuples(st.sampled_from([-1.0, 1.0]), st.floats(0.3, 1.0)).map(lambda t: t[0] * t[1]),
    )


# --- the selection ------------------------------------------------------------------------


@settings(deadline=None)
@given(
    y=arrays(float, 9, elements=st.floats(-1.0, 1.0)),
    gaps=arrays(float, 9, elements=st.floats(0.2, 1.0)),
)
def test_loo_errors_are_those_of_refitting_without_each_sample(gaps, y):
    """The closed form against the definition: drop a sample, fit, predict it."""
    # unevenly spaced, but never so close that a degree-five fit through eight samples is ill-defined
    x = np.cumsum(gaps)
    basis = chebyshev.chebvander(_unit_interval(x), 5)
    errors = _loo_errors(basis, y)
    for k in range(basis.shape[1]):
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            parameters = np.linalg.lstsq(basis[keep, : k + 1], y[keep], rcond=None)[0]
            expected = y[i] - basis[i, : k + 1] @ parameters
            np.testing.assert_allclose(errors[i, k], expected, rtol=1e-6, atol=ATOL)


def test_loo_error_is_infinite_where_a_model_reproduces_a_sample_by_construction():
    # three parameters through three samples: every leverage is one, nothing is left to predict
    x = np.array([-1.0, 0.0, 1.0])
    errors = _loo_errors(chebyshev.chebvander(x, 2), np.array([1.0, -2.0, 0.5]))
    assert np.isfinite(errors[:, :2]).all()
    assert np.isinf(errors[:, 2]).all()


def test_select_takes_the_smallest_model_within_one_standard_error():
    # squared errors of the best model: mean 0.1, standard error 0.0071
    best = np.tile([0.05, 0.15], 25)
    stderr = best.std(ddof=1) / np.sqrt(best.size)
    assert 0.105 < 0.1 + stderr < 0.11
    loo = np.sqrt(np.column_stack([np.full(50, 1.0), np.full(50, 0.11), np.full(50, 0.105), best]))
    assert _select_nparam(loo, 0.0) == 3
    assert _select_nparam(loo, 0.0, first=2) == 4


def test_select_ignores_differences_below_the_tolerance():
    loo = np.column_stack([np.full(20, 1e-3), np.full(20, 1e-6), np.full(20, 1e-9)])
    assert _select_nparam(loo, 0.0) == 3
    assert _select_nparam(loo, 1e-5) == 2
    assert _select_nparam(loo, 1e-2) == 1


def test_select_falls_back_to_the_smallest_model_without_usable_errors():
    assert _select_nparam(np.empty((5, 0)), 0.0, first=2) == 2
    assert _select_nparam(np.full((5, 3), np.inf), 0.0, first=2) == 2
    # a model that cannot be cross-validated is never picked over one that can
    assert _select_nparam(np.column_stack([np.ones(5), np.full(5, np.inf)]), 0.0) == 1


def test_tolerance_scales_with_the_data():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    assert _loo_tolerance(1e3 * y) == pytest.approx(1e3 * _loo_tolerance(y))
    # a constant has no spread, so only its rounding is left
    assert 0.0 < _loo_tolerance(np.full(4, 5.0)) < 1e-14
    assert _loo_tolerance(y - 4.0, magnitude=1e6 * y) > _loo_tolerance(y - 4.0)


# --- PolyFit ------------------------------------------------------------------------------


@pytest.mark.parametrize("interval", list(RANGES))
@settings(deadline=None)
@given(data=st.data(), nparam=st.integers(1, 7))
def test_polyfit_auto_recovers_the_parameter_count(interval, data, nparam):
    """Exact polynomial in, its own parameter count out, on any scale of ``x``."""
    x = np.linspace(*RANGES[interval], 20)
    y = _polynomial(x, data.draw(_coefficients(nparam)))
    fit = PolyFit("auto").fit(x, y)
    assert len(fit.coefficients) == nparam
    # the count is all "auto" decides: the fit is the fixed-count one
    np.testing.assert_array_equal(fit.coefficients, PolyFit(nparam).fit(x, y).coefficients)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("noise", [1e-6, 1e-3, 3e-2])
def test_polyfit_auto_recovers_the_parameter_count_under_noise(seed, noise):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(300.0, 2000.0, 40))
    y = _polynomial(x, [-3.5, 0.6, -0.4, 0.8])
    y = y + noise * np.ptp(y) * rng.normal(size=x.size)
    assert len(PolyFit("auto").fit(x, y).coefficients) == 4


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "x_scale, x_shift, y_scale, y_shift",
    [(1700.0, 300.0, 1.0, 0.0), (1e-3, 0.0, 1.0, 0.0), (1.0, 0.0, 96485.0, -3e5), (-2.0, 7.0, 1e-3, 4.0)],
)
def test_polyfit_auto_does_not_depend_on_units(seed, x_scale, x_shift, y_scale, y_shift):
    """Kelvin or a unit interval, eV or J/mol: the same data gets the same count."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, 25))
    y = np.exp(2.0 * x) + 1e-3 * rng.normal(size=x.size)
    reference = len(PolyFit("auto").fit(x, y).coefficients)
    assert reference >= 3  # the exponential is no straight line at this noise
    transformed = PolyFit("auto").fit(x_scale * x + x_shift, y_scale * y + y_shift)
    assert len(transformed.coefficients) == reference


@settings(deadline=None)
@given(n=st.integers(1, 2 * _AUTO_MAX_NPARAM), seed=st.integers(0, 2**32 - 1))
def test_polyfit_auto_never_interpolates_its_samples(n, seed):
    rng = np.random.default_rng(seed)
    count = len(PolyFit("auto").fit(rng.uniform(0.0, 1.0, n), rng.normal(size=n)).coefficients)
    assert 1 <= count <= min(_AUTO_MAX_NPARAM, max(n - 1, 1))


def test_polyfit_auto_counts_distinct_samples():
    # six samples at three distinct x: a parabola would pass through the means exactly
    x = np.repeat([0.0, 0.5, 1.0], 2)
    y = np.array([0.0, 0.1, 1.0, 1.1, 0.3, 0.4])
    assert len(PolyFit("auto").fit(x, y).coefficients) <= 2


def test_polyfit_auto_fits_a_constant_with_one_parameter():
    fit = PolyFit("auto").fit(np.linspace(300.0, 900.0, 12), np.full(12, -3.5))
    np.testing.assert_allclose(fit.coefficients, [-3.5], atol=ATOL)


# --- SGTE ---------------------------------------------------------------------------------

# pl (the T ln T coefficient) first, then ascending powers of T, as G_calphad takes them
SGTE_PARAMETERS = (-3e-5, -3.0, 2e-4, -1e-8, 2e-12, -5e-16)


@pytest.mark.parametrize("nparam", range(2, len(SGTE_PARAMETERS) + 1))
def test_sgte_auto_recovers_the_parameter_count(nparam):
    T = np.linspace(300.0, 2000.0, 30)
    y = SGTEInterpolation(SGTE_PARAMETERS[:nparam])(T)
    fit = SGTE("auto").fit(T, y)
    assert len(fit.parameters) == nparam
    assert fit.parameters == SGTE(nparam).fit(T, y).parameters
    np.testing.assert_allclose(fit(T), y, atol=ATOL)


def test_sgte_auto_fits_at_least_two_parameters():
    T = np.linspace(300.0, 2000.0, 30)
    assert len(SGTE("auto").fit(T, np.full_like(T, -3.5)).parameters) == 2
    # three samples leave room for nothing above the minimum
    assert len(SGTE("auto").fit(T[:3], T[:3] * np.log(T[:3])).parameters) == 2


def test_sgte_auto_selection_is_independent_of_the_energy_unit():
    rng = np.random.default_rng(3)
    T = np.linspace(300.0, 2000.0, 40)
    y = -3.0 + 2e-4 * T - 3e-5 * T * np.log(T) - 1e-8 * T**2 + 1e-5 * rng.normal(size=T.size)
    assert len(SGTE("auto").fit(T, y).parameters) == len(SGTE("auto").fit(T, 96485.0 * y).parameters) == 4


# --- RedlichKister ------------------------------------------------------------------------


def _redlich_kister(c, f0, df, L):
    return f0 + df * c + c * (1 - c) * np.polynomial.polynomial.polyval(2 * c - 1, L)


@settings(deadline=None)
@given(data=st.data(), nparam=st.integers(1, 5))
def test_redlich_kister_auto_recovers_the_parameters(data, nparam):
    c = np.linspace(0.0, 1.0, 14)
    L = data.draw(_coefficients(nparam))
    fit = RedlichKister("auto").fit(c.copy(), _redlich_kister(c, -3.0, 0.2, L))
    assert len(fit.rk_parameters) == nparam
    np.testing.assert_allclose(fit.rk_parameters, L, atol=ATOL)


def test_redlich_kister_auto_recovers_the_parameter_count_under_noise():
    rng = np.random.default_rng(1)
    c = np.linspace(0.0, 1.0, 21)
    f = _redlich_kister(c, -3.0, 0.2, [0.3, -0.1]) + 1e-4 * rng.normal(size=c.size)
    assert len(RedlichKister("auto").fit(c.copy(), f).rk_parameters) == 2


def test_redlich_kister_auto_on_an_ideal_mixture_is_one_vanishing_parameter():
    c = np.linspace(0.0, 1.0, 11)
    fit = RedlichKister("auto").fit(c.copy(), -3.0 + 0.2 * c)
    np.testing.assert_allclose(fit.rk_parameters, [0.0], atol=ATOL)


@pytest.mark.parametrize("interior, expected", [(0, 0), (1, 1), (2, 1)])
def test_redlich_kister_auto_with_too_few_samples_to_select(interior, expected):
    # the fixed-count fit clamps to the interior samples, and "auto" has nothing to compare
    c = np.linspace(0.0, 1.0, interior + 2)
    fit = RedlichKister("auto").fit(c.copy(), -3.0 + 0.4 * c * (1 - c))
    assert len(fit.rk_parameters) == expected


def test_redlich_kister_loo_covers_the_interior_samples_only():
    c = np.linspace(0.0, 1.0, 8)
    errors, mixing = _redlich_kister_loo(c[::-1], _redlich_kister(c, -3.0, 0.2, [0.3])[::-1])
    # six interior samples, so up to five parameters; one already reproduces this mixing term
    assert errors.shape == (6, 5)
    np.testing.assert_allclose(mixing, 0.3 * (c * (1 - c))[1:-1], atol=ATOL)
    np.testing.assert_allclose(errors, 0.0, atol=ATOL)


# --- CalphadSurface2DInterpolator ----------------------------------------------------------


def test_calphad_surface_auto_recovers_one_count_and_each_temperature_order():
    T, c = np.meshgrid(np.linspace(300.0, 900.0, 7), np.linspace(0.0, 1.0, 12))
    L0 = 0.3 - 1e-4 * T  # linear in T
    L1 = -0.1  # constant
    H = -3.0 + 1e-4 * T + 0.2 * c + c * (1 - c) * (L0 + L1 * (2 * c - 1))
    surface = CalphadSurface2DInterpolator(num_coeffs="auto", coeff_poly_order="auto").fit(
        T.ravel(), c.ravel(), H.ravel()
    )
    assert [len(model.coefficients) for model in surface._L_models] == [2, 1]
    np.testing.assert_allclose(surface.slice_at(450.0).rk_parameters, [0.3 - 1e-4 * 450.0, -0.1], atol=1e-7)


@pytest.mark.parametrize("num_coeffs", [3, 4, 5, 8])
def test_calphad_surface_fits_one_count_to_isotherms_of_different_sizes(num_coeffs):
    """A fixed count is capped once, by the sparsest isotherm, not per isotherm."""
    # the 300 K isotherm has four samples between its terminals, the others nine
    isotherms = {Ti: np.linspace(0.0, 1.0, 6 if Ti == 300.0 else 11) for Ti in np.linspace(300.0, 900.0, 5)}
    T = np.concatenate([np.full(c.size, Ti) for Ti, c in isotherms.items()])
    c = np.concatenate(list(isotherms.values()))
    H = _redlich_kister(c, -3.0, 0.2, [0.3, -0.1, 0.05])
    surface = CalphadSurface2DInterpolator(num_coeffs=num_coeffs).fit(T, c, H)
    expected = np.zeros(min(num_coeffs, 4))
    expected[:3] = [0.3, -0.1, 0.05]
    for Ti in isotherms:
        np.testing.assert_allclose(surface.slice_at(Ti).rk_parameters, expected, atol=1e-7)


def test_calphad_surface_with_an_isotherm_of_terminals_only_is_the_chord_everywhere():
    isotherms = {Ti: np.linspace(0.0, 1.0, 2 if Ti == 300.0 else 11) for Ti in np.linspace(300.0, 900.0, 5)}
    T = np.concatenate([np.full(c.size, Ti) for Ti, c in isotherms.items()])
    c = np.concatenate(list(isotherms.values()))
    H = _redlich_kister(c, -3.0, 0.2, [0.3])
    surface = CalphadSurface2DInterpolator().fit(T, c, H)
    cg = np.linspace(0.0, 1.0, 5)
    for Ti in isotherms:
        assert surface.slice_at(Ti).rk_parameters.size == 0
        np.testing.assert_allclose(surface.slice_at(Ti)(cg), -3.0 + 0.2 * cg, atol=1e-7)


def test_calphad_surface_auto_pools_isotherms_of_different_sizes():
    # the 300 K isotherm has four interior samples, the others nine; the count is shared
    isotherms = {Ti: np.linspace(0.0, 1.0, 6 if Ti == 300.0 else 11) for Ti in np.linspace(300.0, 900.0, 5)}
    T = np.concatenate([np.full(c.size, Ti) for Ti, c in isotherms.items()])
    c = np.concatenate(list(isotherms.values()))
    H = _redlich_kister(c, -3.0, 0.2, [0.3, -0.1, 0.05])
    surface = CalphadSurface2DInterpolator(num_coeffs="auto").fit(T, c, H)
    for Ti in isotherms:
        np.testing.assert_allclose(surface.slice_at(Ti).rk_parameters, [0.3, -0.1, 0.05], atol=1e-7)
