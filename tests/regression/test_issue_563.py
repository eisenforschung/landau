"""Regression: FastInterpolatingPhase compares the branches of a miscibility gap at their minima (#563).

Ranking the branches by their nearest grid nodes picks the wrong one close to the coexistence
potential, because a node lies above its minimum by up to ``f'' * h**2 / 8``.
"""

import numpy as np
import pytest
import scipy.optimize as so
import scipy.special as se

from landau import FastInterpolatingPhase, LinePhase
from landau.interpolate import RedlichKister
from landau.phases import S, kB

ATOL_C = 1e-6


def _phase(e_mix, nparam):
    controls = [
        LinePhase(f"l{i}", fixed_concentration=float(c), line_energy=float(-2.8 + 0.45 * c + e_mix(c)))
        for i, c in enumerate(np.linspace(0, 1, 25))
    ]
    return FastInterpolatingPhase("liquid", controls, add_entropy=True, interpolator=RedlichKister(nparam))


SUBREGULAR = _phase(lambda c: c * (1 - c) * (0.2 + 0.05 * (1 - 2 * c)), 2)


def _branches(phase, T, mu):
    """``(phi, c)`` of the outermost minima of ``f(c) - mu*c``, root-found without the solver under test."""
    fe = phase._get_interpolation(T)
    slope = fe.deriv()

    def residual(u):
        return slope(se.expit(u)) + kB * T * u - mu

    u = np.linspace(-30, 30, 6001)
    r = residual(u)
    minima = np.flatnonzero((r[:-1] < 0) & (r[1:] >= 0))
    cs = [float(se.expit(so.brentq(residual, u[i], u[i + 1], xtol=1e-14))) for i in minima[[0, -1]]]
    return [(float(fe(c) - T * S(c) - mu * c), c) for c in cs]


def _coexistence(phase, T):
    """Potential at which both branches are equally stable, bracketed by the spinodal."""
    slope = phase._get_interpolation(T).deriv()
    c = np.linspace(1e-4, 1 - 1e-4, 100001)
    mu = slope(c) + kB * T * se.logit(c)
    unstable = np.flatnonzero(np.diff(mu) < 0)
    width = mu[unstable[0]] - mu[unstable[-1] + 1]

    def difference(m):
        (left, _), (right, _) = _branches(phase, T, m)
        return left - right

    return so.brentq(difference, mu[unstable[-1] + 1] + 1e-3 * width, mu[unstable[0]] - 1e-3 * width, xtol=1e-14)


# the gap closes near 1294.1 K; at 1291 K it is about 14 grid cells wide
@pytest.mark.parametrize("T", [400.0, 700.0, 1000.0, 1200.0, 1291.0])
@pytest.mark.parametrize("offset", [1e-6, 1e-7, 1e-8, 1e-9])
def test_stable_branch_on_both_sides_of_coexistence(T, offset):
    mu = _coexistence(SUBREGULAR, T)
    for side, sign in ((0, -1), (1, 1)):
        shifted = mu + sign * offset
        branches = _branches(SUBREGULAR, T, shifted)
        assert branches[1][1] - branches[0][1] > 0.01
        assert min(branches) == branches[side]
        assert SUBREGULAR.concentration(T, shifted) == pytest.approx(branches[side][1], abs=ATOL_C)
        assert SUBREGULAR.semigrand_potential(T, shifted) == pytest.approx(branches[side][0], abs=1e-12)
