"""Do the 1-D fits depend on the units their samples are given in?

A fit of ``(a*x + b, s*y + t)`` should be the fit of ``(x, y)`` in other units: evaluated at
``a*x + b`` it should return ``s*f(x) + t``.  The first table lists, per interpolator and
per choice of units, the largest deviation from that on a dense grid, as a fraction of the
range of ``y``.  The data are one smooth curve on the unit interval; ``x`` is mapped to a
temperature range in kelvin, a narrow one far from zero, volumes around 12 cubic Angstrom
and numbers of order 1e-3, ``y`` to J/mol and to an offset of -1000.  ``SGTE`` and
``RedlichKister`` are tied to the zero of temperature and to concentrations, so only ``y``
changes for them.

The second table is ``SoftplusFit`` with its default loss on 150 random two-term softplus
curves, as the fraction recovered to 3 % of their range, with ``y`` in three units.  Its
``f_scale`` is a residual size in the units of ``y``, so a rescaled ``y`` is a different fit
by design and the first table does not apply; whether the fit still converges does.

Run from the repo root, about two minutes:

    python benchmarks/fit_units.py

Measured 2026-12-01 (numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1):

    deviation from the same fit in other units, as a fraction of the range of y

                                                    x           J/mol   offset -1000
    PolyFit(4)                          unit interval         4.8e-16        9.1e-14
    PolyFit(4)                             300-2000 K         4.8e-16        9.1e-14
    PolyFit(4)                            1000-1100 K         1.3e-15        9.1e-14
    PolyFit(4)                              11-13 A^3         1.3e-15        9.1e-14
    PolyFit(4)                                 0-1e-3         4.8e-16        9.1e-14
    PolyFit(8)                          unit interval         2.8e-15        9.1e-14
    PolyFit(8)                             300-2000 K         7.1e-15        9.1e-14
    PolyFit(8)                            1000-1100 K         7.3e-15        9.1e-14
    PolyFit(8)                              11-13 A^3         2.4e-15        9.1e-14
    PolyFit(8)                                 0-1e-3         8.9e-15        9.1e-14
    StitchedFit(PolyFit(4))             unit interval         4.8e-16        9.1e-14
    StitchedFit(PolyFit(4))                300-2000 K         4.8e-16        9.1e-14
    StitchedFit(PolyFit(4))               1000-1100 K         1.3e-15        9.1e-14
    StitchedFit(PolyFit(4))                 11-13 A^3         1.3e-15        9.1e-14
    StitchedFit(PolyFit(4))                    0-1e-3         4.8e-16        9.1e-14
    SplineFit()                         unit interval         9.6e-16        5.4e-13
    SplineFit()                            300-2000 K         1.4e-15        4.5e-13
    SplineFit()                           1000-1100 K         2.6e-15        4.5e-13
    SplineFit()                             11-13 A^3         1.7e-15        3.6e-13
    SplineFit()                                0-1e-3         1.2e-15        4.5e-13
    SoftplusFit(loss='linear')          unit interval         9.6e-16        9.1e-14
    SoftplusFit(loss='linear')             300-2000 K         7.2e-16        9.1e-14
    SoftplusFit(loss='linear')            1000-1100 K         1.2e-15        9.1e-14
    SoftplusFit(loss='linear')              11-13 A^3         9.6e-16        9.1e-14
    SoftplusFit(loss='linear')                 0-1e-3         1.4e-15        9.1e-14
    WhitneyTemperatureInterpolator()    unit interval         7.2e-16        2.7e-13
    WhitneyTemperatureInterpolator()       300-2000 K         1.3e-14        2.7e-13
    WhitneyTemperatureInterpolator()      1000-1100 K         1.1e-14        3.6e-13
    WhitneyTemperatureInterpolator()        11-13 A^3         1.8e-15        1.8e-13
    WhitneyTemperatureInterpolator()           0-1e-3         9.6e-15        2.7e-13
    SGTE(3)                                  as given         1.2e-14        1.1e-12
    SGTE(4)                                  as given         1.2e-14        2.2e-12
    SGTE(8)                                  as given         1.7e-14        3.3e-12
    RedlichKister(3)                         as given         4.8e-16        9.1e-14
    RedlichKister(6)                         as given         4.8e-16        9.1e-14

    SoftplusFit(2), default loss: fraction of 150 two-term curves recovered to 3 % of their range

        y scaled by 1        1.00
        y scaled by 0.001    1.00
        y scaled by 96485    0.99
"""

from __future__ import annotations

import warnings

import numpy as np

from landau.interpolate import (
    SGTE,
    PolyFit,
    RedlichKister,
    SoftplusFit,
    SplineFit,
    StitchedFit,
    WhitneyTemperatureInterpolator,
)
from landau.interpolate.softplus import _softplus

U = np.linspace(0.0, 1.0, 30)
DENSE = np.linspace(0.0, 1.0, 301)
X_UNITS = {
    "unit interval": (1.0, 0.0),
    "300-2000 K": (1700.0, 300.0),
    "1000-1100 K": (100.0, 1000.0),
    "11-13 A^3": (2.0, 11.0),
    "0-1e-3": (1e-3, 0.0),
}
Y_UNITS = {"J/mol": (96485.0, 0.0), "offset -1000": (1.0, -1e3)}
AFFINE = {
    "PolyFit(4)": PolyFit(4),
    "PolyFit(8)": PolyFit(8),
    "StitchedFit(PolyFit(4))": StitchedFit(PolyFit(4)),
    "SplineFit()": SplineFit(),
    "SoftplusFit(loss='linear')": SoftplusFit(loss="linear"),
    "WhitneyTemperatureInterpolator()": WhitneyTemperatureInterpolator(),
}


def shape(u):
    return np.exp(1.5 * u) - 2.0 * u**2 + 0.3 * np.sin(4.0 * u)


def free_energy(T):
    return -3.0 + 2e-4 * T - 3e-5 * T * np.log(T) - 1e-8 * T**2 + 1e-4 * np.sin(T / 300.0)


def deviation(interpolator, x_units, y_units, x=U, dense=DENSE, curve=shape):
    (a, b), (s, t) = x_units, y_units
    reference = interpolator.fit(x.copy(), curve(x))(dense)
    transformed = interpolator.fit(a * x + b, s * curve(x) + t)(a * dense + b)
    return np.abs(transformed - (s * reference + t)).max() / (abs(s) * np.ptp(curve(x)))


def report_units():
    print("deviation from the same fit in other units, as a fraction of the range of y\n")
    print(f"{'':34} {'x':>14} " + "".join(f"{name:>15}" for name in Y_UNITS))
    for name, interpolator in AFFINE.items():
        for x_name, x_units in X_UNITS.items():
            row = "".join(f"{deviation(interpolator, x_units, y_units):15.1e}" for y_units in Y_UNITS.values())
            print(f"{name:34} {x_name:>14} {row}")
    T, dense_T = 300.0 + 1700.0 * U, 300.0 + 1700.0 * DENSE
    fixed_x = {f"SGTE({n})": (SGTE(n), T, dense_T, free_energy) for n in (3, 4, 8)}
    fixed_x |= {f"RedlichKister({n})": (RedlichKister(n), U, DENSE, shape) for n in (3, 6)}
    for name, (interpolator, x, dense, curve) in fixed_x.items():
        row = "".join(
            f"{deviation(interpolator, (1.0, 0.0), y_units, x, dense, curve):15.1e}" for y_units in Y_UNITS.values()
        )
        print(f"{name:34} {'as given':>14} {row}")


def report_softplus():
    x = np.linspace(-1.0, 1.0, 201)
    print("\nSoftplusFit(2), default loss: fraction of 150 two-term curves recovered to 3 % of their range\n")
    for scale in (1.0, 1e-3, 96485.0):
        rng = np.random.default_rng(0)
        recovered = 0
        for _ in range(150):
            a1, b1, c1 = rng.uniform(0.5, 3), rng.uniform(1, 6), rng.uniform(-1, 1)
            a2, b2, c2 = rng.uniform(0.5, 3), -rng.uniform(1, 6), rng.uniform(-1, 1)
            y = scale * (a1 * _softplus(b1 * (x + c1)) + a2 * _softplus(b2 * (x + c2)) + rng.uniform(-3, 3))
            fit = SoftplusFit(2, max_nfev=2000).fit(x, y)
            recovered += np.sqrt(np.mean((fit(x) - y) ** 2)) < 0.03 * np.ptp(y)
        print(f"    y scaled by {scale:<8g} {recovered / 150:.2f}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report_units()
        report_softplus()
