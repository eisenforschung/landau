"""How often does ``PolyFit("auto")`` pick the parameter count the data was made with?

``"auto"`` selects a count from leave-one-out errors: the smallest count whose mean squared
error is within one standard error of the best (``landau.interpolate.basic._select_nparam``).
Three selections are compared on polynomials of a known parameter count with Gaussian noise
added, as the fraction of 200 random draws in which the count comes back exactly:

* ``lasso``: a degree-ten polynomial in the raw ``x`` under an L1 penalty of 1e-8, counting
  the coefficients above 1e-10, the pre-fit this selection replaced;
* ``loo min``: the count with the smallest leave-one-out error;
* ``loo 1se``: the one-standard-error rule, what ``PolyFit("auto")`` does.

Each is run with ``x`` on the unit interval and on 300-2000 (kelvin); the data are the same
polynomial in the scaled coordinate, so a selection that depends on the units of ``x`` shows
as two different columns.  Noise is given as a fraction of the peak-to-peak range of ``y``.

A second table follows the selected count into the fit.  ``"auto"`` only picks the count;
the fit is ``PolyFit(count)``, a ridge regression on raw monomials, which is not conditioned
the way the selection is.  For an Einstein-solid ``F(T)`` on several temperature windows it
lists the count, the largest error of that fit on a dense grid, and the same for a
least-squares fit of the same count in a Chebyshev basis.

Run from the repo root, about half a minute:

    python benchmarks/auto_nparam.py

Measured 2026-12-01 (numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1):

    fraction of 200 draws with the count recovered

      n  count   noise      lasso unit    lasso K  loo min unit  loo min K  loo 1se unit  loo 1se K
     15      2   1e-06            0.00       0.00          0.68       0.68          0.92       0.92
     15      2   1e-03            0.00       0.00          0.69       0.69          0.91       0.91
     15      2   3e-02            0.00       0.00          0.66       0.66          0.93       0.93
     15      4   1e-06            0.00       0.96          0.68       0.68          0.85       0.85
     15      4   1e-03            0.00       0.94          0.68       0.68          0.85       0.85
     15      4   3e-02            0.00       0.95          0.71       0.71          0.88       0.88
     15      6   1e-06            0.00       0.00          0.70       0.70          0.84       0.84
     15      6   1e-03            0.00       0.00          0.70       0.70          0.81       0.81
     15      6   3e-02            0.00       0.00          0.72       0.72          0.78       0.78
     40      2   1e-06            0.00       0.00          0.64       0.64          0.99       0.99
     40      2   1e-03            0.00       0.00          0.66       0.66          0.98       0.98
     40      2   3e-02            0.00       0.00          0.67       0.67          0.98       0.98
     40      4   1e-06            0.00       0.94          0.64       0.64          0.97       0.97
     40      4   1e-03            0.00       0.96          0.70       0.70          0.96       0.96
     40      4   3e-02            0.00       0.92          0.69       0.69          0.97       0.97
     40      6   1e-06            0.00       0.00          0.69       0.69          0.90       0.90
     40      6   1e-03            0.00       0.00          0.61       0.61          0.92       0.92
     40      6   3e-02            0.00       0.00          0.67       0.67          0.94       0.94

    counts returned over all of the above

        lasso unit  [10, 11]
           lasso K  [3, 4]
      loo min unit  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
         loo min K  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      loo 1se unit  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
         loo 1se K  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    the selected count carried into the fit, Einstein F(T), 40 samples, errors in eV/atom

        window (K)   count   PolyFit(count)   Chebyshev least squares
          100-2000       9          2.0e-05                   2.0e-05
          300-3000      10          1.3e-05                   1.3e-05
            10-300      10          1.5e-06                   1.5e-06
         1000-1100       5          3.5e-06                   3.1e-10

The lasso recovers four parameters on kelvin because three or four is all it returns there,
whatever the data; on the unit interval it returns ten or eleven.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.polynomial import chebyshev
from scipy.constants import Boltzmann, eV
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from landau.interpolate import PolyFit
from landau.interpolate.basic import _AUTO_MAX_NPARAM, _loo_errors, _unit_interval

DRAWS = 200
KELVIN = (300.0, 2000.0)
kB = Boltzmann / eV


def lasso_count(x, y):
    reg = make_pipeline(PolynomialFeatures(10), Lasso(1e-8, fit_intercept=False))
    reg.fit(x.reshape(-1, 1), y)
    return int(np.sum(np.abs(reg.steps[-1][1].coef_) > 1e-10))


def loo_min_count(x, y):
    n = min(_AUTO_MAX_NPARAM, len(x) - 1)
    errors = _loo_errors(chebyshev.chebvander(_unit_interval(x), n - 1), y)
    return int(np.argmin(np.square(errors).mean(axis=0))) + 1


def loo_1se_count(x, y):
    return len(PolyFit("auto").fit(x, y).coefficients)


SELECTIONS = {"lasso": lasso_count, "loo min": loo_min_count, "loo 1se": loo_1se_count}


def report_recovery():
    rng = np.random.default_rng(0)
    print(f"fraction of {DRAWS} draws with the count recovered\n")
    header = "".join(f"{name + ' unit':>14}{name + ' K':>11}" for name in SELECTIONS)
    print(f"{'n':>3} {'count':>6} {'noise':>7}  {header}")
    returned = {(name, unit): set() for name in SELECTIONS for unit in ("unit", "K")}
    for n in (15, 40):
        for count in (2, 4, 6):
            for noise in (1e-6, 1e-3, 3e-2):
                hits = {key: 0 for key in returned}
                for _ in range(DRAWS):
                    unit = np.sort(rng.uniform(0.0, 1.0, n))
                    coefficients = rng.uniform(0.3, 1.0, count) * rng.choice([-1.0, 1.0], count)
                    y = chebyshev.chebval(_unit_interval(unit), coefficients)
                    y = y + noise * np.ptp(y) * rng.normal(size=n)
                    for label, x in (("unit", unit), ("K", KELVIN[0] + (KELVIN[1] - KELVIN[0]) * unit)):
                        for name, select in SELECTIONS.items():
                            selected = select(x, y)
                            returned[name, label].add(selected)
                            hits[name, label] += selected == count
                row = "".join(
                    f"{hits[name, 'unit'] / DRAWS:14.2f}{hits[name, 'K'] / DRAWS:11.2f}" for name in SELECTIONS
                )
                print(f"{n:3d} {count:6d} {noise:7.0e}  {row}")
    print("\ncounts returned over all of the above\n")
    for (name, unit), counts in returned.items():
        print(f"{name + ' ' + unit:>14}  {sorted(counts)}")


def einstein(T, theta=300.0, E0=-3.5):
    """Free energy per atom of an Einstein solid, eV."""
    return E0 + 3 * kB * T * np.log(2 * np.sinh(theta / (2 * T)))


def report_fit():
    print("\nthe selected count carried into the fit, Einstein F(T), 40 samples, errors in eV/atom\n")
    print(f"{'window (K)':>14} {'count':>7} {'PolyFit(count)':>16} {'Chebyshev least squares':>25}")
    for lo, hi in ((100.0, 2000.0), (300.0, 3000.0), (10.0, 300.0), (1000.0, 1100.0)):
        T = np.linspace(lo, hi, 40)
        dense = np.linspace(lo, hi, 500)
        fit = PolyFit("auto").fit(T, einstein(T))
        count = len(fit.coefficients)
        reference = chebyshev.Chebyshev.fit(T, einstein(T), count - 1)
        print(f"{f'{lo:g}-{hi:g}':>14} {count:7d} {np.abs(fit(dense) - einstein(dense)).max():16.1e} "
              f"{np.abs(reference(dense) - einstein(dense)).max():25.1e}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Lasso's convergence and Ridge's conditioning on raw monomials
        report_recovery()
        report_fit()
