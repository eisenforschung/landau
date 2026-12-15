from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
import warnings

import numpy as np
import numpy.typing as npt
from numpy.polynomial import chebyshev, legendre, polynomial
from scipy.interpolate import UnivariateSpline
from scipy.special import xlogy
try:
    import polyfit
except ImportError:
    polyfit = None

from scipy.constants import Boltzmann, eV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LinearRegression
from scipy.optimize import least_squares

kB = Boltzmann / eV


def _scalarize(x):
    """Collapse a 0-d numpy result to a Python scalar; pass everything else through.

    The interpolation callables and phase methods promise a Python scalar out
    when given scalar input; broadcasting through ``np.asarray`` / ``np.vectorize``
    otherwise leaves 0-d arrays. This is the central place to undo that.
    """
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return x.item()
    return x


def G_calphad(T, pl, *p):
    T_arr = np.asarray(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = T_arr * np.log(T_arr) * pl + sum(pi * T_arr**i for i, pi in enumerate(p))
    g = np.where(np.isclose(T_arr, 0), p[0], g)
    if T_arr.ndim == 0:
        return g.item()
    return g


_AUTO_MAX_NPARAM = 10
"""Largest parameter count ``"auto"`` considers."""
_AUTO_RTOL = float(np.sqrt(np.finfo(float).eps))
"""Leave-one-out errors below this fraction of the spread of the data count as zero."""


def _loo_errors(basis, y):
    """Leave-one-out errors of every leading-column least-squares fit on ``basis``.

    Column ``k`` holds, per sample, the error of predicting that sample from a fit of the
    first ``k + 1`` columns of ``basis`` to all the other samples.  No fit is repeated: for
    a linear model the error is the ordinary residual over one minus the sample's leverage,
    and both accumulate column by column over one QR factorisation, whose orthonormal
    columns span the same nested models as ``basis`` whatever its conditioning.  A sample
    a model reproduces by construction (leverage one) cannot be predicted from the others;
    its error is infinite.
    """
    q, _ = np.linalg.qr(basis)
    residual = y[:, None] - np.cumsum(q * (q.T @ y), axis=1)
    leverage = np.cumsum(q**2, axis=1)
    return np.divide(
        residual, 1.0 - leverage, out=np.full_like(residual, np.inf), where=leverage < 1.0 - _AUTO_RTOL
    )


def _loo_tolerance(y, magnitude=None):
    """The leave-one-out error below which models cannot be told apart on ``y``.

    ``_AUTO_RTOL`` of the spread of ``y``, plus the rounding of values as large as
    ``magnitude`` (``y`` itself unless it was derived from something larger).
    """
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return 0.0
    magnitude = y if magnitude is None else np.asarray(magnitude, dtype=float)
    return _AUTO_RTOL * np.std(y) + y.size * np.finfo(float).eps * np.abs(magnitude).max()


def _select_nparam(loo, tolerance, first=1):
    """Parameter count picked from leave-one-out errors by the one-standard-error rule.

    Column ``k`` of ``loo`` belongs to the model with ``first + k`` parameters.  Picks the
    smallest model whose mean squared leave-one-out error is within one standard error of
    the smallest one found, or below ``tolerance**2``; ``first`` when ``loo`` has no
    usable column.
    """
    squared = np.square(loo)
    if squared.size == 0:
        return first
    score = squared.mean(axis=0)
    best = int(np.argmin(score))
    if not np.isfinite(score[best]):
        return first
    stderr = squared[:, best].std(ddof=1) / np.sqrt(len(squared)) if len(squared) > 1 else 0.0
    return first + int(np.argmax(score <= max(score[best] + stderr, tolerance**2)))


def _auto_max_nparam(x):
    """Largest count ``"auto"`` may pick on samples at ``x``: one residual degree of freedom is kept."""
    return min(_AUTO_MAX_NPARAM, np.unique(x).size - 1)


def _unit_interval(x):
    """``x`` mapped affinely onto ``[-1, 1]``."""
    lo, hi = np.min(x), np.max(x)
    return (2.0 * x - lo - hi) / (hi - lo)


def _standardize(x):
    """Centre ``x`` on its mean and scale by its standard deviation.

    Returns the standardised array with the ``(shift, scale)`` that reproduce the transform
    on a later input.  :class:`~sklearn.preprocessing.StandardScaler` does the work, so a
    constant input maps to zeros with a unit scale.  Fitters standardise what they raise to
    powers or solve for with absolute tolerances: raw ``T`` (``T**4 ~ 1e12`` over
    400-1600 K) or raw ``1/T`` (``[6e-4, 2.5e-3]``) span many decades.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(np.asarray(x, dtype=float).reshape(-1, 1)).ravel()
    return scaled, float(scaler.mean_[0]), float(scaler.scale_[0])


class Interpolation(ABC):
    """A fitted 1-D interpolation ``f(x)``.

    Subclasses must be callable. :meth:`deriv` returns ``f'`` as another
    :class:`Interpolation`; the default is a vectorised central difference,
    and subclasses with a closed form (polynomials, SGTE, Redlich-Kister)
    override it with the exact derivative.
    """

    @abstractmethod
    def __call__(self, x: npt.ArrayLike) -> np.ndarray | float:
        """Evaluate the interpolation at ``x`` (scalar or array-like)."""
        ...

    def deriv(self) -> "Interpolation":
        """Return ``f'`` as another :class:`Interpolation` (numerical by default)."""
        return NumericalDerivative(self)


class NumericalDerivative(Interpolation):
    """``f'`` by a scale-aware central difference; the generic fallback derivative.

    A single fixed-step central difference (vectorised, no Python-level loop)
    rather than :func:`scipy.differentiate.derivative`, which only exists from
    SciPy 1.15 and would lift the package's ``scipy>=1.11.2`` floor.

    Args:
        func: the interpolation to differentiate.
        step: relative step; the absolute step is ``step * max(1, |x|)``.
    """

    def __init__(self, func: Callable, step: float = 1e-6):
        self.func = func
        self.step = step

    def __call__(self, x: npt.ArrayLike) -> np.ndarray | float:
        x = np.asarray(x, dtype=float)
        h = self.step * np.maximum(1.0, np.abs(x))
        d = (self.func(x + h) - self.func(x - h)) / (2.0 * h)
        return d.item() if d.ndim == 0 else d


class _CallableInterpolation(Interpolation):
    """Adapts a plain callable (closure) into an :class:`Interpolation`.

    Inherits the numerical :meth:`Interpolation.deriv`, so interpolations built
    from closures (stitched, softplus, Whitney) gain a derivative for free.
    """

    def __init__(self, func: Callable):
        self.func = func

    def __call__(self, x: npt.ArrayLike) -> np.ndarray | float:
        return self.func(x)


class PolynomialInterpolation(Interpolation):
    """A polynomial fit with an analytic (polynomial) derivative.

    Wraps a :class:`numpy.polynomial.Polynomial`, whose ``domain`` and ``window`` let
    :class:`PolyFit` keep the coefficients in the standardised coordinate it fits in:
    powers of a temperature in kelvin, or of any ``x`` far from zero compared to its range,
    cancel to rounding error where powers of that coordinate do not.  A
    :class:`numpy.poly1d` is accepted too.  :attr:`coefficients`, :attr:`poly` and
    :meth:`roots` are in ``x``.
    """

    def __init__(self, poly: np.poly1d | polynomial.Polynomial):
        if isinstance(poly, np.poly1d):
            poly = polynomial.Polynomial(poly.coeffs[::-1])
        self.polynomial = poly

    @property
    def coefficients(self) -> np.ndarray:
        """Coefficients in ascending power order: ``c0 + c1*x + c2*x**2 + ...``.

        Expanded from the fitted coordinate, so for inspection and export; evaluate the
        interpolation itself rather than these where ``x`` is far from zero."""
        out = np.zeros(len(self.polynomial.coef))
        expanded = self.polynomial.convert().coef
        out[: len(expanded)] = expanded
        return out

    @property
    def poly(self) -> np.poly1d:
        """The polynomial in ``x`` as a :class:`numpy.poly1d`, built from :attr:`coefficients`."""
        return np.poly1d(self.coefficients[::-1])

    def roots(self) -> np.ndarray:
        """The roots of the polynomial, complex ones included."""
        return self.polynomial.roots()

    def __call__(self, x: npt.ArrayLike) -> np.ndarray | float:
        return self.polynomial(x)

    def deriv(self) -> "Interpolation":
        """The exact derivative polynomial."""
        return PolynomialInterpolation(self.polynomial.deriv())


class Interpolator(ABC):
    """
    This class acts as a factory for an interplation.

    Call :meth:`.fit()` to obtain a specific interpolation.

    Implementations should be hashable and immutable to allow caching in the
    thermodynamics module.
    """

    @abstractmethod
    def fit(self, x, y) -> Interpolation:
        pass


# subclasses for type hinting only; interface the same
class TemperatureInterpolator(Interpolator):
    pass


class ConcentrationInterpolator(Interpolator):
    pass


class FittedSurface(ABC):
    """A fitted 2-D free-energy surface; slices to a 1-D :class:`Interpolation` at fixed T."""

    @abstractmethod
    def slice_at(self, T: float) -> "Interpolation":
        """Return H(c) = f(T,c) + T·S(c) — the entropy-removed free energy — as a 1-D interpolation."""


class SurfaceInterpolator(ABC):
    """Fits a 2-D free-energy surface f(T, c) from flat scattered (T, c, H) samples.

    ``H = f_raw + T·S(c)`` is the entropy-removed free energy (the quantity the
    parent phase solver operates on).  Implementations should be hashable (frozen
    dataclasses satisfy this) so they can be stored as fields in
    :class:`~landau.phases.Surface2DInterpolatingPhase`.
    """

    @abstractmethod
    def fit(
        self,
        T: npt.ArrayLike,
        c: npt.ArrayLike,
        f: npt.ArrayLike,
    ) -> FittedSurface:
        """Fit a surface from flat arrays of (temperature, concentration, entropy-removed free energy).

        Args:
            T: 1-D array of temperatures.
            c: 1-D array of concentrations (same length as T).
            f: 1-D array of entropy-removed free energies H = f_raw + T·S(c).

        Returns:
            A :class:`FittedSurface` whose :meth:`~FittedSurface.slice_at` yields a
            1-D :class:`Interpolation` at any requested temperature.
        """


@dataclass(frozen=True, eq=True)
class PolyFit(TemperatureInterpolator, ConcentrationInterpolator):
    nparam: int | Literal["auto"]
    """Number of parameters.

    ``"auto"`` picks the smallest count, up to ten and always fewer than there are distinct
    samples, whose leave-one-out error is within one standard error of the best one.  The
    errors come from a Chebyshev basis on the sampled interval, so the pick does not depend
    on the units of ``x`` or ``y``; the fit itself is then the one of that fixed count."""
    regularizer_strength: float = 1e-8
    """Strength of L2-norm regularization.

    Applied to the coefficients of the standardised problem the fit solves -- ``x`` and
    ``y`` each centred and divided by their standard deviation -- so it means the same
    whatever the units of ``x`` and ``y``."""
    enforce_curvature: bool = False
    """Ensure that the interpolation has negative curvature as expected for thermodynamic potentials."""

    def _auto_nparam(self, x, y):
        n = _auto_max_nparam(x)
        if n < 1:
            return 1
        return _select_nparam(_loo_errors(chebyshev.chebvander(_unit_interval(x), n - 1), y), _loo_tolerance(y))

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.nparam == "auto":
            nparam = self._auto_nparam(x, y)
        else:
            nparam = self.nparam
        u, shift, scale = _standardize(x)
        v, offset, spread = _standardize(y)
        u = u.reshape(-1, 1)
        if not self.enforce_curvature or polyfit is None:
            if self.enforce_curvature:
                warnings.warn("enforce_curvature=True is only supported when the `polyfit` package from PyPI is installed. "
                              "Falling back to regular fitting.")
            reg = make_pipeline(
                    PolynomialFeatures(nparam - 1),
                    Ridge(self.regularizer_strength, fit_intercept=False)
            )
            reg.fit(u, v)
            coef = reg.steps[-1][1].coef_
        else:
            # standardising x and y keeps concave concave
            reg = polyfit.PolynomRegressor(
                    nparam, lam=self.regularizer_strength
            ).fit(
                    u, v,
                    constraints={0: polyfit.Constraints(curvature="concave")}
            )
            coef = reg.coeffs_
        # ascending powers of the standardised coordinate, back in the units of y
        coef = np.asarray(coef, dtype=float) * spread
        coef[0] += offset
        return PolynomialInterpolation(
            polynomial.Polynomial(coef, domain=[shift - scale, shift + scale], window=[-1.0, 1.0])
        )


@dataclass(frozen=True, eq=True)
class SplineFit(ConcentrationInterpolator):
    """
    Fits data with a univariate B-spline of degree ``degree``.

    Wraps :class:`scipy.interpolate.UnivariateSpline`.  ``smoothing`` selects
    between strict interpolation (``0.0``, the default — the spline passes
    through every sample) and least-squares smoothing (``> 0`` — the spline may
    miss the samples by a total squared residual of ``smoothing`` in exchange
    for a smoother curve).  ``None`` defers to scipy's own default (``s`` equal
    to the number of samples).

    Outside ``[min(x), max(x)]`` the fit continues the boundary spline segment
    (scipy's default ``ext=0``): ``degree=1`` extends linearly, while higher
    degrees follow the edge polynomial and can diverge quickly, so extrapolated
    values should be treated with care.
    """

    degree: int = 3
    """Spline degree ``k`` (3 = cubic).  Clamped to ``len(x) - 1`` so a fit with
    fewer samples than ``degree + 1`` drops to the highest degree the data
    supports."""
    smoothing: float | None = 0.0
    """Smoothing factor ``s`` for :class:`~scipy.interpolate.UnivariateSpline`.
    ``0.0`` interpolates strictly; larger values trade fidelity for smoothness;
    ``None`` uses scipy's default."""

    def fit(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        k = min(self.degree, len(x) - 1)
        spline = UnivariateSpline(x, y, k=k, s=self.smoothing)

        def interpolation(c):
            return _scalarize(spline(c))

        return _CallableInterpolation(interpolation)


@dataclass(frozen=True, eq=True)
class SGTE(TemperatureInterpolator):
    nparam: int | Literal["auto"]
    """Number of parameters: the ``T ln T`` term plus a polynomial with ``nparam - 1`` coefficients.

    ``"auto"`` picks the count, from two up, the way :class:`PolyFit` does."""

    def __post_init__(self):
        assert self.nparam == "auto" or self.nparam > 1, "Must fit at least two parameters!"

    def _auto_nparam(self, x, y):
        n = _auto_max_nparam(x)
        if n < 2:
            return 2
        # polynomials in T of one degree span the same space in any affine coordinate
        basis = np.column_stack([xlogy(x, x), chebyshev.chebvander(_unit_interval(x), n - 2)])
        return _select_nparam(_loo_errors(basis, y)[:, 1:], _loo_tolerance(y), first=2)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        nparam = self.nparam
        if nparam == "auto":
            nparam = self._auto_nparam(x, y)
        # linear in its parameters: least squares on the columns of G_calphad.  T ln T ties
        # the model to the zero of temperature, so the columns are scaled, not T itself
        columns = StandardScaler(with_mean=False)
        basis = columns.fit_transform(np.column_stack([xlogy(x, x)] + [x**i for i in range(nparam - 1)]))
        v, offset, spread = _standardize(y)
        parameters = np.linalg.lstsq(basis, v, rcond=None)[0] * spread / columns.scale_
        parameters[1] += offset
        return SGTEInterpolation(tuple(float(p) for p in parameters))


@dataclass(frozen=True)
class SGTEInterpolation(Interpolation):
    """``G(T) = T*ln(T)*pl + sum_i p_i*T^i`` with the analytic ``dG/dT``."""

    parameters: tuple[float, ...]

    def __call__(self, T: npt.ArrayLike) -> np.ndarray | float:
        return G_calphad(T, *self.parameters)

    def deriv(self) -> Interpolation:
        """The analytic ``dG/dT`` as a callable interpolation."""
        pl, *p = self.parameters

        def dG(T):
            T_arr = np.asarray(T, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = pl * (np.log(T_arr) + 1.0) + sum(i * pi * T_arr ** (i - 1) for i, pi in enumerate(p) if i >= 1)
            return g.item() if g.ndim == 0 else g

        return _CallableInterpolation(dG)


def _redlich_kister_mixing(c, f):
    """Split one isotherm into its chord and the mixing part of its interior samples.

    Returns ``(f0, df, c, mixing)``: the chord ``f0 + df * c`` between the terminals and the
    interior concentrations, sorted, with their samples less the chord.  Several samples at
    one terminal concentration enter the chord by their mean, the way the least-squares fit
    weighs several samples at one interior concentration.
    """
    c = np.asarray(c, dtype=float)
    f = np.asarray(f, dtype=float)
    lo = c == c.min()
    hi = c == c.max()
    f0 = f[lo].mean()
    df = f[hi].mean() - f0
    interior = ~(lo | hi)
    order = np.argsort(c[interior])
    c = c[interior][order]
    return f0, df, c, f[interior][order] - f0 - df * c


def _redlich_kister_loo(c, f):
    """Leave-one-out errors of the Redlich-Kister fits to one isotherm, and its mixing part.

    The errors are those of the interior samples; the terminals fix the chord and carry no
    mixing term.  Column ``k`` belongs to ``k + 1`` parameters.
    """
    _, _, c, mixing = _redlich_kister_mixing(c, f)
    n = _auto_max_nparam(c)
    if n < 1:
        return np.empty((c.size, 0)), mixing
    # Legendre polynomials in 2c - 1 span the same nested models as its powers
    basis = (c * (1 - c))[:, None] * legendre.legvander(2 * c - 1, n - 1)
    return _loo_errors(basis, mixing), mixing


@dataclass(frozen=True, eq=True)
class RedlichKister(ConcentrationInterpolator):
    """
    Fits the "enthalpic" part of a Redlich-Kister expansion, i.e. without the
    ideal configuration entropy.
    """

    nparam: int | Literal["auto"]
    """Number of interaction parameters.

    ``"auto"`` picks the count the way :class:`PolyFit` does, from the leave-one-out errors
    of the samples between the terminals."""

    def __post_init__(self):
        assert self.nparam == "auto" or self.nparam > 0, "Must fit at least one parameter!"

    def fit(self, c, f):
        """
        Beware: You need to manually remove the entropy if included in f.

        Several samples at a terminal concentration are averaged into the chord.
        """
        c = np.asarray(c, dtype=float)
        assert np.isclose(c.min(), 0) and np.isclose(c.max(), 1), "Must include terminals when fitting Redlich-Kister!"
        if self.nparam == "auto":
            loo, mixing = _redlich_kister_loo(c, f)
            nparam = _select_nparam(loo, _loo_tolerance(mixing, f))
        else:
            nparam = self.nparam
        f0, df, c, mixing = _redlich_kister_mixing(c, f)
        nparam = min(nparam, len(c))
        basis = (c * (1 - c))[:, None] * np.vander(2 * c - 1, nparam, increasing=True)
        rk_parameters = np.linalg.lstsq(basis, mixing, rcond=None)[0]
        return RedlichKisterInterpolation(df, f0, rk_parameters)


@dataclass(frozen=True)
class RedlichKisterInterpolation(Interpolation):
    df: float
    """Change in mixing "enthalpy" across composition range."""
    f0: float
    """Absolute "enthalpy" at concentration 0"""
    rk_parameters: np.ndarray[float]
    """Redlich-Kister parameters."""

    @staticmethod
    def _eval_mix(x, *L):
        # np.vander takes 1-D only, so flatten and restore the caller's shape; that
        # keeps the scalar-in/scalar-out contract for a 0-d array and works in N-D.
        # curve_fit passes 1-D and gets 1-D back, unchanged.
        x_arr = np.asarray(x, dtype=float)
        flat = x_arr.ravel()
        pre = flat * (1 - flat)
        vam = np.vander(2 * flat - 1, N=len(L), increasing=True)
        return _scalarize((pre * np.einsum("ij,j->i", vam, L)).reshape(x_arr.shape))

    @staticmethod
    def _eval_mix_derivative(x, *L):
        x_arr = np.asarray(x, dtype=float)
        flat = x_arr.ravel()
        pre = flat * (1 - flat)
        xi = 2 * flat - 1
        x2 = xi**2
        # k=0: algebraically simplifies (0 - xi^2)*xi^(-1) = -xi, avoids 0^(-1) at x=0.5
        terms = [-xi] + [(2 * k * pre - x2) * xi ** (k - 1) for k in range(1, len(L))]
        ds = np.stack(terms)
        return _scalarize((np.asarray(L) @ ds).reshape(x_arr.shape))

    # def fit_derivative(self, c, mu, f0=0, c0=0):
    #     """
    #     Beware: You need to manually remove the entropy if included in mu.
    #     """
    #     # optimization works better if all parameters are on one scale
    #     # df tends to be eV, but *L 1-10meV
    #     # so just center on a rough guess and fit difference to it for df
    #     df_guess = np.median(mu)
    #     nparam = min(len(self.rk_parameters), len(c) - 2)
    #     (self.df, *self.rk_parameters), *_ = so.curve_fit(
    #             lambda c, df, *L: df_guess + df + self._eval_mix_derivative(c, *L),
    #             c, mu, p0=np.zeros(nparam + 1)
    #     )
    #     self.df += df_guess
    #     self.f0 = f0 - self(c0)
    #     return self

    def __call__(self, c: npt.ArrayLike) -> np.ndarray | float:
        return self._eval_mix(c, *self.rk_parameters) + self.f0 + self.df * c

    def deriv(self) -> Interpolation:
        """The analytic ``d/dc`` from :meth:`_eval_mix_derivative`."""
        # d/dc [ mix(c) + f0 + df*c ] = mix'(c) + df
        rk_parameters = self.rk_parameters
        df = self.df
        return _CallableInterpolation(
            lambda c: self._eval_mix_derivative(c, *rk_parameters) + df
        )


class CalphadFittedSurface(FittedSurface):
    """Fitted surface for :class:`CalphadSurface2DInterpolator`.

    Holds the fitted terminal free energies and polynomial models for each
    Redlich-Kister interaction coefficient.  :meth:`slice_at` evaluates them at T to
    produce a :class:`RedlichKisterInterpolation` with an analytic c-derivative.
    """

    def __init__(self, f0_model, df_model, L_models):
        self._f0_model = f0_model
        self._df_model = df_model
        self._L_models = L_models

    def slice_at(self, T: float) -> "RedlichKisterInterpolation":
        f0 = float(self._f0_model(T))
        df = float(self._df_model(T))
        L = np.array([float(m(T)) for m in self._L_models])
        return RedlichKisterInterpolation(df, f0, L)


_DEFAULT_TERMINAL_INTERPOLATOR = SGTE(4)
"""Terminal T-model used by :class:`CalphadSurface2DInterpolator` unless overridden."""


@dataclass(frozen=True, eq=True)
class CalphadSurface2DInterpolator(SurfaceInterpolator):
    """CALPHAD-style 2-D surface: SGTE terminals by default + polynomial-in-T Redlich-Kister coefficients.

    Fits the entropy-removed free energy

        H(T, c) = (1-c) f0(T) + c (f0(T)+df(T)) + c(1-c) Σ_v L_v(T) (1-2c)^v

    in two stages:

    1. Fit :class:`RedlichKister` independently at each T in the incoming grid,
       extracting terminals ``f0(T)``, ``df(T)`` and interaction coefficients ``L_v(T)``.
    2. Fit the T-dependence: terminals via :attr:`terminal_interpolator` (:class:`SGTE`
       by default), interaction coefficients via :class:`PolyFit`.

    :meth:`slice_at` evaluates these models at T and returns a
    :class:`RedlichKisterInterpolation` with an analytic c-derivative, so the parent
    phase's logit-Newton solver uses exact gradients (~1 ms solves).

    Requires terminal concentrations at c=0 and c=1 in the training data.
    """

    num_coeffs: int | Literal["auto"] = 5
    """Number of Redlich-Kister interaction coefficients L_0..L_{n-1}.

    The same count is fitted at every temperature, capped at the number of samples the
    sparsest isotherm has between its terminals.  ``"auto"`` picks it from the leave-one-out
    errors of every isotherm pooled."""
    terminal_sgte_order: int | None = None
    """SGTE order for the terminal free energies f0(T) and df(T).

    .. deprecated:: 1.13
        Pass ``terminal_interpolator=SGTE(order)`` instead.  Removed at 2.0.
    """
    coeff_poly_order: int | Literal["auto"] = 2
    """Polynomial order in T for each interaction coefficient L_v(T).

    ``"auto"`` fits each coefficient with ``PolyFit("auto")``, so the orders may differ."""
    terminal_interpolator: TemperatureInterpolator = _DEFAULT_TERMINAL_INTERPOLATOR
    """T-model for the terminal free energies ``f0(T)`` and ``df(T)``.

    SGTE's entropy ``S = -b - c(1 + ln T)`` is unbounded as ``T -> 0``, so a surface
    evaluated well below its fitting window keeps drifting from the entropy it was fitted
    with.  A liquid that sheds entropy this way falls below a competing solid and crosses
    under it, producing a spurious low-temperature liquid field.
    :class:`~landau.interpolate.whitney.WhitneyTemperatureInterpolator` continues at
    constant entropy instead and cannot.  Inside the window the fit is the same either
    way.
    """

    def __post_init__(self):
        if self.terminal_sgte_order is None:
            return
        if self.terminal_interpolator != _DEFAULT_TERMINAL_INTERPOLATOR:
            raise ValueError(
                "pass either terminal_sgte_order (deprecated) or terminal_interpolator, not both"
            )
        warnings.warn(
            "terminal_sgte_order is deprecated, pass terminal_interpolator=SGTE(order) instead",
            DeprecationWarning,
            stacklevel=2,
        )
        object.__setattr__(self, "terminal_interpolator", SGTE(self.terminal_sgte_order))

    def fit(self, T, c, f) -> CalphadFittedSurface:
        T = np.asarray(T, float)
        c = np.asarray(c, float)
        f = np.asarray(f, float)
        if not (np.isclose(c.min(), 0.0) and np.isclose(c.max(), 1.0)):
            raise ValueError(
                "CalphadSurface2DInterpolator requires terminal concentrations at c=0 and c=1"
            )

        unique_T = np.unique(T)
        isotherms = [(c[mask], f[mask]) for mask in (np.isclose(T, Ti) for Ti in unique_T)]
        num_coeffs = self.num_coeffs
        if num_coeffs == "auto":
            loo, mixing = zip(*(_redlich_kister_loo(ci, fi) for ci, fi in isotherms))
            # column k needs only the first k + 1 basis functions, so isotherms sampled at
            # different numbers of concentrations pool over the counts they share
            shared = min(errors.shape[1] for errors in loo)
            num_coeffs = _select_nparam(
                np.concatenate([errors[:, :shared] for errors in loo]),
                _loo_tolerance(np.concatenate(mixing), f),
            )
        # one count for every isotherm, so no more than the sparsest of them determines;
        # RedlichKister.fit would otherwise clamp each isotherm to its own sample count
        num_coeffs = min(num_coeffs, min(len(_redlich_kister_mixing(ci, fi)[2]) for ci, fi in isotherms))
        rk = RedlichKister(max(num_coeffs, 1))
        f0s, dfs, Ls = [], [], []
        for ci, fi in isotherms:
            if num_coeffs == 0:
                # an isotherm of terminals only leaves every isotherm its chord
                ends = (ci == ci.min()) | (ci == ci.max())
                ci, fi = ci[ends], fi[ends]
            interp = rk.fit(ci, fi)
            f0s.append(interp.f0)
            dfs.append(interp.df)
            Ls.append(np.asarray(interp.rk_parameters, float))

        f0s = np.array(f0s)
        dfs = np.array(dfs)
        Ls = np.array(Ls)

        f0_model = self.terminal_interpolator.fit(unique_T, f0s)
        df_model = self.terminal_interpolator.fit(unique_T, dfs)
        poly = PolyFit("auto" if self.coeff_poly_order == "auto" else self.coeff_poly_order + 1)
        L_models = tuple(poly.fit(unique_T, Ls[:, v]) for v in range(Ls.shape[1]))
        return CalphadFittedSurface(f0_model, df_model, L_models)


@dataclass(frozen=True, eq=True)
class StitchedFit(TemperatureInterpolator):
    """
    An interpolator with more control over the extrapolation regions.
    """

    interpolating: TemperatureInterpolator = SGTE(4)
    # use the interpolating fit for lower temps too, i.e. extrapolate
    low: TemperatureInterpolator | None = None
    # use a straight line (constant entropy) for higher temperatures
    upp: TemperatureInterpolator | None = PolyFit(2)

    """How many samples near the edges to use to fit the extrapolating interpolator.

    Clamped to `len(t) // 2` (at least one sample), so the low and upper windows never overlap.
    """

    edge: int = 10

    def fit(self, t, f):
        t = np.asarray(t)
        f = np.asarray(f)
        # the extrapolation windows are taken positionally, so sort first; tmin/tmax below then
        # bound the same samples the edge fits are built from
        order = np.argsort(t)
        t = t[order]
        f = f[order]
        edge = max(1, min(self.edge, len(t) // 2))
        tmin = t[0]
        tmax = t[-1]
        mid = self.interpolating.fit(t, f)
        low = None
        upp = None
        if self.low is not None:
            low = self.low.fit(t[:edge], f[:edge])
        if self.upp is not None:
            upp = self.upp.fit(t[-edge:], f[-edge:])

        def interpolation(t):
            t = np.array(t)
            f = mid(t)
            if low is not None:
                f = np.where(t < tmin, low(t), f)
            if upp is not None:
                f = np.where(t > tmax, upp(t), f)
            if f.ndim == 0:
                f = f.item()
            return f

        return _CallableInterpolation(interpolation)
