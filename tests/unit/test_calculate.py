import pytest
import numpy as np
import pandas as pd
from hypothesis import assume, example, given, settings, strategies as st
from scipy.special import logsumexp, softmax
from scipy.spatial.distance import pdist
from landau.calculate import (
    calc_phase_diagram,
    find_one_point,
    cluster,
    cluster_T_c,
    cluster_T_c_mu,
    get_transitions,
    _tie_lines,
    _apply_series,
    _border_edges,
    _f_excess,
    _terminal_free_energies,
    _terminal_phases,
    _join_phase_unit,
    _rescale_T,
    _split_phase_unit,
    _split_stable,
    _semigrand_average_concentration,
    _single_linkage_2d,
    guess_mu_range,
)
from landau.features import Locus
from unittest.mock import MagicMock
from sklearn.cluster import AgglomerativeClustering

def test_find_one_point_success():
    """
    Test finding a root when it clearly exists within the bracket.
    """
    phase1 = MagicMock()
    phase2 = MagicMock()

    # Let potential(phase1, x) = 2x
    # Let potential(phase2, x) = x + 3
    # The root of potential(phase1, x) - potential(phase2, x) = 2x - (x + 3) = x - 3 = 0 is x = 3
    def mock_potential(phase, x):
        if phase is phase1:
            return 2 * x
        elif phase is phase2:
            return x + 3
        return 0

    root = find_one_point(phase1, phase2, mock_potential, (0, 10))
    assert np.isclose(root, 3.0, atol=1e-5)


def test_find_one_point_no_root():
    """
    Test the behavior when no root exists within the bracket.
    scipy.optimize.root_scalar should raise ValueError because f(a) and f(b) must have different signs.
    """
    phase1 = MagicMock()
    phase2 = MagicMock()

    # Let potential(phase1, x) = x
    # Let potential(phase2, x) = 0
    # The root of x = 0 is 0.
    def mock_potential(phase, x):
        if phase is phase1:
            return x
        elif phase is phase2:
            return 0
        return 0

    # Search in interval (1, 10) where there is no root and signs are the same (all positive)
    with pytest.raises(ValueError, match=r"f\(a\) and f\(b\) must have different signs"):
        find_one_point(phase1, phase2, mock_potential, (1, 10))


# --- _rescale_T tests ---

def test_rescale_T_normal_range():
    t = pd.Series([300.0, 500.0, 700.0])
    rescaled = _rescale_T(t)
    np.testing.assert_allclose(rescaled, [0.0, 0.5, 1.0])


def test_rescale_T_all_equal_input_unchanged():
    t = pd.Series([300.0, 300.0, 300.0])
    rescaled = _rescale_T(t)
    pd.testing.assert_series_equal(rescaled, t)


def test_rescale_T_single_element_input_unchanged():
    t = pd.Series([500.0])
    rescaled = _rescale_T(t)
    pd.testing.assert_series_equal(rescaled, t)


# --- cluster_T_c tests ---

def test_cluster_T_c_single_blob():
    # 10-point diagonal stripe: consecutive distance ~0.11 < distance_threshold=0.5
    # so single linkage chains all points into one cluster
    dd = pd.DataFrame({
        "T": np.linspace(300, 400, 10),
        "c": np.linspace(0.0, 0.2, 10),
    })
    labels = cluster_T_c(dd, distance_threshold=0.5)
    assert labels.nunique() == 1


def test_cluster_T_c_two_blobs():
    # Two diagonal stripes separated by a gap > 0.5 in c
    T = np.concatenate([np.linspace(300, 400, 10), np.linspace(300, 400, 10)])
    c = np.concatenate([np.linspace(0.0, 0.1, 10), np.linspace(0.7, 0.8, 10)])
    labels = cluster_T_c(pd.DataFrame({"T": T, "c": c}), distance_threshold=0.5)
    assert labels.nunique() == 2


def test_cluster_T_c_empty():
    dd = pd.DataFrame({"T": [], "c": []})
    labels = cluster_T_c(dd, distance_threshold=0.5)
    assert len(labels) == 0
    assert labels.dtype.kind == "i"


def test_cluster_T_c_requires_distance_threshold():
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.1, 0.2]})
    with pytest.raises(TypeError):
        cluster_T_c(dd)


def _first_appearance(labels):
    """Relabel a partition by first appearance, so two labelings of one partition compare equal."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.intp)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse.ravel()]


def _sklearn_single_linkage(X, distance_threshold):
    return AgglomerativeClustering(
        n_clusters=None, distance_threshold=distance_threshold, linkage="single"
    ).fit_predict(X)


# Points on an integer lattice, so the draws are full of duplicates, collinear sets and points
# on one line; thresholds are half-integers, and no lattice distance sqrt(k) equals one, so no
# pair sits exactly on the cut.
_lattice_points = st.lists(
    st.tuples(st.integers(0, 12), st.integers(0, 12)), min_size=2, max_size=80
)


@given(points=_lattice_points, half=st.integers(0, 8))
def test_single_linkage_2d_matches_sklearn_on_lattice(points, half):
    X = np.array(points, dtype=float)
    d = half + 0.5
    np.testing.assert_array_equal(
        _single_linkage_2d(X, d), _first_appearance(_sklearn_single_linkage(X, d))
    )


@given(
    points=st.lists(
        st.tuples(st.floats(0, 1), st.floats(0, 1)), min_size=2, max_size=80
    ),
    d=st.floats(0.01, 0.5),
)
# near-duplicates that qhull cannot triangulate, with the lexicographic ends round-off apart
@example(points=[(0.0, 0.0), (0.0, 1.0), (3.6e-15, 0.0)], d=0.25)
def test_single_linkage_2d_matches_sklearn_on_floats(points, d):
    X = np.array(points)
    # near-duplicates are merged to 1e-9, so pairs that close to the cut may land on either side
    assume(not (np.abs(pdist(X) - d) < 1e-8).any())
    np.testing.assert_array_equal(
        _single_linkage_2d(X, d), _first_appearance(_sklearn_single_linkage(X, d))
    )


def test_single_linkage_2d_dense_grid_with_gap():
    # a 60x60 grid with a band removed: two clusters, and the triangulation path, not the
    # collinear fallback
    g = np.linspace(0, 1, 60)
    X = np.array([(x, y) for x in g for y in g if not 0.4 < x < 0.6])
    labels = _single_linkage_2d(X, 0.05)
    np.testing.assert_array_equal(labels, _first_appearance(_sklearn_single_linkage(X, 0.05)))
    assert set(labels) == {0, 1}
    assert (labels[X[:, 0] < 0.5] == 0).all()


@pytest.mark.parametrize(
    "X",
    [
        [[0.0, 0.0], [0.0, 0.1], [0.0, 0.9], [0.0, 0.2]],  # vertical line, unsorted
        [[0.3, 0.5], [0.1, 0.5], [0.9, 0.5], [0.2, 0.5]],  # horizontal line
        [[0.0, 0.0], [0.8, 0.8], [0.1, 0.1], [0.2, 0.2]],  # diagonal
    ],
)
def test_single_linkage_2d_collinear(X):
    X = np.array(X)
    labels = _single_linkage_2d(X, 0.15)
    np.testing.assert_array_equal(labels, _first_appearance(_sklearn_single_linkage(X, 0.15)))
    assert labels.max() == 1


def test_single_linkage_2d_threshold_is_strict():
    X = np.array([[0.0, 0.0], [0.0, 0.25], [0.0, 0.5]])
    np.testing.assert_array_equal(_single_linkage_2d(X, 0.25), [0, 1, 2])
    np.testing.assert_array_equal(_single_linkage_2d(X, np.nextafter(0.25, 1)), [0, 0, 0])


def test_single_linkage_2d_degenerate_sizes():
    assert _single_linkage_2d(np.empty((0, 2)), 0.1).shape == (0,)
    np.testing.assert_array_equal(_single_linkage_2d([[0.5, 0.5]], 0.1), [0])
    np.testing.assert_array_equal(_single_linkage_2d([[0.5, 0.5]] * 3, 0.1), [0, 0, 0])
    np.testing.assert_array_equal(_single_linkage_2d([[0.0, 0.0], [1.0, 1.0]], 0.1), [0, 1])


def test_single_linkage_2d_rejects_nan():
    with pytest.raises(ValueError):
        _single_linkage_2d([[0.0, 0.0], [np.nan, 0.5], [1.0, 1.0]], 0.1)


def test_cluster_T_c_numbers_clusters_by_first_appearance():
    dd = pd.DataFrame({"T": [400.0, 300.0, 400.0, 300.0], "c": [0.9, 0.1, 0.8, 0.0]}, index=[7, 3, 5, 1])
    labels = cluster_T_c(dd, distance_threshold=0.5)
    pd.testing.assert_series_equal(labels, pd.Series([0, 1, 0, 1], index=dd.index, dtype=np.intp))


# --- cluster_T_c_mu tests ---

def test_cluster_T_c_mu_inf_get_own_labels():
    dd = pd.DataFrame({
        "T": [300, 400, 300, 400],
        "c": [0.0, 0.0, 1.0, 1.0],
        "mu": [-np.inf, -np.inf, np.inf, np.inf],
    })
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    pos_label = labels.loc[dd["mu"] == +np.inf].iloc[0]
    neg_label = labels.loc[dd["mu"] == -np.inf].iloc[0]
    assert labels.loc[dd["mu"] == +np.inf].nunique() == 1
    assert labels.loc[dd["mu"] == -np.inf].nunique() == 1
    assert pos_label != neg_label


def test_cluster_T_c_mu_degenerate_T():
    dd = pd.DataFrame({
        "T": [300, 300, 300, 300],
        "c": [0.1, 0.2, 0.8, 0.9],
        "mu": [-0.1, 0.0, 0.0, 0.1],
    })
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert len(labels) == 4


def test_cluster_T_c_mu_empty():
    dd = pd.DataFrame({"T": [], "c": [], "mu": []})
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert len(labels) == 0
    assert labels.dtype.kind == "i"


def test_cluster_T_c_mu_requires_distance_threshold():
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.1, 0.2], "mu": [0.0, 0.0]})
    with pytest.raises(TypeError):
        cluster_T_c_mu(dd)


# --- _apply_series tests ---


def test_apply_series_multi_group_returns_row_indexed_series():
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "x": [1.0, 2.0, 10.0, 20.0]})
    out = _apply_series(df.groupby("g", group_keys=False), lambda d: d["x"] * 2, "y")
    assert isinstance(out, pd.Series)
    pd.testing.assert_series_equal(
        out.sort_index(),
        pd.Series([2.0, 4.0, 20.0, 40.0], name="y"),
        check_dtype=False,
    )


def test_apply_series_single_group_returns_row_indexed_series():
    # The whole point of the helper: pandas 3 returns a one-row DataFrame
    # from groupby.apply when only one group exists and the callable returns
    # a Series.  The helper must yield a row-aligned Series regardless.
    df = pd.DataFrame({"g": ["a", "a", "a"], "x": [1.0, 2.0, 3.0]})
    out = _apply_series(df.groupby("g", group_keys=False), lambda d: d["x"] + 1, "y")
    assert isinstance(out, pd.Series)
    pd.testing.assert_series_equal(
        out.sort_index(),
        pd.Series([2.0, 3.0, 4.0], name="y"),
        check_dtype=False,
    )


def test_apply_series_aligns_to_assignment():
    # Round-trip via DataFrame column assignment is the primary call shape in
    # calc_phase_diagram / get_transitions; the returned Series must align by
    # the original row index.
    df = pd.DataFrame({"g": ["a", "b", "a", "b"], "x": [1, 2, 3, 4]}, index=[10, 20, 30, 40])
    df["y"] = _apply_series(df.groupby("g", group_keys=False), lambda d: d["x"] * 10, "y")
    assert df.loc[10, "y"] == 10
    assert df.loc[20, "y"] == 20
    assert df.loc[30, "y"] == 30
    assert df.loc[40, "y"] == 40


def test_apply_series_callable_does_not_see_group_column():
    # include_groups=False contract: the callable must not receive the group
    # key column.  Asserting this here is what lets the call sites stay terse.
    seen_columns = []

    def fn(d):
        seen_columns.append(list(d.columns))
        return d["x"]

    df = pd.DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 3]})
    _apply_series(df.groupby("g", group_keys=False), fn, "y")
    for cols in seen_columns:
        assert "g" not in cols


def test_cluster_T_c_mu_zero_finite_rows():
    # 0 finite rows: F.sum() == 0, clustering skipped entirely.
    # ids initialises to 0; +inf → m+1 = 1, -inf → m+2 = 2.
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.0, 1.0], "mu": [+np.inf, -np.inf]})
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert labels.dtype.kind == "i"
    assert labels.loc[dd["mu"] == +np.inf].iloc[0] != labels.loc[dd["mu"] == -np.inf].iloc[0]


def test_cluster_T_c_mu_one_finite_row():
    # 1 finite row: F.sum() == 1 < 2, clustering still skipped.
    # finite row keeps label 0; +inf → 1, -inf → 2 — all three distinct.
    dd = pd.DataFrame({
        "T": [300.0, 400.0, 500.0],
        "c": [0.5, 0.0, 1.0],
        "mu": [0.0, +np.inf, -np.inf],
    })
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert labels.dtype.kind == "i"
    assert labels.nunique() == 3


def test_cluster_T_c_mu_only_plus_inf_rows():
    # No -inf rows: the ids.loc[mu == -inf] = m+2 assignment is a no-op and must not raise.
    # All +inf rows share the same label (m+1 off the all-zero base).
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.0, 0.0], "mu": [+np.inf, +np.inf]})
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert labels.dtype.kind == "i"
    assert labels.nunique() == 1


def test_cluster_T_c_mu_two_finite_rows():
    # F.sum() == 2: the clustering branch executes (the >= 2 guard is met).
    # Two far-apart points produce two distinct labels.
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.0, 1.0], "mu": [-1.0, 1.0]})
    labels = cluster_T_c_mu(dd, distance_threshold=0.5)
    assert labels.dtype.kind == "i"
    assert labels.nunique() == 2


# --- _join_phase_unit / _split_phase_unit tests ---


def test_join_phase_unit_basic():
    phase = pd.Series(["alpha", "beta", "gamma"])
    unit = pd.Series([0, 1, 2])
    out = _join_phase_unit(phase, unit)
    assert out.tolist() == ["alpha_0", "beta_1", "gamma_2"]


def test_split_phase_unit_basic():
    combined = pd.Series(["alpha_0", "beta_1", "gamma_2"])
    phase, unit = _split_phase_unit(combined)
    assert phase.tolist() == ["alpha", "beta", "gamma"]
    assert unit.tolist() == [0, 1, 2]
    assert unit.map(type).eq(int).all()


@given(
    phase=st.lists(
        st.text(alphabet=st.characters(blacklist_characters="_"), min_size=1, max_size=8),
        min_size=1,
        max_size=10,
    ),
    unit=st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=10),
)
def test_phase_unit_round_trip(phase, unit):
    n = min(len(phase), len(unit))
    p = pd.Series(phase[:n])
    u = pd.Series(unit[:n])
    p_out, u_out = _split_phase_unit(_join_phase_unit(p, u))
    pd.testing.assert_series_equal(p_out, p, check_names=False)
    pd.testing.assert_series_equal(u_out, u, check_names=False)


def test_phase_unit_round_trip_underscore_in_name():
    # rsplit(n=1) preserves underscores inside the phase name; only the final
    # `_<int>` segment is interpreted as the unit.
    p = pd.Series(["foo_bar", "baz_42"])
    u = pd.Series([3, 7])
    p_out, u_out = _split_phase_unit(_join_phase_unit(p, u))
    assert p_out.tolist() == ["foo_bar", "baz_42"]
    assert u_out.tolist() == [3, 7]


def test_split_phase_unit_rejects_non_integer_unit():
    with pytest.raises(ValueError):
        _split_phase_unit(pd.Series(["alpha_not_an_int"]))


# --- guess_mu_range tests ---

from landau.phases import LinePhase, IdealSolution, RegularSolution, FastInterpolatingPhase, Phase, kB


_GMR_SAMPLES = 50


def _ideal_phases():
    """Two terminal phases + IdealSolution; transition near dmu=0."""
    a = LinePhase("A", 0, 0, 0)
    b = LinePhase("B", 1, 0, 0)
    sol = IdealSolution("sol", a, b)
    return [a, b, sol]


def test_guess_mu_range_returns_samples():
    mus, c0, c1 = guess_mu_range(_ideal_phases(), T=1000, samples=_GMR_SAMPLES)
    assert len(mus) == _GMR_SAMPLES


def test_guess_mu_range_covers_concentration_space():
    mus, c0, c1 = guess_mu_range(_ideal_phases(), T=1000, samples=_GMR_SAMPLES)
    assert c0 < 0.1
    assert c1 > 0.9


def test_guess_mu_range_low_temperature():
    # At T=10 K, c(mu) is a step function.  Before the fix, BFGS starting
    # from mu=0 would not move and the function would raise or loop forever.
    mus, c0, c1 = guess_mu_range(_ideal_phases(), T=10, samples=_GMR_SAMPLES)
    assert len(mus) == _GMR_SAMPLES
    assert c0 < 0.5
    assert c1 > 0.5


def test_guess_mu_range_mu_not_centred_at_zero():
    # Phases whose transition lies far from mu=0; old x0=[0] seed would return
    # in a flat region of c(mu) at low T.
    shift = 5.0
    a = LinePhase("A", 0, -shift, 0)
    b = LinePhase("B", 1, 0, 0)
    sol = IdealSolution("sol", a, b)
    mus, c0, c1 = guess_mu_range([a, b, sol], T=100, samples=_GMR_SAMPLES)
    assert len(mus) == _GMR_SAMPLES
    assert c0 < 0.5
    assert c1 > 0.5


def test_guess_mu_range_degenerate_raises():
    # All-same-concentration phases should raise.
    a = LinePhase("A", 0.5, 0, 0)
    b = LinePhase("B", 0.5, 0.1, 0)
    with pytest.raises(ValueError):
        guess_mu_range([a, b], T=1000, samples=_GMR_SAMPLES)


def test_guess_mu_range_narrow_concentration_span_shrinks_tolerance():
    # Two line phases only 0.002 apart in concentration: the c(mu) span reachable
    # within the (-10, 10) bracket is far narrower than the default tolerance=1e-2,
    # so c0 = min(cc) + tolerance used to land past c1 = max(cc) - tolerance and
    # outside the sampled cc range entirely, raising an interp1d domain error
    # instead of shrinking tolerance the way the mu0 == mu1 branch already does.
    a = LinePhase("A", 0.499, 0.0)
    b = LinePhase("B", 0.501, 0.0)
    phases = [a, b]
    mus, c0, c1 = guess_mu_range(phases, T=300, samples=_GMR_SAMPLES)
    assert len(mus) == _GMR_SAMPLES
    assert 0.499 < c0 < c1 < 0.501
    assert _semigrand_average_concentration(phases, 300, mus.min()) == pytest.approx(c0, abs=1e-6)
    assert _semigrand_average_concentration(phases, 300, mus.max()) == pytest.approx(c1, abs=1e-6)


def test_guess_mu_range_narrow_span_below_floor_tolerance_raises():
    # Phases close enough that shrinking tolerance down to the 1e-7 floor still
    # leaves the reachable cc span narrower than 2*tolerance.
    a = LinePhase("A", 0.5, 0.0)
    b = LinePhase("B", 0.5 + 1e-9, 0.0)
    with pytest.raises(ValueError):
        guess_mu_range([a, b], T=300, samples=_GMR_SAMPLES)


def _solution_tail_phases():
    """A solution phase whose c(mu) reaches 0/1 only asymptotically, plus a line
    phase.  The asymptotic tails are what the old default ``so.brute`` fmin polish
    walked along, escaping the (-10, 10) bracket and inflating the mu window."""
    fcc = RegularSolution(
        "fcc", phases=[LinePhase("A", 0, 0.0), LinePhase("M", 0.5, 0.05), LinePhase("B", 1, 0.0)]
    )
    return [fcc, LinePhase("im", 0.5, -0.03)]


@pytest.mark.parametrize("T", [1500.0, 600.0])
def test_guess_mu_range_endpoints_match_reported_concentrations(T):
    # Round trip: the average concentration evaluated at the window edges must
    # equal the reported (c0, c1).  The default so.brute fmin polish is
    # unconstrained and walks off the (-10, 10) bracket along the asymptotic
    # single-phase tails; the resulting coarse mm grid placed the inverted edges
    # deep in the saturated tail (sitting at c=0/1, off from c0/c1 by ~tolerance)
    # instead of at the concentrations the window claims to span.
    phases = _solution_tail_phases()
    mus, c0, c1 = guess_mu_range(phases, T=T, samples=100)
    assert _semigrand_average_concentration(phases, T, mus.min()) == pytest.approx(c0, abs=3e-3)
    assert _semigrand_average_concentration(phases, T, mus.max()) == pytest.approx(c1, abs=3e-3)


# --- _semigrand_average_concentration tests ---


def test_semigrand_average_concentration_single_phase_scalar():
    # A single phase's weight collapses to 1, so the average is just its own c.
    phase = LinePhase("A", fixed_concentration=0.3, line_energy=0.0)
    assert _semigrand_average_concentration([phase], T=500, mu=1.7) == pytest.approx(0.3)


def test_semigrand_average_concentration_single_phase_array():
    phase = LinePhase("A", fixed_concentration=0.3, line_energy=0.0)
    mu = np.linspace(-5, 5, 7)
    result = _semigrand_average_concentration([phase], T=500, mu=mu)
    assert result.shape == mu.shape
    np.testing.assert_allclose(result, 0.3)


def test_semigrand_average_concentration_coexistence_is_arithmetic_mean():
    # Equal energies and c=0/c=1 endpoints put coexistence exactly at mu=0:
    # phi_a = phi_b = 0, so both phases carry weight 0.5 and the average is
    # the plain arithmetic mean of the two concentrations.
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=0.0)
    assert _semigrand_average_concentration([a, b], T=300, mu=0.0) == pytest.approx(0.5)


def test_semigrand_average_concentration_collapses_onto_dominant_phase():
    # Far from coexistence (mu=0) at low T, the exponential weighting is
    # essentially a hard argmin: the average should sit on the dominant
    # phase's own concentration.
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=0.0)
    assert _semigrand_average_concentration([a, b], T=10, mu=5.0) == pytest.approx(1.0, abs=1e-6)
    assert _semigrand_average_concentration([a, b], T=10, mu=-5.0) == pytest.approx(0.0, abs=1e-6)


def test_semigrand_average_concentration_numerical_stability_guard():
    # One phase (dom) is far more stable than the other (normal) at every
    # sampled mu: without the phis - phis.min(axis=0) shift, exp(-phi / kB T)
    # would overflow to inf for the very negative phi and corrupt the
    # normalisation into nan. With the shift the result stays exactly on the
    # dominant phase's concentration, and no overflow/invalid FP error fires.
    dom = LinePhase("dom", fixed_concentration=0.7, line_energy=-1e6)
    normal = LinePhase("normal", fixed_concentration=0.2, line_energy=0.0)
    mu = np.array([-1.0, 0.0, 1.0])
    with np.errstate(over="raise", invalid="raise"):
        result = _semigrand_average_concentration([dom, normal], T=300, mu=mu)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, 0.7)


def test_semigrand_average_concentration_array_mu_shape_contract():
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=0.1)
    mu = np.linspace(-3, 3, 11)
    result = _semigrand_average_concentration([a, b], T=300, mu=mu)
    assert result.shape == mu.shape
    assert np.isscalar(_semigrand_average_concentration([a, b], T=300, mu=0.5))


@given(
    spec=st.lists(
        st.tuples(st.floats(min_value=0, max_value=1), st.floats(min_value=-2, max_value=2)),
        min_size=1,
        max_size=5,
    ),
    mu=st.floats(min_value=-1e6, max_value=1e6),
)
def test_semigrand_average_concentration_matches_softmax_oracle(spec, mu):
    # Independent oracle: scipy's numerically stable softmax over -phi / kB T.
    # |mu| up to 1e6 puts phi/kB T past the exp overflow threshold, so the
    # phis - phis.min(axis=0) shift is what keeps the weights finite; without it
    # the oracle and the helper part ways at inf/inf. The weighted mean is a
    # convex combination, so it can never leave the span of the phases' own
    # concentrations no matter how extreme mu gets.
    phases = [LinePhase(f"p{i}", c, e) for i, (c, e) in enumerate(spec)]
    cs = np.array([c for c, _ in spec])
    phis = np.array([e - mu * c for c, e in spec])
    expected = float((softmax(-phis / (kB * 300.0)) * cs).sum())
    with np.errstate(over="raise", invalid="raise"):
        got = _semigrand_average_concentration(phases, T=300.0, mu=mu)
    assert got == pytest.approx(expected, abs=1e-12)
    assert cs.min() - 1e-12 <= got <= cs.max() + 1e-12


def _mixed_phases():
    """Line phases, both analytic solution models, and an interpolating phase
    whose concentration range is the strict subset [0.25, 0.75] of [0, 1]."""
    a = LinePhase("A", 0, 0.0)
    b = LinePhase("B", 1, 0.1)
    return [
        a,
        b,
        IdealSolution("sol", a, b),
        RegularSolution("reg", phases=[LinePhase("A", 0, 0.0), LinePhase("M", 0.5, 0.05), LinePhase("B", 1, 0.0)]),
        FastInterpolatingPhase(
            "nar", phases=[LinePhase("a", 0.25, 0.5), LinePhase("m", 0.5, -0.5), LinePhase("b", 0.75, 0.5)]
        ),
    ]


def test_semigrand_average_concentration_equals_ensemble_potential_derivative():
    # The Boltzmann average is the exact mu derivative of the ensemble potential
    # Phi = -kB T log sum_i exp(-phi_i / kB T): dPhi/dmu = sum_i p_i dphi_i/dmu
    # = -sum_i p_i c_i, using dphi_i/dmu = -c_i for every phase. Pins the
    # weighting itself, which the symmetric two-phase cases above cannot -- any
    # mismatch between the weights and the concentrations they multiply (wrong
    # temperature factor, missing normalisation, sign flip) breaks the identity.
    phases = _mixed_phases()
    T = 800.0
    mu = np.linspace(-2, 2, 9)
    h = 1e-5

    def phi_ensemble(m):
        phis = np.array([p.semigrand_potential(T, m) for p in phases])
        return -kB * T * logsumexp(-phis / (kB * T), axis=0)

    numerical = -(phi_ensemble(mu + h) - phi_ensemble(mu - h)) / (2 * h)
    np.testing.assert_allclose(_semigrand_average_concentration(phases, T, mu), numerical, atol=1e-6)


def test_semigrand_average_concentration_monotone_in_mu():
    # d<c>/dmu = Var_p(c) / kB T + <dc/dmu> >= 0, so c(mu) is non-decreasing for
    # any phase set. guess_mu_range inverts this mapping with interp1d, which
    # needs monotonicity to be single valued.
    phases = _mixed_phases()
    mus = np.linspace(-10, 10, 1001)
    c = _semigrand_average_concentration(phases, T=800.0, mu=mus)
    assert np.all(np.diff(c) >= -1e-12)
    # not vacuous: the sampled window covers essentially all of [0, 1]
    assert c.min() < 1e-3 and c.max() > 1 - 1e-3


def test_semigrand_average_concentration_restricted_range_phases_stay_in_span():
    # Phases covering only a subset of [0, 1]: an interpolating phase confined
    # to [0.25, 0.75] plus a line phase at c=0.9. The average is a convex
    # combination, so it stays inside [0.25, 0.9] and saturates on the two
    # extreme phases rather than reaching the pure concentrations -- a caller
    # that assumes c(mu) sweeps all of [0, 1] is reading the helper wrong.
    phases = [_mixed_phases()[-1], LinePhase("hi", 0.9, 0.02)]
    mus = np.linspace(-200, 200, 401)
    c = _semigrand_average_concentration(phases, T=600.0, mu=mus)
    assert c.min() >= 0.25 - 1e-12 and c.max() <= 0.9 + 1e-12
    assert np.all(np.diff(c) >= -1e-12)
    with np.errstate(over="raise", invalid="raise"):
        assert _semigrand_average_concentration(phases, T=600.0, mu=-1e4) == pytest.approx(0.25, abs=1e-12)
        assert _semigrand_average_concentration(phases, T=600.0, mu=+1e4) == pytest.approx(0.9, abs=1e-12)


def test_semigrand_average_concentration_slow_response_matches_two_state_form():
    # Phases that respond only slowly to mu: two line phases 0.002 apart in c.
    # The full c(mu) sigmoid then has width kB T / dc ~ 13 eV, so across the
    # (-10, 10) window guess_mu_range scans, c(mu) moves by under 1e-3 -- yet it
    # still has to resolve strictly, and match the exact two-state weighting
    # even at |mu| = 1e5, where the unshifted exponentials overflow.
    ca, cb = 0.499, 0.501
    phases = [LinePhase("A", ca, 0.0), LinePhase("B", cb, 0.0)]
    T = 300.0

    mu = np.array([-1e5, -10.0, 0.0, 10.0, 1e5])
    with np.errstate(over="raise", invalid="raise"):
        got = _semigrand_average_concentration(phases, T, mu)
    # closed form: <c> = ca + (cb - ca) * sigmoid(mu * (cb - ca) / kB T)
    expected = ca + (cb - ca) / (1 + np.exp(-np.clip(mu * (cb - ca) / (kB * T), -700, 700)))
    np.testing.assert_allclose(got, expected, atol=1e-15)

    scan = _semigrand_average_concentration(phases, T, np.linspace(-10, 10, 201))
    assert scan.max() - scan.min() < 1e-3
    assert np.all(np.diff(scan) > 0)


# --- _split_stable tests ---


@pytest.fixture
def stable_unstable_frame():
    return pd.DataFrame(
        {
            "T": [300.0, 400.0, 500.0, 600.0],
            "mu": [0.0, 0.1, 0.2, 0.3],
            "c":  [0.1, 0.2, 0.3, 0.4],
            "phase": ["A", "B", "A", "B"],
            "stable": [True, False, True, False],
        }
    )


def test_split_stable_partitions_by_stable_flag(stable_unstable_frame):
    df = stable_unstable_frame
    sdf, udf = _split_stable(df)
    assert sdf["stable"].all()
    assert not udf["stable"].any()
    assert len(sdf) + len(udf) == len(df)


def test_split_stable_resets_index(stable_unstable_frame):
    df = stable_unstable_frame.iloc[[3, 2, 1, 0]]  # shuffle source index
    sdf, udf = _split_stable(df)
    assert list(sdf.index) == list(range(len(sdf)))
    assert list(udf.index) == list(range(len(udf)))


def test_split_stable_adds_border_and_refined_columns(stable_unstable_frame):
    df = stable_unstable_frame
    sdf, udf = _split_stable(df)
    # both halves get a border=False column
    assert (sdf["border"] == False).all()  # noqa: E712
    assert (udf["border"] == False).all()  # noqa: E712
    # only the stable half gets refined="no"
    assert (sdf["refined"] == "no").all()
    assert "refined" not in udf.columns
    # plain samples in both halves are interior points
    assert (sdf["locus"] == Locus.INTERIOR).all()
    assert (udf["locus"] == Locus.INTERIOR).all()


def test_split_stable_does_not_mutate_input(stable_unstable_frame):
    df = stable_unstable_frame
    before = df.copy()
    _split_stable(df)
    pd.testing.assert_frame_equal(df, before)


# --- _border_edges tests ---


@pytest.fixture
def grid_frame():
    """A small (T, mu) grid with two phases; mimics the post-_split_stable
    `sdf` that `refine_phase_diagram` feeds into `_border_edges`."""
    Ts = [300.0, 400.0, 500.0]
    mus = [-0.5, 0.0, 0.5]
    rows = []
    for T in Ts:
        for mu in mus:
            rows.append({"T": T, "mu": mu, "c": 0.5, "phase": "A", "border": False})
    return pd.DataFrame(rows)


def test_border_edges_marks_T_extremes_in_place(grid_frame):
    df = grid_frame
    _border_edges(df, min_c=0.0, max_c=1.0)
    assert df.loc[df["T"] == 300.0, "border"].all()
    assert df.loc[df["T"] == 500.0, "border"].all()
    assert not df.loc[df["T"] == 400.0, "border"].any()


def test_border_edges_left_right_use_extreme_mu_rows(grid_frame):
    df = grid_frame
    left, right = _border_edges(df, min_c=0.05, max_c=0.95)
    # one synthetic row per (phase, T) at each mu extreme — here one phase × 3 Ts
    assert len(left) == 3
    assert len(right) == 3
    assert (left["mu"] == -np.inf).all()
    assert (right["mu"] == +np.inf).all()
    assert (left["c"] == 0.05).all()
    assert (right["c"] == 0.95).all()
    assert (left["border"] == True).all()  # noqa: E712
    assert (right["border"] == True).all()  # noqa: E712
    assert (left["stable"] == True).all()  # noqa: E712
    assert (right["stable"] == True).all()  # noqa: E712
    # frame edges only close the sampling window, they are no transitions
    assert (left["locus"] == Locus.INTERIOR).all()
    assert (right["locus"] == Locus.INTERIOR).all()


def test_border_edges_preserves_T_and_phase_from_source(grid_frame):
    df = grid_frame
    left, right = _border_edges(df, min_c=0.0, max_c=1.0)
    # the source rows at the extreme mu values are at all three Ts, single phase A
    assert sorted(left["T"].tolist()) == [300.0, 400.0, 500.0]
    assert sorted(right["T"].tolist()) == [300.0, 400.0, 500.0]
    assert (left["phase"] == "A").all()
    assert (right["phase"] == "A").all()


# --- _tie_lines tests ---


def _border_rows(phases, c, mu=0.1, T=500.0):
    """Border rows at one ``(mu, T)``, sorted by c as get_transitions passes them."""
    return pd.DataFrame({"mu": mu, "T": T, "c": c, "phase": phases})


def test_tie_lines_pairs_neighbours_in_c():
    # three phases at one (mu, T): two tie-lines between c-neighbours, named
    # in ascending-c order, the middle phase in both
    out = _tie_lines(_border_rows(["fcc", "bcc", "liq"], [0.2, 0.5, 0.7]))
    assert out["transition"].tolist() == ["fcc-bcc", "fcc-bcc", "bcc-liq", "bcc-liq"]
    assert out["phase"].tolist() == ["fcc", "bcc", "bcc", "liq"]
    assert out["c"].tolist() == [0.2, 0.5, 0.5, 0.7]
    assert out["mu"].tolist() == [0.1] * 4 and out["T"].tolist() == [500.0] * 4


def test_tie_lines_two_phases_is_one_transition():
    out = _tie_lines(_border_rows(["fcc", "liq"], [0.2, 0.7]))
    assert out["transition"].tolist() == ["fcc-liq", "fcc-liq"]
    assert out["phase"].tolist() == ["fcc", "liq"]


def test_tie_lines_same_phase_twice_keeps_both_branches_apart():
    # a monotectic isotherm: the liquid at both of its branch compositions and
    # a solid at the end. The liquid's branches are the two ends of the
    # liquid-liquid tie-line, the near one also the end of the solid-liquid
    # one; there is no liquid-only pairing across the field.
    out = _tie_lines(_border_rows(["α", "liquid", "liquid"], [0.0, 0.19, 0.81]))
    assert out["transition"].tolist() == ["α-liquid", "α-liquid", "liquid-liquid", "liquid-liquid"]
    assert out["c"].tolist() == [0.0, 0.19, 0.19, 0.81]


def test_tie_lines_single_phase_no_dash():
    out = _tie_lines(_border_rows(["fcc"], [0.3]))
    assert out["transition"].tolist() == ["fcc"]
    assert out["c"].tolist() == [0.3]


def test_tie_lines_pairs_only_within_one_mu_T():
    # rows of three (mu, T) interleaved in c: a pair at one, a lone row at
    # mu = -inf and a pair that shares its T with the first but not its mu
    bdf = pd.DataFrame({
        "mu": [0.2, -np.inf, 0.1, 0.2, 0.1],
        "T": [500.0, 500.0, 500.0, 500.0, 500.0],
        "c": [0.1, 0.15, 0.3, 0.6, 0.9],
        "phase": ["fcc", "hcp", "bcc", "liq", "liq"],
    })
    out = _tie_lines(bdf)
    assert out["mu"].tolist() == [-np.inf, 0.1, 0.1, 0.2, 0.2]
    assert out["transition"].tolist() == ["hcp", "bcc-liq", "bcc-liq", "fcc-liq", "fcc-liq"]
    assert out["c"].tolist() == [0.15, 0.3, 0.9, 0.1, 0.6]
    assert out.index.tolist() == [0, 1, 2, 3, 4]


def _tie_lines_one_group_at_a_time(bdf):
    """What ``_tie_lines`` is to return, spelled out per ``(mu, T)``."""
    rows = []
    for (mu, T), dd in bdf.groupby(["mu", "T"]):
        c, phase = dd["c"].tolist(), dd["phase"].tolist()
        if len(dd) == 1:
            rows.append((mu, T, phase[0], c[0], phase[0]))
        for i in range(len(dd) - 1):
            name = f"{phase[i]}-{phase[i + 1]}"
            rows.append((mu, T, name, c[i], phase[i]))
            rows.append((mu, T, name, c[i + 1], phase[i + 1]))
    return pd.DataFrame(rows, columns=["mu", "T", "transition", "c", "phase"])


@settings(deadline=None)
@given(st.lists(
    st.tuples(
        st.sampled_from([-np.inf, -0.3, 0.0, 0.25, np.inf]),
        st.sampled_from([300.0, 450.0, 1000.0]),
        st.sampled_from([0.0, 0.2, 0.5, 0.5000001, 1.0]),
        st.sampled_from(["fcc", "liquid", "A-B", "α"]),
    ),
    min_size=1, max_size=30,
))
def test_tie_lines_equal_the_pairing_of_each_mu_T(rows):
    """Any mix of lone rows, pairs, longer groups and equal concentrations."""
    bdf = pd.DataFrame(rows, columns=["mu", "T", "c", "phase"]).sort_values("c", kind="stable")
    pd.testing.assert_frame_equal(_tie_lines(bdf), _tie_lines_one_group_at_a_time(bdf), check_exact=True)


# --- cluster dispatcher tests ---


def test_cluster_use_mu_true_dispatches_to_cluster_T_c_mu():
    # mu=+inf gets its own label only in the cluster_T_c_mu branch
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.1, 0.2], "mu": [np.inf, 0.0]})
    labels = cluster(dd, distance_threshold=0.5)
    assert labels.loc[dd["mu"] == np.inf].nunique() == 1
    assert labels.loc[dd["mu"] == np.inf].iloc[0] != labels.loc[dd["mu"] == 0.0].iloc[0]


def test_cluster_requires_distance_threshold():
    dd = pd.DataFrame({"T": [300.0, 400.0], "c": [0.1, 0.2], "mu": [0.0, 0.0]})
    with pytest.raises(TypeError):
        cluster(dd)


def test_cluster_use_mu_false_dispatches_to_cluster_T_c():
    # When use_mu=False, the function must work on a frame without a mu column
    dd = pd.DataFrame({
        "T": np.linspace(300, 400, 10),
        "c": np.linspace(0.0, 0.2, 10),
    })
    labels = cluster(dd, use_mu=False, distance_threshold=0.5)
    assert labels.nunique() == 1
    assert len(labels) == len(dd)


# --- locus column tests ---


@pytest.fixture
def triple_point_phases():
    """Three LinePhases with a single triple point at (T=300 K, mu=0.2 eV)."""
    return [
        LinePhase("A", 0.0, -1.0, 0.004),
        LinePhase("B", 0.5, -1.2, 0.003),
        LinePhase("C", 1.0, -1.7, 0.001),
    ]


def test_calc_phase_diagram_unrefined_locus_all_interior(two_phase_ideal):
    df = calc_phase_diagram(two_phase_ideal, Ts=np.linspace(300, 1000, 5),
                            mu=np.linspace(-0.5, 0.5, 5), refine=False, keep_unstable=True)
    assert (df["locus"] == Locus.INTERIOR).all()


def test_calc_phase_diagram_refined_locus(triple_point_phases):
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15), keep_unstable=True)
    assert not df["locus"].isna().any()
    assert set(map(str, df["locus"])) <= {"interior", "boundary", "triple"}
    assert (df["locus"] == Locus.BOUNDARY).any()
    # refined rows are exactly the non-interior ones
    refined = df["refined"].fillna("no") != "no"
    assert (df.loc[refined, "locus"] != Locus.INTERIOR).all()
    assert (df.loc[~refined, "locus"] == Locus.INTERIOR).all()
    # frame edges are border=True but still interior
    edges = df["mu"].abs() == np.inf
    assert edges.any()
    assert df.loc[edges, "border"].all()
    assert (df.loc[edges, "locus"] == Locus.INTERIOR).all()


def test_calc_phase_diagram_refine_explicit_list(triple_point_phases):
    """An explicit refiner list is applied instead of the defaults."""
    from landau.refine import DelaunayLineRefiner
    # DelaunayLineRefiner is opt-in (not in the 2-D defaults) and emits no
    # triple points, so the explicit list is distinguishable from the default
    # set which does produce Locus.TRIPLE rows.
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15),
                            refine=[DelaunayLineRefiner()], keep_unstable=True)
    refined = df["refined"].fillna("no") != "no"
    assert refined.any()
    assert (df["locus"] == Locus.BOUNDARY).any()
    assert not (df["locus"] == Locus.TRIPLE).any()


def test_calc_phase_diagram_refine_empty_list_skips(triple_point_phases):
    """An explicit empty refiner list refines nothing, like refine=False."""
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15),
                            refine=[], keep_unstable=True)
    assert (df["refined"].fillna("no") == "no").all()
    assert (df["locus"] == Locus.INTERIOR).all()


def test_calc_phase_diagram_locus_triple(triple_point_phases):
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15))
    triple = df[df["locus"] == Locus.TRIPLE]
    assert not triple.empty
    # every triple point consists of three coexisting phases at one (T, mu)
    assert (triple.groupby(["T", "mu"])["phase"].nunique() == 3).all()
    assert np.allclose(triple["T"], 300.0, atol=10.0)
    assert np.allclose(triple["mu"], 0.2, atol=0.05)



# --- dphi column ---


def test_calc_phase_diagram_dphi_grid(triple_point_phases):
    """On the grid every phase is sampled at every (T, mu), so dphi is
    phi minus the closed-form minimum over all phases, zero exactly on the
    stable rows and strictly positive elsewhere."""
    Ts = np.linspace(220, 480, 12)
    mus = np.linspace(-0.05, 0.55, 15)
    df = calc_phase_diagram(triple_point_phases, Ts=Ts, mu=mus, refine=False, keep_unstable=True)
    TT, MM = np.meshgrid(Ts, mus, indexing="ij")
    min_phi = np.min([p.line_energy - TT * p.line_entropy - MM * p.fixed_concentration
                      for p in triple_point_phases], axis=0)
    ref = pd.DataFrame({"T": TT.ravel(), "mu": MM.ravel(), "min_phi": min_phi.ravel()})
    merged = df.merge(ref, on=["T", "mu"], how="left", validate="many_to_one")
    assert len(merged) == len(triple_point_phases) * Ts.size * mus.size
    np.testing.assert_allclose(merged["dphi"], merged["phi"] - merged["min_phi"], rtol=0, atol=1e-12)
    assert (merged.loc[merged["stable"], "dphi"] == 0).all()
    assert (merged.loc[~merged["stable"], "dphi"] > 0).all()


def test_calc_phase_diagram_dphi_refined(triple_point_phases):
    """Refined rows carry only their coexisting phases, so dphi is the
    spread of those phases' phi: rounding on a two-phase boundary, at most the
    coexistence tolerance _dominated admits on a triple point. The synthetic
    mu=+-inf edges have no phi and stay NaN."""
    from landau.refine import _COEXIST_TOL
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15), keep_unstable=True)
    edges = df["mu"].abs() == np.inf
    assert edges.any()
    assert df.loc[edges, "dphi"].isna().all()
    boundary = df["locus"] == Locus.BOUNDARY
    triple = df["locus"] == Locus.TRIPLE
    assert boundary.any() and triple.any()
    assert df.loc[boundary, "dphi"].between(0, 1e-12).all()
    assert df.loc[triple, "dphi"].between(0, _COEXIST_TOL).all()
    assert (df.loc[triple, "dphi"] == 0).sum() == 1



def test_calc_phase_diagram_dphi_only_with_unstable(triple_point_phases):
    """On a stable-only frame dphi is zero by construction, so it is left out."""
    df = calc_phase_diagram(triple_point_phases, Ts=np.linspace(220, 480, 12),
                            mu=np.linspace(-0.05, 0.55, 15))
    assert "dphi" not in df.columns


# --- f_excess / sub tests (issue #245) ---

_SUB_ATOL = 1e-12


def test_sub_endpoint_line_phases_have_zero_f_excess():
    """Terminal line phases at c=0 and c=1 are their own references; f_excess must be 0."""
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=0.3)
    df = calc_phase_diagram([a, b], Ts=np.array([300.0]), mu=np.array([0.3]), refine=False, keep_unstable=True)
    np.testing.assert_allclose(df.loc[df.phase == "A", "f_excess"].values, 0.0, atol=_SUB_ATOL)
    np.testing.assert_allclose(df.loc[df.phase == "B", "f_excess"].values, 0.0, atol=_SUB_ATOL)


def test_sub_near_endpoint_phase_is_not_the_reference():
    """f_excess of line phase at c=1 is 0 even when a phase at c=0.99 has lower f.

    sol at c=0.99 has f=0.500; bcc at c=1.0 has f=0.505.  sol is not at the
    pure component, so bcc is the c=1 reference and f_excess_bcc = 0.
    """
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    sol = LinePhase("sol", fixed_concentration=0.99, line_energy=0.500)
    bcc = LinePhase("bcc", fixed_concentration=1.0, line_energy=0.505)
    df = calc_phase_diagram([a, sol, bcc], Ts=np.array([300.0]), mu=np.array([1.0]), refine=False, keep_unstable=True)
    np.testing.assert_allclose(df.loc[df.phase == "bcc", "f_excess"].values, 0.0, atol=_SUB_ATOL)


def test_sub_f_excess_is_deviation_from_pure_component_chord():
    """f_excess equals f minus the chord between the pure-component free energies.

    A(c=0, f=0), B(c=1, f=1), mid(c=0.5, f=0.3): f0 = 0, f1 = 1.0, so
    f_excess_mid = 0.3 - (0*(1-0.5) + 1.0*0.5) = -0.2.
    """
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=1.0)
    mid = LinePhase("mid", fixed_concentration=0.5, line_energy=0.3)
    df = calc_phase_diagram([a, b, mid], Ts=np.array([300.0]), mu=np.array([0.5]), refine=False, keep_unstable=True)
    np.testing.assert_allclose(
        df.loc[df.phase == "mid", "f_excess"].values, 0.3 - 0.5, atol=_SUB_ATOL
    )


# --- _terminal_free_energies / _f_excess direct tests ---

_TERMINAL_ATOL = 1e-12


def _terminal_lines():
    a = LinePhase("A", fixed_concentration=0.0, line_energy=0.0, line_entropy=2e-4)
    b = LinePhase("B", fixed_concentration=1.0, line_energy=0.1, line_entropy=5e-4)
    return a, b


def _by_name(*phases):
    return {p.name: p for p in phases}


def _crossing_a():
    """A second c=0 phase whose free energy crosses A's at exactly T = 500."""
    return LinePhase("A2", fixed_concentration=0.0, line_energy=0.1, line_entropy=2e-4 + 0.1 / 500)


def test_terminal_free_energies_of_line_phases_are_their_line_free_energy():
    a, b = _terminal_lines()
    Ts = np.array([300.0, 700.0])
    out = _terminal_free_energies(_by_name(a, b), Ts, Ts, mu_lo=-0.1, mu_hi=0.1)
    np.testing.assert_allclose(out[:, 0], a.line_free_energy(Ts), atol=_TERMINAL_ATOL)
    np.testing.assert_allclose(out[:, 1], b.line_free_energy(Ts), atol=_TERMINAL_ATOL)


def test_terminal_free_energies_of_a_solution_are_its_end_members():
    """A solution phase contributes its true pure-component free energies, not a sampled tangent."""
    sol = IdealSolution("sol", LinePhase("sA", 0, 0.01, 1e-4), LinePhase("sB", 1, 0.05, 1e-4))
    Ts = np.array([300.0, 700.0])
    out = _terminal_free_energies(_by_name(sol), Ts, Ts, mu_lo=0.0, mu_hi=0.0)
    np.testing.assert_allclose(out[:, 0], sol.phase1.line_free_energy(Ts), atol=_TERMINAL_ATOL)
    np.testing.assert_allclose(out[:, 1], sol.phase2.line_free_energy(Ts), atol=_TERMINAL_ATOL)


def test_terminal_phases_locate_the_transition_between_grid_points():
    a, b = _terminal_lines()
    seq = _terminal_phases(_by_name(a, _crossing_a(), b), np.array([400.0, 600.0]), mu=-5.0, end=0)
    assert list(seq["phase"]) == ["A", "A", "A2", "A2"]
    np.testing.assert_allclose(seq["T"].iloc[1:3], 500.0, atol=1e-6)


def test_terminal_free_energies_take_the_lowest_phase_between_grid_points():
    """The c=0 phases cross at T=500, between the grid points 400 and 600: every
    temperature, on either side and right next to the crossing, takes the lower one."""
    a, b = _terminal_lines()
    a2 = _crossing_a()
    Ts = np.array([400.0, 450.0, 499.9, 500.1, 550.0, 600.0])
    out = _terminal_free_energies(_by_name(a, a2, b), np.array([400.0, 600.0]), Ts, mu_lo=0.0, mu_hi=0.0)
    expected = np.minimum(a.line_free_energy(Ts), a2.line_free_energy(Ts))
    np.testing.assert_allclose(out[:, 0], expected, atol=_TERMINAL_ATOL)
    assert (a.line_free_energy(Ts[:3]) < a2.line_free_energy(Ts[:3])).all()
    assert (a2.line_free_energy(Ts[3:]) < a.line_free_energy(Ts[3:])).all()


def test_terminal_free_energies_find_a_phase_stable_only_between_grid_points():
    """A3 is the stable c=0 phase only on 490 < T < 510, inside the grid interval
    (400, 600) whose ends are A and A2; it still sets f(0) there."""
    a, b = _terminal_lines()
    a2 = _crossing_a()
    a3 = LinePhase("A3", fixed_concentration=0.0, line_energy=0.049, line_entropy=3e-4)
    phases = _by_name(a, a2, a3, b)
    seq = _terminal_phases(phases, np.array([400.0, 600.0]), mu=-5.0, end=0)
    assert "A3" in set(seq["phase"])
    Ts = np.array([480.0, 495.0, 500.0, 505.0, 520.0])
    out = _terminal_free_energies(phases, np.array([400.0, 600.0]), Ts, mu_lo=0.0, mu_hi=0.0)
    expected = np.minimum.reduce([p.line_free_energy(Ts) for p in (a, a2, a3)])
    np.testing.assert_allclose(out[:, 0], expected, atol=_TERMINAL_ATOL)
    assert (a3.line_free_energy(Ts[1:4]) < np.minimum(a.line_free_energy(Ts[1:4]), a2.line_free_energy(Ts[1:4]))).all()


def test_terminal_free_energies_ignore_phases_short_of_the_pure_component():
    """Phases away from c=0/1 neither set f(0)/f(1) nor hide the end members, even
    one far below everything else that stays the most stable phase at the far mu."""
    a, b = _terminal_lines()
    near = LinePhase("near", fixed_concentration=0.99, line_energy=-1.0)
    nearer = LinePhase("nearer", fixed_concentration=1 - 1e-4, line_energy=-1.0)
    deep = LinePhase("deep", fixed_concentration=0.5, line_energy=-100.0)
    out = _terminal_free_energies(_by_name(a, b, near, nearer, deep), [300.0], [300.0], mu_lo=0.0, mu_hi=0.0)
    np.testing.assert_allclose(out[0], [a.line_free_energy(300.0), b.line_free_energy(300.0)],
                               atol=_TERMINAL_ATOL)


def test_terminal_free_energies_do_not_depend_on_the_mu_window():
    sol = IdealSolution("sol", LinePhase("sA", 0, 0.0, 1e-4), LinePhase("sB", 1, 0.05, 3e-4))
    Ts = np.array([200.0, 1000.0])
    wide = _terminal_free_energies(_by_name(sol), Ts, Ts, mu_lo=-1.0, mu_hi=1.0)
    narrow = _terminal_free_energies(_by_name(sol), Ts, Ts, mu_lo=0.02, mu_hi=0.03)
    np.testing.assert_allclose(narrow, wide, atol=_TERMINAL_ATOL)


class _LeavesPureAAbove500(Phase):
    """Sits at c = 0 below 500 K and at c = 0.3 above, at any mu."""

    def semigrand_potential(self, T, dmu):
        return -0.1 - dmu * self.concentration(T, dmu)

    def concentration(self, T, dmu):
        return 0.0 if T < 500 else 0.3


def test_terminal_free_energies_none_if_the_pure_component_is_lost_at_some_grid_T():
    _, b = _terminal_lines()
    phases = _by_name(_LeavesPureAAbove500("leaves"), b)
    assert _terminal_free_energies(phases, [300.0, 400.0], [300.0], mu_lo=0.0, mu_hi=0.0) is not None
    assert _terminal_free_energies(phases, [300.0, 600.0], [300.0], mu_lo=0.0, mu_hi=0.0) is None


@pytest.mark.parametrize("missing", [0, 1])
def test_terminal_free_energies_none_without_both_pure_components(missing):
    a, b = _terminal_lines()
    mid = LinePhase("M", fixed_concentration=0.5, line_energy=-0.1)
    phases = _by_name(mid, b) if missing == 0 else _by_name(a, mid)
    assert _terminal_free_energies(phases, [300.0], [300.0], mu_lo=-0.1, mu_hi=0.1) is None


def test_f_excess_is_f_minus_chord_between_pure_components():
    a, b = _terminal_lines()
    mid = LinePhase("M", fixed_concentration=0.4, line_energy=-0.2, line_entropy=1e-4)
    phases = {p.name: p for p in (a, b, mid)}
    df = pd.DataFrame({"T": [300.0, 300.0, 450.0, 450.0], "mu": [0.1, -np.inf, 0.2, 0.0],
                       "c": [0.4, 0.0, 0.4, 0.4], "phase": ["M", "A", "M", "M"]})
    df["f"] = [mid.line_free_energy(T) for T in df["T"]]
    df.index = [10, 20, 30, 40]
    out = _f_excess(df, phases, grid_Ts=[300.0, 450.0])
    assert list(out.index) == [10, 20, 30, 40]
    assert np.isnan(out[20])
    for i in (10, 30, 40):
        T = df.at[i, "T"]
        expected = mid.line_free_energy(T) - (0.6 * a.line_free_energy(T) + 0.4 * b.line_free_energy(T))
        np.testing.assert_allclose(out[i], expected, atol=_TERMINAL_ATOL)
    assert abs(out[10]) > 1e-2, "fixture must give the rows a non-trivial excess"


def test_f_excess_none_without_both_pure_components():
    a, _ = _terminal_lines()
    mid = LinePhase("M", fixed_concentration=0.5, line_energy=-0.1)
    df = pd.DataFrame({"T": [300.0], "mu": [0.0], "c": [0.5], "phase": ["M"], "f": [-0.1]})
    assert _f_excess(df, {"A": a, "M": mid}, grid_Ts=[300.0]) is None


def test_calc_phase_diagram_omits_f_excess_without_both_pure_components():
    """The reference is undefined, so the column is left out rather than filled."""
    a, _ = _terminal_lines()
    mid = LinePhase("M", fixed_concentration=0.5, line_energy=-0.1)
    df = calc_phase_diagram([a, mid], Ts=[300.0, 400.0], mu=np.linspace(-0.5, 0.5, 5),
                            refine=False, keep_unstable=True)
    assert "f_excess" not in df.columns
    assert "f" in df.columns


def test_calc_phase_diagram_f_excess_matches_pure_components_on_a_narrow_window():
    """On a mu window too narrow for any phase to come close to c=1 at high T, every row's
    f_excess is still referenced against the lowest end-member free energies."""
    fcc = IdealSolution("fcc", LinePhase("fccA", 0, -3.00, 1.0 * kB), LinePhase("fccB", 1, -2.00, 1.1 * kB))
    hcp = IdealSolution("hcp", LinePhase("hcpA", 0, -2.975, 1.8 * kB), LinePhase("hcpB", 1, -1.95, 1.1 * kB))
    liq = IdealSolution("liquid", LinePhase("liquidA", 0, -2.75, 5.0 * kB),
                        LinePhase("liquidB", 1, -1.75, 4.4 * kB))
    phases = [hcp, fcc, liq]
    df = calc_phase_diagram(phases, np.linspace(200, 1000, 9), np.linspace(0.7, 1.3, 30),
                            refine=False, keep_unstable=True)
    assert df.query("T == 1000").c.max() < 0.98, "window must stop short of c=1 at the top T"
    f0 = df["T"].map(lambda T: min(p.phase1.line_free_energy(T) for p in phases))
    f1 = df["T"].map(lambda T: min(p.phase2.line_free_energy(T) for p in phases))
    np.testing.assert_allclose(df.f_excess, df.f - (f0 * (1 - df.c) + f1 * df.c), atol=_TERMINAL_ATOL)


# --- get_transitions direct tests ---


def test_get_transitions_empty_frame():
    """No border rows: transition_unit/border_segment must carry the same dtypes as the populated path."""
    df = pd.DataFrame(
        {
            "mu": pd.Series(dtype=float),
            "T": pd.Series(dtype=float),
            "c": pd.Series(dtype=float),
            "phase": pd.Series(dtype=object),
            "border": pd.Series(dtype=bool),
        }
    )
    tdf = get_transitions(df)
    assert tdf.empty
    assert tdf["transition_unit"].dtype.kind == "i"
    assert tdf["border_segment"].dtype == object
