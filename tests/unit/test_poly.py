import numpy as np
import pandas as pd
import shapely
from hypothesis import given, strategies as st, settings
import landau.poly as poly_module
from landau.poly import (
    AbstractPolyMethod,
    Concave,
    Segments,
    _clean_points,
    _greedy_stitch,
    _integer_distances,
    _pca_sort_segment,
    _segment_tsp_polygon,
    _segments_from_labels,
    handle_poly_method,
)
import pytest
from matplotlib.patches import Polygon
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from unittest.mock import MagicMock

# Check if optional dependencies are available
try:
    import python_tsp
    from landau.poly import PythonTsp, SegmentPythonTsp

    HAS_PYTHON_TSP = True
except ImportError:
    HAS_PYTHON_TSP = False

try:
    import fast_tsp
    from landau.poly import FastTsp, SegmentFastTsp

    HAS_FAST_TSP = True
except ImportError:
    HAS_FAST_TSP = False


_T_GRID = 1000


@st.composite
def _phase_region(draw, phase, unit):
    # One (phase, phase_unit) group, traced as a smooth curve in a scalar
    # parameter `t` so that c, T and mu correlate with each other instead of
    # being drawn independently -- border points then look like a plausible
    # phase-region outline (as calc_phase_diagram would produce) rather than
    # unstructured noise.
    n_border = draw(st.integers(min_value=4, max_value=10))
    n_interior = draw(st.integers(min_value=0, max_value=3))
    n_points = n_border + n_interior
    # `t` on a grid: points at least 1 / _T_GRID apart along the curve. Drawn
    # as free floats, Hypothesis clusters them next to 0 and 1, which puts
    # several points within ~1e-7 of each other in the standardized coordinates
    # the polygon methods see; GEOS's concave hull loops forever on some such
    # clusters (five test-minimum-deps runs hit the six-hour job limit in
    # test_concave). No phase diagram from calc_phase_diagram carries border
    # points that close together.
    t = np.sort(
        draw(
            st.lists(
                st.integers(min_value=0, max_value=_T_GRID),
                min_size=n_points,
                max_size=n_points,
                unique=True,
            )
        )
    ) / _T_GRID

    # Integer, so that two flat regions share T exactly or differ by >= 1 K. A
    # free float can put one at T0 = 5e-324 and another at 0; once the (mu, T)
    # pairing below moves points between them, a region is flat but for a
    # subnormal, which make() does not short-circuit and on which GEOS's
    # concave hull segfaults.
    T0 = draw(st.integers(min_value=0, max_value=800))
    # Either a flat region in T (the line-phase case make() short-circuits) or
    # a T span that keeps grid neighbours apart against T0's float spacing.
    T_amp = draw(st.one_of(st.just(0.0), st.floats(min_value=1, max_value=200, allow_nan=False, allow_infinity=False)))
    mu0 = draw(st.floats(min_value=-8, max_value=8, allow_nan=False, allow_infinity=False))
    mu_amp = draw(st.floats(min_value=0, max_value=2, allow_nan=False, allow_infinity=False))
    c_lo = draw(st.floats(min_value=0.02, max_value=0.49, allow_nan=False, allow_infinity=False))
    c_hi = draw(st.floats(min_value=0.51, max_value=0.98, allow_nan=False, allow_infinity=False))
    # Capped so that grid neighbours on the sigmoid's tails stay apart in c as
    # well: a region flat in T keeps only its c spacing once the (mu, T)
    # pairing below has moved one of its points.
    steepness = draw(st.floats(min_value=1, max_value=8, allow_nan=False, allow_infinity=False))

    T = T0 + T_amp * t
    mu = mu0 + mu_amp * (2 * t - 1)
    # Ideal-solution-type sigmoid (cf. IdealSolution.concentration's
    # 1 / (1 + exp(...)) form): monotonic and bounded in (c_lo, c_hi) by
    # construction, unlike a sinusoid, which can double back on itself.
    c = c_lo + (c_hi - c_lo) / (1 + np.exp(-steepness * (t - 0.5)))

    border = np.zeros(n_points, dtype=bool)
    border[:n_border] = True

    return pd.DataFrame(
        {
            "c": c,
            "T": T,
            "mu": mu,
            "border": border,
            "phase": phase,
            "phase_unit": unit,
            "refined": border,
            "phase_id": f"{phase}_{unit}",
        }
    )


@st.composite
def poly_dataframe(draw):
    # Strategy to generate DataFrames suitable for testing poly methods.
    # Each phase gets one or two disconnected regions (simulating a phase
    # stable in separate windows); regions are concatenated below.
    groups = {
        phase: [draw(_phase_region(phase, unit)) for unit in range(draw(st.integers(min_value=1, max_value=2)))]
        for phase in ("A", "B")
    }
    region_list = [g for regions in groups.values() for g in regions]
    offsets = np.cumsum([0] + [len(g) for g in region_list[:-1]])
    df = pd.concat(region_list, ignore_index=True)

    # Segments (and its TSP variants) reduce border points via get_transitions,
    # which pairs rows sharing (mu, T) across different phases into a
    # coexistence point. Force a few such pairs between the first region of
    # each phase so those poly methods have real structure to stitch,
    # matching how a genuine two-phase boundary looks in calc_phase_diagram
    # output.
    a0, b0 = groups["A"][0], groups["B"][0]
    a_offset, b_offset = offsets[0], offsets[len(groups["A"])]
    a_borders = a_offset + a0.index[a0["border"]].to_numpy()
    b_borders = b_offset + b0.index[b0["border"]].to_numpy()
    n_pairs = draw(st.integers(min_value=1, max_value=min(3, len(a_borders), len(b_borders))))
    a_idx = draw(st.permutations(list(a_borders)))[:n_pairs]
    b_idx = draw(st.permutations(list(b_borders)))[:n_pairs]
    for ai, bi in zip(a_idx, b_idx):
        df.loc[bi, ["mu", "T"]] = df.loc[ai, ["mu", "T"]].to_numpy()

    return df


@settings(deadline=None)
@given(df=poly_dataframe())
def test_poly_dataframe_keeps_points_apart(df):
    # What the polygon methods see is each group's unique points, standardized
    # (AbstractPolyMethod.make). The strategy keeps them apart, see
    # _phase_region: the grid gives ~1e-3 along one region's curve and the
    # steepness cap keeps a flat-in-T region's c spacing above 1e-4 once the
    # (mu, T) pairing has moved one of its points off the flat. A group still
    # flat in T is left to make()'s LineString short-circuit and not measured.
    for _, g in df.groupby(["phase", "phase_unit"]):
        pp = np.unique(g[["c", "T"]].to_numpy(float), axis=0)
        if len(pp) < 2 or (np.ptp(pp, axis=0) == 0).any():
            continue
        pps = StandardScaler().fit_transform(pp)
        d = pairwise_distances(pps)
        np.fill_diagonal(d, np.inf)
        assert d.min() > 1e-4


@settings(deadline=None)
@given(df=poly_dataframe())
def test_concave(df):
    method = Concave()
    # Test apply (which calls prepare and make)
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@settings(deadline=None)
@given(df=poly_dataframe())
def test_segments(df):
    method = Segments()
    # Segments.prepare requires 'refined' and 'phase_id'
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@pytest.mark.skipif(not HAS_PYTHON_TSP, reason="python-tsp not installed")
@settings(deadline=None)
@given(df=poly_dataframe())
def test_python_tsp(df):
    method = PythonTsp()
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
@settings(deadline=None)
@given(df=poly_dataframe())
def test_fast_tsp(df):
    method = FastTsp()
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@pytest.mark.skipif(not HAS_PYTHON_TSP, reason="python-tsp not installed")
@settings(deadline=None)
@given(df=poly_dataframe())
def test_segment_python_tsp(df):
    method = SegmentPythonTsp()
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
@settings(deadline=None)
@given(df=poly_dataframe())
def test_segment_fast_tsp(df):
    method = SegmentFastTsp()
    res = method.apply(df)
    assert isinstance(res, (pd.Series, pd.DataFrame))
    if isinstance(res, pd.Series):
        for p in res:
            assert isinstance(p, Polygon)


@pytest.mark.skipif(not HAS_PYTHON_TSP, reason="python-tsp not installed")
def test_python_tsp_clustered_points():
    # Regression for GH-38: clustered border points can produce a
    # self-intersecting polygon that causes GEOSException in _trim_overlaps.
    n = 10
    # Two phases, each with many border points clustered near a single spot
    # plus one outlier so the convex hull is not just a point.
    data = {
        "c":         [0.0] * n + [0.05] + [1.0] * n + [0.95],
        "T":         [500.0] * n + [600.0] + [500.0] * n + [600.0],
        "mu":        [0.0] * (n + 1) + [0.0] * (n + 1),
        "border":    [True] * (n + 1) + [True] * (n + 1),
        "phase":     ["A"] * (n + 1) + ["B"] * (n + 1),
        "phase_unit":[0] * (n + 1) + [0] * (n + 1),
        "refined":   [True] * (n + 1) + [True] * (n + 1),
        "phase_id":  ["A_0"] * (n + 1) + ["B_0"] * (n + 1),
    }
    df = pd.DataFrame(data)
    result = PythonTsp().apply(df)
    assert isinstance(result, pd.Series)


def _skewed_border_points():
    # Square outline, 1e-7 apart in the first coordinate within one corner cluster:
    # span / smallest gap ~ 1e7, beyond fast_tsp's 65535 entry limit when normalised by the gap.
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cluster = np.array([[0.0, 0.0], [1e-7, 0.0], [2e-7, 0.0]])
    pp = np.vstack([cluster, corners[1:], [[0.5, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.5]]])
    return pp


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
def test_fast_tsp_skewed_spacing():
    pp = _skewed_border_points()
    n = len(pp)
    poly = FastTsp(duration_seconds=0.1)._make(pp, np.ones(n, dtype=bool), np.ones(n))
    assert isinstance(poly, shapely.Polygon)
    assert poly.is_valid
    assert poly.area == pytest.approx(1.0, abs=1e-6)


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
@pytest.mark.parametrize("method_cls", [FastTsp, SegmentFastTsp] if HAS_FAST_TSP else [])
@pytest.mark.parametrize("stop", [False, True])
def test_fast_tsp_stop_when_converged_forwarding(monkeypatch, method_cls, stop):
    # Only forwarded when set: fast-tsp < 0.2.2 does not accept the keyword.
    calls = []

    def find_tour(dists, duration_seconds, **kwargs):
        calls.append(kwargs)
        return list(range(len(dists)))

    monkeypatch.setattr(fast_tsp, "find_tour", find_tour)
    pp = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    label = np.array([0, 0, 1, 1])
    method_cls(stop_when_converged=stop)._make(pp, np.ones(4, dtype=bool), label)
    assert calls == [{"stop_when_converged": True} if stop else {}]


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
def test_segment_fast_tsp_skewed_spacing():
    # bottom edge starting in the clustered corner, and the top edge
    bottom = [[0.0, 0.0], [1e-7, 0.0], [2e-7, 0.0], [0.5, 0.0], [1.0, 0.0]]
    rest = [[1.0, 1.0], [0.5, 1.0], [0.0, 1.0]]
    pp = np.array(bottom + rest)
    label = np.array([0] * len(bottom) + [1] * len(rest))
    poly = SegmentFastTsp(duration_seconds=0.1)._make(pp, np.ones(len(pp), dtype=bool), label)
    assert isinstance(poly, shapely.Polygon)
    assert poly.is_valid


def test_handle_poly_method():
    assert isinstance(handle_poly_method("concave"), Concave)
    assert isinstance(handle_poly_method("segments"), Segments)
    if HAS_PYTHON_TSP:
        assert isinstance(handle_poly_method("tsp"), PythonTsp)
        assert isinstance(handle_poly_method("segment-tsp"), SegmentPythonTsp)
    if HAS_FAST_TSP:
        assert isinstance(handle_poly_method("fasttsp"), FastTsp)
        assert isinstance(handle_poly_method("segment-fasttsp"), SegmentFastTsp)

    # Test with custom arguments
    res = handle_poly_method("concave", alpha=0.2, min_c_width=0.02)
    assert isinstance(res, Concave)
    assert res.ratio == 0.2
    assert res.min_c_width == 0.02

    # ratio= keyword (canonical spelling) must not raise TypeError (regression for #172)
    res_ratio = handle_poly_method("concave", ratio=0.3)
    assert isinstance(res_ratio, Concave)
    assert res_ratio.ratio == 0.3

    # deprecated alpha= spelling still works
    res_alpha = handle_poly_method("concave", alpha=0.4)
    assert isinstance(res_alpha, Concave)
    assert res_alpha.ratio == 0.4

    # canonical ratio= beats deprecated alpha= when both are supplied
    res_both = handle_poly_method("concave", ratio=0.3, alpha=0.9)
    assert res_both.ratio == 0.3

    with pytest.raises(ValueError):
        handle_poly_method("invalid_method")

    with pytest.raises(TypeError):
        handle_poly_method(123)


@pytest.mark.skipif(not HAS_FAST_TSP, reason="fast-tsp not installed")
def test_handle_poly_method_default_chain_both_tsp():
    # segment-fasttsp heads the chain when fast-tsp is available.
    assert isinstance(handle_poly_method(None), SegmentFastTsp)


@pytest.mark.skipif(not HAS_PYTHON_TSP, reason="python-tsp not installed")
def test_handle_poly_method_default_chain_no_fasttsp(monkeypatch):
    # Without fast-tsp, segment-tsp is next in the chain.
    stripped = [x for x in poly_module.__all__ if x not in ("FastTsp", "SegmentFastTsp")]
    monkeypatch.setattr(poly_module, "__all__", stripped)
    assert isinstance(handle_poly_method(None), SegmentPythonTsp)


def test_handle_poly_method_default_chain_no_tsp(monkeypatch):
    # Without any TSP, concave is the fallback.
    stripped = [
        x for x in poly_module.__all__
        if x not in ("FastTsp", "SegmentFastTsp", "PythonTsp", "SegmentPythonTsp")
    ]
    monkeypatch.setattr(poly_module, "__all__", stripped)
    assert isinstance(handle_poly_method(None), Concave)


# --- AbstractPolyMethod.make repair tests ---


def test_make_repairs_ring_self_intersection():
    # A ring that retraces a zero-width spike is invalid ("Ring
    # Self-intersection"). make() must repair it to the enclosed polygon
    # instead of dropping the phase region (the solid phase vanished from
    # the Intermetallics c-T diagram this way: make_valid's default linework
    # algorithm returned a GeometryCollection that fell through the repair
    # branch, which is why the structure algorithm is used).
    points = np.array([
        (0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),  # square
        (0.0, 2.0), (2.0, 2.0),                          # spike vertices
    ])
    ring = np.array([
        (0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
        (0.0, 2.0), (2.0, 2.0), (0.0, 2.0),              # out and back
    ])

    class SpikedRing(AbstractPolyMethod):
        def _make(self, pp, border, segment_label):
            # make() hands _make scaled coordinates and inverse-transforms
            # the result, so emit the ring in the same scaled space
            return shapely.Polygon(StandardScaler().fit(points).transform(ring))

    df = pd.DataFrame(points, columns=["c", "T"])
    with pytest.warns(UserWarning, match="invalid polygon"):
        shape = SpikedRing(min_c_width=0).make(df)
    assert isinstance(shape, shapely.Polygon)
    assert shape.is_valid
    # the zero-area spike is gone, only the square remains
    assert shape.area == pytest.approx(16.0)


# --- min_c_width thickening tests ---

# make() round-trips the outline through a StandardScaler, so exact shapes
# come back only up to floating-point round-off.
_GEOM_ATOL = 1e-9


class _Hull(AbstractPolyMethod):
    """Outline = convex hull of the points, so a test fixes the exact shape."""

    def _make(self, pp, border, segment_label):
        return shapely.convex_hull(shapely.MultiPoint(pp))


def _region(points, phase="A"):
    return pd.DataFrame({
        "c": [p[0] for p in points],
        "T": [p[1] for p in points],
        "phase": phase,
        "phase_unit": 0,
        "border": True,
    })


def _drawn(method, df, phase="A"):
    """The shapely polygon apply() draws for one phase region."""
    return shapely.Polygon(method.apply(df)[(phase, 0)].get_xy())


def _c_extent(shape):
    return shape.bounds[2] - shape.bounds[0]


_LINE = [(0.4, T) for T in np.linspace(200.0, 800.0, 7)]


def test_make_returns_exact_outline():
    box = [(0.5, 200.0), (0.508, 200.0), (0.508, 800.0), (0.5, 800.0)]
    shape = _Hull(min_c_width=0.01).make(_region(box))
    assert shape.symmetric_difference(shapely.Polygon(box)).area < _GEOM_ATOL


def test_make_returns_line_phase_as_linestring():
    shape = _Hull(min_c_width=0.01).make(_region(_LINE))
    assert isinstance(shape, shapely.LineString)
    assert _c_extent(shape) == pytest.approx(0.0, abs=_GEOM_ATOL)



def _cleaning_frame(points, with_columns=True):
    """Frame whose border flag and segment label are functions of each row's point, so alignment is checkable."""
    pp = np.asarray(points, dtype=float).reshape(-1, 2)
    df = pd.DataFrame({"c": pp[:, 0], "T": pp[:, 1]})
    if with_columns:
        df["border"] = pp[:, 1] > pp[:, 0]
        df["border_segment"] = np.nan_to_num(np.floor(pp[:, 1]), posinf=-1, neginf=-2).astype(int)
    return df


def test_clean_points_defaults_missing_columns():
    pp, border, segment = _clean_points(_cleaning_frame([(0.2, 1.0), (0.1, 3.0)], with_columns=False), ["c", "T"])
    np.testing.assert_array_equal(pp, [[0.1, 3.0], [0.2, 1.0]])
    assert border.dtype == bool and not border.any()
    np.testing.assert_array_equal(segment, [1, 1])


def test_clean_points_drops_non_finite_before_dedup():
    points = [(0.3, 2.0), (np.inf, 2.0), (0.1, -np.inf), (0.3, 2.0), (0.2, np.nan), (0.1, 5.0)]
    pp, border, segment = _clean_points(_cleaning_frame(points), ["c", "T"])
    np.testing.assert_array_equal(pp, [[0.1, 5.0], [0.3, 2.0]])
    np.testing.assert_array_equal(border, [True, True])
    np.testing.assert_array_equal(segment, [5, 2])


def test_clean_points_sorts_by_first_variable_only():
    points = [(0.5, 1.0), (0.1, 9.0), (0.3, 4.0)]
    pp, _, segment = _clean_points(_cleaning_frame(points), ["T", "c"])
    np.testing.assert_array_equal(pp, [[1.0, 0.5], [4.0, 0.3], [9.0, 0.1]])
    np.testing.assert_array_equal(segment, [1, 4, 9])


@pytest.mark.parametrize("points", [[], [(np.inf, 1.0), (0.2, -np.inf)]])
def test_clean_points_returns_none_when_nothing_survives(points):
    assert _clean_points(_cleaning_frame(points), ["c", "T"]) is None


@given(
    st.lists(
        st.tuples(
            st.sampled_from([0.0, 0.25, 0.5, 1.0, np.inf]),
            st.sampled_from([-1.0, 0.5, 2.0, 7.5, -np.inf, np.nan]),
        ),
        max_size=30,
    )
)
def test_clean_points_keeps_arrays_aligned(points):
    cleaned = _clean_points(_cleaning_frame(points), ["c", "T"])
    finite = {p for p in points if np.isfinite(p).all()}
    if not finite:
        assert cleaned is None
        return
    pp, border, segment = cleaned
    assert {tuple(p) for p in pp} == finite
    assert len(pp) == len(finite)
    assert np.all(np.diff(pp[:, 0]) >= 0)
    np.testing.assert_array_equal(border, pp[:, 1] > pp[:, 0])
    np.testing.assert_array_equal(segment, np.floor(pp[:, 1]).astype(int))


def test_apply_draws_wide_region_exactly():
    # a eutectic liquid: the apex at (0.4, 600) must stay a sharp vertex
    v = [(0.0, 1000.0), (0.4, 600.0), (1.0, 900.0)]
    shape = _drawn(_Hull(min_c_width=0.01), _region(v))
    assert shape.symmetric_difference(shapely.Polygon(v)).area < _GEOM_ATOL


@pytest.mark.parametrize("width, expected", [(0.008, 0.018), (0.012, 0.012)])
def test_apply_thickens_only_regions_narrower_than_min_c_width(width, expected):
    box = [(0.5, 200.0), (0.5 + width, 200.0), (0.5 + width, 800.0), (0.5, 800.0)]
    shape = _drawn(_Hull(min_c_width=0.01), _region(box))
    assert _c_extent(shape) == pytest.approx(expected, abs=_GEOM_ATOL)


def test_apply_thickens_line_phase_to_min_c_width():
    shape = _drawn(_Hull(min_c_width=0.01), _region(_LINE))
    assert _c_extent(shape) == pytest.approx(0.01, abs=_GEOM_ATOL)


def test_apply_trims_thickened_region_back_to_neighbour_outline():
    wide = [(0.0, 200.0), (0.4, 200.0), (0.4, 800.0), (0.0, 800.0)]
    df = pd.concat([_region(wide, "A"), _region(_LINE, "B")], ignore_index=True)
    method = _Hull(min_c_width=0.01)
    a, b = _drawn(method, df, "A"), _drawn(method, df, "B")
    assert a.symmetric_difference(shapely.Polygon(wide)).area < _GEOM_ATOL
    assert a.intersection(b).area < _GEOM_ATOL
    # the line phase keeps only the half of its widening outside the wide region
    chord = b.intersection(shapely.LineString([(-1.0, 500.0), (2.0, 500.0)]))
    assert chord.bounds[0] == pytest.approx(0.4, abs=_GEOM_ATOL)
    assert chord.bounds[2] == pytest.approx(0.405, abs=_GEOM_ATOL)


# --- _greedy_stitch tests ---


def _segment(xs, ys):
    return pd.DataFrame({"c": xs, "T": ys})


@pytest.fixture
def unit_norm():
    return np.array([1.0, 1.0])


def test_greedy_stitch_empty(unit_norm):
    assert _greedy_stitch([], unit_norm, "c", "T") == []


def test_greedy_stitch_single_segment_returns_unchanged(unit_norm):
    seg = _segment([0.3, 0.4, 0.5], [10.0, 20.0, 30.0])
    out = _greedy_stitch([seg], unit_norm, "c", "T")
    assert len(out) == 1
    pd.testing.assert_frame_equal(out[0], seg)


def test_greedy_stitch_picks_min_x_as_head(unit_norm):
    left = _segment([0.0, 0.1], [0.0, 0.0])
    right = _segment([0.5, 0.6], [0.0, 0.0])
    # right is passed first, but left has smaller min(x) and should lead
    out = _greedy_stitch([right, left], unit_norm, "c", "T")
    assert out[0] is left
    assert out[1] is right


def test_greedy_stitch_flips_segment_when_end_is_closer(unit_norm):
    head = _segment([0.0, 0.1], [0.0, 0.0])  # head ends at (0.1, 0)
    # Other goes from x=0.5 down to x=0.2. Its end (x=0.2) is closer to
    # head's tail than its start (x=0.5) — should be flipped in place.
    other = _segment([0.5, 0.4, 0.3, 0.2], [0.0, 0.0, 0.0, 0.0])
    out = _greedy_stitch([head, other], unit_norm, "c", "T")
    assert out[0] is head
    assert out[1] is other
    # other was flipped: now starts at the previously-final row
    assert out[1].iloc[0]["c"] == pytest.approx(0.2)
    assert out[1].iloc[-1]["c"] == pytest.approx(0.5)


def test_greedy_stitch_no_flip_when_start_is_closer(unit_norm):
    head = _segment([0.0, 0.1], [0.0, 0.0])
    # Other starts at x=0.2 (close to head's tail) and ends at x=0.5 (far)
    other = _segment([0.2, 0.3, 0.4, 0.5], [0.0, 0.0, 0.0, 0.0])
    pre_flip = other.copy()
    out = _greedy_stitch([head, other], unit_norm, "c", "T")
    pd.testing.assert_frame_equal(out[1], pre_flip)


def test_greedy_stitch_three_segments_orders_by_distance():
    # head at x=[0,1], y=0; near segment touching head's tail; far segment
    # further out. Expected order: head, near, far.
    head = _segment([0.0, 1.0], [0.0, 0.0])
    near = _segment([1.1, 2.0], [0.0, 0.0])
    far = _segment([5.0, 6.0], [0.0, 0.0])
    norm = np.array([1.0, 1.0])
    out = _greedy_stitch([far, head, near], norm, "c", "T")
    assert [s.iloc[0]["c"] for s in out] == pytest.approx([0.0, 1.1, 5.0])


def test_greedy_stitch_norm_scales_axes():
    # y dominates raw distance, but a large y-norm should make x dominate.
    head = _segment([0.0, 0.1], [0.0, 0.0])  # head tail at (0.1, 0)
    seg_a = _segment([0.2, 0.3], [100.0, 100.0])  # close in x, far in raw y
    seg_b = _segment([5.0, 5.1], [0.5, 0.5])     # far in x, close in raw y
    # With unit norm, seg_b wins (y matters more)
    out_unit = _greedy_stitch(
        [head, seg_a.copy(), seg_b.copy()], np.array([1.0, 1.0]), "c", "T"
    )
    assert out_unit[1].iloc[0]["c"] == pytest.approx(5.0)
    # With y-norm large, y becomes irrelevant and seg_a (closer in x) wins
    out_scaled = _greedy_stitch(
        [head, seg_a.copy(), seg_b.copy()], np.array([1.0, 1000.0]), "c", "T"
    )
    assert out_scaled[1].iloc[0]["c"] == pytest.approx(0.2)


def test_greedy_stitch_custom_columns(unit_norm):
    # Sanity that the column names are honoured rather than hard-coded to c/T.
    head = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 0.0]})
    other = pd.DataFrame({"x": [3.0, 2.0], "y": [0.0, 0.0]})  # ends at x=2, closer
    out = _greedy_stitch([head, other], unit_norm, "x", "y")
    assert out[0] is head
    # other should have been flipped to start at x=2
    assert out[1].iloc[0]["x"] == pytest.approx(2.0)


# --- Segments._sort_segments tests ---


def test_sort_segments_orders_by_min_x_not_com_angle():
    # Three segments in a "^" arrangement (low-left, high-mid, low-right). Their
    # order around the joint centre of mass differs from their min(c) order, so a
    # COM-angle pre-sort would lead with a different segment than min(c). The order
    # of the output is fixed solely by _greedy_stitch's min(c) head heuristic, so it
    # must follow min(c). Pins that the removed arctan2 pre-sort had no effect.
    df = pd.DataFrame({
        "c": [0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
        "T": [0.0, 0.3, 0.6, 0.9, 0.0, 0.3],
        "border_segment": [0, 0, 1, 1, 2, 2],
    })

    com = df[["c", "T"]].mean()
    norm = np.ptp(df[["c", "T"]], axis=0).values
    com_angle = {
        lab: np.arctan2((g["T"].mean() - com["T"]) / norm[1],
                        (g["c"].mean() - com["c"]) / norm[0])
        for lab, g in df.groupby("border_segment")
    }
    com_order = sorted(com_angle, key=com_angle.get)
    min_x_order = sorted(com_angle, key=lambda lab: df.loc[df["border_segment"] == lab, "c"].min())
    # premise: the two orderings disagree, so the test can distinguish them
    assert com_order != min_x_order

    out = Segments._sort_segments(df)
    # order in which each segment's c-level first appears in the stitched output
    first_appearance = list(dict.fromkeys(out["c"].round(6)))
    assert first_appearance == [0.0, 0.5, 1.0]


# --- _pca_sort_segment tests ---


def test_pca_sort_segment_empty():
    pts = np.zeros((0, 2))
    result = _pca_sort_segment(pts)
    assert result.shape == pts.shape


def test_pca_sort_segment_single_point():
    pts = np.array([[3.0, 4.0]])
    result = _pca_sort_segment(pts)
    np.testing.assert_array_equal(result, pts)


def test_pca_sort_segment_collinear_x():
    # Collinear along x-axis in scrambled order; result must be monotone in x.
    pts = np.array([[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    result = _pca_sort_segment(pts)
    assert set(map(tuple, result.tolist())) == {(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)}
    xs = result[:, 0]
    assert np.all(np.diff(xs) >= 0) or np.all(np.diff(xs) <= 0)


def test_pca_sort_segment_diagonal_matches_argsort():
    # Points on y=x diagonal. PCA principal axis is [1,1]/sqrt(2).
    # Assert the returned order equals pts[argsort(PCA projection)].
    pts = np.array([[3.0, 3.0], [1.0, 1.0], [2.0, 2.0]])
    result = _pca_sort_segment(pts)
    pca = PCA(n_components=1)
    proj = pca.fit_transform(pts).ravel()
    expected = pts[np.argsort(proj)]
    np.testing.assert_array_equal(result, expected)


# --- _segments_from_labels tests ---


def test_segments_from_labels_empty():
    pp = np.zeros((0, 2))
    labels = np.array([], dtype=int)
    result = _segments_from_labels(pp, labels)
    assert result == []


def test_segments_from_labels_single_label():
    pts = np.array([[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    labels = np.array([7, 7, 7])
    result = _segments_from_labels(pts, labels)
    assert len(result) == 1
    assert set(map(tuple, result[0].tolist())) == {(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)}


def test_segments_from_labels_two_labels():
    pts = np.array([[1.0, 0.0], [0.0, 0.0], [3.0, 1.0], [2.0, 1.0]])
    labels = np.array([0, 0, 1, 1])
    result = _segments_from_labels(pts, labels)
    assert len(result) == 2
    assert set(map(tuple, result[0].tolist())) == {(0.0, 0.0), (1.0, 0.0)}
    assert set(map(tuple, result[1].tolist())) == {(2.0, 1.0), (3.0, 1.0)}


def test_segments_from_labels_each_group_pca_sorted():
    # Two groups of 3 collinear points; each must come out monotone along its axis.
    pts = np.array([
        [2.0, 0.0], [0.0, 0.0], [1.0, 0.0],   # label 0, collinear along x
        [0.0, 3.0], [0.0, 1.0], [0.0, 2.0],   # label 1, collinear along y
    ])
    labels = np.array([0, 0, 0, 1, 1, 1])
    result = _segments_from_labels(pts, labels)
    assert len(result) == 2
    xs = result[0][:, 0]
    ys = result[1][:, 1]
    assert np.all(np.diff(xs) >= 0) or np.all(np.diff(xs) <= 0)
    assert np.all(np.diff(ys) >= 0) or np.all(np.diff(ys) <= 0)


# --- _integer_distances tests ---


def test_integer_distances_unbounded_normalises_to_smallest_gap():
    dm = np.array([[0.0, 0.5, 1.5], [0.5, 0.0, 2.0], [1.5, 2.0, 0.0]])
    np.testing.assert_array_equal(_integer_distances(dm), [[0, 1, 3], [1, 0, 4], [3, 4, 0]])


@pytest.mark.parametrize("limit", [None, 65535])
def test_integer_distances_are_int64(limit):
    # numpy's default integer has 32 bits on wasm32; 1e10 does not fit there.
    dm = np.array([[0.0, 1e-10, 1.0], [1e-10, 0.0, 1.0], [1.0, 1.0, 0.0]])
    out = _integer_distances(dm, limit)
    assert out.dtype == np.int64
    assert out.max() == (10**10 if limit is None else limit)


def test_integer_distances_bound_scales_largest_to_limit():
    # span / smallest gap = 1e6, far beyond the limit.
    dm = np.array([[0.0, 1e-6, 1.0], [1e-6, 0.0, 1.0], [1.0, 1.0, 0.0]])
    out = _integer_distances(dm, 1000)
    assert out.max() == 1000
    # the large distances keep their relative size ...
    assert out[0, 2] == out[1, 2] == 1000
    # ... and the tiny positive one is neither dropped to zero nor inflated.
    assert out[0, 1] == out[1, 0] == 1
    assert (out.diagonal() == 0).all()


@given(
    gaps=st.lists(st.floats(1e-9, 1.0), min_size=2, max_size=12),
    limit=st.integers(10, 65535),
)
def test_integer_distances_bound_never_collapses(gaps, limit):
    x = np.concatenate([[0.0], np.cumsum(gaps)])
    dm = np.abs(x[:, None] - x[None, :])
    out = _integer_distances(dm, limit)
    assert out.max() <= limit
    assert np.array_equal(out == 0, dm == 0)
    # monotone: a larger distance never gets a smaller integer.
    order = np.argsort(dm, axis=None)
    assert (np.diff(out.ravel()[order]) >= 0).all()


def test_integer_distances_bound_resolves_comparable_distances():
    # Normalising by the smallest gap would round 1.0 and sqrt(2) to the same integer.
    dm = np.array([[0.0, 1.0, np.sqrt(2)], [1.0, 0.0, 1.0], [np.sqrt(2), 1.0, 0.0]])
    out = _integer_distances(dm, 65535)
    assert out[0, 2] == 65535
    assert out[0, 1] == round(65535 / np.sqrt(2))


def test_segment_tsp_polygon_passes_bounded_matrix_to_solver():
    # Endpoint spacing ratio of ~1e7 would overflow a 65535-bounded solver if normalised by the smallest gap.
    seg0 = np.array([[0.0, 0.0], [0.5, 0.0]])
    seg1 = np.array([[0.5 + 1e-7, 0.0], [1.0, 1.0]])
    seen = []

    def tour(dm):
        seen.append(dm)
        return [0, 1, 2, 3]

    _segment_tsp_polygon([seg0, seg1], tour, max_distance=65535)
    assert seen[0].max() == 65535
    assert seen[0][1, 0] == 0  # intra-segment edge stays zero


# --- _segment_tsp_polygon tests ---


def _identity_tour(dm):
    return list(range(len(dm)))


def test_segment_tsp_polygon_no_segments():
    assert _segment_tsp_polygon([], _identity_tour) is None


def test_segment_tsp_polygon_single_segment_two_points():
    seg = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert _segment_tsp_polygon([seg], _identity_tour) is None


def test_segment_tsp_polygon_single_segment_triangle():
    seg = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
    result = _segment_tsp_polygon([seg], _identity_tour)
    assert isinstance(result, shapely.Polygon)
    assert not result.is_empty


def test_segment_tsp_polygon_all_zero_distances():
    # All endpoints at the same location → pairwise distance matrix is all-zero
    # → solve_tour must not be called; convex-hull fallback returned instead.
    seg = np.array([[1.0, 1.0], [1.0, 1.0]])
    called = []

    def tracking_tour(dm):
        called.append(dm)
        return list(range(len(dm)))

    result = _segment_tsp_polygon([seg, seg.copy()], tracking_tour)
    assert not called
    assert result is not None


class TestSegmentTspPolygonTraversalDirection:
    """A segment is appended to the polygon in the direction set by the parity
    of the tour node through which it is first entered. Segment k owns nodes 2k
    (its start endpoint) and 2k+1 (its end endpoint); entering via the even node
    walks the segment in stored order, via the odd node reverses it. Both tests
    stitch the same two segments and read the polygon back as one chunk per
    segment, asserting each chunk against ``seg`` or ``seg[::-1]``.
    """

    def test_even_entry_node_keeps_segment_order(self):
        seg0 = np.array([[0.0, 0.0], [1.0, 0.0]])
        seg1 = np.array([[1.0, 1.0], [0.0, 1.0]])
        # Tour enters seg0 via node 0 (even) and seg1 via node 2 (even).
        result = _segment_tsp_polygon([seg0, seg1], lambda dm: [0, 1, 2, 3])
        assert isinstance(result, shapely.Polygon)
        coords = np.array(result.exterior.coords)[:-1]  # drop closing vertex
        np.testing.assert_allclose(coords[:2], seg0)
        np.testing.assert_allclose(coords[2:], seg1)

    def test_odd_entry_node_reverses_segment(self):
        seg0 = np.array([[0.0, 0.0], [1.0, 0.0]])
        seg1 = np.array([[1.0, 1.0], [0.0, 1.0]])
        # Tour enters seg0 via node 1 (odd) and seg1 via node 3 (odd).
        result = _segment_tsp_polygon([seg0, seg1], lambda dm: [1, 0, 3, 2])
        assert isinstance(result, shapely.Polygon)
        coords = np.array(result.exterior.coords)[:-1]
        np.testing.assert_allclose(coords[:2], seg0[::-1])
        np.testing.assert_allclose(coords[2:], seg1[::-1])


def test_segment_tsp_polygon_rotated_tour_cut_inside_segment():
    # A cyclic tour may be returned in a rotation whose ends fall inside a
    # segment: [1, 2, 3, 0] is the same cycle as [0, 1, 2, 3], cut through
    # seg0's zero-cost intra edge. Reconstructing it naively walks seg0
    # backward (first encounter at node 1) while keeping its position in the
    # sequence, yielding a self-intersecting bow-tie instead of the square.
    seg0 = np.array([[0.0, 0.0], [1.0, 0.0]])
    seg1 = np.array([[1.0, 1.0], [0.0, 1.0]])
    result = _segment_tsp_polygon([seg0, seg1], lambda dm: [1, 2, 3, 0])
    assert isinstance(result, shapely.Polygon)
    assert result.is_valid
    assert result.equals(shapely.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]))


@pytest.mark.parametrize(
    "shape",
    [
        shapely.LineString([(0, 0), (1, 1)]),
        shapely.MultiPolygon(
            [
                shapely.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                shapely.Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
            ]
        ),
        shapely.Point(0, 0),
        shapely.Polygon(),
    ],
    ids=["linestring", "multipolygon", "point", "empty_polygon"],
)
def test_to_mpl_polygon_non_polygon_returns_none(shape):
    assert AbstractPolyMethod._to_mpl_polygon(shape) is None


def test_to_mpl_polygon_degenerate_boundary_returns_none():
    # A Polygon whose exterior ring has collapsed below 3 coordinates.
    shape = MagicMock(spec=shapely.Polygon)
    shape.is_empty = False
    shape.exterior.coords = [(0.0, 0.0), (1.0, 0.0)]
    assert AbstractPolyMethod._to_mpl_polygon(shape) is None


def test_to_mpl_polygon_valid_polygon_round_trips_coords():
    shape = shapely.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    result = AbstractPolyMethod._to_mpl_polygon(shape)
    assert isinstance(result, Polygon)
    np.testing.assert_array_equal(result.get_xy(), np.asarray(shape.exterior.coords))


def test_trim_overlaps_keeps_the_polygon_of_a_geometry_collection():
    """Subtracting a neighbour that touches a near-collapsed corner returns the
    polygon plus the collapsed corner as a line (GEOS 3.14); the polygon is kept."""
    thin_corner = shapely.Polygon(
        [(2.5110043280762717e-08, 362.6412363021421), (0.0, 362.64119129843897),
         (0.023278186717200403, 402.8725155052157), (0.0, 815.9426804214906)]
    )
    neighbour = shapely.Polygon(
        [(-5.551115123125783e-17, 815.9426804214906), (0.5426648626757327, 814.5436584928062),
         (2.930988785010413e-14, 934.6938775510205)]
    )
    shapes = pd.Series({("thin", 0): thin_corner, ("neighbour", 0): neighbour})
    trimmed = Concave()._trim_overlaps(shapes, shapes)
    assert isinstance(trimmed["thin", 0], shapely.Polygon)
    assert trimmed["thin", 0].area == pytest.approx(thin_corner.area, rel=1e-6)
    assert AbstractPolyMethod._to_mpl_polygon(trimmed["thin", 0]) is not None


def test_trim_overlaps_keeps_a_region_its_neighbour_covers():
    inner, outer = shapely.box(0.4, 0.4, 0.6, 0.6), shapely.box(0.0, 0.0, 1.0, 1.0)
    shapes = pd.Series({("inner", 0): inner, ("outer", 0): outer})
    trimmed = Concave()._trim_overlaps(shapes, shapes)
    assert trimmed["inner", 0].equals(inner)
