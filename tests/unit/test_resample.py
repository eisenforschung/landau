"""Unit tests for landau.resample."""
import numpy as np
import pandas as pd
import pytest

from landau.phases import LinePhase, Phase
from landau.resample import RandomlyShiftedPhase, _resample_borders_once, resample_borders


@pytest.fixture
def base_phase():
    # fixed_concentration=0.5, line_energy=-1.0, line_entropy=0.0
    return LinePhase("base", 0.5, -1.0, 0.0)


def test_zero_noise_produces_zero_shift(base_phase):
    """With noise=0 the deterministic shift must be exactly 0."""
    r = RandomlyShiftedPhase("a", base_phase, noise=0.0)
    assert r.shift == 0.0


def test_semigrand_potential_adds_shift(base_phase):
    """semigrand_potential should equal the underlying potential plus the stored shift."""
    np.random.seed(0)
    r = RandomlyShiftedPhase("a", base_phase, noise=0.1)
    assert r.shift != 0.0  # guard against an accidentally zero draw obscuring the test
    assert r.semigrand_potential(300.0, 0.05) == base_phase.semigrand_potential(300.0, 0.05) + r.shift


def test_semigrand_potential_shift_is_constant_across_states(base_phase):
    """The same instance must apply the same shift at all (T, mu)."""
    np.random.seed(123)
    r = RandomlyShiftedPhase("a", base_phase, noise=0.1)
    deltas = [
        r.semigrand_potential(T, mu) - base_phase.semigrand_potential(T, mu)
        for T, mu in [(100.0, 0.0), (500.0, -0.1), (1000.0, 0.3)]
    ]
    assert np.allclose(deltas, r.shift)


def test_concentration_is_passthrough(base_phase):
    """Adding a constant noise to the potential must not change concentration."""
    r = RandomlyShiftedPhase("a", base_phase, noise=1.0)  # large noise on purpose
    assert r.concentration(300.0, 0.0) == base_phase.concentration(300.0, 0.0)


def test_is_subclass_of_phase(base_phase):
    """The wrapper must remain a Phase so it composes with calc_phase_diagram et al."""
    r = RandomlyShiftedPhase("a", base_phase, noise=0.0)
    assert isinstance(r, Phase)


def test_shift_scale_matches_noise():
    """Empirical std of shifts over many instances should approximate the noise level."""
    np.random.seed(42)
    base = LinePhase("base", 0.5, 0.0, 0.0)
    noise = 0.05
    shifts = np.array([RandomlyShiftedPhase("a", base, noise=noise).shift for _ in range(2000)])
    # Standard error of std for N=2000 samples of N(0, noise) is noise/sqrt(2*(N-1)).
    # Allow ~15% tolerance to keep the test stable across platforms.
    assert np.isclose(shifts.std(), noise, rtol=0.15)
    assert abs(shifts.mean()) < 0.01


# ---- _resample_borders_once ----

# Two terminal line phases: semigrand potential phi_A = 0, phi_B = -mu,
# so the A-B boundary falls at exactly mu = 0 for any T.
_TWO_PHASES = [LinePhase("A", 0, 0, 0), LinePhase("B", 1, 0, 0)]
_TS = np.linspace(300, 800, 5)
_DMUS = np.linspace(-0.3, 0.3, 30)


def test_resample_borders_once_all_rows_are_border():
    """All returned rows must have border=True and finite mu."""
    df = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.0)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert df["border"].all()
    assert np.isfinite(df["mu"]).all()


def test_resample_borders_once_run_column_value():
    """The 'run' column must equal the provided run argument on every row."""
    df = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.0, run=5)
    assert (df["run"] == 5).all()


def test_resample_borders_once_default_run_is_zero():
    df = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.0)
    assert (df["run"] == 0).all()


def _refined_mu(df):
    return df[df["refined"] != "no"]["mu"].to_numpy()


def test_resample_borders_once_noise_shifts_refined_boundary():
    """With nonzero noise the refined A-B boundary must shift from the noiseless mu=0 location."""
    df_zero = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.0)
    df_noisy = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, seed=0)
    phases = [RandomlyShiftedPhase(p.name, p, noise=0.05, seed=(0, 0, i)) for i, p in enumerate(_TWO_PHASES)]
    # phi_A = shift_A, phi_B = -mu + shift_B: the boundary sits at mu = shift_B - shift_A.
    expected = phases[1].shift - phases[0].shift
    assert abs(expected) > 1e-3  # guard against draws too close to obscure the shift
    np.testing.assert_allclose(_refined_mu(df_zero), 0.0, atol=1e-6)
    np.testing.assert_allclose(_refined_mu(df_noisy), expected, atol=1e-6)


# ---- seeding (#516) ----


def test_same_seed_same_shift(base_phase):
    a = RandomlyShiftedPhase("a", base_phase, noise=0.1, seed=(3, 1))
    b = RandomlyShiftedPhase("a", base_phase, noise=0.1, seed=(3, 1))
    assert a.shift == b.shift
    assert a == b


def test_different_seed_different_shift(base_phase):
    shifts = {RandomlyShiftedPhase("a", base_phase, noise=0.1, seed=s).shift for s in range(10)}
    assert len(shifts) == 10


def test_seeded_shift_ignores_global_rng(base_phase):
    np.random.seed(0)
    a = RandomlyShiftedPhase("a", base_phase, noise=0.1, seed=7)
    np.random.seed(1)
    b = RandomlyShiftedPhase("a", base_phase, noise=0.1, seed=7)
    assert a.shift == b.shift


def test_unseeded_shift_follows_global_rng(base_phase):
    np.random.seed(5)
    a = RandomlyShiftedPhase("a", base_phase, noise=0.1)
    np.random.seed(5)
    b = RandomlyShiftedPhase("a", base_phase, noise=0.1)
    assert a.shift == b.shift
    np.random.seed(5)
    assert a.shift == np.random.normal(scale=0.1)


@pytest.mark.parametrize("seed", [None, 0, (1, 2)])
def test_zero_noise_zero_shift_for_any_seed(base_phase, seed):
    assert RandomlyShiftedPhase("a", base_phase, noise=0.0, seed=seed).shift == 0.0


def test_resample_borders_once_reproducible_per_run():
    a = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, run=2, seed=11)
    b = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, run=2, seed=11)
    c = _resample_borders_once(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, run=3, seed=11)
    np.testing.assert_array_equal(_refined_mu(a), _refined_mu(b))
    assert not np.allclose(_refined_mu(a).mean(), _refined_mu(c).mean(), atol=1e-6)


def test_resample_borders_runs_draw_distinct_shifts():
    """Forked workers share the global RNG state; every run must still get its own shift."""
    df = resample_borders(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, n=4, cores=2)
    boundary = df[df["refined"] != "no"].groupby("run")["mu"].mean()
    assert len(boundary) == 4
    assert boundary.round(8).nunique() == 4


def test_resample_borders_seed_is_reproducible():
    a = resample_borders(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, n=3, cores=2, seed=42)
    b = resample_borders(_TWO_PHASES, _TS, _DMUS, noise_norm=0.05, n=3, cores=2, seed=42)
    pd.testing.assert_frame_equal(a, b)
