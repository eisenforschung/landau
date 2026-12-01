"""The water-ethanol azeotrope of TransitionTemperatures.ipynb has one interior congruent point.

Between the azeotrope (351.3 K, c = 0.894) and pure ethanol (351.4 K) the vapour-liquid lens
spans 0.1 K, so the Clausius-Clapeyron trace puts at most one point into it.  Whether that
point was tagged as an interior closure depended on where the trace's steps landed: the
liquid's interaction parameter changed by one part in 1e7 was enough to add a spurious
congruent point near 351.39 K, c = 0.995.
"""

import numpy as np
import pytest

from landau.calculate import calc_phase_diagram
from landau.features import Locus
from landau.interpolate import PolyFit
from landau.phases import FastInterpolatingPhase, IdealSolution, LinePhase, kB

T_W, T_E = 373.15, 351.4
S_W, S_E = 40.65e3 / T_W / 8.314, 38.6e3 / T_E / 8.314  # kB units
L0, L1 = 0.036840410955, -0.010367796046
C_AZ, T_AZ = 0.894, 351.3


def _diagram(L0):
    controls = [
        LinePhase(f"l{i}", fixed_concentration=c, line_energy=c * (1 - c) * (L0 + L1 * (2 * c - 1)), line_entropy=0.0)
        for i, c in enumerate([0, 0.25, 0.5, 0.75, 1])
    ]
    liquid = FastInterpolatingPhase("liquid", phases=controls, add_entropy=True, interpolator=PolyFit(4))
    vapour = IdealSolution(
        "vapour",
        LinePhase("vw", fixed_concentration=0, line_energy=S_W * kB * T_W, line_entropy=S_W * kB),
        LinePhase("ve", fixed_concentration=1, line_energy=S_E * kB * T_E, line_entropy=S_E * kB),
    )
    return calc_phase_diagram([liquid, vapour], np.linspace(340, 385, 90), mu=100)


@pytest.mark.parametrize("perturbation", [0.0, 1e-7, -1e-7, 2e-7, 5e-7])
def test_the_azeotrope_is_the_only_interior_congruent_point(perturbation):
    df = _diagram(L0 * (1 + perturbation))
    congruent = df[(df["locus"] == Locus.CONGRUENT) & np.isfinite(df["mu"])]
    assert congruent["T"].to_numpy() == pytest.approx([T_AZ, T_AZ], abs=1e-3)
    assert congruent["c"].to_numpy() == pytest.approx([C_AZ, C_AZ], abs=1e-3)
