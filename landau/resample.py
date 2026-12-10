"""
Error propagation for pedestrians.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .phases import Phase
from .calculate import calc_phase_diagram


@dataclass(frozen=True)
class RandomlyShiftedPhase(Phase):
    """
    Add a constant noise to an arbitrary phase.  Purely for error estimation via bootstrapping.

    The shift is drawn from ``numpy.random.default_rng(seed)``;
    with ``seed=None`` it is drawn from numpy's global RNG instead, so ``np.random.seed`` still fixes it.
    """

    name: str
    phase: Phase
    noise: float = 1e-3
    seed: int | tuple[int, ...] | None = None
    shift: float = field(init=False)

    def __post_init__(self):
        rng = np.random if self.seed is None else np.random.default_rng(self.seed)
        object.__setattr__(self, "shift", rng.normal(loc=0, scale=self.noise))

    def semigrand_potential(self, T, mu):
        return self.phase.semigrand_potential(T, mu) + self.shift

    def concentration(self, T, mu):
        return self.phase.concentration(T, mu)


def _resample_borders_once(phases, Ts, dmus, noise_norm, run=0, seed=None):
    """One bootstrap replicate; phase ``i`` draws its shift from the seed ``(seed, run, i)``, or from the global RNG
    if ``seed`` is None."""
    noise_phases = [
        RandomlyShiftedPhase(p.name, p, noise=noise_norm, seed=None if seed is None else (seed, run, i))
        for i, p in enumerate(phases)
    ]
    df = calc_phase_diagram(noise_phases, Ts, dmus, refine=True).query("border and -inf<mu<inf")
    df["run"] = run
    return df


def resample_borders(phases, Ts, dmus, noise_norm=1e-3, n=100, cores=20, seed=None):
    """Border rows of ``n`` phase diagrams, each with every phase shifted by an independent draw of
    ``N(0, noise_norm)``, labelled by a ``run`` column.

    Every replicate draws from its own seed ``(seed, run, phase index)``, so the draws do not depend on the
    worker that runs it;
    ``seed=None`` takes fresh entropy from the OS, an integer makes the result reproducible.
    """
    if seed is None:
        seed = np.random.SeedSequence().entropy
    with ProcessPoolExecutor(max_workers=cores) as pool:
        return pd.concat(
            list(
                pool.map(
                    _resample_borders_once,
                    [phases] * n,
                    [Ts] * n,
                    [dmus] * n,
                    [noise_norm] * n,
                    range(n),
                    [seed] * n,
                )
            ),
            ignore_index=True,
        )
