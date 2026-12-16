"""``cluster_T_c`` from the Delaunay triangulation against scikit-learn's single linkage.

``cluster_T_c`` used to run ``AgglomerativeClustering(linkage="single")`` without a
connectivity graph, which is O(n^2) in the stable rows of one phase.  It now keeps the
Delaunay edges shorter than the threshold and takes connected components.  On a toy binary
(two terminal solids, a 50:50 compound, an ideal liquid) sampled on an n x n (T, mu) grid,
this prints the time of ``plot_phase_diagram`` with either clustering, whether the two give the
same partition of every phase's stable rows, and whether the drawn figures are pixel-identical.

Run from the repo root:

    python benchmarks/bench_cluster_T_c.py

Measured 2026-12-16 (Python 3.13, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.10.0, pandas 3.0.5):

    grid 150x150:  23778 stable rows, largest phase   9797 | sklearn   0.41 s, Delaunay  0.12 s | same partition True | identical image True
    grid 300x300:  91720 stable rows, largest phase  38208 | sklearn   4.36 s, Delaunay  0.41 s | same partition True | identical image True
    grid 450x450: 204676 stable rows, largest phase  85436 | sklearn  21.58 s, Delaunay  0.69 s | same partition True | identical image True
"""

import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

import landau.calculate as lc
import landau.plot as lp
from landau.calculate import calc_phase_diagram
from landau.phases import IdealSolution, LinePhase

warnings.simplefilter("ignore")

PHASES = [
    LinePhase("A", 0.0, 0.00),
    LinePhase("B", 1.0, 0.00),
    LinePhase("AB", 0.5, -0.10),
    IdealSolution("liquid", LinePhase("A_l", 0.0, 0.10, 0.1 / 1000), LinePhase("B_l", 1.0, 0.08, 0.08 / 900)),
]


def sklearn_cluster_T_c(dd, *, distance_threshold):
    if dd.empty:
        return pd.Series(dtype=np.intp)
    X = np.column_stack([lc._rescale_T(dd["T"]), dd["c"]])
    clusterer = AgglomerativeClustering(n_clusters=None, distance_threshold=distance_threshold, linkage="single")
    return pd.Series(clusterer.fit_predict(X), index=dd.index)


def same_partition(a, b):
    # a bijection between the labels: as many distinct pairs as distinct labels on either side
    pairs = len(set(zip(a, b)))
    return pairs == len(set(a)) == len(set(b))


def render(df, cluster):
    lp.cluster_T_c = cluster
    try:
        fig, _ = plt.subplots()
        t0 = time.perf_counter()
        lp.plot_phase_diagram(df.copy())
        elapsed = time.perf_counter() - t0
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
    finally:
        lp.cluster_T_c = lc.cluster_T_c
    return elapsed, image


for n in [150, 300, 450]:
    df = calc_phase_diagram(PHASES, Ts=np.linspace(300, 1500, n), mu=np.linspace(-0.6, 0.6, n))
    stable = df.query("stable")
    t_old, img_old = render(df, sklearn_cluster_T_c)
    t_new, img_new = render(df, lc.cluster_T_c)
    partition = all(
        same_partition(
            sklearn_cluster_T_c(g, distance_threshold=0.2).to_numpy(),
            lc.cluster_T_c(g, distance_threshold=0.2).to_numpy(),
        )
        for _, g in stable.groupby("phase")
    )
    print(
        f"grid {n}x{n}: {len(stable):6d} stable rows, largest phase {stable.phase.value_counts().max():6d} | "
        f"sklearn {t_old:6.2f} s, Delaunay {t_new:5.2f} s | same partition {partition} | "
        f"identical image {np.array_equal(img_old, img_new)}",
        flush=True,
    )
