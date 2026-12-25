"""Cost of preparing a figure for label measurement, against the number of panels.

Fills an n x n figure with one phase diagram per panel, once with
``landau.plot.labels._get_renderer`` and once with a full ``canvas.draw()``
in its place, and reports the time of the whole plot, the time spent in that
function, and whether the two final images are identical.

Run with ``python benchmarks/bench_label_renderer.py`` from the repo root.
"""

from __future__ import annotations

import time
import warnings
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from landau.calculate import calc_phase_diagram
from landau.phases import IdealSolution, LinePhase
from landau.plot import labels, plot_mu_phase_diagram, plot_phase_diagram

REPEATS = 3
CASES = [
    (plot_phase_diagram, 1, None),
    (plot_phase_diagram, 3, None),
    (plot_mu_phase_diagram, 3, None),
    (plot_phase_diagram, 2, "tight"),
    (plot_phase_diagram, 2, "constrained"),
]


def canvas_draw(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def fill(plot, df, n, layout, get_renderer):
    """Total time, time in `get_renderer`, and the image of one n x n figure."""
    spent = 0.0

    def timed(fig):
        nonlocal spent
        start = time.perf_counter()
        renderer = get_renderer(fig)
        spent += time.perf_counter() - start
        return renderer

    fig, axs = plt.subplots(n, n, figsize=(4 * n, 4 * n), squeeze=False, layout=layout)
    original, labels._get_renderer = labels._get_renderer, timed
    try:
        start = time.perf_counter()
        for ax in axs.flat:
            plot(df, ax=ax)
        total = time.perf_counter() - start
    finally:
        labels._get_renderer = original
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return total, spent, image


def main():
    warnings.simplefilter("ignore")
    phases = [
        LinePhase("A", 0.0, 0.0),
        LinePhase("B", 1.0, 0.0),
        LinePhase("AB", 0.5, -0.10),
        IdealSolution("liquid", LinePhase("A_l", 0.0, 0.10, 0.1 / 1000), LinePhase("B_l", 1.0, 0.08, 0.08 / 900)),
    ]
    df = calc_phase_diagram(phases, np.linspace(300, 1500, 60), np.linspace(-0.6, 0.6, 60))
    fill(plot_phase_diagram, df, 1, None, canvas_draw)  # warm-up

    print("| plot | panels | layout | renderer | plot [s] | in renderer [s] | same image |")
    print("|---|---|---|---|---|---|---|")
    for plot, n, layout in CASES:
        reference = None
        for name, fn in (("canvas.draw()", canvas_draw), ("_get_renderer", labels._get_renderer)):
            runs = [fill(plot, df, n, layout, fn) for _ in range(REPEATS)]
            total, spent = (median(r[i] for r in runs) for i in (0, 1))
            image = runs[0][2]
            reference = image if reference is None else reference
            same = np.array_equal(image, reference)
            print(f"| {plot.__name__} | {n}x{n} | {layout} | {name} | {total:.2f} | {spent:.3f} | {same} |", flush=True)


if __name__ == "__main__":
    main()
