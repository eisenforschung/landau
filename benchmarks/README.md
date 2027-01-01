# Benchmarks

Microbenchmarks comparing the wall-time and fit quality of the
interpolators in `landau.interpolate` on a small set of representative
1-D datasets.

## Running

```bash
pip install -e .[test,constraints]
python benchmarks/bench_interpolators.py
```

The script prints a Markdown-friendly table of median wall-times (3
reps after a warm-up) and the training RMS for each `(case, method)`
pair.  All cases share `N_POINTS` (top of `bench_interpolators.py`)
so timings are directly comparable across datasets.  Methods that
don't apply to a case (e.g. `RedlichKister` on a temperature axis)
are caught and reported as skipped rather than aborting the run.
Add cases by editing `case_*` factories.

## `auto_nparam.py`

```bash
python benchmarks/auto_nparam.py
```

How often `PolyFit("auto")` returns the parameter count a noisy polynomial
was made with, against the smallest leave-one-out error without the
one-standard-error rule and against an L1 pre-fit on raw monomials, with `x`
on the unit interval and in kelvin.  A second table carries the selected
count into the fit and compares it with a Chebyshev least-squares fit of the
same count.

## `fit_units.py`

```bash
python benchmarks/fit_units.py
```

Whether each 1-D fit is the same fit when `x` and `y` are given in other units
(kelvin, a narrow window far from zero, volumes, J/mol, an energy offset), as
the deviation between the two on a dense grid, and how often the default
`SoftplusFit` recovers a two-term curve with `y` in three units.

## `bench_fast_interpolating_phase.py`

```bash
python benchmarks/bench_fast_interpolating_phase.py
```

Compares `FastInterpolatingPhase` against `SlowInterpolatingPhase` on a
`calc_phase_diagram`-style driver (scalar-`T` loop over a `dmu` array),
reporting wall-time, speedup, and each solver's error against a dense-grid
true minimum.  Fast is ~2 orders of magnitude faster and at least as
accurate (the brute reference's coarse 20-point grid can miss deep wells).

## `bench_label_renderer.py`

```bash
python benchmarks/bench_label_renderer.py
```

Fills figures of one to nine panels with a phase diagram each and compares
`landau.plot.labels._get_renderer`, which lays out the axes before label text
is measured, with a full `canvas.draw()` in its place: time of the whole plot,
time in that function, and whether the final images are identical.

## `cc_sampling_density.py`

```bash
python benchmarks/cc_sampling_density.py [--plot out.png]
```

Isolates the `ClausiusClapeyronRefiner` sampling-density regime that the
`dc_max` cap targets: a coexistence boundary that is flat in `mu`
(`dmu/dT -> 0`, where `_dT_adapt` saturates at `dT_max`) but whose plotted
concentration still sweeps.  Reports the point count and worst per-step
concentration jump for the old defaults (`dT_max=50`, no drift cap) vs the
new defaults (`dT_max=5`, `dc_max=0.01`); `--plot` writes the c-T scatter.


## `qha_eos_forms.py`

```bash
pip install -e .[test,phonopy]
python benchmarks/qha_eos_forms.py
```

Measures the equation-of-state fit that `PhonopyQuasiHarmonicPhase` minimises
over volume — a second approximation underneath the temperature interpolation
the class removes. Reports the fit residual, the leave-one-out error (shape
rather than freedom), and the spread of the reported free energy across
`vinet` / `birch_murnaghan` / `murnaghan`, on two volume sets of equal size but
different span so the span is separated from the degrees of freedom.

## `bench_get_transitions.py`

```bash
python benchmarks/bench_get_transitions.py
```

Times the tie-line pairing inside `get_transitions` (`_tie_lines`) against
the same pairing done with one `groupby.apply` call per `(mu, T)`, and puts
both next to the whole `get_transitions` call and a `plot_phase_diagram`
with the default poly method, which calls it once.
