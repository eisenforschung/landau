# AGENTS.md

Reference for AI coding agents working on landau (Claude loads it through `CLAUDE.md`).
It describes the code as it is now.
History — which PR did what, when, and what it replaced — lives in git and on the issue tracker, not here.

When editing this file, write one sentence per line, and one `;`-clause per line.
Never hard-wrap or join lines.
Many PRs touch this file at once, and line-per-sentence keeps their diffs small and mergeable.
`python .github/scripts/reflow_agent_docs.py` applies the rule, and `--check` reports violations.

**landau.py** calculates thermodynamic equilibria and plots phase diagrams in the (semi-)grand ensemble, mostly for binary alloys.
Dataclass-heavy, with plug-in strategies: `Phase`, `Interpolator`, `Refiner`, `AbstractPolyMethod`.

## Working style (read this first)

Distilled from maintainer feedback;
several of these have been violated often enough to repeat.

### Tone in PRs, commits, and comments

- Terse, imperative.
  No "Happy to...", no apologies, no enthusiasm filler.
- PR bodies are plain technical reports: no **bold** headline numbers, no "Conclusion" sections, no `[Fix this →]` action links, no marketing claims ("dramatic speedup").
- Do not invoke the maintainer's name or authority in PR bodies or comments.
- Keep the PR description in sync with the diff;
  when review or later commits invalidate a claim in the body, edit the body.
- When naming another PR's issue in a commit message or PR body, avoid closing keywords ("closes #N") unless closure is intended — GitHub applies them on push to `main`.

### Comments and docstrings

- Reflect only the current state of the code.
  Historical motivation is fine (why a threshold exists);
  intermediate steps, rejected alternatives and "old vs new" comparisons belong in the PR description.
- Never reference thresholds, approaches or behaviour that no longer exist.

### Evidence over claims

- Cite the commit hash, file path, test count or command output behind any claim.
  A number in a PR body comes with the script that produced it, committed under `benchmarks/` in the same PR.
- For physics/numerics, rather say nothing than something unverified.
- If asked to verify, actually verify — read the docs, run the code.
  Do not re-assert.

### Scope and abstraction

- Minimal change: "rather merge less features now and extend later than break API".
- Before writing a helper, check the codebase and existing deps (numpy, scipy, shapely, matplotlib.testing, pyiron_snippets) for one that already does the job.
- One purpose per PR.
  Notebooks, benchmarks, refactors and unrelated fixes go in separate PRs;
  when a PR grows a second concept, propose splitting before pushing more.
- Speculative or "might be useful" work gets parked, not landed.

### Tests

- Assert tight conditions a degenerate/constant solution would fail.
  Loose `atol=0.05` "it ran" tests get rejected.
- Hypothesis for round-trip recovery (random coeffs in → `fit()` → coeffs out) where applicable.
- Share one `atol` constant across related tests instead of scattering magic numbers.

### Debugging numerics

- When diagnosing a fit/solver/physics issue, plot the relevant landscape (loss vs parameter, etc.), attach it inline to the PR comment, and add a walkthrough section to a notebook so the maintainer can step through it.

### Git

- Merge commits are disabled on GitHub.
  Never `git merge` to update a branch: `git reset` off any stray merge, `git rebase origin/main`, force-push.
- Conventional Commits drive `release-please` (`feat:`/`fix:`/`docs:`/`test:`/`chore:`/`refactor:`, `!` or `BREAKING CHANGE:` for breaks);
  non-conforming messages are ignored by the release tooling.
- Do not commit `.hypothesis/`, `_version.py`, stray top-level scripts, or duplicates of files you are adding.
- Notebooks are committed with executed outputs only.

## Hard constraints

- **Pandas 2 and 3 are both supported**, so every `groupby().apply()` passes `include_groups=False`.
  Do not drop pandas 2 support.
  The single-group `apply` workaround lives in `calculate._apply_series(grouped, fn, name)` — reuse it.
  Pinned by `tests/regression/test_single_group_apply.py` and `test_cluster_phase_pandas3.py`.
- **`shapely>=2.1`**: `AbstractPolyMethod.make` repairs self-intersecting rings with `make_valid(method="structure", keep_collapsed=False)`, which returns the enclosed polygon instead of a `GeometryCollection`.
- **Lower bounds are tested**: `test-minimum-deps.yml` installs every direct dep at its floor (`uv pip install --resolution lowest-direct`) in a Python 3.11 venv;
  raising a feature's requirement means raising the floor in `pyproject.toml`.
- **Module names have no underscores**: `asewrapper`, not `ase_wrapper`.
  Promote a module to a subpackage once it grows.
- **Optional deps** gate behind `pyiron_snippets.import_alarm.ImportAlarm` (import works, instantiation raises).
  In tests: a module-level `pytestmark = pytest.mark.skipif(ImportAlarm(...).message is not None, ...)` when a whole file needs one extra (`tests/unit/phases/test_ase.py`), per-test `skipif` on `try/except`-set flags when a file mixes extras (`tests/unit/test_poly.py`).
  A bare `try/except ImportError` is not a gate.
- **Deprecations** use `pyiron_snippets` `@deprecate(..., version="2.0")` for functions/kwargs.
  Classes can't be wrapped without breaking `isinstance`, so deprecated classes warn from `__post_init__` (`_warn_deprecated_phase`, `stacklevel=4`).

## Commands

```bash
pip install -e .[test,constraints,fast-tsp,python-tsp]   # CI extras; also: ase, phonopy, docs, test-fleche
pytest                                                   # full suite (pytest -k pattern, file::test as usual)
pytest -m fleche                                         # fleche digest-hook tests, need .[test-fleche]; own CI job
ruff check .                                             # line length 120
sphinx-build -b html docs docs/_build/html               # docs, needs .[docs]
python tests/integration/testplots.py --only 2d_basics 2d_toy --poly-method fasttsp   # PNGs → tests/integration/_plots/
```

Python `>=3.11,<3.15`.

## Architecture

The semi-grand potential `phi(T, dmu)` is the central quantity;
equilibrium is `argmin` over phases, and `c = -∂phi/∂dmu`.
`Phase` and `Interpolator` subclasses are frozen dataclasses (immutable, structurally hashable);
`Refiner` subclasses are plain mutable classes;
`AbstractPolyMethod` is a non-frozen dataclass.
Every phase obeys a scalar-in/scalar-out, shape-preserving contract;
0-d numpy results collapse to Python scalars through the single helper `_scalarize` (`interpolate/basic.py`).

### `landau/phases/`

- `__init__.py`: the `Phase` ABC,
  `AbstractLinePhase`,
  `LinePhase`,
  `TemperatureDependentLinePhase`,
  `IdealSolution`, the interpolating phases, the ideal-mixing entropy `S(c)` and `check_concentration_interpolation`.
  User-facing classes are re-exported from `landau/__init__.py`;
  `Phase`/`AbstractLinePhase` stay under `landau.phases`.
- Pickling: `Phase.__getstate__` returns the dataclass fields only, so neither the per-process salted `_hash` nor a cached closure fit is pickled;
  there is no `__setstate__` and no version check.
  fleche's value stores rebuild a destructured dataclass with `object.__new__` and `setattr` per field, skipping both `__post_init__` and `__setstate__`;
  so anything a phase derives outside its fields is a `cached_property` computed on first use (`_hash`, `PhonopyQuasiHarmonicPhase._key`/`_lowest`/`_stable`), never set in `__post_init__`;
  `__post_init__` only validates and normalises fields.
- Deprecated, removal at 2.0: `RegularSolution` and `InterpolatingPhase` (use `FastInterpolatingPhase`, with `interpolator=RedlichKister(n)` for a regular solution), the typo alias `TemperatureDepandantLinePhase`, and the solution phases' `check_interpolation` methods, which forward to `check_concentration_interpolation`.
  `TemperatureDependentLinePhase.check_interpolation` is not deprecated.
  The suite, testplots and notebooks still construct the deprecated classes — new code should not.
- `FastInterpolatingPhase` is the default solution phase;
  `SlowInterpolatingPhase` (per-scalar `scipy.optimize.brute`) is the reference oracle it is tested against.
  Fast: per `T`, evaluate the slope of `f(c) = fe(c) - T·S(c)` on a 201-point grid (`_n_grid`), which brackets every minimum of `f(c) - c·dmu` (both branches of a miscibility gap);
  each is polished by 6 Newton steps (`_n_newton`, bisecting when a step leaves the bracket) in the logit `u = log(c/(1-c))`, where the entropy term is linear so the polish is well-conditioned from dilute to saturated;
  the polished minima are then compared, since grid values cannot rank two branches near coexistence.
  First derivative from `fe.deriv()`, second by finite difference at `_fd2 = 1e-3`;
  `c = -∂phi/∂dmu` holds to ~1e-6.
  `_find_phi_c_cached` (`lru_cache` keyed on both arrays' `(shape, tobytes())`) lets `semigrand_potential` and `concentration` share one solve.
  `concentration_range` and `maximum_extrapolation` are mutually exclusive (`ValueError` if both set).
- `Surface2DInterpolatingPhase(surface_interpolator=...)` (required kwarg) fits one `f(T, c)` surface globally from line phases sampled over `temperature_range`, then reuses the Fast solver on `FittedSurface.slice_at(T)`.
- `pointdefects.py`: `AbstractPointDefect`, `ConstantPointDefect`, `PointDefectedPhase` (host line phase + sublattices, with `site_fractions(T, dmu)`), and the sublattice models.
  `AbstractPointDefectSublattice` is the ABC, with hooks `_site_log_partition(s)` → `L` and `_site_normalization(s)` → `D`, coupled by `D = 1/L'`.
  `PointDefectedPhase` clamps `c` to `[0, 1]` and continues `phi` as the tangent line past each saturation point (`_clamp_fixed_T`, window from `_saturation_window`), so the unbounded LTE model can't drive `phi → -∞` and spuriously win `argmin`;
  a no-op for the bounded models.
  `PointDefectedPhase.__post_init__` rejects repeated `sublattice` indices (each entry has its own sites, so defects sharing a sublattice go in one entry's `defects`) and `sublattice_fraction`s summing above 1;
  a sum below 1 is fine, since only sublattices that host defects are listed.
  Block exclusion needs no class: a `PointDefectSublattice` on `sublattice_fraction = η·m` with each defect's `excess_entropy` raised by `kB·ln(1/m)`.
  Only the pre-split names are re-exported from `landau.phases` (`AbstractPointDefect` as alias, `ConstantPointDefect`/`PointDefectSublattice`/`PointDefectedPhase` behind deprecation shims);
  import everything else from `landau.phases.pointdefects`.
  The sublattice ABC's three concrete models are siblings, not a subclass chain:
  - `PointDefectSublattice` — exact, `L = ln(1+s)`.
  - `LowTemperatureExpansionSublattice` — dilute, `L = s`, unnormalised site fractions.
  - `CappedPointDefectSublattice` — exact below `s* = m/(1-m)` (`m = max_site_fraction`), a line phase at total site fraction `m` above, and `phi_capped ≥ phi_exact` everywhere.
- `asewrapper.py`: `AsePhase(AbstractLinePhase)` wrapping `ase.thermochemistry.ThermoChem`;
  Helmholtz, falling back to Gibbs at 1 atm;
  `atoms_per_formula` normalises per atom;
  equality/hash by the pickled thermochem without the `verbose` flag ASE writes on every evaluation (`_thermochem_bytes`).
- `quasiharmonic.py`: `PhonopyQuasiHarmonicPhase(AbstractLinePhase)` evaluates `min_V [E(V) + F_vib(V, T)]` from phonopy `ThermalProperties` at any `T` instead of fitting a sampled `F(T)`.
  Mutates the `temperatures` of the phonopy objects it is given.
  `eos` is an `Interpolator` (default `PolyFit(8)`, fitted in a centred scaled volume coordinate, fixed parameter count — per-T selection would invent steps in `F(T)`) or one of `"vinet"`/`"birch_murnaghan"`/`"murnaghan"`.
  Volumes with a mode below `min_frequency = -0.05` THz are dropped (`DynamicalInstabilityWarning`);
  beyond the sampled volumes the minimisation clamps (`EosExtrapolationWarning`) unless `extrapolate=True` with a closed-form eos.
  Volume selection is the pure helper `_select_stable_volumes`, testable without phonopy.

### `landau/interpolate/`

- `basic.py`: `Interpolator` (factory, `fit(x, y) → Interpolation`) and `Interpolation` (callable fitted curve with `deriv() → Interpolation`);
  type-only subclasses `TemperatureInterpolator` / `ConcentrationInterpolator`.
  `deriv()` is analytic for `PolyFit` (`PolynomialInterpolation`), `SGTE` (`SGTEInterpolation`) and `RedlichKister` (`RedlichKisterInterpolation`);
  everything else is closure-backed (`_CallableInterpolation`) and falls back to `NumericalDerivative`.
  Closure fits pickle with dill and cloudpickle, not plain `pickle`;
  phases pickle plainly because their cached fits are not part of their state.
  Also `SplineFit` (wraps `UnivariateSpline`, `smoothing=0` interpolates, `degree` clamped to `len(x)-1`), `StitchedFit` (sorts its input, `edge` clamped), `G_calphad`, `_scalarize`.
  `RedlichKister.fit` is one `numpy.linalg.lstsq` on the mixing basis (terminals only → the chord).
  A concentration sampled twice raises `ValueError`, in `RedlichKister.fit` and per isotherm in `CalphadSurface2DInterpolator.fit`.
  Fits do not depend on the units of `x` and `y` (`tests/unit/interpolate/test_units.py`, `benchmarks/fit_units.py`);
  a fitter that raises its input to powers or solves with an absolute tolerance standardises inside `fit`, through `_standardize` (sklearn's `StandardScaler`, returning the array with its shift and scale).
  `PolyFit` solves its ridge regression on standardised `x` and `y`, so `regularizer_strength` is relative;
  `PolynomialInterpolation` wraps a `numpy.polynomial.Polynomial` whose `domain`/`window` keep the coefficients in that coordinate, and gives `coefficients` (ascending),
  `poly` and `roots()` in `x`, expanded on demand — evaluate the interpolation, not the expansion, where `x` is far from zero.
  `SGTE.fit` is one `numpy.linalg.lstsq` on the columns of `G_calphad`, each scaled by `StandardScaler(with_mean=False)` — `T ln T` ties the model to `T = 0`, so `T` itself is not shifted — against standardised `y`;
  its parameters stay those of `G_calphad` in the given temperature unit.
  `SoftplusFit` standardises `x` and `y`, but its `f_scale` is a residual size in the units of `y`, so with a robust `loss` (the default) a rescaled `y` is a different fit.
  `"auto"` parameter counts (`PolyFit.nparam`, `SGTE.nparam`, `RedlichKister.nparam`, `CalphadSurface2DInterpolator.num_coeffs`/`coeff_poly_order`) go through one selection: leave-one-out errors of every candidate count (`_loo_errors`, closed form from one QR of a Chebyshev or Legendre basis on the sampled interval), then `_select_nparam` takes the smallest count within one standard error of the best;
  candidates stop at `_AUTO_MAX_NPARAM = 10` and below the number of distinct samples, and the fit is then the fixed-count one;
  `PolyFit(enforce_curvature=True)` fits concave via the `polyfit` package (the `constraints` extra), and without it warns and falls back to the unconstrained fit — a soft gate, not an `ImportAlarm`.
- 2-D: `SurfaceInterpolator.fit(T, c, H) → FittedSurface`, `FittedSurface.slice_at(T) → Interpolation`.
  `CalphadSurface2DInterpolator` (in `basic.py`) is poly-in-T Redlich–Kister in c and needs c=0 and c=1 terminal phases.
  Its terminal T-model is `terminal_interpolator=`, default `SGTE(4)`;
  the deprecated `terminal_sgte_order` (removal at 2.0) warns from `__post_init__` and maps to `SGTE(order)`.
  It fits one Redlich–Kister count at every temperature, capped once by the isotherm with the fewest samples between its terminals (under `num_coeffs="auto"` chosen from the isotherms' pooled leave-one-out errors).
  Pass `WhitneyTemperatureInterpolator()` when evaluating below the fitted T-window: SGTE's entropy is unbounded as `T → 0` and fabricates spurious low-T liquid fields.
- `softplus.py`: `SoftplusFit` (1-D) and `SoftplusSurface2DInterpolator`, fitting `H(T,c) = off(T) + Σ softplus(α_i(T))·softplus(b_i(T)·(cn + c_i(T)))` — non-negative amplitudes make every fixed-T slice convex (no spurious miscibility gaps);
  the slope `b_i` is a polynomial in 1/T because wells sharpen on cooling.
  The coupled fit is multimodal: two per-slice seeds (coldest and central T, knee placed at the curvature peak after removing a best-fit line) race through a short polish and only the faster-converging one is finished.
  Solver: `lm` on scipy ≥ 1.16, trust-region with `x_scale='jac'` otherwise (older `lm` disabled MINPACK's variable scaling);
  robust `loss` or `knee_bounds` force trust-region, `method='lm'` with either raises.
  `knee_bounds` requires `c_order=0`.
- `whitney.py`: `WhitneyTemperatureInterpolator` (exported, constant-entropy continuation outside the data, an upper bound on a concave `F(T)`), the internal `WhitneyRBFInterpolator`, and `WhitneySurface2DInterpolator` (proposed for deprecation, #531 — slow, scale-dependent in T, invents negative curvature in c).
- Every new 1-D interpolator gets a `CASES` entry in `tests/unit/interpolate/test_shape_contract.py` (the Whitney interpolators predate the file and have none);
  a new `TemperatureInterpolator` must also be covered in `tests/regression/test_issue_428.py` (scalar in → Python scalar out, array shape preserved);
  that file currently covers only `WhitneyTemperatureInterpolator` and no guard test enforces the coverage.

### `landau/calculate.py`

- `calc_phase_diagram(phases, Ts, mu, refine=True, keep_unstable=False)` builds the frame `(T, mu, phase, c, phi, stable, border, refined, locus, boundary_id, …)`.
  `refine` is `True` (defaults), `False`, or a `Sequence[Refiner]` (an empty list refines nothing).
  `locus` (`landau.features.Locus`: `interior`/`boundary`/`triple`/`congruent`) says what part of the diagram a row lies on;
  grid samples and the synthetic `±inf` frame-edge rows stay `interior`.
  With `keep_unstable=True` the frame also has `dphi = phi - min(phi)` over rows sharing `(T, mu)`.
  `f_excess` is `f` minus the chord between the stable pure-component free energies at the row's own `T`, evaluated `_TERMINAL_KT_FAR = 40` kT past the sampled μ window;
  the column is omitted when the phases don't reach both c=0 and c=1 (then `plot_excess_free_energy` raises).
- `refine_phase_diagram(df, phases, min_c=0, max_c=1, refiners=None)` runs the refiners;
  `_drop_terminal_triples` (defined in `refine.py`) drops a terminal transition that coincides with a triple point of the same phases (one invariant, not two).
- `guess_mu_range(phases, T, samples, tolerance=1e-2)`: scans `c(mu)` on `(-10, 10)` with `scipy.optimize.brute(..., finish=None)` and inverts it onto an even `c` grid.
  `finish=None` matters: the default `fmin` polish is unconstrained and walks far outside the bracket because `c(mu)` saturates only asymptotically.
- `get_transitions(df)` pairs border rows at one `(mu, T)` into two-phase tie-lines (`_tie_lines`);
  select invariants by `locus == "triple"`, not by phase-label shape.
- `cluster_T_c` / `cluster_T_c_mu` / `cluster`: single-linkage clustering;
  `distance_threshold` is required here.
  The user-facing `cluster_phase` / `get_polygons` default it to `0.2` (0.5 merged distinct same-phase fields, #456).
  `cluster_T_c` cuts the Delaunay edges shorter than the threshold and takes connected components (`_single_linkage_2d`), the same partition as scikit-learn's single linkage in O(n log n), with clusters numbered by first appearance;
  `cluster_T_c_mu` sees only border rows and still runs scikit-learn's `AgglomerativeClustering`.

### `landau/refine.py`

- `Refiner` ABC: `propose(df)` → candidates, `solve(cand, phases)` → `RefinedPoint` / `RefinedMiscibilityGap` (both `RefinedBase`: `phase_names`, `to_rows`, `emitted_concentrations`).
  `run()` drops `_dominated` and negative-T results and assigns `boundary_id` (one per coexistence line).
- `_dominated(pt, phases)` drops a point when an own phase is absent (`phi = +inf`), an outside phase undercuts `max(own_phi)`, or the own potentials spread more than `_COEXIST_TOL = 1e-5` eV.
  Applies to two-phase points too: `phi` is continuous across a first-order boundary (`c` jumps), and every two-phase refiner root-finds `phi_1 - phi_2 = 0`.
- Refiners:
  - `ScanRefiner(by=...)` — 1-D bisection;
    recurses into both sub-brackets when a third phase dominates the crossing, so a stable window narrower than the grid still yields its two transitions.
  - `DelaunayLineRefiner` (opt-in) and `DelaunayTripleRefiner` work on `_Simplex` numpy views from `_delaunay_simplices(df)`, which memoises the tessellation on the most recent frame (weakref identity, assumes the frame isn't mutated in place).
    A triple point is emitted only by its owning simplex (`_simplex_containment` over the candidate's siblings), so `solve` stays pure.
  - `ClausiusClapeyronRefiner` / `MiscibilityGapRefiner` share `_CCBase`, a predictor-corrector trace of a coexistence line in both T directions (keyword-only `dT_max=5.0, dT_min=1.0, dc_max=0.01, dc_min=0.0, max_steps=500`, `dc_max` is applied last and wins).
    The bootstrap bracket widens by the Clausius–Clapeyron seed slope (`_seed_slope`) for steep lines.
    The trace aborts the moment a point is `_dominated`;
    at that abort `_dominated_node` (overridden by `MiscibilityGapRefiner`) solves the monotectic/monotectoid/syntectic invariant, which names the gap phase twice and which `DelaunayTripleRefiner` (counting distinct phases per simplex) can never propose.
    `RefinedPoint.concentrations` keeps the two branches of one phase distinct.
    Per line,
    `_tag_features` tags closures: `ClausiusClapeyronRefiner(congruent_tol=0.1)` finds where `|c1 - c2| ≤ tol · max(gap)` (relative — closures have no absolute scale) and solves the congruent point exactly in `(T, mu)`;
    a closure that belongs to a pure component (`_terminal_closure`, decided by reach, not composition) is left to `TerminalRefiner`.
    `_terminal_closure` extrapolates the gap to the terminal only from a neighbour within `_closure_window` (`3 * dc_max`, the window `_closures` groups by), since a farther one can lie past another closure such as an azeotrope.
    `MiscibilityGapRefiner` bisects the consolute point to `closure_xtol=1e-3` K using `_gap_jump` and emits it as a congruent `RefinedMiscibilityGap`;
    its gap detection takes `c_jump_min=0.3`, `gap_close=1e-3` and `gap_share_min=0.1`;
    `_lines` splits one phase's separate domes.
  - `TerminalRefiner` — T-scan at c = 0 and c = 1 at effectively infinite μ (`_KT_FAR = 40` kT past the window, only phases within `_TERMINAL_C_TOL = 1e-6` of the terminal compete);
    emits `congruent` rows at `mu = ±inf` with `phi = NaN`.
- `default_refiners(df)`: 2-D grid → `DelaunayTripleRefiner`, `ClausiusClapeyronRefiner`, `MiscibilityGapRefiner`, `TerminalRefiner`;
  1-D scan → the matching `ScanRefiner`.

### `landau/plot/`

- `__init__.py`: `plot_phase_diagram` (c–T) and `plot_mu_phase_diagram` (μ–T) share `_plot_phase_diagram`;
  `plot_1d_mu_phase_diagram` / `plot_1d_T_phase_diagram` share `_plot_1d_phase_diagram(df, scan_col, ...)`;
  `plot_excess_free_energy` (needs a `keep_unstable=True` frame, one axes for a single T, a FacetGrid otherwise);
  `get_polygons`, `plot_polygons`, `get_phase_colors`, `cluster_phase`;
  `save_layered_svg`, re-exported from `svg.py`.
  μ–T x-limits come from the unrefined rows when the frame has any (`_set_axis_for`): where a coexistence line flattens onto a terminal transition,
  `dmu*/dT` diverges and one tracer step can land past the last sampled μ;
  the polygons keep such vertices, clipped by the axes.
- `labels.py`: every text-placement helper.
  Imports go one way — `labels` imports from `style` and `svg` but never from `plot/__init__.py`, and `svg` imports from neither.
  `_get_renderer` returns a renderer for measuring label text without rendering the figure (a draw would cost N² renders across N panels, #640): with no layout engine it applies aspect, axes locators and pending autoscaling itself (`_place_axes`, insets included);
  with a tight/constrained layout only a draw positions the axes, so it falls back to `fig.draw_without_rendering()`.
- `style.py`: `theme`, a `Theme` dataclass with `rc` (a validating `mpl.RcParams` subclass) and one dict per drawn element (`phase_boundary`, `metastable`, `tie_line`, `transition_guide`, `transition_tick`, `invariant_marker`, `reference_line`, `region_label`, `curve_label`, `value_label`, `label_outline`) carrying that element's appearance keys (colour, line style, weight, alpha, occasionally a size such as the labels' relative `fontsize`);
  line widths, marker sizes and font sizes otherwise come from `lines.linewidth`/`lines.markersize`/`font.size`, scaled for line-phase markers by the plain field `line_phase_marker_scale`.
  Values derived from fields and rcParams come from `Theme` methods (`stability_dashes`, `reference_line_kwargs`, `line_phase_markersize`);
  `docs/api/plot.md` tables every element field with its default;
  update the table when a field or default changes.
  `styled()` is a context manager and decorator applying `theme.rc`;
  `_plot_phase_diagram`, `_plot_1d_phase_diagram` and `plot_excess_free_energy` carry `@styled()`, so `theme.rc` wins over the caller's rcParams for its keys.
  Call sites read element styles at draw time and merge them last over appearance kwargs (`color`, `zorder`), never over placement kwargs.
  `theme.rc` carries only keys that differ from matplotlib's defaults, since a default-valued key would only override the caller.
  On style conflicts the excess-free-energy plot follows the 1d/2d look.
- `svg.py`: `save_layered_svg(fig, fname)` writes a figure as SVG with every artist in a `<g>` carrying an id, a `landau-{kind}` class and `data-*` attributes, grouped into layers;
  its module docstring is the specification of that layout.
  The plot functions say what each artist is with `tag(artists, layer, kind=, name=, **data)`, which only sets an attribute;
  an artist a plot function draws without a `tag` lands in the layer `other`, as everything of `plot_excess_free_energy` still does.
  The save gives every artist a placeholder gid, lets matplotlib write the file, regroups the XML (`_Layout`) and restores the figure (`_Session`).
  Layer groups follow paint order — a layer interrupted by another layer's artist is written as several groups — so the file shows what `savefig` shows;
  `_assert_painted_as_savefig` in `tests/unit/plot/test_svg.py` checks that.
  Two-phase regions and phase boundaries are invisible hit targets added only on save (`_add_coexistence`), from the drawn field polygons alone, never from the frame.
  In c-T the free space is cut at every temperature where a field's outline turns, and each piece is the region of the fields to its left and right (the same field twice for a miscibility gap, no region without a field on a side);
  pieces of one pair on top of each other are joined, except across the three-phase tie-line of an invariant;
  in mu-T an outline edge is the boundary with the nearest other field.
  Three private attributes couple the modules: `artist._landau_svg` (the tag),
  `text._landau_outline` (set by `labels._text_with_outline` when the outline can be written as an SVG stroke) and `ax._landau_phase_diagram` (the plotted variables, the field patches and the invariants' tie-lines as `(T, c_min, c_max)`, set by `_plot_phase_diagram`).
  Not handled: axes of a `SubFigure` and child axes are not broken up into layers of their own.
- 2d options: `legend`/`inline_legend` (inline labels at the polygon's pole of inaccessibility, with rotate/offset fallbacks),
  `triplepoints=None` (follows `transition_temperatures` unless set, `tielines=` is a deprecated alias),
  `transition_temperatures=False` (labels `triple`/`congruent` rows — reads the `locus` tags, so unrefined frames draw nothing),
  `color_by=<column>` with `cmap`/`norm`/`colorbar` (each polygon filled from its own phase's stable rows only, rasterized in vector output, with `inline_legend=False, legend=True` it raises).
- 1d: segments split at each `stable` flip (`_assign_segment_ids`), dashed branches bridged to the exact transition rows;
  `reference_phase=` subtracts a phase's `phi` and raises unless that phase is sampled at every grid point (needs `keep_unstable=True`).
- Colours are keyed by **sorted** phase name via `get_phase_colors` (cycles the palette past 10 phases), so a phase keeps its hue across plots;
  row order is not a usable key.
- Axis and colorbar text comes from the `_column_label(column, element)` table.

### Other modules

- `poly.py`: point cloud → polygon per phase region.
  `Concave`, `Segments`, and with the TSP extras `PythonTsp`/`SegmentPythonTsp`/`FastTsp`/`SegmentFastTsp`;
  `handle_poly_method` falls back `segment-fasttsp → segment-tsp → fasttsp → tsp → concave` by what's installed.
  The TSP classes are defined inside their `ImportAlarm` blocks, so with the extra missing the class does not exist at all — the usual import-works/instantiation-raises gate does not apply here.
  `make` returns a region's exact outline (a `LineString` for a line phase);
  `apply` widens only regions narrower than `min_c_width` everywhere (`_thicken`) and then subtracts neighbours' exact outlines (`_trim_overlaps`), so boundaries sit on the data and eutectic apexes stay sharp.
  `_trim_overlaps` keeps the largest non-empty polygon part of each difference — a subtraction along a shared edge can leave stray lines (a `GeometryCollection`) or split the region — and a difference with no polygon part leaves the region as it was.
  `_segment_tsp_polygon` rotates the tour off an intra-segment edge before walking it (else a valid tour yields a self-intersecting ring).
  fast-tsp ≥ 0.2 rejects distances above 65535, hence `_integer_distances`.
- `resample.py`: `resample_borders`, `RandomlyShiftedPhase` (bootstrap border resampling, draws from numpy's global RNG, #516);
  a per-replicate seeding fix (#626) was closed unmerged — read it before re-attempting.
- `features.py`: `Locus` `StrEnum`.
  Deliberately not re-exported from `landau`.
- `fleche.py`: fleche digest hooks, registered as the `fleche` entry point in `pyproject.toml`;
  landau never imports fleche.
  Hooks only cover types fleche would otherwise reject;
  hooking a type fleche already digests would make digests depend on entry-point load order.
  No dataclass is hooked: fleche's value stores file a destructured dataclass under its field-walk digest, so a hooked one would be stored under a key no lookup computes.
  `AsePhase` is digested by its fields, its `thermochem` by fleche-ase's `BaseThermoChem` hook;
  landau hooks no ASE type.
  `PhonopyQuasiHarmonicPhase` is digested by its fields, its phonopy `ThermalProperties` through `thermal_properties_digest` (registered only when phonopy imports): their `__dict__` less run results, temperatures, backend and `__init__`-derived attributes (`quasiharmonic._thermal_properties_state`), never the pickled bytes.
  The phase's `__eq__`/`hash` key (`_key`, a `cached_property`) is built from that same state.
  `_CallableInterpolation` is hooked and digests through its closure, which fleche keys on the code object plus the captured values (an indigestible capture raises `Indigestible`, no code-only fallback);
  so a key built on a bare fit moves with the Python version and with edits to the closure body.
  The `UnivariateSpline` and `WhitneyRBFInterpolator` hooks exist for what those closures capture.
  `Refiner`, `FittedSurface`, `NumericalDerivative` and `PolynomialInterpolation` (plain classes, not dataclasses) are hooked through the same `landau_digest`.
  `_hash` is a `cached_property`, not a dataclass field, so dataclass-walking digests don't fold in Python's per-process hash salt.

### `skills/landau-web/`

- An agent skill that puts landau into a web page: `landau_page.py` bundles Pyodide with landau and its dependencies and writes a page from a CSV of free energies.
  `page.py` is the Python that runs in the page;
  it uses only landau's public API and also runs in ordinary Python.

## Tests

- `tests/unit/` mirrors the package (`interpolate/`, `phases/`, `plot/` subdirectories);
  `tests/regression/` pins bugs by issue number;
  `tests/conftest.py` holds the shared fixtures (`two_phase_ideal`, `three_phase_regular_solution`, `eutectic_phases`, `eutectic_diagram`).
- `tests/unit/phases/test_broadcast_contract.py` pins the broadcast contract of every `Phase` (`semigrand_potential`, `concentration`, `free_energy`, `line_free_energy`);
  a new phase gets a `CASES` entry there, and per-class tests check values, not shapes.
- `tests/integration/test_border_coverage.py` is the smoke test for "a polygon amputated a phase region" (the exact-outline poly methods × c-T/μ-T;
  `concave` is excluded because its hull may legitimately cut corners, and `segments` on μ-T is an xfail).
- `tests/integration/testplots.py` is **not** a pytest test: it renders PNGs for visual review.
  The `testplot` PR label or an `@testplot ...` comment renders them in CI (`.github/scripts/testplot_args.py` maps free text to flags with Haiku) and posts them on the PR.
  Inline-attach a render when a PR changes plotting.
- `.github/workflows/claude-code-review.yml` reviews every PR from this repository (not forks, not bots) once with Claude — when it is opened or leaves draft — and posts findings as inline comments;
  there is no `@claude` responder, only the separate `@testplot` workflow above.
- `.hypothesis/` is local state;
  never commit it.

## Docs

Sphinx in `docs/` (myst-nb, furo), built by ReadTheDocs on Python 3.12;
notebooks under `notebooks/` are included and must carry executed outputs.
`docs/interactive.md` frames `docs/_interactive/` (`index.html`, `page.py`), which computes the Mg–Ca diagram in the reader's browser with Pyodide from jsDelivr;
the `build-finished` hook in `docs/conf.py` copies it to `interactive-app/` and adds a landau wheel of the checkout and the CSV thinned from the MgCa notebook's data.
`tests/unit/test_docs_interactive.py` runs `page.py` in ordinary Python;
nothing tests the browser side.
`docs/index.md` and `README.md` carry the same sections and text (example cards, installation, quickstart, pointers, citation), the README with absolute URLs so it renders on PyPI;
change both together.
Their figures in `docs/images/` are rendered by `scripts/readme_images.py`, each card from the system of the notebook it links to.
The cards on the landing page are a `sphinx-design` grid.
The logo and favicon (`docs/_static/logo-light.svg`, `logo-dark.svg`, `favicon.svg` — furo's logos, the favicon, and the README's `<picture>` heading) are written by the last cell of `notebooks/Logo.ipynb`, which computes the mark as a landau phase diagram;
re-run that notebook to change them, never edit the SVGs by hand.

## Open design directions

Fetch the issue before re-litigating;
check open PRs before starting anything adjacent.

- #116 — umbrella for small refactors and direct tests of private helpers;
  check its open sub-issues before filing new ones.
- #137 — split `phases/__init__.py` (line vs solution vs interpolating phases).
- #332, #138 — let a phase take its free energy as a callable instead of a sample-and-refit round-trip;
  TDB import builds on it.
- #34, #60 — 2.0 plotting/calculate API rearrangement (axes as arguments, general 1d cuts).
- #39 — entropy/enthalpy methods on phases;
  blocks the CALPHAD-side ideas in #337/#339 (lever-rule plots, equal-entropy criterion).
- #344 — Au–Cu CEF as one partitioning phase;
  blocked on `MiscibilityGapRefiner` scan cost.
- #427 — SGTE is wrong for QHA/phonon `F(T)` (`S` diverges as `T → 0`);
  use `PolyFit(8)` or `PhonopyQuasiHarmonicPhase`.
- #534 — anchor classical `F(T)` at the relaxed 0 K energy;
  maintainer prefers it as `SGTE` behaviour when a `T = 0` sample is present, not a new class.
- #443 — nuclear quantum correction for classical-MD solids via the QHA (idea only).
- #531 — deprecate `WhitneySurface2DInterpolator`.
- #587 — optional bounded constant-Cp continuation below the data for `WhitneyTemperatureInterpolator`;
  the constant-S continuation of a supercooled terminal liquid sits tens of meV/atom too high and can bend a liquidus near a eutectic;
  above the data constant S stays the default (#339 covers high-T extrapolation).
- #463 — transition-temperature labels can drift too far from their invariant to attribute.
- #595 — `get_polygons` cuts short the tail of a field that narrows towards zero width (how much depends on the poly method), so the layered SVG misses the two-phase regions beside the tail.
- #629 — the Delaunay refiners build one `_Simplex` and filter it in Python for every simplex of the tessellation;
  the issue proposes tessellating into arrays once, masking in numpy, and building `_Simplex` only for the simplices a refiner uses, with bit-identical output;
  the remaining tracer cost — scalar `FastInterpolatingPhase` solves from the root finders — is out of its scope.
- #559 (open PR) — rewrite the tracers and `TerminalRefiner` against `Axes` (`x`/`y` internals, `dT_max`/`dT_min` → `dx_max`/`dx_min` behind deprecation shims);
  rebase anything touching tracer internals on it.
- #600 (open PR, parked prototype) — bound Clausius–Clapeyron traces to the sampled μ window;
  parked because tests pin that a trace crosses unsampled μ (a c–T diagram from a narrow μ grid needs it), so the μ-axis clamp in `plot` stands in;
  μ–T polygons have no border points on the μ edges (the synthetic `mu = ±inf` rows are dropped as non-finite), so a trace ending short of the window leaves a sliver at that edge.
- #81 (analytic SRO models), #33 (fast Legendre transforms), #59 (autodiff `concentration`), #62 (`src/` layout).
- Smaller open PRs:
  #622 (pin `len(coefficients) == nparam` for `PolyFit`);
  #625 (extract the point-cleaning prologue of `AbstractPolyMethod.make`);
  #627 (move the excess-free-energy label anchors into `labels.py`);
  #634 (validate sublattices in `PointDefectedPhase` at construction — repeated `sublattice` indices, `sublattice_fraction` summing above 1);
  #646 (for #563 — bracket every grid minimum of `FastInterpolatingPhase`, polish each, and compare the polished minima);
  #649 (cast `_integer_distances` to `np.int64` — numpy's default int has 32 bits on Pyodide, where the unbounded python-tsp matrix overflows);
  #650 (adds `skills/landau-web/`, an agent skill for a Pyodide page that computes and plots a phase diagram in the browser; no library changes).

## Non-goals and settled decisions

- Dropping pandas 2.
- Underscored module names.
- Boundary-Voronoi polygons were rejected in favour of trimming against neighbours' outlines.
- Triangulating a rectangular (μ, T) grid from its indices instead of qhull (#630, follow-up to #629) was declined: it ties the refiners to the initial sampling being a full grid, and that sampling is likely to change.
