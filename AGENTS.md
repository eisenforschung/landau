# AGENTS.md

Reference for AI coding agents working on landau (Claude loads it through `CLAUDE.md`).
It holds rules, contracts and a map;
details live in docstrings, history in git and on the issue tracker.

When editing this file, write one sentence per line, and one `;`-clause per line.
`python .github/scripts/reflow_agent_docs.py` applies the rule, and `--check` reports violations.
Add a line only if reading the code would not tell you the same.

**landau** calculates thermodynamic equilibria and plots phase diagrams in the (semi-)grand ensemble, mostly for binary alloys.

## Working style

Distilled from maintainer feedback.

- Tone in PRs, commits and comments: terse and imperative, plain technical reports.
  No apologies, filler, bold headline numbers, "Conclusion" sections, action links or marketing claims.
  Do not invoke the maintainer's name or authority.
- Keep the PR description in sync with the diff.
- Use closing keywords ("closes #N") only when closure is intended.
- Comments and docstrings reflect the current code;
  rejected alternatives and "old vs new" belong in the PR description.
- Back claims with a commit hash, file path, test count or command output.
  A number in a PR body comes with its script, committed under `benchmarks/` in the same PR.
- For physics and numerics, say nothing rather than something unverified.
- Minimal change: "rather merge less features now and extend later than break API".
- Check the codebase and dependencies (numpy, scipy, shapely, matplotlib.testing, pyiron_snippets) before writing a helper.
- One purpose per PR;
  park speculative work.
- Tests assert tight conditions a degenerate solution would fail;
  use Hypothesis for round-trip recovery, and one shared `atol`.
- When diagnosing numerics, plot the landscape, attach it to the PR comment, and add a walkthrough to a notebook.
- Merge commits are disabled on GitHub: rebase and force-push your own branches.
- Conventional Commits drive `release-please`.
- Do not commit `.hypothesis/`, `_version.py` or stray scripts.
- Commit notebooks with executed outputs.

## Hard constraints

- Pandas 2 and 3 are both supported: every `groupby().apply()` passes `include_groups=False`, and single-group cases go through `calculate._apply_series`.
- Keep `shapely>=2.1` (`make_valid(method="structure")`).
- `test-minimum-deps.yml` tests every direct dependency at its floor;
  raising a requirement means raising the floor in `pyproject.toml`.
- Module names have no underscores.
- Optional dependencies gate behind `pyiron_snippets.import_alarm.ImportAlarm` (import works, instantiation raises);
  tests skip on it.
  The TSP classes in `poly.py` are the exception: they do not exist without the extra.
- Deprecate functions and kwargs with `pyiron_snippets` `@deprecate(..., version="2.0")`;
  classes warn from `__post_init__`.

## Commands

```bash
pip install -e .[test,constraints,fast-tsp,python-tsp]   # CI extras; also: ase, phonopy, docs, test-fleche
pytest                                                   # full suite
pytest -m fleche                                         # needs .[test-fleche]; own CI job
ruff check .                                             # line length 120
sphinx-build -b html docs docs/_build/html               # needs .[docs]
python tests/integration/testplots.py --only 2d_basics   # PNGs → tests/integration/_plots/
```

Python `>=3.11,<3.15`.

## Contracts

- `phi(T, dmu)` is the central quantity;
  equilibrium is the `argmin` over phases, and `c = -∂phi/∂dmu`.
- `Phase` and `Interpolator` subclasses are frozen dataclasses;
  `Refiner` subclasses are plain classes;
  `AbstractPolyMethod` is a non-frozen dataclass.
- Phases are scalar-in/scalar-out and shape-preserving (`_scalarize`).
  A new phase gets a `CASES` entry in `tests/unit/phases/test_broadcast_contract.py`, a new 1-D interpolator one in `tests/unit/interpolate/test_shape_contract.py`, and a new `TemperatureInterpolator` also coverage in `tests/regression/test_issue_428.py`.
- Phases derive state outside their fields only in a `cached_property`: pickle and fleche rebuild them without calling `__post_init__`.
- Fits do not depend on the units of `x` and `y` (`_standardize`).
- Every two-phase refiner solves `phi_1 = phi_2`;
  `_dominated` drops points that are not stable.
- `Locus` (`features.py`) says what part of the diagram a row lies on;
  select invariants by `locus`, not by phase labels.
- Colours are keyed by sorted phase name (`get_phase_colors`).
- Plot appearance comes from `plot/style.py`'s `theme`;
  update the table in `docs/api/plot.md` with it.
- `plot/labels.py` imports from `style` and `svg`, never from `plot/__init__.py`;
  `plot/svg.py` imports from neither, and its docstring specifies the SVG layout.
- landau never imports fleche;
  `fleche.py` hooks only types fleche would otherwise reject, and no dataclass.

## Map

- `landau/phases/`: `Phase`, line, solution and surface phases (`__init__.py`), `pointdefects.py`, `asewrapper.py`, `quasiharmonic.py`.
  `FastInterpolatingPhase` and `Surface2DInterpolatingPhase` are the two solution phases, `SlowInterpolatingPhase` the former's test oracle;
  `RegularSolution` and `InterpolatingPhase` are deprecated.
- `landau/interpolate/`: 1-D and surface interpolators (`basic.py`, `softplus.py`, `whitney.py`).
- `landau/calculate.py`: `calc_phase_diagram`, `guess_mu_range`, `get_transitions`, clustering.
- `landau/refine.py`: refiners and `default_refiners`.
- `landau/plot/`: plotters, `labels.py`, `style.py`, `svg.py`.
- `landau/poly.py` (point cloud → polygon), `resample.py`, `features.py`, `fleche.py`.
- `skills/landau/`: agent skill for using landau;
  `skills/landau-web/`: the same in a web page, on public API only.

## Tests, CI and docs

- `tests/unit/` mirrors the package, `tests/regression/` pins bugs by issue number, shared fixtures are in `tests/conftest.py`.
- `tests/integration/testplots.py` renders PNGs for review (PR label `testplot` or an `@testplot` comment);
  attach a render when a PR changes plotting.
- `claude-code-review.yml` reviews each PR from this repository once.
- Sphinx in `docs/` includes the notebooks under `notebooks/`.
- `docs/index.md` and `README.md` carry the same text;
  change both.
  `scripts/readme_images.py` renders their figures.
- The logo and favicon come from the last cell of `notebooks/Logo.ipynb`;
  never edit the SVGs by hand.

## Open design directions

Read the issue and check open PRs before starting anything adjacent.

- #116 small refactors, #137 split `phases/__init__.py`.
- #332, #138 callable free energies and TDB import.
- #34, #60 2.0 plotting and calculate API.
- #39 entropy and enthalpy methods on phases.
- #427 SGTE is wrong for QHA/phonon `F(T)`, #534 anchor classical `F(T)` at 0 K, #587 constant-Cp continuation in Whitney.
- #531 deprecate `WhitneySurface2DInterpolator`.
- #629 performance of the Delaunay refiners.
- #559 (open PR) rewrites the tracers against `Axes`;
  rebase tracer work on it.
- #600 (parked PR): tests require traces to cross unsampled μ.

## Settled

- Keep pandas 2.
- No underscored module names.
- Polygons are trimmed against neighbours' outlines, not built from a boundary Voronoi.
- No index-based triangulation of the (μ, T) grid (#630).
