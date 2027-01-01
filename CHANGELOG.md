# Changelog

Notable changes to **landau.py**, newest first. Per-PR detail lives in the
[GitHub releases](https://github.com/eisenforschung/landau/releases).

## [1.21.0](https://github.com/eisenforschung/landau/compare/1.20.1...1.21.0) (2027-01-01)


### Features

* support Python 3.14 ([#648](https://github.com/eisenforschung/landau/issues/648)) ([32c6410](https://github.com/eisenforschung/landau/commit/32c6410ce463ff7369b509ac18ae21e0e0b3495d))


### Bug Fixes

* **interpolate:** differentiate a Redlich-Kister curve without interaction parameters ([#653](https://github.com/eisenforschung/landau/issues/653)) ([bff576e](https://github.com/eisenforschung/landau/commit/bff576e78ebf13cb6874d75d2e10b0655f6cccd6))
* **interpolate:** reject duplicate concentrations in Redlich-Kister fits ([#621](https://github.com/eisenforschung/landau/issues/621)) ([7f97210](https://github.com/eisenforschung/landau/commit/7f97210159a9662304c14a754d31d08e8f2c1177))
* **phases:** compare the branches of a miscibility gap at their minima ([#646](https://github.com/eisenforschung/landau/issues/646)) ([f3f1e5c](https://github.com/eisenforschung/landau/commit/f3f1e5cfda2098aa54791842f9c1a2c15b765d52))
* **plot:** fix mathtext labels in layered SVG and the interactive example's readout ([#657](https://github.com/eisenforschung/landau/issues/657)) ([3c02405](https://github.com/eisenforschung/landau/commit/3c02405c501b6778b52cc0c2e5236c412d0edb11))
* **pointdefects:** validate sublattices in PointDefectedPhase ([#634](https://github.com/eisenforschung/landau/issues/634)) ([95ec32d](https://github.com/eisenforschung/landau/commit/95ec32d652565d961e0504e1f5f9009a24f4df85))
* **poly:** keep TSP distances in 64 bits on every platform ([#649](https://github.com/eisenforschung/landau/issues/649)) ([adf8c4d](https://github.com/eisenforschung/landau/commit/adf8c4d6845ac8e9dad4cd154bd6c4f706937120))


### Performance Improvements

* **calculate:** cluster_T_c from Delaunay edges and connected components ([#636](https://github.com/eisenforschung/landau/issues/636)) ([1f38143](https://github.com/eisenforschung/landau/commit/1f38143c2540bd7141dd59a7e406fd87b731a469))
* **plot:** measure label text without rendering the figure ([#641](https://github.com/eisenforschung/landau/issues/641)) ([ae6376e](https://github.com/eisenforschung/landau/commit/ae6376e25ff4d041f386aab712cd57216ef63112))

## [1.20.1](https://github.com/eisenforschung/landau/compare/1.20.0...1.20.1) (2026-12-01)


### Bug Fixes

* **interpolate:** fit one Redlich-Kister count at every temperature of the Calphad surface ([#615](https://github.com/eisenforschung/landau/issues/615)) ([b50cd19](https://github.com/eisenforschung/landau/commit/b50cd191a149fcddad3d1039450a3ea8d17508a2))
* **interpolate:** make fits independent of the units of x and y ([#614](https://github.com/eisenforschung/landau/issues/614)) ([3a9d2ea](https://github.com/eisenforschung/landau/commit/3a9d2ea6a1e00ecd673063e009de614968bfd920))
* **refine:** extrapolate a terminal closure only from a nearby point ([#618](https://github.com/eisenforschung/landau/issues/618)) ([d51dd14](https://github.com/eisenforschung/landau/commit/d51dd1449180bc66d91902b06ffade33b2dfa5a3))

## [1.20.0](https://github.com/eisenforschung/landau/compare/1.19.1...1.20.0) (2026-12-01)


### Features

* **interpolate:** "auto" parameter counts by leave-one-out selection ([#613](https://github.com/eisenforschung/landau/issues/613)) ([be67116](https://github.com/eisenforschung/landau/commit/be6711617486f2ea39ca15f52f8a8ad102ca28aa))


### Bug Fixes

* **plot:** take the mu axis limits from the sampled grid ([#599](https://github.com/eisenforschung/landau/issues/599)) ([adc73fd](https://github.com/eisenforschung/landau/commit/adc73fd77f169fb34d3c497a3e34b29d4d64a782))
* **poly:** keep the polygon when trimming leaves a geometry collection ([#598](https://github.com/eisenforschung/landau/issues/598)) ([a303564](https://github.com/eisenforschung/landau/commit/a30356437096045f7396dd10a522eba1197e9935))

## [1.19.1](https://github.com/eisenforschung/landau/compare/1.19.0...1.19.1) (2026-11-19)


### Bug Fixes

* make phases survive pickle and fleche, and let fleche digest fitted interpolations ([#589](https://github.com/eisenforschung/landau/issues/589)) ([050efaa](https://github.com/eisenforschung/landau/commit/050efaa435381b84260c7c0d3f26c6db75d9b8f1))


### Performance Improvements

* **calculate:** vectorise the tie-line pairing in get_transitions ([#592](https://github.com/eisenforschung/landau/issues/592)) ([ed2f1e7](https://github.com/eisenforschung/landau/commit/ed2f1e72c8a4d29cc96b0f5196a1c1f95a80f1d4))

## [1.19.0](https://github.com/eisenforschung/landau/compare/1.18.1...1.19.0) (2026-11-12)


### Features

* **phases:** add IdealSolution.free_energy ([#578](https://github.com/eisenforschung/landau/issues/578)) ([626b23e](https://github.com/eisenforschung/landau/commit/626b23e8a6cf9bedd4664ada0a29770d60499cd6))
* **plot:** one theme for the look of every plot ([#581](https://github.com/eisenforschung/landau/issues/581)) ([46d65a4](https://github.com/eisenforschung/landau/commit/46d65a4cbedd180b5a31a1175b0a7fcf895b08fb))


### Bug Fixes

* **phases:** broadcast free_energy(T, c) and return scalars for scalar input ([ff05c5e](https://github.com/eisenforschung/landau/commit/ff05c5e87e69dbbf1b6701a899d7eb540512a828))
* **phases:** keep size-1 axes in SlowInterpolatingPhase output ([ee6edfb](https://github.com/eisenforschung/landau/commit/ee6edfb83d5ba4e8f46e518b7203be59dc1f99ac))

## [1.18.1](https://github.com/eisenforschung/landau/compare/1.18.0...1.18.1) (2026-11-08)


### Bug Fixes

* **plot:** label 1d phase diagrams with symbols and units ([#567](https://github.com/eisenforschung/landau/issues/567)) ([6861ebc](https://github.com/eisenforschung/landau/commit/6861ebcfd446019a5d19505294304dfc9532a780))
* **plot:** label every plotted quantity with its unit ([#565](https://github.com/eisenforschung/landau/issues/565)) ([e078634](https://github.com/eisenforschung/landau/commit/e07863496097412704b1a938d0a8c3bdf4496f8a))
* **poly:** thicken only regions narrower than min_c_width ([#573](https://github.com/eisenforschung/landau/issues/573)) ([2843b7e](https://github.com/eisenforschung/landau/commit/2843b7ec795ca1dfb201c9e5a870bf8503b6bc07))

## [1.18.0](https://github.com/eisenforschung/landau/compare/1.17.0...1.18.0) (2026-11-04)


### Features

* **phases:** add CappedPointDefectSublattice ([#560](https://github.com/eisenforschung/landau/issues/560)) ([30e6e7f](https://github.com/eisenforschung/landau/commit/30e6e7f1496776c14e93bdc717541ee7d6a402d9))
* **phases:** add PointDefectedPhase.site_fractions ([#561](https://github.com/eisenforschung/landau/issues/561)) ([a8cc407](https://github.com/eisenforschung/landau/commit/a8cc4074ffed13eb68a126a8d56ad7d38a6df0fa))
* **plot:** element name on 1d mu and excess free energy plots ([#554](https://github.com/eisenforschung/landau/issues/554)) ([e28e93a](https://github.com/eisenforschung/landau/commit/e28e93a38102ebe845cc3492937f0b95873ec385))
* **plot:** toggle for vertical top phase labels on 1d plots ([#555](https://github.com/eisenforschung/landau/issues/555)) ([d19eced](https://github.com/eisenforschung/landau/commit/d19eced4d1d6b3ebebc57105c9ff7a17bae403e2))
* **refine:** solve congruent points exactly, pure-component transitions at mu = -+inf ([#471](https://github.com/eisenforschung/landau/issues/471)) ([0cd9124](https://github.com/eisenforschung/landau/commit/0cd91248b3356acccb25ab8f12f1c93fabf5b53b))
* **refine:** tag monotectic-type invariants where a miscibility gap meets another phase ([#467](https://github.com/eisenforschung/landau/issues/467)) ([33fd1e9](https://github.com/eisenforschung/landau/commit/33fd1e97f3589a583f2633596e35987f6ef5281d))
* **refine:** tag the closure of a miscibility gap as its congruent point ([#478](https://github.com/eisenforschung/landau/issues/478)) ([333d851](https://github.com/eisenforschung/landau/commit/333d85102b375d6503961e5f5117b022249ba760))


### Bug Fixes

* **calculate:** reference f_excess against the pure components ([92ac07c](https://github.com/eisenforschung/landau/commit/92ac07cdea441467d5e8ca6e6603ffc495fa3504)), closes [#499](https://github.com/eisenforschung/landau/issues/499)
* **deps:** require pyiron_snippets&gt;=1.0.1 ([#556](https://github.com/eisenforschung/landau/issues/556)) ([e71cdbc](https://github.com/eisenforschung/landau/commit/e71cdbc86f14469d52a5b2660608768d4270e1bb))
* **plot:** key phase colours by sorted name in every plotter ([#557](https://github.com/eisenforschung/landau/issues/557)) ([91cffb4](https://github.com/eisenforschung/landau/commit/91cffb4fc0a19697c759ab7fcf70699dac63378b))
* **plot:** rasterise color_by fields in vector output ([#549](https://github.com/eisenforschung/landau/issues/549)) ([620a9b4](https://github.com/eisenforschung/landau/commit/620a9b4d8245cb55703d68f05b589ef5ed6d4746))
* **refine:** drop refined two-phase points whose phases don't share a potential ([#545](https://github.com/eisenforschung/landau/issues/545)) ([65caef9](https://github.com/eisenforschung/landau/commit/65caef9d068d06c1e24daea4ce239540c5124fef))


### Performance Improvements

* **calculate:** evaluate only the stable end member for the f_excess reference ([c7807a8](https://github.com/eisenforschung/landau/commit/c7807a83eb05d2a82492ffb4a906208f0ffa2634))

## [1.17.0](https://github.com/eisenforschung/landau/compare/1.16.0...1.17.0) (2026-10-31)


### Features

* **plot:** colour 2d phase fields by a scalar column ([#532](https://github.com/eisenforschung/landau/issues/532)) ([2cfb5fc](https://github.com/eisenforschung/landau/commit/2cfb5fc1c35bfc4234a80ef2d4c616d553cbbb89))
* **poly:** expose stop_when_converged on FastTsp and SegmentFastTsp ([5a9abed](https://github.com/eisenforschung/landau/commit/5a9abed7b8ce44eb98e0299e1dbb86d80f85d255))


### Bug Fixes

* **poly:** scale TSP distance matrices to the solver's entry limit ([4548001](https://github.com/eisenforschung/landau/commit/4548001008c78dba9091c594a020b858c3a9a175))

## [1.16.0](https://github.com/eisenforschung/landau/compare/1.15.0...1.16.0) (2026-10-08)


### Features

* **interpolate:** add knee_bounds to SoftplusSurface2DInterpolator ([#521](https://github.com/eisenforschung/landau/issues/521)) ([3bb2273](https://github.com/eisenforschung/landau/commit/3bb227319998eec5737201ea21434497369ba335))


### Bug Fixes

* **interpolate:** sort StitchedFit input before slicing its edge windows ([#507](https://github.com/eisenforschung/landau/issues/507)) ([e96d4b0](https://github.com/eisenforschung/landau/commit/e96d4b09e1a1c9d8688a0689ee562edc774d4c0c))

## [1.15.0](https://github.com/eisenforschung/landau/compare/1.14.1...1.15.0) (2026-09-30)


### Features

* **calculate:** add dphi column to calc_phase_diagram frames ([#496](https://github.com/eisenforschung/landau/issues/496)) ([d595e7f](https://github.com/eisenforschung/landau/commit/d595e7f059c0c06026ba95f47c58a356a61857c5))
* **phases:** deprecate RegularSolution and InterpolatingPhase ([#503](https://github.com/eisenforschung/landau/issues/503)) ([d8a3eb4](https://github.com/eisenforschung/landau/commit/d8a3eb439535e90f477b4d5e5a7736f1ed00eabf))


### Bug Fixes

* **deps:** cap phonors below 0.5 in the phonopy and test extras ([#501](https://github.com/eisenforschung/landau/issues/501)) ([7920791](https://github.com/eisenforschung/landau/commit/7920791f53abf4d7685082a801e747156f2e99b6))
* **interpolate:** solve the Redlich-Kister fit by linear least squares ([#497](https://github.com/eisenforschung/landau/issues/497)) ([e6b7ea4](https://github.com/eisenforschung/landau/commit/e6b7ea4beceb1f3bbc6cf2da5c5c307e7dfb582e))
* **phases:** hold point-defect c inside [0, 1]; direct tests for the saturation clamp ([#490](https://github.com/eisenforschung/landau/issues/490)) ([ad4532c](https://github.com/eisenforschung/landau/commit/ad4532c6106bccccee8a9cb275d08f05724922c8))
* **refine:** size the Clausius-Clapeyron bootstrap bracket by the seed slope ([#466](https://github.com/eisenforschung/landau/issues/466)) ([3a92d0a](https://github.com/eisenforschung/landau/commit/3a92d0a11837c3cfb5dee3f77afedd1c8e9950f6))

## [1.14.1](https://github.com/eisenforschung/landau/compare/1.14.0...1.14.1) (2026-09-15)


### Bug Fixes

* **plot:** cycle pastel palette in get_phase_colors past 10 phases ([#475](https://github.com/eisenforschung/landau/issues/475)) ([f35feb9](https://github.com/eisenforschung/landau/commit/f35feb9240553e9b5fd148d765988012c0866ea9))
* **plot:** lower cluster_phase default distance_threshold to stop bridging disjoint stable fields ([#461](https://github.com/eisenforschung/landau/issues/461)) ([ec67b54](https://github.com/eisenforschung/landau/commit/ec67b54ba59d0fff2186a472ba2b71c18c0971ff))

## [1.14.0](https://github.com/eisenforschung/landau/compare/1.13.0...1.14.0) (2026-09-07)


### Features

* **plot:** annotate triple and congruent transition temperatures on 2d diagrams ([#452](https://github.com/eisenforschung/landau/issues/452)) ([b995cb4](https://github.com/eisenforschung/landau/commit/b995cb4f26c7ccd8b1a111d351b603d7a233b2fa))

## [1.13.0](https://github.com/eisenforschung/landau/compare/1.12.0...1.13.0) (2026-09-03)


### Features

* **fleche:** digest the objects fleche refuses (spline, quasi-harmonic phase, Whitney RBF) ([#450](https://github.com/eisenforschung/landau/issues/450)) ([3f0071a](https://github.com/eisenforschung/landau/commit/3f0071af3c2a719fbf82ca8da2fac92bb25a8183))


### Bug Fixes

* **deps:** require fleche&gt;=0.22.1 for the digest hook tests ([#448](https://github.com/eisenforschung/landau/issues/448)) ([04615a6](https://github.com/eisenforschung/landau/commit/04615a6a8e01a043196488cd25df24b8ee609faa))
* **refine:** _dominated drops non-coexisting refined transitions robustly ([#345](https://github.com/eisenforschung/landau/issues/345)) ([79251ea](https://github.com/eisenforschung/landau/commit/79251ea2a78d25bf83471d7a8a1004ec32f4dde4))

## [1.12.0](https://github.com/eisenforschung/landau/compare/1.11.1...1.12.0) (2026-09-02)


### Features

* **phases:** quasi-harmonic line phase evaluated from phonon spectra ([#440](https://github.com/eisenforschung/landau/issues/440)) ([c2bafa5](https://github.com/eisenforschung/landau/commit/c2bafa580fd6e6bbb87c37851d8abb5b2e9a7b6e))
* register fleche digest hooks for landau types ([#441](https://github.com/eisenforschung/landau/issues/441)) ([74cb3ed](https://github.com/eisenforschung/landau/commit/74cb3ed5b889e1e65585554d0a896d16395abcf8))

## [1.11.1](https://github.com/eisenforschung/landau/compare/1.11.0...1.11.1) (2026-08-30)


### Bug Fixes

* **plot:** deprecate the dead show= kwarg on the 1d plotters ([#418](https://github.com/eisenforschung/landau/issues/418)) ([c7ce189](https://github.com/eisenforschung/landau/commit/c7ce189229619d198fcbbf4f7e85cfff610b1ee8))
* **plot:** set 1d axis labels on frames without a border column ([#416](https://github.com/eisenforschung/landau/issues/416)) ([b14855d](https://github.com/eisenforschung/landau/commit/b14855dd8b779992f78a59ae38214d2cc7459bb2))
* **refine:** fix test_simplex_brackets_* to build a _Simplex, not a DataFrame ([#379](https://github.com/eisenforschung/landau/issues/379)) ([33ba359](https://github.com/eisenforschung/landau/commit/33ba359a50a4bd0f29aff6026b09c9868c3b3c54))


### Performance Improvements

* **refine:** abort CC trace when the pair goes metastable ([#340](https://github.com/eisenforschung/landau/issues/340)) ([49879d1](https://github.com/eisenforschung/landau/commit/49879d1c6a6b0288a75753f2fa7fceafbf1474d5))
* **refine:** numpy-backed _Simplex instead of per-simplex df.iloc ([#335](https://github.com/eisenforschung/landau/issues/335)) ([049f069](https://github.com/eisenforschung/landau/commit/049f06935f1a584b1d063795c830fcd86bb5f295))
* **refine:** share one Delaunay tessellation across refiners ([#341](https://github.com/eisenforschung/landau/issues/341)) ([26a295b](https://github.com/eisenforschung/landau/commit/26a295bb664d9c156669fa06f7979aa786a6fc0c))

## [1.11.0](https://github.com/eisenforschung/landau/compare/1.10.0...1.11.0) (2026-07-06)


### Features

* **calculate:** accept explicit refiner list in calc_phase_diagram ([#311](https://github.com/eisenforschung/landau/issues/311)) ([a8d3ad7](https://github.com/eisenforschung/landau/commit/a8d3ad70049fb430f9a9c6696d014fd4c294560e))
* **phases:** add Surface2DInterpolatingPhase with CalphadSurface2DInterpolator, SoftplusSurface2DInterpolator and WhitneySurface2DInterpolator ([#321](https://github.com/eisenforschung/landau/issues/321)) ([a0810f9](https://github.com/eisenforschung/landau/commit/a0810f96e4d6fadf79cb90b0e234ccc0fe814a9c))
* **refine:** add dc_max concentration-drift floor to CC tracers ([#308](https://github.com/eisenforschung/landau/issues/308)) ([134843c](https://github.com/eisenforschung/landau/commit/134843c4dbaa82ee0c5c75ffb44ab6a6e3e1e7ff))
* **refine:** add dc_min concentration-drift floor; kwarg-only CC ctors ([#312](https://github.com/eisenforschung/landau/issues/312)) ([54e8c5b](https://github.com/eisenforschung/landau/commit/54e8c5b3a4b6aef47184f1cab3d5e4714ddc92da))


### Bug Fixes

* **phases:** anchor check_concentration_interpolation plot_excess to line phases' own concentrations ([#322](https://github.com/eisenforschung/landau/issues/322)) ([aba45cc](https://github.com/eisenforschung/landau/commit/aba45ccf8b86f85ae652de6237d45b5aaaf6ec1b))

## [1.10.0](https://github.com/eisenforschung/landau/compare/1.9.0...1.10.0) (2026-06-23)


### Features

* FastInterpolatingPhase, a vectorized exact replacement for SlowInterpolatingPhase ([#281](https://github.com/eisenforschung/landau/issues/281)) ([2990231](https://github.com/eisenforschung/landau/commit/29902310e3fdde09dbcfb887b7241e412b4dd38c))
* **interpolate:** add SplineFit concentration interpolator ([#274](https://github.com/eisenforschung/landau/issues/274)) ([edb5f35](https://github.com/eisenforschung/landau/commit/edb5f355761b296be578df70599a1085aa7c534c))


### Bug Fixes

* **calculate:** bound guess_mu_range brute scan to its search bracket ([#275](https://github.com/eisenforschung/landau/issues/275)) ([f0aac34](https://github.com/eisenforschung/landau/commit/f0aac34c93a4b8314d4cdb8168a724f9c4f488bf))

## 1.8.11 — 2026-06-11
- `ScanRefiner` recovers the two transitions around a stable window narrower than the scan grid.
- Off-polygon inline labels fan apart vertically when their horizontal extents overlap.
- `f_excess` endpoint reference compared at the pure concentrations, so a terminal line phase keeps `f_excess = 0`.

## 1.8.10 — 2026-06-10
- Segment-TSP tours rotated off their intra-segment edge to stop self-intersecting polygons.
- Inline polygon labels rotate, then offset, when the horizontal label does not fit.
- Single-temperature excess-free-energy plot draws onto the current axes.

## 1.8.9 — 2026-06-10
- Recover phase polygons when `make_valid` returns a `GeometryCollection` (needs `shapely >= 2.1`).
- New quickstart and example gallery in the README.
- Minimum-dependency CI exercises every declared lower version bound.

## 1.8.8 — 2026-06-09
- Single-temperature `f_excess` branch simplified; no title on the single-T excess plot.

## 1.8.7 — 2026-06-09
- Single-temperature excess free energy drawn as a plain line plot.

## 1.8.6 — 2026-06-09
- Inline phase labels on the excess-free-energy facets.
- 1d transition labels spread horizontally and kept off the lines.
- `_scalarize` collapses 0-d arrays to scalars in one place.

## 1.8.5 — 2026-06-08
- White outline on 1d transition marker labels.

## 1.8.4 — 2026-06-07

Phase names now sit inside the diagram by default; the legend box is dropped unless you ask for it.

```python
plot_phase_diagram(df)                       # labels placed in each region
plot_phase_diagram(df, inline_legend=False)  # fall back to the legend box
plot_phase_diagram(df, legend=False)         # bare polygons
```

![c–T phase diagram with phase names labelled inside each region](docs/images/quickstart_phase_diagram.png)

- New `PlotGallery` notebook.
- 1d dashed branches bridged to the exact transition; bold mathtext subscripts in labels.

## 1.8.3 — 2026-06-03
- `reference_phase` subtracts a chosen phase's potential along 1d cuts.
- 1d plots label phases on the spine instead of a seaborn legend.

## 1.8.2 — 2026-06-03
- `col_wrap` clamped to the number of temperatures in `plot_excess_free_energy`.

## 1.8.1 — 2026-06-03
- 1d phase diagrams segmented by stability flips, not distance clustering.
- `boundary_id` column tags refined rows by coexistence line.
- `f_excess` reference picks the most stable endpoint phase.

## 1.8.0 — 2026-06-02

The largest release so far: a refiner strategy for phase boundaries, ASE as a
free-energy source, and the excess-free-energy view.

**Trace coexistence lines and miscibility gaps.** The new `Refiner` strategy
refines phase boundaries. `ClausiusClapeyronRefiner` and `MiscibilityGapRefiner`
follow a coexistence line — including a miscibility gap *inside* a single phase —
by predictor–corrector tracing.

```python
from landau.calculate import calc_phase_diagram, refine_phase_diagram
from landau.refine import MiscibilityGapRefiner

coarse = calc_phase_diagram([solution], Ts=Ts, mu=mus, refine=False, keep_unstable=True)
df = refine_phase_diagram(coarse, {"solution": solution}, refiners=[MiscibilityGapRefiner()])
```

![Binodal traced by MiscibilityGapRefiner up to the critical point](docs/images/changelog/miscibility_gap.png)

**Look under the hood with `plot_excess_free_energy`.** Free-energy curves,
metastable phases and the common-tangent constructions behind a diagram.

```python
df = calc_phase_diagram(phases, Ts=[500, 1000, 1600], mu=200, keep_unstable=True)
plot_excess_free_energy(df, convex_hull=True)
```

![Excess free energy curves with common-tangent constructions at three temperatures](docs/images/excess_free_energy.png)

**Pull free energies from ASE.** `AsePhase` wraps an
`ase.thermochemistry.ThermoChem` object as a phase.

```python
from landau import AsePhase
phase = AsePhase("gas", fixed_concentration=0.0, thermochem=thermo)
```

- Segment-clustered TSP is the new default for drawing phase-region polygons.
- `distance_threshold` exposed on the cluster helpers and `get_polygons`.
- New `PointDefects` notebook; `testplot` CI rendering of review diagrams.

## 1.7.0 — 2026-04-02
- New n-dimensional (Whitney RBF) interpolator.
- `interpolate` split into a subpackage; `__all__` added across modules.
- Read the Docs build and a test CI workflow.
- pandas 3.0 `groupby().apply()` fix.

## 1.6.0 — 2025-11-27
- New interpolator; `SlowInterpolatingPhase` refactor.
- Fixed the PyPI description.

## 1.5.2 — 2025-10-23
- Require Python ≥ 3.11.

## 1.5.1 — 2025-10-23
- Allow `pyiron_snippets >= 1, < 2`.

## 1.5.0 — 2025-10-21

TSP-ordered polygons for phase regions — the default when `python-tsp` or
`fast-tsp` is installed.

```python
plot_phase_diagram(df, poly_method="fasttsp")
```

![Multi-phase c–T diagram with filled phase regions](docs/images/changelog/phase_regions.png)

- More `check_interpolation` diagnostics.

## 1.4 — 2025-09-19
- New phase computing the exact semigrand potential instead of the earlier approximation.

## 1.3.5 — 2025-09-15
- Fixed the colour legend in 1d phase diagrams.

## 1.3.4 — 2025-08-12
- 1d phase diagrams split into segments for plotting.
- `min_c_width` fixed for concave polygons.
- Mg–Ca example added.

## 1.3.3 — 2025-07-17
- More options for `plot_1d_T_phase_diagram`.

## 1.3.2 — 2025-06-22
- Renamed the PyPI package to **landau**.
- Ideal-solution notebook; steadier c–T plotting for phases with disconnected stable regions.

## 1.3.1 — 2025-05-25
- Zenodo release.

## 1.3.0 — 2025-04-29
- Defected phases work again.
- Better `InterpolatingPhase` numerics and interpolation.

## 1.2.3 — 2025-04-01
- 1d temperature/chemical-potential phase-diagram function.
- `poly_method` argument for plotting; intro notebook; stability fixes.

## 1.2.2 — 2025-03-31
- `polyfit` made an optional dependency.

## 1.2.1 — 2025-03-27
- Steadier segment sorting for plotting.

## 1.2.0 — 2025-03-26
- Polynomial fitting gains L2 regularization, automatic order selection and curvature constraints.

## 1.1.1 — 2025-03-23
- Stability fixes.

## 1.1.0 — 2025-03-19
- `guess_mu_range` autodetects the chemical-potential sampling window.

## 1.0.0
- Initial release.
