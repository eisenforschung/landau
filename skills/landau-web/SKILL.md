---
name: landau-web
description: >-
  Make a web page that computes and plots a phase diagram with landau in the reader's browser, from a CSV of free energies, for example as
  a claude.ai artifact. Read this before drawing a phase diagram with JavaScript, before embedding a static landau plot where the reader
  wants to change something, and when Pyodide does not start on a page. Triggers: "interactive phase diagram", "phase diagram artifact",
  "landau in the browser", "Pyodide", "WebAssembly", "connect-src", "share a phase diagram".
---

# landau in a web page

Pyodide is Python compiled to WebAssembly. With it landau runs unchanged in the browser. `landau_page.py` turns a CSV of free energies into a
page that calculates the diagram itself: the reader can switch phases on and off, shift each one in meV/atom, change the temperature range,
look at c–T, Δμ–T and f(c), read the transition temperatures, and open another CSV.

## Does the host set a content security policy?

Decide this first, it picks the recipe.

| host | policy | recipe |
|---|---|---|
| claude.ai artifact | the page may fetch only its own files (`connect-src`) | behind a CSP |
| ReadTheDocs, GitHub Pages, your own server | none unless you set one | without a CSP |

### Behind a CSP

Runs, as long as the page ships Python, landau and every dependency as its own files. Nothing may come from jsDelivr or PyPI.
`landau_page.py` does this; follow the sections below. Checked in headless Firefox 140 with a policy that allows only the page's own files.

### Without a CSP

Runs, and needs no bundle and no `landau_page.py runtime`. The page loads Pyodide and its compiled packages from jsDelivr, and installs
the rest with `micropip`:

```js
const {loadPyodide} = await import('https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs');
const py = await loadPyodide();
await py.loadPackage(['micropip', 'numpy', 'scipy', 'pandas', 'matplotlib', 'shapely', 'scikit-learn']);
await py.pyimport('micropip').install([LANDAU_WHEEL_URL, 'python-tsp']);
```

PyPI has only a source archive of landau, so serve a wheel next to the page (`pip wheel --no-deps -w OUT .` in a checkout).
The documentation's interactive example (`docs/_interactive/`, https://github.com/eisenforschung/landau/pull/652) is built this way.
Checked in headless Chromium: about 21 MB transferred, the first Mg–Ca diagram after about 21 s.

## Bundle Python once

```bash
python3.14 landau_page.py runtime RUNTIME_DIR --wheel fast_tsp-0.2.3-cp310-abi3-pyemscripten_2026_0_wasm32.whl
```

This downloads Pyodide, its builds of numpy, scipy, pandas, matplotlib, shapely and scikit-learn, and the pure-Python packages landau needs
(54 MB in total). Reuse the folder for every page. Any Python runs the script; with 3.14, the version Pyodide uses, it also stores bytecode,
which shortens the start. `fast_tsp` has no browser build on PyPI, see below; without `--wheel` landau draws the regions with `python_tsp`.

## Make a page

1. Write the CSV, one row per sample, 20 to 50 temperatures per curve. `T` in K, `F` in eV/atom, one energy reference per element for all
   phases:

   ```
   phase,c,T,F
   hcp Mg,0,300,-1.522515
   liquid,0,600,-1.660012
   liquid,0.5,800,-1.913304
   ```

   A phase with one `c` becomes a line phase. A phase with several becomes a solution: a Calphad surface if it has c = 0 and c = 1, otherwise
   a phase restricted to its composition range. A file with a single `c` gives F against T and the transition temperatures.

2. ```bash
   python landau_page.py page OUT_DIR data.csv --runtime RUNTIME_DIR --title "Mg–Ca phase diagram" --element Ca
   ```

   Add `--add-entropy PHASE` for a solution whose F lacks the ideal mixing entropy (0 K energies, ordered cells). Never for free energies
   from MD of a disordered phase.

3. Publish the folder. The command prints its files as JSON, in the form the `publish_files` tool of claude.ai artifacts takes. Any static web
   server works too; opening `index.html` from disk does not.

To change the data of a published page, replace `free-energies.csv` alone.

## What to know

- An artifact page may fetch only its own files (`connect-src`), so Pyodide cannot come from its CDN there; the page ships it.
- Everyone who can open the page can read the CSV.
- The page names each phase that is stable outside the temperatures it was sampled at.
- For other plots, copy this folder and edit `draw` in its `page.py`. It also runs in ordinary Python, so test it there.

## Optional packages in the browser

Tested with landau 1.20.1 on Pyodide 314.0.8 (Python 3.14):

| landau extra | in the browser |
|---|---|
| `fast-tsp` | works, needs a wheel built for Pyodide; same tours as the normal build |
| `python-tsp` | runs; `tsp` and `segment-tsp` overflow 32-bit integers and can cross their outlines with landau 1.20.1 |
| `ase` | works |
| `phonopy` | works, needs built wheels of `spglib` and `phonors`; quasi-harmonic Al agrees with the normal build to 2e-7 eV/atom |
| `constraints` (`polyfit`) | works, needs a built wheel of `osqp` |
| `resample_borders` | does not run: a browser cannot start processes |

None of the four wheels is on PyPI for the browser. To build them on Linux, with Python 3.14, pip and rustup:

```bash
pip install pyodide-build
pyodide xbuildenv install 314.0.8 --path xbuildenv && pyodide xbuildenv install-emscripten --path xbuildenv
source xbuildenv/314.0.8/emsdk/emsdk_env.sh
export PYODIDE_XBUILDENV_PATH=$PWD/xbuildenv RUSTUP_TOOLCHAIN=1.93.0
rustup toolchain install 1.93.0 --profile minimal -t wasm32-unknown-emscripten

# each in its unpacked source archive from PyPI
pyodide build . --outdir ../wheels                                                  # fast_tsp 0.2.3
CARGO_PROFILE_RELEASE_LTO=off pyodide build . --outdir ../wheels                    # phonors 0.10.0
pyodide build . --outdir ../wheels -C cmake.define.SPGLIB_SHARED_LIBS=OFF           # spglib 2.8.0
pyodide build . --outdir ../wheels -C cmake.define.OSQP_ENABLE_INTERRUPT=OFF        # osqp 1.1.3
```

A bundle with every extra (66 MB; an artifact upload takes at most 64 MiB, which it just fits):

```bash
python3.14 landau_page.py runtime RUNTIME_DIR --wheel wheels/fast_tsp-*.whl --wheel wheels/phonors-*.whl --wheel wheels/spglib-*.whl \
    --wheel wheels/osqp-*.whl --pure ase==3.30.0 --pure phonopy==4.14.0 --pure symfc==1.9.0 --pure polyfit==1.0 \
    --pyodide h5py --pyodide pyyaml --pyodide cvxpy-base --pyodide clarabel --pyodide jinja2 --pyodide setuptools
```
