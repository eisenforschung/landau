import os
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath('..'))

project = 'landau'
copyright = '2025, Marvin Poul'
author = 'Marvin Poul'

extensions = [
    'myst_nb',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx_autodoc_typehints',
    'sphinx.ext.viewcode',
    'sphinx_design',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = 'furo'
html_static_path = ['_static']
html_favicon = '_static/favicon.svg'
html_theme_options = {
    'light_logo': 'logo-light.svg',
    'dark_logo': 'logo-dark.svg',
    'sidebar_hide_name': True,
}

nb_execution_mode = "off"

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]


def build_interactive_app(app, exception):
    """Write the in-browser example of ``interactive.md`` next to the built pages."""
    if exception or app.builder.format != "html":
        return
    import numpy as np
    import pandas as pd

    docs = Path(app.srcdir)
    out = Path(app.outdir) / "interactive-app"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(docs / "_interactive", out, ignore=shutil.ignore_patterns("__pycache__"))
    # landau as checked out, so the example runs the code these pages document
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", out, docs.parent], check=True)
    (wheel,) = out.glob("*.whl")
    (out / "wheel.txt").write_text(wheel.name)
    # free energies of the Mg-Ca notebook, thinned to 40 temperatures per curve
    rows = []
    for r in pd.read_pickle(docs.parent / "notebooks/MgCa/MgCaFreeEnergies.pckl.gz").itertuples():
        T, F = np.asarray(r.temperature), np.asarray(r.free_energy)
        i = np.unique(np.linspace(0, len(T) - 1, 40).astype(int))
        rows += [(r.phase, r.composition, t, f) for t, f in zip(T[i], F[i])]
    pd.DataFrame(rows, columns=["phase", "c", "T", "F"]).to_csv(out / "mgca.csv", index=False)


def setup(app):
    app.connect("build-finished", build_interactive_app)
