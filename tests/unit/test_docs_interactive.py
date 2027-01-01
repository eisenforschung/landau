"""The Python side of the documentation's in-browser example (``docs/_interactive/page.py``)."""

import importlib.util
import json
from pathlib import Path

import numpy as np

PAGE = Path(__file__).parents[2] / "docs" / "_interactive" / "page.py"


def test_page_draws_eutectic_with_transitions():
    spec = importlib.util.spec_from_file_location("docs_interactive_page", PAGE)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)

    # F = E - S T per phase: A melts at 500 K, B at 750 K
    lines = {("A", 0): (-1.0, 1e-4), ("B", 1): (-1.0, 1e-4), ("liquid", 0): (-0.9, 3e-4), ("liquid", 0.5): (-0.9, 3e-4), ("liquid", 1): (-0.85, 3e-4)}
    csv = "phase,c,T,F\n" + "".join(
        f"{phase},{c},{T},{E - S * T}\n" for (phase, c), (E, S) in lines.items() for T in np.linspace(100, 900, 9)
    )

    def call(fn, **arg):
        out = json.loads(page.call(fn, json.dumps(arg)))
        assert "error" not in out, out["error"]
        return out

    info = call("read", csv=csv, settings={})
    names = [p["name"] for p in info["phases"]]
    out = call("draw", view="cT", on=names, shift={}, tmin=info["tmin"], tmax=info["tmax"], tcut=info["tcut"])

    assert out["svg"].startswith("<svg")
    temperatures = {kind: [int(T) for T, _, k in out["transitions"]["rows"] if k == kind] for kind in ("congruent", "three-phase")}
    assert temperatures["congruent"] == [750, 500]
    (eutectic,) = temperatures["three-phase"]
    assert 100 < eutectic < 500
