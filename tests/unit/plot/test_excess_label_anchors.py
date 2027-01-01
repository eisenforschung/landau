"""Tests for the inline-label anchors of plot_excess_free_energy."""
import numpy as np
import pandas as pd
import pytest

from landau.plot.labels import _excess_label_anchors

MARGIN = 0.2  # the inner fraction of each arc the anchors stay clear of, per end
T = 1000.0


def _arc(phase, c):
    """Rows of a convex excess free-energy curve sampled at ``c``."""
    c = np.asarray(c, dtype=float)
    return pd.DataFrame({"T": T, "phase": phase, "c": c, "f_excess": (c - c.mean()) ** 2 - 0.1})


def _line(phase, c, f):
    return pd.DataFrame({"T": T, "phase": phase, "c": c, "f_excess": f}, index=range(len(c)))


def _anchors(sub_sol, sub_lp=None, hue_order=None, palette=None):
    if sub_lp is None:
        sub_lp = _line([], [], [])
    if hue_order is None:
        hue_order = list(dict.fromkeys(sub_sol["phase"]))
    palette = palette or {}
    return _anchors_by_phase(_excess_label_anchors(sub_sol, sub_lp, hue_order, palette, palette))


def _anchors_by_phase(entries):
    out = {}
    for label, x, y, color, side in entries:
        assert label not in out
        out[label] = (x, y, color, side)
    return out


def test_anchor_in_widest_of_disjoint_regions():
    sol = pd.concat([_arc("s", np.linspace(0.0, 0.1, 11)), _arc("s", np.linspace(0.4, 0.9, 51))])
    x, *_ = _anchors(sol)["s"]
    assert 0.4 + MARGIN * 0.5 <= x <= 0.9 - MARGIN * 0.5


def test_anchors_inside_inner_part_of_own_arc_and_on_curve():
    arcs = {"a": np.linspace(0.0, 1.0, 101), "b": np.linspace(0.0, 1.0, 101), "c": np.linspace(0.3, 0.6, 31)}
    sol = pd.concat([_arc(p, c) for p, c in arcs.items()])
    anchors = _anchors(sol)
    assert anchors.keys() == arcs.keys()
    for p, (x, y, _color, side) in anchors.items():
        lo, hi = arcs[p][0], arcs[p][-1]
        assert lo + MARGIN * (hi - lo) <= x <= hi - MARGIN * (hi - lo)
        rows = sol[sol["phase"] == p]
        assert y == pytest.approx(np.interp(x, rows["c"], rows["f_excess"]), abs=1e-12)
        assert side == "above"


def test_phases_on_one_range_fan_out_left_to_right():
    c = np.linspace(0.0, 1.0, 101)
    sol = pd.concat([_arc("b", c), _arc("a", c), _arc("c", c)])
    anchors = _anchors(sol)
    # equal centres sort by name, then each takes its rank's slot in the inner 60%
    xs = [anchors[p][0] for p in "abc"]
    assert xs == pytest.approx([MARGIN + (1 - 2 * MARGIN) * (i + 0.5) / 3 for i in range(3)])


def test_line_phase_anchors_on_its_dot_below():
    lp = _line(["AB", "AB"], [0.5, 0.5], [-0.3, -0.3])
    anchors = _anchors(_arc("s", np.linspace(0, 1, 11)), lp, palette={"AB": "red", "s": "blue"})
    assert anchors["AB"] == (0.5, -0.3, "red", "below")
    assert anchors["s"][2] == "blue"


def test_only_hue_order_phases_with_data_are_labelled():
    sol = pd.concat([_arc("a", np.linspace(0, 1, 11)), _arc("b", np.linspace(0, 1, 11))])
    sol.loc[sol["phase"] == "b", "f_excess"] = np.nan
    anchors = _anchors(sol, hue_order=["a", "b", "missing"])
    assert list(anchors) == ["a"]
    assert anchors["a"][2] == "k"


def test_single_sample_anchors_on_it():
    x, y, *_ = _anchors(_arc("s", [0.3]))["s"]
    assert (x, y) == (0.3, -0.1)
