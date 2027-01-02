"""Regression tests for #595: the polygon of a field that narrows to zero width stops short of the frame.

The solubility of ``solid`` vanishes towards T = 0 on both sides of the diagram, until the two edges of its regions
coincide to rounding.  The self-intersecting outline was repaired by keeping its largest part, which cut the tails off.
"""

import numpy as np
import pytest
import shapely

from landau.calculate import calc_phase_diagram
from landau.phases import IdealSolution, LinePhase, kB
from landau.plot import get_polygons
from landau.poly import _TAIL_WIDTH, _repair

ATOL = 2 * _TAIL_WIDTH


@pytest.fixture(scope="module")
def frame():
    def line(name, c, energy, entropy):
        return LinePhase(name, fixed_concentration=c, line_energy=energy, line_entropy=entropy * kB)

    solid = IdealSolution("solid", line("A", 0, -2.0, 1.0), line("B", 1, -3.0, 1.5))
    liquid = IdealSolution("liquid", line("A(l)", 0, -1.9, 2.5), line("B(l)", 1, -2.9, 2.2))
    compound = line("AB2", 2 / 3, -2.8, 1.3)
    return calc_phase_diagram([solid, liquid, compound], np.linspace(1, 2000, 100), mu=200)


@pytest.mark.filterwarnings("ignore:.*produced an invalid polygon:UserWarning")
@pytest.mark.parametrize("method, extra", [("segment-fasttsp", "fast_tsp"), ("segment-tsp", "python_tsp")])
def test_solid_polygons_reach_lowest_temperature(frame, method, extra):
    pytest.importorskip(extra)
    polys = get_polygons(frame, poly_method=method)
    solid = {k: p.get_xy() for k, p in polys.items() if k[0] == "solid"}
    assert len(solid) == 2
    for xy in solid.values():
        np.testing.assert_allclose(xy[:, 1].min(), 1.0, atol=1e-3)
        # the tail hugs the pure component instead of bulging into the two-phase field
        tail = xy[xy[:, 1] < 50, 0]
        assert np.minimum(tail, 1 - tail).max() < 1e-4


def test_repair_keeps_collapsed_tail():
    """A unit square with a line hanging off its lower left corner."""
    ring = shapely.Polygon([(0, 0), (0, -1), (0, -0.5), (0, 0), (0, 1), (1, 1), (1, 0)])
    assert not ring.is_valid
    shape = _repair(ring)
    assert shape.is_valid
    np.testing.assert_allclose(shape.bounds, (0, -1, 1, 1), atol=1e-8)
    np.testing.assert_allclose(shape.area, 1.0, atol=ATOL)


def test_repair_keeps_tail_behind_pinched_sliver():
    """A sliver just wider than a tail sits between the square and its tail, touching the square in a point."""
    w = 1.5 * _TAIL_WIDTH
    ring = shapely.Polygon([(0, 0), (0, 1), (1, 1), (1, 0), (0, 0), (w, -0.25), (0, -0.5), (0, -1), (0, -0.5)])
    assert not ring.is_valid
    shape = _repair(ring)
    np.testing.assert_allclose(shape.bounds, (0, -1, 1, 1), atol=1e-8)
    np.testing.assert_allclose(shape.area, 1.0, atol=ATOL)


def test_repair_drops_stray_loop():
    """Two squares meeting in a point: only the larger one survives."""
    ring = shapely.Polygon([(0, 0), (0, 1), (1, 1), (1, 0), (0, 0), (0, -0.5), (-0.5, -0.5), (-0.5, 0)])
    assert not ring.is_valid
    shape = _repair(ring)
    np.testing.assert_allclose(shape.bounds, (0, 0, 1, 1), atol=ATOL)
    np.testing.assert_allclose(shape.area, 1.0, atol=ATOL)


def test_repair_does_not_fill_loop_of_stray_edges():
    """Collapsed edges running from one corner of the square around to another enclose an empty triangle."""
    out = [(0, 0), (-1, 0.5), (0, 1)]
    ring = shapely.Polygon([*out, (0, 0), (1, 0), (1, 1), (0, 1), (-1, 0.5)])
    assert not ring.is_valid
    shape = _repair(ring)
    np.testing.assert_allclose(shape.area, 1.0, atol=ATOL)
