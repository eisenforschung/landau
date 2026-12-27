"""`_get_renderer` leaves a figure laid out as a full draw does, without the draw."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

from landau.plot.labels import _get_renderer


def _plot(ax):
    ax.plot([0.0, 3.0], [10.0, 70.0])
    ax.text(1.0, 30.0, "label")


def _autoscaled(layout):
    fig, axs = plt.subplots(2, 2, layout=layout)
    for ax in axs.flat:
        _plot(ax)
        ax.set_ylabel("a label\nthat takes\nspace")
    return fig


def _aspect_box(layout):
    fig, ax = plt.subplots(layout=layout)
    _plot(ax)
    ax.set_aspect("equal", adjustable="box")
    return fig


def _aspect_datalim(layout):
    fig, ax = plt.subplots(layout=layout)
    _plot(ax)
    ax.set_aspect("equal", adjustable="datalim")
    return fig


def _colorbar(layout):
    fig, ax = plt.subplots(layout=layout)
    fig.colorbar(ax.imshow(np.arange(6).reshape(2, 3)), ax=ax, extend="both")
    _plot(ax)
    return fig


def _inset(layout):
    fig, ax = plt.subplots(layout=layout)
    _plot(ax)
    ax.set_aspect(0.02)
    _plot(ax.inset_axes([0.5, 0.1, 0.4, 0.4]))
    return fig


def _subfigure(layout):
    fig = plt.figure(layout=layout)
    for sub in fig.subfigures(1, 2):
        _plot(sub.subplots())
    return fig


FIGURES = [_autoscaled, _aspect_box, _aspect_datalim, _colorbar, _inset, _subfigure]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _geometry(fig, renderer):
    """Pixel box and view limits of every axes, and the pixel box of every label."""
    axes = [a for ax in fig.axes for a in (ax, *ax.child_axes)]
    boxes = [ax.get_window_extent(renderer).extents for ax in axes]
    limits = [ax.viewLim.extents for ax in axes]
    labels = [t.get_window_extent(renderer).extents for ax in axes for t in ax.texts]
    assert labels
    return np.array(boxes + limits + labels)


@pytest.mark.parametrize("layout", [None, "tight", "constrained"])
@pytest.mark.parametrize("make", FIGURES)
def test_geometry_matches_a_full_draw(make, layout):
    drawn = make(layout)
    drawn.canvas.draw()
    expected = _geometry(drawn, drawn.canvas.get_renderer())

    fig = make(layout)
    # the axes' own figure, as the callers pass it: a SubFigure in `_subfigure`
    actual = _geometry(fig, _get_renderer(fig.axes[0].figure))

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("make", FIGURES)
def test_no_axes_is_drawn_without_a_layout_engine(make, monkeypatch):
    fig = make(None)
    drawn = []
    monkeypatch.setattr(Axes, "draw", lambda self, renderer: drawn.append(self))
    _get_renderer(fig)
    assert drawn == []
