"""Smart fill: areas picked by shape, and cut off."""
import manifold3d as m3
import numpy as np
import pytest
from assembly_models import body

from threemfusion.app import operations as ops
from threemfusion.geometry.areas import Areas
from threemfusion.geometry.partition import SplitSettings
from threemfusion.model import Color, Paint

QUIET = lambda f, m="": None


def snowman(bumps=0.0):
    """Two balls that run into each other, the small one on top, on request with a pattern like knitting."""
    s = m3.Manifold.sphere(10, 128) + m3.Manifold.sphere(5, 128).translate((0, 0, 13))
    p = body(s.refine_to_length(0.5), "Snowman")
    if bumps:
        v = p.vertices
        top = v[:, 2] > 9.2
        out = np.where(top[:, None], v - [0, 0, 13], v)
        out /= np.linalg.norm(out, axis=1)[:, None]
        p.vertices = v + out * (bumps * np.sin(5 * v[:, 0]) * np.sin(5 * v[:, 1]) * np.sin(5 * v[:, 2]))[:, None]
    return p


def nearest(p, point):
    return int(np.argmin(np.linalg.norm(p.vertices[p.faces].mean(1) - point, axis=1)))


@pytest.mark.parametrize("bumps", [0.0, 0.15])
def test_a_click_picks_the_ball_and_a_large_angle_everything(bumps):
    p = snowman(bumps)
    a = Areas(p.vertices, p.faces, 1.5)
    z = p.vertices[p.faces].mean(1)[:, 2]
    for angle in (20, 40):
        m = a.at(nearest(p, (0, 0, 18)), angle)
        assert m[z > 10.5].all() and not m[z < 8].any()
    low = a.at(nearest(p, (0, 0, -10)), 30)
    assert low[z < 8].all() and not low[z > 10.5].any()
    assert a.at(nearest(p, (0, 0, 18)), 1000).all()
    sizes = [a.area[a.at(nearest(p, (0, 0, 18)), t)].sum() for t in range(5, 120, 10)]
    assert all(y >= 0.97 * x for x, y in zip(sizes, sizes[1:]))


def test_outer_edges_can_stop_it_too():
    p = body(m3.Manifold.cube((20, 20, 20), True).refine_to_length(0.7), "Box")
    top = nearest(p, (0, 0, 10))
    assert Areas(p.vertices, p.faces, 1.0).at(top, 60).all()
    m = Areas(p.vertices, p.faces, 1.0, outer=True).at(top, 20)
    c = p.vertices[p.faces].mean(1)
    assert m[(c[:, 2] > 9.9) & (np.abs(c[:, :2]).max(1) < 8.5)].all() and not m[c[:, 2] < 8].any()


def test_a_picked_area_becomes_a_part_and_nothing_is_lost():
    p = snowman(0.15)
    a = Areas(p.vertices, p.faces, 1.5)
    mask = a.at(nearest(p, (0, 0, 18)), 30)
    pal = [Color("White", (255, 255, 255)), Color("Black", (0, 0, 0))]
    # A black spot on the small ball stays black, and another on the large ball too.
    c = p.vertices[p.faces].mean(1)
    spot = (np.linalg.norm(c - (0, 0, 18), axis=1) < 2) | (np.linalg.norm(c - (0, 0, -10), axis=1) < 2)
    p.paint = Paint(p.vertices, p.faces, spot.astype(np.int32), np.arange(len(p.faces)))
    o = ops.split_area([p], 0, mask, pal, SplitSettings(), 0.75, QUIET, lambda: False)
    name, r = o.reports[0]
    assert r.ok, r.problems
    assert r.missing_volume < 1e-3 and r.overlap_volume < 1e-3 and r.surface_deviation < 0.01
    ball, rest = sorted(o.parts, key=lambda q: -q.bounds()[1, 2])
    assert ball.color == 0 and ball.used_colors() == [0, 1] and rest.used_colors() == [0, 1]
    assert len(pal) == 2 and max(q.color for q in o.parts) < 2
    with pytest.raises(ValueError):
        ops.split_area([p], 0, np.ones(len(p.faces), bool), pal, SplitSettings(), 0.75, QUIET, lambda: False)
