"""The exact layer under the paint, and what counts as the outside of a model."""
import numpy as np
import pytest
import trimesh
from fixtures import PALETTE

from threemfusion.geometry.nearest import SurfaceIndex
from threemfusion.geometry.partition import SplitSettings, split_part
from threemfusion.geometry.solid import crossing_depth, crossing_faces, from_arrays
from threemfusion.geometry.surface import regions
from threemfusion.geometry.validate import _normals, check_split, outside_moved
from threemfusion.model import Paint, Part


def _bumpy(fine=5, high=0.035):
    """A rough ball with thin strokes around it: floors and walls close to each other, and steep."""
    m = trimesh.creation.icosphere(fine, 12)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    r = 1 + high * np.sin(9 * v[:, 0]) * np.sin(8 * v[:, 1]) * np.sin(7 * v[:, 2])
    v = v * r[:, None]
    c = v[f].mean(1)
    a = np.arctan2(c[:, 1], c[:, 0]) + 0.12 * c[:, 2]
    label = np.where(np.sin(7 * a) > 0.93, 1, np.where(np.sin(3 * a + 1) > 0.9, 2, 0)).astype(np.int32)
    return Part("bumpy", v, f, 0, Paint(v, f, label, np.arange(len(f))))


def _depth(v, f):
    """How far faces pass through each other at most, in mm."""
    return float(crossing_depth(v, f, crossing_faces(v, f)).max(initial=0))


@pytest.mark.parametrize("fine, high", [(5, 0.035), (4, 0.15), (3, 0.2)])
def test_cut_walls_do_not_cross(fine, high):
    p = _bumpy(fine, high)
    assert _depth(p.vertices, p.faces) == 0
    r = split_part(p, PALETTE, SplitSettings(resolution=0.5))
    for x in r.parts:
        assert from_arrays(x.vertices, x.faces) is not None, x.name + " is not a closed solid"
        assert _depth(x.vertices, x.faces) < 0.016, x.name
    q = check_split(r.original, r.solids, r.parts, p.paint, resolution=0.5)
    assert q.surface_deviation < 0.01
    assert q.color_area_error < 2e-3
    assert not q.lost


def test_every_thin_stroke_is_kept():
    p = _bumpy()
    r = split_part(p, PALETTE, SplitSettings(resolution=0.5))
    rid, info = regions(p.paint)
    c, n = p.vertices[p.faces].mean(1), _normals(p.vertices, p.faces)
    got = np.full(len(c), -1)
    for s in r.parts:
        got[SurfaceIndex(s.vertices, s.faces).inside(c - 2e-3 * n)] = s.color
    for k in range(len(info)):
        assert (got[rid == k] == p.paint.labels[rid == k]).mean() > 0.95, info[k]


@pytest.mark.parametrize("where, moved", [((0, 0, 0), False), ((0, 0, 14), True)])
def test_sheets_buried_in_the_solid_are_not_its_outside(where, moved):
    """Meshes carry closed sheets without any volume inside them. They may go; the same one outside may not go unnoticed."""
    box = trimesh.creation.box((20, 20, 20))
    sheet = np.array([[-5, 0, 0.1], [5, 0, 0.3], [0, 0.4, 3.0]]) + where
    v = np.concatenate([box.vertices, sheet])
    f = np.concatenate([box.faces, [[8, 9, 10], [10, 9, 8]]])
    at = f[np.r_[np.arange(12), 12, 13]]
    d = outside_moved(SurfaceIndex(np.asarray(box.vertices), np.asarray(box.faces)), SurfaceIndex(v, f), v[at].mean(1), _normals(v, at))
    assert (d > 1) == moved
