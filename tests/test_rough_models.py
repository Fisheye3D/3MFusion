"""Things that real downloaded models do and clean ones never do."""
import numpy as np
import pytest
import trimesh
from fixtures import PALETTE, painted_sphere, part, two_color_cube

from threemfusion.app import operations as ops
from threemfusion.geometry.nearest import SurfaceIndex
from threemfusion.geometry.partition import SplitSettings, _tidy
from threemfusion.geometry.solid import Shells, diagnose, from_arrays, to_arrays

quiet = (lambda f, m="": None, lambda: False)


def dust_cloud(n):
    """A block and n crumbs in one mesh."""
    b = trimesh.creation.box((10, 10, 10))
    g = np.stack(np.unravel_index(np.arange(n), (40, 40, 40)), 1) * 0.4 + 6
    v = (b.vertices * 0.02)[None] + g[:, None]
    f = b.faces[None] + 8 * np.arange(n)[:, None, None]
    return from_arrays(np.concatenate([b.vertices, v.reshape(-1, 3)]), np.concatenate([b.faces, f.reshape(-1, 3) + 8]))


def test_many_crumbs_are_sorted_quickly_and_nothing_is_lost():
    s = dust_cloud(20000)
    q = Shells(s)
    assert q.n == 20001 and q.volume.sum() == pytest.approx(s.volume())
    other = from_arrays(*to_arrays(from_arrays(*box_at(-20))))
    a, b = _tidy(s, other, 0.35)
    assert Shells(a).n == 1 and Shells(b).n == 20001
    assert a.volume() + b.volume() == pytest.approx(s.volume() + other.volume())


def box_at(x):
    b = trimesh.creation.box((10, 10, 10))
    return b.vertices + [x, 0, 0], b.faces


def test_a_hollow_stays_hollow():
    outer, inner = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((0.5, 0.5, 0.5))
    s = from_arrays(np.concatenate([outer.vertices, inner.vertices]), np.concatenate([outer.faces, inner.faces[:, ::-1] + 8]))
    a, b = _tidy(s, from_arrays(*box_at(-20)), 0.35)
    assert a.volume() == pytest.approx(1000 - 0.125) and b.volume() == pytest.approx(1000)


def test_a_flawed_spot_does_not_mislead_the_inside_test():
    m = trimesh.creation.icosphere(subdivisions=5, radius=10)
    keep = np.ones(len(m.faces), bool)
    keep[[100, 4000, 9000]] = False                     # three pinholes
    p = np.random.default_rng(0).uniform(-12, 12, (300000, 3))
    r = np.linalg.norm(p, axis=1)
    p, r = p[np.abs(r - 10) > 0.2], r[np.abs(r - 10) > 0.2]
    assert np.array_equal(SurfaceIndex(m.vertices, m.faces[keep]).inside(p), r < 10)


def test_turned_faces_are_repaired_before_the_split_and_a_missing_side_is_not():
    p = painted_sphere()
    p.faces = p.faces.copy()
    p.faces[[10, 500, 900]] = p.faces[[10, 500, 900]][:, ::-1]
    o = ops.split([p], [0], PALETTE, SplitSettings(resolution=0.6), None, None, *quiet)
    assert len(o.parts) == len(p.used_colors()) and any("repaired before" in n for n in o.notes)
    assert all(diagnose(q.vertices, q.faces).watertight for q in o.parts)
    c = two_color_cube()
    c.faces = c.faces[2:]
    o = ops.split([c], [0], PALETTE, SplitSettings(resolution=0.6), None, None, *quiet)
    assert o.parts == [c] and o.issues and not o.reports


def _spotted():
    m = trimesh.creation.icosphere(subdivisions=6, radius=10)
    lab = np.zeros(len(m.faces), int)
    lab[m.triangles_center[:, 0] > 6] = 1
    lab[np.linalg.norm(m.triangles_center - [0, 0, 10], axis=1) < 0.4] = 1
    return part(m, lab)


def test_a_painted_spot_finer_than_the_cut_is_kept():
    o = ops.split([_spotted()], [0], PALETTE, SplitSettings(resolution=1.5), None, None, *quiet)
    assert not o.issues and all(r.ok for _, r in o.reports)
    red = next(q for q in o.parts if q.color == 1)
    assert np.linalg.norm(red.vertices - [0, 0, 10], axis=1).min() < 0.1


def test_lost_spots_are_listed_with_their_place(monkeypatch):
    """Should the exact layer ever miss something, the user must be told what and where."""
    from threemfusion.geometry import partition
    monkeypatch.setattr(partition.Skin, "prisms", lambda *a, **k: partition.m3.Manifold())
    o = ops.split([_spotted()], [0], PALETTE, SplitSettings(resolution=1.5), None, None, *quiet)
    lost = [i for i in o.issues if i.kind == "lost color area"]
    assert len(lost) == 1 and np.linalg.norm(lost[0].centre - [0, 0, 10]) < 0.5
    assert "Red" in lost[0].text and all(r.ok for _, r in o.reports)
