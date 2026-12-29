import numpy as np
import pytest
import trimesh
from fixtures import PALETTE, fin_box, islands, open_box, painted_sphere, part

from threemfusion.geometry.boundary import brush, smooth_borders
from threemfusion.geometry.partition import SplitSettings, split_part
from threemfusion.geometry.solid import diagnose, rebuild, repair, simplify
from threemfusion.geometry.surface import boundary_segments, edge_table, face_areas, regions
from threemfusion.geometry.validate import check_split


def border_length(p):
    return np.linalg.norm(np.diff(boundary_segments(p), axis=1), axis=2).sum()


def jagged():
    m = trimesh.creation.icosphere(subdivisions=5, radius=20)
    z = m.triangles_center[:, 2] + np.random.default_rng(0).normal(0, 0.5, len(m.faces))
    return part(m, z > 8, "jagged")


def closed(p):
    return (np.bincount(edge_table(p.faces)[1].ravel()) == 2).all()


def test_smoothing_straightens_the_border_without_moving_the_surface():
    p = jagged()
    s = smooth_borders(p.paint, 2.0).paint
    circle = 2 * np.pi * np.sqrt(20**2 - 8**2)
    assert border_length(p.paint) > 2 * circle and border_length(s) == pytest.approx(circle, rel=0.03)
    assert closed(s) and face_areas(s.vertices, s.faces).sum() == pytest.approx(face_areas(p.vertices, p.faces).sum())
    assert boundary_segments(s)[..., 2].mean() == pytest.approx(8, abs=0.15)


def test_smoothed_border_is_what_gets_cut():
    p = jagged()
    p.paint = smooth_borders(p.paint, 2.0).paint
    r = split_part(p, PALETTE, SplitSettings(resolution=0.5))
    q = check_split(r.original, r.solids, r.parts, p.paint, resolution=0.5)
    assert q.ok and q.color_border_max < 0.5 and q.surface_deviation < 0.01


@pytest.mark.parametrize("mm", [-1.5, 1.0, 2.5])
def test_push_and_pull(mm):
    s = smooth_borders(jagged().paint, 2.0, grow={1: mm}).paint
    want = 20 * np.sin(np.arcsin(8 / 20) - mm / 20)
    assert np.median(boundary_segments(s)[..., 2]) == pytest.approx(want, abs=0.3)


def test_small_islands_are_kept():
    p = islands().paint                         # each island is about 7.5 mm across
    r = smooth_borders(p, 4.0)
    assert r.kept_regions == 6 and len(regions(r.paint)[1]) == 7
    a = lambda q: face_areas(q.vertices, q.faces)[q.labels == 1].sum()
    assert a(r.paint) == pytest.approx(a(p), rel=0.01)


def test_unselected_colors_do_not_move():
    p = painted_sphere(5).paint                 # red (1) and blue (2) on white, not touching everywhere
    s = smooth_borders(p, 1.0, colors={1}).paint
    a = lambda q, k: face_areas(q.vertices, q.faces)[q.labels == k].sum()
    assert a(s, 2) == pytest.approx(a(p, 2), rel=0.01)


def test_brush_paints_a_disc():
    m = trimesh.creation.box((40, 40, 4))
    p = brush(part(m, np.zeros(12)).paint, [[0, 0, 2]], 5.0, 1)
    assert closed(p)
    assert face_areas(p.vertices, p.faces)[p.labels == 1].sum() == pytest.approx(np.pi * 25 + np.pi * 9, rel=0.03)
    p = brush(part(m, np.zeros(12)).paint, [[0, 0, 2]], 5.0, 1, normal=(0, 0, 1))
    assert face_areas(p.vertices, p.faces)[p.labels == 1].sum() == pytest.approx(np.pi * 25, rel=0.03)


def test_hole_is_found_and_filled():
    v, f = open_box()
    assert diagnose(v, f).open_edges == 4
    v2, f2, log = repair(v, f)
    d = diagnose(v2, f2)
    assert d.watertight and d.volume == pytest.approx(1000) and any("hole" in x for x in log)
    v3, f3, log = repair(v, f, max_hole=5)
    assert diagnose(v3, f3).open_edges == 4 and any("larger" in x for x in log)


def test_non_manifold_fin_is_found_and_removed():
    v, f = fin_box()
    assert diagnose(v, f).nonmanifold_edges == 1
    v, f, _ = repair(v, f)
    assert diagnose(v, f).watertight and len(f) == 12


def test_flipped_and_duplicate_faces():
    m = trimesh.creation.icosphere(subdivisions=2, radius=5)
    f = np.array(m.faces)
    f[::7] = f[::7, ::-1]
    f = np.concatenate([f, f[:3]])
    assert diagnose(m.vertices, f).flipped_edges > 0 and diagnose(m.vertices, f).duplicate_faces == 3
    v, f, _ = repair(np.array(m.vertices), f)
    d = diagnose(v, f)
    assert d.watertight and d.volume == pytest.approx(m.volume)


def test_rebuild_closes_a_broken_mesh():
    v, f = rebuild(*open_box(), 0.5)
    d = diagnose(v, f)
    assert d.watertight and d.volume == pytest.approx(1000, rel=0.05)


def test_simplify_stays_within_tolerance():
    m = trimesh.creation.icosphere(subdivisions=5, radius=20)
    v, f = simplify(np.array(m.vertices), np.array(m.faces), 0.1)
    assert len(f) < len(m.faces) / 2 and diagnose(v, f).watertight
    assert np.abs(np.linalg.norm(v, axis=1) - 20).max() < 0.1


def test_crossing_shells_are_noticed():
    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 10, 10))
    b.apply_translation((5, 3, 2))
    m = trimesh.util.concatenate(a, b)
    d = diagnose(m.vertices, m.faces, self_intersections=True)
    assert d.self_intersections > 0 and d.components == 2


def test_problem_areas_are_located_and_the_rest_is_still_split():
    from fixtures import PALETTE, open_box, two_color_cube
    from threemfusion.app import operations as ops
    from threemfusion.geometry.issues import find_issues, report
    from threemfusion.geometry.partition import SplitSettings
    from threemfusion.model import Paint
    bad, good = two_color_cube(), two_color_cube()
    top = (bad.vertices[bad.faces].mean(1)[:, 2] > 9.99) & (bad.vertices[bad.faces].mean(1)[:, :2] > 0).all(1)
    bad.faces = bad.faces[~top]
    bad.paint = Paint(bad.vertices, bad.faces, bad.paint.labels[~top], np.arange(len(bad.faces)))
    found = find_issues(bad)
    assert found and all(i.kind == "hole" for i in found)
    assert all(i.points[:, 2].min() > 9.9 and i.points[:, :2].min() > -0.1 for i in found)
    assert "hole" in report(found) and find_issues(good) == []
    o = ops.split([bad, good], [0, 1], PALETTE, SplitSettings(resolution=0.6), None, None, lambda f, m="": None, lambda: False)
    assert o.parts[0] is bad and len(o.parts) == 3 and o.issues
    assert any("was not split" in n for n in o.notes) and o.reports[0][1].ok
