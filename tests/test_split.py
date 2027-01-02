import numpy as np
import pytest
import trimesh
from fixtures import PALETTE, curved, islands, mechanical, painted_sphere, tiny_region, two_color_cube

from threemfusion.geometry.implicit import Cancelled, isosurface
from threemfusion.geometry.partition import SplitSettings, Strategy, split_part
from threemfusion.geometry.solid import NotSolid, diagnose, from_arrays
from threemfusion.geometry.surface import regions, weld
from threemfusion.geometry.validate import check_split
from threemfusion.io.read_mesh import read_any
from threemfusion.model import Paint
from threemfusion.io.write import write_3mf, write_each

H = 0.5


def split(p, **k):
    only = {n: k.pop(n) for n in ("colors", "region_ids") if n in k}
    r = split_part(p, PALETTE, SplitSettings(resolution=H, **k), **only)
    return r, check_split(r.original, r.solids, r.parts, p.paint if not only else None, resolution=H)


def volume(p):
    return from_arrays(p.vertices, p.faces).volume()


@pytest.mark.parametrize("make", [two_color_cube, painted_sphere, mechanical, islands, curved])
@pytest.mark.parametrize("strategy", [Strategy.THROUGH, Strategy.INLAY])
def test_parts_rebuild_the_original(make, strategy):
    p = make()
    r, q = split(p, strategy=strategy, depth=1.5)
    assert q.ok, q.problems + [x for y in q.parts for x in y.problems]
    assert {x.color for x in r.parts} == set(p.used_colors())
    assert q.parts_volume == pytest.approx(q.original_volume, rel=1e-6)
    assert max(q.missing_volume, q.extra_volume, q.overlap_volume) < 1e-3
    assert q.surface_deviation < 0.01           # mm
    assert q.color_border_max < H               # mm
    for x in r.parts:
        assert diagnose(x.vertices, x.faces).watertight


def test_cube_halves_have_the_exact_volume():
    r, _ = split(two_color_cube())
    assert [volume(x) for x in r.parts] == pytest.approx([4000, 4000], rel=2e-3)      # 0.02 mm of a plane


def test_inlay_depth():
    """A cap on a sphere cut to depth d is close to a spherical shell segment of
    known volume. The side walls are curved, so the volume is not exactly that."""
    p = painted_sphere(5)
    lab = np.where(p.paint.labels == 1, 1, 0).astype(np.int32)
    p.paint.labels = lab
    r, _ = split(p, strategy=Strategy.INLAY, depth=2.0)
    cap = next(x for x in r.parts if x.color == 1)
    tri = p.vertices[p.faces[lab == 1]]
    cone = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
    assert volume(cap) == pytest.approx(cone * (1 - (13 / 15) ** 3), rel=0.03)
    assert np.linalg.norm(cap.vertices, axis=1).min() == pytest.approx(13, abs=0.05)


def test_directed_cut_has_straight_walls():
    p = two_color_cube()
    c = p.vertices[p.faces].mean(1)
    p.paint.labels = ((c[:, 2] > 9.9) & (np.abs(c[:, 0]) < 5) & (np.abs(c[:, 1]) < 5)).astype(np.int32)
    r, q = split(p, strategy=Strategy.DIRECTED, depth=4.0, direction=(0, 0, 1))
    plug = next(x for x in r.parts if x.color == 1)
    assert q.ok and volume(plug) == pytest.approx(400, rel=0.01)
    assert np.ptp(plug.vertices, axis=0) == pytest.approx([10, 10, 4], abs=0.05)


def test_selected_color_and_region_only():
    p = painted_sphere()
    r, q = split(p, colors={1})
    assert q.ok and len(r.parts) == 2
    body = next(x for x in r.parts if x.color == 0)
    assert set(body.used_colors()) == {0, 2}                # the body keeps its other paint
    p = islands()
    _, info = regions(p.paint)
    one = next(i["id"] for i in info if i["label"] == 1)
    r, q = split(p, region_ids={one}, by_region=True)
    assert q.ok and len(r.parts) == 2 and min(volume(x) for x in r.parts) < 0.1 * q.original_volume


def test_every_region_apart():
    r, q = split(islands(), by_region=True)
    assert q.ok and len(r.parts) == 7


def test_clearance_is_the_gap_that_was_asked_for():
    r, q = split(two_color_cube(), clearance=0.4)
    a, b = (from_arrays(x.vertices, x.faces) for x in r.parts)
    assert q.ok and a.min_gap(b, 2.0) == pytest.approx(0.4, abs=0.04)
    assert q.clearance_volume == pytest.approx(0.4 * 400, rel=0.1)


def test_tiny_region_is_reported_not_faked():
    r, q = split(tiny_region())
    assert q.ok
    assert any("too small" in n or "no solid" in n for n in r.notes) or any(x.color == 1 for x in r.parts)


def test_every_lost_speck_is_listed_with_its_place():
    """Areas too small for the samples are looked at one by one. What lies inside the model is told apart from what shows."""
    inside = trimesh.creation.box((0.05, 0.05, 0.05))
    r = split_part(two_color_cube(), PALETTE, SplitSettings(resolution=H))
    p = two_color_cube()
    at = p.paint.vertices.mean(0) + inside.vertices                               # a tiny painted box deep in the cube
    speck = Paint(np.concatenate([p.paint.vertices, at]), np.concatenate([p.paint.faces, inside.faces + len(p.paint.vertices)]),
                  np.concatenate([p.paint.labels, np.full(12, 2, np.int32)]), None)
    q = check_split(r.original, r.solids, r.parts, speck)
    assert not q.specks and len(q.buried) == 1 and q.buried[0][0] == 2
    top = p.paint.vertices[:, 2].max()
    mid = p.paint.vertices.mean(0)
    tri = np.array([[mid[0] - 3, mid[1] - 3, top], [mid[0] - 2.9, mid[1] - 3, top], [mid[0] - 3, mid[1] - 2.9, top]])
    speck = Paint(np.concatenate([p.paint.vertices, tri]), np.concatenate([p.paint.faces, [[0, 1, 2]] + np.array(len(p.paint.vertices))]),
                  np.concatenate([p.paint.labels, [2]]).astype(np.int32), None)
    q = check_split(r.original, r.solids, r.parts, speck)
    assert not q.buried and len(q.specks) == 1 and np.allclose(q.specks[0][2].mean(0), tri.mean(0), atol=0.01)


def test_crossing_walls_of_the_file_are_told_apart_from_new_ones():
    from types import SimpleNamespace as N
    r = split_part(two_color_cube(), PALETTE, SplitSettings(resolution=H))
    assert not any("cross each other" in x for x in check_split(r.original, r.solids, r.parts).warnings)
    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 10, 10))
    b.apply_translation((3, 4, 5))
    v, f = np.concatenate([a.vertices, b.vertices]), np.concatenate([a.faces, b.faces + 8])
    s = from_arrays(v, f)                                       # two boxes of one file that were never united
    q = check_split(s, [s], [N(name="x", vertices=v, faces=f, paint=None, color=0)])
    assert q.crossings == q.crossings_before > 0 and any("came with the file" in x for x in q.warnings)


def test_open_mesh_is_refused():
    p = two_color_cube()
    p.faces = p.faces[1:]
    with pytest.raises(NotSolid, match="open edges"):
        split(p)


def test_cancel():
    with pytest.raises(Cancelled):
        split_part(painted_sphere(), PALETTE, SplitSettings(resolution=H), cancelled=lambda: True)


def test_validator_notices_damage():
    """The checks must fail when they should."""
    p = two_color_cube()
    r, _ = split(p)
    moved = [r.solids[0], r.solids[1].translate((0.5, 0, 0))]
    q = check_split(r.original, moved, r.parts)
    assert not q.ok and q.extra_volume > 100 and q.missing_volume > 100
    q = check_split(r.original, r.solids[:1], r.parts[:1])
    assert not q.ok and q.missing_volume > 3000
    q = check_split(r.original, [r.solids[0], r.solids[1].translate((0, 0, 500))], r.parts, p.paint)
    assert q.unowned_area > 1000 and any("lies in no part" in x for x in q.problems)
    assert check_split(r.original, r.solids, r.parts, p.paint).unowned_area < 0.5
    r.parts[0].faces = r.parts[0].faces[5:]
    assert not check_split(r.original, r.solids, r.parts).ok
    r.parts[0].color, r.parts[1].color = r.parts[1].color, r.parts[0].color
    assert check_split(r.original, r.solids, r.parts, p.paint).color_area_error > 0.9


def test_exported_parts_reopen_in_place_and_watertight(tmp_path):
    p = curved()
    r, _ = split(p)
    write_3mf(r.parts, PALETTE, tmp_path / "o.3mf")
    back = read_any(tmp_path / "o.3mf")
    for a, b in zip(r.parts, back.parts):
        assert a.name == b.name and np.allclose(a.bounds(), b.bounds(), atol=1e-5)
        assert PALETTE[a.color].hex == back.palette[b.color].hex
        assert diagnose(b.vertices, b.faces).watertight
    for a, f in zip(r.parts, write_each(r.parts, PALETTE, tmp_path / "stl")):
        m = trimesh.load_mesh(str(f), process=False)
        v, g = weld(m.vertices, m.faces)
        assert diagnose(v, g).open_edges == 0
        assert m.volume == pytest.approx(volume(a), rel=1e-5)


def test_large_model():
    """327,680 triangles."""
    p = painted_sphere(7)
    r, q = split(p, strategy=Strategy.INLAY, depth=1.5)
    assert q.ok and q.surface_deviation < 0.01


def test_cut_surface_closes_when_the_search_misses_cells():
    """Real scans and sculpts give fields that jump a little. The bound given here is
    far too small, so the search loses most cells and has to follow the surface."""
    v, f = isosurface(lambda p: np.linalg.norm(p, axis=1) * (1 + 0.02 * np.sign(np.sin(3 * p[:, 0]))) - 8,
                      [-9] * 3, [9] * 3, 0.5, 0.4)
    s = from_arrays(v, f)
    assert s is not None and s.volume() == pytest.approx(4 / 3 * np.pi * 512, rel=0.03)


def knitted():
    """A bumpy ball with a painted front, one stray painted speck and a flake without volume."""
    p = painted_sphere(6)
    n = p.vertices / 15
    a, b = np.arctan2(n[:, 1], n[:, 0]), np.arccos(np.clip(n[:, 2], -1, 1))
    v = p.vertices * (1 + 0.03 * np.sin(24 * a) * np.sin(24 * b) * np.sin(b))[:, None]
    lab = np.where(n[p.faces].mean(1)[:, 0] > 0.6, 1, 0).astype(np.int32)
    lab[np.argmin(n[p.faces].mean(1)[:, 0])] = 1
    flake = np.array([[0, 0, 18], [1, 0, 18], [0, 1, 18], [0, 0, 18.0001]])
    p.vertices = np.concatenate([v, flake])
    p.faces = np.concatenate([p.faces, np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]) + len(v)])
    p.paint = Paint(p.vertices, p.faces, np.append(lab, [0] * 4).astype(np.int32), np.arange(len(p.faces)))
    return p


@pytest.mark.parametrize("by_region", [False, True])
def test_bumpy_model_gives_whole_parts_with_a_smooth_inside(by_region):
    p = knitted()
    r, q = split(p, by_region=by_region)
    assert q.ok and len(r.parts) == 2 and sorted(x.pieces for x in q.parts) == [1, 2]     # the cap, and a painted speck on the body
    assert any("flake" in n for n in r.notes) and any("specks" in n for n in r.notes) == by_region
    cap = min(r.parts, key=volume)
    c = cap.vertices[cap.faces].mean(1)
    tri = cap.vertices[cap.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    deep = np.linalg.norm(c, axis=1) < 12               # the mating face, away from the outside
    assert deep.any()
    n, area = n[deep], np.linalg.norm(n[deep], axis=1)
    assert np.linalg.norm(n.sum(0)) / area.sum() > 0.9  # its triangles all face nearly the same way
