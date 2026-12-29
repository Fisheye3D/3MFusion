import numpy as np
import pytest
import trimesh
from fixtures import islands, painted_with_codes

from threemfusion.geometry.surface import edge_table, face_areas, regions
from threemfusion.io.paint_code import PaintCodeError, decode, encode, expand


@pytest.mark.parametrize("n,code", [(1, "4"), (2, "8"), (3, "0C"), (4, "1C"), (17, "EC"), (18, "0FC"), (32, "EFC")])
def test_known_filament_codes(n, code):
    assert encode(n) == code and decode(code) == n


def random_tree(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return int(rng.integers(0, 33))
    e = int(rng.integers(1, 4))
    return e, 0 if e == 3 else int(rng.integers(0, 3)), [random_tree(rng, depth - 1) for _ in range(e + 1)]


def test_random_trees_survive_and_cover_the_triangle():
    rng = np.random.default_rng(0)
    tri = np.array([[0, 0, 0], [7.3, 0.2, 1], [1.1, 5.9, -2.0]])
    whole = face_areas(tri, np.array([[0, 1, 2]]))[0]
    for _ in range(200):
        t = random_tree(rng, 5)
        assert decode(encode(t)) == t
        leaves = np.array([q for q, _ in expand(t, tri)])
        a = face_areas(leaves.reshape(-1, 3), np.arange(len(leaves) * 3).reshape(-1, 3))
        assert a.sum() == pytest.approx(whole)


@pytest.mark.parametrize("bad", ["", "G", "C", "FC", "3", "D4444", "44"])
def test_damaged_codes_are_refused(bad):
    with pytest.raises(PaintCodeError):
        decode(bad)


def test_uneven_paint_gives_a_closed_conforming_surface():
    rng = np.random.default_rng(3)
    m = trimesh.creation.icosphere(subdivisions=2, radius=10)
    p = painted_with_codes({i: random_tree(rng, 4) for i in range(0, len(m.faces), 3)}, m).paint
    edges, sides = edge_table(p.faces)
    assert (np.bincount(sides.ravel()) == 2).all()
    assert face_areas(p.vertices, p.faces).sum() == pytest.approx(m.area)


def test_disconnected_regions_are_counted():
    _, info = regions(islands().paint)
    assert sorted(r["label"] for r in info) == [0] + [1] * 6
