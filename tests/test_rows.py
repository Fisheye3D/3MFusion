"""Rows of equal plugs: each finds a hole of its own, and none is called sure only because of where the file laid it."""
import numpy as np
import pytest
import trimesh as tm

from threemfusion.geometry import assemble as asm
from threemfusion.geometry.register import Fit
from threemfusion.model import Part


def part(mesh, name, move=(0, 0, 0), **meta):
    return Part(name, np.asarray(mesh.vertices) + move, np.asarray(mesh.faces), metadata=meta)


def frustum(low, high, h):
    """A tapered plug that stands on its narrow side at z = 0."""
    m = tm.creation.cylinder(1, h, sections=72).apply_translation((0, 0, h / 2))
    v = np.array(m.vertices)
    v[:, :2] *= np.where(v[:, 2] > h / 2, high, low)[:, None]
    return tm.Trimesh(v, m.faces)


SPOTS = [tm.geometry.align_vectors((0, 0, 1), (np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.cos(b)))
         for a, b in zip(np.radians([0, 47, 95, 140, 188, 233, 290]), np.radians([35, 38, 35, 41, 37, 35, 39]))]


def dome():
    """A bumpy dome with seven equal tapered holes, 5.5 mm deep."""
    body = tm.boolean.union([tm.creation.icosphere(5, 40), tm.creation.icosphere(3, 14).apply_translation((9, 4, 36)), tm.creation.box((30, 12, 12)).apply_translation((20, -12, -34))])
    return tm.boolean.difference([body, *(frustum(4.6, 6.0, 7.5).apply_transform(m @ tm.transformations.translation_matrix((0, 0, 33.9))) for m in SPOTS)])


def grid(i):
    return 70 + 15 * (i % 3), 15 * (i // 3), 0


def test_every_plug_of_a_row_finds_a_hole():
    plug = frustum(4.45, 5.35, 4.8)
    parts = [part(dome(), "hat"), *(part(plug, "ball", grid(i)) for i in range(7))]
    got = asm.assemble(parts, None, True, True, 300).placements
    back = np.linalg.inv(got[0].matrix)
    want = [(m @ (0, 0, 36.4, 1))[:3] for m in SPOTS]
    found = []
    for i, q in enumerate(got[1:]):
        assert q.basis != asm.UNPLACED
        c = (back @ q.matrix @ (*(np.array(grid(i)) + (0, 0, 2.4)), 1))[:3]
        d = np.linalg.norm(np.array(want) - c, axis=1)
        assert d.min() < 0.8
        found.append(int(d.argmin()))
    assert sorted(found) == list(range(7))


@pytest.mark.parametrize("plated", [True, False])
def test_plugs_laid_out_for_printing_are_not_saved_places(plated):
    plug = frustum(4.45, 5.35, 4.8)
    meta = {"item": 1, "placed": np.eye(4).ravel().tolist(), **({"plate": 1} if plated else {})}
    body = tm.creation.icosphere(4, 20).apply_translation((0, 0, 20))
    parts = [part(body, "body", item=0, placed=np.eye(4).ravel().tolist(), plate=1), *(part(plug, "ball", grid(i), **meta) for i in range(4))]
    for q in asm.assemble(parts, None, True, True, 120).placements[1:]:
        assert q.basis not in (asm.SAVED, asm.MATCHED, asm.CONNECTOR)
        assert q.basis == asm.UNPLACED and np.allclose(q.matrix, np.eye(4)), "it stays where the file has it"


def test_other_places_move_along_with_their_group():
    """'Next place' moves a part by a motion in the frame of its group, so that motion turns with the group."""
    result = [asm.Placement(np.eye(4)) for _ in range(3)]
    groups = asm._Groups(3)

    def mark(i, basis, c, why="", others=()):
        result[i].basis, result[i].confidence, result[i].reason, result[i].others = basis, c, why, list(others)
    mark(0, asm.KEPT, 1.0)
    step = tm.transformations.translation_matrix((10, 0, 0))
    first, second = (Fit(m, *[0.0] * (len(Fit.__dataclass_fields__) - 1 - sum(k in Fit.__dataclass_fields__ for k in ("notes",)))) for m in
                     (np.eye(4), tm.transformations.rotation_matrix(np.pi / 2, (0, 0, 1))))
    asm._accept(groups, 0, 1, first, 0.9, "", [(step, 0.5)], mark, result, asm.MATCHED)
    asm._accept(groups, 2, 0, second, 0.9, "", [], mark, result, asm.MATCHED)
    assert np.allclose(result[1].others[0][0][:3, 3], (0, 10, 0))


def test_two_equal_halves_still_meet_at_their_flat_side():
    ball, big = tm.creation.icosphere(4, 16), tm.creation.box((99, 99, 99)).apply_translation((0, 0, 49.5))
    half = tm.boolean.intersection([ball, big])
    got = asm.assemble([part(half, "a"), part(half, "b", (60, 0, 0))], None, True, True, 120).placements
    assert got[1].basis == asm.MATCHED and got[1].confidence >= asm.SURE


def test_a_guess_is_the_guess_of_the_smaller_side():
    result = [asm.Placement(np.eye(4)) for _ in range(3)]
    groups = asm._Groups(3)

    def mark(i, basis, c, why="", others=()):
        result[i].basis, result[i].confidence, result[i].reason, result[i].others = basis, c, why, list(others)
    mark(0, asm.KEPT, 1.0)
    mark(1, asm.KEPT, 1.0)
    fit = Fit(np.eye(4), *[0.0] * (len(Fit.__dataclass_fields__) - 2))
    asm._accept(groups, 1, 2, fit, 0.9, "", [], mark, result, asm.MATCHED)
    step = tm.transformations.translation_matrix((10, 0, 0))
    asm._accept(groups, 0, 1, fit, 0.5, "why", [(step, 0.4)], mark, result, asm.UNCERTAIN, True)
    assert [r.basis for r in result] == [asm.UNCERTAIN, asm.KEPT, asm.MATCHED]
    assert np.allclose(result[0].others[0][0][:3, 3], (-10, 0, 0))
