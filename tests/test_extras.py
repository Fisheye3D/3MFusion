"""Parts that may not belong in the figure: they are marked, never hidden, and a real part is not passed off as one."""
import numpy as np
import pytest
import trimesh as tm

from threemfusion.geometry import assemble as asm
from threemfusion.model import Part


def part(mesh, name, color=0, move=(0, 0, 0)):
    return Part(name, np.asarray(mesh.vertices) + move, np.asarray(mesh.faces), color=color)


def run(parts):
    return asm.assemble(parts, None, True, True, 300).placements


def halves(holes=True):
    """A bumpy block in two halves, with two holes that go 6 mm into both."""
    body = tm.util.concatenate([tm.creation.box((40, 24, 30))])
    body = tm.boolean.union([body, tm.creation.icosphere(3, 11).apply_translation((14, 6, 15)), tm.creation.box((9, 9, 14)).apply_translation((-12, -5, -18))])
    if holes:
        body = tm.boolean.difference([body] + [tm.creation.cylinder(2.1, 12, 48).apply_translation((x, y, 0)) for x, y in ((-11, 4), (9, -6))])
    big = tm.creation.box((99, 99, 99))
    return [tm.boolean.intersection([body, big.copy().apply_translation((0, 0, s * 49.5))]) for s in (1, -1)]


def pin(r=2.0, h=11.6):
    return tm.creation.cylinder(r, h, sections=48)


def test_a_plain_block_has_no_extras():
    a, b = halves(False)
    assert not any(q.extra for q in run([part(a, "top"), part(b, "bottom", move=(60, 0, 0))]))


def test_spare_dowels_and_copies_are_marked_and_kept():
    a, b = halves(False)
    knob = tm.creation.icosphere(2, 6)
    parts = [part(a, "top"), part(b, "bottom"), part(pin(), "dowel", 1, (60, 0, 0)), part(pin(), "thing", 1, (70, 0, 0)), part(knob, "knob", 2, (90, 0, 0))]
    got = run(parts)
    assert len(got) == 5
    for q in got[2:4]:
        assert q.basis != asm.UNPLACED and q.confidence < asm.SURE or q.extra == asm.PIN
    assert not got[4].extra, "a part that is no pin and no copy is not passed off as an extra"


def test_loose_dowels_that_fit_their_holes_are_placed():
    a, b = halves()
    got = run([part(a, "top"), part(b, "bottom"), part(pin(), "dowel 1", 1, (60, 0, 0)), part(pin(), "dowel 2", 1, (70, 0, 0)), part(pin(), "dowel 3", 1, (80, 0, 0))])
    at = [(np.linalg.inv(got[0].matrix) @ q.matrix @ (*m, 1))[:3] for q, m in zip(got[2:], ((60, 0, 0), (70, 0, 0), (80, 0, 0)))]
    there = [min(np.hypot(*(p[:2] - h)) for h in ((-11, 4), (9, -6))) < 0.3 and abs(p[2]) < 0.5 for p in at]
    assert sum(there) == 2
    assert [q.extra for q, t in zip(got[2:], there) if not t][0]


@pytest.mark.parametrize("mesh, yes", [(pin(), True), (tm.creation.box((3, 3, 9)), True), (tm.creation.icosphere(3, 5), False), (tm.creation.cone(4, 16), False),
                                       (tm.creation.torus(8, 3), False), (tm.creation.capsule(20, 4), True), (tm.creation.box((2, 20, 20)), False)])
def test_what_looks_like_a_pin(mesh, yes):
    turn = tm.transformations.random_rotation_matrix(np.array([0.2, 0.5, 0.7]))
    mesh = mesh.copy().apply_transform(turn)
    assert asm._is_pin(asm.Piece(mesh.vertices, mesh.faces)) == yes
