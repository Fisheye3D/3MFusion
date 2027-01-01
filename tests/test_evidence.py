"""The assembly engine's sources of evidence: equal triangles, outlines, settling, and the rules around them."""
import sys
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import models  # noqa: E402
from assembly_models import body, turn  # noqa: E402

from threemfusion.geometry import assemble as asm  # noqa: E402
from threemfusion.geometry import exact, seams  # noqa: E402
from threemfusion.geometry.register import Piece  # noqa: E402
from threemfusion.geometry.relax import relax  # noqa: E402


@pytest.fixture(scope="module")
def cases():
    want = {"2-wavy-exact", "2-flat-gap", "2-wavy-gap", "5-wavy-gap", "coordinates-kept", "two-equal-holes", "missing-part", "lid"}
    return {c.name: c for c in (make() for make in models.all_cases(1)) if c.name in want}


def off(case, r, i, j=0):
    """How far part i lies from its true place, seen from part j, in mm."""
    have = np.linalg.inv(r.placements[j].matrix) @ r.placements[i].matrix
    want = np.linalg.inv(case.truth[j]) @ case.truth[i]
    p = case.parts[i].vertices
    return float(np.linalg.norm(p @ (have - want)[:3, :3].T + (have - want)[:3, 3], axis=1).max())


def test_equal_triangles_give_the_motion_exactly(cases):
    c = cases["2-wavy-exact"]
    got = exact.common(*(x for p in c.parts for x in (p.vertices, p.faces)))
    m, _, count, error, _ = got[0]
    want = np.linalg.inv(c.truth[0]) @ c.truth[1]
    assert count > 20 and error < 0.01 and np.abs(m @ np.r_[c.parts[1].vertices[0], 1] - want @ np.r_[c.parts[1].vertices[0], 1]).max() < 0.05


def test_outlines_find_a_flat_cut_with_a_gap(cases):
    c = cases["2-flat-gap"]
    a, b = (Piece(p.vertices, p.faces) for p in c.parts)
    centre = (b.lo + b.hi) / 2
    got = seams.matches(a.outline, b.outline, 24, float(np.linalg.norm(b.hi - b.lo) / 2), centre)
    want = np.linalg.inv(c.truth[0]) @ c.truth[1]
    assert min(np.linalg.norm((m - want)[:3, :3] @ centre + (m - want)[:3, 3]) for m, _ in got[:3]) < 1.0


@pytest.mark.parametrize("name", ["2-flat-gap", "2-wavy-gap", "5-wavy-gap"])
def test_cut_parts_come_back_to_their_place(cases, name):
    c = cases[name]
    before = [p.vertices.copy() for p in c.parts]
    r = asm.assemble(c.parts, budget=1800)
    assert len({p.group for p in r.placements}) == 1
    assert max(off(c, r, i) for i in range(1, len(c.parts))) < 1.5
    for p, m in zip(r.placements, before):
        assert np.allclose(p.matrix[:3, :3] @ p.matrix[:3, :3].T, np.eye(3), atol=1e-9) and np.linalg.det(p.matrix[:3, :3]) > 0      # no scale, no mirror
    assert all(np.array_equal(p.vertices, m) for p, m in zip(c.parts, before))
    assert all(p.evidence for p in r.placements if p.basis == asm.MATCHED)              # the reason for each place is kept


def test_files_that_kept_their_coordinates(cases):
    c = cases["coordinates-kept"]
    r = asm.assemble(c.parts, budget=1800)
    assert len({p.group for p in r.placements}) == 1 and max(off(c, r, i) for i in range(len(c.parts))) < 2


def test_equal_holes_and_a_lid_that_can_turn_are_never_certain(cases):
    for name in ("two-equal-holes", "lid"):
        r = asm.assemble(cases[name].parts, budget=1800)
        assert r.placements[1].basis == asm.UNCERTAIN and r.placements[1].others, name


def test_a_part_whose_neighbour_is_missing_is_not_forced(cases):
    c = cases["missing-part"]
    r = asm.assemble(c.parts, budget=1800)
    for i, p in enumerate(r.placements):
        assert p.basis != asm.MATCHED or off(c, r, i, next(j for j in range(len(c.parts)) if j != i and r.placements[j].group == p.group)) < 2


def test_joints_settle_together():
    """A row of blocks with a small error at each joint closes up again, and the first one stays."""
    pegs = [m3.Manifold.cube((20, 20, 20)).translate((20 * i, 0, 0)) + m3.Manifold.cube((5, 8, 6)).translate((20 * i + 20, 6, 7)) -
            m3.Manifold.cube((5, 8, 6)).translate((20 * i, 6, 7)) for i in range(4)]
    parts = [body(p, "Block") for p in pegs]
    shapes = {i: asm.Shape([Piece(p.vertices, p.faces)]) for i, p in enumerate(parts)}
    wrong = {i: turn((0, 0, 1), 0.3 * i, (0.15 * i, 0.1 * i, 0)) for i in range(4)}
    got = relax(shapes, wrong, {i: i for i in range(4)})
    was, now = (max(np.abs((np.linalg.inv(m[0]) @ m[i] - np.eye(4))[:3] @ np.r_[parts[i].vertices.mean(0), 1]).max() for i in range(1, 4)) for m in (wrong, got))
    assert now < 0.3 * was


def test_every_decision_is_written_down(cases):
    r = asm.assemble([*cases["2-wavy-gap"].parts, body(m3.Manifold.cube((16, 12, 9)), "Stranger")], budget=1800)
    assert any(x.startswith("Taken: ") and "confidence" in x and "because" in x for x in r.journal)
    assert r.placements[2].basis != asm.MATCHED and r.placements[2].reason


def test_a_loose_plug_does_not_keep_a_larger_joint_apart():
    """The loose plug is a copy of the peg of the large part and fits the hole just as well."""
    rng = np.random.default_rng(3)
    s = models.housing(rng)
    low, high = (models.pieces_of(p)[0] for p in models.cut(rng, s, 2, 0.0, 0.0, True))
    lo, hi = (low, high) if low.bounding_box()[2] < high.bounding_box()[2] else (high, low)
    middle = np.array((lo.minkowski_sum(m3.Manifold.cube((.02, .02, .02), True)) ^ hi).bounding_box()).reshape(2, 3).mean(0)
    peg = m3.Manifold.cube((9, 7, 11), True).translate(middle)
    hole = m3.Manifold.cube((9.2, 7.2, 11.2), True).translate(middle)
    a, b = lo - hole, hi + peg
    plug = max((peg - hi).decompose(), key=lambda p: p.volume())
    case = models.case("plug", "D", [a, b], "exact", 1, decoys=[plug])
    r = asm.assemble(case.parts, budget=1800)
    assert r.placements[0].group == r.placements[1].group and off(case, r, 1) < 1.0
