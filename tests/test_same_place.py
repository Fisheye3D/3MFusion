"""Two nearly equal parts in one place have no surface inside each other. It must be noticed all the same."""
import numpy as np
import trimesh

from threemfusion.geometry import assemble as asm
from threemfusion.model import Part


def part(name, mesh):
    return Part(name=name, vertices=np.array(mesh.vertices), faces=np.array(mesh.faces))


def disc(radius):
    return trimesh.creation.cylinder(radius, 3, sections=64)


def panel(holes):
    out = trimesh.creation.box([60, 30, 6])
    cut = [disc(5.08).apply_translation([x, 0, 1.6]) for x in holes]
    return trimesh.boolean.difference([out, *cut], engine="manifold")


def test_two_discs_in_one_hole_collide():
    parts = [part("a", disc(5.0)), part("b", disc(4.96))]
    pieces = asm._Pieces(parts)
    found = asm.contacts(parts, {0: np.eye(4), 1: np.eye(4)}, pieces, exact=True)
    assert found[0, 1].overlap > 200


def test_each_disc_gets_its_own_hole():
    parts = [part("panel", panel((-15, 12))), part("a", disc(5.0).apply_translation([100, 0, 0])), part("b", disc(4.96).apply_translation([0, 90, 0]))]
    r = asm.assemble(parts, budget=1800)
    x = sorted((np.linalg.inv(r.placements[0].matrix) @ q.matrix @ np.r_[p.vertices.mean(0), 1])[0] for p, q in zip(parts[1:], r.placements[1:]))
    assert len({q.group for q in r.placements}) == 1 and abs(x[0] + 15) < 0.5 and abs(x[1] - 12) < 0.5


def test_a_spare_part_does_not_go_where_its_twin_is():
    """The spare one has a nick, so it is not an equal part, but its cut face has the very same triangles."""
    ball = trimesh.creation.icosphere(4, 20)
    knife = trimesh.creation.icosphere(3, 14).apply_translation([0, 0, 22])
    body = trimesh.boolean.difference([ball, knife], engine="manifold")
    cap = trimesh.boolean.intersection([ball, knife], engine="manifold")
    spare = trimesh.boolean.difference([cap, trimesh.creation.box([2, 2, 2]).apply_translation([0, 0, 20])], engine="manifold")
    parts = [part("body", body), part("cap", cap.apply_translation([60, 0, 0])), part("spare", spare.apply_translation([0, 70, 5]))]
    r = asm.assemble(parts, budget=1800)
    at = [np.linalg.inv(r.placements[0].matrix) @ q.matrix @ np.r_[p.vertices.mean(0), 1] for p, q in zip(parts, r.placements)]
    apart = r.placements[1].group != r.placements[2].group
    assert apart or np.linalg.norm(at[1] - at[2]) > 5
