"""The search for places in compiled code: it must find the known place, and agree with plain geometry."""
import numpy as np
import pytest

from assembly_models import figure, scatter, tower
from threemfusion.geometry import contact
from threemfusion.geometry.assemble import _looks_same, _Pieces, _shift
from threemfusion.geometry.register import Piece, Shape


def box(lo, hi):
    import trimesh
    m = trimesh.creation.box(bounds=[lo, hi])
    return Shape([Piece(np.array(m.vertices), np.array(m.faces))])


def test_the_grid_knows_the_distance_and_the_side():
    s = box((-10, -8, -6), (10, 8, 6))
    f = contact.Field(s, 0.5)
    rng = np.random.default_rng(1)
    p = rng.uniform((-10.9, -8.9, -6.9), (10.9, 8.9, 6.9), (3000, 3))
    q = np.abs(p) - (10, 8, 6)
    true = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    got = np.array([contact._look(*f.args, *x)[0] for x in p])
    near = np.abs(true) < 0.8
    # A cell on a sharp edge can take the side of the wrong face. The grid only preselects places, so a few may be off.
    assert near.sum() > 300 and np.percentile(np.abs(got[near] - true[near]), 99) < 0.45
    assert (got[true < -1.5] < 0).all()         # deep inside still counts as inside


@pytest.mark.parametrize("model", [tower, figure])
def test_the_true_place_is_among_the_first(model):
    parts = model()
    pc = _Pieces(parts)
    pc.prepare(range(len(parts)))
    for k in [i for i, p in enumerate(parts) if p.name.startswith("Block")]:        # the limbs touch nothing
        fixed, moving = pc.group({i: np.eye(4) for i in range(len(parts)) if i != k}), pc.shape(k)
        s, m = contact.places(fixed, moving)
        assert len(s) and (np.diff(s) <= 1e-9).all()
        assert any(_shift(q, np.eye(4), moving) < 1 or _looks_same(q, np.eye(4), moving) for q in m[:3]), parts[k].name


def test_one_search_over_all_parts_names_the_right_neighbour():
    parts = tower()
    pc = _Pieces(parts)
    pc.prepare(range(len(parts)))
    shapes = {i: pc.shape(i) for i in range(len(parts))}
    scene = contact.Scene(shapes)
    k = min(shapes, key=lambda i: shapes[i].area)
    found = scene.places(shapes[k], {k})
    assert found and all(q != k for q, _, _ in found)
    q, _, m = found[0]
    assert (shapes[q].lo < shapes[k].hi + 1).all() and (shapes[q].hi > shapes[k].lo - 1).all()      # it touches that part
    assert any(q == a and (_shift(x, np.eye(4), shapes[k]) < 1 or _looks_same(x, np.eye(4), shapes[k])) for a, _, x in found[:20])


def test_a_snug_place_without_an_outline_is_only_a_guess():
    """A wedge lies snugly in a wide groove, but neither its outline nor most of its surface is held there."""
    import manifold3d as m3
    from assembly_models import body
    from threemfusion.geometry import assemble as asm
    groove = m3.Manifold.cylinder(80, 9, 9, 64).rotate((90, 0, 0)).translate((0, 40, 12))
    block = m3.Manifold.cube((60, 60, 20), True) - groove
    rod = m3.Manifold.cylinder(30, 9, 9, 64).rotate((90, 0, 0)).translate((0, 15, 12))
    r = asm.assemble([body(block, "Block"), body(rod, "Rod", 1)], use_saved=False)
    assert asm.MATCHED not in {p.basis for p in r.placements}
