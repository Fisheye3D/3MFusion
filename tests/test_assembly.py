"""Putting split models back together: positions, matching, ways in, making room, export."""
import numpy as np
import pytest
from assembly_models import (ball_in_cup, bambu_file, body, caged, error, face_with_eyes, figure, hooked, pegged, plug_and_sleeve, scatter,
                             torn_block, tower, turn, two_square_pegs)
from fixtures import PALETTE

import manifold3d as m3
from threemfusion.app import assembly_ops as ao
from threemfusion.geometry import assemble as asm
from threemfusion.geometry.insertion import Paths, plan
from threemfusion.geometry.solid import make_solid
from threemfusion.geometry.relief import MIN_WALL
from threemfusion.io.project import load_project, save_project
from threemfusion.io.read_mesh import read_any
from threemfusion.io.write import write_3mf
from threemfusion.model import Document

quiet = (lambda f, m="": None, lambda: False)


def volume(p):
    return make_solid(p.vertices, p.faces)[0].volume()


def matrices(r):
    return [q.matrix for q in r.placements]


# Positions the file keeps ------------------------------------------------------
def plates(parts):
    return [turn((0, 0, 1), 25 * k, (60 * k, 5, 0)) for k in range(len(parts))]


def test_assembly_view_of_the_slicer_is_used(tmp_path):
    parts = tower()
    view = turn((1, 2, 0), 33, (100, 50, 7))
    f = bambu_file(tmp_path / "a.3mf", parts, plates(parts), [view] * 5)
    d = read_any(f)
    assert [p.name for p in d.parts] == [p.name for p in parts]
    r = asm.assemble(d.parts, budget=0)                     # no time for matching: the file alone must do
    assert {q.basis for q in r.placements} == {asm.SAVED} and len({q.group for q in r.placements}) == 1
    assert error(d.parts, matrices(r), plates(parts)) < 1e-3
    assert [d.palette[p.color].rgb for p in d.parts] == [PALETTE[p.color].rgb for p in parts]


@pytest.mark.parametrize("right", [0, 1])
def test_a_rough_assembly_view_tells_where_to_look(tmp_path, right):
    """The view shows the parts pulled apart by a few millimetres, as some files do. Two pockets fit one plug
    equally well, and only the view tells which one is meant."""
    def corner(h, x, y):                            # fits in one turn only
        return (m3.Manifold.cube((14, 14, h)) - m3.Manifold.cube((8, 9, 3 * h)).translate((6, 5, -h))).translate((x, y, 0))
    def shapes(h):
        yield m3.Manifold.cylinder(h, 8, 8, 64).translate((30, 15, 0)) + m3.Manifold.cube((12, 5, h)).translate((30, 12, 0))
        yield m3.Manifold.cube((18, 9, h)).translate((55, 10, 0)) + m3.Manifold.cube((5, 14, h)).translate((55, 10, 0))
        yield m3.Manifold.cylinder(h, 9, 9, 3).translate((33, 42, 0)) + m3.Manifold.cube((10, 4, h)).translate((33, 46, 0))
        yield m3.Manifold.cube((20, 7, h)).translate((54, 40, 0)) + m3.Manifold.cube((6, 12, h)).translate((66, 40, 0))
    spots = (4, 24), (84, 24)
    plate = m3.Manifold.cube((104, 62, 14)).translate((0, 0, -6))
    for x in (*shapes(20), *(corner(20, *q) for q in spots)):
        plate -= x
    parts = [body(plate, "Board"), *(body(x, "Plug %d" % i, 1) for i, x in enumerate(shapes(12))), body(corner(12, *spots[right]), "Corner", 2)]
    view = turn((1, 2, 0), 33, (100, 50, 7))
    apart = [np.eye(4)] + [turn((0, 0, 1), 0, (1.5, -1, 7 + k)) for k in range(5)]
    d = read_any(bambu_file(tmp_path / "a.3mf", parts, plates(parts), [view @ m for m in apart]))
    r = asm.assemble(d.parts)
    assert error(d.parts, matrices(r), plates(parts)) < 0.2
    assert any("close by" in x for x in r.journal)


def test_a_saved_place_that_cuts_in_a_little_is_kept_as_a_guess():
    """A shoe: every other part is where the file has it, and 5 % of the shoe stands in the leg."""
    parts = tower()
    top = max(p.vertices[:, 2].max() for p in parts)
    high = max(parts, key=lambda p: p.vertices[:, 2].max())
    x, y = high.vertices[high.vertices[:, 2] > top - 1e-3][:, :2].mean(0)

    def run(deep):                                  # the stud has no hole to go into
        stud = m3.Manifold.cube((4, 4, deep + 1), True).translate((0, 0, (1 - deep) / 2))
        every = [*parts, body((m3.Manifold.cube((8, 8, 8), True).translate((0, 0, 4)) + stud).translate((x, y, top)), "Shoe", 2)]
        out = []
        for k, p in enumerate(every):               # laid out on the plate, and the original coordinates stored
            m = turn((0, 0, 1), 25 * k, (70 * k, 5, 0))
            c = p.vertices.mean(0)
            q = p.moved(turn((0, 0, 1), 0, -c)).moved(m)
            q.transform = m
            q.metadata = {**p.metadata, "source_offset": tuple(c), "placed": m}
            out.append(q)
        return asm.assemble(out)
    r = run(2)                                      # 6 % of it
    assert r.placements[-1].basis == asm.UNCERTAIN and r.placements[-1].group == r.placements[0].group
    assert "cuts into" in r.placements[-1].reason
    r = run(6)                                      # 16 %: that is no fit at all
    assert r.placements[-1].basis != asm.MATCHED and "cuts into its neighbour a little" not in r.placements[-1].reason


def test_a_joint_with_a_plug_in_both_halves_closes():
    """An arm and a hand with a hole each, deeper than half a plug, and two equal plugs. With a plug at the bottom of both holes the
    joint cannot close, so one has to go out again. Seen on a real figure, whose hands stayed apart from it."""
    def half(w, d, up, h):
        s = m3.Manifold.cylinder(h, w, 0.8 * w, 48).scale((1, d, 1)) + m3.Manifold.cube((w * 0.7, 5, h)).translate((w * 0.4, 2, 0))
        return (s if up else s.mirror((0, 0, 1))) - m3.Manifold.cube((12.4, 7.3, 19), True)
    plug = m3.Manifold.cube((12.2, 7.1, 13), True)
    hand = half(13, 0.8, True, 18) + m3.Manifold.sphere(8, 32).translate((-5, 4, 17))
    parts, used = scatter([body(half(17, 0.9, False, 30), "Arm"), body(hand, "Hand", 1), body(plug, "Plug 1", 2), body(plug, "Plug 2", 2)])
    r = asm.assemble(parts)
    arm, q = r.placements[:2]
    assert arm.group == q.group and asm.UNCERTAIN in (arm.basis, q.basis), r.journal
    # The plug goes in turned by half a turn as well, so the right way round is either shown or offered as the next place.
    ways = [(arm.matrix, q.matrix), *((m @ arm.matrix, q.matrix) for m, _ in arm.others), *((arm.matrix, m @ q.matrix) for m, _ in q.others)]
    assert min(error(parts[:2], w, used[:2]) for w in ways) < 0.6


def test_loose_pins_are_not_joined_to_each_other():
    """Two equal round pins lie flat end to end, with the same triangles on both faces. That was called certain. And pins that
    found no hole were called second copies of a part in the figure, although none of them was in it."""
    pin = m3.Manifold.cylinder(34, 9, 9, 48)
    block = m3.Manifold.cube((60, 50, 40), True)
    top = m3.Manifold.cube((60, 50, 30), True) + m3.Manifold.cube((20, 14, 12), True).translate((9, 5, -18))
    base = block - m3.Manifold.cube((20.2, 14.2, 12.2), True).translate((9, 5, 17))
    parts, _ = scatter([body(base, "Base"), body(top, "Top", 1), body(pin, "Pin_L", 2), body(pin, "Pin_R", 2)])
    r = asm.assemble(parts)
    a, b, p, q = r.placements
    assert a.group == b.group
    assert p.basis == q.basis == asm.UNPLACED and p.group != q.group, r.journal
    assert asm.SPARE not in (p.reason, q.reason)


def test_parts_that_float_beside_the_figure_are_a_guess():
    """A cuff with its plug hung in the air beside the figure. Nothing but the file had put it there, and it was called certain."""
    from types import SimpleNamespace as N
    parts = [N(name=str(i), vertices=np.array([[0, 0, float(i)]]), metadata={}, source="a") for i in range(5)]
    pieces = [N(area=a, volume=a) for a in (100, 90, 80, 20, 5)]
    def run(joined):
        res = [N(basis=b, group=0, reason="", others=[], partners=[1], matrix=np.eye(4), evidence=[], confidence=1.0)
               for b in (asm.MATCHED, asm.MATCHED, asm.SAVED, asm.KEPT, asm.MATCHED)]
        def mark(i, basis, conf, reason="", others=()):
            res[i].basis, res[i].confidence, res[i].reason = basis, conf, reason
        asm._stand_alone(parts, range(5), res, pieces, {k: N(area=20.0, overlap=0.0) for k in joined}, mark)
        return [r.basis for r in res]
    body = [(0, 1), (1, 2), (3, 4)]
    assert run(body) == [asm.MATCHED, asm.MATCHED, asm.SAVED, asm.UNCERTAIN, asm.UNCERTAIN]
    assert run([*body, (2, 3)]) == [asm.MATCHED, asm.MATCHED, asm.SAVED, asm.KEPT, asm.MATCHED]


def test_components_of_one_object_keep_their_places(tmp_path):
    parts = tower()[:3]
    write_3mf(parts, PALETTE, tmp_path / "c.3mf", assembled=True)
    d = read_any(tmp_path / "c.3mf")
    r = asm.assemble(d.parts, budget=0)
    assert all(q.basis == asm.SAVED for q in r.placements)
    assert error(d.parts, matrices(r), [np.eye(4)] * 3) < 1e-3


def test_nested_components_and_units(tmp_path):
    """Two levels of components with a turn on each, in inches."""
    a, b = torn_block()
    from assembly_models import _mesh, _t
    import zipfile
    k = 1 / 25.4
    for p in (a, b):
        p.vertices = p.vertices * k
    inner, outer, item = turn((0, 0, 1), 30, (1, 0, 0)), turn((1, 0, 0), 40, (0, 2, 0)), turn((0, 1, 0), 10, (3, 3, 0))
    model = ('<?xml version="1.0"?><model unit="inch" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
             '<object id="1">%s</object><object id="2">%s</object>'
             '<object id="3"><components><component objectid="2" transform="%s"/></components></object>'
             '<object id="4"><components><component objectid="1" transform="%s"/><component objectid="3" transform="%s"/></components></object>'
             '</resources><build><item objectid="4" transform="%s"/></build></model>'
             % (_mesh(a), _mesh(b), _t(inner), _t(outer @ inner), _t(outer), _t(item)))
    with zipfile.ZipFile(tmp_path / "n.3mf", "w") as z:
        z.writestr("3D/3dmodel.model", model)
    d = read_any(tmp_path / "n.3mf")
    assert len(d.parts) == 2 and np.allclose(np.sort(np.ptp(d.parts[0].bounds(), 0)), np.sort(np.ptp(d.parts[0].bounds(), 0)))
    assert abs(sum(volume(p) for p in d.parts) - 40 * 28 * 24) < 1
    r = asm.assemble(d.parts, budget=0)
    assert all(q.basis == asm.SAVED for q in r.placements)
    assert max(np.abs(m - np.eye(4)).max() for m in matrices(r)) < 1e-3
    assert r.placements[0].area > 1000 and r.placements[0].overlap < 1


def test_wrong_saved_position_is_not_trusted(tmp_path):
    """One part is stored inside another. The others are used, that one is matched by shape."""
    parts = tower()
    down = turn((0, 0, 1), 0, (0, 0, -24))
    parts[4] = parts[4].moved(down)
    d = read_any(bambu_file(tmp_path / "w.3mf", parts, plates(parts), [np.eye(4)] * 5))
    r = asm.assemble(d.parts, budget=1800)
    assert [q.basis for q in r.placements[:4]] == [asm.SAVED] * 4
    assert r.placements[4].basis == asm.MATCHED
    truth = plates(parts)
    truth[4] = truth[4] @ down
    assert error(d.parts, matrices(r), truth) < 0.1
    assert any("Block 5" in n for n in r.notes)


def test_a_part_laid_out_beside_the_others_finds_its_place(tmp_path):
    """Four parts are saved together, the fifth beside them for printing."""
    parts = tower()
    aside = turn((0, 1, 0), 90, (90, 0, 0))
    parts[4] = parts[4].moved(aside)
    d = read_any(bambu_file(tmp_path / "l.3mf", parts, plates(parts), [np.eye(4)] * 5))
    r = asm.assemble(d.parts, budget=1800)
    assert not any("stopped after" in n for n in r.notes)        # otherwise the time was short, not the search wrong
    assert [q.basis for q in r.placements] == [asm.SAVED] * 4 + [asm.MATCHED]
    truth = plates(parts)
    truth[4] = truth[4] @ aside
    assert error(d.parts, matrices(r), truth) < 0.1
    assert any("lays some parts out" in n for n in r.notes)


def test_a_part_that_floats_beside_the_others_stays_there(tmp_path):
    """Nothing fits it better, so the place in the file is the best that is known."""
    parts = [*tower()[:3], body(m3.Manifold.sphere(6, 32), "Moon").moved(turn((0, 0, 1), 0, (45, 5, 30)))]
    d = read_any(bambu_file(tmp_path / "m.3mf", parts, plates(parts), [np.eye(4)] * 4))
    r = asm.assemble(d.parts, budget=1800)
    assert [q.basis for q in r.placements] == [asm.SAVED] * 3 + [asm.UNCERTAIN]        # it stays, and nothing confirms it
    assert error(d.parts, matrices(r), plates(parts)) < 1e-3


def test_plate_layout_is_not_mistaken_for_an_assembly(tmp_path):
    parts = tower()[:2]
    d = read_any(bambu_file(tmp_path / "p.3mf", parts, plates(parts)))
    r = asm.assemble(d.parts, budget=0, search_free=False)
    assert asm.SAVED not in {q.basis for q in r.placements}


# Matching by shape ---------------------------------------------------------------
@pytest.mark.parametrize("model", [torn_block, ball_in_cup, pegged])
def test_two_parts_in_any_orientation(model):
    parts, truth = scatter(model())
    r = asm.assemble(parts, use_saved=False)
    assert r.placements[1].basis == asm.MATCHED and r.placements[1].confidence >= asm.SURE
    assert error(parts, matrices(r), truth) < 0.15
    assert r.placements[1].overlap < 3


@pytest.fixture(scope="module")
def chain():
    """Five loose blocks, put together once for several tests."""
    parts, truth = scatter(tower(), 5)
    return parts, truth, ao.auto_assemble(parts, list(range(5)), True, True, 600, *quiet)


def test_long_chain_does_not_drift(chain):
    parts, truth, o = chain
    note = [p.metadata["placement"] for p in o.parts]
    assert len({q["group"] for q in note}) == 1 and all(q["status"] in (asm.MATCHED, asm.KEPT) for q in note)
    moved = [q.transform @ np.linalg.inv(p.transform) for p, q in zip(parts, o.parts)]
    assert error(parts, moved, truth) < 0.2
    # the graph of neighbours is the chain, seen the same from both sides
    for i, q in enumerate(note):
        assert sorted(q["neighbors"]) == [parts[k].name for k in (i - 1, i + 1) if 0 <= k < 5]
    assert all(q["overlap"] < 3 for q in note)


def test_equal_parts_may_swap_places():
    parts, _ = scatter(face_with_eyes(), 2)
    r = asm.assemble(parts, use_saved=False)
    head = np.linalg.inv(r.placements[0].matrix)
    at = []
    for i in (1, 2):
        m = head @ r.placements[i].matrix
        at.append((parts[i].vertices @ m[:3, :3].T + m[:3, 3]).mean(0))
    assert sorted(round(p[0]) for p in at) == [-9, 9] and max(abs(p[1]) for p in at) < 0.2
    assert all(q.basis == asm.MATCHED for q in r.placements[1:])


def test_a_tapered_plug_finds_its_sleeve():
    parts, truth = scatter(plug_and_sleeve(), 5)
    r = asm.assemble(parts, use_saved=False)
    assert r.placements[1].basis == asm.MATCHED and r.placements[1].overlap < 0.5
    assert error(parts, matrices(r), truth) < 0.3


@pytest.mark.parametrize("swap", [False, True])
def test_square_pegs_are_certain_and_go_to_their_own_color(swap):
    """A square peg fits its socket in eight ways and can slide a little. That is no reason for doubt."""
    parts, truth = scatter(two_square_pegs(), 4)
    if swap:
        parts[3], parts[4] = parts[4], parts[3]
        truth[3], truth[4] = truth[4], truth[3]
    r = asm.assemble(parts, use_saved=False)
    assert {q.basis for q in r.placements[1:]} == {asm.MATCHED}, [(q.basis, q.reason) for q in r.placements]
    head, back = np.linalg.inv(r.placements[0].matrix), [np.linalg.inv(t) for t in truth]
    for p, q, b in zip(parts, r.placements, back):
        m, c = head @ q.matrix, p.vertices.mean(0)
        assert np.linalg.norm(m[:3, :3] @ c + m[:3, 3] - b[:3, :3] @ c - b[:3, 3]) < 0.6, p.name


def test_a_part_that_belongs_elsewhere_is_not_forced_in():
    stray = body(m3.Manifold.sphere(7, 48), "Stray", 2)
    parts, _ = scatter([*torn_block(), stray], 3)
    r = asm.assemble(parts, use_saved=False)
    assert r.placements[1].basis == asm.MATCHED
    q = r.placements[2]
    assert q.basis in (asm.UNPLACED, asm.UNCERTAIN) and q.confidence < asm.SURE and q.reason


def test_a_part_may_not_swallow_a_small_one():
    """The ball touches nothing and lies deep inside the place of the second half."""
    a, b = torn_block()
    c = b.vertices.mean(0)
    ball = body(m3.Manifold.sphere(1.5, 32).translate(tuple(c)), "Ball")
    pieces = asm._Pieces([a, b, ball])
    eye, every = np.eye(4), asm.rotations(2300)
    free = asm.match(pieces.group({0: eye}), pieces.shape(1), every, False)
    taken = asm.match(pieces.group({0: eye, 2: eye}), pieces.shape(1), every, False)
    assert free[0][1] >= asm.SURE and np.abs(free[0][0].matrix - eye).max() < 0.1
    there = [x for x in taken if np.abs(x[0].matrix - eye).max() < 0.5]
    assert all(x[0].overlap > 5 and x[1] < asm.SURE for x in there)


def test_flat_cut_without_features_is_reported_as_uncertain():
    """Two plain cubes fit face to face in many ways. That must be said."""
    parts = [body(m3.Manifold.cube((20, 20, 20)), "A"), body(m3.Manifold.cube((20, 20, 20)).translate((40, 0, 0)), "B")]
    r = asm.assemble(parts, use_saved=False)
    q = r.placements[1]
    assert q.basis != asm.MATCHED and q.confidence < asm.SURE and q.reason


def test_connector_holes_of_a_cut_tool():
    parts, truth = scatter(pegged(), 4)
    for p, side, m in zip(parts, "AB", truth):
        c = [m @ turn((0, 0, 1), 0, at) for at in ((9, 8, 8), (31, 17, 8))]
        p.metadata["connectors"] = {"Connector-%d_%s" % (k + 1, side): x.ravel().tolist() for k, x in enumerate(c)}
    f = asm.connector_fit(parts, [1], [0])
    assert error(parts, [np.eye(4), f.matrix], truth) < 1e-6
    r = asm.assemble(parts, use_saved=False, search_free=False, budget=0)
    assert r.placements[1].basis == asm.CONNECTOR


def test_snap_settles_a_nearly_placed_part():
    a, b = torn_block()
    o = ao.fit([a, b.moved(turn((1, 1, 0), 2, (0.6, -0.4, 0.8)))], [1], [0], "snap", *quiet)
    assert np.abs(o.parts[1].vertices - b.vertices).max() < 0.15


def test_other_places_can_be_visited_and_come_back():
    a, b = body(m3.Manifold.cube((20, 20, 20)), "A"), body(m3.Manifold.cube((20, 20, 20)).translate((40, 3, 0)), "B")
    o = ao.fit([a, b], [1], [0], "match", *quiet)
    n = len(o.parts[1].metadata["placement"]["others"])
    assert n >= 1
    parts = o.parts
    for _ in range(n + 1):
        parts = ao.next_place(parts, [1])
    assert np.abs(parts[1].vertices - o.parts[1].vertices).max() < 1e-6


def test_search_can_be_cancelled():
    from threemfusion.geometry.implicit import Cancelled
    parts, _ = scatter(torn_block())
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3
    with pytest.raises(Cancelled):
        asm.assemble(parts, use_saved=False, cancelled=stop)


# Ways in ---------------------------------------------------------------------------
def order(parts):
    return plan(Paths(parts, {i: np.eye(4) for i in range(len(parts))}))


def test_straight_way_in():
    p = order(pegged())
    s = p.steps[0]
    assert s.free and abs(abs(s.direction[2]) - 1) < 1e-6
    assert s.distance > 4.9


def test_sideways_way_in():
    """A drawer that only leaves to the left."""
    drawer = m3.Manifold.cube((20, 10, 6)).translate((0, 5, 5))
    house = m3.Manifold.cube((26, 20, 16)) - drawer
    p = order([body(house, "House"), body(drawer, "Drawer")])
    assert p.steps[0].free and np.allclose(p.steps[0].direction, (1, 0, 0), atol=0.05)


def test_order_respects_what_covers_what():
    """The lid must go on last."""
    box = m3.Manifold.cube((30, 30, 20)) - m3.Manifold.cube((20, 20, 20)).translate((5, 5, 5))
    core = m3.Manifold.cube((20, 20, 9)).translate((5, 5, 5))
    lid = m3.Manifold.cube((20, 20, 6)).translate((5, 5, 14))
    p = order([body(box, "Box"), body(lid, "Lid"), body(core, "Core")])
    assert p.base == 0 and [s.rows for s in p.steps] == [[2], [1]] and all(s.free for s in p.steps)


def test_trapped_part_names_what_holds_it():
    p = order(caged())
    s = p.steps[0]
    assert not s.free and not s.press and list(s.blockers) == [0] and s.tried >= 6


# Making room -----------------------------------------------------------------------
def test_hidden_relief_frees_a_hook_without_a_visible_change(tmp_path):
    parts = hooked()
    keep = [p.vertices.copy() for p in parts]
    c = ao.check(parts, [0, 1], *quiet)
    assert not c.plan.steps[0].free
    o = ao.make_room(parts, [1], "relief", 0.15, 0.15, c, *quiet)
    rec = [r for r in o.records if r.accepted]
    assert rec and all(r.path_free and r.outside_same and r.min_wall > MIN_WALL / 2 for r in rec)       # thinner is refused
    assert abs(sum(volume(p) for p in parts) - sum(volume(p) for p in o.parts) - sum(r.removed for r in rec)) < 1e-3
    assert all(r.removed > 0 and len(r.location) == 3 for r in rec)
    assert ao.check(o.parts, [0, 1], *quiet).plan.steps[0].free
    assert all(np.array_equal(p.vertices, k) for p, k in zip(parts, keep))       # the input is untouched

    # The original survives saving, and comes back in the part's new position.
    m = turn((0, 1, 0), 50, (5, 6, 7))
    i = rec[0].row
    doc = Document([p.moved(m) for p in o.parts], PALETTE)
    save_project(tmp_path / "x.3mfusion", doc, None, [], {})
    q = load_project(tmp_path / "x.3mfusion")[0].parts[i]
    assert q.metadata["changes"][0]["removed"] == pytest.approx(rec[0].removed)
    assert np.allclose(q.restored().vertices, parts[i].moved(m).vertices) and "changes" not in q.restored().metadata


def test_a_visible_obstacle_is_never_cut():
    """The cage around the ball could only be opened from outside."""
    with pytest.raises(ValueError):
        ball, box = m3.Manifold.sphere(10, 64), m3.Manifold.cube((30, 30, 30), True)
        cage = box - m3.Manifold.sphere(10, 64) - m3.Manifold.cylinder(40, 7, 7, 48, True)
        ao.make_room([body(cage, "Cage"), body(ball, "Ball")], [1], "relief", 0.15, 0.15, None, *quiet)


def test_surface_clearance_is_hidden_and_exact_in_depth():
    parts = pegged()
    o = ao.make_room(parts, [1], "surface", 0.3, 0.2, None, *quiet)
    r = o.records[0]
    assert r.accepted and r.outside_same and r.removed > 1
    p = o.parts[1]
    assert np.allclose(p.bounds(), parts[1].bounds(), atol=0.31) and np.allclose(p.bounds()[1], parts[1].bounds()[1], atol=1e-6)
    v = p.vertices[(p.vertices[:, 2] > 4) & (p.vertices[:, 2] < 6)]
    big = v[np.linalg.norm(v[:, :2] - (9, 8), axis=1) < 5]
    assert np.linalg.norm(big[:, :2] - (9, 8), axis=1).max() == pytest.approx(3.8, abs=0.06)      # walls: 0.2
    assert p.vertices[:, 2].min() == pytest.approx(3.3, abs=0.06)                                   # faces: 0.3


# Checking and export ---------------------------------------------------------------
def test_check_finds_a_collision():
    a, b = torn_block()
    c = ao.check([a, b.moved(turn((0, 0, 1), 0, (0, 0, -1.0)))], [0, 1], *quiet)
    assert len(c.collisions) == 1 and len(c.collisions[0][3])
    assert c.collisions[0][2] == pytest.approx(40 * 28, rel=0.2)
    assert "Collisions: 1" in c.text()


def test_assembled_export_keeps_everything(tmp_path, chain):
    parts, _, o = chain
    write_3mf(o.parts, PALETTE, tmp_path / "out.3mf", assembled=True)
    d = read_any(tmp_path / "out.3mf")
    assert [p.name for p in d.parts] == [p.name for p in parts]
    for p, q, s in zip(o.parts, d.parts, parts):
        assert np.abs(p.bounds() - q.bounds()).max() < 1e-3
        assert volume(q) == pytest.approx(volume(s), rel=1e-5)
        assert len(q.faces) == len(s.faces)
        assert d.palette[q.color].rgb == PALETTE[s.color].rgb
    c = ao.check(d.parts, list(range(5)), *quiet)
    assert not c.collisions and len(c.groups) == 1 and all(s.free for s in c.plan.steps)


# Pictures ---------------------------------------------------------------------------
def test_picture_finds_its_side_and_tells_a_wrong_arrangement():
    from threemfusion.geometry.picture import Comparer
    parts = figure()
    probe = object.__new__(Comparer)
    scene = probe.scene(parts, PALETTE)
    d = np.array([0.5, -0.8, 0.33])
    d /= np.linalg.norm(d)
    index, colors, centre, radius = scene
    right = np.cross((0, 0, 1), d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    g = (np.arange(300) + 0.5) / 300 * 2.6 - 1.3
    o = centre + radius * (1.5 * d + g[None, :, None] * right - g[:, None, None] * up)
    _, f = index.cast(o.reshape(-1, 3), -d)
    im = np.where((f >= 0)[:, None], colors[f] * (0.45 + 0.55 * np.abs(index.normals[f] @ d))[:, None], (120, 160, 200)).reshape(300, 300, 3)
    c = Comparer(np.dstack([im, np.full((300, 300), 255)]).astype(np.uint8))
    v = c.find(parts, PALETTE)
    assert v.outline > 0.93 and v.direction @ d > 0.97
    wrong = [*parts[:3], parts[4].moved(turn((0, 0, 1), 0, (0, 0, -10))), parts[3].moved(turn((0, 0, 1), 90, (0, 0, 10))), *parts[5:]]
    assert c.find(wrong, PALETTE, near=v).score < v.score - 0.01


def test_places_found_before_the_time_limit_are_kept(monkeypatch):
    """The clock runs out after the first pair was compared. Its place stays, as a best guess."""
    import types
    parts = pegged() + [body(m3.Manifold.sphere(3, 24).translate((90, 0, 0)), "Ball")]
    now, real = [0.0], asm.confidence

    def confidence(*a):
        c, why = real(*a)
        if c > 0.5:
            now[0] = 101.0
        return min(c, 0.7), why
    monkeypatch.setattr(asm, "confidence", confidence)
    monkeypatch.setattr(asm, "time", types.SimpleNamespace(time=lambda: now[0]))
    r = asm.assemble(parts, use_saved=False, budget=100)
    first, second, ball = r.placements
    assert first.group == second.group != ball.group
    assert asm.UNCERTAIN in (first.basis, second.basis)
    assert any("time limit" in x.reason for x in (first, second)) and "time limit" in ball.reason


# A part the file holds twice -----------------------------------------------------
def groups(r):
    return sorted([[i for i, q in enumerate(r.placements) if q.group == g] for g in {q.group for q in r.placements}], key=len)


def test_a_second_copy_of_a_large_part_stays_out():
    a, b, c = tower()[:3]
    parts, _ = scatter([a, b, c, b])
    r = asm.assemble(parts, use_saved=False, budget=1800)
    alone, figure_ = groups(r)
    assert len(figure_) == 3 and len(alone) == 1 and alone[0] in (1, 3)
    q = r.placements[alone[0]]
    assert q.basis == asm.UNPLACED and q.reason == asm.SPARE
    assert all(r.placements[i].basis in (asm.MATCHED, asm.KEPT) for i in figure_)


def two_files(folder, first, second):
    """Both imported together, so that equal colors are one color."""
    from threemfusion.app.operations import import_files
    files = [bambu_file(folder / n, x, plates(x), [np.eye(4)] * len(x)) for n, x in (("a.3mf", first), ("b.3mf", second))]
    p = import_files([str(f) for f in files], *quiet).parts
    return p[:len(first)] + [q.moved(turn((0, 0, 1), 70, (200, 0, 0))) for q in p[len(first):]]


def test_halves_built_on_two_copies_become_one_figure(tmp_path):
    a, b, c = tower()[:3]
    parts = two_files(tmp_path, [a, b], [b, c])
    r = asm.assemble(parts, budget=1800)
    alone, figure_ = groups(r)
    assert len(figure_) == 3 and len(alone) == 1 and r.placements[alone[0]].reason == asm.SPARE
    fits = asm.contacts(parts, {i: r.placements[i].matrix for i in figure_}, asm._Pieces(parts), exact=True)
    assert sum(f.area > 100 for f in fits.values()) == 2 and all(f.overlap < 1 for f in fits.values())
    assert any("twice" in n for n in r.notes)


def test_two_complete_figures_stay_two(tmp_path):
    parts = two_files(tmp_path, tower()[:3], tower()[:3])
    r = asm.assemble(parts, budget=1800)
    assert groups(r) in ([[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]])
    assert all(q.basis == asm.SAVED for q in r.placements)


def test_a_snug_place_without_an_outline_is_no_proof():
    from dataclasses import replace
    from threemfusion.geometry.register import Fit
    good = Fit(np.eye(4), area=134, share=0.29, gap=0.1, fade=0.1, lock=1, seam=0.6, score=130, spread=0.28)
    assert asm.confidence(good, 0, 460, False)[0] > asm.SURE
    c, why = asm.confidence(replace(good, seam=0.17), 0, 460, False)
    assert asm.LIKELY < c < asm.SURE and "outline" in why
    assert asm.confidence(replace(good, seam=0.0, share=0.8), 0, 160, False)[0] > asm.SURE      # an eye in its socket


@pytest.mark.parametrize("seed", [3, 4])
def test_sections_on_square_plugs_go_together(seed):
    """Seed 3 needs the right turn of a square plug, seed 4 a plug that leaves a hole to the section that belongs there. 0.5.0 failed both."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    from models import plug_cases
    from run import judge
    case = next(m for m in plug_cases(seed) if m.__defaults__[-1] == "plug-3-sections")()
    r = asm.assemble(case.parts, budget=1800)
    assert not any("stopped after" in n for n in r.notes)
    x = judge(case, r)
    assert x["right"] == x["parts"] == 8 and not x["wrong_sure"]


def test_two_plugs_in_one_joint_do_not_block_it(monkeypatch):
    """Each plug may go into either half of a joint. Here both are led into the same joint, as it happened on a Mac with an
    Intel chip. Then no section fits any more until one of the plugs tries the next hole."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    from models import plug_cases
    from run import judge
    from threemfusion.geometry import evidence
    case = next(m for m in plug_cases(3) if m.__defaults__[-1] == "plug-3-sections")()
    owner = next(c for c in vars(evidence).values() if isinstance(c, type) and "places" in vars(c))
    real, plugs = owner.places, {6, 7}
    middle = {k: np.append(case.parts[k].vertices.mean(0), 1) for k in plugs}
    spot = case.truth[6] @ middle[6]
    housed, freed = set(), []

    def places(self, core, at, k, own, *a, **kw):
        """First come the plugs, and they only see the holes of one joint. So the order of the search does not matter."""
        got = real(self, core, at, k, own, *a, **kw)
        if freed or sys._getframe(1).f_code.co_name == "other_hole":
            freed.append(True)
            return got
        for group in (at, own):
            housed.update(plugs & set(group) if len(group) > 1 else ())
        for some, others, moves in ((own, at, True), (at, own, False)):
            if len(some) == 1 and set(some) <= plugs and set(others) - plugs:
                plug, section = next(iter(some)), min(set(others) - plugs)

                def there(f):
                    m = f.matrix if moves else np.linalg.inv(f.matrix)
                    return case.truth[section] @ np.linalg.inv(others[section]) @ m @ some[plug] @ middle[plug]
                return [x for x in got if np.linalg.norm(there(x[0]) - spot) < 6]
        return got if housed == plugs else []
    monkeypatch.setattr(owner, "places", places)
    r = asm.assemble(case.parts, budget=1800)
    x = judge(case, r)
    assert x["right"] == 8 and not x["wrong_sure"]
    assert any(j.startswith("Tried in another hole") for j in r.journal)


def test_of_two_parts_in_one_place_only_one_is_certain():
    from types import SimpleNamespace as N
    pieces = {i: N(volume=1000.0) for i in range(4)}
    result = [N(basis=asm.MATCHED, area=500), N(basis=asm.MATCHED, area=90), N(basis=asm.SAVED, area=10), N(basis=asm.MATCHED, area=300)]
    fits = {(0, 1): N(overlap=200.0), (0, 2): N(overlap=30.0), (2, 3): N(overlap=80.0)}
    assert asm._cutting(fits, result, pieces) == [1, 3]         # less surface holds part 1, and the file itself says where part 2 is
