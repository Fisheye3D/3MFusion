"""A file can hold the same thing twice. One version is used, the other is named and kept."""
import numpy as np
import trimesh as tm

from threemfusion.geometry import assemble as asm
from threemfusion.model import Paint, Part


def cut():
    """A bumpy body in three pieces that fit together."""
    body = tm.boolean.union([tm.creation.box((40, 24, 30)), tm.creation.icosphere(3, 11).apply_translation((14, 6, 15)),
                             tm.creation.box((9, 9, 14)).apply_translation((-12, -5, -18)), tm.creation.icosphere(3, 7).apply_translation((-20, 9, 4))])
    big = tm.creation.box((99, 99, 99))
    top = tm.boolean.intersection([body, big.copy().apply_translation((0, 0, 49.5))])
    low = tm.boolean.difference([body, big.copy().apply_translation((0, 0, 49.5))])
    left = tm.boolean.intersection([low, big.copy().apply_translation((-52, 0, 0))])
    return [top, left, tm.boolean.difference([low, big.copy().apply_translation((-52, 0, 0))])]


def part(mesh, name, item, plate="", move=(0, 0, 0), turn=0.0, group=""):
    m = mesh.copy().apply_transform(tm.transformations.rotation_matrix(turn, (0.3, 0.5, 1))).apply_translation(move)
    return Part(name, np.array(m.vertices), np.array(m.faces), group=group or name, source="a.3mf",
                metadata={"item": item, "placed": np.eye(4).ravel().tolist(), "plate": "1", **({"plate_name": plate} if plate else {})})


def run(parts, rows=None):
    return asm.assemble(parts, rows, True, True, 300)


def both(plate="", names=("a", "b", "c"), **more):
    loose = [part(q, n, k, move=(70 * k, 5 * k, 0), turn=0.7 * k) for k, (q, n) in enumerate(zip(cut(), names))]
    return loose + [part(q, n, 9, plate, (0, 200, 0), group="all of it", **more) for q, n in zip(cut(), ("x", "y", "z"))]


def test_a_finished_copy_is_set_aside_and_shows_the_places():
    parts = both()
    r = run(parts)
    assert all(q.version and q.basis == asm.UNPLACED and "already put together" in q.extra for q in r.placements[3:])
    assert all(q.basis == asm.SAVED and not q.extra for q in r.placements[:3])
    where = [q.matrix @ np.append(p.vertices.mean(0), 1) for p, q in zip(parts, r.placements)]
    for i in (1, 2):
        true = np.linalg.norm(parts[3].vertices.mean(0) - parts[3 + i].vertices.mean(0))
        assert abs(np.linalg.norm((where[0] - where[i])[:3]) - true) < 0.1
    assert any("another version" in n for n in r.notes) and any("Choose objects" in n for n in r.notes)


def test_choosing_the_finished_copy_uses_it():
    r = run(both(), [3, 4, 5])
    assert not any(q.version for q in r.placements) and all(r.placements[i].basis in (asm.SAVED, asm.KEPT) for i in (3, 4, 5))


def test_a_second_wheel_in_one_piece_is_no_version():
    """Small, and nothing says that it is another version: then it stays in the game."""
    wheel = [tm.creation.annulus(3, 6, 4), tm.creation.cylinder(3, 9, sections=48)]
    frame = tm.creation.box((80, 40, 30))
    parts = [part(frame, "frame", 0), part(wheel[0], "tyre", 1, move=(90, 0, 0)), part(wheel[1], "hub", 2, move=(120, 0, 0)),
             part(wheel[0], "tyre", 3, move=(90, 60, 0), group="wheel"), part(wheel[1], "hub", 3, move=(90, 60, 0), group="wheel")]
    v = asm.versions.find(parts, range(5), lambda i, j: np.eye(4))
    assert not v.aside
    parts[3].metadata["plate_name"] = parts[4].metadata["plate_name"] = "wheel AMS"
    assert set(asm.versions.find(parts, range(5), lambda i, j: np.eye(4)).aside) == {3, 4}


def test_plates_that_only_differ_in_the_version():
    eye = [tm.creation.icosphere(2, 4), tm.creation.icosphere(2, 2)]
    flat = [tm.creation.icosphere(3, 4.1), tm.creation.icosphere(3, 1.6)]
    body = part(tm.creation.box((40, 30, 50)), "body", 0)
    parts = [body] + [part(q, n, k, plate, (60 * k, 0, 0)) for k, plate, some in ((1, "Eyes AMS", eye), (2, "Eyes NO AMS", flat)) for q, n in zip(some, ("eye", "iris"))]
    v = asm.versions.find(parts, range(5), lambda i, j: None)
    assert set(v.aside) == {1, 2} and "Eyes NO AMS" in v.aside[1]
    for p in parts[1:]:
        p.metadata["plate_name"] = "Eyes"
    assert not asm.versions.find(parts, range(5), lambda i, j: None).aside


def test_an_optional_plate():
    parts = [part(tm.creation.box((40, 30, 50)), "body", 0), part(tm.creation.box((20, 30, 10)), "foot", 1), part(tm.creation.box((60, 30, 5)), "wall mount", 2, "[option] wall")]
    assert set(asm.versions.find(parts, range(3), lambda i, j: None).aside) == {2}
    parts[0].metadata["plate_name"] = parts[1].metadata["plate_name"] = "Option A"
    assert not asm.versions.find(parts, range(3), lambda i, j: None).aside


def test_a_part_that_is_there_whole_and_in_halves():
    top, left, right = cut()
    whole = tm.boolean.union([left, right])
    parts = [part(top, "top", 0), part(left, "seat", 1), part(right, "seat", 2, move=(90, 0, 0)), part(whole, "old seat", 3, move=(0, 90, 0), turn=1.0)]
    m = np.eye(4)
    m[0, 3] = -90
    v = asm.versions.find(parts, range(4), lambda i, j: None, joined=[(1, 2, m)])
    assert set(v.aside) == {3} and "one piece" in v.aside[3]
    assert not asm.versions.find(parts[:3], range(3), lambda i, j: None, joined=[(1, 2, m)]).aside


def test_the_figure_the_others_are_called_after():
    a, b, c = cut()
    whole = tm.boolean.union([a, b, c])
    parts = [part(whole, "figure", 0), part(a, "figure_1", 1), part(b, "figure_2", 2), part(c, "figure_3", 3)]
    assert set(asm.versions.find(parts, range(4), lambda i, j: None).aside) == {0}
    leg = tm.creation.box((10, 10, 40))
    legs = [part(leg, n, k) for k, n in enumerate(("foot", "foot_1", "foot_2", "foot_3"))]
    assert not asm.versions.find(legs, range(4), lambda i, j: None).aside, "four equal feet are no figure and its parts"


def test_the_complete_figure_beside_its_parts():
    """Nothing is called after it here. Its material tells, and a name that says so allows for gaps between the parts."""
    a, b, c = cut()
    small = [part(q, n, k + 1) for k, (q, n) in enumerate(zip((a, b, c), ("hat", "left arm", "right arm")))]
    whole = tm.boolean.union([a, b, c])
    of = lambda m, name: asm.versions.find([part(m, name, 0), *small], range(4), lambda i, j: None)
    v = of(whole, "thing")
    assert set(v.aside) == {0} and v.kind[0] == asm.versions.FIGURE
    whole.apply_scale(1.03)
    assert not of(whole, "body").aside and set(of(whole, "Complete figure").aside) == {0}


def test_a_part_of_about_the_same_size_is_not_the_whole():
    top, left, right = cut()
    both = tm.boolean.union([left, right])
    size = np.ptp(both.vertices, axis=0)
    block = tm.creation.box(size)
    block.apply_scale([(both.volume / block.volume) ** (1 / 3)] * 3)
    parts = [part(top, "top", 0), part(left, "seat", 1), part(right, "seat", 2), part(block, "block", 3, move=(0, 90, 0))]
    assert not asm.versions.find(parts, range(4), lambda i, j: None, joined=[(1, 2, np.eye(4))]).aside


def viewed(shift=(0, 0, 0)):
    """Separate objects that only the slicer's assembly view shows together. `shift` moves one of them away there."""
    parts = [part(q, n, k, move=(70 * k, 5 * k, 0), turn=0.7 * k) for k, (q, n) in enumerate(zip(cut(), "abc"))]
    for k, p in enumerate(parts):
        back = np.linalg.inv(tm.transformations.translation_matrix((70 * k, 5 * k, 0)) @ tm.transformations.rotation_matrix(0.7 * k, (0.3, 0.5, 1)))
        if k == 2:
            back = tm.transformations.translation_matrix(shift) @ back
        p.metadata.update(assembled=back.ravel().tolist(), frame=str(k))
    return parts


def test_the_assembly_view_of_separate_objects():
    parts = viewed()
    r = asm.assemble(parts, None, True, False, 60)
    assert all(q.basis == asm.SAVED for q in r.placements)
    at = [q.matrix @ np.append(p.vertices.mean(0), 1) for p, q in zip(parts, r.placements)]
    true = [q.vertices.mean(0) for q in cut()]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(np.linalg.norm((at[i] - at[j])[:3]) - np.linalg.norm(true[i] - true[j])) < 0.05


def test_a_wrong_assembly_view_is_not_believed():
    parts = viewed((6, 0, 9))
    placed = asm._Groups(3)
    layout = asm._whole_view(parts)[0]
    marks = [asm.Placement(np.eye(4)) for _ in parts]
    asm._use_view(parts, layout, placed, asm._Pieces(parts), lambda i, b, c: setattr(marks[i], "basis", b), marks, lambda: False)
    assert marks[2].basis == asm.UNPLACED and placed.of[2] != placed.of[0]


def test_a_body_is_not_taken_for_the_complete_figure():
    """Its paws are called after it, but it is far more than all of them. Seen in a real file, where the body was left out."""
    balls = [tm.creation.icosphere(2, r) for r in (20, 8, 7, 6)]
    parts = [part(m, "Kitten.stl" if k == 0 else "Kitten_%d" % k, k, move=(60 * k, 0, 0)) for k, m in enumerate(balls)]
    assert not asm.versions.find(parts, range(4), lambda i, j: None).aside
    parts[0] = part(tm.creation.icosphere(2, 10.2), "Kitten.stl", 0)
    v = asm.versions.find(parts, range(4), lambda i, j: None)
    assert set(v.aside) == {0} and v.kind[0] == asm.versions.FIGURE


def test_leftovers_beside_the_plates():
    """A second copy that lies on no plate is not printed. A connector there may still be needed, so it stays and the list says where it lies."""
    pin = tm.creation.cylinder(2.5, 12, sections=32)
    top, left, right = cut()
    parts = [part(top, "top", 0), part(left, "left", 1, move=(70, 0, 0)), part(right, "right", 2, move=(140, 0, 0)), part(pin, "pin", 3, move=(0, 90, 0)),
             part(pin, "thing", 4, move=(40, 90, 0)), part(tm.creation.cylinder(3, 9, sections=32), "Connector-3", 5, move=(60, 90, 0)),
             part(tm.creation.icosphere(2, 6), "nose", 6, move=(90, 90, 0))]
    for p in parts[4:]:
        del p.metadata["plate"]
    s = asm.sort_out(parts)
    assert set(s.other.aside) == {4} and s.kind[4] == asm.versions.LEFTOVER
    assert s.kind[3] == s.kind[5] == asm.versions.CONNECTOR and "no plate" in s.why[5] and s.kind[6] == s.kind[0] == asm.versions.PART
    assert "no plate" in s.why[4] and "'pin'" in s.why[4]


def test_painted_and_plain_copy_of_one_object():
    m = tm.creation.icosphere(3, 10)
    parts = [part(m, "cup", 0), part(m, "cup", 1, move=(40, 0, 0))]
    f = parts[0].faces
    parts[0].paint = Paint(parts[0].vertices.copy(), f.copy(), (np.arange(len(f)) % 2).astype(np.int32), np.arange(len(f)))
    s = asm.sort_out(parts)
    assert set(s.other.aside) == {0} and "painted in 2 colors" in s.why[0]


def test_a_choice_of_objects_beats_the_rules():
    parts = both()
    s = asm.sort_out(parts)
    assert set(s.other.aside) == {3, 4, 5}
    r = asm.assemble(parts, None, True, True, 300, sorted_out=s, use={i: i > 2 for i in range(6)})
    assert all(r.placements[i].version and r.placements[i].extra == "you left it out" for i in range(3))
    assert all(r.placements[i].basis in (asm.SAVED, asm.KEPT) for i in (3, 4, 5))
