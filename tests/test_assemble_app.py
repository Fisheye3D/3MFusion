"""Drive the Assemble workspace of the real window."""
from dataclasses import replace

import numpy as np
import pytest
from assembly_models import bambu_file, figure, hooked, pegged, tower, turn
from PIL import Image
from PySide6.QtCore import QRectF
from test_app import click, wait, win  # noqa: F401  (win is a fixture)

from threemfusion.geometry import assemble as asm
from threemfusion.io.read_mesh import read_any
from threemfusion.model import Color, Part

pytestmark = pytest.mark.gui


def load(w, qtbot, path):
    w.import_files([str(path)])
    wait(qtbot, w)
    w.set_workspace(1)


def columns(w, k):
    return [w.part_tree.topLevelItem(i).text(k) for i in range(w.part_tree.topLevelItemCount())]


def test_assemble_check_and_export(win, qtbot, tmp_path):  # noqa: F811
    w, parts = win, tower()
    plate = [turn((0, 0, 1), 25 * k, (60 * k, 5, 0)) for k in range(5)]
    load(w, qtbot, bambu_file(tmp_path / "t.3mf", parts, plate, [np.eye(4)] * 5))
    before = [p.vertices.copy() for p in w.session.doc.parts]
    w.asm.b_auto.click()
    wait(qtbot, w)
    assert w.preview is not None and "5 of 5" in w.preview_label.text()
    assert all(np.array_equal(p.vertices, v) for p, v in zip(w.session.doc.parts, before))     # only a preview
    w.b_keep.click()
    assert columns(w, 1) == ["Saved 97 %"] * 5
    assert "Mating surface" in w.part_tree.topLevelItem(1).toolTip(1)

    w.asm.b_check.click()
    wait(qtbot, w)
    c = w.asm.check
    assert not c.collisions and len(c.plan.steps) == 4 and w.asm.steps.count() == 5
    assert "Collisions: 0" in w.asm.report.text()
    w.asm.show_mating.setChecked(True)
    assert "mating" in w.view.pl.actors
    w.asm.steps.setCurrentRow(2)
    s = c.plan.steps[1]
    assert w.selected_rows() == s.rows and "arrow" in w.view.pl.actors
    w.asm.slide.setValue(100)
    assert np.linalg.norm(w.view.shift[s.rows[0]]) > 3
    w.asm.ghost.setChecked(True)
    assert w.view.actors[c.plan.base].prop.opacity < 1 and w.view.actors[s.rows[0]].prop.opacity == 1
    w.asm.save_report(str(tmp_path / "report.txt"))
    text = (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert "Suggested order" in text and "Original 3MF transform recovered" in text

    # Moving a part makes the check out of date, and a new check finds the collision.
    w.asm.ghost.setChecked(False)
    w._clicked_empty()
    w._select_rows([4])
    w.m_xyz[2].setValue(-2)
    w.move_selected()
    assert w.asm.check is None and not w.view.shift
    w.asm.b_check.click()
    wait(qtbot, w)
    assert w.asm.check.collisions and "marks" in w.view.pl.actors

    # Snap brings it back up only as far as its surfaces meet; undo does the rest.
    w.a_undo.trigger()
    out = tmp_path / "o.3mf"
    w.export_3mf(True, str(out))
    d = read_any(out)
    assert [p.name for p in d.parts] == [p.name for p in parts]
    assert np.allclose([p.bounds() for p in d.parts], [p.bounds() for p in w.session.doc.parts], atol=1e-3)

    w._select_rows(range(5))
    w.reset_position()
    assert all(np.allclose(p.vertices, v, atol=1e-6) for p, v in zip(w.session.doc.parts, before))
    assert columns(w, 1) == [""] * 5
    w.a_undo.trigger()
    assert columns(w, 1) == ["Saved 97 %"] * 5


def test_fit_and_uncertain_parts(win, qtbot, tmp_path):  # noqa: F811
    w = win
    a, b = pegged()
    w.session.doc.color_index((200, 200, 200))
    w.session.doc.color_index((20, 200, 200))
    w.session.begin("Test")
    w.session.doc.parts = [a, b.moved(turn((0, 0, 1), 0, (0.4, 0.3, 1.2)))]
    w.session.commit()
    w.set_workspace(1)
    w._select_rows([1])
    w.asm.fit("snap")
    wait(qtbot, w)
    w.b_keep.click()
    assert np.abs(w.session.doc.parts[1].vertices - b.vertices).max() < 0.15
    assert columns(w, 1)[1].startswith("Matched")
    # A doubtful place is framed and marked until somebody accepts it.
    p = w.session.doc.parts[1]
    p.metadata["placement"] = {**p.metadata["placement"], "status": asm.UNCERTAIN, "confidence": 0.5}
    w.refresh()
    assert columns(w, 1)[1] == "Check! 50 %" and "boxes" in w.view.pl.actors
    w._select_rows([1])
    w.asm.accept()
    assert columns(w, 1)[1] == "By hand" and "boxes" not in w.view.pl.actors


def test_make_room_and_restore(win, qtbot):  # noqa: F811
    w = win
    for c in ((200, 200, 200), (200, 0, 0)):
        w.session.doc.color_index(c)
    w.session.begin("Test")
    w.session.doc.parts = hooked()
    w.session.commit()
    keep = [p.vertices for p in w.session.doc.parts]
    w.set_workspace(1)
    assert not w.asm.b_room.isEnabled()                     # no modification unless asked for
    w.asm.b_check.click()
    wait(qtbot, w)
    assert "1 blocked" in w.asm.report.text() and "BLOCKED" in w.asm.steps.item(1).text()
    w.asm.steps.setCurrentRow(1)
    assert "marks" in w.view.pl.actors
    w.asm.mode.setCurrentIndex(w.asm.mode.findData("relief"))
    w.asm.b_room.click()
    wait(qtbot, w)
    assert w.preview is not None and "unchanged" in w.log.toPlainText() and "marks" in w.view.pl.actors
    w.b_keep.click()
    row = next(i for i, p in enumerate(w.session.doc.parts) if p.original is not None)
    assert "Trimmed" in w.part_tree.topLevelItem(row).toolTip(1)
    w._select_rows([row])
    w.asm.restore()
    assert all(np.allclose(p.vertices, k) for p, k in zip(w.session.doc.parts, keep))


def test_reference_pictures(win, qtbot, tmp_path):  # noqa: F811
    w = win
    for c in ((255, 255, 255), (220, 30, 30), (30, 60, 220), (30, 160, 70)):
        w.session.doc.color_index(c)
    w.session.begin("Test")
    w.session.doc.parts = figure()
    w.session.commit()
    w.view.look_from((0.5, -0.8, 0.33), (0, 0, 1))
    w.set_workspace(1)
    im = w.view.pl.screenshot(return_img=True)
    Image.fromarray(im).save(tmp_path / "photo.png")
    (tmp_path / "broken.png").write_bytes(b"no picture")
    assert w.picture.load([tmp_path / "broken.png"]) and not w.picture.items
    assert not w.picture.load([tmp_path / "photo.png"]) and w.picture.isVisible()
    w.picture.canvas.zoom(2)
    h, wide = im.shape[:2]                  # leave out the axes in the corner
    w.picture.canvas.marked.emit((QRectF(0.15 * wide, 0.02 * h, 0.75 * wide, 0.96 * h), True))
    assert w.picture.current["box"]
    w.view.fit()
    w.picture.find.emit()
    wait(qtbot, w)
    assert "Closest view" in w.picture.result.text(), w.picture.result.text()
    d = np.array([0.5, -0.8, 0.33])
    assert w.view.view_direction() @ d / np.linalg.norm(d) > 0.95
    assert w.session.settings["pictures"][0]["path"].endswith("photo.png")


def test_problem_areas_are_listed_and_shown(win, qtbot, tmp_path):  # noqa: F811
    from fixtures import open_box
    w = win
    w.session.doc.color_index((200, 200, 200))
    w.session.begin("Test")
    w.session.doc.parts = [Part("box", *open_box())]
    w.session.commit()
    w.set_workspace(4)
    w.run_inspect()
    wait(qtbot, w)
    assert w.r_list.count() >= 1 and "marks" in w.view.pl.actors
    w.r_list.setCurrentRow(0)
    w.save_diagnostics(str(tmp_path / "d.txt"))
    assert "hole" in (tmp_path / "d.txt").read_text(encoding="utf-8")
    w.set_workspace(0)
    assert "marks" not in w.view.pl.actors


def two_places():
    """A block with two equal holes and one red peg. Both holes fit, only a picture can tell which one it is."""
    import manifold3d as m3
    from assembly_models import body, turn
    hole = m3.Manifold.cylinder(6, 4, 4, 48)
    block = m3.Manifold.cube((44, 30, 14), True) + m3.Manifold.cube((10, 8, 16), True).translate((15, 8, 14))
    block = block - hole.translate((-12, -6, 3)) - hole.translate((4, -6, 3))
    peg = m3.Manifold.cylinder(14, 4, 4, 48).translate((4, -6, 3)) + m3.Manifold.sphere(5, 48).translate((4, -6, 20))
    return [body(block, "Block"), body(peg, "Peg", 1)], turn((1, 2, 0), 50, (60, 0, 0)), turn((0, 0, 1), 0, (-16, 0, 0))


def test_a_place_that_hides_the_part_never_wins(monkeypatch):
    """The photo shows the peg a little off its true place, so that place agrees poorly. Out of sight nothing
    disagrees, but that is no proof."""
    import manifold3d as m3
    from assembly_models import body, turn
    from threemfusion.app import assembly_ops as ops
    from threemfusion.geometry.picture import Comparer, View
    from threemfusion.model import Color
    palette = [Color("Grey", (120, 120, 120)), Color("Red", (220, 30, 30))]
    block, peg = body(m3.Manifold.cube((40, 20, 30), True), "Block"), body(m3.Manifold.cube((8, 6, 8), True).translate((0, -13, 0)), "Peg", 1)
    front = View(np.array([0.0, -1, 0]), np.array([0.0, 0, 1]), 1, 1, 0.0)
    blank = np.dstack([np.zeros((64, 64, 3), np.uint8), np.uint8(255 * (np.hypot(*np.mgrid[-32:32, -32:32]) < 20))])
    eye = Comparer(blank)
    m, rgb = eye._see(eye.scene([block, peg.moved(turn((0, 0, 1), 0, (5, 0, 5)))], palette), front.direction, front.up, 0.0, 320)
    photo = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.uint8(255 * m)])
    peg.metadata["placement"] = {"status": asm.UNCERTAIN, "group": 0, "confidence": 0.6, "others": [[turn((0, 0, 1), 0, (0, 26, 0)).tolist(), 0.5]]}
    block.metadata["placement"] = {"status": asm.MATCHED, "group": 0, "others": []}
    c = Comparer(photo)
    s, own = c.tell_apart([[block, peg], [block, peg.moved(turn((0, 0, 1), 0, (0, 26, 0)))]], palette, front, 1)
    assert own[1] == 0 and s[1] > s[0]          # without the rule it would vanish behind the block
    monkeypatch.setattr(Comparer, "find", lambda *a, **k: front)
    o = ops.choose_by_picture([block, peg], None, palette, photo, None, lambda f, m="": None, lambda: False)
    assert np.allclose(o.parts[1].bounds(), peg.bounds()) and "hide" in " ".join(o.notes), o.notes


@pytest.mark.parametrize("left", [False, True])
def test_a_picture_is_offered_and_settles_an_uncertain_part(win, qtbot, tmp_path, left):  # noqa: F811
    w = win
    parts, away, other = two_places()
    for c in ((235, 235, 235), (220, 30, 30)):
        w.session.doc.color_index(c)
    w.session.begin("Test")
    w.session.doc.parts = [parts[0], parts[1].moved(other)] if left else parts
    w.session.commit()
    w.set_workspace(1)
    w.asm.show_hint()
    assert w.asm.b_hint.isHidden()              # nothing was assembled yet
    w.view.look_from((0.3, -0.8, 0.6), (0, 0, 1))
    w.view.fit()
    im = w.view.pl.screenshot(return_img=True)
    h, wide = im.shape[:2]
    im[int(0.75 * h):, :int(0.25 * wide)] = im[2, 2]                # leave out the axes in the corner
    Image.fromarray(im).save(tmp_path / "photo.png")
    want = w.session.doc.parts[1].bounds()

    w.session.begin("Scatter")
    w.session.doc.parts = [parts[0], replace(parts[1].moved(away), transform=np.eye(4))]
    w.session.commit()
    w.asm.b_auto.click()
    wait(qtbot, w)
    w.keep_preview()
    peg = w.session.doc.parts[1].metadata["placement"]
    assert peg["status"] == asm.UNCERTAIN and peg["others"]
    assert not w.asm.b_hint.isHidden() and "several places" in w.asm.hint.text()
    assert not w.picture.load([tmp_path / "photo.png"])
    w.asm.show_hint()
    assert "Use the picture" in w.asm.b_hint.text()
    w.asm.b_hint.click()
    wait(qtbot, w)
    assert w.preview is not None, w.picture.result.text()
    w.keep_preview()
    assert np.allclose(w.session.doc.parts[1].bounds(), want, atol=0.3), w.picture.result.text()
    assert "Reference image" in w.session.doc.parts[1].metadata["placement"]["basis"]


def with_pictures(path, out, pictures):
    """A copy of a 3MF that also brings pictures, the way Bambu Studio stores them."""
    import zipfile
    with zipfile.ZipFile(path) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as b:
        for i in a.infolist():
            b.writestr(i, a.read(i))
        for name, data in pictures:
            b.writestr("Auxiliaries/" + name, data)
    return out


def test_pictures_inside_the_file_are_used_without_asking(win, qtbot, tmp_path):  # noqa: F811
    from threemfusion.io.write import write_3mf
    w = win
    parts, away, _ = two_places()
    palette = [Color("Grey", (235, 235, 235)), Color("Red", (220, 30, 30))]
    w.session.doc.palette = list(palette)
    w.session.begin("Test")
    w.session.doc.parts = parts
    w.session.commit()
    w.set_workspace(1)
    assert "No picture yet" in w.asm.pic_note.text() and w.asm.b_hint.isHidden()
    w.view.look_from((0.3, -0.8, 0.6), (0, 0, 1))
    w.view.fit()
    im = w.view.pl.screenshot(return_img=True)
    h, wide = im.shape[:2]
    im[int(0.75 * h):, :int(0.25 * wide)] = im[2, 2]
    want = parts[1].bounds()
    png = {}
    for name, a in (("photo", im), ("other", np.dstack([np.hypot(*np.mgrid[-90:90, -90:90]) < k for k in (70, 70, 60)]).astype(np.uint8) * 200)):
        f = tmp_path / (name + ".png")
        Image.fromarray(a).save(f)
        png[name] = f.read_bytes()
    write_3mf([parts[0], parts[1].moved(away)], palette, tmp_path / "plain.3mf")
    f = with_pictures(tmp_path / "plain.3mf", tmp_path / "own.3mf", [
        ("Model Pictures/other.png", png["other"]), ("Model Pictures/photo.png", png["photo"]), ("Profile Pictures/again.png", png["photo"]),
        ("Model Pictures/broken.webp", b"no picture"), (".thumbnails/thumbnail_middle.png", png["other"])])
    w.session.dirty = False
    w.new_project()
    w.set_workspace(0)
    w.import_files([str(f)])
    wait(qtbot, w)
    assert [i["inner"].split("/")[-1] for i in w.picture.items] == ["other.png", "photo.png"]       # each once, no broken one
    assert not w.picture.isVisible()            # only the assembly tools need them
    w.set_workspace(1)
    assert w.picture.isVisible() and "brings 2 pictures" in w.asm.pic_note.text()

    w.asm.saved.setChecked(False)
    w.asm.b_auto.click()
    wait(qtbot, w)
    assert "may take a while" in w.log.toPlainText()
    assert w.picture.current["inner"].endswith("photo.png")
    w.keep_preview()
    a, b = w.session.doc.parts
    back = np.linalg.inv(a.transform) if np.abs(a.transform - np.eye(4)).max() > 1e-9 else np.eye(4)
    assert np.allclose(b.moved(back).bounds(), want, atol=0.3), w.picture.result.text()
    assert "Reference image" in b.metadata["placement"]["basis"]
    # Still only a best guess, so now another picture is welcome.
    assert w.asm.b_hint.text() == "Add another picture..."

    w.session.save(str(tmp_path / "p.3mfusion"))
    w.new_project()
    assert not w.picture.items
    w.open_project(str(tmp_path / "p.3mfusion"))
    wait(qtbot, w)
    assert len(w.picture.items) == 2 and w.picture.isVisible()


def aim_at(w, qtbot, point):
    """Click in the 3D view where a point of the model is drawn."""
    r, k = w.view.pl.renderer, w.view.pl.devicePixelRatioF()
    r.SetWorldPoint(*point, 1)
    r.WorldToDisplay()
    x, y, _ = r.GetDisplayPoint()
    click(w, x / k, w.view.pl.height() - 1 - y / k)


def test_click_where_a_part_goes(win, qtbot):  # noqa: F811
    """Two equal holes: the part goes into the one that was clicked, whichever that is."""
    w = win
    parts, away, _ = two_places()
    truth = parts[1].bounds()
    w.session.doc.palette = [Color("Grey", (235, 235, 235)), Color("Red", (220, 30, 30))]
    w.session.begin("Test")
    w.session.doc.parts = [parts[0], parts[1].moved(away)]
    w.session.commit()
    w.set_workspace(1)
    a = w.asm
    a.b_spot.click()                            # nothing is selected, so the first click chooses the part
    assert a.aim == [] and "Click the part" in a.b_spot.text()
    p = w.session.doc.parts[1]                  # on the end of the peg that goes in
    back = np.linalg.inv(away)
    v = p.vertices @ back[:3, :3].T + back[:3, 3]
    n = np.cross(v[p.faces[:, 1]] - v[p.faces[:, 0]], v[p.faces[:, 2]] - v[p.faces[:, 0]])
    k = int(np.argmin(np.where(n[:, 2] < -0.99 * np.linalg.norm(n, axis=1), v[p.faces].mean(1)[:, 2], 1e9)))
    w._clicked(1, k, p.vertices[p.faces[k]].mean(0), False)
    assert a.aim == [1] and w.selected_rows() == [1] and w.view.through == {1}
    spot = np.array([truth.mean(0)[0], truth.mean(0)[1], truth[0, 2]])
    w.view.look_from((0.05, -0.1, 1), (0, 1, 0))
    aim_at(w, qtbot, spot)
    wait(qtbot, w)
    assert a.aim is None and not a.b_spot.isChecked() and not w.view.through
    assert w.preview is not None and w.preview.title == "Fit at a spot"
    got = w.preview.parts[1]
    assert np.allclose(got.bounds(), truth, atol=0.3)
    assert got.metadata["placement"]["basis"] == "Fitted where you clicked"
    w.keep_preview()
    w.session.undo()
    w.refresh()

    w._select_rows([1])
    a.b_spot.click()
    assert a.aim == [1] and a.grip is None
    w.set_workspace(0)                          # leaving the workspace stops the waiting
    assert a.aim is None and not a.b_spot.isChecked()


def test_a_spot_without_a_matching_surface_still_gets_the_part():
    from assembly_models import body
    import manifold3d as m3
    from threemfusion.app import assembly_ops as ao
    ball, other = body(m3.Manifold.sphere(20, 64), "Ball"), body(m3.Manifold.sphere(3, 48).translate((60, 0, 0)), "Bead", 1)
    top = np.array([0, 0, 20.0])
    o = ao.fit_at([ball, other], [1], [0], top, (0, 0, 1), 0, None, lambda f, m="": None, lambda: False)
    c = o.parts[1].bounds().mean(0)
    assert abs(np.linalg.norm(c) - 23) < 1 and np.linalg.norm(c - top) < 5
    assert o.parts[1].metadata["placement"]["status"] == asm.UNCERTAIN


def test_left_over_parts_are_announced_with_a_way_to_go_on(win, monkeypatch):  # noqa: F811
    """A popup for real parts without a place, none for possible extras alone, and the website only after a click."""
    from threemfusion.app import assemble_panel as ap
    opened, w = [], win
    monkeypatch.setattr(ap.QDesktopServices, "openUrl", lambda u: opened.append(u.toString()))

    def part(status, extra=""):
        return Part("p", np.eye(3), np.array([[0, 1, 2]]), metadata={"placement": {"status": status, "extra": extra, "others": [], "group": 0}})
    w.asm.tell_left_over([part(asm.MATCHED), part(asm.UNPLACED, "a dowel")])
    assert w.asm.left_over is None
    w.asm.tell_left_over([part(asm.MATCHED), part(asm.UNPLACED), part(asm.UNPLACED, "a dowel")])
    box = w.asm.left_over
    assert box.isVisible() and not box.isModal() and "1 part has" in box.text() and "cannot always place every part" in box.informativeText()
    assert not opened
    next(b for b in box.buttons() if "directions" in b.text()).click()
    assert opened == [ap.DIRECTIONS]
    w.asm.tell_left_over([part(asm.UNPLACED)])
    box = w.asm.left_over
    assert box.close() and not box.isVisible()          # the X of the window closes it
    w.asm.tell_left_over([part(asm.UNPLACED)])
    w.asm.not_again.setChecked(True)
    w.asm.tell_left_over([part(asm.UNPLACED)])
    assert w.asm.left_over is None


def test_the_list_of_objects_shows_what_is_left_out(win, qtbot):  # noqa: F811
    from test_versions import both
    w = win
    w.session.begin("Test")
    w.session.doc.parts = both()
    w.session.doc.palette = [Color("Red", (200, 60, 60))]
    w.session.commit()
    w.set_workspace(1)
    w.asm.b_auto.click()
    wait(qtbot, w)
    d = w.asm.objects
    assert w.preview is None and d is not None and d.isVisible()           # nothing starts before somebody has seen the list
    assert [i for i, on in d.use().items() if on] == [0, 1, 2] and "3 of 6" in d.text.text()
    first = d.list.topLevelItem(0)
    assert first.text(2) == "Another version" and "already put together" in first.text(4)
    d.list.itemClicked.emit(first, 1)
    assert w.selected_rows() == [first.data(0, 256)]
    d.set(dict.fromkeys(range(6), False))
    assert not d.go.isEnabled()
    d.set(d.suggested)
    d.go.click()
    wait(qtbot, w)
    assert w.asm.objects is None and w.preview is not None
    w.keep_preview()
    assert columns(w, 1)[3:] == ["Not used"] * 3

    w.asm.b_objects.click()                 # and once more, now with the other ones
    wait(qtbot, w)
    d = w.asm.objects
    d.set({i: i > 2 for i in range(6)})
    d.go.click()
    wait(qtbot, w)
    w.keep_preview()
    assert columns(w, 1)[:3] == ["Not used"] * 3


def test_the_list_stays_away_when_everything_belongs_together(win, qtbot, tmp_path):  # noqa: F811
    w, parts = win, tower()
    load(w, qtbot, bambu_file(tmp_path / "t.3mf", parts, [turn((0, 0, 1), 25 * k, (60 * k, 5, 0)) for k in range(5)], [np.eye(4)] * 5))
    w.asm.b_auto.click()
    wait(qtbot, w)
    assert w.asm.objects is None and w.preview is not None
    w.discard_preview()
    w.asm.b_objects.click()
    wait(qtbot, w)
    assert w.asm.objects.isVisible() and all(w.asm.objects.use().values())
    w.asm.objects.reject()
    assert w.asm.objects is None and w.preview is None
