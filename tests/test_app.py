"""Drive the real window through both main workflows, using its own buttons and mouse events."""
import sys

import numpy as np
import pytest
from fixtures import PALETTE, painted_sphere, two_color_cube
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QDialog, QApplication, QMessageBox, QPushButton

from threemfusion.app.widgets import Spinner
from threemfusion.geometry.validate import check_part
from threemfusion.io.read_mesh import read_any
from threemfusion.io.write import write_3mf, write_stl

pytestmark = pytest.mark.gui


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    from threemfusion.app.main_window import MainWindow
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes if len(a) < 4 else QMessageBox.Discard)
    shown = QMessageBox.show
    monkeypatch.setattr(QMessageBox, "show", lambda b: (b.setAttribute(Qt.WA_DontShowOnScreen), shown(b))[1])     # nor its messages
    from threemfusion.app.objects_dialog import ObjectsDialog
    monkeypatch.setattr(ObjectsDialog, "show", lambda d: (d.setAttribute(Qt.WA_DontShowOnScreen), QDialog.show(d))[1])
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat), recover=False)
    w.autosave_path = tmp_path / "recovery.3mfusion"
    w.setAttribute(Qt.WA_ShowWithoutActivating)
    w.move(-12000, 0)                    # out of the way of whoever uses this computer
    w.show()
    qtbot.wait(100)
    yield w
    w.session.dirty = False
    w.close()


def wait(qtbot, w):
    qtbot.waitUntil(lambda: not w.jobs.busy, timeout=60000)


def click(w, x, y, mods=Qt.NoModifier):
    for t in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
        p = QPointF(x, y)
        QApplication.sendEvent(w.view.pl, QMouseEvent(t, p, w.view.pl.mapToGlobal(p), Qt.LeftButton, Qt.LeftButton, mods))


def test_color_workflow(win, qtbot, tmp_path):
    w = win
    write_3mf([painted_sphere()], PALETTE, tmp_path / "in.3mf")
    w.import_files([str(tmp_path / "in.3mf")])
    wait(qtbot, w)
    assert w.color_tree.topLevelItemCount() == 3 and w.pages.currentIndex() == 1

    # A click in the 3D view selects the region under it.
    c = w.view.pl.rect().center()
    click(w, c.x(), c.y())
    assert w.selected_colors() or w.selected_regions()
    w._clicked_empty()
    assert not w.selected_colors()

    w.s_strength.setValue(1.0)
    w.run_smooth()
    wait(qtbot, w)
    assert w.preview is not None and not w.tools.isEnabled()
    w.keep_preview()

    w.s_quality.setCurrentIndex(0)
    w.b_split.click()
    wait(qtbot, w)
    assert "All checks passed" in w.result.text()
    assert len(w.session.doc.parts) == 1                    # only a preview so far
    w.discard_preview()
    assert len(w.session.doc.parts) == 1
    w.b_split.click()
    wait(qtbot, w)
    w.b_keep.click()
    assert len(w.session.doc.parts) == 3
    w.a_undo.trigger()
    assert len(w.session.doc.parts) == 1
    w.a_redo.trigger()
    assert len(w.session.doc.parts) == 3

    out = tmp_path / "out.3mf"
    w.export_3mf(True, str(out))
    w.export_each("stl", folder=str(tmp_path / "stl"))
    assert len(list((tmp_path / "stl").glob("*.stl"))) == 3
    back = read_any(out)
    for a, b in zip(w.session.doc.parts, back.parts):
        assert np.allclose(a.bounds(), b.bounds(), atol=1e-5) and check_part(b.vertices, b.faces).ok

    w.session.save(tmp_path / "p.3mfusion")
    w.new_project()
    assert w.pages.currentIndex() == 0 and not w.session.doc.parts
    w.open_project(str(tmp_path / "p.3mfusion"))
    wait(qtbot, w)
    assert len(w.session.doc.parts) == 3 and len(w.session.source.parts) == 1


def test_assembly_workflow(win, qtbot, tmp_path):
    w = win
    write_stl(two_color_cube(), tmp_path / "a.stl")
    write_3mf([painted_sphere(3)], PALETTE, tmp_path / "b.3mf")
    w.import_files([str(tmp_path / "a.stl"), str(tmp_path / "b.3mf")])
    wait(qtbot, w)
    w.set_workspace(1)
    w._select_rows([1])
    w.m_xyz[0].setValue(30)
    w.move_selected()
    w.m_rot[2].setValue(90)
    w.turn_selected()
    b = w.session.doc.parts[1].bounds().mean(0)
    assert np.allclose(b, [30, 0, 0], atol=0.2)
    w.export_3mf(True, str(tmp_path / "o.3mf"))
    d = read_any(tmp_path / "o.3mf")
    assert [p.name for p in d.parts] == ["a", "sphere"]
    assert np.allclose(d.parts[1].bounds(), w.session.doc.parts[1].bounds(), atol=1e-5)
    w.reset_position()
    assert np.allclose(w.session.doc.parts[1].bounds().mean(0), 0, atol=0.2)
    w.part_tree.clearSelection()
    w._select_rows([0, 1])
    w.run_union()
    wait(qtbot, w)
    assert len(w.preview.parts) == 1
    w.discard_preview()


def test_cut_repair_brush_and_errors(win, qtbot, tmp_path):
    w = win
    write_3mf([two_color_cube()], PALETTE, tmp_path / "c.3mf")
    w.import_files([str(tmp_path / "c.3mf")])
    wait(qtbot, w)
    w.set_workspace(2)
    w.c_pos.setValue(5)
    w.run_cut()
    wait(qtbot, w)
    vol = sorted(p.report.diagnosis.volume for p in w.preview.parts)
    assert vol == pytest.approx([2000, 6000])
    w.keep_preview()
    w.set_workspace(3)
    w._select_rows([0, 1])
    w.p_dia.setValue(3)
    w.p_len.setValue(3)
    w.run_pins()
    wait(qtbot, w)
    assert "Added 2 pins" in w.log.toPlainText() and all(p.report.ok for p in w.preview.parts)
    w.discard_preview()
    w.session.undo()
    w.set_workspace(4)
    w.run_inspect()
    wait(qtbot, w)
    assert "Closed solid" in w.r_text.text()
    w.set_workspace(0)
    w.color_tree.topLevelItem(1).setSelected(True)
    c = next(iter(w.selected_colors()))
    area = lambda: (w.session.doc.parts[0].surface().labels == c).sum()
    before = area()
    w._stroke(0, np.array([[-5.0, 0, 10]]), np.array([0, 0, 1.0]))
    assert area() > before
    (tmp_path / "bad.3mf").write_bytes(b"junk")
    w.import_files([str(tmp_path / "bad.3mf")])
    wait(qtbot, w)
    assert "Problem:" in w.log.toPlainText() and len(w.session.doc.parts) == 1


def test_samples_open_from_the_welcome_screen(win, qtbot):
    b = next(b for b in win.findChildren(QPushButton) if b.toolTip() == "Enchanted Mushroom Lantern")
    b.click()
    wait(qtbot, win)
    assert win.pages.currentIndex() == 1
    assert [p.paint is not None for p in win.session.doc.parts] == [True]


def test_loading_shows_its_progress_and_can_be_cancelled(win, qtbot, tmp_path, monkeypatch):
    import threading

    from threemfusion.app import operations as ops
    w, seen, go = win, [], threading.Event()
    read = ops.read_any

    def slow(path, progress):
        progress(0.4, "Reading the shapes")
        go.wait(20)
        progress(0.6, "Reading the shapes")
        return read(path, progress)
    monkeypatch.setattr(ops, "read_any", slow)
    write_3mf([painted_sphere()], PALETTE, tmp_path / "ball.3mf")
    page = w.loading

    w.import_files([str(tmp_path / "ball.3mf")])
    qtbot.waitUntil(lambda: page.step.text() == "Reading the shapes", timeout=5000)
    assert page.isVisible() and page.title.text() == "Loading ball.3mf" and 0 < page.bar.value() < 1000
    turn = page.findChild(Spinner).angle
    qtbot.waitUntil(lambda: page.findChild(Spinner).angle != turn, timeout=2000)
    qtbot.waitUntil(lambda: page.time.text().startswith("0:01 so far, "), timeout=5000)
    page.b_cancel.click()
    assert page.step.text() == "Stopping..."
    go.set()
    wait(qtbot, w)
    assert w.pages.currentIndex() == 0 and not w.session.doc.parts and "Cancelled" in w.log.toPlainText()

    monkeypatch.setattr(ops, "read_any", read)
    w.jobs.progressed.connect(lambda f, m: seen.append(f))
    w.import_files([str(tmp_path / "ball.3mf")])
    wait(qtbot, w)
    assert w.pages.currentIndex() == 1 and len(w.session.doc.parts) == 1
    assert seen == sorted(seen) and len(set(seen)) > 4 and seen[-1] == 1

    (tmp_path / "bad.3mf").write_bytes(b"junk")
    w.import_files([str(tmp_path / "bad.3mf")])
    wait(qtbot, w)
    assert w.pages.currentIndex() == 1          # back to the model that was there


def test_remembered_regions_equal_fresh_ones():
    from dataclasses import replace

    from threemfusion.app import operations as ops
    from threemfusion.geometry.surface import boundary_segments, regions
    p = painted_sphere()
    swap = np.array([2, 0, 1, 3, 4, 5])
    for labels in (p.paint.labels, swap[p.paint.labels], np.where(p.paint.labels == 2, 1, p.paint.labels), p.paint.labels * 0):
        q = replace(p, paint=replace(p.paint, labels=labels.astype(np.int32)))
        a = ops.analyse([q])
        ids, info = regions(q.paint)
        assert (a.region_ids[0] == ids).all() and a.info[0] == info
        assert np.array_equal(a.borders[0], boundary_segments(q.paint))


def test_time_left():
    from threemfusion.app.jobs import TimeLeft
    e = TimeLeft()
    assert "working" in e.text(2)
    for t in range(1, 181):
        e.f = t / 200
        s = e.text(t)
    assert s == "about 19 seconds left"
    e.f = 1
    assert e.text(200) == "almost done"
    e = TimeLeft(limit=7200)
    e.f = 0.2
    assert "working" in e.text(15) and e.text(600) == "about 29 minutes left"
    e.f = 0.06
    assert e.text(7000) == "about 3 minutes left"           # the search stops at its limit


def test_faces_are_turned_until_they_agree():
    from threemfusion.geometry import solid as sol
    p = painted_sphere()
    f = np.concatenate([p.faces, p.faces + len(p.vertices)])            # two separate balls
    turned = np.random.default_rng(3).random(len(f)) < 0.3
    assert np.array_equal(sol.agree(np.where(turned[:, None], f[:, ::-1], f)), f)
    v, g, log = sol.repair(p.vertices, np.where(turned[:len(p.faces), None], p.faces[:, ::-1], p.faces))
    assert not sol.diagnose(v, g).flipped_edges and sol.from_arrays(v, g).volume() > 0


def test_smart_fill_picks_paints_and_cuts(win, qtbot, tmp_path):
    import manifold3d as m3
    w = win
    s = (m3.Manifold.sphere(10, 96) + m3.Manifold.sphere(5, 96).translate((0, 0, 13))).refine_to_length(0.6)
    mesh = s.to_mesh()
    from threemfusion.model import Part
    write_3mf([Part("Snowman", np.array(mesh.vert_properties[:, :3], float), np.array(mesh.tri_verts, np.int64))], PALETTE, tmp_path / "snow.3mf")
    w.import_files([str(tmp_path / "snow.3mf")])
    wait(qtbot, w)
    w.cut_area()                                    # nothing picked yet: a message, no crash
    assert w.preview is None
    w.b_fill.click()
    p = w.session.doc.parts[0]
    top = np.array([p.bounds()[:, 0].mean(), p.bounds()[:, 1].mean(), p.bounds()[1, 2]])
    ren = w.view.pl.renderer
    ren.SetWorldPoint(*(top - [0, 2.5, 2.5]), 1)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    k = w.view.pl.devicePixelRatioF()
    click(w, x / k, w.view.pl.height() - 1 - y / k)
    wait(qtbot, w)
    size = w.fill["mask"].sum()
    assert 0 < size < 0.4 * len(p.faces)
    w.fill_angle.setValue(120)
    qtbot.waitUntil(lambda: w.fill["mask"].sum() > size, timeout=5000)
    w.fill_angle.setValue(30)
    qtbot.waitUntil(lambda: w.fill["mask"].sum() == size, timeout=5000)
    w.s_quality.setCurrentIndex(0)
    w.b_fill_cut.click()
    wait(qtbot, w)
    assert w.preview is not None and w.preview.reports[0][1].ok
    w.keep_preview()
    assert len(w.session.doc.parts) == 2 and w.fill is None
    # Paint an area, then use the brush: the old selection must not outlive the surface it was made on.
    row = max(range(2), key=lambda i: len(w.session.doc.parts[i].faces))
    w._fill_click(row, 0, False)
    wait(qtbot, w)
    w._pick_item(w.color_tree, w.color_tree.topLevelItem(0), False)
    w.paint_area()
    assert w.fill is None
    w.session.undo()
    w.set_workspace(1)
    assert not w.b_fill.isChecked()
