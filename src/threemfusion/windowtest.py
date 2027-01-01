"""3MFusion.exe --window-test FOLDER SPLIT.3mf PAINTED.3mf

Opens the real window of the packaged app and works through both main workflows by
pressing its own buttons: put a split model together, then split a painted one.
Only the file dialogs are left out. Writes report.txt and a picture of each step to FOLDER.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path


def run(args: list[str]) -> int:
    from PySide6.QtCore import QPoint, QRect, QSettings
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication, QPushButton

    from . import __version__
    from .app.main_window import MainWindow
    from .io.read_mesh import read_any

    folder = Path(args[0])
    folder.mkdir(parents=True, exist_ok=True)
    lines, ok = ["3MFusion %s, window test" % __version__], False
    app = QApplication.instance() or QApplication(["3MFusion"])
    app.setStyle("Fusion")
    w = MainWindow(QSettings(str(folder / "settings.ini"), QSettings.IniFormat), recover=False)
    w.autosave_path = folder / "recovery.3mfusion"
    w.resize(1600, 980)
    w.move(-12000, 0)                    # out of the way of whoever uses this computer
    w.show()
    w.jobs.failed.connect(lambda m: lines.append("the app reported: " + m))
    w.jobs.cancelled.connect(lambda: lines.append("the app reported: cancelled"))

    def wait():
        for _ in range(5):
            app.processEvents()
            time.sleep(0.02)
        while w.jobs.busy:
            app.processEvents()
            time.sleep(0.02)
        for _ in range(10):
            app.processEvents()
            time.sleep(0.02)

    def press(text):
        found = [b for b in w.findChildren(QPushButton) if b.text() == text and b.isVisible() and b.isEnabled()]
        if not found:
            raise RuntimeError("The button '%s' is not there or cannot be pressed" % text)
        found[0].click()
        wait()
        lines.append("pressed '%s'" % text)

    def picture(name):
        wait()
        im = w.grab().toImage()                     # the 3D view draws itself, so it is put in separately
        a = w.view.pl.screenshot(return_img=True).copy()
        q = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888)
        p = QPainter(im)
        p.drawImage(QRect(w.view.pl.mapTo(w, QPoint(0, 0)), w.view.pl.size()), q)
        p.end()
        im.save(str(folder / ("%s.png" % name)))

    def need(what, value):
        lines.append("%s: %s" % (what, "yes" if value else "NO"))
        if not value:
            raise RuntimeError(what)

    def written(name):
        w.export_3mf(True, str(folder / name))
        wait()
        back = read_any(folder / name).parts
        need("%s holds the same %d parts in the same places" % (name, len(w.session.doc.parts)),
             len(back) == len(w.session.doc.parts) and
             all(len(a.faces) == len(b.faces) and abs(a.bounds() - b.bounds()).max() < 0.01 for a, b in zip(w.session.doc.parts, back)))

    try:
        w.import_files([args[1]])
        wait()
        n = len(w.session.doc.parts)
        need("the split model is imported (%d parts)" % n, n > 1)
        w.set_workspace(1)
        picture("1-imported")
        press("Assemble automatically")
        need("a preview is shown", w.preview is not None)
        picture("2-assembled")
        press("Keep result")
        need("no part is lost", len(w.session.doc.parts) == n)
        press("Check the assembly")
        lines += ["  " + x for x in w.asm.report.text().splitlines()]
        need("the check found the order", bool(w.asm.check and w.asm.check.plan))
        w.asm.steps.setCurrentRow(1)
        w.asm.slide.setValue(60)
        picture("3-checked")
        written("assembled.3mf")
        w.asm.save_report(str(folder / "assembly-report.txt"))
        w.a_undo.trigger()
        wait()
        w.a_redo.trigger()
        wait()
        w.session.save(folder / "project.3mfusion")
        w.new_project()
        w.open_project(str(folder / "project.3mfusion"))
        wait()
        need("the saved project opens again", len(w.session.doc.parts) == n)
        w.session.dirty = False
        w.new_project()
        w.import_files([args[2]])
        wait()
        w.set_workspace(0)
        need("the painted model is imported (%d colors)" % w.color_tree.topLevelItemCount(), w.color_tree.topLevelItemCount() > 1)
        picture("4-painted")
        press("Preview split")
        lines.append("  " + " ".join(w.result.text().split()))
        need("every check of the split passed", "All checks passed" in w.result.text())
        picture("5-split")
        press("Keep result")
        written("split.3mf")
        ok = True
    except Exception:
        lines.append(traceback.format_exc())
        try:
            picture("problem")
        except Exception:
            pass
    w.session.dirty = False
    w.close()
    app.processEvents()
    lines.append("PASS" if ok else "FAIL")
    (folder / "report.txt").write_text("\n".join(lines) + "\n", "utf-8")
    return 0 if ok else 1
