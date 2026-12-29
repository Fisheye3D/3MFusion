"""Drive the app and save screenshots of its own window: screenshots.py <folder>"""
import sys, tempfile
from pathlib import Path
from PySide6.QtCore import QEventLoop, QPoint, QSettings, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
app = QApplication([]); app.setStyle("Fusion")
from threemfusion.app.main_window import MainWindow
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
tmp = tempfile.mkdtemp()
w = MainWindow(QSettings(tmp + "/s.ini", QSettings.IniFormat), recover=False)
w.autosave_path = Path(tmp) / "r"
w.setAttribute(Qt.WA_ShowWithoutActivating); w.show()

def settle():
    for _ in range(6): app.processEvents(QEventLoop.AllEvents, 50)
    while w.jobs.busy: app.processEvents(QEventLoop.AllEvents, 50)
    for _ in range(6): app.processEvents(QEventLoop.AllEvents, 50)

def shot(name):
    settle()
    pm = w.grab()
    if w.pages.currentIndex() == 1:
        a = w.view.pl.screenshot(return_img=True).copy()
        img = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888)
        p = QPainter(pm)
        r = w.view.pl.rect(); r.moveTopLeft(w.view.pl.mapTo(w, QPoint(0, 0)))
        p.drawImage(r, img); p.end()
    pm.save(str(out / name))

shot("welcome.png")
w.import_files(["samples/enchanted-mushroom-lantern.3mf"]); shot("import.png")
w.color_tree.topLevelItem(1).setSelected(True); shot("select.png"); w._clicked_empty()
w.s_quality.setCurrentIndex(0); w.run_split(); shot("split.png")
w.discard_preview(); w.session.reset(); w.explode.setValue(0); w.session.dirty = False
w.import_files(["samples/steampunk-airship.3mf"]); w.set_workspace(1); w._select_rows([5]); shot("assemble.png")
w.set_workspace(4); w.toggle_theme(); w.run_inspect(); shot("repair-light.png")
w.session.dirty = False; w.close()
