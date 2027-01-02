"""Pictures of the app for the user guide, with the samples only: guide_pictures.py FOLDER"""
import sys, tempfile, time, json
from pathlib import Path
sys.path.insert(0, "src")
import numpy as np
from PySide6.QtCore import QPoint, QRect, QSettings, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
app = QApplication([]); app.setStyle("Fusion")
from threemfusion.app.main_window import MainWindow
from threemfusion.io.write import write_3mf
out = Path(sys.argv[1]); out.mkdir(exist_ok=True, parents=True)
tmp = tempfile.mkdtemp()
w = MainWindow(QSettings(tmp + "/s.ini", QSettings.IniFormat), recover=False)
w.autosave_path = Path(tmp) / "r"
w.resize(1500, 920); w.move(-12000, 0); w.show()

def wait():
    for _ in range(5): app.processEvents(); time.sleep(.02)
    while w.jobs.busy: app.processEvents(); time.sleep(.02)
    for _ in range(12): app.processEvents(); time.sleep(.02)

def shot(name):
    wait()
    im = w.grab().toImage()
    if w.pages.currentIndex() == 1:
        a = w.view.pl.screenshot(return_img=True).copy()
        q = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888)
        p = QPainter(im); p.drawImage(QRect(w.view.pl.mapTo(w, QPoint(0, 0)), w.view.pl.size()), q); p.end()
    im = im if name in ("painted", "welcome") else im.copy(0, 0, im.width(), w.progress_text.mapTo(w, QPoint(0, 0)).y() - 8)      # without the messages
    im.save(str(out / (name + ".png"))); print(name, flush=True)

def scroll(panel, value):
    b = panel.verticalScrollBar(); b.setValue(int(b.maximum() * value))

def fresh():
    w.session.dirty = False; w.new_project(); w.explode.setValue(0); wait()

lamp = "samples/enchanted-mushroom-lantern.3mf"
shot("welcome")
w.import_files([lamp]); wait(); w.set_workspace(0); shot("painted")
# smart fill: one ball of the green base
s = w.session.doc.parts[0].surface(); c = s.vertices[s.faces].mean(1)
mid = (s.vertices.min(0) + s.vertices.max(0)) / 2
far = np.linalg.norm(c[:, :2] - mid[:2], axis=1)
low = c[:, 2] < np.quantile(c[:, 2], .01) + 14
ring = np.where(low & (far > 20) & (c[:, 1] < mid[1]) & (abs(c[:, 0] - mid[0]) < 12))[0]
face = int(ring[c[ring, 2].argmax()])
w.b_fill.setChecked(True); w._fill_click(0, face, False); shot("smartfill")
w.cut_area(); wait(); w.show_borders.setChecked(False); w.explode.setValue(30); shot("smartfill-cut")
w.show_borders.setChecked(True); w.discard_preview(); w.b_fill.setChecked(False); w.explode.setValue(0)
w.run_split(); wait(); shot("split")
w.explode.setValue(70); scroll(w.tools.currentWidget(), 1); shot("split-apart")
w.explode.setValue(0); w.keep_preview(); wait()
real = (out / "finished-look.png"); w.view.pl.screenshot(str(real))
# the same parts, lying around as a downloaded split model often does
big = 2
rng = np.random.default_rng(4); parts = []
for k, p in enumerate(w.session.doc.parts):
    q, r = np.linalg.qr(rng.normal(size=(3, 3))); q *= np.sign(np.diag(r)); q[:, 0] *= np.sign(np.linalg.det(q))
    m = np.eye(4); m[:3, :3] = np.eye(3) if k == big else q
    p = p.moved(m); b = p.bounds(); t = np.eye(4); t[:3, 3] = [90 * (k % 3) - b.mean(0)[0], 90 * (k // 3) - b.mean(0)[1], -b[0][2]]
    parts.append(p.moved(t))
pal = list(w.session.doc.palette)
write_3mf(parts, pal, str(out / "loose.3mf"), assembled=False)
# the same file with the complete figure in one object beside the parts
from threemfusion.app.objects_dialog import ObjectsDialog
from threemfusion.model import Part
made = ObjectsDialog.__init__
def unseen(self, *a, **k):
    made(self, *a, **k); self.setAttribute(Qt.WA_DontShowOnScreen)
ObjectsDialog.__init__ = unseen
done = w.session.doc.parts; n = np.cumsum([0] + [len(p.vertices) for p in done])
whole = Part("Complete figure", np.vstack([p.vertices for p in done]) + [400, 0, 0], np.vstack([p.faces + k for p, k in zip(done, n)]), 0)
write_3mf([*parts, whole], pal, str(out / "versions.3mf"), assembled=False)
fresh(); w.import_files([str(out / "versions.3mf")]); wait(); w.set_workspace(1); w.asm.auto(ask=True); wait()
d = w.asm.objects; d.resize(900, 330); wait(); d.grab().save(str(out / "objects.png")); d.reject(); wait()
fresh(); w.import_files([str(out / "loose.3mf")]); wait(); w.set_workspace(1); shot("loose")
w.picture.load([str(real)]); wait(); w._show_pictures(); shot("picture"); w.picture.clear(); w._show_pictures()
def stand_up(parts):
    """Look at the finished mushroom from the side, with its cap (the last part) above its base."""
    mid = lambda q: q.bounds().mean(0)
    up = mid(parts[-1]) - mid(parts[-2]); up /= np.linalg.norm(up)
    side = np.cross(up, [1, 0, 0] if abs(up[0]) < .8 else [0, 1, 0]); side /= np.linalg.norm(side)
    w.view.look_from(side + .42 * up, up)
w.asm.auto(); wait(); print(w.preview is not None)
from dataclasses import replace
odd = w.preview.parts[1]; w.asm.tell_left_over([replace(odd, metadata={"placement": {"status": "unplaced", "extra": "", "others": [], "group": 0}})])        # as it looks when one part is left
wait(); w.asm.left_over.grab().save(str(out / "left-over.png")); w.asm.left_over.close(); stand_up(w.preview.parts); shot("assembled")
w.keep_preview(); wait(); w.asm.run_check(); wait(); stand_up(w.session.doc.parts); w.asm.ghost.setChecked(True); w.asm.steps.setCurrentRow(3); w.asm.slide.setValue(60)
scroll(w.asm, .33); shot("check"); print(w.asm.report.text())
w.asm.ghost.setChecked(False); w.asm.slide.setValue(0); w.asm.steps.setCurrentRow(-1); w._select_rows([]); scroll(w.asm, .62); shot("room")
# move one part away and show the app where it goes
from threemfusion.geometry.nearest import SurfaceIndex
w.asm.steps.setCurrentRow(-1); w.part_tree.clearSelection(); parts = w.session.doc.parts
stem, base = 1, 3
world = lambda q: np.asarray(q.vertices)
mids = world(parts[stem])[np.asarray(parts[stem].faces)].mean(1)
d, f, _ = SurfaceIndex(world(parts[base]), np.asarray(parts[base].faces)).closest(mids)
on = np.where(d < .05)[0]; grip = int(on[np.linalg.norm(mids[on] - mids[on].mean(0), axis=1).argmin()]); spot = int(f[grip])
away = np.eye(4); axis = parts[-1].bounds().mean(0) - parts[base].bounds().mean(0); axis /= np.linalg.norm(axis)
out_ = np.cross(axis, [1, 0, 0] if abs(axis[0]) < .8 else [0, 1, 0]); out_ /= np.linalg.norm(out_)
away[:3, 3] = 75 * np.cross(axis, out_)
w.session.begin("Move"); w.session.doc.parts = [q.moved(away) if i == stem else q for i, q in enumerate(parts)]
for i in (0, 2, 4): w.session.doc.parts[i].visible = False
w.session.commit(); wait(); stand_up(w.session.doc.parts); scroll(w.asm, 0)
def tap(i, face):
    s = w.session.doc.parts[i].surface()
    w._clicked(i, face, s.vertices[s.faces[face]].mean(0), False)
w.asm.b_spot.click(); shot("aim-1"); tap(stem, grip); shot("aim-2"); tap(base, spot); wait(); print("aimed", w.preview is not None); shot("aim-3")
if w.preview is not None: w.discard_preview()

fresh(); w.import_files(["samples/steampunk-airship.3mf"]); wait(); w.set_workspace(1); w.a_export.menu().grab().save(str(out / 'export.png'))
w.set_workspace(2); w._select_rows([0]); w._slide_plane(500); shot("cut")
w.c_slide.setValue(500); w.run_cut(); wait(); w.explode.setValue(60); shot("cut-preview"); w.explode.setValue(0); w.keep_preview(); wait()
halves = [i for i, q in enumerate(w.session.doc.parts) if "nvelope" in q.name]; print("halves", halves)
w.part_tree.clearSelection(); w.set_workspace(3); w._select_rows(halves); w.run_pins(); wait(); print("pins", w.preview is not None)
for i, q in enumerate(w.preview.parts): q.visible = i in halves
w.redraw(); w.explode.setValue(110); w.view.fit(); shot("pins"); w.explode.setValue(0); w.discard_preview()
# a part with a hole to repair
import trimesh
s = w.session.doc.parts[halves[0]]; v = world(s); fc = np.asarray(s.faces); c = v[fc].mean(1)
top = c[c[:, 2].argmax() if c[:, 2].max() > 50 else c[:, 2].argmin()]
keep = np.linalg.norm(c - top - [0, 0, 0], axis=1) > 7
trimesh.Trimesh(v, fc[keep], process=False).export(str(out / "damaged-shell.stl"))
fresh(); w.import_files([str(out / "damaged-shell.stl")]); wait(); w.set_workspace(4); w.run_inspect(); wait(); w.r_list.setCurrentRow(0); shot("repair")
w.run_fix("repair", w.r_hole.value()); wait(); print("repaired", w.preview is not None); w.view.fit(); shot("repair-done"); w.discard_preview()
fresh(); w.import_files([lamp]); wait(); w.set_workspace(0); w._pick_item(w.color_tree, w.color_tree.topLevelItem(1), False); shot("selected")
w.toggle_theme(); shot("light"); w.toggle_theme(); w.color_tree.clearSelection()

# Every control of every panel, with a number. The words for them are in make_guide.py.
from PySide6.QtWidgets import QPushButton, QCheckBox, QComboBox, QAbstractSpinBox, QSlider, QListWidget, QLabel, QTreeWidget, QWidget
from PySide6.QtGui import QColor, QFont, QPen
from PySide6.QtCore import QRectF
KINDS = (QPushButton, QCheckBox, QComboBox, QAbstractSpinBox, QSlider, QListWidget, QTreeWidget)
listed = {}
def numbered(name, root, cuts=()):
    """A picture of `root` with a number on every control. cuts: section titles where a new picture starts."""
    wait()
    im = root.grab().toImage(); r = im.devicePixelRatio()
    pos = lambda c: c.mapTo(root, QPoint(0, 0))
    found = sorted((c for c in root.findChildren(QWidget) if isinstance(c, KINDS) and c.isVisibleTo(root)), key=lambda c: (round((pos(c).y() + c.height() / 2) / 14), pos(c).x()))
    p = QPainter(im); p.setRenderHint(QPainter.Antialiasing); p.setFont(QFont("Segoe UI", 8, QFont.Bold))
    tops = [0] + [pos(q).y() - 6 for t in cuts for q in root.findChildren(QLabel) if q.text() == t] + [root.height()]
    assert len(tops) == len(cuts) + 2, (name, cuts, tops)
    pages = []
    for k in range(len(tops) - 1):
        here = [c for c in found if tops[k] <= pos(c).y() < tops[k + 1]]; rows = []
        for n, c in enumerate(here, 1):
            q = pos(c); b = QRectF(min(q.x() + c.width() - 8, root.width() - 19), max(q.y() - 8, 0), 18, 18)
            p.setPen(QPen(QColor("white"), 1.2)); p.setBrush(QColor("#e0503a")); p.drawEllipse(b); p.drawText(b, Qt.AlignCenter, str(n))
            rows.append([type(c).__name__, c.text() if isinstance(c, (QPushButton, QCheckBox)) else ""])
        pages.append(rows)
    p.end()
    for k in range(len(tops) - 1):
        last = max((pos(c).y() + c.height() for c in found if tops[k] <= pos(c).y() < tops[k + 1]), default=0) + 12
        part = im.copy(0, int(tops[k] * r), im.width(), int((min(tops[k + 1], last) - tops[k]) * r)); part.save(str(out / ("panel-%s-%d.png" % (name, k + 1))))
    listed[name] = pages

w.s_method.setCurrentIndex(2)
for i, (name, cuts) in enumerate((("split", ("Pick an area by its shape", "2. Choose how to cut")), ("assemble", ("2. Check", "3. Make room", "Move by hand")), ("cut", ()), ("connectors", ()), ("repair", ()), ("options", ("Speed",)))):
    w.set_workspace(i); wait()
    if name == "assemble": w.asm.mode.setCurrentIndex(3)
    numbered(name, w.tools.widget(i).widget(), cuts)
w.set_workspace(5); shot("options")
numbered("lists", w.part_tree.parentWidget())
w.set_workspace(1); w.picture.load([str(real)]); wait(); w._show_pictures(); numbered("picture", w.picture); w.picture.clear()
w.s_method.setCurrentIndex(0); w.set_workspace(0); w.run_split(); wait(); numbered("under", w.preview_bar.parentWidget()); q = QImage(str(out / "panel-under-1.png")); q.copy(0, q.height() - 125, q.width(), 125).save(str(out / "panel-under-1.png")); w.discard_preview()
json.dump(listed, open(out / "controls.json", "w", encoding="utf-8"), indent=1)
w.session.dirty = False; w.close(); print("done")
