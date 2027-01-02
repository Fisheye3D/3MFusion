"""The Assemble workspace: controls on the right, and what they do."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QListWidget, QListWidgetItem, QMessageBox, QSlider

from ..geometry import assemble as asm
from ..geometry import picture
from ..geometry.insertion import name_direction
from ..geometry.relief import PRESETS
from . import assembly_ops as ao
from .objects_dialog import ObjectsDialog
from .widgets import Panel, button, choice, count, label, number, row

# This page keeps its name in every version, because released apps open it.
DIRECTIONS = "https://github.com/Fisheye3D/3MFusion/blob/main/docs/PLACE-PARTS-BY-HAND.md"

STATUS = {asm.SAVED: "Saved", asm.CONNECTOR: "Connector", asm.MATCHED: "Matched", asm.KEPT: "Base", asm.UNCERTAIN: "Check!",
          asm.UNPLACED: "No place", "manual": "By hand"}


def fit_text(part) -> str:
    p = part.metadata.get("placement")
    if not p:
        return ""
    s = "Not used" if p.get("version") and p["status"] == asm.UNPLACED else "Extra?" if p.get("extra") and p["status"] == asm.UNPLACED else STATUS.get(p["status"], "")
    return s if p["status"] in (asm.KEPT, asm.UNPLACED, "manual") else "%s %.0f %%" % (s, 100 * p["confidence"])


def open_directions():
    """Show the directions in the browser. Only ever called by a click of the user."""
    QDesktopServices.openUrl(QUrl(DIRECTIONS))


def fit_tip(part) -> str:
    p = part.metadata.get("placement")
    t = []
    if p:
        t.append("Place: %s" % p["basis"])
        if p["status"] not in (asm.KEPT, asm.UNPLACED, "manual"):
            t.append("Confidence: %.0f %%, %s" % (100 * p["confidence"], ao.level(p["confidence"])))
        if p.get("evidence"):
            t.append("Why here: " + "; ".join(p["evidence"][:6]))
        if p.get("extra") and p["status"] == asm.UNPLACED:
            t.append(("Not used: %s" if p.get("version") else "Possible extra: %s") % p["extra"])
        elif p["reason"]:
            t.append("Doubt: %s" % p["reason"])
        if p["area"]:
            t.append("Mating surface: %.0f mm², mean gap %.2f mm" % (p["area"], p["gap"]))
        if p["neighbors"]:
            faces = p.get("faces") or []
            t.append("Touches: " + ", ".join("%s (%.0f mm²)" % (n, faces[k]) if k < len(faces) else n for k, n in enumerate(p["neighbors"][:8])))
        if p["others"]:
            t.append("%d other possible places" % len(p["others"]))
    if part.metadata.get("changes"):
        t.append("Trimmed: %.2f mm³ of hidden material" % sum(c["removed"] for c in part.metadata["changes"]))
    return "\n".join(t)


class AssemblePanel(Panel):
    def __init__(self, window):
        super().__init__()
        self.w = w = window
        self.check: ao.Check | None = None
        self.checked_parts: list = []
        self.add(label("Assemble", "heading"), label("Put a model together from its parts, from any source. Parts stay separate objects.", "muted"),
                 button("Add files...", w.import_dialog, "Import several files at once"))
        self.section("1. Put together")
        self.saved = QCheckBox("Use positions saved in the file")
        self.saved.setChecked(True)
        self.saved.setToolTip("3MF projects often remember how the parts belong together. Every saved position is checked against the shapes first.")
        self.every = QCheckBox("Try every rotation when needed (slower)")
        self.every.setChecked(True)
        self.every.setToolTip("Parts are first tried the way they were modelled. When that fails, every rotation is tried.")
        self.left_over = None
        self.b_auto = button("Assemble automatically", self.auto, "Works on the selected parts, or on all of them. You see a preview first.", primary=True)
        self.aim: list | None = None            # rows that wait for a click on the spot where they belong
        self.b_spot = button("Click where it goes...", self.start_aim, "Press this, click the part on the side that will touch, then click the spot on the model "
                             "where it belongs. The app fits it there and shows a preview. A part that is selected first only needs the second click.", checkable=True)
        self.objects: ObjectsDialog | None = None
        self.b_objects = button("Choose objects...", lambda: self.auto(ask=True), "Lists everything in the file: parts, connectors, other versions, complete figures and "
                                "optional pieces. You decide what is put together.")
        self.add(self.saved, self.every, self.b_auto, self.b_objects,
                 label("This may take a while: from a few seconds for a few parts to about five minutes for a detailed model. The more parts a model has, the longer it takes, and a slower computer needs more time too.", "muted"),
                 row(button("Fit selected", lambda: self.fit("match"), "Finds the best place for the selected parts by their mating surfaces"),
                     button("Snap", lambda: self.fit("snap"), "Settles the selected parts onto the surface next to them")),
                 self.b_spot,
                 row(button("Fit connectors", lambda: self.fit("connector"), "Lines up numbered connector holes made by a slicer's cut tool"),
                     button("Next place", self.next_place, "Shows the next place where the selected part also fits")),
                 row(button("Restore positions", w.reset_position, "Puts the selected parts back where they were after import"),
                     button("Accept place", self.accept, "Marks the selected uncertain parts as checked by you")),
                 button("Reference pictures...", self.pictures, "Show or hide the pictures of the finished model beside the 3D view, or load one"))
        self.pic_note = label("", "muted")
        self.add(self.pic_note)
        self.hint = label("", "muted")
        self.b_hint = button("Add a picture of the finished print...", self.help_by_picture,
                             "The picture stays on this computer. It helps to choose between places that fit equally well.", primary=True)
        self.add(self.hint, self.b_hint)
        self.show_hint()
        self.section("2. Check")
        self.b_check = button("Check the assembly", self.run_check, "Looks for collisions, ways in and a building order. Changes nothing.", primary=True)
        self.show_hits = QCheckBox("Show collisions")
        self.show_hits.setChecked(True)
        self.show_mating = QCheckBox("Show mating surfaces")
        self.ghost = QCheckBox("See through the other parts")
        for c in (self.show_hits, self.show_mating, self.ghost):
            c.toggled.connect(lambda _: self.draw())
        self.report = label("", "muted")
        self.report.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.steps = QListWidget()
        self.steps.setMinimumHeight(130)
        self.steps.setToolTip("The suggested order. Select a step to see its way in.")
        self.steps.currentRowChanged.connect(self._step_chosen)
        self.slide = QSlider(Qt.Horizontal)
        self.slide.setRange(0, 100)
        self.slide.setToolTip("Slides the chosen part along its way in, on screen only")
        self.slide.valueChanged.connect(lambda _: self._slide_part())
        self.add(self.b_check, self.show_hits, self.show_mating, self.ghost, self.report, label("Building order", "muted"), self.steps, self.slide,
                 button("Save report...", self.save_report))
        self.section("3. Make room")
        self.add(label("Only hidden material may be removed. Anything that would change the outside is refused, and the original stays available.", "muted"))
        self.mode = self.field("Mode", choice([("No modification", "none"), ("Surface clearance", "surface"), ("Hidden interference relief", "relief"),
                                               ("Manual clearance", "manual")],
                                              "Surface clearance: a small gap along hidden mating faces.\nHidden interference relief: opens a hidden way "
                                              "for a part that cannot be inserted.\nManual clearance: as surface clearance, only for the selected parts and with your own values."))
        items = [("%.2f mm" % p, p) for p in PRESETS] + [("Custom", None)]
        self.preset = self.field("Preset", choice(items, "What suits most printers is 0.10 to 0.20 mm."))
        self.preset.setCurrentIndex(1)
        self.faces = self.field("Mating faces", number(0.15, 0.01, 3, 0.05, tip="Gap between faces that meet head on"))
        self.walls = self.field("Connectors", number(0.15, 0.01, 3, 0.05, tip="Gap along walls that slide past each other, such as pegs and plugs"))
        self.b_room = button("Preview the change", self.make_room, "Nothing changes until you keep the result.")
        self.add(self.b_room, button("Restore original component", self.restore, "Undoes every trimming of the selected parts"))
        self.preset.currentIndexChanged.connect(self._preset)
        self.mode.currentIndexChanged.connect(lambda _: self._mode())
        self._preset()
        self._mode()
        self._place_section()
        self.end()

    def _place_section(self):
        w = self.w
        self.section("Move by hand")
        w.m_xyz = [self.field("Move " + a, number(0, -2000, 2000, 1, decimals=3)) for a in "XYZ"]
        self.add(button("Move", w.move_selected, "Moves by these distances. Click again to repeat."))
        w.m_rot = [self.field("Turn about " + a, number(0, -360, 360, 15, "°")) for a in "XYZ"]
        self.add(button("Turn", w.turn_selected, "Turns the selected parts together about their shared centre, X first, then Y, then Z."))
        self.section("Line up")
        self.add(row(button("Centre X", lambda: w.align(0)), button("Centre Y", lambda: w.align(1)), button("Centre Z", lambda: w.align(2))),
                 label("Lines up the selected parts with the first one in the list.", "muted"),
                 button("Drop to plate", w.drop, "Moves the selection so that its lowest point is at Z = 0"))
        self.section("Change")
        w.m_scale = number(100, 1, 10000, 5, " %")
        self.add(row(button("Scale", w.scale_selected, "Changes real size, so parts may stop fitting each other"), w.m_scale),
                 row(button("Color...", w.recolor), button("Duplicate", w.duplicate), button("Delete", w.delete)),
                 button("Fuse into one solid...", w.run_union, "A Boolean union. The parts lose their separate identities."))

    # Putting together -----------------------------------------------------
    @property
    def parts(self):
        return self.w.session.doc.parts

    def auto(self, ask=False):
        """Look at what the file holds, then put it together. The list of objects is shown when something would be left out,
        or when somebody asks for it."""
        rows, parts = self.w.selected_rows(), list(self.parts)
        rows = rows if len(rows) > 1 else list(range(len(parts)))
        if len(rows) < 2:
            return self.w.say("Import at least two parts first.", "warning")
        if self.w.jobs.busy:
            return

        def sorted_out(s):
            if not ask and not s.other.aside:
                return self._assemble(rows, parts, s, None)
            if self.objects is not None:
                self.objects.close()
            d = self.objects = ObjectsDialog(parts, s, parent=self)
            d.shown.connect(lambda i: self._point_at(i, parts))
            d.accepted.connect(lambda: self._assemble(rows, parts, s, d.use()))
            d.finished.connect(lambda _: self._done_choosing(d))
            d.setModal(False)                   # the model can be turned meanwhile, to see what is what
            d.show()
        self.w.jobs.run("Looking at the objects", lambda p, c: asm.sort_out(parts, rows, p, c), sorted_out)

    def _point_at(self, i, parts):
        """Select the object of the list in the model, as long as the model is still the same."""
        if len(self.parts) == len(parts) and self.parts[i] is parts[i]:
            self.w.part_tree.clearSelection()
            self.w._select_rows([i])
            self.w.redraw()

    def _done_choosing(self, dialog):
        if self.objects is dialog:
            self.objects = None
        dialog.deleteLater()

    def _assemble(self, rows, parts, sorted_out, chosen):
        if len(self.parts) != len(parts) or any(a is not b for a, b in zip(self.parts, parts)):
            return self.w.say("The model was changed meanwhile. Press the button again.", "warning")
        n = sum(chosen.values()) if chosen else len(rows) - len(sorted_out.other.aside)
        use, every = self.saved.isChecked(), self.every.isChecked()
        items, pal = list(self.w.picture.items), list(self.w.session.doc.palette)

        def done(o):
            self._shown_picture(o, items)
            self.w.start_preview(o)
            self.tell_left_over([o.parts[i] for i in rows if i < len(o.parts)])
        if self.w.jobs.busy:
            return
        self.w.say("Assembling %d parts may take a while, for detailed models about five minutes or more. You can leave it running in the background, "
                   "or stop it with Cancel." % n)
        self.w.jobs.run("Assembling", lambda p, c: ao.assemble_with_pictures(parts, rows, use, every, 7200, pal, items, p, c, sorted_out, chosen), done,
                        limit=7200)

    def tell_left_over(self, parts):
        """Say it openly when real parts are left without a place, and how to go on. Possible extras alone are no reason."""
        if self.left_over is not None:          # it told of an earlier result
            self.left_over.hide()
            self.left_over.deleteLater()
            self.left_over = None
        n = (ao.open_ends(parts) or {}).get("unplaced", 0)
        if not n or not self.w.prefs.value("tell_left_over", True, bool):
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Some parts need your help")
        box.setText("<b>%s no place yet.</b>" % ("1 part has" if n == 1 else "%d parts have" % n))
        box.setInformativeText(
            "3MFusion cannot always place every part. Some parts touch the model only a little, or fit in many spots equally well. "
            "You can place them with two clicks:<ol><li>Press <b>Keep result</b>.</li><li>Press <b>Click where it goes...</b></li>"
            "<li>Click the part, on the side that will touch the model.</li><li>Click the spot on the model where it belongs.</li></ol>"
            "The directions on GitHub show this with pictures.")
        show = box.addButton("Open the directions (website)", QMessageBox.ActionRole)
        show.clicked.connect(open_directions)
        got = box.addButton("Got it", QMessageBox.AcceptRole)
        box.setDefaultButton(got)
        box.setEscapeButton(got)                # without one, Qt ignores the X of the window and the Escape key
        again = self.not_again = QCheckBox("Do not show this again", box)       # Qt's Python side frees it when nobody holds it
        again.toggled.connect(lambda on: self.w.prefs.setValue("tell_left_over", not on))
        box.setCheckBox(again)
        self.left_over = box                    # not waited for, so that the preview can be looked at meanwhile
        box.setModal(False)
        box.show()

    def _shown_picture(self, o, items):
        """After pictures were compared: remember that, and turn to the one that was used."""
        pv = self.w.picture
        if "pictures_tried" in o.details:
            for i in items:
                i["tried"] = True
        if o.details.get("picture") is not None:
            pv.at = o.details["picture"]
            pv.draw(True)

    def fit(self, how):
        rows, parts = self.w.selected_rows(), list(self.parts)
        rest = [i for i, p in enumerate(parts) if i not in rows and p.visible]
        if not rows or not rest:
            return self.w.say("Select the part to fit. At least one other part must be visible.", "warning")
        self.w.jobs.run("Fitting", lambda p, c: ao.fit(parts, rows, rest, how, p, c), self.w.start_preview)

    def start_aim(self, on):
        """Wait for a click on the spot where the selected parts belong."""
        w = self.w
        if on and (w.preview is not None or w.jobs.busy or len(self.parts) < 2):
            self.b_spot.setChecked(False)
            return w.say("Import at least two parts first." if len(self.parts) < 2 else "Keep or discard the preview first.", "warning")
        self.aim = w.selected_rows() if on else None
        if on and len(self.aim) == len(self.parts):
            self.aim = []
        self.grip = None
        self.aim_parts = list(self.parts)
        self._show_aim()

    def _show_aim(self):
        w, on = self.w, self.aim is not None
        w.view.through = set(self.aim or ())
        w.view.setCursor(Qt.CrossCursor) if on else w.view.unsetCursor()
        if on:
            w.say("Now click the spot on the model where %s. Drag to turn the model. Press the button again to stop." % (
                "'%s' belongs" % self.parts[self.aim[0]].name if len(self.aim) == 1 else "the %d parts belong" % len(self.aim))
                if self.aim else "Click the part you want to place, on the side that will touch the model. After that, click the spot where it belongs.")
        self.b_spot.setText("Click the part, where it will touch" if on and not self.aim else "Now click the spot where it goes" if on else "Click where it goes...")
        self.draw()

    def aimed(self, part, face, point) -> bool:
        """A click in the 3D view while a part waits for its spot. Returns whether it was used."""
        if self.aim is None:
            return False
        s = self.parts[part].surface()
        a, b, c = s.vertices[s.faces[face]]
        n = np.cross(b - a, c - a)
        n = n / max(np.linalg.norm(n), 1e-12)
        if not self.aim:
            self.w._select_rows([part])
            self.aim, self.grip = [part], (np.array(point, float), n)
            self._show_aim()
            return True
        rows, parts, grip = self.aim, list(self.parts), self.grip
        rest = [i for i, p in enumerate(parts) if i not in rows and p.visible]
        self.b_spot.setChecked(False)
        self.w.jobs.run("Fitting at the spot", lambda p, c: ao.fit_at(parts, rows, rest, point, n, part, grip, p, c), self.w.start_preview)
        return True

    def next_place(self):
        rows = self.w.selected_rows()
        new = ao.next_place(self.parts, rows) if rows else None
        if new is None:
            return self.w.say("Select a part that has other possible places. Automatic assembly and Fit selected find them.", "warning")
        self.w.session.begin("Next place")
        self.w.session.doc.parts = new
        self.w.session.commit()
        self.w._select_rows(rows)
        self.w.redraw()

    def accept(self):
        rows = [i for i in self.w.selected_rows() if (self.parts[i].metadata.get("placement") or {}).get("status") in (asm.UNCERTAIN, asm.UNPLACED)]
        if not rows:
            return self.w.say("Select parts that are marked 'Check!' first.", "warning")
        self.w.session.begin("Accept place")
        for i in rows:
            p = self.parts[i]
            p.metadata = {**p.metadata, "placement": {**p.metadata["placement"], "status": "manual", "basis": "Checked by you", "reason": ""}}
        self.w.session.commit()
        self.w._select_rows(rows)

    # Checking -------------------------------------------------------------
    def stale(self):
        """Forget the last check, and a wait for a click, when the parts have changed."""
        if self.aim is not None and not (len(self.parts) == len(self.aim_parts) and all(a is b for a, b in zip(self.parts, self.aim_parts))):
            self.aim = None
            self.b_spot.setChecked(False)
        if self.check and not (len(self.parts) == len(self.checked_parts) and all(a is b for a, b in zip(self.parts, self.checked_parts))):
            self.check = None
            self.report.setText("The parts have changed. Check again for a new result.")
            self.steps.clear()
            self.slide.setValue(0)

    def run_check(self):
        parts = list(self.parts)
        rows = [i for i, p in enumerate(parts) if p.visible]
        if len(rows) < 2:
            return self.w.say("At least two visible parts are needed.", "warning")

        def done(c):
            self.check, self.checked_parts = c, parts
            text = c.text()
            self.report.setText("\n".join(text.split("\nSuggested order:")[0].split("\n")[:24]))
            self.steps.blockSignals(True)
            self.steps.clear()
            if c.plan:
                self.steps.addItem("1. %s (start)" % c.names[c.plan.base])
                for k, s in enumerate(c.plan.steps, 2):
                    it = QListWidgetItem("%d. %s%s" % (k, " + ".join(c.names[i] for i in s.rows), "" if s.free else "  [push]" if s.press else "  [BLOCKED]"))
                    it.setToolTip("Moves %s%s" % (name_direction(s.direction), c.why(s)))
                    if not s.free and not s.press:
                        it.setForeground(Qt.red)
                    self.steps.addItem(it)
            self.steps.blockSignals(False)
            for x in text.split("\n"):
                self.w.log.appendPlainText(x)
            self.draw()
        self.w.jobs.run("Checking the assembly", lambda p, c: ao.check(parts, rows, p, c), done)

    def _step(self):
        k = self.steps.currentRow()
        return self.check.plan.steps[k - 1] if self.check and self.check.plan and 1 <= k <= len(self.check.plan.steps) else None

    def _step_chosen(self, k):
        self.slide.blockSignals(True)
        self.slide.setValue(0)
        self.slide.blockSignals(False)
        s = self._step()
        self.w.view.set_shift({})
        if s is None:
            return self.draw()
        self.w.ui_busy = True
        self.w.part_tree.clearSelection()
        self.w.ui_busy = False
        self.w._select_rows(s.rows)
        self.draw()

    def _slide_part(self):
        s = self._step()
        if s is not None:
            d = -s.direction * (s.distance + 10) * self.slide.value() / 100
            self.w.view.set_shift({i: d for i in s.rows})

    def draw(self):
        """Marks in the 3D view that belong to this workspace."""
        self.show_hint()
        v, w = self.w.view, self.w
        on = w.tools.currentWidget() is self
        self.stale()
        preview = w.preview if w.preview is not None and not w.b_original.isChecked() else None
        c = self.check if on and preview is None else None
        hits = [x[3] for x in c.collisions if len(x[3])] if c and self.show_hits.isChecked() else []
        s = self._step() if c else None
        if s is not None and not s.free:
            hits += [self._held(s)]
        if preview is not None:
            marks = getattr(preview, "marks", None)
            if preview.issues:
                marks = np.concatenate([i.points for i in preview.issues])
        else:
            marks = w.issue_points()
        v.show_marks(np.concatenate(hits) if hits else marks)
        v.show_marks(c.mating if c and self.show_mating.isChecked() else None, "#35c46a", "mating", 4)
        ghost = on and self.ghost.isChecked() and w.preview is None and w.selected_rows()
        if self.aim and on:                     # the part itself must not hide the spot
            v.set_ghosts(set(range(len(self.parts))) - set(self.aim))
        else:
            v.set_ghosts(set(w.selected_rows()) if ghost else None)
        shown = w.shown() if on or preview is not None else []
        v.show_boxes([p.bounds() for p in shown if p.visible and len(p.vertices)
                      and (p.metadata.get("placement") or {}).get("status") in (asm.UNCERTAIN, asm.UNPLACED)])
        if s is not None:
            b = np.array([self.parts[i].bounds() for i in s.rows])
            centre = (b[:, 0].min(0) + b[:, 1].max(0)) / 2
            n = max(s.distance + 10, 15)
            v.show_arrow(centre - s.direction * (n + 10), s.direction, n, "#2fb5a4" if s.free or s.press else "#ff3b30")
        else:
            v.show_arrow()
        if c is None and v.shift:
            v.set_shift({})

    def _held(self, s):
        """Points of the parts in the way that a blocked step would run into."""
        from ..geometry.insertion import Paths
        if not hasattr(s, "held"):
            p = Paths(self.parts, {i: np.eye(4) for i in [*s.rows, *s.blockers]})
            pts = []
            for i in s.rows:
                for j in s.blockers:
                    pts.append(p.hit_points(i, j, -s.direction))
            s.held = np.concatenate(pts) if pts else np.zeros((0, 3))
        return s.held

    def save_report(self, path=None):
        if not self.check:
            return self.w.say("Check the assembly first.", "warning")
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save report", "assembly-report.txt", "*.txt")
        if path:
            text = self.check.text() + "\n\nParts\n" + "\n".join("- %s: %s" % (p.name, fit_tip(p).replace("\n", "; ") or "no record") for p in self.parts)
            log = next((h["journal"] for h in reversed(self.w.session.history) if h.get("journal")), [])
            if log:
                text += "\n\nPlaces taken and turned down in the last automatic assembly\n" + "\n".join("- " + x for x in log)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            self.w.say("Saved the report to %s." % path)

    # Making room ----------------------------------------------------------
    def _preset(self):
        v = self.preset.currentData()
        for x in (self.faces, self.walls):
            x.setEnabled(v is None)
            if v is not None:
                x.setValue(v)

    def _mode(self):
        m = self.mode.currentData()
        self.b_room.setEnabled(m != "none")
        if m == "manual":
            self.preset.setCurrentIndex(self.preset.count() - 1)

    def make_room(self):
        mode, rows, parts = self.mode.currentData(), self.w.selected_rows(), list(self.parts)
        if mode == "none":
            return
        self.stale()
        if not rows and mode == "relief" and self.check and self.check.plan:
            rows = [i for s in self.check.plan.steps if not s.free for i in s.rows]
        if not rows:
            return self.w.say("Select the part that needs room first." if mode != "relief" else
                              "Select the part that cannot be inserted, or check the assembly first.", "warning")
        kind = "relief" if mode == "relief" else "surface"
        f, k, c = self.faces.value(), self.walls.value(), self.check
        self.w.jobs.run("Making room", lambda p, x: ao.make_room(parts, rows, kind, f, k, c, p, x), self.w.start_preview)

    def restore(self):
        rows = [i for i in self.w.selected_rows() if self.parts[i].metadata.get("changes")]
        if not rows:
            return self.w.say("Select a part that was trimmed.", "warning")
        if self.w.session.restore_shapes(rows):
            self.w._select_rows(rows)
            self.w.say("Restored the original shape of %d parts." % len(rows))
        else:
            self.w.say("The original shape was not found.", "error")

    # Pictures --------------------------------------------------------------
    def pictures(self):
        p = self.w.picture
        if p.items:
            p.wanted = not p.isVisible()
            p.setVisible(p.wanted)
        else:
            p.dialog()

    def find_view(self):
        pv, w = self.w.picture, self.w
        cur, parts, pal = pv.current, [p for p in w.shown() if p.visible], list(w.session.doc.palette)
        if not cur or not parts:
            return

        def work(p, c):
            return picture.Comparer(cur["rgba"], cur["box"]).find(parts, pal, p, c)

        def done(v):
            cur["view"] = v
            if v.outline < 0.75:
                pv.result.setText("No side of this arrangement looks like the picture (outline %.0f %%). If the background is busy, mark the "
                                  "model with a box and try again." % (100 * v.outline))
            else:
                pv.result.setText("Closest view found. Outline agrees to %.0f %%, colors to %.0f %%." % (100 * v.outline, 100 * v.color))
            w.view.look_from(v.direction, v.up)
        w.jobs.run("Comparing with the picture", work, done)

    def show_hint(self):
        """Say what pictures are there, and ask for one only when there is none or when they did not settle everything."""
        items = self.w.picture.items
        n, own = len(items), sum("inner" in i for i in items)
        fresh = [i for i in items if not i.get("tried")]
        o = ao.open_ends([p for p in self.w.shown() if p.visible]) if hasattr(self.w, "session") else None
        use = "They are" if n > 1 else "It is"
        self.pic_note.setText(
            ("This file brings %s of the model. " % count(own, "picture") if own else "") + use +
            " used after the search, to choose when a part fits in several places." if n else
            "<b>No picture yet.</b> If you have a photo of the finished print, add it here. It helps to choose when a part fits in "
            "several places. It does not make the search faster.")
        self.hint.setVisible(bool(o))
        self.b_hint.setVisible(bool(o))
        if not o:
            return
        if not (o["guess"] or o["unplaced"] or o["separate"]):
            self.b_hint.setVisible(False)
            text = "<b>Every other part has a place.</b> "
            if o["extra"]:
                text += "%s marked 'Extra?', such as a dowel or a spare. " % ("1 part is" if o["extra"] == 1 else "%d parts are" % o["extra"])
            if o["version"]:
                text += "%s marked 'Not used', because the file holds something twice, or it does not belong to the figure. " % ("1 part is" if o["version"] == 1 else "%d parts are" % o["version"])
            return self.hint.setText(text + "Point at one in the list to see why. Nothing was removed.")
        left = [text % o[k] for k, text in (("guess", "%d parts are a best guess"), ("unplaced", "%d have no place"),
                                            ("extra", "%d may be extras"), ("version", "%d were not used"), ("separate", "%d more pieces stand beside the largest one")) if o[k]]
        text = "<b>Not everything is settled:</b> " + ", ".join(left) + ". "
        if o["choice"] and fresh:
            text += "%d fit in several places, and the picture may show which one is right." % o["choice"]
            do = "Use the %s for all uncertain parts" % ("pictures" if n > 1 else "picture")
        elif o["choice"]:
            text += ("The pictures did not settle it. Another one may: " if n else "A picture can help: ") + \
                "%d fit in several places. Best is a photo of the whole print against a plain background." % o["choice"]
            do = "Add another picture..." if n else "Add a picture of the finished print..."
        else:
            text += "A picture beside the model helps you place the rest by hand. The app cannot join these from a picture by itself."
            do = "Turn the model to the picture" if n else "Add a picture of the finished print..."
        if self.w.preview is not None:
            text += " Keep the result first."
        self.hint.setText(text)
        self.b_hint.setText(do)

    def help_by_picture(self):
        pv = self.w.picture
        o = ao.open_ends([p for p in self.parts if p.visible])
        if not pv.items or o and o["choice"] and all(i.get("tried") for i in pv.items):
            pv.dialog()
        if not pv.current:
            return
        pv.wanted = True
        pv.show()
        if not (o and o["choice"]):
            self.find_view()
        elif any(not i.get("tried") for i in pv.items):
            self.choose_by_picture(True)

    def choose_by_picture(self, every=False):
        """The selected part, or all uncertain ones."""
        pv, w = self.w.picture, self.w
        cur, parts, pal = pv.current, list(self.parts), list(w.session.doc.palette)
        rows = None if every else w.selected_rows() or None
        some = [parts[i] for i in rows] if rows else [p for p in parts if (p.metadata.get("placement") or {}).get("status") == asm.UNCERTAIN]
        if not cur or not any((p.metadata.get("placement") or {}).get("others") for p in some):
            return w.say("Load a picture first. It can only choose for parts that fit in several places.", "warning")

        def done(o):
            self._shown_picture(o, items)
            self.show_hint()
            pv.result.setText(" ".join(o.notes[:6]))
            if o.focus:
                w.start_preview(o)
            else:
                for n in o.notes:
                    w.say(n)
        items = list(pv.items) if every else []
        if every:
            return w.jobs.run("Comparing places with the pictures", lambda p, c: ao.choose_by_pictures(parts, rows, pal, items, p, c), done)
        w.jobs.run("Comparing places with the picture", lambda p, c: ao.choose_by_picture(parts, rows, pal, cur["rgba"], cur["box"], p, c), done)
