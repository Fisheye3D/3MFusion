"""The main window. It wires widgets to operations and holds no geometry code."""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSplitter, QStackedWidget,
                               QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_NAME, TAGLINE, __version__
from ..geometry.areas import Areas, usual_detail
from ..geometry.boundary import brush
from ..geometry.connectors import PinSettings, test_coupon
from ..geometry.issues import report as issue_report
from ..geometry.partition import QUALITY, SplitSettings, Strategy
from ..io.write import lost_metadata, write_3mf, write_each, write_zip
from ..model import Color, Part
from . import operations as ops
from .options_panel import OptionsPanel, read
from .assemble_panel import AssemblePanel, fit_text, fit_tip, open_directions
from .jobs import Jobs
from .picture_view import PictureView
from .session import Session
from .theme import DARK, LIGHT, palette, style
from .viewport import Viewport
from .widgets import LoadingPage, Panel, button, choice, count, label, number, row, swatch

log = logging.getLogger("3mfusion")
# Samples and licences: next to the packaged program, or in the source checkout.
HOME = Path(getattr(sys, "_MEIPASS", None) or Path(__file__).resolve().parents[3])
MODELS = "3D models (*.3mf *.stl *.obj)"
PROJECT = "3MFusion project (*.3mfusion)"
MAX_REGION_ROWS = 200
WORKSPACES = ["Color Splitter", "Assemble", "Manual Cut", "Connectors", "Repair", "Options"]


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None, recover: bool = True):
        super().__init__()
        self.prefs = settings or QSettings("3MFusion", "3MFusion")
        self.session = Session()
        self.jobs = Jobs(self)
        self.preview: ops.Outcome | None = None
        self.analysis = ops.Analysis([], [], [])
        self.hidden_colors: set[int] = set()
        self.ui_busy = False
        self.issues: list = []                  # problem areas found by the last inspection or split
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.resize(1440, 900)
        self._build()
        self.apply_theme(self.prefs.value("theme", "dark"))
        self.session.changed.connect(self.refresh)
        j = self.jobs
        j.started.connect(self._job_started)
        j.progressed.connect(self._job_progress)
        j.finished.connect(self._job_finished)
        j.failed.connect(lambda m: self.say(m, "error"))
        j.cancelled.connect(lambda: self.say("Cancelled. Nothing was changed.", "warning"))
        self.autosave_path = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or ".") / "recovery.3mfusion"
        self.autosave = QTimer(self)
        self.autosave.timeout.connect(self.save_recovery)
        self.set_autosave(read(self.prefs, "autosave"))
        self.refresh()
        if recover and self.autosave_path.exists():
            QTimer.singleShot(200, self.offer_recovery)

    # Construction ---------------------------------------------------------
    def _action(self, text, slot, key=None, tip=""):
        a = QAction(text, self)
        a.triggered.connect(lambda *_: slot())
        if key:
            a.setShortcut(QKeySequence(key))
        a.setToolTip("%s%s" % (tip or text, " (%s)" % QKeySequence(key).toString(QKeySequence.NativeText) if key else ""))
        self.addAction(a)
        return a

    def _build(self):
        A = self._action
        self.a_new = A("New", self.new_project, QKeySequence.New, "Start an empty project")
        self.a_open = A("Open", self.open_project, QKeySequence.Open, "Open a 3MFusion project")
        self.a_save = A("Save", self.save, QKeySequence.Save, "Save the project")
        self.a_saveas = A("Save As...", lambda: self.save(True), "Ctrl+Shift+S")
        self.a_import = A("Import", self.import_dialog, "Ctrl+I", "Add 3MF, STL or OBJ files")
        self.a_undo = A("Undo", self.session.undo, QKeySequence.Undo)
        self.a_redo = A("Redo", self.session.redo, "Ctrl+Y")
        self.a_fit = A("Fit view", lambda: self.view.fit(), "F", "Show the whole model")
        exp = QMenu(self)
        for text, slot in (("Combined 3MF, parts kept together...", lambda: self.export_3mf(True)),
                           ("3MF with separate objects...", lambda: self.export_3mf(False)),
                           ("One STL per part...", lambda: self.export_each("stl")),
                           ("One 3MF per part...", lambda: self.export_each("3mf")),
                           ("ZIP of STL files...", lambda: self.export_zip("stl")),
                           ("ZIP of 3MF files...", lambda: self.export_zip("3mf"))):
            exp.addAction(text, slot)
        self.a_export = QAction("Export", self)
        self.a_export.setMenu(exp)
        self.a_export.setToolTip("Save the parts for your slicer")
        self.recent_menu = QMenu("Recent projects", self)
        m = self.menuBar().addMenu("File")
        m.addActions([self.a_new, self.a_open])
        m.addMenu(self.recent_menu)
        m.addActions([self.a_save, self.a_saveas])
        m.addSeparator()
        m.addAction(self.a_import)
        m.addAction(self.a_export)
        m.addSeparator()
        m.addAction(A("Quit", self.close, QKeySequence.Quit))
        m = self.menuBar().addMenu("Edit")
        m.addActions([self.a_undo, self.a_redo])
        m = self.menuBar().addMenu("View")
        m.addAction(self.a_fit)
        self.a_theme = A("Switch between dark and light", self.toggle_theme)
        m.addAction(self.a_theme)
        m = self.menuBar().addMenu("Help")
        m.addAction(A("How to place a part by hand (website)", open_directions))
        m.addAction(A("Third-party licences", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(HOME / "THIRD-PARTY-NOTICES.txt")))))
        m.addAction(A("About 3MFusion", self.about))

        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setContextMenuPolicy(Qt.PreventContextMenu)
        self.addToolBar(tb)
        tb.addActions([self.a_new, self.a_open, self.a_save])
        tb.addSeparator()
        tb.addActions([self.a_import, self.a_export])
        tb.widgetForAction(self.a_export).setPopupMode(tb.widgetForAction(self.a_export).ToolButtonPopupMode.InstantPopup)
        tb.addSeparator()
        tb.addActions([self.a_undo, self.a_redo])
        tb.addSeparator()
        grp = QActionGroup(self)
        self.ws_actions = []
        for i, n in enumerate(WORKSPACES):
            a = A(n, lambda i=i: self.set_workspace(i), "Ctrl+%d" % (i + 1), n + " workspace")
            a.setCheckable(True)
            grp.addAction(a)
            tb.addAction(a)
            self.ws_actions.append(a)
        self.ws_actions[0].setChecked(True)

        # Left: parts, then colors and regions
        left = QWidget(objectName="panel")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.addWidget(label("Parts", "heading"))
        self.part_tree = QTreeWidget()
        self.part_tree.setHeaderLabels(["Name", "Fit", "Triangles"])
        self.part_tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.part_tree.setColumnWidth(0, 140)
        self.part_tree.setColumnWidth(1, 92)
        self.part_tree.itemChanged.connect(self._part_edited)
        self.part_tree.itemSelectionChanged.connect(self._selection_changed)
        self.part_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.part_tree.customContextMenuRequested.connect(self._part_menu)
        ll.addWidget(self.part_tree, 2)
        ll.addWidget(label("Colors and regions", "heading"))
        self.color_tree = QTreeWidget()
        self.color_tree.setHeaderLabels(["Color", "Hex", "Regions"])
        self.color_tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.color_tree.setColumnWidth(0, 150)
        self.color_tree.setColumnWidth(1, 70)
        self.color_tree.setToolTip("Tick to show or hide. Select to highlight, then split only the selection.\nDouble-click a name to change it.")
        self.color_tree.itemChanged.connect(self._color_edited)
        self.color_tree.itemSelectionChanged.connect(self._selection_changed)
        ll.addWidget(self.color_tree, 3)
        ll.addWidget(row(button("All", self.color_tree.selectAll, "Select every color"),
                         button("Invert", self.invert_colors, "Swap selected and unselected colors"),
                         button("Isolate", self.isolate_colors, "Hide every color except the selected ones"),
                         button("Show all", self.show_all_colors, "Show every color and part")))
        self.tolerance = number(20, 0, 200, 5, "", "How different two colors may be and still count as the same (RGB distance)", 0)
        ll.addWidget(row(button("Merge selected", self.merge_colors, "Give the selected colors one color"),
                         button("Match similar", self.match_colors, "Merge colors closer than this tolerance"), self.tolerance))

        # Centre
        self.view = Viewport()
        self.view.clicked.connect(self._clicked)
        self.view.clicked_empty.connect(self._clicked_empty)
        self.view.stroke.connect(self._stroke)
        center = QWidget(objectName="central")
        cl = QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        self.picture = PictureView()
        self.middle = QSplitter(Qt.Horizontal)
        self.middle.addWidget(self.view)
        self.middle.addWidget(self.picture)
        self.middle.setSizes([600, 300])
        self.middle.setCollapsible(0, False)
        cl.addWidget(self.middle, 1)
        self.preview_bar = QWidget(objectName="panel")
        pl = QHBoxLayout(self.preview_bar)
        pl.setContentsMargins(12, 8, 12, 8)
        self.preview_label = label("")
        pl.addWidget(self.preview_label, 1)
        self.b_original = button("Show original", lambda on: self.redraw(), "Compare with the model before this change", checkable=True)
        self.b_discard = button("Discard", self.discard_preview, "Go back to how it was")
        self.b_keep = button("Keep result", self.keep_preview, "Use this result. You can still undo it.", primary=True)
        for b in (self.b_original, self.b_discard, self.b_keep):
            pl.addWidget(b)
        cl.addWidget(self.preview_bar)
        bar = QWidget(objectName="panel")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 6, 12, 6)
        self.explode = QSlider(Qt.Horizontal)
        self.explode.setRange(0, 150)
        self.explode.setMaximumWidth(220)
        self.explode.setToolTip("Move the parts apart on screen. Exported positions do not change.")
        self.explode.valueChanged.connect(lambda v: self.view.set_explode(v / 100))
        self.show_borders = QCheckBox("Color borders")
        self.show_borders.setChecked(True)
        self.show_borders.toggled.connect(lambda _: self.redraw())
        self.stats = label("", "muted", False)
        bl.addWidget(label("Spread parts", wrap=False))
        bl.addWidget(self.explode)
        bl.addWidget(self.show_borders)
        bl.addStretch(1)
        bl.addWidget(self.stats)
        cl.addWidget(bar)

        # Right
        self.tools = QStackedWidget()
        self.asm = AssemblePanel(self)
        self.picture.find.connect(self.asm.find_view)
        self.picture.choose.connect(self.asm.choose_by_picture)
        self.picture.changed.connect(self._picture_changed)
        for make in (self._splitter_panel, lambda: self.asm, self._cut_panel, self._pin_panel, self._repair_panel):
            self.tools.addWidget(make())
        self.options = OptionsPanel(self)
        self.tools.addWidget(self.options)

        # Bottom
        bottom = QWidget(objectName="panel")
        ol = QVBoxLayout(bottom)
        ol.setContentsMargins(12, 8, 12, 8)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress_text = QLabel("Ready")
        self.b_cancel = button("Cancel", self.jobs.cancel, "Stop the current operation")
        self.b_cancel.setFixedWidth(90)
        self.progress.setFixedWidth(320)
        self.progress.setFormat("")
        self.time_text = label("", "muted", False)
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(lambda: self.time_text.setText(self.jobs.time_text()))
        strip = row(self.progress_text, self.time_text, self.progress, self.b_cancel)
        strip.layout().setStretch(0, 1)
        ol.addWidget(strip)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        ol.addWidget(self.log)

        h = QSplitter(Qt.Horizontal)
        for w in (left, center, self.tools):
            h.addWidget(w)
        h.setSizes([310, 810, 320])
        h.setStretchFactor(1, 1)
        for i in range(3):
            h.setCollapsible(i, False)
        v = QSplitter(Qt.Vertical)
        v.addWidget(h)
        v.addWidget(bottom)
        v.setSizes([720, 150])
        v.setStretchFactor(0, 1)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._welcome())
        self.pages.addWidget(v)
        self.loading = LoadingPage(self.jobs)
        self.pages.addWidget(self.loading)
        self.setCentralWidget(self.pages)

    def _welcome(self):
        w = QWidget(objectName="central")
        o = QVBoxLayout(w)
        o.addStretch(2)
        box = QVBoxLayout()
        box.setSpacing(10)
        box.addWidget(label(APP_NAME, "welcomeTitle"))
        box.addWidget(label(TAGLINE, "welcomeTag"))
        box.addSpacing(16)
        box.addWidget(button("Import a painted 3MF...", self.import_dialog, "3MF, STL or OBJ", primary=True))
        box.addWidget(button("Import STL or OBJ parts to assemble...", lambda: (self.set_workspace(1), self.import_dialog())))
        box.addWidget(row(button("Open project...", self.open_project),
                          button("New empty project", lambda: self.pages.setCurrentIndex(1))))
        samples = sorted((HOME / "samples").glob("*.3mf"))
        if samples:
            box.addSpacing(8)
            box.addWidget(label("Try a sample model", "muted"))
            box.addWidget(row(*[button(f.stem.split("-")[-1].title(), lambda _=False, f=f: self.import_files([str(f)]),
                                       f.stem.replace("-", " ").title()) for f in samples]))
        box.addSpacing(8)
        box.addWidget(label("Recent projects", "muted"))
        self.recent_box = QVBoxLayout()
        box.addLayout(self.recent_box)
        box.addWidget(label("You can also drop files anywhere in this window. Your models stay on this computer.", "muted"))
        mid = QHBoxLayout()
        mid.addStretch(1)
        holder = QWidget()
        holder.setLayout(box)
        holder.setFixedWidth(430)
        mid.addWidget(holder)
        mid.addStretch(1)
        o.addLayout(mid)
        o.addStretch(3)
        return w

    def _splitter_panel(self):
        p = Panel()
        p.add(label("Color Splitter", "heading"),
              label("Turn painted areas into solid parts that you print one filament at a time.", "muted"))
        p.section("1. Clean up the borders")
        self.s_strength = p.field("Smoothing", number(1.0, 0.1, 10, 0.25, tip="Wiggles shorter than about twice this length are removed."))
        self.s_grow = p.field("Push or pull", number(0, -15, 15, 0.25, tip="Moves the border of the selected colors outwards, or inwards "
                                                     "when negative. The limit is 1.5 times the smoothing."))
        p.add(button("Preview smoother borders", self.run_smooth, "Smooths the selected colors, or all of them when none is selected."))
        self.b_brush = button("Paint brush", self._toggle_brush, "Drag on the model to repaint the surface in the selected color.", checkable=True)
        self.brush_size = number(1.5, 0.1, 50, 0.25, tip="Brush radius")
        p.add(row(self.b_brush, self.brush_size))
        self.b_stray = button("Find stray spots with AI", self.run_stray, "For models whose paint was made from a picture. A small AI on this computer looks for specks that "
                              "nobody painted,\nand tells them from real details such as the light spot in an eye. You see its proposal first, and nothing "
                              "changes until you keep it.\nSelect colors on the left to look at those only.")
        self.stray_level = choice([("Careful", "careful"), ("Normal", "normal")], "Careful: only what is almost surely stray.\nNormal: finds more, and now and then takes a real detail along.")
        self.stray_row = row(self.b_stray, self.stray_level)
        p.add(self.stray_row)
        p.section("Pick an area by its shape")
        self.b_fill = button("Smart fill", self._toggle_fill, "Click on the model. The selection spreads over the surface until it meets a crease "
                             "sharper than the angle.\nCtrl and click adds another area, or takes one away again.", checkable=True)
        p.add(self.b_fill)
        self.fill_angle = QSlider(Qt.Horizontal)
        self.fill_angle.setRange(2, 120)
        self.fill_angle.setValue(30)
        self.fill_angle.setToolTip("A small angle picks a small area, a large one spreads further. At the far right everything that is connected is picked.")
        self.fill_label = label("30°", wrap=False)
        self.fill_label.setMinimumWidth(34)
        p.field("Angle", row(self.fill_angle, self.fill_label))
        self.fill_detail = p.field("Ignore bumps under", number(0, 0, 20, 0.25, tip="Knitting, fur and other fine texture below this size does not stop the "
                                                                "selection. Auto suits the size of the part."))
        self.fill_detail.setSpecialValueText("Auto")
        self.fill_outer = QCheckBox("Stop at outer edges too")
        self.fill_outer.setToolTip("For boxes and other shapes with sharp edges that stick out. Otherwise only creases that go inwards count.")
        self.b_fill_cut = button("Cut it off as its own part", self.cut_area, "Uses the method, clearance and quality chosen below. Nothing changes until you "
                                 "keep the result.")
        self.b_fill_paint = button("Paint it", self.paint_area, "Gives the area the color selected on the left.")
        p.add(self.fill_outer, row(self.b_fill_cut, self.b_fill_paint))
        self.fill, self._areas = None, None         # {"row", "part", "clicks", "mask"}, and the shape of the part last looked at
        self.fill_timer = QTimer(self, singleShot=True, interval=60)
        self.fill_timer.timeout.connect(self._fill_again)
        self.fill_angle.valueChanged.connect(lambda v: (self.fill_label.setText("%d°" % v), self.fill_timer.start()))
        self.fill_detail.valueChanged.connect(lambda _: self.fill_timer.start())
        self.fill_outer.toggled.connect(lambda _: self.fill_timer.start())
        p.section("2. Choose how to cut")
        self.s_method = p.field("Method", choice([("Through the body", Strategy.THROUGH), ("Shallow inlay", Strategy.INLAY),
                                                  ("Straight in one direction", Strategy.DIRECTED)],
                                "Through the body: parts fill the whole model and meet half way inside.\n"
                                "Shallow inlay: each color becomes a thin piece that sits in a pocket.\n"
                                "Straight in one direction: pieces have straight walls and pull straight out."))
        self.s_depth = p.field("Depth", number(2.0, 0.2, 200, 0.2, tip="How far the pieces reach into the model."))
        self.s_dir = p.field("Pull out towards", choice([("Up (+Z)", (0, 0, 1)), ("Down (-Z)", (0, 0, -1)), ("Right (+X)", (1, 0, 0)),
                                                         ("Left (-X)", (-1, 0, 0)), ("Back (+Y)", (0, 1, 0)), ("Front (-Y)", (0, -1, 0)),
                                                         ("The current view", None)]))
        self.s_gap = p.field("Clearance", number(0.0, 0, 2, 0.05, tip="Total gap between mating faces. 0.1 to 0.2 mm suits many printers. "
                                                 "0 keeps an exact fit, which you can glue or adjust in your slicer."))
        self.s_quality = p.field("Quality", choice([("Draft, fastest", "draft"), ("Standard", "standard"), ("Fine, slowest", "fine")],
                                                   "Sampling step of the cut faces: 0.6, 0.35 or 0.2 mm. The outside of the model always keeps its exact shape."))
        self.s_quality.setCurrentIndex(1)
        self.s_small = p.field("Smallest detail", number(0.0, 0, 5, 0.1, tip="0 keeps every painted detail, however small. That is the normal setting.\n"
                                                         "With 0.4, painted areas that are nowhere as wide as 0.4 mm take the color around them.\n"
                                                         "The messages list how many areas of which color that changes. The model in your project keeps its paint."))
        self.s_region = QCheckBox("Make every region its own part")
        self.s_region.setToolTip("Otherwise all regions of one color form one part.")
        self.s_only = QCheckBox("Split off only what is selected")
        self.s_only.setToolTip("Uses the colors or regions selected on the left or in the 3D view.")
        p.add(self.s_region, self.s_only)
        p.section("3. Preview and check")
        self.b_split = button("Preview split", self.run_split, "Nothing changes until you keep the result.", primary=True)
        p.add(self.b_split)
        self.result = label("", "muted")
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        p.add(self.result)
        p.end()
        self.s_method.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        return p

    def _cut_panel(self):
        p = Panel()
        p.add(label("Manual Cut", "heading"), label("Cut the selected parts with a flat plane. Both sides get closed faces.", "muted"))
        self.c_axis = p.field("Plane across", choice([("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))]))
        self.c_axis.setCurrentIndex(2)
        self.c_tilt = p.field("Tilt", number(0, -89, 89, 5, "°", "Leans the plane towards the next axis"))
        self.c_pos = p.field("Position", number(0, -5000, 5000, 1))
        self.c_slide = QSlider(Qt.Horizontal)
        self.c_slide.setRange(0, 1000)
        self.c_slide.setValue(500)
        p.add(self.c_slide)
        self.c_keep = p.field("Keep", choice([("Both sides", "both"), ("Upper side", "above"), ("Lower side", "below")],
                                             "The upper side is the one with the larger coordinate"))
        p.add(button("Preview cut", self.run_cut, primary=True))
        self.c_slide.valueChanged.connect(self._slide_plane)
        self.c_axis.currentIndexChanged.connect(lambda _: self._slide_plane(self.c_slide.value()))
        self.c_tilt.valueChanged.connect(lambda _: self._draw_plane())
        self.c_pos.valueChanged.connect(lambda _: self._draw_plane())
        p.end()
        return p

    def _pin_panel(self):
        p = Panel()
        p.add(label("Connectors", "heading"), label("Adds pins to one part and matching sockets to its neighbour, so that they line up when you "
                                                    "glue them. Select two parts that touch.", "muted"))
        self.p_shape = p.field("Shape", choice([("Round", False), ("Square, cannot turn", True)]))
        self.p_count = p.field("Pins", number(2, 1, 12, 1, "", decimals=0))
        self.p_dia = p.field("Width", number(4, 1, 50, 0.5))
        self.p_len = p.field("Length", number(5, 1, 100, 0.5, tip="How far a pin reaches into the other part"))
        self.p_gap = p.field("Clearance", number(0.2, 0, 2, 0.05, tip="Socket width minus pin width. Print the fit test to find your value."))
        self.p_wall = p.field("Wall", number(1.0, 0.2, 20, 0.2, tip="Material that must remain around a socket"))
        self.p_swap = QCheckBox("Put the pins on the other part")
        p.add(self.p_swap, button("Preview pins", self.run_pins, primary=True))
        p.section("Fit test")
        p.add(label("A small strip with six sockets, from 0.1 to 0.4 mm clearance, and one pin. The notches count the sockets.", "muted"),
              button("Export fit test...", self.export_coupon))
        p.end()
        return p

    def _pin_settings(self):
        return PinSettings(int(self.p_count.value()), self.p_dia.value(), self.p_len.value(), self.p_gap.value(),
                           self.p_wall.value(), bool(self.p_shape.currentData()))

    def run_pins(self):
        rows = self.selected_rows()
        if len(rows) != 2:
            return self.say("Select exactly two parts that touch.", "warning")
        a, b = rows[::-1] if self.p_swap.isChecked() else rows
        parts, st = list(self.session.doc.parts), self._pin_settings()
        self.jobs.run("Adding connectors", lambda p, c: ops.pins(parts, a, b, st, p, c), self.start_preview)

    def export_coupon(self, path=None):
        path = path or self._save_as(".3mf", "Export fit test")
        if path:
            self._try(lambda: (write_3mf(test_coupon(self._pin_settings()), [Color("Any", (200, 200, 200))], path, assembled=False),
                               self.say("Exported the fit test to %s." % path)))

    def _repair_panel(self):
        p = Panel()
        p.add(label("Repair", "heading"), label("Works on the selected parts, or on all of them. The file you imported is never changed.", "muted"),
              button("Inspect", self.run_inspect, primary=True))
        self.r_text = label("", "muted")
        self.r_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.r_list = QListWidget()
        self.r_list.setToolTip("Select a problem to look at it. The red dots in the 3D view show where all of them are.")
        self.r_list.currentRowChanged.connect(self._look_at_issue)
        p.add(self.r_list, button("Save diagnostics...", self.save_diagnostics, "Writes every problem area with its place to a text file"))
        p.add(self.r_text)
        p.section("Mend")
        self.r_hole = p.field("Largest hole", number(20, 0.1, 10000, 5, tip="Larger holes are left open and reported"))
        p.add(button("Preview repair", lambda: self.run_fix("repair", self.r_hole.value()),
                     "Joins vertices, removes bad and duplicate faces, fixes directions and fills holes"))
        p.section("Simplify")
        self.r_tol = p.field("Allowed change", number(0.02, 0.001, 5, 0.01, tip="How far the surface may move", decimals=3))
        p.add(button("Preview simplify", lambda: self.run_fix("simplify", self.r_tol.value())))
        p.section("Rebuild")
        p.add(label("For meshes too broken to mend. Creates a new surface and loses details smaller than the step.", "muted"))
        self.r_step = p.field("Step", number(0.5, 0.1, 10, 0.1))
        p.add(button("Preview rebuild", lambda: self.run_fix("rebuild", self.r_step.value())))
        p.end()
        return p

    # Messages and jobs ----------------------------------------------------
    def say(self, text: str, level: str = "info"):
        mark = {"info": "", "warning": "Warning: ", "error": "Problem: "}[level]
        self.log.appendPlainText(mark + text)
        (log.error if level == "error" else log.info)("%s", text)
        if level == "error":
            self.progress_text.setText("Stopped. See the message below.")

    def _job_started(self, title):
        self.say(title + "...")
        self.progress_text.setText(title)
        self.time_text.setText(self.jobs.time_text())
        self.clock.start()
        self.progress.setValue(0)
        self._enable()

    def _load(self, title, names, work, done):
        """Run a job that reads files, with the loading page in front until the model is drawn."""
        back = self.pages.currentIndex()

        def leave():
            self.loading.end()
            if self.pages.currentWidget() is self.loading:
                self.pages.setCurrentIndex(back)

        def finish(result):
            self.loading.drawing()
            try:
                done(result)
            finally:
                leave()
        if self.jobs.run(title, work, finish, leave):
            self.loading.begin("Loading %s" % names)
            self.pages.setCurrentWidget(self.loading)

    def _job_progress(self, f, text):
        self.loading.advance(f, text)
        self.progress.setValue(int(f * 1000))
        if text:
            self.progress_text.setText(text)

    def _job_finished(self):
        if time.monotonic() - self.jobs.began > 20 and read(self.prefs, "tell_done"):
            QApplication.alert(self)            # does nothing when this window is the active one
        self.clock.stop()
        self.time_text.setText("")
        self.progress.setValue(0)
        self.progress_text.setText("Ready")
        self._enable()

    def _enable(self):
        busy, prev = self.jobs.busy, self.preview is not None
        self.tools.setEnabled(not busy and not prev)
        self.b_cancel.setEnabled(busy)
        for w in (self.part_tree, self.color_tree):
            w.setEnabled(not busy)
        for a in (self.a_new, self.a_open, self.a_import, self.a_save, self.a_saveas, *self.ws_actions):
            a.setEnabled(not busy and not prev)
        self.a_export.setEnabled(not busy and not prev and bool(self.session.doc.parts))
        self.a_undo.setEnabled(not busy and not prev and bool(self.session.undo_stack))
        self.a_redo.setEnabled(not busy and not prev and bool(self.session.redo_stack))
        self.preview_bar.setVisible(prev and not busy)

    # Drawing --------------------------------------------------------------
    def shown(self) -> list[Part]:
        if self.preview is not None and not self.b_original.isChecked():
            return self.preview.parts
        return self.session.doc.parts

    def refresh(self):
        """Bring every view up to date after the document changed."""
        doc = self.session.doc
        if self.fill is not None and not any(p.surface().faces is self.fill["faces"] for p in doc.parts[self.fill["row"]:self.fill["row"] + 1]):
            self.fill = None                # that part has changed
        self.analysis = ops.analyse(doc.parts)
        self.hidden_colors &= set(doc.used_colors())
        self.ui_busy = True
        self.part_tree.clear()
        for i, p in enumerate(doc.parts):
            it = QTreeWidgetItem([p.name, fit_text(p), "{:,}".format(len(p.faces))])
            it.setData(0, Qt.UserRole, i)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(0, Qt.Checked if p.visible else Qt.Unchecked)
            it.setIcon(0, swatch(doc.palette[p.color].rgb))
            b = np.ptp(p.bounds(), axis=0)
            it.setToolTip(0, "%s\n%.2f x %.2f x %.2f mm\nFrom: %s" % (p.group or p.name, *b, p.source or "this project"))
            it.setToolTip(1, fit_tip(p))
            if fit_text(p).startswith(("Check", "No place")):
                it.setForeground(1, QColor("#ffb020"))
            self.part_tree.addTopLevelItem(it)
        self.color_tree.clear()
        by: dict[int, list] = {}
        for i, info in enumerate(self.analysis.info):
            for r in info:
                by.setdefault(r["label"], []).append((i, r))
        for c in doc.used_colors():
            col, regs = doc.palette[c], sorted(by.get(c, []), key=lambda x: -x[1]["area"])
            it = QTreeWidgetItem([col.name, col.hex, str(len(regs))])
            it.setIcon(0, swatch(col.rgb))
            it.setData(0, Qt.UserRole, ("color", c))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(0, Qt.Unchecked if c in self.hidden_colors else Qt.Checked)
            if len(regs) > 1:
                for i, r in regs[:MAX_REGION_ROWS]:
                    ch = QTreeWidgetItem(["%.1f mm²" % r["area"] if r["area"] else doc.parts[i].name, "", ""])
                    ch.setData(0, Qt.UserRole, ("region", i, r["id"]))
                    ch.setToolTip(0, doc.parts[i].name)
                    it.addChild(ch)
            self.color_tree.addTopLevelItem(it)
        self.ui_busy = False
        if doc.parts:
            self.pages.setCurrentIndex(1)
        self.setWindowTitle("%s%s - %s" % (Path(self.session.path).name if self.session.path else "Untitled",
                                           " *" if self.session.dirty else "", APP_NAME))
        self._fill_recent()
        self._slide_plane(self.c_slide.value(), draw=False)
        self._enable()
        self.redraw()

    def redraw(self):
        parts = self.shown()
        current = parts is self.session.doc.parts
        self.view.show_parts(parts, self.session.doc.palette, self._highlight() if current else None,
                             self.hidden_colors if current else frozenset())
        seg = None
        if self.show_borders.isChecked():
            lines = self.analysis.borders if current else ops.analyse(parts).borders
            seg = [s for s, p in zip(lines, parts) if p.visible and len(s)]
        self.view.show_lines(np.concatenate(seg) if seg else None)
        self._draw_plane()
        self.asm.draw()
        if parts:
            b = np.array([p.bounds() for p in parts])
            size = b[:, 1].max(0) - b[:, 0].min(0)
            self.stats.setText("%s   %s   %s   %.1f x %.1f x %.1f mm" % (
                count(len(parts), "part"), count(sum(len(p.faces) for p in parts), "triangle"),
                count(len({c for p in parts for c in p.used_colors()}), "color"), *size))
        else:
            self.stats.setText("")

    def _highlight(self):
        if self.fill is not None:
            return [self.fill["mask"] if i == self.fill["row"] else None for i in range(len(self.session.doc.parts))]
        colors, regs = self.selected_colors(), self.selected_regions()
        if not colors and not regs:
            return None
        out = []
        for i, p in enumerate(self.session.doc.parts):
            m = np.isin(p.surface().labels, list(colors))
            if regs.get(i):
                m |= np.isin(self.analysis.region_ids[i], list(regs[i]))
            out.append(m)
        return out

    # Selection ------------------------------------------------------------
    def selected_rows(self) -> list[int]:
        return sorted(i.data(0, Qt.UserRole) for i in self.part_tree.selectedItems())

    def rows(self) -> list[int]:
        return self.selected_rows() or list(range(len(self.session.doc.parts)))

    def selected_colors(self) -> set[int]:
        return {d[1] for d in (i.data(0, Qt.UserRole) for i in self.color_tree.selectedItems()) if d[0] == "color"}

    def selected_regions(self) -> dict[int, set[int]]:
        out: dict[int, set[int]] = {}
        for it in self.color_tree.selectedItems():
            d = it.data(0, Qt.UserRole)
            if d[0] == "region":
                out.setdefault(d[1], set()).add(d[2])
        return out

    def _selection_changed(self):
        if not self.ui_busy:
            self.redraw()

    def _clicked(self, part, face, point, extend):
        if self.preview is not None or self.jobs.busy:
            return
        if self.asm.aimed(part, face, point):
            return
        if self.b_fill.isChecked():
            return self._fill_click(part, face, extend)
        if self.tools.currentIndex() == 0:
            rid = int(self.analysis.region_ids[part][face])
            lab = int(self.session.doc.parts[part].surface().labels[face])
            for k in range(self.color_tree.topLevelItemCount()):
                top = self.color_tree.topLevelItem(k)
                if top.data(0, Qt.UserRole)[1] != lab:
                    continue
                target = next((top.child(j) for j in range(top.childCount())
                               if top.child(j).data(0, Qt.UserRole) == ("region", part, rid)), top)
                self._pick_item(self.color_tree, target, extend)
        else:
            self._pick_item(self.part_tree, self.part_tree.topLevelItem(part), extend)

    def _pick_item(self, tree, item, extend):
        self.ui_busy = True
        was = item.isSelected()
        if not extend:
            tree.clearSelection()
        item.setSelected(not was if extend else True)
        tree.scrollToItem(item)
        self.ui_busy = False
        self.redraw()

    def _clicked_empty(self):
        if self.preview is None and self.asm.aim is None:
            self.fill = None
            self.ui_busy = True
            self.color_tree.clearSelection()
            self.part_tree.clearSelection()
            self.ui_busy = False
            self.redraw()

    def _part_edited(self, it, col):
        if self.ui_busy:
            return
        p = self.session.doc.parts[it.data(0, Qt.UserRole)]
        vis = it.checkState(0) == Qt.Checked
        if vis != p.visible:
            p.visible = vis
            self.redraw()
        elif it.text(0).strip() and it.text(0) != p.name:
            self.session.begin("Rename part")
            p.name = it.text(0).strip()
            self.session.commit()

    def _color_edited(self, it, col):
        d = it.data(0, Qt.UserRole)
        if self.ui_busy or d[0] != "color":
            return
        show = it.checkState(0) == Qt.Checked
        if show == (d[1] in self.hidden_colors):
            (self.hidden_colors.discard if show else self.hidden_colors.add)(d[1])
            self.redraw()
        elif it.text(0).strip() and it.text(0) != self.session.doc.palette[d[1]].name:
            self.session.begin("Rename color")
            self.session.doc.palette[d[1]].name = it.text(0).strip()
            self.session.commit()

    def _part_menu(self, pos):
        if self.jobs.busy or self.preview is not None or not self.selected_rows():
            return
        m = QMenu(self)
        m.addAction("Show only these", self.isolate_parts)
        m.addAction("Change color...", self.recolor)
        m.addAction("Duplicate", self.duplicate)
        m.addAction("Export as STL...", lambda: self.export_each("stl", True))
        m.addSeparator()
        m.addAction("Delete", self.delete)
        m.exec(self.part_tree.viewport().mapToGlobal(pos))

    def isolate_parts(self):
        rows = set(self.selected_rows())
        for i, p in enumerate(self.session.doc.parts):
            p.visible = i in rows
        self.refresh()

    def invert_colors(self):
        sel = self.selected_colors()
        self.ui_busy = True
        self.color_tree.clearSelection()
        for k in range(self.color_tree.topLevelItemCount()):
            it = self.color_tree.topLevelItem(k)
            it.setSelected(it.data(0, Qt.UserRole)[1] not in sel)
        self.ui_busy = False
        self.redraw()

    def isolate_colors(self):
        sel = self.selected_colors()
        if sel:
            self.hidden_colors = set(self.session.doc.used_colors()) - sel
            self.refresh()

    def show_all_colors(self):
        self.hidden_colors = set()
        for p in self.session.doc.parts:
            p.visible = True
        self.refresh()

    def merge_colors(self):
        sel = sorted(self.selected_colors())
        if len(sel) < 2:
            return self.say("Select at least two colors to merge.", "warning")
        self.session.begin("Merge colors")
        for c in sel[1:]:
            self.session.doc.merge_colors(sel[0], c)
        self.session.commit()

    def match_colors(self):
        self.session.begin("Match similar colors", tolerance=self.tolerance.value())
        n = self.session.doc.match_colors(self.tolerance.value())
        self.say("%d colors were merged." % n)
        self.session.commit()

    # Workspaces -----------------------------------------------------------
    def set_workspace(self, i: int):
        self.ws_actions[i].setChecked(True)
        self.tools.setCurrentIndex(i)
        if i == 5:
            self.options.sync()
            if self.pages.currentIndex() == 0:      # also reachable before anything is loaded
                self.pages.setCurrentIndex(1)
        if i != 0:
            self.b_brush.setChecked(False)
            self.b_fill.setChecked(False)
        if i != 1:
            self.asm.b_spot.setChecked(False)
        self._draw_plane()
        self.asm.draw()
        self._show_pictures()

    def _show_pictures(self):
        """Pictures belong to the assembly tools. They stay closed when somebody closed them."""
        p = self.picture
        p.setVisible(bool(p.items) and p.wanted and self.tools.currentIndex() == 1)

    def _method_changed(self):
        s = Strategy(self.s_method.currentData())           # Qt hands back a plain string
        self.s_depth.setEnabled(s is not Strategy.THROUGH)
        self.s_dir.setEnabled(s is Strategy.DIRECTED)

    def run_stray(self):
        parts, rows, pal = self.session.doc.parts, self.rows(), list(self.session.doc.palette)
        level, colors = self.stray_level.currentData(), self.selected_colors() or None
        self.jobs.run("Looking for stray spots", lambda p, c: ops.stray_spots(parts, rows, pal, level, colors, p, c), self.start_preview)

    def _split_settings(self) -> SplitSettings:
        direction = self.s_dir.currentData()
        return SplitSettings(Strategy(self.s_method.currentData()), self.s_depth.value(),
                             tuple(direction) if direction is not None else tuple(self.view.view_direction()),
                             self.s_region.isChecked(), QUALITY[self.s_quality.currentData()], self.s_gap.value(), smallest=self.s_small.value())

    def run_split(self):
        st = self._split_settings()
        colors = regs = None
        if self.s_only.isChecked():
            colors, regs = self.selected_colors() or None, self.selected_regions() or None
            if colors is None and regs is None:
                return self.say("Select a color or region first, or untick 'Split off only what is selected'.", "warning")
            if colors and regs:             # express whole colors as their regions
                for i, info in enumerate(self.analysis.info):
                    regs.setdefault(i, set()).update(r["id"] for r in info if r["label"] in colors)
                colors = None
        doc = self.session.doc
        parts, rows, pal = list(doc.parts), self.rows(), list(doc.palette)
        self.jobs.run("Splitting", lambda p, c: ops.split(parts, rows, pal, st, colors, regs, p, c), self.start_preview)

    def run_smooth(self):
        parts, rows, sel = list(self.session.doc.parts), self.rows(), self.selected_colors()
        grow = {c: self.s_grow.value() for c in sel} if self.s_grow.value() else {}
        if self.s_grow.value() and not sel:
            return self.say("Select the color whose border you want to push or pull.", "warning")
        if not any(parts[i].paint is not None for i in rows):
            return self.say("These parts have no painted borders.", "warning")
        strength = self.s_strength.value()
        self.jobs.run("Smoothing borders", lambda p, c: ops.smooth(parts, rows, strength, sel or None, grow, p, c), self.start_preview)

    def run_fix(self, mode, value):
        parts, rows = list(self.session.doc.parts), self.rows()
        if rows:
            self.jobs.run(mode.capitalize(), lambda p, c: ops.fix(parts, rows, mode, value, p, c), self.start_preview)

    def run_union(self):
        rows = self.selected_rows()
        if len(rows) < 2:
            return self.say("Select at least two parts to fuse.", "warning")
        if QMessageBox.question(self, "Fuse parts", "This turns %d parts into one solid with one color. To print them in different "
                                "colors, keep them separate and use a combined 3MF export instead.\n\nFuse them?" % len(rows)) != QMessageBox.Yes:
            return
        parts = list(self.session.doc.parts)
        self.jobs.run("Fusing parts", lambda p, c: ops.union(parts, rows, p, c), self.start_preview)

    def _plane(self):
        n = np.array(self.c_axis.currentData(), float)
        t = np.radians(self.c_tilt.value())
        n = np.cos(t) * n + np.sin(t) * np.roll(n, 1)
        rows = self.rows()
        b = np.array([self.session.doc.parts[i].bounds() for i in rows]) if rows else np.zeros((1, 2, 3))
        lo, hi = b[:, 0].min(0), b[:, 1].max(0)
        o = (lo + hi) / 2
        k = self.c_axis.currentIndex()
        o[k] = self.c_pos.value()
        return n, o, float(np.linalg.norm(hi - lo)) * 1.1, lo[k], hi[k]

    def _picture_changed(self):
        self.session.settings["pictures"] = self.picture.state()
        self.asm.show_hint()

    def _slide_plane(self, v, draw=True):
        _, _, _, lo, hi = self._plane()
        self.c_pos.blockSignals(True)
        self.c_pos.setValue(lo + (hi - lo) * v / 1000)
        self.c_pos.blockSignals(False)
        if draw:
            self._draw_plane()

    def _draw_plane(self):
        if self.tools.currentIndex() == 2 and self.session.doc.parts and self.preview is None:
            n, o, size, *_ = self._plane()
            self.view.show_plane(o, n, size)
        else:
            self.view.show_plane()

    def run_cut(self):
        n, o, *_ = self._plane()
        parts, rows, keep = list(self.session.doc.parts), self.rows(), self.c_keep.currentData()
        if rows:
            self.jobs.run("Cutting", lambda p, c: ops.plane(parts, rows, n, float(n @ o), keep, p, c), self.start_preview)

    def run_inspect(self):
        rows = self.rows()
        parts = [self.session.doc.parts[i] for i in rows]

        def done(result):
            reports, issues = result
            self.set_issues(issues)
            t = []
            for p, r in zip(parts, reports):
                d = r.diagnosis
                p.report = r
                cross = "not checked, large mesh" if d.self_intersections is None else str(d.self_intersections)
                t.append("<b>%s</b><br>%s<br>Vertices %d, triangles %d<br>Shells %d, tiny fragments %d<br>Open edges %d, "
                         "non-manifold edges %d<br>Flipped edges %d, degenerate faces %d<br>Duplicate faces %d<br>Self-crossings: %s"
                         "<br>Volume %.2f mm³<br>Size %.2f x %.2f x %.2f mm"
                         % (_esc(p.name), "Closed solid" if r.ok else "Problems: " + "; ".join(r.problems), d.vertices, d.triangles, d.components,
                            d.small_fragments, d.open_edges, d.nonmanifold_edges, d.flipped_edges, d.degenerate, d.duplicate_faces,
                            cross, d.volume, *d.size))
            self.r_text.setText("<br><br>".join(t[:30]))
            self.say("Inspected %d parts. %d have problems." % (len(parts), sum(not r.ok for r in reports)))
        if parts:
            self.jobs.run("Inspecting", lambda p, c: ops.inspect(parts, p, c), done)

    def set_issues(self, issues):
        self.issues = list(issues)
        self.r_list.blockSignals(True)
        self.r_list.clear()
        for i in self.issues:
            it = QListWidgetItem("%s: %s" % (i.part, i.text))
            it.setToolTip(i.line())
            self.r_list.addItem(it)
        self.r_list.blockSignals(False)
        self.redraw()

    def issue_points(self):
        """Marks for the display: problem areas, while the Repair workspace is open."""
        return np.concatenate([i.points for i in self.issues]) if self.issues and self.tools.currentIndex() == 4 else None

    def _look_at_issue(self, k):
        if 0 <= k < len(self.issues):
            i = self.issues[k]
            self.view.look_at(i.centre, max(i.size, 4))

    def save_diagnostics(self, path=None):
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save diagnostics", str(Path(self._folder()) / "diagnostics.txt"), "*.txt")
        if path:
            self._try(lambda: (Path(path).write_text(issue_report(self.issues, "3MFusion diagnostics"), encoding="utf-8"),
                               self.say("Saved the diagnostics to %s." % path)))

    # Preview --------------------------------------------------------------
    def start_preview(self, outcome: ops.Outcome):
        self.preview = outcome
        self.b_original.setChecked(False)
        for n in outcome.notes:
            self.say(n)
        text, ok = describe(outcome)
        if outcome.issues:
            ok = False
            self.set_issues(outcome.issues)
            for i in outcome.issues[:40]:
                self.say(i.line(), "warning")
        self.result.setText(text)
        for name, r in outcome.reports:
            for x in r.problems:
                self.say("%s: %s" % (name, x), "error")
            for x in r.warnings:
                self.say("%s: %s" % (name, x), "warning")
        self.preview_label.setText("<b>%s preview.</b> %s" % (outcome.title, _esc(outcome.notes[0]) if not outcome.reports and outcome.notes and ok else "All checks passed." if ok and outcome.reports else
                                   "" if ok else "Some checks failed. See the messages below."))
        if outcome.reports and self.explode.value() == 0:
            self.explode.setValue(45)
        self._enable()
        self.redraw()
        if outcome.title == "Automatic assembly":
            self.view.fit()

    def keep_preview(self):
        o, self.preview = self.preview, None
        self.session.begin(o.title, **o.details)
        self.session.doc.parts = o.parts
        self.session.commit()
        self.say("%s kept." % o.title)

    def discard_preview(self):
        self.preview = None
        self.result.setText("")
        self._enable()
        self.redraw()

    def _toggle_brush(self, on):
        self.view.brush = on
        if on:
            self.b_fill.setChecked(False)
            self.say("Select one color, then drag on the model to paint with it.")

    def _toggle_fill(self, on):
        if on:
            self.b_brush.setChecked(False)
            self.say("Click on the area you want. Then move the angle until the selection fits.")
        elif self.fill is not None:
            self.fill = None
            self.redraw()

    def _fill_click(self, row, face, extend):
        f, part = self.fill, self.session.doc.parts[row]
        if extend and f is not None and f["row"] == row:
            f = {**f, "clicks": [*f["clicks"], (face, not f["mask"][face])]}
        else:
            f = {"row": row, "part": part, "faces": part.surface().faces, "clicks": [(face, True)], "mask": None}
        self._fill(f)

    def _fill_again(self):
        if self.fill is not None and not self.jobs.busy and self.preview is None:
            self._fill(self.fill)

    def _fill(self, f):
        """Work out the selection from its clicks. The shape of a part is read once for each setting."""
        s = f["part"].surface()
        key = self.fill_detail.value() or usual_detail(s.vertices), self.fill_outer.isChecked()

        def done(found):
            self._areas = s.faces, key, found
            angle = self.fill_angle.value() if self.fill_angle.value() < self.fill_angle.maximum() else np.inf
            mask = np.zeros(len(s.faces), bool)
            for face, add in f["clicks"]:
                area = found.at(face, angle)
                mask = mask | area if add else mask & ~area
            self.fill = {**f, "mask": mask}
            size = found.area[mask].sum()
            self.say("The whole part is selected. Choose a smaller angle." if mask.all() else "Selected %.0f mm² of %s." % (size, f["part"].name))
            self.redraw()
        if self._areas is not None and self._areas[0] is s.faces and self._areas[1] == key:
            return done(self._areas[2])
        self.jobs.run("Reading the shape", lambda p, c: Areas(s.vertices, s.faces, *key, p, c), done)

    def _picked_area(self):
        if self.fill is None or not self.fill["mask"].any():
            self.say("Switch on Smart fill and click on an area first.", "warning")
            return None
        return self.fill

    def cut_area(self):
        f = self._picked_area()
        if f is None:
            return
        parts, row, mask, pal, st = list(self.session.doc.parts), f["row"], f["mask"], list(self.session.doc.palette), self._split_settings()
        soften = self._areas[1][0] / 2
        self.jobs.run("Cutting off the area", lambda p, c: ops.split_area(parts, row, mask, pal, st, soften, p, c), self.start_preview)

    def paint_area(self):
        f, sel = self._picked_area(), self.selected_colors()
        if f is None:
            return
        if len(sel) != 1:
            return self.say("Select exactly one color to paint with.", "warning")
        s = f["part"].surface()
        self.session.begin("Paint")
        self.session.doc.parts[f["row"]].paint = replace(s, labels=np.where(f["mask"], next(iter(sel)), s.labels).astype(np.int32))
        self.fill = None
        self.session.commit()

    def _stroke(self, part, path, direction):
        sel = self.selected_colors()
        if len(sel) != 1:
            self.redraw()
            return self.say("Select exactly one color to paint with.", "warning")
        doc, c = self.session.doc, next(iter(sel))
        p = doc.parts[part]
        try:
            paint = brush(p.surface(), path, self.brush_size.value(), c, normal=direction)
        except ValueError as e:
            return self.say(str(e), "error")
        self.session.begin("Paint")
        doc.parts[part].paint = paint
        self.session.commit()
        for k in range(self.color_tree.topLevelItemCount()):
            if self.color_tree.topLevelItem(k).data(0, Qt.UserRole)[1] == c:
                self._pick_item(self.color_tree, self.color_tree.topLevelItem(k), False)

    # Assembly -------------------------------------------------------------
    def _transform(self, op: str, matrix_for):
        rows = self.selected_rows()
        if not rows:
            return self.say("Select the parts to change first.", "warning")
        parts = self.session.doc.parts
        mats = matrix_for(rows, parts)
        self.session.begin(op)
        self.session.doc.parts = [parts[i].moved(mats[i]) if i in mats else p for i, p in enumerate(parts)]
        self.session.commit()
        self._select_rows(rows)

    def _select_rows(self, rows):
        self.ui_busy = True
        for i in rows:
            if i < self.part_tree.topLevelItemCount():
                self.part_tree.topLevelItem(i).setSelected(True)
        self.ui_busy = False

    def move_selected(self):
        m = np.eye(4)
        m[:3, 3] = [w.value() for w in self.m_xyz]
        self._transform("Move", lambda rows, _: {i: m for i in rows})

    @staticmethod
    def _centre(rows, parts):
        b = np.array([parts[i].bounds() for i in rows])
        return (b[:, 0].min(0) + b[:, 1].max(0)) / 2

    def _about_centre(self, op, a):
        def mats(rows, parts):
            c = self._centre(rows, parts)
            m = np.eye(4)
            m[:3, :3] = a
            m[:3, 3] = c - a @ c
            return {i: m for i in rows}
        self._transform(op, mats)

    def turn_selected(self):
        a = np.eye(3)
        for k, w in enumerate(self.m_rot):
            t = np.radians(w.value())
            r = np.eye(3)
            i, j = (k + 1) % 3, (k + 2) % 3
            r[i, i] = r[j, j] = np.cos(t)
            r[i, j], r[j, i] = -np.sin(t), np.sin(t)
            a = r @ a
        self._about_centre("Turn", a)

    def scale_selected(self):
        self.say("Scaling changes real dimensions. Scaled parts may no longer fit unscaled ones.", "warning")
        self._about_centre("Scale", np.eye(3) * self.m_scale.value() / 100)

    def align(self, axis):
        def mats(rows, parts):
            target = parts[rows[0]].bounds().mean(0)[axis]
            out = {}
            for i in rows[1:]:
                m = np.eye(4)
                m[axis, 3] = target - parts[i].bounds().mean(0)[axis]
                out[i] = m
            return out
        self._transform("Align centres", mats)

    def drop(self):
        def mats(rows, parts):
            m = np.eye(4)
            m[2, 3] = -min(parts[i].bounds()[0, 2] for i in rows)
            return {i: m for i in rows}
        self._transform("Drop to plate", mats)

    def reset_position(self):
        """Parts remember their full transform, so undo everything after import."""
        rows = self.selected_rows()
        if not rows:
            return self.say("Select the parts to change first.", "warning")
        self.session.begin("Restore positions")
        for i in rows:
            p = self.session.doc.parts[i]
            q = p.moved(np.array(p.metadata.get("home", p.transform.tolist())) @ np.linalg.inv(p.transform))
            q.metadata = {k: v for k, v in p.metadata.items() if k != "placement"}
            self.session.doc.parts[i] = q
        self.session.commit()
        self._select_rows(rows)

    def recolor(self):
        rows = self.selected_rows()
        if not rows:
            return self.say("Select the parts to color first.", "warning")
        c = QColorDialog.getColor(parent=self, title="Part color")
        if c.isValid():
            self.session.begin("Change color")
            k = self.session.doc.color_index((c.red(), c.green(), c.blue()))
            for i in rows:
                self.session.doc.parts[i].color, self.session.doc.parts[i].paint = k, None
            self.session.commit()
            self._select_rows(rows)

    def duplicate(self):
        rows = self.selected_rows()
        if rows:
            self.session.begin("Duplicate")
            for i in rows:
                q = self.session.doc.parts[i].moved(np.eye(4))
                q.name += " copy"
                self.session.doc.parts.append(q)
            self.session.commit()

    def delete(self):
        rows = set(self.selected_rows())
        if rows:
            self.session.begin("Delete")
            self.session.doc.parts = [p for i, p in enumerate(self.session.doc.parts) if i not in rows]
            self.session.commit()

    # Files ----------------------------------------------------------------
    def _folder(self) -> str:
        return self.prefs.value("folder", QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))

    def _remember_folder(self, path):
        self.prefs.setValue("folder", str(Path(path).parent))

    def import_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Import models", self._folder(), MODELS)
        if paths:
            self._remember_folder(paths[0])
            self.import_files(paths)

    def import_files(self, paths):
        def done(doc):
            for p in doc.parts:
                p.metadata["home"] = p.transform.tolist()
            empty = not self.session.doc.parts
            for d in doc.diagnostics:
                self.say(d.message, d.level)
            self.session.add(doc, ", ".join(Path(p).name for p in paths))
            painted = sum(p.paint is not None for p in doc.parts)
            self.say("Imported %s with %s. Painted: %d." % (count(len(doc.parts), "part"), count(len(doc.used_colors()), "color"), painted))
            self.picture.add(doc.pictures)
            self._show_pictures()
            if empty:
                self.view.fit()
        self._load("Importing", Path(paths[0]).name if len(paths) == 1 else count(len(paths), "file"), lambda p, c: ops.import_files(list(paths), p, c), done)

    def _confirm_discard(self) -> bool:
        if not self.session.dirty or not self.session.doc.parts:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Save this project first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        return self.save() if r == QMessageBox.Save else r == QMessageBox.Discard

    def new_project(self):
        if self._confirm_discard():
            self.session.reset()
            self.picture.clear()
            self.session.changed.emit()
            self.pages.setCurrentIndex(0)

    def open_project(self, path=None):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", self._folder(), PROJECT)
        if path:
            def done(loaded):
                self.session.adopt(loaded, str(path))
                self.picture.restore(self.session.settings.get("pictures"))
                self._show_pictures()
                self._add_recent(str(path))
                self.view.fit()
            self._load("Opening %s" % Path(path).name, Path(path).name, lambda p, c: ops.open_project(path, p, c), done)

    def save(self, ask=False) -> bool:
        path = self.session.path
        if ask or not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save project", str(Path(self._folder()) / "Untitled.3mfusion"), PROJECT)
            if not path:
                return False
            path = path if path.lower().endswith(".3mfusion") else path + ".3mfusion"
        try:
            self.session.save(path)
        except OSError as e:
            self.say("The project could not be saved: %s" % e, "error")
            return False
        self._remember_folder(path)
        self._add_recent(path)
        self.autosave_path.unlink(missing_ok=True)
        self.say("Saved %s." % path)
        self.refresh()
        return True

    def _add_recent(self, path):
        r = [path] + [p for p in self._recent() if p != path]
        self.prefs.setValue("recent", r[:8])
        self._fill_recent()

    def _recent(self) -> list[str]:
        r = self.prefs.value("recent", []) or []
        return [r] if isinstance(r, str) else list(r)

    def _fill_recent(self):
        while self.recent_box.count():
            self.recent_box.takeAt(0).widget().deleteLater()
        self.recent_menu.clear()
        found = [p for p in self._recent() if os.path.exists(p)]
        for p in found:
            self.recent_menu.addAction(p, lambda p=p: self.open_project(p))
            self.recent_box.addWidget(button(Path(p).name, lambda p=p: self.open_project(p), p))
        if not found:
            self.recent_box.addWidget(label("None yet", "muted"))
        self.recent_menu.setEnabled(bool(found))

    def save_recovery(self):
        if self.session.dirty and self.session.doc.parts and not self.jobs.busy and self.preview is None:
            try:
                self.autosave_path.parent.mkdir(parents=True, exist_ok=True)
                self.session.save(self.autosave_path, mark=False)
            except OSError as e:
                self.say("Autosave failed: %s" % e, "warning")

    def offer_recovery(self):
        r = QMessageBox.question(self, "Recover work", "3MFusion closed without saving last time. Open the autosaved project?")
        if r == QMessageBox.Yes:
            self._load("Recovering", "the autosaved project", lambda p, c: ops.open_project(self.autosave_path, p, c), lambda l: (self.session.adopt(l, None), self.picture.restore(self.session.settings.get("pictures")), self.view.fit()))
        else:
            self.autosave_path.unlink(missing_ok=True)

    # Export ---------------------------------------------------------------
    def _export_parts(self, selected=False):
        """The parts to export, after a check that they are printable."""
        parts = [self.session.doc.parts[i] for i in (self.selected_rows() if selected else range(len(self.session.doc.parts)))]
        for p in parts:
            if p.report is None:
                p.report = ops.check_part(p.vertices, p.faces, full=False)
        bad = [p for p in parts if not p.report.ok]
        if bad:
            t = "\n".join("%s: %s" % (p.name, ", ".join(p.report.problems)) for p in bad[:8])
            if QMessageBox.warning(self, "Parts with problems", "These parts are not closed solids and may not print correctly:\n\n%s\n\nExport anyway?" % t,
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return None
        return parts

    def _exported(self, path, notes=()):
        self._remember_folder(path)
        self.say("Exported to %s." % path)
        for n in [*notes, *lost_metadata(self.session.doc)]:
            self.say(n, "warning")

    def _save_as(self, suffix, title):
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path(self._folder()) / ("parts" + suffix)), "*%s" % suffix)
        return path if not path or path.lower().endswith(suffix) else path + suffix

    def _try(self, work):
        try:
            work()
        except (OSError, ValueError) as e:
            self.say("The export failed: %s" % e, "error")

    def export_3mf(self, assembled, path=None):
        parts = self._export_parts()
        path = parts and (path or self._save_as(".3mf", "Export 3MF"))
        if path:
            self._try(lambda: self._exported(path, write_3mf(parts, self.session.doc.palette, path, assembled=assembled)))

    def export_each(self, kind, selected=False, folder=None):
        parts = self._export_parts(selected)
        folder = parts and (folder or QFileDialog.getExistingDirectory(self, "Choose a folder for the parts", self._folder()))
        if folder:
            self._try(lambda: self._exported(write_each(parts, self.session.doc.palette, folder, kind)[0].parent / "*"))

    def export_zip(self, kind, path=None):
        parts = self._export_parts()
        path = parts and (path or self._save_as(".zip", "Export ZIP"))
        if path:
            self._try(lambda: (write_zip(parts, self.session.doc.palette, path, kind), self._exported(path)))

    def set_autosave(self, minutes: int):
        """Save a recovery copy this often. 0: never."""
        self.autosave.stop()
        if minutes > 0:
            self.autosave.start(min(int(minutes), 60) * 60_000)

    # Window ---------------------------------------------------------------
    def apply_theme(self, name):
        c = LIGHT if name == "light" else DARK
        self.prefs.setValue("theme", name)
        QApplication.instance().setPalette(palette(c))
        QApplication.instance().setStyleSheet(style(c))
        self.view.set_theme(c)

    def toggle_theme(self):
        self.apply_theme("dark" if self.prefs.value("theme", "dark") == "light" else "light")
        self.options.sync()

    def about(self):
        QMessageBox.about(self, "About 3MFusion", "<b>3MFusion %s</b><br>%s<br><br>Free to use and share, but not to sell (MIT license with the Commons Clause). It works on your "
                          "computer, needs no account and sends nothing anywhere.<br><br>It uses Manifold, Open3D, VTK, PyVista, trimesh, "
                          "NumPy, SciPy and Qt (LGPL). See THIRD-PARTY-NOTICES." % (__version__, TAGLINE))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.jobs.busy and self.preview is None:
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        proj = [p for p in paths if p.lower().endswith(".3mfusion")]
        if proj:
            self.open_project(proj[0])
        elif paths:
            self.import_files(paths)

    def closeEvent(self, e):
        if self.jobs.busy:
            self.jobs.cancel()
            self.say("Stopping the current operation. Close the window again when it has stopped.", "warning")
            return e.ignore()
        if not self._confirm_discard():
            return e.ignore()
        self.autosave_path.unlink(missing_ok=True)
        self.autosave.stop()
        self.view.shutdown()
        e.accept()


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def describe(o: ops.Outcome) -> tuple[str, bool]:
    """The measured results as rich text, and whether every check passed."""
    t, ok = [], True
    for name, r in o.reports:
        ok &= r.ok
        t.append("<b>%s</b>" % _esc(name))
        t.append("%s. %d parts, %d closed solids." % ("All checks passed" if r.ok else "Checks failed", len(r.parts), sum(p.is_solid for p in r.parts)))
        t.append("Volume: %.2f mm³ before, %.2f mm³ after." % (r.original_volume, r.parts_volume))
        t.append("Missing %.4f, overlapping %.4f, extra %.4f mm³." % (r.missing_volume, r.overlap_volume, r.extra_volume))
        t.append("Outside surface moved by at most %.4f mm." % r.surface_deviation)
        if r.color_area_error:
            t.append("Color borders are within %.2f mm." % r.color_border_max)
        if r.clearance_volume > 1e-3:
            t.append("Clearance removed %.2f mm³." % r.clearance_volume)
        t += ["Problem: " + _esc(x) for x in r.problems]
    for p in o.parts:
        if p.report is not None and not p.report.ok:
            ok = False
    return "<br>".join(t), ok
