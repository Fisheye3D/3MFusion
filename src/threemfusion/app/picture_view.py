"""Reference pictures beside the 3D view: load, zoom, mark the model, compare."""
from __future__ import annotations

import io
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QPixmap
from PySide6.QtWidgets import QFileDialog, QGraphicsScene, QGraphicsView, QVBoxLayout, QWidget

from ..geometry import picture
from ..io.package import ImportError3MF
from ..io.read_3mf import picture_from
from .widgets import button, label, row

PICTURES = "Pictures (*.png *.jpg *.jpeg *.webp *.bmp)"


class _Canvas(QGraphicsView):
    marked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setMinimumSize(200, 160)
        self.marking = False
        self._start = None

    def wheelEvent(self, e):
        self.zoom(1.2 if e.angleDelta().y() > 0 else 1 / 1.2)

    def zoom(self, f):
        if 0.02 < self.transform().m11() * f < 40:
            self.scale(f, f)

    def mousePressEvent(self, e):
        if self.marking and e.button() == Qt.LeftButton:
            self._start = self.mapToScene(e.position().toPoint())
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._start is not None:
            self.marked.emit((QRectF(self._start, self.mapToScene(e.position().toPoint())).normalized(), False))
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._start is not None:
            r = QRectF(self._start, self.mapToScene(e.position().toPoint())).normalized()
            self._start = None
            self.marked.emit((r, True))
        else:
            super().mouseReleaseEvent(e)


class PictureView(QWidget):
    find = Signal()             # look for this picture's point of view
    choose = Signal()           # let the picture help choose between possible places
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.items: list[dict] = []         # {"path", "rgba", "box", "view"} and "inner" for one that lies in a 3MF
        self.at = -1
        self.wanted = True                  # until it is closed by hand
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        self.title = label("Reference picture", "heading", False)
        lay.addWidget(row(self.title, button("<", lambda: self.step(-1), "Previous picture"), button(">", lambda: self.step(1), "Next picture")))
        self.canvas = _Canvas()
        self.canvas.marked.connect(self._mark)
        lay.addWidget(self.canvas, 1)
        self.b_mark = button("Mark the model", self._marking, "Drag a box around the model in the picture. Needed when the background is busy.", checkable=True)
        lay.addWidget(row(button("Add...", self.dialog, "Load one or more pictures of the finished model"), button("Remove", self.remove),
                          button("Fit", self.fit, "Show the whole picture"), self.b_mark))
        lay.addWidget(row(button("Find this view", self.find.emit, "Turns the model to the side the picture shows, and says how well they agree."),
                          button("Choose by picture", self.choose.emit, "For the selected uncertain part: compares its possible places with the picture.")))
        self.result = label("A picture is only a hint. It can choose between places that fit, nothing more.", "muted")
        lay.addWidget(self.result)
        self.hide()

    @property
    def current(self) -> dict | None:
        return self.items[self.at] if 0 <= self.at < len(self.items) else None

    def dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Load reference pictures", "", PICTURES)
        self.load(paths)

    def add(self, items):
        """Pictures that came with an imported file. Shown when the assembly tools are open."""
        have = {(i["path"], i.get("inner")) for i in self.items}
        new = [i for i in items if (i["path"], i["inner"]) not in have]
        if new:
            self.at = len(self.items)
            self.items += new
            self.draw(True)
            self.changed.emit()

    def load(self, paths, inner=None) -> list[str]:
        """Add pictures. Returns messages about those that could not be read."""
        bad = []
        for p in paths:
            try:
                rgba = picture.load(io.BytesIO(picture_from(p, inner)) if inner else p)
                self.items.append({"path": str(p), "rgba": rgba, "box": None, "view": None, **({"inner": inner} if inner else {})})
                self.at = len(self.items) - 1
            except (OSError, ValueError, SyntaxError, ImportError3MF) as e:
                bad.append("%s could not be used: %s" % (Path(p).name, e))
        self.draw(True)
        if self.items:
            self.wanted = True
            self.show()
        self.changed.emit()
        return bad

    def remove(self):
        if self.current:
            del self.items[self.at]
            self.at = min(self.at, len(self.items) - 1)
            self.draw(True)
            self.changed.emit()
        if not self.items:
            self.hide()

    def clear(self):
        self.items, self.at = [], -1
        self.canvas.scene().clear()
        self.hide()

    def step(self, d):
        if self.items:
            self.at = (self.at + d) % len(self.items)
            self.draw(True)

    def draw(self, fit=False):
        s = self.canvas.scene()
        s.clear()
        c = self.current
        if c is None:
            return
        a = c["rgba"]
        im = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format_RGBA8888)
        s.addPixmap(QPixmap.fromImage(im))
        s.setSceneRect(0, 0, a.shape[1], a.shape[0])
        if c["box"]:
            x0, y0, x1, y1 = c["box"]
            pen = QPen(QColor("#2fb5a4"), 2)
            pen.setCosmetic(True)
            s.addRect(QRectF(x0, y0, x1 - x0, y1 - y0), pen)
        self.title.setText("%s (%d of %d)" % (Path(c.get("inner") or c["path"]).name[:28], self.at + 1, len(self.items)))
        if fit:
            self.fit()

    def fit(self):
        self.canvas.fitInView(self.canvas.sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def _marking(self, on):
        self.canvas.marking = on
        self.canvas.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)

    def _mark(self, m):
        r, done = m
        if self.current:
            self.current["box"] = (r.left(), r.top(), r.right(), r.bottom()) if r.width() > 8 and r.height() > 8 else None
            self.draw()
        if done:
            self.b_mark.setChecked(False)

    def state(self) -> list:
        return [{"path": i["path"], "box": i["box"], "inner": i.get("inner")} for i in self.items]

    def restore(self, state):
        self.clear()
        for x in state or []:
            if not self.load([x["path"]], x.get("inner")):
                self.current["box"] = tuple(x["box"]) if x.get("box") else None
        self.draw(True)
