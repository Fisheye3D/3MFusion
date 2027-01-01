"""Small building blocks for the side panels."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)


def swatch(rgb, size=16) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(*rgb))
    p.setPen(QColor(128, 128, 128))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    p.end()
    return QIcon(pm)


def label(text, name="", wrap=True) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def button(text, slot, tip="", primary=False, checkable=False) -> QPushButton:
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.setCheckable(checkable)
    (b.toggled if checkable else b.clicked).connect(slot if checkable else lambda *_: slot())
    b.setToolTip(tip)
    return b


def number(value, lo, hi, step, suffix=" mm", tip="", decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    s.setButtonSymbols(QDoubleSpinBox.NoButtons)        # arrow keys and the wheel still step
    return s


def choice(items, tip="") -> QComboBox:
    """`items` is a list of (text, data)."""
    c = QComboBox()
    for t, d in items:
        c.addItem(t, d)
    c.setToolTip(tip)
    return c


def count(n: int, thing: str) -> str:
    return "{:,} {}{}".format(n, thing, "" if n == 1 else "s")


def row(*widgets) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    for x in widgets:
        lay.addWidget(x)
    return w


class Panel(QScrollArea):
    """A scrolling column of sections."""

    def __init__(self):
        super().__init__()
        self.setObjectName("scroll")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("panel")
        self.lay = QVBoxLayout(inner)
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(8)
        self.setWidget(inner)
        self.form = None

    def minimumSizeHint(self):
        """As wide as the texts need, so that a system with a wider font does not cut them off."""
        s = super().minimumSizeHint()
        s.setWidth(self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width())
        return s

    def add(self, *widgets):
        for w in widgets:
            self.lay.addWidget(w)
        self.form = None

    def section(self, text):
        self.add(label(text, "section"))

    def field(self, text, widget):
        if self.form is None:
            self.form = QFormLayout()
            self.form.setContentsMargins(0, 0, 0, 0)
            self.form.setSpacing(7)
            self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            self.lay.addLayout(self.form)
        w = label(text, wrap=False)
        w.setToolTip(widget.toolTip())
        self.form.addRow(w, widget)
        return widget

    def end(self):
        self.lay.addStretch(1)


class Spinner(QWidget):
    """A turning ring. It moves as long as the window is alive."""

    def __init__(self, size=56):
        super().__init__()
        self.setFixedSize(size, size)
        self.angle = 0
        self.timer = QTimer(self, interval=40)
        self.timer.timeout.connect(self._turn)

    def _turn(self):
        self.angle = (self.angle + 12) % 360
        self.update()

    def showEvent(self, e):
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(5, 5, -5, -5)
        p.setPen(QPen(self.palette().color(QPalette.PlaceholderText), 2))
        p.drawEllipse(r)
        p.setPen(QPen(self.palette().color(QPalette.Accent), 6, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(r, -self.angle * 16, 90 * 16)


class LoadingPage(QWidget):
    """Fills the window while a file is read: what is loading, the step, how far, and for how long already."""

    def __init__(self, jobs):
        super().__init__(objectName="central")
        self.title, self.step, self.time = label("", "loadingTitle"), label("", "muted"), label("", "muted")
        self.bar = QProgressBar()
        self.b_cancel = button("Cancel", self._cancel, "Stop loading. Nothing is changed.")
        self.jobs = jobs
        self.tick = QTimer(self, interval=500)
        self.tick.timeout.connect(self._time)
        box = QVBoxLayout()
        box.setSpacing(12)
        for w in (Spinner(), self.title, self.bar, self.step, self.time, self.b_cancel):
            box.addWidget(w, 0, Qt.Alignment() if w is self.bar or isinstance(w, QLabel) else Qt.AlignHCenter)
            if isinstance(w, QLabel):
                w.setAlignment(Qt.AlignHCenter)
        holder = QWidget()
        holder.setLayout(box)
        holder.setFixedWidth(520)
        o = QVBoxLayout(self)
        o.addStretch(2)
        o.addWidget(holder, 0, Qt.AlignHCenter)
        o.addStretch(3)

    def begin(self, title):
        self.title.setText(title)
        self.step.setText("Opening the file")
        self.bar.setRange(0, 0)               # moves by itself until there is something to measure
        self.b_cancel.setEnabled(True)
        self.tick.start()
        self._time()

    def advance(self, f, text):
        if f > 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(f * 1000))
        if text and self.b_cancel.isEnabled():
            self.step.setText(text)

    def drawing(self):
        """The last step runs on the interface thread, so it is written before it starts."""
        self.b_cancel.setEnabled(False)
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000)
        self.step.setText("Drawing the model")
        self.repaint()

    def end(self):
        self.tick.stop()

    def _cancel(self):
        self.b_cancel.setEnabled(False)
        self.step.setText("Stopping...")
        self.jobs.cancel()

    def _time(self):
        self.time.setText(self.jobs.time_text())
