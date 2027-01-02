"""The list of everything a file holds, shown before an assembly: what is used, what is left out, and why."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from ..geometry import versions
from .widgets import button, label, row

MEANING = {
    versions.PART: "belongs to the figure, as far as the file tells",
    versions.CONNECTOR: "a pin, dowel or other loose connector",
    versions.VERSION: "the same thing once more, for example for a multi-color printer",
    versions.FIGURE: "the whole figure in one object",
    versions.OPTION: "the file calls it optional",
    versions.NOTE: "a note to the person who prints it",
    versions.LEFTOVER: "lies on no plate and was left over by the person who made the file",
}


def title(p) -> str:
    """The name of a part, with the name of its object when that says more."""
    return p.name if not p.group or p.group == p.name else "%s  (%s)" % (p.name, p.group)


def plate(p) -> str:
    number, name = str(p.metadata.get("plate", "")), p.metadata.get("plate_name", "")
    return "%s: %s" % (number, name) if number and name else number or name or "none"


class ObjectsDialog(QDialog):
    shown = Signal(int)             # row of the part somebody points at

    def __init__(self, parts, sorted_out, use=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Objects in this file")
        self.resize(900, 560)
        self.rows = list(sorted_out.rows)
        aside = sorted_out.other.aside
        self.suggested = {i: i not in aside for i in self.rows}
        self.list = t = QTreeWidget()
        t.setRootIsDecorated(False)
        t.setUniformRowHeights(True)
        t.setHeaderLabels(["Use", "Object", "What it is", "Plate", "How this is known"])
        for i in sorted(self.rows, key=lambda i: (i not in aside, sorted_out.kind[i] == versions.PART, i)):     # what needs a look comes first
            p, kind = parts[i], sorted_out.kind[i]
            colors = 1 if p.paint is None else len(set(p.paint.labels.tolist()))
            why = sorted_out.why[i] or ("painted in %d colors" % colors if colors > 1 else "")
            item = QTreeWidgetItem(["", title(p), kind, plate(p), why[:1].upper() + why[1:]])
            item.setData(0, Qt.UserRole, i)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setToolTip(1, title(p))
            item.setToolTip(2, "%s: %s" % (kind, MEANING[kind]))
            item.setToolTip(4, item.text(4))
            t.addTopLevelItem(item)
        for c, width in enumerate((48, 260, 130, 90)):
            t.setColumnWidth(c, width)
        t.header().setSectionResizeMode(4, QHeaderView.Stretch)
        t.itemChanged.connect(lambda *_: self._count())
        t.currentItemChanged.connect(lambda item, _: item is not None and self.shown.emit(item.data(0, Qt.UserRole)))
        t.itemClicked.connect(lambda item, _: self.shown.emit(item.data(0, Qt.UserRole)))       # the first one may be the current one already
        self.text = label("", "muted")
        self.boxes = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.go = self.boxes.addButton("Put the ticked ones together", QDialogButtonBox.AcceptRole)
        self.go.setDefault(True)
        self.boxes.accepted.connect(self.accept)
        self.boxes.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        n = len(aside)
        box.addWidget(label("Names, plates and equal shapes say that %s not belong to the same figure. Tick what you want to put together. "
                            "Nothing is removed from the file, and what you leave out stays beside the model." % ("1 object does" if n == 1 else "%d objects do" % n)
                            if n else "Everything in this file looks like a part of one figure. Take the tick away from what you do not want to use."))
        box.addWidget(t, 1)
        box.addWidget(self.text)
        box.addWidget(row(button("As suggested", lambda: self.set(self.suggested), "Ticks what the app would use by itself"),
                          button("All", lambda: self.set(dict.fromkeys(self.rows, True))), button("None", lambda: self.set(dict.fromkeys(self.rows, False)))))
        box.addWidget(self.boxes)
        self.set(use or self.suggested)

    def _items(self):
        return [self.list.topLevelItem(k) for k in range(self.list.topLevelItemCount())]

    def set(self, use: dict):
        self.list.blockSignals(True)
        for item in self._items():
            item.setCheckState(0, Qt.Checked if use.get(item.data(0, Qt.UserRole), True) else Qt.Unchecked)
        self.list.blockSignals(False)
        self._count()

    def use(self) -> dict:
        return {item.data(0, Qt.UserRole): item.checkState(0) == Qt.Checked for item in self._items()}

    def _count(self):
        n = sum(self.use().values())
        self.text.setText("%d of %d objects will be put together." % (n, len(self.rows)))
        self.go.setEnabled(n > 1)
