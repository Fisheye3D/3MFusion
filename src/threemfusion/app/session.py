"""The open project: document, undo history and saved state. No widgets here."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..io.project import load_project, save_project
from ..model import Document

UNDO_LIMIT = 40


class Session(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.doc = Document()
        self.source: Document | None = None         # as imported, never edited
        self.history: list[dict] = []
        self.settings: dict = {}
        self.path: str | None = None
        self.undo_stack: list = []
        self.redo_stack: list = []
        self.dirty = False

    def _state(self):
        return self.doc.snapshot(), list(self.history)

    def begin(self, op: str, **details):
        """Call before changing `doc`. Everything until the next call is one undo step."""
        self.undo_stack.append((op, *self._state()))
        del self.undo_stack[:-UNDO_LIMIT]
        self.redo_stack.clear()
        self.history.append({"op": op, **details})
        self.dirty = True

    def commit(self):
        self.changed.emit()

    def undo(self):
        self._swap(self.undo_stack, self.redo_stack)

    def redo(self):
        self._swap(self.redo_stack, self.undo_stack)

    def _swap(self, a, b):
        if a:
            op, doc, hist = a.pop()
            b.append((op, *self._state()))
            self.doc, self.history = doc, hist
            self.dirty = True
            self.changed.emit()

    def add(self, doc: Document, label: str):
        self.begin("Import " + label)
        self.doc.extend(doc)
        if self.source is None:
            self.source = Document()
        self.source.extend(doc.snapshot())
        self.commit()

    def restore_shapes(self, rows) -> bool:
        """Undo every trimming of these parts. They stay where they are."""
        if not any(self.doc.parts[i].original is not None for i in rows):
            return False
        self.begin("Restore original component")
        self.doc.parts = [p.restored() if i in rows else p for i, p in enumerate(self.doc.parts)]
        self.commit()
        return True

    def save(self, path: str, mark: bool = True):
        save_project(path, self.doc, self.source, self.history, self.settings)
        if mark:
            self.path, self.dirty = str(path), False

    def adopt(self, loaded, path: str | None):
        self.reset()
        self.doc, self.source, self.history, self.settings = loaded
        self.path = path
        self.dirty = path is None
        self.changed.emit()


read_project = load_project
