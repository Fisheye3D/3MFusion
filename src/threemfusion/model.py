"""Data model shared by the importers, the geometry engine and the interface.

All coordinates are millimetres. Faces are counter-clockwise seen from outside.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Color:
    name: str
    rgb: tuple[int, int, int]
    source: str = ""

    @property
    def hex(self) -> str:
        return "#%02X%02X%02X" % self.rgb


def parse_hex(text: str) -> tuple[int, int, int] | None:
    """Parse #RRGGBB or #RRGGBBAA. Returns None when the text is not a color."""
    t = (text or "").strip().lstrip("#")
    if len(t) not in (6, 8):
        return None
    try:
        return int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)
    except ValueError:
        return None


@dataclass
class Paint:
    """A conforming colored copy of a part's surface.

    It covers the same surface as the part's own mesh but can be more finely
    divided, because slicers paint fractions of a triangle. Keeping it apart
    from the solid means painting never damages the solid's topology.
    """
    vertices: np.ndarray            # (n,3) float64
    faces: np.ndarray               # (m,3) int64
    labels: np.ndarray              # (m,) int32, index into Document.palette
    parent: np.ndarray              # (m,) int64, face of the source mesh

    def copy(self) -> "Paint":
        return Paint(self.vertices.copy(), self.faces.copy(), self.labels.copy(), self.parent.copy())


@dataclass
class Part:
    """One object in the scene. Vertices are already in scene coordinates."""
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: int = 0                  # palette index for unpainted surfaces
    paint: Paint | None = None
    group: str = ""                 # the source object it belonged to
    source: str = ""                # the file it came from
    visible: bool = True
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    metadata: dict = field(default_factory=dict)
    report: object | None = None    # geometry.validate.PartReport
    original: "Part | None" = None  # this part before hidden material was trimmed

    def restored(self) -> "Part":
        """The untrimmed part, at the present position."""
        if self.original is None:
            return self
        q = self.original.moved(self.transform @ np.linalg.inv(self.original.transform))
        meta = {k: v for k, v in self.metadata.items() if k != "changes"}
        return replace(q, name=self.name, visible=self.visible, metadata=meta, transform=self.transform)

    def surface(self) -> Paint:
        """The colored surface, also for a part with no paint."""
        if self.paint is not None:
            return self.paint
        n = len(self.faces)
        return Paint(self.vertices, self.faces, np.full(n, self.color, np.int32), np.arange(n))

    def bounds(self) -> np.ndarray:
        if len(self.vertices) == 0:
            return np.zeros((2, 3))
        return np.array([self.vertices.min(0), self.vertices.max(0)])

    def used_colors(self) -> list[int]:
        return [int(c) for c in np.unique(self.surface().labels)]

    def moved(self, matrix: np.ndarray) -> "Part":
        """A copy moved by a 4x4 column-vector matrix."""
        def apply(v):
            return v @ matrix[:3, :3].T + matrix[:3, 3]
        flip = np.linalg.det(matrix[:3, :3]) < 0
        faces = self.faces[:, ::-1] if flip else self.faces
        paint = None
        if self.paint is not None:
            pf = self.paint.faces[:, ::-1] if flip else self.paint.faces
            paint = Paint(apply(self.paint.vertices), pf, self.paint.labels, self.paint.parent)
        return replace(self, vertices=apply(self.vertices), faces=faces, paint=paint,
                       transform=matrix @ self.transform, report=None)


@dataclass
class Diagnostic:
    level: str                      # "info", "warning" or "error"
    message: str


@dataclass
class Document:
    parts: list[Part] = field(default_factory=list)
    palette: list[Color] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    cutters: list[Part] = field(default_factory=list)      # negative volumes that still have to be cut out
    pictures: list = field(default_factory=list)            # (name in the package, bytes) of the pictures the file brings

    def note(self, level: str, message: str) -> None:
        if not any(d.message == message for d in self.diagnostics):
            self.diagnostics.append(Diagnostic(level, message))

    def color_index(self, rgb, name: str = "", source: str = "") -> int:
        """The palette index of an exact color, adding it when it is new."""
        rgb = tuple(int(c) for c in rgb[:3])
        for i, c in enumerate(self.palette):
            if c.rgb == rgb:
                return i
        self.palette.append(Color(name or "Color %d" % (len(self.palette) + 1), rgb, source))
        return len(self.palette) - 1

    def extend(self, other: "Document") -> None:
        """Add another document's parts, matching its colors to this palette."""
        remap = np.array([self.color_index(c.rgb, c.name, c.source) for c in other.palette] or [0], np.int32)
        for p in other.parts:
            paint = p.paint
            if paint is not None:
                paint = replace(paint, labels=remap[paint.labels])
            old = p.original
            if old is not None:
                old = replace(old, color=int(remap[old.color]),
                              paint=old.paint and replace(old.paint, labels=remap[old.paint.labels]))
            self.parts.append(replace(p, color=int(remap[p.color]), paint=paint, original=old))
        for d in other.diagnostics:
            self.note(d.level, d.message)
        self.metadata.update(other.metadata)

    def merge_colors(self, keep: int, drop: int) -> None:
        """Give everything colored `drop` the color `keep`. Indices stay stable."""
        for p in [*self.parts, *(p.original for p in self.parts if p.original is not None)]:
            if p.color == drop:
                p.color = keep
            if p.paint is not None:
                p.paint = replace(p.paint, labels=np.where(p.paint.labels == drop, keep, p.paint.labels))

    def match_colors(self, tolerance: float) -> int:
        """Merge used colors closer than `tolerance` (RGB distance). Returns the count merged."""
        used = self.used_colors()
        merged = 0
        kept: list[int] = []
        for c in used:
            for k in kept:
                if np.linalg.norm(np.subtract(self.palette[c].rgb, self.palette[k].rgb)) <= tolerance:
                    self.merge_colors(k, c)
                    merged += 1
                    break
            else:
                kept.append(c)
        return merged

    def used_colors(self) -> list[int]:
        return sorted({c for p in self.parts for c in p.used_colors()})

    def snapshot(self) -> "Document":
        """A cheap copy for undo. Arrays are shared and never edited in place."""
        return Document([replace(p, original=p.original and replace(p.original)) for p in self.parts], [replace(c) for c in self.palette],
                        list(self.diagnostics), dict(self.metadata))
