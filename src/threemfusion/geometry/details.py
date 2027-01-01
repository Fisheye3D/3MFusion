"""Painted details that are too thin for a printer: find them, and absorb them only when asked to."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..model import Paint
from .nearest import LineIndex
from .surface import face_adjacency, face_areas, regions

ENOUGH = 5.0            # mm, wider than any detail that somebody wants to drop
LINE = 0.4              # mm, what a common 0.4 mm nozzle lays down at least


@dataclass
class Details:
    region: np.ndarray          # region of every face
    label: np.ndarray           # color of every region
    area: np.ndarray            # mm2 of every region
    width: np.ndarray           # mm, the widest place of every region; large ones are only known to be at least this wide
    edges: tuple                # borders between regions: (region, region, length)

    def thin(self, width: float) -> np.ndarray:
        """Regions that are nowhere as wide as `width`, apart from whole shells of one color."""
        alone = np.ones(len(self.area), bool)
        alone[self.edges[0]] = alone[self.edges[1]] = False
        return np.flatnonzero((self.width < width) & ~alone)

    def count(self, which, palette) -> list[tuple[str, int, float]]:
        """(color, number of areas, mm2), the largest loss first."""
        out = [(palette[c].name, int((self.label[which] == c).sum()), float(self.area[which][self.label[which] == c].sum()))
               for c in np.unique(self.label[which])]
        return sorted(out, key=lambda x: -x[2])


def measure(paint: Paint) -> Details:
    """How wide every painted region is: twice the largest distance of its surface from its border."""
    rid, info = regions(paint)
    pairs, eid, edges = face_adjacency(paint.faces)
    a, b = rid[pairs[:, 0]], rid[pairs[:, 1]]
    border = a != b
    v = paint.vertices
    seg = v[edges[eid[border]]]
    label, area = np.array([r["label"] for r in info], np.int64), np.array([r["area"] for r in info])
    width = np.full(len(info), np.inf)
    if len(seg):
        # Corners inside a region are further from its border than the middles of its faces.
        inner = np.ones(len(v), bool)
        inner[edges[eid[border]]] = False
        m, k = len(paint.faces), np.flatnonzero(inner[paint.faces].reshape(-1))
        points = np.concatenate([v[paint.faces].mean(1), v[paint.faces.reshape(-1)[k]]])
        of = rid[np.concatenate([np.arange(m), k // 3])]
        far, index = np.zeros(len(info)), LineIndex(seg)
        # A few places show that a large region is wide. Only the others are looked at everywhere.
        some = np.flatnonzero(area[of] > 4)
        some = some[np.random.default_rng(0).permutation(len(some))]
        some = some[np.argsort(of[some], kind="stable")]
        if len(some):
            start = np.searchsorted(of[some], of[some], "left")
            some = some[np.arange(len(some)) - start < 200]
            np.maximum.at(far, of[some], index.closest(points[some])[0])
        rest = np.flatnonzero(far[of] < ENOUGH / 2)
        np.maximum.at(far, of[rest], index.closest(points[rest])[0])
        width = 2 * far
    length = np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) if len(seg) else np.zeros(0)
    return Details(rid, label, area, width, (a[border], b[border], length))


def absorb(paint: Paint, details: Details, which) -> Paint:
    """Give the chosen regions the color they share the longest border with. Regions that lie
    among others that go as well take the color that reaches them first."""
    label = details.label.copy()
    gone = np.zeros(len(label), bool)
    gone[which] = True
    a, b, length = details.edges
    a, b, length = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([length, length])
    size = int(label.max()) + 1 if len(label) else 1
    while gone.any():
        use = gone[a] & ~gone[b]
        if not use.any():
            break
        key, inv = np.unique(a[use] * size + label[b[use]], return_inverse=True)
        total = np.bincount(inv, length[use])
        order = np.lexsort((total, key // size))
        last = np.flatnonzero(np.diff(np.append((key // size)[order], -1)))
        won = key[order[last]]
        label[won // size] = won % size
        gone[won // size] = False
    return Paint(paint.vertices, paint.faces, label[details.region].astype(np.int32), paint.parent)


def words(rows) -> str:
    return "; ".join("%s: %d area%s, %s mm²" % (n, k, "" if k == 1 else "s", "%.1f" % a if a >= 0.1 else "%.2f" % a if a >= 0.01 else "under 0.01") for n, k, a in rows)
