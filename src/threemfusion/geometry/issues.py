"""Where a mesh has a problem, in words and as points to show in the 3D view.

Nothing is changed here. A problem that cannot be mended keeps its geometry and
is reported with its place, so that the rest of the model can still be worked on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .solid import SELF_CHECK_LIMIT, crossing_faces, shells
from .surface import drop_degenerate, edge_table, face_areas, weld

MAX_PER_KIND = 12


@dataclass
class Issue:
    part: str
    kind: str
    text: str
    points: np.ndarray              # (n,3), marks for the display
    advice: str = ""

    @property
    def centre(self):
        return (self.points.min(0) + self.points.max(0)) / 2

    @property
    def size(self):
        return float(np.linalg.norm(np.ptp(self.points, axis=0)))

    def line(self) -> str:
        return "%s: %s at (%.1f, %.1f, %.1f), about %.1f mm across.%s" % (
            self.part, self.text, *self.centre, self.size, " " + self.advice if self.advice else "")


def _clusters(pairs, n):
    """Groups of edges that hang together."""
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (n, n)), directed=False)
    lab = lab[pairs[:, 0]]
    _, lab = np.unique(lab, return_inverse=True)
    order = np.argsort(-np.bincount(lab))
    return [np.flatnonzero(lab == k) for k in order]


def find_issues(part) -> list[Issue]:
    v, f = weld(part.vertices, part.faces)
    f = f[drop_degenerate(f)]
    out: list[Issue] = []
    if len(f) == 0:
        return out
    edges, sides = edge_table(f)
    uses = np.bincount(sides.reshape(-1), minlength=len(edges))
    sign = np.where(f < np.roll(f, -1, axis=1), 1, -1).reshape(-1)
    balance = np.bincount(sides.reshape(-1), sign, minlength=len(edges))

    def add(mask, kind, text, advice):
        e = edges[mask]
        if len(e) == 0:
            return
        groups = _clusters(e, len(v))
        for g in groups[:MAX_PER_KIND]:
            a, b = v[e[g, 0]], v[e[g, 1]]
            out.append(Issue(part.name, kind, text % len(g), np.concatenate([a, (a + b) / 2, b]), advice))
        if len(groups) > MAX_PER_KIND:
            g = np.concatenate(groups[MAX_PER_KIND:])
            out.append(Issue(part.name, kind, "%d more places like this" % (len(groups) - MAX_PER_KIND), v[e[g]].mean(1), advice))
    add(uses == 1, "hole", "a hole or an open border of %d edges", "The surface is not closed here. Repair can fill it.")
    add(uses > 2, "crossing sheets", "%d edges are shared by more than two faces", "Sheets of the surface meet here. Repair or Rebuild may help.")
    add((uses == 2) & (balance != 0), "flipped", "%d edges between faces that disagree about which side is outside", "Repair turns the faces round.")
    n, lab = shells(f, len(v))
    if n > 1:
        t = v[f]
        vol = np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6, minlength=n)
        area = np.bincount(lab, face_areas(v, f), minlength=n)
        small = np.flatnonzero(area < 1e-4 * area.sum())
        for k in small[np.argsort(area[small])][:MAX_PER_KIND]:
            out.append(Issue(part.name, "loose fragment", "a loose fragment of %.4f mm³" % abs(vol[k]), t[lab == k].mean(1),
                             "It is too small to print. Splitting leaves out pieces without any real volume."))
    if len(f) <= SELF_CHECK_LIMIT:
        bad = crossing_faces(v, f)
        if len(bad):
            groups = _clusters(bad, len(f))
            for g in groups[:MAX_PER_KIND]:
                out.append(Issue(part.name, "self-crossing", "%d pairs of triangles pass through each other" % len(g),
                                 v[f[np.unique(bad[g])]].mean(1), "Slicers usually cope with this. Repair joins overlapping shells."))
    return out


def report(issues, title: str = "Diagnostics") -> str:
    if not issues:
        return title + "\nNo problem was found.\n"
    kinds: dict = {}
    for i in issues:
        kinds[i.kind] = kinds.get(i.kind, 0) + 1
    return "%s\n%s\n\n%s\n" % (title, ", ".join("%s: %d" % k for k in kinds.items()), "\n".join("- " + i.line() for i in issues))
