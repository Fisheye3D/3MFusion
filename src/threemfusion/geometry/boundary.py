"""Color border editing on the painted surface.

These functions move the borders that the splitter cuts along. They only edit
the Paint copy of the surface. Its new vertices lie on the original triangles,
so the shape of the model cannot change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.special import ndtr

from ..model import Paint
from .nearest import SurfaceIndex
from .surface import boundary_segments, edge_table, face_areas, regions, split_edges


@dataclass
class SmoothResult:
    paint: Paint
    kept_regions: int = 0                   # small regions left as they were
    max_shift: float = 0.0                  # mm
    notes: list[str] = field(default_factory=list)


def _segment_index(seg: np.ndarray) -> SurfaceIndex:
    t = np.arange(len(seg) * 2).reshape(-1, 2)
    return SurfaceIndex(seg.reshape(-1, 3), np.concatenate([t, t[:, 1:]], 1))


def refine_near(paint: Paint, distance, band: float, length: float, limit: int = 3_000_000) -> Paint:
    """Divide triangles longer than `length` within `band` of a set of points.
    `distance(points)` measures how far away the set is."""
    v, f, lab, par = paint.vertices, paint.faces, paint.labels, paint.parent
    for _ in range(16):
        tri = v[f]
        long = np.linalg.norm(tri - np.roll(tri, -1, 1), axis=2)
        i = np.flatnonzero(long.max(1) > length)
        if len(i) == 0:
            break
        c = tri[i].mean(1)
        reach = np.linalg.norm(tri[i] - c[:, None], axis=2).max(1)
        i = i[distance(c) <= band + reach]
        if len(i) == 0:
            break
        edges, sides = edge_table(f)
        mark = np.zeros(len(edges), bool)
        mark[sides[i][long[i] > np.maximum(length, 0.7 * long[i].max(1, keepdims=True))]] = True
        if len(f) + 2 * mark.sum() > limit:
            raise ValueError("The border needs too many triangles at this setting. Use a larger smoothing strength.")
        v, f, src = split_edges(v, f, edges, sides, mark)
        lab, par = lab[src], par[src]
    return Paint(v, f, lab, par)


def _cut(paint: Paint, vlabel: np.ndarray, crossing, locked: np.ndarray) -> Paint:
    """Divide triangles between corners with different labels.

    `crossing(a, b)` returns where along each edge a->b the label changes.
    Children of `locked` faces keep the label their face had.
    """
    v, f = paint.vertices, paint.faces
    edges, sides = edge_table(f)
    cut = vlabel[edges[:, 0]] != vlabel[edges[:, 1]]
    ids = np.flatnonzero(cut)
    a, b = edges[ids, 0], edges[ids, 1]
    t = np.clip(crossing(a, b), 0.02, 0.98)[:, None]
    at = np.full(len(edges), -1, np.int64)
    at[ids] = len(v) + np.arange(len(ids))
    verts = [v, v[a] * (1 - t) + v[b] * t]
    nv = len(v) + len(ids)
    m = at[sides]
    n = (m >= 0).sum(1)
    whole = n == 0
    F, S, L = [f[whole]], [np.flatnonzero(whole)], [vlabel[f[whole, 0]]]

    def add(i, tri, lab):
        F.append(np.stack(tri, 1))
        S.append(i)
        L.append(lab)
    for k in range(3):                      # two corners agree; corner k is the odd one
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        i = np.flatnonzero((n == 2) & (m[:, k1] < 0))
        A, B, C, p, q = f[i, k], f[i, k1], f[i, k2], m[i, k], m[i, k2]
        add(i, (A, p, q), vlabel[A])
        add(i, (p, B, C), vlabel[B])
        add(i, (p, C, q), vlabel[B])
    i = np.flatnonzero(n == 3)              # three colors meet inside this triangle
    if len(i):
        pts = np.concatenate(verts)
        verts.append(pts[m[i]].mean(1))
        o = nv + np.arange(len(i))
        for k in range(3):
            A, p, q = f[i, k], m[i, k], m[i, (k + 2) % 3]
            add(i, (A, p, o), vlabel[A])
            add(i, (A, o, q), vlabel[A])
    src = np.concatenate(S)
    lab = np.concatenate(L)
    lab = np.where(locked[src], paint.labels[src], lab)
    return Paint(np.concatenate(verts), np.concatenate(F), lab.astype(np.int32), paint.parent[src])


def _laplacian(v, f):
    """Cotangent stiffness matrix and lumped vertex areas."""
    n = len(v)
    I, J, W = [], [], []
    for k in range(3):
        o, a, b = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        x, y = v[a] - v[o], v[b] - v[o]
        cot = np.einsum("ij,ij->i", x, y) / np.maximum(np.linalg.norm(np.cross(x, y), axis=1), 1e-12)
        cot = np.clip(cot, 1e-3, 1e3) / 2       # positive weights keep every value between 0 and 1
        I += [a, b]
        J += [b, a]
        W += [cot, cot]
    A = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()
    mass = np.bincount(f.reshape(-1), np.repeat(face_areas(v, f) / 3, 3), minlength=n)
    return diags(np.asarray(A.sum(1)).ravel()) - A, np.maximum(mass, 1e-12)


def smooth_borders(paint: Paint, strength: float, colors: set[int] | None = None, grow: dict[int, float] | None = None,
                   keep_small: bool = True) -> SmoothResult:
    """Smooth the color borders by letting each color diffuse along the surface.

    `strength` is the diffusion width in mm: wiggles shorter than about twice
    that disappear. `colors` limits the work to borders of those colors. `grow`
    moves a color's border outwards (or inwards, when negative) by up to 1.5
    times the strength. Regions that smoothing would shrink badly are kept.
    """
    grow = grow or {}
    grow = {k: float(np.clip(g, -1.5 * strength, 1.5 * strength)) for k, g in grow.items() if g}
    if strength <= 0:
        return SmoothResult(paint)
    seg = boundary_segments(paint)
    if len(seg) == 0:
        return SmoothResult(paint, notes=["This part has no color borders."])
    before = _segment_index(seg)
    band = 3.5 * strength
    p = refine_near(paint, lambda q: before.closest(q)[0], band, max(strength * 0.6, 0.08))
    c = p.vertices[p.faces].mean(1)
    active = before.closest(c)[0] <= band
    locked = ~active

    rid, info = regions(p)
    area = np.array([r["area"] for r in info])
    small = np.zeros(len(info), bool)
    if keep_small:
        small = np.sqrt(area / np.pi) < 1.5 * strength
        # A speck beside a large region of its own color is part of a ragged
        # border and may go. A small region standing alone is a detail to keep.
        sel = small[rid]
        for k in np.unique(p.labels[sel]) if sel.any() else ():
            big = (p.labels == k) & ~sel
            mine = np.flatnonzero((p.labels == k) & sel)
            if big.any():
                d = SurfaceIndex(p.vertices, p.faces[big]).closest(c[mine])[0]
                small[np.unique(rid[mine[d < 1.5 * strength]])] = False
        if small.any():
            sel = small[rid]
            near = SurfaceIndex(p.vertices, p.faces[sel]).closest(c)[0] < 1.0 * strength
            locked |= near | sel
    if colors is not None:
        other = boundary_segments(Paint(p.vertices, p.faces, np.where(np.isin(p.labels, list(colors)), p.labels, -1), p.parent))
        if len(other) == 0:
            return SmoothResult(paint, notes=["The selected colors have no borders."])
        locked |= _segment_index(other).closest(c)[0] > band
        # Borders between two unselected colors stay put.
        d_sel = _segment_index(other).closest(c)[0]
        rest = boundary_segments(Paint(p.vertices, p.faces, np.where(np.isin(p.labels, list(colors)), -1, p.labels), p.parent))
        if len(rest):
            locked |= _segment_index(rest).closest(c)[0] < d_sel

    fa = np.flatnonzero(active)
    used, inv = np.unique(p.faces[fa], return_inverse=True)
    sub = inv.reshape(-1, 3)
    labs = np.unique(p.labels[fa])
    L, mass = _laplacian(p.vertices[used], sub)
    w = np.repeat(face_areas(p.vertices, p.faces[fa]) / 3, 3)
    lu = splu((diags(mass) + strength ** 2 / 2 * L).tocsc())
    u = np.stack([lu.solve(np.bincount(sub.reshape(-1), w * np.repeat(p.labels[fa] == k, 3), minlength=len(used)))
                  for k in labs], 1)
    for j, k in enumerate(labs):
        if int(k) in grow:
            u[:, j] += 2 * ndtr(grow[int(k)] / strength) - 1
    best = labs[u.argmax(1)]
    vlabel = np.full(len(p.vertices), -1, np.int64)
    vlabel[p.faces.reshape(-1)] = np.repeat(p.labels, 3)
    vlabel[used] = best
    pos = np.full(len(p.vertices), -1, np.int64)
    pos[used] = np.arange(len(used))
    col = np.zeros(int(max(p.labels.max(), vlabel.max())) + 1, np.int64)
    col[labs] = np.arange(len(labs))

    def crossing(a, b):
        ia, ib, la, lb = pos[a], pos[b], col[vlabel[a]], col[vlabel[b]]
        t = np.full(len(a), 0.5)
        ok = (ia >= 0) & (ib >= 0)
        da = u[ia[ok], la[ok]] - u[ia[ok], lb[ok]]
        db = u[ib[ok], lb[ok]] - u[ib[ok], la[ok]]
        t[ok] = da / np.maximum(da + db, 1e-12)
        return t
    out = _cut(p, vlabel, crossing, locked)
    res = SmoothResult(out, int(small.sum()))
    after = boundary_segments(out)
    if len(after):
        res.max_shift = float(before.closest(after.reshape(-1, 3))[0].max())
    if res.kept_regions:
        res.notes.append("%d regions are too small for this strength, so their borders were kept as they are."
                         % res.kept_regions)
    return res


def brush(paint: Paint, path: np.ndarray, radius: float, label: int, only: int | None = None,
          normal: np.ndarray | None = None) -> Paint:
    """Recolor the surface within `radius` of a stroke, with a clean round edge.
    `only` limits the change to one existing color. `normal` skips surfaces that
    face the other way, such as the back of a thin wall."""
    path = np.atleast_2d(np.asarray(path, float))
    line = _segment_index(np.stack([path, np.concatenate([path[1:], path[-1:]])], 1))
    dist = lambda q: line.closest(q)[0]
    p = refine_near(paint, dist, radius, max(radius / 5, 0.05))
    d = dist(p.vertices)
    inside = d < radius
    faces_near = inside[p.faces].any(1)
    allowed = faces_near.copy()
    if only is not None:
        allowed &= p.labels == only
    if normal is not None:
        t = p.vertices[p.faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        allowed &= n @ np.asarray(normal, float) > 0
    marked = _cut(Paint(p.vertices, p.faces, np.arange(len(p.faces)), p.parent), inside.astype(np.int64),
                  lambda a, b: (radius - d[a]) / np.where(d[b] == d[a], 1, d[b] - d[a]), ~faces_near)
    # In faces near the stroke the label is now 1 inside it and 0 outside; elsewhere it is the face number.
    # Find each new face's source by its centre to restore the old color.
    src = _sources(p, marked, faces_near, inside)
    on = faces_near[src] & (marked.labels == 1) & allowed[src]
    return Paint(marked.vertices, marked.faces, np.where(on, label, p.labels[src]).astype(np.int32), marked.parent)


def _sources(p: Paint, cut: Paint, near: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Which face of `p` each face of `_cut(p, ...)` came from, following the
    order in which `_cut` emits them."""
    s = inside[p.faces].astype(int)
    odd = np.minimum(s.sum(1), 3 - s.sum(1))
    order = [np.flatnonzero(odd == 0)]
    for k in range(3):
        same = s[:, (k + 1) % 3] == s[:, (k + 2) % 3]
        i = np.flatnonzero((odd == 1) & same)
        order += [i, i, i]
    return np.concatenate(order)
