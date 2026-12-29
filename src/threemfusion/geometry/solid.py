"""Solids: conversion to and from Manifold, diagnostics and repair."""
from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .surface import drop_degenerate, edge_table, face_areas, weld


class NotSolid(ValueError):
    """The mesh does not enclose a volume."""


def _build(v, f) -> m3.Manifold:
    return m3.Manifold(m3.Mesh64(vert_properties=np.ascontiguousarray(v, np.float64),
                                 tri_verts=np.ascontiguousarray(f, np.uint64)))


def from_arrays(v, f) -> m3.Manifold | None:
    """A Manifold, or None when the mesh is not closed and two-sided."""
    if len(f) == 0:
        return None
    try:
        s = _build(v, f)
        return s if s.status() == m3.Error.NoError and not s.is_empty() else None
    except m3.ManifoldError:
        return None


def to_arrays(s: m3.Manifold):
    m = s.to_mesh64()
    v = np.array(m.vert_properties)[:, :3]
    f = np.array(m.tri_verts).astype(np.int64)
    if len(m.merge_from_vert):
        j = np.arange(len(v))
        j[np.array(m.merge_from_vert).astype(np.int64)] = np.array(m.merge_to_vert).astype(np.int64)
        f = j[f]
        used, inv = np.unique(f, return_inverse=True)
        v, f = v[used], inv.reshape(-1, 3)
    return v, f


@dataclass
class Diagnosis:
    vertices: int = 0
    triangles: int = 0
    components: int = 0
    open_edges: int = 0
    nonmanifold_edges: int = 0
    flipped_edges: int = 0          # neighbours that disagree about which side is out
    degenerate: int = 0
    duplicate_faces: int = 0
    small_fragments: int = 0
    self_intersections: int | None = None      # None = not checked
    volume: float = 0.0
    area: float = 0.0
    size: tuple = (0.0, 0.0, 0.0)

    @property
    def watertight(self) -> bool:
        return self.triangles > 0 and not (self.open_edges or self.nonmanifold_edges or self.flipped_edges)


def shells(f: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    """Shells joined through vertices. Returns (count, shell per face)."""
    if len(f) == 0:
        return 0, np.zeros(0, int)
    r = np.concatenate([f[:, 0], f[:, 1]])
    c = np.concatenate([f[:, 1], f[:, 2]])
    _, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)), directed=False)
    ids, inv = np.unique(lab[f[:, 0]], return_inverse=True)
    return len(ids), inv


class Shells:
    """The separate shells of a solid, measured at once. Unlike decompose() this
    stays small when noisy paint cuts a model into many thousand crumbs."""

    def __init__(self, s: m3.Manifold):
        self.solid = s
        self.v, self.f = to_arrays(s)
        self.n, self.of = shells(self.f, len(self.v))
        t = self.v[self.f] - (self.v.mean(0) if len(self.v) else 0)
        cross = np.cross(t[:, 1], t[:, 2])
        self.volume = np.bincount(self.of, np.einsum("ij,ij->i", t[:, 0], cross) / 6, minlength=self.n)
        self.area = np.bincount(self.of, face_areas(self.v, self.f), minlength=self.n)

    def take(self, which) -> m3.Manifold:
        """The chosen shells as one solid."""
        if which.all():
            return self.solid
        if not which.any():
            return m3.Manifold()
        used, f = np.unique(self.f[which[self.of]], return_inverse=True)
        s = from_arrays(self.v[used], f.reshape(-1, 3))
        if s is None:                           # touching shells: let the library take them apart
            parts = [c for c, k in zip(self.solid.decompose(), which) if k]
            return m3.Manifold.batch_boolean(parts, m3.OpType.Add)
        return s


SELF_CHECK_LIMIT = 30_000


def diagnose(v, f, self_intersections: bool = False) -> Diagnosis:
    d = Diagnosis(len(v), len(f))
    if len(f) == 0:
        return d
    v, f = weld(v, f)
    a = face_areas(v, f)
    ok = drop_degenerate(f)
    d.degenerate = int((~ok | (a < 1e-12)).sum())
    f = f[ok]
    d.duplicate_faces = len(f) - len(np.unique(np.sort(f, 1), axis=0))
    edges, sides = edge_table(f)
    uses = np.bincount(sides.reshape(-1), minlength=len(edges))
    d.open_edges = int((uses == 1).sum())
    d.nonmanifold_edges = int((uses > 2).sum())
    sign = np.where(f < np.roll(f, -1, axis=1), 1, -1).reshape(-1)
    balance = np.bincount(sides.reshape(-1), sign, minlength=len(edges))
    d.flipped_edges = int(((uses == 2) & (balance != 0)).sum())
    d.components, comp = shells(f, len(v))
    share = np.bincount(comp, face_areas(v, f))
    d.small_fragments = int((share < 1e-4 * share.sum()).sum())
    d.area = float(a.sum())
    d.volume = float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)
    d.size = tuple(float(x) for x in np.ptp(v[np.unique(f)], axis=0))
    if self_intersections and len(f) <= SELF_CHECK_LIMIT:
        d.self_intersections = len(crossing_faces(v, f))
    return d


def crossing_faces(v, f) -> np.ndarray:
    """Pairs of faces that really pass through each other, (n,2)."""
    from .nearest import o3d
    # Slivers thinner than a micrometre are rounding dust from cutting, not
    # crossings that matter, so they are left out of the test.
    side = np.linalg.norm(v[f] - v[np.roll(f, -1, 1)], axis=2).max(1)
    good = np.flatnonzero(2 * face_areas(v, f) > 1e-3 * side)
    f = f[good]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f.astype(np.int32)))
    return good[_crossings(v, f, np.asarray(m.get_self_intersecting_triangles(), np.int64).reshape(-1, 2))]


def _crossings(v, f, pairs, tolerance: float = 5e-3) -> np.ndarray:
    """The pairs that really pass through each other, by more than
    `tolerance` mm, rather than only touch."""
    def depth(a, b):
        t, q = v[f[a]], v[f[b]]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        h = np.einsum("ijk,ik->ij", q - t[:, :1], n)
        return np.minimum(h.max(1), -h.min(1))
    if len(pairs) == 0:
        return pairs
    return pairs[(np.minimum(depth(pairs[:, 0], pairs[:, 1]), depth(pairs[:, 1], pairs[:, 0])) > tolerance)]


def make_solid(v, f) -> tuple[m3.Manifold, list[str]]:
    """Build a solid without changing its shape. Returns the solid and notes.
    Raises NotSolid when that would need a real repair."""
    notes: list[str] = []
    s = from_arrays(v, f)
    if s is None:
        for tol in (0.0, 1e-5, 1e-4):
            wv, wf = weld(v, f, tol)
            wf = wf[drop_degenerate(wf)]
            s = from_arrays(wv, wf)
            if s is not None:
                notes.append("Joined duplicate vertices.")
                break
    if s is None:
        d = diagnose(v, f)
        raise NotSolid("This mesh is not a closed solid: %d open edges, %d non-manifold edges, %d flipped edges. "
                       "Repair it first." % (d.open_edges, d.nonmanifold_edges, d.flipped_edges))
    if s.volume() < 0:
        v2, f2 = to_arrays(s)
        s = from_arrays(v2, f2[:, ::-1])
        notes.append("Turned an inside-out mesh the right way round.")
    pieces = s.decompose()
    if len(pieces) > 1:
        merged = m3.Manifold.batch_boolean(pieces, m3.OpType.Add)
        if abs(merged.volume() - s.volume()) > 1e-6 * abs(s.volume()):
            notes.append("Joined %d overlapping shells into one solid." % len(pieces))
            s = merged
    if s.is_empty() or s.volume() <= 0:
        raise NotSolid("This mesh has no volume.")
    return s, notes


def boundary_loops(f: np.ndarray) -> list[np.ndarray]:
    """Open boundary loops, in the direction that a filling face must use."""
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    have = set(map(tuple, edges.tolist()))
    nxt: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        if (b, a) not in have:
            nxt.setdefault(b, []).append(a)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, cur = [start], start
        while True:
            opts = nxt.get(cur)
            if not opts:
                loop = []
                break
            n = opts.pop()
            if not opts:
                del nxt[cur]
            cur = n
            if cur == start:
                break
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def _fill(v: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Triangulate a loop in its best-fit plane, or as a fan when it is not flat enough."""
    p = v[loop]
    n = np.cross(p, np.roll(p, -1, axis=0)).sum(0)
    ln = np.linalg.norm(n)
    if ln > 1e-12:
        n /= ln
        x = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
        x /= np.linalg.norm(x)
        q = np.stack([p @ x, p @ np.cross(n, x)], 1)
        t = np.asarray(m3.triangulate([q]), np.int64).reshape(-1, 3)
        if len(t) == len(loop) - 2 and len(np.unique(t)) == len(loop):
            return loop[t]
    i = np.arange(1, len(loop) - 1)
    return np.stack([np.full(len(i), loop[0]), loop[i], loop[i + 1]], 1)


def agree(f):
    """Turn faces so that neighbours agree about the outside. In every connected piece the smaller share is turned.
    Works on all faces at once: every face finds out from its parent in a tree over the surface whether it must turn."""
    e = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key = e.min(1) * (int(f.max()) + 1) + e.max(1)
    order = np.argsort(key, kind="stable")
    k = key[order]
    first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    two = first[np.diff(np.r_[first, len(k)]) == 2]        # an edge with more faces says nothing about their direction
    a, b = order[two], order[two + 1]
    same = e[a, 0] == e[b, 0]                               # both run along the edge the same way, so one is turned
    a, b, n = a // 3, b // 3, len(f)
    _, piece = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    _, start = np.unique(piece, return_index=True)
    # One more node joins all pieces, so that a single walk reaches every face.
    i, j = np.r_[a, np.full(len(start), n)], np.r_[b, start]
    odd = np.r_[same, np.zeros(len(start), bool)]
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    pair, at = np.unique(lo * (n + 1) + hi, return_index=True)
    lo, hi, odd = lo[at], hi[at], odd[at]
    g = csr_matrix((np.ones(2 * len(lo)), (np.r_[lo, hi], np.r_[hi, lo])), shape=(n + 1, n + 1))
    up = breadth_first_order(g, n, directed=False)[1].astype(np.int64)
    up[n] = n
    me = np.arange(n + 1)
    turn = odd[np.minimum(np.searchsorted(pair, np.minimum(me, up) * (n + 1) + np.maximum(me, up)), len(pair) - 1)]
    turn[n] = False
    while (up != n).any():                                  # follow the parents in doubling steps
        turn = turn ^ turn[up]
        up = up[up]
    turn = turn[:n]
    most = np.bincount(piece, turn) * 2 > np.bincount(piece)
    turn = turn ^ most[piece]
    return np.where(turn[:, None], f[:, ::-1], f)


def repair(v, f, max_hole: float | None = None, drop_fragments: bool = False):
    """Mend a mesh with the smallest changes that work. Returns (v, f, log).

    `max_hole` limits the diameter of the holes that are filled, in mm.
    """
    log: list[str] = []

    def said(n, what):
        if n:
            log.append("%s: %d." % (what, n))
    n0 = len(v)
    size = float(np.ptp(v, axis=0).max()) if len(v) else 0
    v, f = weld(v, f, max(size * 1e-7, 1e-7))
    said(n0 - len(v), "Joined duplicate vertices")
    ok = drop_degenerate(f)
    said(int((~ok).sum()), "Removed degenerate triangles")
    f = f[ok]
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)
    said(len(f) - len(first), "Removed duplicate triangles")
    f = f[np.sort(first)]
    for _ in range(5):                      # peel loose flaps off edges with too many faces
        edges, sides = edge_table(f)
        uses = np.bincount(sides.reshape(-1), minlength=len(edges))
        flap = (uses[sides] > 2).any(1) & (uses[sides] == 1).any(1)
        if not flap.any():
            break
        said(int(flap.sum()), "Removed loose flaps on non-manifold edges")
        f = f[~flap]
    if drop_fragments and len(f):
        _, comp = shells(f, len(v))
        share = np.bincount(comp, face_areas(v, f))
        small = share < 1e-4 * share.sum()
        said(int(small.sum()), "Removed tiny loose fragments")
        f = f[~small[comp]]
    d = diagnose(v, f)
    if d.flipped_edges:
        g = agree(f)
        left = diagnose(v, g).flipped_edges
        if left < d.flipped_edges:              # a surface that crosses itself can have no agreement at all
            f = g
            said(d.flipped_edges - left, "Made triangle directions agree, edges fixed")
    skipped = 0
    for loop in boundary_loops(f):
        if max_hole is not None and np.ptp(v[loop], axis=0).max() > max_hole:
            skipped += 1
            continue
        f = np.concatenate([f, _fill(v, loop)])
        log.append("Filled a hole with %d edges." % len(loop))
    said(skipped, "Left holes that are larger than the limit")
    s = from_arrays(v, f)
    if s is not None:
        if s.volume() < 0:
            f = f[:, ::-1]
            log.append("Turned an inside-out mesh the right way round.")
    used, inv = np.unique(f, return_inverse=True)
    return v[used], inv.reshape(-1, 3), log


def rebuild(v, f, h: float, check=lambda: None):
    """Rebuild a badly broken mesh as a new closed surface with cells of size h.
    Details smaller than h are lost."""
    from .implicit import isosurface
    from .nearest import SurfaceIndex
    v, f, _ = repair(v, f)                  # cap the holes, so that inside and outside are clear
    idx = SurfaceIndex(v, f)

    lo, hi = v.min(0), v.max(0)

    def field(p):
        d, _, _ = idx.closest(p)
        boxed = ((p > lo) & (p < hi)).all(1)
        return np.where(boxed & idx.inside(p, 15), -np.maximum(d, 1e-9), np.maximum(d, 1e-9))
    # The sign can jump across a hole, where the distance is not small, so cells
    # cannot be ruled out by distance alone. Test every cell instead.
    return isosurface(field, v.min(0) - h, v.max(0) + h, h, None, bisect=3, check=check)


def simplify(v, f, tolerance: float):
    """Fewer triangles, with the surface kept within about `tolerance` mm."""
    s, _ = make_solid(v, f)
    return to_arrays(s.simplify(tolerance))
