"""Sparse isosurface extraction with marching tetrahedra.

The field is only sampled where its surface can be. A field with a known
Lipschitz bound lets whole blocks be ruled out from one sample at the centre,
so nothing is missed and the work grows with the surface, not the volume.
Marching tetrahedra on a Kuhn grid has no ambiguous cases, so the result is
always a closed, two-sided surface.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np

CORNERS = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)])
TETS = np.array([[0, 1 << p[0], (1 << p[0]) | (1 << p[1]), 7] for p in itertools.permutations(range(3))])
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]
MAX_CELLS = 14_000_000


class Cancelled(Exception):
    pass


class TooDetailed(ValueError):
    pass


def isosurface(field: Callable[[np.ndarray], np.ndarray], lo, hi, h: float, lipschitz: float | None,
               cell_filter: Callable[[np.ndarray, float], np.ndarray] | None = None, bisect: int = 5,
               continuous: bool = True, check: Callable[[], None] = lambda: None):
    """Triangulate {field = 0}; the field is negative inside.

    `cell_filter(centres, half_diagonal)` may rule out cells when no Lipschitz
    bound exists. The surface must lie strictly inside [lo, hi].
    Returns (vertices, faces) with outward-facing triangles.
    """
    lo = np.asarray(lo, float) - h * np.array([1.37, 1.61, 1.53])   # off any axis-aligned plane
    n = np.ceil((np.asarray(hi, float) + 1.5 * h - lo) / h).astype(np.int64)
    step = 1
    while step < 16 and (n / (step * 2)).max() > 8:
        step *= 2
    top = np.ceil(n / step).astype(int)
    cells = np.stack(np.meshgrid(*(np.arange(k) for k in top), indexing="ij"), -1).reshape(-1, 3) * step
    while True:
        check()
        centre = lo + (cells + step / 2) * h
        half = step * h * np.sqrt(3) / 2
        if lipschitz is not None:
            cells = cells[np.abs(field(centre)) <= lipschitz * half * 1.01]
        elif cell_filter is not None:
            cells = cells[cell_filter(centre, half)]
        if step == 1 or len(cells) == 0:
            break
        step //= 2
        if len(cells) * 8 > MAX_CELLS * 2:
            raise TooDetailed("This model needs more detail than fits in memory. Choose a lower quality.")
        cells = (cells[:, None, :] + CORNERS[None] * step).reshape(-1, 3)
    if len(cells) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    if len(cells) > MAX_CELLS:
        raise TooDetailed("This model needs more detail than fits in memory. Choose a lower quality.")

    dims = n + 40
    key = lambda c: (c[..., 0] * dims[1] + c[..., 1]) * dims[2] + c[..., 2]
    unit = np.array([dims[1] * dims[2], dims[2], 1])

    def position(k):
        return lo + np.stack([k // (dims[1] * dims[2]), k // dims[2] % dims[1], k % dims[2]], -1) * h

    def sample(k):
        out = np.empty(len(k))
        for i in range(0, len(k), 1_000_000):
            check()
            out[i:i + 1_000_000] = field(position(k[i:i + 1_000_000]))
        return out
    cell = np.unique(key(cells))                                    # a cell is named by its lowest corner
    offsets = CORNERS @ unit
    nodes = np.unique(cell[:, None] + offsets)
    val = sample(nodes)
    # Distances to real, damaged meshes are not perfectly smooth, so the search
    # above can lose a cell. The surface would then have a hole. Follow it: where
    # it leaves a known cell through a face, the cell behind that face is needed.
    fresh = cell
    while len(fresh):
        s = (val < 0)[np.searchsorted(nodes, fresh[:, None] + offsets)]
        want = []
        for axis in range(3):
            for side in (0, 1):
                f = s[:, CORNERS[:, axis] == side]
                want.append(fresh[f.any(1) & ~f.all(1)] + (unit[axis] if side else -unit[axis]))
        fresh = np.setdiff1d(np.concatenate(want), cell)
        at = np.stack([fresh // unit[0], fresh // unit[1] % dims[1], fresh % dims[2]], -1)
        fresh = fresh[((at >= 0) & (at + 1 < dims)).all(1)]
        cell = np.union1d(cell, fresh)
        if len(cell) > MAX_CELLS:
            raise TooDetailed("This model needs more detail than fits in memory. Choose a lower quality.")
        new = np.setdiff1d(fresh[:, None] + offsets, nodes)
        if len(new):
            nodes = np.concatenate([nodes, new])
            val = np.concatenate([val, sample(new)])
            o = np.argsort(nodes)
            nodes, val = nodes[o], val[o]
    pos = position(nodes)
    inv = np.searchsorted(nodes, cell[:, None] + offsets)
    neg = val < 0
    s = neg[inv]
    inv = inv[s.any(1) & ~s.all(1)]
    tets = inv[:, TETS].reshape(-1, 4)
    s = neg[tets]
    c = s.sum(1)
    tets, s, c = tets[(c > 0) & (c < 4)], s[(c > 0) & (c < 4)], c[(c > 0) & (c < 4)]
    if len(tets) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    order = np.argsort(~s, axis=1, kind="stable")                   # inside corners first
    t = np.take_along_axis(tets, order, 1)
    tris = []                                                       # (k,3,2) node pairs
    i = t[c == 1]
    tris.append(np.stack([i[:, [0, 1]], i[:, [0, 2]], i[:, [0, 3]]], 1))
    i = t[c == 3]
    tris.append(np.stack([i[:, [0, 3]], i[:, [1, 3]], i[:, [2, 3]]], 1))
    i = t[c == 2]
    q = [i[:, [0, 2]], i[:, [0, 3]], i[:, [1, 3]], i[:, [1, 2]]]
    tris += [np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]
    tris = np.concatenate(tris)                                     # each pair is (inside, outside)
    N = len(nodes)
    ek, faces = np.unique(tris[..., 0] * N + tris[..., 1], return_inverse=True)
    faces = faces.reshape(-1, 3)
    a, b = pos[ek // N], pos[ek % N]
    mid = (a + b) / 2
    nrm = np.cross(mid[faces[:, 1]] - mid[faces[:, 0]], mid[faces[:, 2]] - mid[faces[:, 0]])
    out = (b - a)[faces].sum(1)
    flip = np.einsum("ij,ij->i", nrm, out) < 0
    faces[flip] = faces[flip][:, ::-1]
    fa, fb = val[ek // N], val[ek % N]
    t0, t1 = np.zeros(len(ek)), np.ones(len(ek))
    d = b - a
    for _ in range(bisect):
        check()
        tm = (t0 + t1) / 2
        fm = field(a + tm[:, None] * d)
        m = fm < 0
        t0, fa = np.where(m, tm, t0), np.where(m, fm, fa)
        t1, fb = np.where(m, t1, tm), np.where(m, fb, fm)
    w = fa / np.where(fa == fb, 1, fa - fb) if continuous else 0.5
    tt = np.clip(t0 + (t1 - t0) * np.where(fa == fb, 0.5, w), 1e-3, 1 - 1e-3)
    return a + tt[:, None] * d, faces
