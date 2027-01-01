"""The layer just under the painted surface, cut exactly along the paint.

A cut surface that is sampled on a grid loses strokes thinner than two grid
steps and moves every border by a fraction of a step. So the grid only decides
what happens deeper inside. Near the color borders the painted triangles
themselves are grown a little way into the model, and each of these prisms goes
to the color that is painted on top of it. Neighbouring prisms share their walls,
and a wall runs exactly through the painted border.
"""
from __future__ import annotations

import manifold3d as m3
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .nearest import LineIndex, SurfaceIndex
from .solid import crossing_faces, from_arrays

OUT = 1e-3              # mm, how far a prism stands out of the surface, so that no two faces coincide
LEAN = 2e-3             # mm, how far the walls of a cutter lean over, for the same reason
DEPTH = 0.8             # mm
LEAST = 0.01            # mm, no prism gets thinner than this on purpose
SHARE = 0.42            # of the local thickness; two opposite colors then never meet


def _cross(v, f):
    o = v[f[:, 0]]
    (a, b, c), (x, y, z) = (v[f[:, 1]] - o).T, (v[f[:, 2]] - o).T
    return np.stack([b * z - c * y, c * x - a * z, a * y - b * x], 1)


def _unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


class Skin:
    def __init__(self, v, f, key, depth: float = DEPTH, reach: float = 1.2, check=lambda: None):
        """`key` tells which part each face belongs to."""
        self.v, self.f = v, f
        n = _cross(v, f)
        if np.einsum("ij,ij->", v[f[:, 0]] - v.mean(0), n) < 0:
            n = -n
            self.f = f = f[:, ::-1]
        # Faces within `reach` of a border are the only ones a coarse cut can get wrong.
        m = len(f)
        e = np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2)
        size = int(f.max()) + 1
        code = np.minimum(e[:, 0], e[:, 1]) * size + np.maximum(e[:, 0], e[:, 1])
        order = np.argsort(code, kind="stable")
        same = np.flatnonzero(code[order][1:] == code[order][:-1])
        a, b = order[same], order[same + 1]
        differs = key[a // 3] != key[b // 3]
        self.band = np.zeros(m, bool)
        if not differs.any():
            return
        seg = v[e[a[differs]]]
        self.rim = e[a[differs]]
        c = v[f].mean(1)
        r = np.linalg.norm(v[f] - c[:, None], axis=2).max(1)
        self.band = LineIndex(seg).closest(c)[0] <= reach + r
        ends = self.band[a // 3] != self.band[b // 3]
        self.rim = np.concatenate([self.rim, e[np.where(self.band[a // 3], a, b)[ends]]])
        check()
        self._directions(n, depth)
        check()
        self._depths(depth, check)

    def _directions(self, n, depth):
        """One direction per vertex along which its prisms grow. Smoothed, so that
        fine bumps do not make neighbouring prisms run into each other."""
        v, f = self.v, self.f
        raw = np.zeros_like(v)
        for k in range(3):
            for a in range(3):
                raw[:, a] += np.bincount(f[:, k], n[:, a], minlength=len(v))
        raw = _unit(raw)
        g = f[self.band]
        i, j = np.concatenate([g[:, 0], g[:, 1], g[:, 2]]), np.concatenate([g[:, 1], g[:, 2], g[:, 0]])
        link = coo_matrix((np.ones(2 * len(i)), (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(len(v),) * 2).tocsr()
        link.data[:] = 1
        edge = float(np.median(np.linalg.norm(v[i] - v[j], axis=1)))
        d = raw.copy()
        for _ in range(int(np.clip((depth / max(edge, 1e-3)) ** 2, 1, 30))):
            d = _unit(d + link @ d)
        # Every face must still see its prism grow inwards.
        fn = _unit(n[self.band])
        for turn in range(30):
            low = np.einsum("ijk,ik->ij", d[g], fn) < 0.3
            if not low.any():
                break
            for k in range(3):
                np.add.at(d, g[low[:, k], k], 0.25 * fn[low[:, k]])
            d = _unit(d)
        self.d, self.fn = d, fn

    def _depths(self, depth, check):
        """How deep each vertex may go: less than half way to the other side, and
        not so deep that the prisms turn over or cross."""
        v, g, d = self.v, self.f[self.band], self.d
        use = np.unique(g)
        whole = SurfaceIndex(v, self.f)
        t = np.full(len(v), depth)
        h, _ = whole.cast(v[use] - d[use] * 2e-3, -d[use])
        t[use] = np.clip(SHARE * (h + 2e-3), LEAST, depth)
        for _ in range(8):                          # other walls beside the path count too
            check()
            p = v[use] - d[use] * t[use, None]
            near = whole.closest(p, exact=False)[0] < 0.4 * t[use]
            near &= t[use] > LEAST
            if not near.any():
                break
            t[use[near]] = np.maximum(t[use[near]] * 0.65, LEAST)
        big = np.linalg.norm(v[g] - v[g[:, [1, 2, 0]]], axis=2).max(1) > 1.5
        for _ in range(8):                          # a large face can span a thin spot
            if not big.any():
                break
            i = np.flatnonzero(big)
            w = np.array([[1, 1, 1], [2, 2, 0], [0, 2, 2], [2, 0, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
            w /= w.sum(1, keepdims=True)
            top = np.einsum("kc,ncx->nkx", w, v[g[i]]).reshape(-1, 3)
            low = np.einsum("kc,ncx->nkx", w, (v - d * t[:, None])[g[i]]).reshape(-1, 3)
            step = top - low
            long = np.linalg.norm(step, axis=1)
            way = -step / np.maximum(long, 1e-9)[:, None]
            h, _ = whole.cast(top + way * 2e-3, way)
            bad = (long > 0.45 * (h + 2e-3)).reshape(-1, len(w)).any(1)
            bad &= (t[g[i]] > LEAST).any(1)
            if not bad.any():
                break
            at = np.unique(g[i[bad]])
            t[at] = np.maximum(t[at] * 0.65, LEAST)
            big[:] = False
            big[i] = True
        for _ in range(30):                         # no prism may turn over on its way down
            check()
            bad = np.zeros(len(g), bool)
            for s in (0.5, 1.0):
                q = v - d * (s * t)[:, None]
                c = _cross(q, g)
                bad |= np.einsum("ij,ij->i", c, self.fn) < 0.15 * np.linalg.norm(c, axis=1)
            bad &= (t[g] > 1e-4).any(1)
            if not bad.any():
                break
            at = np.unique(g[bad])
            t[at] *= 0.6
        self.t = t
        self._uncross(check)

    def _uncross(self, check):
        """Make the prisms shallower wherever their floors or walls still pass through each other."""
        v, g, n = self.v, self.f[self.band], len(self.v)
        a, b = np.sort(self.rim, 1).T             # prisms() divides a wall along the same diagonal, from whichever side it comes
        use = np.unique(g)
        f = np.concatenate([g, g[:, ::-1] + n, np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)])
        sides = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]])
        long = np.linalg.norm(v[sides[:, 0]] - v[sides[:, 1]], axis=1)
        everything = f
        for turn in range(40):
            check()
            if turn:                                # only what lies near the last changes can be new
                near = cKDTree(v[at]).query(v[use], distance_upper_bound=2 * float(self.t.max()), workers=-1)[0] < np.inf
                close = np.zeros(n, bool)
                close[use[near]] = True
                f = f[close[f % n].any(1)]
            pairs = crossing_faces(np.concatenate([v, v - self.d * (1.02 * self.t + LEAN)[:, None]]), f)      # as deep as a cutter goes
            at = np.unique(f[pairs.reshape(-1)] % n)
            at = at[self.t[at] > 1e-4]
            if len(at) == 0:
                if len(f) == len(everything):
                    break
                f, at = everything, use             # one last look at all of them together
                continue
            before = self.t.copy()
            self.t[at] *= 0.6 if turn < 6 else 0.3
            if turn >= 3:                           # a floor that drops too steeply from a shallow spot runs into the next prism
                for _ in range(3):
                    for i, j in (sides.T, sides.T[::-1]):
                        np.minimum.at(self.t, i, self.t[j] + 0.5 * long)
            at = np.flatnonzero(self.t < before)
        self.turns = turn

    def _patch(self, faces):
        """Corner groups of a patch. Where a patch only touches itself in a point
        or along an edge, each side gets a vertex of its own."""
        g = self.f[faces]
        m = len(g)
        size = len(self.v)
        a, b = g.reshape(-1), np.roll(g, -1, 1).reshape(-1)        # half edge i runs from corner i to the next one
        nxt = np.arange(3 * m).reshape(-1, 3)[:, [1, 2, 0]].reshape(-1)
        there, back = a * size + b, b * size + a
        order = np.argsort(there, kind="stable")
        s = there[order]
        lo, hi = np.searchsorted(s, back, "left"), np.searchsorted(s, back, "right")
        own = np.searchsorted(s, there, "right") - np.searchsorted(s, there, "left")
        paired = (hi - lo == 1) & (own == 1)
        twin = order[np.minimum(lo, len(s) - 1)]
        i = np.flatnonzero(paired)
        j = twin[i]
        # corner i sits on the same vertex as the corner after the twin
        rows, cols = np.concatenate([i, nxt[i]]), np.concatenate([nxt[j], j])
        n, group = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * m,) * 2), directed=False)
        vert = np.empty(n, np.int64)
        vert[group] = a
        rim = np.flatnonzero(~paired)
        return group.reshape(-1, 3), vert, np.stack([group[rim], group[nxt[rim]]], 1), rim // 3

    def prisms(self, faces, lean: float = 0.0) -> m3.Manifold:
        """The layer under the chosen faces as one solid. With `lean` it is a
        little larger than what lies under them, except at the surface itself."""
        faces = np.flatnonzero(faces & self.band)
        if len(faces) == 0:
            return m3.Manifold()
        g, vert, rim, rim_face = self._patch(faces)
        n = len(vert)
        p, d, t = self.v[vert], self.d[vert], self.t[vert]
        out, low = p + d * OUT, p - d * (t * (1.02 if lean else 1) + lean)[:, None]
        alone = np.bincount(vert, minlength=len(self.v))[vert] == 1
        if lean or not alone.all():
            fn = _unit(_cross(self.v, self.f[faces]))[rim_face]
            way = _unit(np.cross(p[rim[:, 1]] - p[rim[:, 0]], fn))
            side = np.zeros_like(p)
            for k in range(2):
                np.add.at(side, rim[:, k], way)
            # Where the patch only touches itself in a point, a cutter keeps its sides
            # apart instead and what it must spare grows together, or the parts
            # would hang together by an edge without width.
            side = _unit(side) * np.where(alone, lean, -LEAN if lean else LEAN / 2)[:, None]
            low = low + side
        on = np.unique(rim)
        mid = np.full(n, -1)
        mid[on] = 2 * n + np.arange(len(on))
        a, b = rim.T
        A, B, am, bm, al, bl = a, b, mid[a], mid[b], a + n, b + n
        # A wall is a little twisted, so its two triangles depend on the diagonal. Both neighbours take the same one.
        up = vert[a] < vert[b]
        tri = np.concatenate([g, g[:, ::-1] + n] + [np.stack(x, 1) for x in
                             ((B, A, am), (B, am, bm), (bm, am, np.where(up, al, bl)), (np.where(up, bm, am), al, bl))])
        s = from_arrays(np.concatenate([out, low, p[on]]), tri)
        return m3.Manifold() if s is None else s
