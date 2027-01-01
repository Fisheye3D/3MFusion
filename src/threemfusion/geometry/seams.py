"""Find how parts go together by the outlines of their cut faces.

A cut runs along a closed line on the outside of the whole. Both halves keep that line: it is the edge of the cut face
on either side. So the surface of every part is divided along its sharp edges, and the outline of each area is
followed. A short stretch of an outline, seen from one of its points, is a key that no motion changes. The other half
has the same stretch, seen from the other side. Each pair of like stretches gives a whole motion, and a true seam
gives the same motion over and over along its length."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import native

SHARP = 32.0                # degrees between two triangles that make an edge
STEP = 0.25                 # mm between the points of an outline
ROW = 12                    # so many equal holes of one part are looked at
REACHES = (2.0, 4.0, 8.0, 16.0)        # mm of outline to each side that make a key
SPOTS = np.array([-1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1])


def _edges(f):
    """Every edge that two triangles share: (corner a, corner b, triangle where it runs a to b, the other one)."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    t = np.tile(np.arange(len(f)), 3)
    lo, hi = e.min(1), e.max(1)
    o = np.lexsort((hi, lo))
    same = (lo[o][1:] == lo[o][:-1]) & (hi[o][1:] == hi[o][:-1])
    k = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])
    i, j = o[k], o[k + 1]
    turn = e[i, 0] > e[i, 1]
    i, j = np.where(turn, j, i), np.where(turn, i, j)
    return e[i, 0], e[i, 1], t[i], t[j]


class Outlines:
    """The outlines of a part's areas, as evenly spaced points with a frame each: inward along the area, its normal, along the outline."""

    def __init__(self, v, f, sharp: float = SHARP):
        key = np.round(np.asarray(v, float) / 1e-4).astype(np.int64)
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        v, f = np.asarray(v, float)[first], back.ravel()[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        area = np.linalg.norm(n, axis=1)
        n = n / np.maximum(area, 1e-12)[:, None]
        a, b, s, t = _edges(f)
        flat = np.einsum("ij,ij->i", n[s], n[t]) > np.cos(np.radians(sharp))
        flat |= (area[s] < 1e-5) | (area[t] < 1e-5)
        count, of = connected_components(coo_matrix((np.ones(flat.sum()), (s[flat], t[flat])), (len(f),) * 2), directed=False)
        size = np.bincount(of, area / 2, count)
        self.x, self.frame, self.out, self.loop, self.length = [], [], [], [], []
        border = of[s] != of[t]
        # Each border edge belongs to two areas, and runs the other way round for the second.
        ea, eb = np.r_[a[border], b[border]], np.r_[b[border], a[border]]
        mine, other = np.r_[s[border], t[border]], np.r_[t[border], s[border]]
        good = size[of[mine]] > 0.8
        ea, eb, mine, other = ea[good], eb[good], mine[good], other[good]
        o = np.lexsort((ea, of[mine]))
        ea, eb, mine, other = ea[o], eb[o], mine[o], other[o]
        code = of[mine].astype(np.int64) * len(v) + ea
        nxt = np.searchsorted(code, of[mine].astype(np.int64) * len(v) + eb)
        ok = nxt < len(code)
        ok[ok] = code[nxt[ok]] == (of[mine].astype(np.int64) * len(v) + eb)[ok]
        used = np.zeros(len(ea), bool)
        for start in range(len(ea)):
            if used[start]:
                continue
            walk, k = [], start
            while not used[k]:
                used[k] = True
                walk.append(k)
                if not ok[k]:
                    break
                k = nxt[k]
                if used[k] and k + 1 < len(code) and code[k + 1] == code[k] and not used[k + 1]:     # the outline touches itself here
                    k += 1
            if len(walk) >= 3 and k == start:
                self._add(v[ea[walk]], n[mine[walk]], n[other[walk]])
        z = lambda q, s: np.concatenate(q) if q else np.zeros(s)
        self.x, self.frame, self.out = z(self.x, (0, 3)), z(self.frame, (0, 3, 3)), z(self.out, (0, 2))
        self.start = np.cumsum([0] + self.length)
        self.loop = np.repeat(np.arange(len(self.length)), self.length)
        # Where two flat faces meet in a straight edge, any other such edge looks the same.
        k = np.arange(len(self.x)) - self.start[self.loop]
        size = np.array(self.length, int)[self.loop] if self.length else np.zeros(0, int)
        far = lambda s: self.start[self.loop] + (k + s) % np.maximum(size, 1)
        o = np.einsum("nij,nj->ni", self.frame[:, :, :2], self.out)
        self.plain = np.ones(len(self.x), bool)
        for s in (-8, 8):
            for q in (o, self.frame[:, :, 2]):
                self.plain &= np.einsum("ij,ij->i", q, q[far(s)]) > np.cos(np.radians(2.5))

    def _add(self, p, n, o):
        d = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
        s = np.r_[0, np.cumsum(d)]
        if s[-1] < 3:
            return
        m = int(np.ceil(s[-1] / STEP))
        u = np.arange(m) * s[-1] / m
        q = np.r_[p, p[:1]]
        x = np.stack([np.interp(u, s, q[:, k]) for k in range(3)], 1)
        at = np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(d) - 1)
        smooth = lambda y, w: sum(np.roll(y, k, 0) for k in range(-w, w + 1)) / (2 * w + 1)
        x = smooth(x, 1)
        w = max(1, min(3, m // 8))
        t = np.roll(x, -w, 0) - np.roll(x, w, 0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        n, o = smooth(n[at], w), smooth(o[at], w)
        n -= np.einsum("ij,ij->i", n, t)[:, None] * t
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        into = np.cross(n, t)                       # the area lies to the left of its outline
        o -= np.einsum("ij,ij->i", o, t)[:, None] * t
        o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        self.x.append(x)
        self.frame.append(np.stack([into, n, t], 2))
        self.out.append(np.stack([np.einsum("ij,ij->i", o, into), np.einsum("ij,ij->i", o, n)], 1))
        self.length.append(m)

    def keys(self, reach: float, mate: bool, rows):
        """The outline around these points, in their own frames. mate: as the other side of the seam has it."""
        l = self.loop[rows]
        m, a = np.array(self.length)[l], self.start[l]
        out = []
        for s in SPOTS:
            k = a + (rows - a + int(round((-s if mate else s) * reach / STEP))) % m
            c = np.einsum("nji,nj->ni", self.frame[rows], self.x[k] - self.x[rows])
            out.append(c * (1, -1, -1) if mate else c)
        return np.concatenate(out, 1)

    def usable(self, reach: float):
        """Points on outlines long enough for such a key, about one for every tenth of it."""
        if not len(self.x):
            return np.zeros(0, int)
        m = np.array(self.length)[self.loop]
        k = np.arange(len(self.x)) - self.start[self.loop]
        return np.flatnonzero((m * STEP > 2.2 * reach) & (k % max(1, int(reach / STEP / 8)) == 0))


class Row:
    """The outlines of several parts side by side, so that one search covers them all."""
    keys, usable = Outlines.keys, Outlines.usable

    def __init__(self, items: dict, boxes: dict, gap: float):
        self.ids = [i for i in items if len(items[i].x)]
        self.shift, x = {}, 0.0
        for i in self.ids:
            lo, hi = boxes[i]
            self.shift[i] = np.array([x - lo[0], -(lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2])
            x += hi[0] - lo[0] + gap
        self.ends = np.cumsum([boxes[i][1][0] - boxes[i][0][0] + gap for i in self.ids]) - gap / 2
        own = [items[i] for i in self.ids]
        join = lambda q, s: np.concatenate(q) if q else np.zeros(s)
        self.x = join([o.x + self.shift[i] for i, o in zip(self.ids, own)], (0, 3))
        self.frame, self.out = join([o.frame for o in own], (0, 3, 3)), join([o.out for o in own], (0, 2))
        self.length = [n for o in own for n in o.length]
        self.start = np.cumsum([0] + self.length)
        self.loop = np.repeat(np.arange(len(self.length)), self.length)

    def matches(self, b, centre, size, keep: int = 24) -> list:
        """[(part, motion of b onto it, length)], best first."""
        out = []
        on = lambda m: np.minimum(np.searchsorted(self.ends, (m[:, :3, :3] @ centre + m[:, :3, 3])[:, 0]), len(self.ids) - 1)
        for m, length in matches(self, b, keep, size, centre, part=on) if len(self.x) else ():
            i = self.ids[int(on(m[None])[0])]
            m = m.copy()
            m[:3, 3] -= self.shift[i]
            out.append((i, m, length))
        return out


def telling(k):
    """How far a key is from a straight line, in mm. A straight stretch fits anywhere."""
    p = k.reshape(len(k), -1, 3)
    return np.sqrt((p[:, :, :2] ** 2).sum(2).mean(1))


def matches(a: Outlines, b: Outlines, keep: int = 12, size: float = 20.0, centre=None, slack: float = 0.12, part=None) -> list:
    """[(motion of b onto a, length of the shared outline in mm)], best first.
    part: tells for motions on which of several parts b comes to lie, so that each of them gets its share of the tries."""
    centre = np.zeros(3) if centre is None else np.asarray(centre, float)
    z, rs, ts, w = [], [], [], []
    for reach in REACHES:
        ia, ib = a.usable(reach), b.usable(reach)
        if not len(ia) or not len(ib):
            continue
        ka, kb = a.keys(reach, False, ia), b.keys(reach, True, ib)
        ga, gb = telling(ka), telling(kb)
        ok = ga > 0.06 * reach
        ia, ka = ia[ok], ka[ok]
        ok = gb > 0.06 * reach
        ib, kb = ib[ok], kb[ok]
        if not len(ia) or not len(ib):
            continue
        tol = (slack + 0.02 * reach) * np.sqrt(len(SPOTS))
        tree, most = cKDTree(ka), min(8, len(ka)) if not isinstance(a, Row) else min(24, len(ka))
        d, j = tree.query(kb, most, distance_upper_bound=tol)
        d, j = d.reshape(len(kb), -1), j.reshape(len(kb), -1)
        # The rims of nine equal holes hold a thousand points that look the same. The nearest few would all be of one or two
        # of them, so some are drawn from all.
        full = np.flatnonzero(d[:, -1] < d[:, 0] + 0.3 * tol)
        if len(full) and len(ka) > most:
            full = full[:: max(len(full) // 2000, 1)]
            dd, jj = tree.query(kb[full], min(1500, len(ka)), distance_upper_bound=tol)
            ok = dd < dd[:, :1] + 0.3 * tol
            pull = np.where(ok, np.random.default_rng(7).random(dd.shape), 2.0)
            take = np.argpartition(pull, most - 1, axis=1)[:, :most]
            d[full], j[full] = np.take_along_axis(dd, take, 1), np.take_along_axis(jj, take, 1)
        i, k = np.nonzero(np.isfinite(d))
        j = j[i, k]
        r = a.frame[ia[j]] * np.array([1, -1, -1.0]) @ np.swapaxes(b.frame[ib[i]], 1, 2)
        t = a.x[ia[j]] - np.einsum("nij,nj->ni", r, b.x[ib[i]] - centre)
        rs.append(r)
        ts.append(t)
        # The outside runs on smoothly across a seam: what one side turns up, the other turns down.
        oa, ob = a.out[ia[j]], b.out[ib[i]]
        w.append((1.0 + 1.0 * (np.abs(oa * (1, -1) + ob * (1, 1)).sum(1) < 0.35)) * reach / (1 + np.isfinite(d).sum(1)[i]))
    if not rs:
        return []
    r, t, w = np.concatenate(rs), np.concatenate(ts), np.concatenate(w)
    if len(r) > 60000:
        o = np.argsort(-w)[:60000]
        r, t, w = r[o], t[o], w[o]
    z = np.c_[t, r.reshape(-1, 9) * 0.5 * size]
    wide = 0.6 + 0.04 * size
    near = cKDTree(z)
    cells = np.unique(np.floor(z / wide).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    votes = np.bincount(cells, w)
    lead = np.full(len(votes), -1)
    lead[cells[::-1]] = np.arange(len(z))[::-1]
    out, first = [], []
    ta = cKDTree(a.x)
    top = np.argsort(-votes)[:(12 if part is None else 30) * keep]
    for s in near.query_ball_point(z[lead[top]], wide):
        if len(s) < 2:
            continue
        u, _, vt = np.linalg.svd((r[s] * w[s][:, None, None]).sum(0))
        m = np.eye(4)
        m[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        m[:3, 3] = np.average(t[s], axis=0, weights=w[s]) - m[:3, :3] @ centre
        first.append(m)
    if not first:
        return []
    # A quick look at a few points of all, and only the best are followed closely.
    m = np.array(first)
    pick = np.random.default_rng(1).permutation(len(b.x))[:400]
    p = b.x[pick] @ np.swapaxes(m[:, :3, :3], 1, 2) + m[:, None, :3, 3]
    d, j = ta.query(p.reshape(-1, 3), distance_upper_bound=1.5)
    hit = np.isfinite(d)
    n = (b.frame[pick][:, :, 1] @ np.swapaxes(m[:, :3, :3], 1, 2)).reshape(-1, 3)
    hit[hit] = np.einsum("ij,ij->i", a.frame[j[hit]][..., 1], n[hit]) < -0.7
    on = (hit * (1 - np.minimum(d, 1.5) / 2)).reshape(len(m), -1).sum(1)
    order = np.argsort(-on)
    if part is None:
        order = order[:int(1.5 * keep)]
    else:                                       # the best of all, and the best few on every part
        ids, seen, spots, few = part(m), {}, {}, []
        same = np.concatenate([m[:, :3, :3].reshape(-1, 9) * 0.5 * size, m[:, :3, :3] @ centre + m[:, :3, 3]], 1)
        for n, k in enumerate(order):
            mine = seen.setdefault(int(ids[k]), [])
            if on[k] <= 0 or any(np.abs(same[k] - same[q]).max() < 0.5 for q in mine):
                continue
            known = spots.setdefault(int(ids[k]), [])
            new = not any(np.abs(same[k, 9:] - q).max() < 1 for q in known)
            if n >= keep and len(mine) >= 4 and (not new or len(known) >= ROW or on[k] < 0.6 * on[mine[0]]):
                continue                        # only another hole of a row of equal ones is still worth a look
            if new:
                known.append(same[k, 9:])
            mine.append(k)
            few.append(k)
        order = few
    if not hasattr(a, "tree"):
        a.tree = _tree(a)
    for q, length in native.shared(lambda k: _follow(a.tree, b, m[k]), list(order)):
        if length > 2:
            out.append((q, length))
    out.sort(key=lambda q: -q[1])
    new = []
    for m, l in out:
        if not any(np.abs((m - q)[:3, :3]).max() * size + np.linalg.norm((m - q)[:3, :3] @ centre + (m - q)[:3, 3]) < 0.8 for q, _ in new):
            new.append((m, l))
    # A round plug fits a hole in every turn. One turn for each hole comes first, so that all of a row of holes are known.
    spots: list = []
    turns = []
    for m, l in new:
        c = m[:3, :3] @ centre + m[:3, 3]
        q = next((q for q in spots if np.abs(q[0] - c).max() < 1), None)
        if q is None:
            spots.append(q := [c, 0, l])
        turns.append(q[1])
        q[1] += 1
    best = new[0][1] if new else 0
    new = [new[i] for i in sorted(range(len(new)), key=lambda i: (new[i][1] < 0.8 * best, turns[i] > 1, -new[i][1]))]
    if part is None or not new:
        return new[:keep]
    ids, count = part(np.array([m for m, _ in new])), {}
    keep_it = []
    for n, i in enumerate(ids):
        count[int(i)] = count.get(int(i), 0) + 1
        keep_it.append(n < keep or count[int(i)] <= 3 or count[int(i)] <= ROW and new[n][1] > 0.8 * best)
    return [x for x, ok in zip(new, keep_it) if ok]


def _tree(a):
    """The points of an outline for _follow: their places, normals and directions, in the order of the search tree."""
    t = native.Points(a.x)
    return t.items, np.ascontiguousarray(a.frame[t.order][:, :, 1]), np.ascontiguousarray(a.frame[t.order][:, :, 2]), t.start, t.box, t.parts


def _follow(tree, b, m):
    """Pull the outlines together. Returns the motion and the length that runs together, seen from opposite sides."""
    s = slice(None, None, 2)
    m = np.array(m, float)
    n = native._follow(*tree, *(np.ascontiguousarray(q) for q in (b.x[s], b.frame[s][:, :, 1], b.frame[s][:, :, 2])), m)
    return m, n * STEP * 2


def common(va, fa, vb, fb) -> list:
    c = (vb.min(0) + vb.max(0)) / 2
    return matches(Outlines(va, fa), Outlines(vb, fb), centre=c, size=float(np.linalg.norm(np.ptp(vb, 0)) / 2))
