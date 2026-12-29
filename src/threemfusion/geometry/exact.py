"""Parts that still share the triangles of their cut.

When a model is cut by a solid operation, both sides of the cut get the very same triangles, once seen from each side.
The lengths of a triangle's edges, read in turning order from the longest one, do not change when the part is moved or
turned, so they are a key. Equal keys on two parts give a motion each, and the motions of a true cut all agree."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

SAME = 2e-3                 # mm between edges that count as equal: files round their numbers
LIMIT = 200000              # triangles of one part that are looked at, the largest first


class Keys:
    """The keys of one part's triangles: edges from the longest one on, corners in that order, areas."""

    def __init__(self, v, f, limit: int = LIMIT):
        p = v[f]
        e = np.linalg.norm(p - np.roll(p, -1, 1), axis=2)
        k = (e.argmax(1)[:, None] + np.arange(3)) % 3
        row = np.arange(len(f))[:, None]
        e = e[row, k]
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        # Tiny ones and needles say nothing about direction.
        good = np.flatnonzero((area > 2e-3) & (area > 0.03 * e[:, 0] ** 2) & (e.min(1) > 0.05))
        if len(good) > limit:
            good = good[np.argpartition(-area[good], limit)[:limit]]
        self.edges, self.corners, self.area = e[good], v[f[row, k][good]], area[good]
        self.beside = _beside(f[good])
        self._tree = None

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.edges)
        return self._tree


def _beside(f):
    """Pairs of rows of f that share an edge."""
    if not len(f):
        return np.zeros((0, 2), int)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64), 1)
    e = e[:, 0] * (int(f.max()) + 1) + e[:, 1]
    o = np.argsort(e, kind="stable")
    k = np.flatnonzero(e[o][1:] == e[o][:-1])
    return np.stack([o[k], o[k + 1]], 1) % len(f)


def _frames(p):
    x = p[:, 1] - p[:, 0]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(x, p[:, 2] - p[:, 0])
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], 2)


def _best(a, b, w):
    """The motion that lays points b on points a."""
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    u, _, vt = np.linalg.svd(((b - cb) * w[:, None]).T @ (a - ca))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, ca - r @ cb
    return m


def matches(a: Keys, b: Keys, keep: int = 12) -> list:
    """[(motion of b onto a, shared area in mm2, how many triangles, largest error in mm, how far they are from flat)], best first."""
    if not len(a.edges) or not len(b.edges):
        return []
    # Seen from the other side, a triangle turns the other way: the same longest edge, the other two swapped.
    d, j = a.tree.query(b.edges[:, [0, 2, 1]], 4, distance_upper_bound=SAME, workers=-1)
    i, k = np.nonzero(np.isfinite(d))
    j = j[i, k]
    if not len(i):
        return []
    # Where many triangles are alike, as on a cylinder, each says less.
    alike = np.isfinite(d).sum(1)[i]
    pa, pb = a.corners[j][:, [1, 0, 2]], b.corners[i]
    r = _frames(pa) @ np.swapaxes(_frames(pb), 1, 2)
    c = (b.corners.reshape(-1, 3).min(0) + b.corners.reshape(-1, 3).max(0)) / 2
    size = np.linalg.norm(np.ptp(b.corners.reshape(-1, 3), 0)) / 2
    t = pa.mean(1) - np.einsum("nij,nj->ni", r, pb.mean(1) - c)                    # where the middle of b comes to lie
    z = np.c_[t, r.reshape(-1, 9) * 0.5 * size]
    if len(z) > 60000:                          # equal strips and grids by the thousand: the least common ones decide
        o = np.argsort(alike, kind="stable")[:60000]
        z, j, i, alike = z[o], j[o], i[o], alike[o]
    out, w = [], b.area[i] / alike
    near = cKDTree(z)
    cells = np.unique(np.floor(z / 0.5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()       # crowded spots first
    votes = np.bincount(cells, w)
    lead = np.full(len(votes), -1)
    lead[cells[::-1]] = np.arange(len(z))[::-1]
    order = np.argsort(-votes)[:4 * keep]
    for g in order:
        if len(out) >= 6 or votes[g] < 0.05 * votes[order[0]] and out:
            break                               # what follows is chance
        s = np.array(near.query_ball_point(z[lead[g]], 0.6))
        if len(s) < 3:
            continue
        qa, qb = a.corners[j[s]][:, [1, 0, 2]], b.corners[i[s]]             # first only among themselves, which costs next to nothing
        for limit in (0.3, 0.05):
            m = _best(qa.reshape(-1, 3), qb.reshape(-1, 3), np.repeat(b.area[i[s]], 3))
            ok = np.linalg.norm(qb @ m[:3, :3].T + m[:3, 3] - qa, axis=2).max(1) < limit
            qa, qb, s = qa[ok], qb[ok], s[ok]
            if len(s) < 3:
                break
        if len(s) < 3:
            continue
        for limit in (0.3, 0.05, 0.02):
            qa, qb = a.corners[j[s]][:, [1, 0, 2]].reshape(-1, 3), b.corners[i[s]].reshape(-1, 3)
            m = _best(qa, qb, np.repeat(b.area[i[s]], 3))
            # Every pair of equal keys may join in, not only those of the first crowd.
            off = np.linalg.norm(b.corners[i] @ m[:3, :3].T + m[:3, 3] - a.corners[j][:, [1, 0, 2]], axis=2).max(1)
            s = np.flatnonzero(off < limit)
            if len(s) < 3:
                break
        if len(s) < 3 or any(np.abs((m - q[0])[:3, :3]).max() * size + np.linalg.norm(m[:3, :3] @ c + m[:3, 3] - q[0][:3, :3] @ c - q[0][:3, 3]) < 0.1 for q in out):
            continue
        s = s[np.unique(i[s], return_index=True)[1]]
        p = b.corners[i[s]].reshape(-1, 3)
        thick = np.linalg.svd(p - p.mean(0), compute_uv=False)[2] / np.sqrt(len(p))
        out.append((m, float(b.area[i[s]].sum()), len(s), float(off[s].max()), float(thick)))
    out.sort(key=lambda q: -q[1])
    return out[:keep]


def common(va, fa, vb, fb) -> list:
    return matches(Keys(va, fa), Keys(vb, fb))


def table(shapes: dict, cancelled=lambda: False) -> dict:
    """All pairs of parts that share cut triangles: {(i, j): matches of j on i}. shapes: {part: (vertices, faces)}"""
    keys = {i: Keys(*s) for i, s in shapes.items()}
    rows = sorted(keys)
    if len(rows) < 2:
        return {}
    e = np.concatenate([keys[i].edges for i in rows])
    of = np.repeat(np.arange(len(rows)), [len(keys[i].edges) for i in rows])
    # One look at all parts together tells which pairs are worth a closer one.
    d, j = cKDTree(e).query(e[:, [0, 2, 1]], 6, distance_upper_bound=SAME, workers=-1)
    # In fine meshes many triangles are alike by chance. On a real cut two neighbours are found on the same part, as
    # far from each other as here, and turned the same way.
    hit = np.where(np.isfinite(d), j, -1)
    start = np.cumsum([0, *(len(keys[i].edges) for i in rows)])
    mid = np.concatenate([keys[i].corners.mean(1) for i in rows])
    here = np.concatenate([_frames(keys[i].corners) for i in rows]).astype(np.float32)
    there = np.concatenate([_frames(keys[i].corners[:, [1, 0, 2]]) for i in rows]).astype(np.float32)        # as the other side has it
    of = np.append(of, -1)
    n = np.zeros((len(rows),) * 2)
    for x, i in enumerate(rows):
        s, t = keys[i].beside.T + start[x]
        far = np.linalg.norm(mid[s] - mid[t], axis=1)
        for u in range(hit.shape[1]):
            for w in range(hit.shape[1]):
                p, q = hit[s, u], hit[t, w]
                k = np.flatnonzero((of[p] == of[q]) & (p >= 0) & (q >= 0) & (p != q))
                k = k[np.abs(np.linalg.norm(mid[p[k]] - mid[q[k]], axis=1) - far[k]) < 2 * SAME]
                turn = there[p[k]] @ np.swapaxes(here[s[k]], 1, 2) - there[q[k]] @ np.swapaxes(here[t[k]], 1, 2)
                k = k[np.abs(turn).max((1, 2)) < 0.1]
                n[x] += np.bincount(of[p[k]], minlength=len(rows))
    n = np.maximum(n, n.T)
    pairs = [(rows[x], rows[y]) for x in range(len(rows)) for y in range(x + 1, len(rows)) if n[x, y] >= 3]
    for i in {i for i, _ in pairs}:
        keys[i].tree                            # built once, before several threads want it
    with ThreadPoolExecutor(6) as ex:
        got = ex.map(lambda p: [] if cancelled() else matches(keys[p[0]], keys[p[1]]), pairs)
        return {p: m for p, m in zip(pairs, got) if m}
