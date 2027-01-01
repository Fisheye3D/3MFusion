"""Let all joints of a figure settle together.

Parts that are added one after the other leave a small error at each joint, and the errors add up along a chain. Here
every part may move a little at once, so that all touching faces and seams come as close as they can. Parts that the
file or an exact cut holds together move as one."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .evidence import _box


LOOSE = 0.3         # mm between touching faces, at most. More is no clearance but a wrong place


def _pull(a, b, m, reach, count, rng, kept: dict):
    """Where points of b (lying at m in a's frame) should go: (points, directions, distances, weights, faces), all in a's frame.
    faces: whether these are points of touching faces, which stay one clearance apart, or of outlines."""
    out = []
    lo, hi = np.maximum(a.lo, _box(b, m)[0]) - reach, np.minimum(a.hi, _box(b, m)[1]) + reach
    r = m[:3, :3].T
    if "i" not in kept:                         # the points that can matter are chosen once
        p = b.p @ r + m[:3, 3]
        i = np.flatnonzero(((p > lo) & (p < hi)).all(1))
        each = len(i) / max(min(len(i), 6 * count), 1)
        if len(i) > 6 * count:
            i = rng.choice(i, 6 * count, replace=False)
        if len(i):
            i = i[a.closest(p[i], 1.5 * reach)[0] < 1.5 * reach]
        if len(i) > count:
            each *= len(i) / count
            i = rng.choice(i, count, replace=False)
        y = b.lines()[0] @ r + m[:3, 3]
        kept["i"], kept["each"], kept["y"] = i, each, np.flatnonzero(((y > lo) & (y < hi)).all(1))[::2]
    i = kept["i"]
    if len(i) > 5:
        p = b.p[i] @ r + m[:3, 3]
        d, n, q = a.closest(p, reach)
        ok = (d < reach) & (np.einsum("ij,ij->i", b.n[i] @ r, n) < -0.7)
        if ok.sum() > 5:
            w = (1 - (d[ok] / reach) ** 2) ** 2
            out.append((p[ok], n[ok], np.einsum("ij,ij->i", q[ok] - p[ok], n[ok]), w * b.w[i][ok] * kept["each"], True))
    x, face, along, beyond, tree, _ = a.lines()
    y, k, u, o, own, _ = b.lines()
    if out and tree is not None and own is not None:
        i = kept["y"]
        if len(i) > 5:
            y = y[i] @ r + m[:3, 3]
            d, j = tree.query(y, distance_upper_bound=reach)
            hit = np.isfinite(d)
            y, i, j, d = y[hit], i[hit], j[hit], d[hit]
            ok = (np.einsum("ij,ij->i", face[j], k[i] @ r) < -0.85) & (np.einsum("ij,ij->i", along[j], u[i] @ r) < -0.7) & (np.einsum("ij,ij->i", beyond[j], o[i] @ r) > 0.96)
            if ok.sum() > 10:
                y, j = y[ok], j[ok]
                # The surface beyond the cut goes on across the joint, also where it slopes and the parts are not quite closed.
                side = beyond[j] + o[i[ok]] @ r
                side /= np.linalg.norm(side, axis=1)[:, None]
                w = (1 - (d[ok] / reach) ** 2) ** 2
                out.append((y, side, np.einsum("ij,ij->i", x[j] - y, side), w * 0.7 * out[0][3].sum() / max(w.sum(), 1e-9), False))
    return out


def relax(shapes: dict, at: dict, unit: dict, steps: int = 10, count: int = 600, start: float = 1.2, clearance: bool = False, tell: dict | None = None) -> dict:
    """shapes: {part: Shape alone}, at: {part: motion}, unit: {part: parts with the same number stay together}. Returns new motions.

    clearance: parts made to fit loosely are not closed completely, or a figure of many parts comes out too small. How far
    apart the faces stay is solved for together with the places: only one distance lets the sloping surfaces go on."""
    at = {i: m.copy() for i, m in at.items()}
    keys = sorted({unit[i] for i in at})
    if len(keys) < 2:
        return at
    of = {k: n for n, k in enumerate(keys)}
    size = np.zeros(len(keys))
    for i in at:
        size[of[unit[i]]] += shapes[i].area
    still = int(size.argmax())
    rng = np.random.default_rng(7)
    rows = sorted(at)
    boxes = {i: _box(shapes[i], at[i]) for i in rows}
    pairs = [(i, j) for n, i in enumerate(rows) for j in rows[n + 1:] if unit[i] != unit[j] and
             (boxes[i][0] < boxes[j][1] + 2).all() and (boxes[j][0] < boxes[i][1] + 2).all()]
    kept: dict = {}
    gap = 0.0
    for s in range(steps):
        reach = max(start * 0.8 ** s, 0.4)
        n = 6 * len(keys)
        a, b = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
        rest = total = 0.0
        centre = np.zeros((len(keys), 3))
        for i in rows:
            centre[of[unit[i]]] += shapes[i].area * sum(_box(shapes[i], at[i])) / 2
        centre /= size[:, None]
        for i, j in pairs:
            for x, y in ((i, j), (j, i)):               # x holds still for the query, points of y are pulled
                rel = np.linalg.inv(at[x]) @ at[y]
                u, v = of[unit[x]], of[unit[y]]
                mine = kept.setdefault((x, y), {})
                if "i" in mine and len(mine["i"]) < 6:
                    continue
                for p, d, off, w, touch in _pull(shapes[x], shapes[y], rel, reach, count, rng, mine):
                    p, d = p @ at[x][:3, :3].T + at[x][:3, 3], d @ at[x][:3, :3].T
                    jy = np.concatenate([np.cross(p - centre[v], d), d], 1)
                    jx = -np.concatenate([np.cross(p - centre[u], d), d], 1)
                    wy, wx = (jy * w[:, None]).T, (jx * w[:, None]).T
                    q, r = slice(6 * v, 6 * v + 6), slice(6 * u, 6 * u + 6)
                    a[q, q] += wy @ jy
                    a[r, r] += wx @ jx
                    a[q, r] += wy @ jx
                    a[r, q] += wx @ jy
                    b[q] += wy @ off
                    b[r] += wx @ off
                    rest += w @ off ** 2
                    total += w.sum()
                    if touch:                           # moved by `off` they would close, by off + gap they keep their distance
                        a[q, n] -= wy.sum(1)
                        a[n, q] -= wy.sum(1)
                        a[r, n] -= wx.sum(1)
                        a[n, r] -= wx.sum(1)
                        a[n, n] += w.sum()
                        b[n] -= w @ off
        free = np.setdiff1d(np.arange(n + (1 if clearance else 0)), np.arange(6 * still, 6 * still + 6))
        m = a[np.ix_(free, free)]
        # What nothing holds stays where it is. Turns are weighed by the size of the part.
        for k in range(len(free) - (1 if clearance else 0)):
            m[k, k] = m[k, k] * 1.0001 + (1e-3 * size[free[k] // 6] * (400 if free[k] % 6 < 3 else 1)) * 0.02
        step = np.zeros(n + 1)
        if clearance:                                   # where only straight walls meet, nothing tells the distance: it stays 0
            m[-1, -1] += 2e-3 * total + 1e-9
        step[free] = np.linalg.solve(m, b[free])
        if clearance and not 0 <= step[n] <= LOOSE:
            step[free[:-1]] = np.linalg.solve(m[:-1, :-1], b[free[:-1]] - m[:-1, -1] * (LOOSE if step[n] > 0 else 0.0))
            step[n] = LOOSE if step[n] > 0 else 0.0
        gap, left = step[n], max(rest - step @ b, 0.0)
        if tell is not None:
            tell.update(gap=gap, left=(left / max(total, 1e-9)) ** 0.5, hold=1 / np.linalg.inv(m)[-1, -1] / max(total, 1e-9), steps=s)
        step = step[:n].reshape(-1, 6)
        for i in rows:
            k = of[unit[i]]
            t = np.eye(4)
            t[:3, :3] = Rotation.from_rotvec(np.clip(step[k, :3], -0.05, 0.05)).as_matrix()
            t[:3, 3] = centre[k] - t[:3, :3] @ centre[k] + np.clip(step[k, 3:], -1, 1)
            at[i] = t @ at[i]
        if np.abs(step).max() < 2e-4 and reach <= 0.4:
            break
    return at
