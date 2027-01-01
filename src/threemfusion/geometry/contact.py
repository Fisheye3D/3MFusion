"""Fast search for the places where a part fits: surface point on surface point.

A part that sits in its place touches the others, so some point of it lies on a point of
theirs with the opposite normal. Such a pair leaves only the turn around the normal open.
All pairs whose surfaces curve alike are tried, and each pose is judged by a few points
looked up in a grid that knows the distance and direction of the nearest surface."""
from __future__ import annotations

import numba
import numpy as np
from scipy.spatial import cKDTree

from . import gpu, native

UNIT = 16                       # steps per cell in the stored distances
FAR, OUT = 127, 126          # not known yet, outside and not near
BLOCK = 16
DENSE = 2.5                     # points for every square cell of surface
WORKERS = 10
REACH = 2                       # cells beside the surface that know their distance
_fast = numba.njit(nogil=True, fastmath=True, cache=True)


class Field:
    """Signed distance and normal of the nearest surface, for the cells close to it. The cells are kept in
    blocks, and only blocks that hold some surface exist, so small parts can have a fine grid on a large model."""

    def __init__(self, fixed, h: float):
        self.h = h
        self.lo = fixed.lo - 5 * h
        size = fixed.hi + 5 * h - self.lo
        self.h = h = max(h, float((size / BLOCK).prod() / 2e7) ** (1 / 3), float(size.max()) / 500000)
        self.index = np.full(np.ceil(size / (h * BLOCK)).astype(int) + 1, -1, np.int32)
        v = np.concatenate([q.v @ m[:3, :3].T + m[:3, 3] for q, m in zip(fixed.pieces, fixed.motions)])
        f = np.concatenate([q.f + n for q, n in zip(fixed.pieces, np.cumsum([0] + [len(q.v) for q in fixed.pieces]))])
        v, f = (v - self.lo) / h, f.astype(np.int64)        # in cells
        spot = np.zeros((int(fixed.area / h ** 2 * DENSE * 1.02) + 10, 3), np.float32)
        normal = np.zeros_like(spot)
        count = min(_spots(v, f, DENSE, spot, normal), len(spot))
        spot, normal = spot[:count], normal[:count]
        shape = (_blocks(spot, self.index), BLOCK, BLOCK, BLOCK)
        self.d, self.n, best = np.full(shape, FAR, np.int8), np.zeros((*shape, 3), np.int8), np.full(shape, 1e9, np.float32)
        _shared(lambda k: _fill(spot, normal, self.index, self.d, self.n, best, k, WORKERS), WORKERS, WORKERS)
        _spread(self.d)
        self.wide = float((size.prod() / 2.5e5) ** (1 / 3))
        g = np.stack(np.meshgrid(*(np.arange(self.wide / 2, s + self.wide, self.wide) for s in size), indexing="ij"), -1)
        self.deep = fixed.inside(g.reshape(-1, 3) + self.lo, 1).reshape(g.shape[:3])
        self.args = self.index, self.d, self.n, self.deep, self.lo.astype(np.float64), np.array([h, self.wide])
        self._grid = None

    def grid(self) -> "gpu.Grid | None":
        """The same field on the graphics card, if there is one."""
        if self._grid is None and gpu.card():
            with gpu.card().lock:
                self._grid = self._grid or gpu.Grid(self)
        return self._grid if gpu.card() else None


@_fast
def _spots(v, f, dense, out, normal):
    """Evenly spread points on the triangles, `dense` for every square unit. Returns their number."""
    count, carry = 0, 0.5
    for t in range(len(f)):
        p, q, r = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        a0, a1, a2 = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        b0, b1, b2 = r[0] - p[0], r[1] - p[1], r[2] - p[2]
        n0, n1, n2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        size = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        carry += 0.5 * size * dense
        while carry >= 1:
            carry -= 1
            if count < len(out):
                x, y = (count * 0.7548776662466927) % 1, (count * 0.5698402909980532) % 1
                if x + y > 1:
                    x, y = 1 - x, 1 - y
                out[count, 0], out[count, 1], out[count, 2] = p[0] + x * a0 + y * b0, p[1] + x * a1 + y * b1, p[2] + x * a2 + y * b2
                normal[count, 0], normal[count, 1], normal[count, 2] = n0 / size, n1 / size, n2 / size
            count += 1
    return count


@_fast
def _blocks(s, index):
    count = 0
    for i in range(len(s)):
        u0, u1, u2 = int(s[i, 0]), int(s[i, 1]), int(s[i, 2])
        for e in range((u0 - REACH) // BLOCK, (u0 + REACH) // BLOCK + 1):
            for g in range((u1 - REACH) // BLOCK, (u1 + REACH) // BLOCK + 1):
                for k in range((u2 - REACH) // BLOCK, (u2 + REACH) // BLOCK + 1):
                    if index[e, g, k] < 0:
                        index[e, g, k] = count
                        count += 1
    return count


@_fast
def _fill(s, normal, index, d, n, best, me, all_):
    """The distance in every cell up to REACH away from the points, for the blocks that are this worker's."""
    for i in range(len(s)):
        u0, u1, u2 = int(s[i, 0]), int(s[i, 1]), int(s[i, 2])
        for p in range((u0 - REACH) // BLOCK, (u0 + REACH) // BLOCK + 1):
            for q in range((u1 - REACH) // BLOCK, (u1 + REACH) // BLOCK + 1):
                for r in range((u2 - REACH) // BLOCK, (u2 + REACH) // BLOCK + 1):
                    o = index[p, q, r]
                    if o % all_ != me:
                        continue
                    for e in range(max(u0 - REACH, p * BLOCK), min(u0 + REACH, p * BLOCK + BLOCK - 1) + 1):
                        for g in range(max(u1 - REACH, q * BLOCK), min(u1 + REACH, q * BLOCK + BLOCK - 1) + 1):
                            for k in range(max(u2 - REACH, r * BLOCK), min(u2 + REACH, r * BLOCK + BLOCK - 1) + 1):
                                w0, w1, w2 = e + 0.5 - s[i, 0], g + 0.5 - s[i, 1], k + 0.5 - s[i, 2]
                                far = w0 * w0 + w1 * w1 + w2 * w2
                                e1, g1, k1 = e - p * BLOCK, g - q * BLOCK, k - r * BLOCK
                                if far < best[o, e1, g1, k1]:
                                    best[o, e1, g1, k1] = far
                                    side = w0 * normal[i, 0] + w1 * normal[i, 1] + w2 * normal[i, 2]
                                    # beside a sharp edge the plane is nearer than the surface
                                    away = np.sqrt(far) if far > side * side + 0.8 else abs(side)
                                    d[o, e1, g1, k1] = int(np.round(min(away * UNIT, 99.0))) * (1 if side >= 0 else -1)
                                    for m in range(3):
                                        n[o, e1, g1, k1, m] = int(np.round(normal[i, m] * 100))


@_fast
def _spread(d):
    """Cells away from the surface learn from their neighbours in the block whether they lie inside."""
    m = d.shape[1]
    for b in range(len(d)):
        for turn in range(3):
            for i in range(m):
                for j in range(m):
                    for k in range(m):
                        for x, y, z in ((i, j, k), (m - 1 - i, m - 1 - j, m - 1 - k)):
                            if d[b, x, y, z] != FAR:
                                continue
                            for u, v, w in ((x - 1, y, z), (x, y - 1, z), (x, y, z - 1), (x + 1, y, z), (x, y + 1, z), (x, y, z + 1)):
                                if 0 <= u < m and 0 <= v < m and 0 <= w < m and d[b, u, v, w] != FAR:
                                    d[b, x, y, z] = -100 if d[b, u, v, w] < 0 else OUT
                                    break


@_fast
def _look(index, d, n, deep, lo, h, x, y, z):
    """(distance, normal) at a point. The distance is corrected for the way from the middle of the cell."""
    a, b, c = (x - lo[0]) / h[0], (y - lo[1]) / h[0], (z - lo[2]) / h[0]
    if a < 0 or b < 0 or c < 0:
        return 1e9, 0.0, 0.0, 0.0
    i, j, k = int(a), int(b), int(c)
    p, q, r = i // BLOCK, j // BLOCK, k // BLOCK
    if p >= index.shape[0] or q >= index.shape[1] or r >= index.shape[2]:
        return 1e9, 0.0, 0.0, 0.0
    o = index[p, q, r]
    if o < 0:
        p, q, r = int((x - lo[0]) / h[1]), int((y - lo[1]) / h[1]), int((z - lo[2]) / h[1])
        if p < deep.shape[0] and q < deep.shape[1] and r < deep.shape[2] and deep[p, q, r]:
            return -1e9, 0.0, 0.0, 0.0
        return 1e9, 0.0, 0.0, 0.0
    e, f, g = i % BLOCK, j % BLOCK, k % BLOCK
    v = d[o, e, f, g]
    if v >= OUT:
        return 1e9, 0.0, 0.0, 0.0
    if v == -100:
        return -1e9, 0.0, 0.0, 0.0
    u0, u1, u2 = n[o, e, f, g, 0] * 0.01, n[o, e, f, g, 1] * 0.01, n[o, e, f, g, 2] * 0.01
    return (v / UNIT + (a - i - 0.5) * u0 + (b - j - 0.5) * u1 + (c - k - 0.5) * u2) * h[0], u0, u1, u2


@_fast
def _judge(index, d, n, deep, lo, h, r, t, p, q, tol, steps):
    """Contact less three halves of what lies inside, over the points. Gives up early on hopeless poses."""
    s, k = 0.0, 0
    for i in range(len(p)):
        x = r[0, 0] * p[i, 0] + r[0, 1] * p[i, 1] + r[0, 2] * p[i, 2] + t[0]
        y = r[1, 0] * p[i, 0] + r[1, 1] * p[i, 1] + r[1, 2] * p[i, 2] + t[1]
        z = r[2, 0] * p[i, 0] + r[2, 1] * p[i, 1] + r[2, 2] * p[i, 2] + t[2]
        g, u0, u1, u2 = _look(index, d, n, deep, lo, h, x, y, z)
        if g < -tol:
            s -= 1.5
        elif g < tol:
            c = 0.0
            for m, u in ((0, u0), (1, u1), (2, u2)):
                c += u * (r[m, 0] * q[i, 0] + r[m, 1] * q[i, 1] + r[m, 2] * q[i, 2])
            if c < -0.7:
                s += 1 - 0.5 * abs(g) / tol
        if k < len(steps) and i + 1 == steps[k, 0]:
            if s < steps[k, 1]:
                return -1e9
            k += 1
    return s / len(p)


@_fast
def _rings(index, d, n, deep, lo, h, x, f, radii, turns, out):
    """What lies around points in their tangent plane: signed distances in cells on some circles, twice around."""
    for i in range(len(x)):
        for k in range(len(radii)):
            for a in range(turns):
                c, s = radii[k] * np.cos(2 * np.pi * a / turns), radii[k] * np.sin(2 * np.pi * a / turns)
                g, _, _, _ = _look(index, d, n, deep, lo, h, x[i, 0] + c * f[i, 0, 1] + s * f[i, 0, 2],
                                   x[i, 1] + c * f[i, 1, 1] + s * f[i, 1, 2], x[i, 2] + c * f[i, 2, 1] + s * f[i, 2, 2])
                out[i, k, a] = out[i, k, a + turns] = min(max(g / h[0], -REACH), REACH)


@_fast
def _agree(a, b, turn, turns):
    """How well two surroundings fill each other: contact counts, overlap costs, empty space does neither."""
    t = np.float32(0.0)
    for k in range(a.shape[0]):
        u, v = a[k], b[k]
        for i in range(turns):
            g = u[i + turn] + v[i]
            t += np.float32(1.0) * ((abs(g) < 0.8) & (abs(v[i]) < 1.9)) + np.float32(0.35) * ((abs(g) < 0.8) & (abs(v[i]) >= 1.9)) \
                - np.float32(1.2) * (g < -1.0)
    return t


@_fast
def _pairs(index, d, n, deep, lo, h, fp, ff, fr, x, frame, ring, p, q, turns, need, tol, steps, keep):
    """The best turn at every surface point whose surroundings fill those of the point x, best `keep` of them."""
    score = np.full(keep, -1e8)
    rs, ts = np.zeros((keep, 3, 3)), np.zeros((keep, 3))
    r, t, b = np.zeros((3, 3)), np.zeros(3), np.zeros((3, 3))
    worst = 0
    wheel = [(np.cos(2 * np.pi * k / turns), np.sin(2 * np.pi * k / turns)) for k in range(turns)]
    for i in range(len(fp)):
        one = two = np.float32(need)
        k1 = k2 = -1
        for k in range(turns):
            g = _agree(fr[i], ring, k, turns)
            if g > one:
                one, two, k1, k2 = g, one, k, k1
            elif g > two:
                two, k2 = g, k
        best = -1e8
        for k in (k1, k2):
            if k < 0:
                continue
            ca, sa = wheel[k]
            for m in range(3):
                b[m, 0] = ff[i, m, 0]
                b[m, 1] = ca * ff[i, m, 1] + sa * ff[i, m, 2]
                b[m, 2] = -sa * ff[i, m, 1] + ca * ff[i, m, 2]
            for m in range(3):
                for o in range(3):
                    r[m, o] = b[m, 0] * frame[o, 0] + b[m, 1] * frame[o, 1] + b[m, 2] * frame[o, 2]
                t[m] = fp[i, m] - r[m, 0] * x[0] - r[m, 1] * x[1] - r[m, 2] * x[2]
            s = _judge(index, d, n, deep, lo, h, r, t, p, q, tol, steps)
            if s > score[worst] and s > best:
                best = s
                score[worst], rs[worst], ts[worst] = s, r, t
                worst = int(np.argmin(score))
    return score, rs, ts


@_fast
def _along(index, d, n, deep, lo, h, fx, ff, inner, x, frame, corner, p, q, tol, steps, keep):
    """Lay the border at point x on every border point. Both know their face and their direction, so no turn is open."""
    score = np.full(keep, -1e8)
    rs, ts = np.zeros((keep, 3, 3)), np.zeros((keep, 3))
    r, t = np.zeros((3, 3)), np.zeros(3)
    worst = 0
    for i in range(len(fx)):
        if inner[i] + corner > 385:             # together they would fill more than there is room for
            continue
        for m in range(3):
            for o in range(3):
                r[m, o] = ff[i, m, 0] * frame[o, 0] + ff[i, m, 1] * frame[o, 1] + ff[i, m, 2] * frame[o, 2]
            t[m] = fx[i, m] - r[m, 0] * x[0] - r[m, 1] * x[1] - r[m, 2] * x[2]
        s = _judge(index, d, n, deep, lo, h, r, t, p, q, tol, steps)
        if s > score[worst]:
            score[worst], rs[worst], ts[worst] = s, r, t
            worst = int(np.argmin(score))
    return score, rs, ts


@_fast
def _judge_all(index, d, n, deep, lo, h, rs, ts, p, q, tol, out):
    """Like _judge. Contact counts less when it leaves the part free to slide away, as one flat face does."""
    a = np.zeros((3, 3))
    for k in range(len(rs)):
        r, t = rs[k], ts[k]
        a[:] = 0
        s = bad = 0.0
        for i in range(len(p)):
            x = r[0, 0] * p[i, 0] + r[0, 1] * p[i, 1] + r[0, 2] * p[i, 2] + t[0]
            y = r[1, 0] * p[i, 0] + r[1, 1] * p[i, 1] + r[1, 2] * p[i, 2] + t[1]
            z = r[2, 0] * p[i, 0] + r[2, 1] * p[i, 1] + r[2, 2] * p[i, 2] + t[2]
            g, u0, u1, u2 = _look(index, d, n, deep, lo, h, x, y, z)
            if g < -tol:
                bad += 1.5
            elif g < tol:
                c = 0.0
                for m, u in ((0, u0), (1, u1), (2, u2)):
                    c += u * (r[m, 0] * q[i, 0] + r[m, 1] * q[i, 1] + r[m, 2] * q[i, 2])
                if c < -0.7:
                    w = 1 - 0.5 * abs(g) / tol
                    s += w
                    for m, u in ((0, u0), (1, u1), (2, u2)):
                        for o, v in ((0, u0), (1, u1), (2, u2)):
                            a[m, o] += w * u * v
        if s <= bad:
            out[k] = 0
            continue
        # the smallest eigenvalue of the spread of normals, in closed form
        b = a / s
        mean = (b[0, 0] + b[1, 1] + b[2, 2]) / 3
        off = b[0, 1] ** 2 + b[0, 2] ** 2 + b[1, 2] ** 2
        e = np.sqrt(max(((b[0, 0] - mean) ** 2 + (b[1, 1] - mean) ** 2 + (b[2, 2] - mean) ** 2 + 2 * off) / 6, 1e-18))
        c0, c1, c2 = b[0, 0] - mean, b[1, 1] - mean, b[2, 2] - mean
        det = c0 * (c1 * c2 - b[1, 2] ** 2) - b[0, 1] * (b[0, 1] * c2 - b[1, 2] * b[0, 2]) + b[0, 2] * (b[0, 1] * b[1, 2] - c1 * b[0, 2])
        turn = np.arccos(min(max(det / (2 * e ** 3), -1.0), 1.0)) / 3
        least = mean + 2 * e * np.cos(turn + 2 * np.pi / 3)
        out[k] = (s * (0.5 + 0.5 * min(max(least, 0.0) / 0.03, 1.0)) - bad) / len(p)


@_fast
def _slide(index, d, n, deep, lo, h, rs, ts, p, q, reach, steps):
    """Point-to-plane steps of many poses towards the surface, in place."""
    a, b, j = np.zeros((6, 6)), np.zeros(6), np.zeros(6)
    y = np.zeros((len(p), 3))
    for k in range(len(rs)):
        r, t = rs[k], ts[k]
        for s in range(steps):
            far = max(reach * 0.82 ** s, h[0])
            a[:], b[:] = 0, 0
            c0 = c1 = c2 = 0.0
            for i in range(len(p)):
                for m in range(3):
                    y[i, m] = r[m, 0] * p[i, 0] + r[m, 1] * p[i, 1] + r[m, 2] * p[i, 2] + t[m]
                c0 += y[i, 0]
                c1 += y[i, 1]
                c2 += y[i, 2]
            c0, c1, c2 = c0 / len(p), c1 / len(p), c2 / len(p)
            hits = 0
            for i in range(len(p)):
                g, u0, u1, u2 = _look(index, d, n, deep, lo, h, y[i, 0], y[i, 1], y[i, 2])
                if abs(g) >= far:
                    continue
                c = 0.0
                for m, u in ((0, u0), (1, u1), (2, u2)):
                    c += u * (r[m, 0] * q[i, 0] + r[m, 1] * q[i, 1] + r[m, 2] * q[i, 2])
                if c > -0.6:
                    continue
                hits += 1
                w = (1 - (g / far) ** 2) ** 2
                e0, e1, e2 = y[i, 0] - c0, y[i, 1] - c1, y[i, 2] - c2
                j[0], j[1], j[2] = e1 * u2 - e2 * u1, e2 * u0 - e0 * u2, e0 * u1 - e1 * u0
                j[3], j[4], j[5] = u0, u1, u2
                for m in range(6):
                    b[m] -= w * j[m] * g
                    for o in range(m + 1):
                        a[m, o] += w * j[m] * j[o]
            if hits < 10:
                break
            size = 0.0
            for m in range(6):
                size += a[m, m]
            for m in range(6):
                a[m, m] += 1e-4 * size / 6 + 1e-12
            for m in range(6):                  # Cholesky
                for o in range(m + 1):
                    v = a[m, o]
                    for e in range(o):
                        v -= a[m, e] * a[o, e]
                    a[m, o] = np.sqrt(max(v, 1e-18)) if m == o else v / a[o, o]
            for m in range(6):
                for e in range(m):
                    b[m] -= a[m, e] * b[e]
                b[m] /= a[m, m]
            for m in range(5, -1, -1):
                for e in range(m + 1, 6):
                    b[m] -= a[e, m] * b[e]
                b[m] /= a[m, m]
            v0, v1, v2 = b[0], b[1], b[2]
            w = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
            if w > 0.2:
                v0, v1, v2, w = v0 * 0.2 / w, v1 * 0.2 / w, v2 * 0.2 / w, 0.2
            if w > 1e-12:
                v0, v1, v2 = v0 / w, v1 / w, v2 / w
            sn, cs = np.sin(w), np.cos(w)
            for m in range(4):                  # turn about the middle, columns of r and then t
                if m < 3:
                    e0, e1, e2 = r[0, m], r[1, m], r[2, m]
                else:
                    e0, e1, e2 = t[0] - c0, t[1] - c1, t[2] - c2
                dot = (v0 * e0 + v1 * e1 + v2 * e2) * (1 - cs)
                f0 = e0 * cs + (v1 * e2 - v2 * e1) * sn + v0 * dot
                f1 = e1 * cs + (v2 * e0 - v0 * e2) * sn + v1 * dot
                f2 = e2 * cs + (v0 * e1 - v1 * e0) * sn + v2 * dot
                if m < 3:
                    r[0, m], r[1, m], r[2, m] = f0, f1, f2
                else:
                    t[0], t[1], t[2] = f0 + c0 + b[3], f1 + c1 + b[4], f2 + c2 + b[5]


def _frames(n):
    a = np.where(np.abs(n[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(n, a)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return np.stack([n, u, np.cross(n, u)], 2)


class Rim:
    """Points along the sharp borders of a part. Each is there once for every smooth face beside it:
    x, the face normal, the direction into the face, and the angle of the material (degrees)."""

    def __init__(self, v, f, nearest, limit: int = 12000):
        """nearest(points, reach): the distance and the normal of the surface, as far as that is within reach."""
        spacing = float(np.clip(np.linalg.norm(np.ptp(v, axis=0)) / 40, 0.25, 1.0))
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        a = np.linalg.norm(n, axis=1)
        n = n / np.maximum(a, 1e-12)[:, None]
        e, own = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), np.repeat(np.arange(len(f)), 3)
        key = e.min(1).astype(np.int64) * len(v) + e.max(1)
        o = np.argsort(key, kind="stable")
        s = np.flatnonzero(key[o][1:] == key[o][:-1])
        i, j = o[s], o[s + 1]
        ok = (np.einsum("ij,ij->i", n[own[i]], n[own[j]]) < np.cos(np.radians(35))) & (a[own[i]] > 1e-9) & (a[own[j]] > 1e-9)
        i, j = i[ok], j[ok]
        p, along = v[e[i, 0]], v[e[i, 1]] - v[e[i, 0]]
        long = np.linalg.norm(along, axis=1)
        rng = np.random.default_rng(0)
        r = np.repeat(np.arange(len(i)), np.floor(long / spacing + rng.random(len(i))).astype(int))
        if len(r) > limit:
            r = rng.choice(r, limit, replace=False)
        x = p[r] + rng.random(len(r))[:, None] * along[r]
        t = (along / np.maximum(long, 1e-12)[:, None])[r]
        n1, n2 = n[own[i[r]]], n[own[j[r]]]
        u1, u2 = np.cross(n1, t), np.cross(n2, -t)
        bend = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n1, n2), -1, 1)))
        inner = np.where(np.einsum("ij,ij->i", n1, u2) < 0, 180 - bend, 180 + bend)
        self.x, self.n = np.concatenate([x, x]), np.concatenate([n1, n2])
        self.u, self.inner = np.concatenate([u1, u2]), np.concatenate([inner, inner])
        if len(self.x):                         # a mating face goes on smoothly a little further in
            d1, m1 = nearest(self.x + 1.2 * spacing * self.u, 0.5 * spacing)
            d2, m2 = nearest(self.x + 2.4 * spacing * self.u, spacing)
            ok = (d1 < 0.5 * spacing) & (d2 < spacing) & (np.einsum("ij,ij->i", m1, self.n) > 0.8) & (np.einsum("ij,ij->i", m1, m2) > 0.8)
            self.x, self.n, self.u, self.inner = self.x[ok], m1[ok], self.u[ok], self.inner[ok]
            self.u = self.u - self.n * np.einsum("ij,ij->i", self.u, self.n)[:, None]
            self.u /= np.maximum(np.linalg.norm(self.u, axis=1), 1e-9)[:, None]


def _triads(n, u):
    return np.stack([n, u, np.cross(n, u)], 2)


def _shared(work, count, workers):
    return native.shared(work, range(count))


def cell(moving) -> float:
    """The cell size a part needs."""
    return max(moving.radius / (14 if moving.radius < 8 else 22), 0.2)


def places(fixed, moving, field: Field | None = None, **more):
    """`search` on the graphics card, or on the processor when there is none or something goes wrong on it."""
    field = field or fixed.field(cell(moving))
    try:
        return search(fixed, moving, field, field.grid(), **more)
    except Exception:
        if not gpu.card():
            raise
        gpu.give_up()
        return search(fixed, moving, field, None, **more)


def search(fixed, moving, field: Field, grid, keep: int = 60, refs: int = 0, turns: int = 24, limit: int = 60000,
           allowed=None, more=(), cancelled=lambda: False, workers: int = 10):
    """The best poses of `moving` on `fixed` after sliding them into contact: (scores, matrices), best first.
    allowed: tells for points of `fixed` which may be touched (all, when None). more: poses to try as well."""
    rng = np.random.default_rng(1)
    r = moving.radius
    h = field.h
    refs = refs or int(np.clip(2.5 * r, 24, 80))
    _, i = np.unique(np.floor(fixed.p / max(r / 14 if r > 15 else r / 8, 0.35)).astype(int), axis=0, return_index=True)
    if allowed is not None:
        i = i[allowed(fixed.p[i])]
    if len(i) > limit:
        i = rng.choice(i, limit, replace=False)
    none = np.zeros(0), np.zeros((0, 4, 4))
    if not len(i):
        return none
    fp, fn = fixed.p[i], fixed.n[i]
    ff = _frames(-fn)
    w = moving.w / moving.w.sum()
    c = rng.choice(len(moving.p), 400, p=w)     # spread over the whole part
    ref, far = [c[0]], np.linalg.norm(moving.p[c] - moving.p[c[0]], axis=1)
    while len(ref) < refs:
        j = int(np.argmax(far * rng.uniform(0.3, 1, len(far))))
        ref.append(c[j])
        far = np.minimum(far, np.linalg.norm(moving.p[c] - moving.p[c[j]], axis=1))
    x, frame = moving.p[ref], _frames(moving.n[ref])
    radii = np.array([0.2, 0.4, 0.65]) * r
    own = Field(moving, h)
    ring = np.zeros((len(x), len(radii), 2 * turns), np.float32)
    _rings(*own.args, x, frame, radii, turns, ring)
    if grid:
        on_card = grid.spots(fp, ff, radii)
    else:
        fr = np.zeros((len(fp), len(radii), 2 * turns), np.float32)
        cut = np.array_split(np.arange(len(fp)), workers)
        _shared(lambda a: len(cut[a]) and _rings(*field.args, fp[cut[a]], ff[cut[a]], radii, turns, fr[cut[a][0]:cut[a][-1] + 1]), workers, workers)
    s = rng.choice(len(moving.p), 600, p=w)
    q, qn = moving.p[s], moving.n[s]
    tol, steps = 1.3 * h, np.array([[4, 0.7], [8, 2.0], [16, 4.5], [32, 9.0]])

    def near_by(k):
        near = np.argsort(np.linalg.norm(q - x[k], axis=1))[:(300, 120)[k % 2]]     # a small mating face needs a close look
        return rng_of[k].choice(near, 64, replace=False)

    def one(k):
        if cancelled():
            return None
        z = near_by(k)
        return _pairs(*field.args, fp, ff, fr, x[k], frame[k], ring[k], q[z], qn[z], turns, 0.3 * turns * len(radii), tol, steps, 200)
    rng_of = [np.random.default_rng(10 + k) for k in range(refs)]
    first = _by_rims(fixed, moving, field, grid, allowed, q, qn, tol, steps, workers)

    def round_of(k):
        ks = range(k * workers, min((k + 1) * workers, refs))
        if not grid:
            return [g for g in _shared(lambda j: one(ks[j]), len(ks), workers) if g is not None]
        z = np.array([near_by(j) for j in ks])
        return [grid.lay(gpu.PAIRS, fp, ff, *on_card, x[ks], frame[ks], ring[ks][:, :, :turns], 0, q[z], qn[z], tol, 0.3 * turns * len(radii), 200)]
    if len(more):
        m = np.array(more, float)
        first.append((np.zeros(len(m)), m[:, :3, :3], m[:, :3, 3]))
    found = []
    # Every round is run. Stopping when two of them agreed missed the hip of a turtle's leg: both had agreed on a worse place.
    for k in range(-1, int(np.ceil(refs / workers))):
        got = first if k < 0 else round_of(k)
        if cancelled():
            return none
        if not got:
            continue
        s, rs, ts = (np.concatenate([g[j] for g in got]) for j in range(3))
        s, m = settle(moving, field, rs[s > -1], ts[s > -1], 0.12 * r + 2 * h, keep, workers, grid)
        if not len(s):
            continue
        found.append(m)
    if not found:
        return none
    m = np.concatenate(found)
    return settle(moving, field, m[:, :3, :3], m[:, :3, 3], h, keep, workers, grid)


class Scene:
    """Several groups of parts side by side, so that one search finds the places on all of them."""

    def __init__(self, shapes: dict):
        self.shapes = shapes
        self.keys = sorted(shapes, key=lambda k: -shapes[k].area)
        self.pieces, self.motions, points, normals, self.area, self._fields = [], [], [], [], 0.0, {}
        gap = 2.2 * max(s.radius for s in shapes.values())
        x, self.start, self.shift = 0.0, [], []
        for k in self.keys:
            s = shapes[k]
            move = np.array([x + gap / 2, 0, 0]) - [s.lo[0], s.centre[1], s.centre[2]]
            self.start.append(x)
            self.shift.append(move)
            x += s.hi[0] - s.lo[0] + gap
            m = np.eye(4)
            m[:3, 3] = move
            self.pieces += s.pieces
            self.motions += [m @ q for q in s.motions]
            points.append(s.p + move)
            normals.append(s.n)
            self.area += s.area
        self.p, self.n = np.concatenate(points), np.concatenate(normals)
        self.lo = np.min([s.lo + m for s, m in zip(shapes.values(), [self.shift[self.keys.index(k)] for k in shapes])], 0)
        self.hi = np.max([s.hi + m for s, m in zip(shapes.values(), [self.shift[self.keys.index(k)] for k in shapes])], 0)

    def field(self, h: float) -> Field:
        k = round(2 * np.log2(h))
        if k not in self._fields:
            self._fields[k] = Field(self, 2 ** (k / 2))
        return self._fields[k]

    def inside(self, p, votes: int = 1):
        out, g = np.zeros(len(p), bool), self.of(p)
        for i, k in enumerate(self.keys):
            out[g == i] = self.shapes[k].inside(p[g == i] - self.shift[i], votes)
        return out

    def flats(self) -> list:
        return sorted(((a, n, c + self.shift[i]) for i, k in enumerate(self.keys) for a, n, c in self.shapes[k].flats()), key=lambda x: -x[0])

    def of(self, p):
        """Which group, as a place in keys, points belong to."""
        return np.searchsorted(self.start, p[:, 0], side="right") - 1

    def places(self, moving, skip, keep: int = 250, more=(), cancelled=lambda: False) -> list:
        """[(group, score, motion onto that group)] for all groups but those to skip, best first."""
        bad = [i for i, k in enumerate(self.keys) if k in skip]
        s, m = places(self, moving, keep=keep, limit=120000, more=more, allowed=lambda p: ~np.isin(self.of(p), bad), cancelled=cancelled)
        out = []
        for c, a, g in zip(s, m, self.of(m[:, :3, :3] @ moving.centre + m[:, :3, 3]) if len(m) else ()):
            if g not in bad:
                a = a.copy()
                a[:3, 3] -= self.shift[g]
                out.append((self.keys[g], float(c), a))
        return out


def _by_rims(fixed, moving, field, grid, allowed, q, qn, tol, steps, workers, refs: int = 40) -> list:
    if len(moving.pieces) != 1 or not len(moving.pieces[0].rim.x):
        return []
    a, m = moving.pieces[0].rim, moving.motions[0]
    turn = m[:3, :3].T
    x, n, u = a.x @ turn + m[:3, 3], a.n @ turn, a.u @ turn
    b = [(p.rim, k) for p, k in zip(fixed.pieces, fixed.motions)]
    fx, fn, fu = (np.concatenate([w(c, k) for c, k in b]) for w in (
        lambda c, k: c.x @ k[:3, :3].T + k[:3, 3], lambda c, k: c.n @ k[:3, :3].T, lambda c, k: c.u @ k[:3, :3].T))
    inner = np.concatenate([c.inner for c, _ in b])
    if not len(fx):
        return []
    d, i = cKDTree(fixed.p).query(fx + 0.5 * fu, 4, distance_upper_bound=1.5, workers=-1)       # still free there?
    ok = (np.isfinite(d) & (np.einsum("ikj,ij->ik", fixed.n[np.where(np.isfinite(d), i, 0)], fn) > 0.7)).any(1)
    if allowed is not None:
        ok &= allowed(fx)
    fx, inner, ff = fx[ok], inner[ok], _triads(-fn[ok], fu[ok])
    rng = np.random.default_rng(4)
    c = rng.choice(len(x), min(1500, len(x)), replace=False)
    ref, far = [c[0]], np.linalg.norm(x[c] - x[c[0]], axis=1)
    while len(ref) < min(refs, len(c)):
        j = int(np.argmax(far * rng.uniform(0.3, 1, len(far))))
        ref.append(c[j])
        far = np.minimum(far, np.linalg.norm(x[c] - x[c[j]], axis=1))
    frame = _triads(n, u)

    def near_by(k):
        near = np.argsort(np.linalg.norm(q - x[ref[k]], axis=1))[:(300, 120)[k % 2]]
        return np.random.default_rng(k).choice(near, 64, replace=False)
    if grid and len(fx):
        z = np.array([near_by(k) for k in range(len(ref))])
        return [grid.lay(gpu.ALONG, fx, ff, grid.spots(fx, ff)[0], grid.card.buffer(inner.astype(np.float32)), x[ref], frame[ref], None, a.inner[ref], q[z], qn[z], tol, 0, 100)]

    def one(k):
        z = near_by(k)
        return _along(*field.args, fx, ff, inner, x[ref[k]], frame[ref[k]], a.inner[ref[k]], q[z], qn[z], tol, steps, 100)
    return _shared(one, len(ref), workers)


def settle(moving, field: Field, rs, ts, reach: float, keep: int, workers: int = 10, grid=None):
    """Slide poses into contact and keep the best distinct ones: (scores, matrices)."""
    rng = np.random.default_rng(3)
    s = rng.choice(len(moving.p), 1500, p=moving.w / moving.w.sum())
    q, qn = moving.p[s], moving.n[s]
    rs, ts = rs.copy(), ts.copy()
    corners = moving.centre + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * moving.radius

    poses = None

    def judged(count, tol):
        nonlocal poses
        if grid and len(rs):
            poses = poses or grid.poses(rs, ts, q, qn)
            return poses.judge(count, tol)
        out = np.empty(len(rs))
        cut = np.array_split(np.arange(len(rs)), 4 * workers)

        def go(a):
            o = np.empty(len(cut[a]))
            _judge_all(*field.args, rs[cut[a]], ts[cut[a]], q[:count], qn[:count], tol, o)
            out[cut[a]] = o
        _shared(go, len(cut), workers)
        return out

    def slid(count, reach, steps):
        nonlocal poses
        if grid and len(rs):
            poses = grid.poses(rs, ts, q, qn)
            rs[:], ts[:] = poses.slide(count, reach, steps)
            return
        cut = np.array_split(np.arange(len(rs)), 4 * workers)

        def go(a):
            if len(cut[a]):                     # neighbours in the list, so this is a view
                b = slice(cut[a][0], cut[a][-1] + 1)
                _slide(*field.args, rs[b], ts[b], q[:count], qn[:count], reach, steps)
        _shared(go, len(cut), workers)

    def distinct(score, apart, most):
        if not len(rs):
            return np.zeros(0, int)
        y = (corners @ np.swapaxes(rs, 1, 2) + ts[:, None]).reshape(len(rs), -1)
        o = np.argsort(-score)
        o = o[score[o] > 0]
        y, free, got = y[o], np.ones(len(o), bool), []
        for i in range(len(o)):
            if free[i]:
                got.append(o[i])
                if len(got) >= most:
                    break
                free &= ((y - y[i]) ** 2).sum(1) > 4 * (apart * moving.radius) ** 2
        return np.array(got, int)
    o = distinct(judged(300, 1.3 * field.h), 0.1, 1200)
    rs, ts = rs[o], ts[o]
    slid(300, reach, 10)
    o = distinct(judged(1500, 0.8 * field.h), 0.05, 4 * keep)
    rs, ts = rs[o], ts[o]
    slid(1500, 1.5 * field.h, 8)
    score = judged(1500, 0.5 * field.h)
    o = distinct(score, 0.03, keep)
    m = np.tile(np.eye(4), (len(o), 1, 1))
    m[:, :3, :3], m[:, :3, 3] = rs[o], ts[o]
    return score[o], m
