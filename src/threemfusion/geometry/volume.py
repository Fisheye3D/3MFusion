"""How much room two solids share, measured along parallel columns.

Each column runs through both solids and knows where it goes in and out, so what it shares with both is exact along its
way, and only between the columns something is estimated. That takes milliseconds where cutting the solids takes a
quarter of a second, and it comes with its own error, so a close call can still be cut exactly."""
from __future__ import annotations

import numpy as np

from .native import jit

COLUMNS = 12000
BLOCK = 128


class Solid:
    """A closed surface that faces outwards, in blocks of triangles that lie together, so that far ones are skipped as a block."""

    def __init__(self, v, f):
        c = v[f].mean(1)
        c = ((c - c.min(0)) / max(float(np.ptp(c, axis=0).max()), 1e-9) * 1023).astype(np.int64)
        key = np.zeros(len(f), np.int64)
        for bit in range(10):
            for k in range(3):
                key |= (c[:, k] >> bit & 1) << (3 * bit + k)
        self.v, self.f = np.ascontiguousarray(v, np.float64), np.ascontiguousarray(f[np.argsort(key, kind="stable")], np.int64)
        at, t = np.arange(0, len(f), BLOCK), self.v[self.f]
        lo, hi = np.minimum.reduceat(t.min(1), at), np.maximum.reduceat(t.max(1), at)
        self.middle, self.half = (lo + hi) / 2, (hi - lo) / 2

    def placed(self, m):
        """The middle and the half size of every block, with the solid moved."""
        return self.middle @ m[:3, :3].T + m[:3, 3], self.half @ np.abs(m[:3, :3]).T


def shared(a: Solid, at, b: Solid, on, columns: int = COLUMNS) -> tuple[float, float]:
    """(mm3 that two solids share, how far off that may be)."""
    (c, d), (e, g) = a.placed(at), b.placed(on)
    lo, hi = np.maximum((c - d).min(0), (e - g).min(0)), np.minimum((c + d).max(0), (e + g).max(0))
    size = hi - lo
    if (size <= 0).any():
        return 0.0, 0.0
    z = int(np.argmin(size))                        # along the thinnest way, which the columns measure exactly
    order = np.array([(z + 1) % 3, (z + 2) % 3, z])
    step = np.sqrt(size[order[0]] * size[order[1]] / columns)
    nx, ny = (int(np.clip(np.ceil(size[k] / step), 8, columns)) for k in order[:2])
    frame = np.array([*lo[order], hi[z], size[order[0]] / nx, size[order[1]] / ny])
    lines = []
    for solid, m, mid, half in ((a, at, c, d), (b, on, e, g)):
        near = ((mid - half < hi) & (mid + half > lo))[:, order[:2]].all(1) & (mid[:, z] - half[:, z] <= hi[z])
        lines += _crossings(solid.v, solid.f, np.nonzero(near)[0], m[:3][order].astype(np.float64), frame, nx, ny)
    even, odd = _common(*lines, nx, ny)
    cell = frame[4] * frame[5]
    return (even + odd) * cell, 2 * abs(even - odd) * cell


@jit
def _crossings(v, f, blocks, m, frame, nx, ny):
    """Where the columns cross the surface, sorted by column and then by height: (first of each column, height, in or out)."""
    corner = np.empty((len(blocks) * BLOCK + 1, 9))  # the triangles that can matter, their corners counted in columns
    count = 0
    for o in blocks:
        for t in range(o * BLOCK, min((o + 1) * BLOCK, len(f))):
            for k in range(3):
                p = v[f[t, k]]
                corner[count, 3 * k] = (m[0, 0] * p[0] + m[0, 1] * p[1] + m[0, 2] * p[2] + m[0, 3] - frame[0]) / frame[4]
                corner[count, 3 * k + 1] = (m[1, 0] * p[0] + m[1, 1] * p[1] + m[1, 2] * p[2] + m[1, 3] - frame[1]) / frame[5]
                corner[count, 3 * k + 2] = m[2, 0] * p[0] + m[2, 1] * p[1] + m[2, 2] * p[2] + m[2, 3]
            count += min(corner[count, 2], corner[count, 5], corner[count, 8]) <= frame[3]
    first = np.zeros(nx * ny + 1, np.int64)
    height, way = np.zeros(0), np.zeros(0, np.int8)
    for fill in (False, True):
        if fill:
            total = 0
            for c in range(nx * ny + 1):            # from counts to starts
                n = first[c]
                first[c] = total
                total += n
            height, way = np.zeros(total), np.zeros(total, np.int8)
            used = np.zeros(nx * ny, np.int64)
        for t in range(count):
            a0, a1, p0, b0, b1, p1, c0, c1, p2 = corner[t]
            i0, i1 = max(int(np.ceil(min(a0, b0, c0) - 0.5)), 0), min(int(np.floor(max(a0, b0, c0) - 0.5)), nx - 1)
            j0, j1 = max(int(np.ceil(min(a1, b1, c1) - 0.5)), 0), min(int(np.floor(max(a1, b1, c1) - 0.5)), ny - 1)
            if i0 > i1 or j0 > j1:
                continue
            turn = (b0 - a0) * (c1 - a1) - (b1 - a1) * (c0 - a0)
            if turn == 0:
                continue
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    x, y = i + 0.5, j + 0.5
                    u, w, s = _side(b0, b1, c0, c1, x, y), _side(c0, c1, a0, a1, x, y), _side(a0, a1, b0, b1, x, y)
                    if u != w or w != s:
                        continue
                    k = i * ny + j
                    if not fill:
                        first[k] += 1
                        continue
                    e = ((b0 - x) * (c1 - y) - (b1 - y) * (c0 - x)) / turn
                    g = ((c0 - x) * (a1 - y) - (c1 - y) * (a0 - x)) / turn
                    z = min(max(e * p0 + g * p1 + (1 - e - g) * p2, frame[2]), frame[3])
                    o = first[k] + used[k]
                    used[k] += 1
                    while o > first[k] and height[o - 1] > z:       # a handful at most, so each goes to its place
                        height[o], way[o] = height[o - 1], way[o - 1]
                        o -= 1
                    height[o], way[o] = z, -1 if turn > 0 else 1    # facing up is the way out
    return first, height, way


@jit
def _side(a0, a1, b0, b1, x, y):
    """On which side of an edge a point is. Two triangles that share the edge always agree, also on the edge itself."""
    if a0 < b0 or (a0 == b0 and a1 < b1):
        return (b0 - a0) * (y - a1) - (b1 - a1) * (x - a0) >= 0
    return not (a0 - b0) * (y - b1) - (a1 - b1) * (x - b0) >= 0


@jit
def _common(first, height, way, second, other, turn, nx, ny):
    """The length inside both, for every other column and for the rest."""
    out = np.zeros(2)
    for k in range(nx * ny):
        i, j, a, b, last, s = first[k], second[k], 0, 0, 0.0, 0.0
        while i < first[k + 1] and j < second[k + 1] or a > 0 and j < second[k + 1] or b > 0 and i < first[k + 1]:
            one = j >= second[k + 1] or i < first[k + 1] and height[i] <= other[j]
            z = height[i] if one else other[j]
            if a > 0 and b > 0:
                s += z - last
            last = z
            if one:
                a += way[i]
                i += 1
            else:
                b += turn[j]
                j += 1
        out[(k // ny + k % ny) % 2] += s
    return out[0], out[1]
