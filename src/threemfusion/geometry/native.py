"""Nearest surface, ray and settling loops, compiled with numba.

The assembly asks millions of times what surface lies near a point, and nearly always only whether there is one within a
few millimetres. A general ray tracing library answers that in full for every point and holds Python still meanwhile. These
trees stop as soon as nothing can be near, they let other threads run, and a whole settling loop is one call.

A tree is a balanced box tree over triangles (or points). Its arrays are found through their addresses, so that a
group of any number of parts can be handed over as one table."""
from __future__ import annotations

import os
import itertools
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from scipy import ndimage
from numba import types
from numba.core import caching, cgutils
from numba.extending import intrinsic

if getattr(sys, "frozen", False) and numba.config.CACHE_DIR:
    class _OwnFolder(caching.UserWideCacheLocator):
        """In the installed program numba ignores the folder it is given, because it finds no source file, and writes to one
        that it shares with other programs. The uninstaller could not clean that up."""

        def __init__(self, func, file):
            super().__init__(func, file)
            self._cache_path = os.path.join(numba.config.CACHE_DIR, self.get_suitable_cache_subpath(file))

    caching.CacheImpl._locator_classes.insert(0, _OwnFolder)

jit = numba.njit(nogil=True, cache=True, error_model="numpy")
inline = numba.njit(nogil=True, cache=True, error_model="numpy", inline="always")
quick = numba.njit(nogil=True, cache=True, error_model="numpy", fastmath={"nnan", "nsz"})        # min and max without a branch
STILL = 0.02            # mm a point may move before the triangle nearest to it is searched anew
LEAF = 4
_DIRECTIONS = np.random.default_rng(42).normal(size=(11, 3))
MOST = THREADS = max(1, min((os.cpu_count() or 2) // 2, 16))      # one for every core: two on one core gain nothing here


@intrinsic
def _pointer(typingctx, address):
    def code(context, builder, signature, args):
        return builder.inttoptr(args[0], cgutils.voidptr_t)
    return types.voidptr(types.int64), code


@jit
def _split(lo, hi, order, start, parts):
    """Order the items so that every leaf of a balanced tree holds neighbours."""
    n = len(order)
    mid = np.empty((n, 3), np.float32)
    for i in range(n):
        for a in range(3):
            mid[i, a] = lo[i, a] + hi[i, a]
    start[0], start[parts] = 0, n
    step = parts
    while step > 1:
        half = step // 2
        for k in range(0, parts, step):
            s, e = start[k], start[k + step]
            m = (s + e) // 2
            start[k + half] = m
            if e - s < 2:
                continue
            best, axis = -1.0, 0
            for a in range(3):
                x, y = np.inf, -np.inf
                for i in range(s, e):
                    v = mid[order[i], a]
                    x, y = min(x, v), max(y, v)
                if y - x > best:
                    best, axis = y - x, a
            left, right = s, e - 1                  # quickselect of the middle one
            while left < right:
                p = mid[order[(left + right) // 2], axis]
                i, j = left, right
                while i <= j:
                    while mid[order[i], axis] < p:
                        i += 1
                    while mid[order[j], axis] > p:
                        j -= 1
                    if i <= j:
                        order[i], order[j] = order[j], order[i]
                        i += 1
                        j -= 1
                if m <= j:
                    right = j
                elif m >= i:
                    left = i
                else:
                    break
        step = half


@jit
def _boxes(lo, hi, order, start, parts, box):
    box[:, :3], box[:, 3:] = np.inf, -np.inf
    for k in range(parts):
        b = box[parts + k]
        for i in range(start[k], start[k + 1]):
            for a in range(3):
                b[a], b[3 + a] = min(b[a], lo[order[i], a]), max(b[3 + a], hi[order[i], a])
    for k in range(parts - 1, 0, -1):
        for a in range(3):
            box[k, a], box[k, 3 + a] = min(box[2 * k, a], box[2 * k + 1, a]), max(box[2 * k, 3 + a], box[2 * k + 1, 3 + a])


def _tree(lo, hi):
    n = len(lo)
    parts = 1
    while parts * LEAF < n:
        parts *= 2
    order, start, box = np.arange(n), np.zeros(parts + 1, np.int64), np.empty((2 * parts, 6), np.float32)
    _split(lo, hi, order, start, parts)
    _boxes(lo, hi, order, start, parts, box)
    return order, start, box, parts


class Triangles:
    """A search tree over the triangles of one part, in the part's own coordinates less `origin`."""

    def __init__(self, v, f, normals, origin):
        t = v[f].astype(np.float32)
        order, self.start, self.box, parts = _tree(t.min(1), t.max(1)) if len(f) else (np.zeros(0, int), np.zeros(2, np.int64), np.zeros((2, 6), np.float32), 1)
        self.items, self.normals = t[order].reshape(-1, 9), np.ascontiguousarray(np.asarray(normals, np.float32)[order])
        self.origin = np.asarray(origin, float)
        self.row = np.array([self.items.ctypes.data, self.normals.ctypes.data, self.start.ctypes.data, self.box.ctypes.data, len(f), parts, 0, 0, 0, 0], np.int64)
        self._map()

    def _map(self, cells: int = 60000):
        """A rough grid that knows for every cell how far the surface is from its middle, negative inside. Most points
        are far from everything, and it answers for them at once."""
        if not self.row[4]:
            return
        lo, hi = self.box[1, :3].astype(float), self.box[1, 3:].astype(float)
        c = max(float(np.prod(np.maximum(hi - lo, 0.05 * (hi - lo).max() + 1e-3)) / cells) ** (1 / 3), 1e-3)
        size = np.ceil((hi - lo) / c).astype(np.int64) + 2
        lo = (lo + hi) / 2 - size * c / 2
        d = np.empty(size, np.float32)
        one = Scene.__new__(Scene)
        one.args = self.row[None], np.eye(4)[None, :3], np.eye(3)[None], self.box[1:2, :3].astype(float), self.box[1:2, 3:].astype(float)
        shared(lambda s: _measure_cells(*one.args, lo, c, d, *s), spans(size[0], 1))
        clear = d > 0.87 * c                    # nothing runs through these cells, so neighbours are on the same side
        label, n = ndimage.label(clear)
        if n:
            first = np.full(n + 1, -1)
            at = np.flatnonzero(clear)
            at = at[np.argsort(d.ravel()[at], kind="stable")]           # the cell farthest from any surface speaks for all
            first[label.ravel()[at]] = at
            mid = lo + (np.stack(np.unravel_index(first[1:], size), 1) + 0.5) * c
            side = np.zeros(n + 1, bool)
            _inside(*one.args, mid, _DIRECTIONS, 3, side[1:], 0, n)
            d[side[label]] *= -1
        self.map, self.grid = d, np.array([*lo, c, *size], float)
        self.row[6:8] = self.map.ctypes.data, self.grid.ctypes.data


class Points:
    """A search tree over points."""

    def __init__(self, p):
        self.p = np.ascontiguousarray(np.asarray(p, float)).reshape(-1, 3)
        q = self.p.astype(np.float32)
        self.order, self.start, self.box, self.parts = _tree(q, q)
        self.items = np.ascontiguousarray(self.p[self.order])


class Scene:
    """Trees with a motion each, as tables for the compiled loops. Keep it as long as they run: it holds the arrays."""

    def __init__(self, trees, backs, motions, los, his):
        """backs: from the scene into the part. motions: from the part into the scene."""
        n = len(trees)
        self.trees = list(trees)
        self.rows = np.array([t.row for t in self.trees], np.int64).reshape(-1, 10)
        self.back = np.array([np.asarray(b, float)[:3] for b in backs], float).reshape(-1, 3, 4)
        self.turn = np.ascontiguousarray(np.array([np.asarray(m, float)[:3, :3] for m in motions], float).reshape(-1, 3, 3))
        for k in range(n):
            self.back[k, :, 3] -= self.trees[k].origin
        self.lo, self.hi = np.array(los, float).reshape(-1, 3), np.array(his, float).reshape(-1, 3)
        self.args = self.rows, self.back, self.turn, self.lo, self.hi


@inline
def _on_triangle(t, j, x, y, z):
    """The squared distance of a point to a triangle."""
    ax, ay, az = float(t[j, 0]), float(t[j, 1]), float(t[j, 2])
    abx, aby, abz = t[j, 3] - ax, t[j, 4] - ay, t[j, 5] - az
    acx, acy, acz = t[j, 6] - ax, t[j, 7] - ay, t[j, 8] - az
    px, py, pz = x - ax, y - ay, z - az
    d1, d2 = abx * px + aby * py + abz * pz, acx * px + acy * py + acz * pz
    v, w = 0.0, 0.0
    if not (d1 <= 0 and d2 <= 0):
        bx, by, bz = x - t[j, 3], y - t[j, 4], z - t[j, 5]
        d3, d4 = abx * bx + aby * by + abz * bz, acx * bx + acy * by + acz * bz
        if d3 >= 0 and d4 <= d3:
            v = 1.0
        else:
            cx, cy, cz = x - t[j, 6], y - t[j, 7], z - t[j, 8]
            d5, d6 = abx * cx + aby * cy + abz * cz, acx * cx + acy * cy + acz * cz
            if d6 >= 0 and d5 <= d6:
                w = 1.0
            else:
                vc = d1 * d4 - d3 * d2
                vb = d5 * d2 - d1 * d6
                va = d3 * d6 - d5 * d4
                if vc <= 0 and d1 >= 0 and d3 <= 0:
                    v = d1 / max(d1 - d3, 1e-300)
                elif vb <= 0 and d2 >= 0 and d6 <= 0:
                    w = d2 / max(d2 - d6, 1e-300)
                elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
                    w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-300)
                    v = 1 - w
                else:
                    s = 1 / max(va + vb + vc, 1e-300)
                    v, w = vb * s, vc * s
    qx, qy, qz = v * abx + w * acx - px, v * aby + w * acy - py, v * abz + w * acz - pz
    return qx * qx + qy * qy + qz * qz, qx, qy, qz


@inline
def _off(b, i, x, y, z):
    dx = max(b[i, 0] - x, 0.0, x - b[i, 3])
    dy = max(b[i, 1] - y, 0.0, y - b[i, 4])
    dz = max(b[i, 2] - z, 0.0, z - b[i, 5])
    return dx * dx + dy * dy + dz * dz


@inline
def _cell(rows, k, x, y, z):
    """(distance of the surface from the middle of the cell a point is in, half the diagonal of a cell), or (0, 0)."""
    if rows[k, 6] == 0:
        return 0.0, 0.0
    g = numba.carray(_pointer(rows[k, 7]), (7,), np.float64)
    i, j, h = int(np.floor((x - g[0]) / g[3])), int(np.floor((y - g[1]) / g[3])), int(np.floor((z - g[2]) / g[3]))
    p, q, r = int(g[4]), int(g[5]), int(g[6])
    if i < 0 or j < 0 or h < 0 or i >= p or j >= q or h >= r:
        return 0.0, 0.0
    return float(numba.carray(_pointer(rows[k, 6]), (p * q * r,), np.float32)[(i * q + j) * r + h]), 0.8661 * g[3]


@quick
def _again(rows, back, turn, x, y, z, out, hint, h):
    """The squared distance to the triangle that was nearest the last time, and nothing else. out as in _nearest."""
    k, j = hint[h, 0], hint[h, 1]
    px = back[k, 0, 0] * x + back[k, 0, 1] * y + back[k, 0, 2] * z + back[k, 0, 3]
    py = back[k, 1, 0] * x + back[k, 1, 1] * y + back[k, 1, 2] * z + back[k, 1, 3]
    pz = back[k, 2, 0] * x + back[k, 2, 1] * y + back[k, 2, 2] * z + back[k, 2, 3]
    d, wx, wy, wz = _on_triangle(numba.carray(_pointer(rows[k, 0]), (rows[k, 4], 9), np.float32), j, px, py, pz)
    c = numba.carray(_pointer(rows[k, 1]), (rows[k, 4], 3), np.float32)
    for a in range(3):
        out[a] = turn[k, a, 0] * c[j, 0] + turn[k, a, 1] * c[j, 1] + turn[k, a, 2] * c[j, 2]
        out[3 + a] = turn[k, a, 0] * wx + turn[k, a, 1] * wy + turn[k, a, 2] * wz
    return d


@quick
def _nearest(rows, back, turn, lo, hi, x, y, z, limit, stack, far, out, hint, h):
    """The nearest surface point closer than `limit`. out: 3 normal, 3 way to it. Returns the squared distance, or 1e18.
    hint: the part and triangle that were nearest the last time. Nothing farther than that one has to be looked at."""
    best, found, own = limit * limit, -1, -1
    wx = wy = wz = 0.0
    n = len(rows)
    first = hint[h, 0]
    if first >= 0:
        px = back[first, 0, 0] * x + back[first, 0, 1] * y + back[first, 0, 2] * z + back[first, 0, 3]
        py = back[first, 1, 0] * x + back[first, 1, 1] * y + back[first, 1, 2] * z + back[first, 1, 3]
        pz = back[first, 2, 0] * x + back[first, 2, 1] * y + back[first, 2, 2] * z + back[first, 2, 3]
        d, qx, qy, qz = _on_triangle(numba.carray(_pointer(rows[first, 0]), (rows[first, 4], 9), np.float32), hint[h, 1], px, py, pz)
        if d < best:
            best, found, own, wx, wy, wz = d, hint[h, 1], first, qx, qy, qz
    elif n > 1:                                 # the likeliest part first, so that little is left to look at in the others
        least = np.inf
        for k in range(n):
            ex = x - 0.5 * (lo[k, 0] + hi[k, 0])
            ey = y - 0.5 * (lo[k, 1] + hi[k, 1])
            ez = z - 0.5 * (lo[k, 2] + hi[k, 2])
            d = max(lo[k, 0] - x, 0.0, x - hi[k, 0]) ** 2 + max(lo[k, 1] - y, 0.0, y - hi[k, 1]) ** 2 + max(lo[k, 2] - z, 0.0, z - hi[k, 2]) ** 2
            if d < best:
                d = d + 1e-3 * (ex * ex + ey * ey + ez * ez)
                if d < least and rows[k, 4]:
                    least, first = d, k
        if first < 0:
            return 1e18
    for u in range(n):
        k = u if first < 0 else first if u == 0 else u - 1 if u <= first else u
        ex = max(lo[k, 0] - x, 0.0, x - hi[k, 0])
        ey = max(lo[k, 1] - y, 0.0, y - hi[k, 1])
        ez = max(lo[k, 2] - z, 0.0, z - hi[k, 2])
        if ex * ex + ey * ey + ez * ez >= best or rows[k, 4] == 0:
            continue
        px = back[k, 0, 0] * x + back[k, 0, 1] * y + back[k, 0, 2] * z + back[k, 0, 3]
        py = back[k, 1, 0] * x + back[k, 1, 1] * y + back[k, 1, 2] * z + back[k, 1, 3]
        pz = back[k, 2, 0] * x + back[k, 2, 1] * y + back[k, 2, 2] * z + back[k, 2, 3]
        if limit < 1e7:                         # the grid says at once when nothing can be near enough
            d, e = _cell(rows, k, px, py, pz)
            d = abs(d) - e
            if d > 0 and d * d >= best:
                continue
        parts = rows[k, 5]
        tri = numba.carray(_pointer(rows[k, 0]), (rows[k, 4], 9), np.float32)
        start = numba.carray(_pointer(rows[k, 2]), (parts + 1,), np.int64)
        box = numba.carray(_pointer(rows[k, 3]), (2 * parts, 6), np.float32)
        top, stack[0], far[0] = 1, 1, _off(box, 1, px, py, pz)
        while top:
            top -= 1
            if far[top] >= best:
                continue
            i = stack[top]
            while i < parts:
                i *= 2
                d, e = _off(box, i, px, py, pz), _off(box, i + 1, px, py, pz)
                if e < d:
                    if d < best:
                        stack[top], far[top] = i, d
                        top += 1
                    i, d = i + 1, e
                elif e < best:
                    stack[top], far[top] = i + 1, e
                    top += 1
                if d >= best:
                    i = -1
                    break
            if i < 0:
                continue
            for j in range(start[i - parts], start[i - parts + 1]):
                d, qx, qy, qz = _on_triangle(tri, j, px, py, pz)
                if d < best:
                    best, found, own, wx, wy, wz = d, j, k, qx, qy, qz
    if found < 0:
        return 1e18
    hint[h, 0], hint[h, 1] = own, found
    c = numba.carray(_pointer(rows[own, 1]), (rows[own, 4], 3), np.float32)
    for a in range(3):
        out[a] = turn[own, a, 0] * c[found, 0] + turn[own, a, 1] * c[found, 1] + turn[own, a, 2] * c[found, 2]
        out[3 + a] = turn[own, a, 0] * wx + turn[own, a, 1] * wy + turn[own, a, 2] * wz
    return best


@jit
def _measure_cells(rows, back, turn, lo, hi, start, c, d, i0, i1):
    stack, far, out, hint = np.empty(64, np.int64), np.empty(64), np.empty(6), np.empty((1, 2), np.int64)
    for i in range(i0, i1):
        for j in range(d.shape[1]):
            hint[0, 0] = -1
            for k in range(d.shape[2]):         # the next cell starts from the triangle that was nearest to this one
                d[i, j, k] = np.sqrt(_nearest(rows, back, turn, lo, hi, start[0] + (i + 0.5) * c, start[1] + (j + 0.5) * c, start[2] + (k + 0.5) * c,
                                              1e8, stack, far, out, hint, 0))


@jit
def _closest(rows, back, turn, lo, hi, q, limit, d, n, p, i0, i1):
    stack, far, out, hint = np.empty(64, np.int64), np.empty(64), np.empty(6), np.empty((1, 2), np.int64)
    for i in range(i0, i1):
        hint[0, 0] = -1
        e = _nearest(rows, back, turn, lo, hi, q[i, 0], q[i, 1], q[i, 2], limit, stack, far, out, hint, 0)
        if e < 1e17:
            d[i] = np.sqrt(e)
            for a in range(3):
                n[i, a], p[i, a] = out[a], q[i, a] + out[3 + a]


@jit
def _crossings(rows, own, px, py, pz, rays, ray, stack):
    """How often a ray leaves or enters the surface."""
    parts, count = rows[own, 5], 0
    r0, r1, r2 = rays[ray, 0], rays[ray, 1], rays[ray, 2]
    if rows[own, 4] == 0:
        return 0
    tri = numba.carray(_pointer(rows[own, 0]), (rows[own, 4], 9), np.float32)
    start = numba.carray(_pointer(rows[own, 2]), (parts + 1,), np.int64)
    box = numba.carray(_pointer(rows[own, 3]), (2 * parts, 6), np.float32)
    ix, iy, iz = 1 / r0, 1 / r1, 1 / r2
    top, stack[0] = 1, 1
    while top:
        top -= 1
        i = stack[top]
        x0, x1 = (box[i, 0] - px) * ix, (box[i, 3] - px) * ix
        y0, y1 = (box[i, 1] - py) * iy, (box[i, 4] - py) * iy
        z0, z1 = (box[i, 2] - pz) * iz, (box[i, 5] - pz) * iz
        t0 = max(min(x0, x1), min(y0, y1), min(z0, z1), 0.0)
        t1 = min(max(x0, x1), max(y0, y1), max(z0, z1))
        if t0 > t1 * (1 + 1e-9) + 1e-9:
            continue
        if i < parts:
            stack[top], stack[top + 1] = 2 * i, 2 * i + 1
            top += 2
            continue
        for j in range(start[i - parts], start[i - parts + 1]):
            # Signed volumes of the ray with the three edges. Two triangles see a shared edge with the same numbers, so a
            # ray through it is counted once.
            ax, ay, az = tri[j, 0] - px, tri[j, 1] - py, tri[j, 2] - pz
            bx, by, bz = tri[j, 3] - px, tri[j, 4] - py, tri[j, 5] - pz
            cx, cy, cz = tri[j, 6] - px, tri[j, 7] - py, tri[j, 8] - pz
            u = r0 * (cy * bz - cz * by) + r1 * (cz * bx - cx * bz) + r2 * (cx * by - cy * bx)
            v = r0 * (ay * cz - az * cy) + r1 * (az * cx - ax * cz) + r2 * (ax * cy - ay * cx)
            w = r0 * (by * az - bz * ay) + r1 * (bz * ax - bx * az) + r2 * (bx * ay - by * ax)
            if not ((u >= 0 and v >= 0 and w >= 0) or (u < 0 and v < 0 and w < 0)):
                continue
            s = u + v + w
            if s == 0:
                continue
            nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
            ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az)
            nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            g = nx * r0 + ny * r1 + nz * r2
            if g != 0 and (nx * ax + ny * ay + nz * az) / g > 0:
                count += 1
    return count


@jit
def _within(rows, back, lo, hi, x, y, z, rays, votes, stack):
    """Whether any part of the scene encloses the point: one ray, or three that agree, or most of eleven."""
    for k in range(len(rows)):
        if not (lo[k, 0] < x < hi[k, 0] and lo[k, 1] < y < hi[k, 1] and lo[k, 2] < z < hi[k, 2]):
            continue
        px = back[k, 0, 0] * x + back[k, 0, 1] * y + back[k, 0, 2] * z + back[k, 0, 3]
        py = back[k, 1, 0] * x + back[k, 1, 1] * y + back[k, 1, 2] * z + back[k, 1, 3]
        pz = back[k, 2, 0] * x + back[k, 2, 1] * y + back[k, 2, 2] * z + back[k, 2, 3]
        d, e = _cell(rows, k, px, py, pz)
        if d < -e:
            return True
        if d > e:
            continue
        n = _crossings(rows, k, px, py, pz, rays, 0, stack) % 2
        if votes > 1:
            n += _crossings(rows, k, px, py, pz, rays, 1, stack) % 2 + _crossings(rows, k, px, py, pz, rays, 2, stack) % 2
            if n == 3:
                return True
            if n:
                for a in range(3, len(rays)):
                    n += _crossings(rows, k, px, py, pz, rays, a, stack) % 2
                if n > len(rays) / 2:
                    return True
        elif n:
            return True
    return False


@jit
def _inside(rows, back, turn, lo, hi, q, rays, votes, out, i0, i1):
    stack = np.empty(128, np.int64)
    for i in range(i0, i1):
        out[i] = _within(rows, back, lo, hi, q[i, 0], q[i, 1], q[i, 2], rays, votes, stack)


@quick
def _nearest_point(items, start, box, parts, x, y, z, limit, stack, far):
    """(squared distance, row) of the nearest point closer than `limit`, or (1e18, -1)."""
    best, found = limit * limit, -1
    if len(items) == 0:
        return 1e18, -1
    top, stack[0], far[0] = 1, 1, _off(box, 1, x, y, z) * 0.999999
    while top:
        top -= 1
        if far[top] >= best:
            continue
        i = stack[top]
        while i < parts:
            i *= 2
            d, e = _off(box, i, x, y, z) * 0.999999, _off(box, i + 1, x, y, z) * 0.999999
            if e < d:
                if d < best:
                    stack[top], far[top] = i, d
                    top += 1
                i, d = i + 1, e
            elif e < best:
                stack[top], far[top] = i + 1, e
                top += 1
            if d >= best:
                i = -1
                break
        if i < 0:
            continue
        for j in range(start[i - parts], start[i - parts + 1]):
            dx, dy, dz = items[j, 0] - x, items[j, 1] - y, items[j, 2] - z
            d = dx * dx + dy * dy + dz * dz
            if d < best:
                best, found = d, j
    return (best, found) if found >= 0 else (1e18, -1)


@jit
def _solve6(a, b):
    """Solve a 6 by 6 positive system in place (Cholesky)."""
    for j in range(6):
        for k in range(j):
            a[j, j] -= a[j, k] * a[j, k]
        a[j, j] = np.sqrt(max(a[j, j], 1e-300))
        for i in range(j + 1, 6):
            for k in range(j):
                a[i, j] -= a[i, k] * a[j, k]
            a[i, j] /= a[j, j]
    for i in range(6):
        for k in range(i):
            b[i] -= a[i, k] * b[k]
        b[i] /= a[i, i]
    for i in range(5, -1, -1):
        for k in range(i + 1, 6):
            b[i] -= a[k, i] * b[k]
        b[i] /= a[i, i]


@jit
def _settle(rows, back, turn, lo, hi, all_lo, all_hi, p0, n0, w0, e0, items, start, box, parts, m, reach, steps, drop):
    """Settle one pose: surfaces that face each other pull, and sharp borders pull towards each other. m is changed in place.
    drop: between two full looks, points far from any contact are left out, and the loop ends when nothing holds or moves."""
    stack, far, out = np.empty(64, np.int64), np.empty(64), np.empty(6)
    n, ne = len(p0), len(e0)
    keep, keep_e = np.arange(n), np.arange(ne)
    count, count_e = n, ne
    q, nq, off, wq = np.empty((n, 3)), np.empty((n, 3)), np.empty(n), np.empty(n)
    eq, eo, ew = np.empty((ne, 3)), np.empty((ne, 3)), np.empty(ne)
    last, checked, clear, moved = np.full((n, 2), -1), np.zeros(n), np.zeros(n), 0.0
    span = 0.0                                  # how large the part is: no point of it moves farther than a turn of that radius
    if n:
        for k in range(3):
            x, y = np.inf, -np.inf
            for i in range(n):
                x, y = min(x, p0[i, k]), max(y, p0[i, k])
            span += (y - x) ** 2
        span = np.sqrt(span)
    a, b, j6, rot, t, old = np.empty((6, 6)), np.empty(6), np.empty(6), np.empty((3, 3)), np.empty(3), np.empty((3, 4))
    for s in range(steps):
        r = max(reach * 0.82 ** s, 0.25)
        if drop and s % 6 == 0:
            count, count_e = n, ne
            for i in range(n):
                keep[i] = i
            for i in range(ne):
                keep_e[i] = i
        wide = 1.6 * r + 0.3 if drop else r
        got = left = seen = 0
        cx = cy = cz = total = 0.0
        for u in range(count):
            i = keep[u]
            x = m[0, 0] * p0[i, 0] + m[0, 1] * p0[i, 1] + m[0, 2] * p0[i, 2] + m[0, 3]
            y = m[1, 0] * p0[i, 0] + m[1, 1] * p0[i, 1] + m[1, 2] * p0[i, 2] + m[1, 3]
            z = m[2, 0] * p0[i, 0] + m[2, 1] * p0[i, 1] + m[2, 2] * p0[i, 2] + m[2, 3]
            if x <= all_lo[0] - r or x >= all_hi[0] + r or y <= all_lo[1] - r or y >= all_hi[1] + r or z <= all_lo[2] - r or z >= all_hi[2] + r:
                continue
            seen += 1
            if clear[i] - moved > wide:         # it was so far away that it cannot have come near since
                continue
            if last[i, 0] >= 0 and moved - checked[i] < STILL:
                d = _again(rows, back, turn, x, y, z, out, last, i)
                if d >= wide * wide:
                    continue
            else:
                d = _nearest(rows, back, turn, lo, hi, x, y, z, wide, stack, far, out, last, i)
                checked[i] = moved
                if d > 1e17:
                    clear[i], last[i, 0] = moved + wide, -1
                    continue
            keep[left] = i
            left += 1
            if d >= r * r:
                continue
            f = 0.0
            for k in range(3):
                f += (m[k, 0] * n0[i, 0] + m[k, 1] * n0[i, 1] + m[k, 2] * n0[i, 2]) * out[k]
            if f >= -0.6:
                continue
            q[got, 0], q[got, 1], q[got, 2] = x, y, z
            nq[got, 0], nq[got, 1], nq[got, 2] = out[0], out[1], out[2]
            off[got] = out[3] * out[0] + out[4] * out[1] + out[5] * out[2]
            wq[got] = w0[i] * (1 - d / (r * r)) ** 2
            total += wq[got]
            cx += x
            cy += y
            cz += z
            got += 1
        if drop:
            count = left
            if seen < 20 or got < 12:
                break
        elif got < 12:
            continue
        cx, cy, cz = cx / got, cy / got, cz / got
        a[:] = 0
        b[:] = 0
        for i in range(got):
            x, y, z = q[i, 0] - cx, q[i, 1] - cy, q[i, 2] - cz
            j6[0], j6[1], j6[2] = y * nq[i, 2] - z * nq[i, 1], z * nq[i, 0] - x * nq[i, 2], x * nq[i, 1] - y * nq[i, 0]
            j6[3], j6[4], j6[5] = nq[i, 0], nq[i, 1], nq[i, 2]
            for k in range(6):
                g = j6[k] * wq[i]
                b[k] += g * off[i]
                for h in range(k + 1):
                    a[k, h] += g * j6[h]
        if ne and len(items):
            hit = left = 0
            sum_e = 0.0
            for u in range(count_e):
                i = keep_e[u]
                x = m[0, 0] * e0[i, 0] + m[0, 1] * e0[i, 1] + m[0, 2] * e0[i, 2] + m[0, 3]
                y = m[1, 0] * e0[i, 0] + m[1, 1] * e0[i, 1] + m[1, 2] * e0[i, 2] + m[1, 3]
                z = m[2, 0] * e0[i, 0] + m[2, 1] * e0[i, 1] + m[2, 2] * e0[i, 2] + m[2, 3]
                d, k = _nearest_point(items, start, box, parts, x, y, z, wide, stack, far)
                if k < 0:
                    continue
                keep_e[left] = i
                left += 1
                if d >= r * r:
                    continue
                eq[hit, 0], eq[hit, 1], eq[hit, 2] = x, y, z
                eo[hit, 0], eo[hit, 1], eo[hit, 2] = items[k, 0] - x, items[k, 1] - y, items[k, 2] - z
                ew[hit] = (1 - d / (r * r)) ** 2
                sum_e += ew[hit]
                hit += 1
            if drop:
                count_e = left
            if hit > 10:
                g = 0.25 * total / max(sum_e, 1e-9)
                for i in range(hit):
                    x, y, z, w = eq[i, 0] - cx, eq[i, 1] - cy, eq[i, 2] - cz, ew[i] * g
                    ox, oy, oz = eo[i, 0], eo[i, 1], eo[i, 2]
                    # rows of the three axes: (0, z, -y, 1, 0, 0), (-z, 0, x, 0, 1, 0), (y, -x, 0, 0, 0, 1)
                    a[0, 0] += w * (y * y + z * z)
                    a[1, 1] += w * (x * x + z * z)
                    a[2, 2] += w * (x * x + y * y)
                    a[1, 0] -= w * x * y
                    a[2, 0] -= w * x * z
                    a[2, 1] -= w * y * z
                    a[3, 1] += w * z
                    a[3, 2] -= w * y
                    a[4, 0] -= w * z
                    a[4, 2] += w * x
                    a[5, 0] += w * y
                    a[5, 1] -= w * x
                    a[3, 3] += w
                    a[4, 4] += w
                    a[5, 5] += w
                    b[0] += w * (y * oz - z * oy)
                    b[1] += w * (z * ox - x * oz)
                    b[2] += w * (x * oy - y * ox)
                    b[3] += w * ox
                    b[4] += w * oy
                    b[5] += w * oz
        g = max((a[0, 0] + a[1, 1] + a[2, 2] + a[3, 3] + a[4, 4] + a[5, 5]) / 6, 1e-12) * 1e-4
        for k in range(6):
            a[k, k] += g
        _solve6(a, b)
        x, y, z = min(max(b[0], -0.2), 0.2), min(max(b[1], -0.2), 0.2), min(max(b[2], -0.2), 0.2)
        g = np.sqrt(x * x + y * y + z * z)
        si, co = (np.sin(g) / g, (1 - np.cos(g)) / (g * g)) if g > 1e-9 else (1.0, 0.5)
        rot[0, 0], rot[0, 1], rot[0, 2] = 1 - co * (y * y + z * z), co * x * y - si * z, co * x * z + si * y
        rot[1, 0], rot[1, 1], rot[1, 2] = co * x * y + si * z, 1 - co * (x * x + z * z), co * y * z - si * x
        rot[2, 0], rot[2, 1], rot[2, 2] = co * x * z - si * y, co * y * z + si * x, 1 - co * (x * x + y * y)
        most = 0.0
        for k in range(3):
            t[k] = (cx if k == 0 else cy if k == 1 else cz) + b[3 + k] - rot[k, 0] * cx - rot[k, 1] * cy - rot[k, 2] * cz
            most = max(most, abs(t[k]), abs(rot[k, 0] - (k == 0)), abs(rot[k, 1] - (k == 1)), abs(rot[k, 2] - (k == 2)))
        size = 0.0
        for i in range(got):
            size = max(size, (q[i, 0] - cx) ** 2 + (q[i, 1] - cy) ** 2 + (q[i, 2] - cz) ** 2)
        size = max(np.sqrt(size), span)
        moved += g * size + np.sqrt(b[3] ** 2 + b[4] ** 2 + b[5] ** 2)
        old[:] = m[:3]
        for k in range(3):
            for h in range(4):
                m[k, h] = rot[k, 0] * old[0, h] + rot[k, 1] * old[1, h] + rot[k, 2] * old[2, h] + (t[k] if h == 3 else 0.0)
        if drop and r <= 0.25 and most < 5e-5:
            break


@jit
def _settle_many(rows, back, turn, lo, hi, all_lo, all_hi, p0, n0, w0, e0, items, start, box, parts, m, reach, steps, i0, i1):
    for i in range(i0, i1):
        _settle(rows, back, turn, lo, hi, all_lo, all_hi, p0, n0, w0, e0, items, start, box, parts, m[i], reach, steps, False)


@jit
def _score_many(rows, back, turn, lo, hi, all_lo, all_hi, p0, n0, w0, m, tolerance, facing, rays, held, sunk, spread, i0, i1):
    """For each pose: how much surface mates, how much of it is inside, and which ways the mating surface faces."""
    stack, far, out, c, hint = np.empty(128, np.int64), np.empty(64), np.empty(6), np.empty(3), np.empty((1, 2), np.int64)
    for g in range(i0, i1):
        for i in range(len(p0)):
            x = m[g, 0, 0] * p0[i, 0] + m[g, 0, 1] * p0[i, 1] + m[g, 0, 2] * p0[i, 2] + m[g, 0, 3]
            y = m[g, 1, 0] * p0[i, 0] + m[g, 1, 1] * p0[i, 1] + m[g, 1, 2] * p0[i, 2] + m[g, 1, 3]
            z = m[g, 2, 0] * p0[i, 0] + m[g, 2, 1] * p0[i, 1] + m[g, 2, 2] * p0[i, 2] + m[g, 2, 3]
            r = 4 * tolerance
            if x <= all_lo[0] - r or x >= all_hi[0] + r or y <= all_lo[1] - r or y >= all_hi[1] + r or z <= all_lo[2] - r or z >= all_hi[2] + r:
                continue
            hint[0, 0] = -1
            d = np.sqrt(_nearest(rows, back, turn, lo, hi, x, y, z, r, stack, far, out, hint, 0))
            if d < tolerance:
                f = 0.0
                for k in range(3):
                    c[k] = m[g, k, 0] * n0[i, 0] + m[g, k, 1] * n0[i, 1] + m[g, k, 2] * n0[i, 2]
                    f += c[k] * out[k]
                if f < facing:
                    held[g, 0] += w0[i] * (1 - d / tolerance)
                    held[g, 1] += w0[i]
                    held[g, 2] += 1
                    for k in range(3):
                        for h in range(3):
                            spread[g, k, h] += w0[i] * c[k] * c[h]
            elif all_lo[0] < x < all_hi[0] and all_lo[1] < y < all_hi[1] and all_lo[2] < z < all_hi[2]:
                if _within(rows, back, lo, hi, x, y, z, rays, 1, stack):
                    sunk[g] += w0[i] * min(d, r)


@jit
def _gauge(rows, back, turn, lo, hi, all_lo, all_hi, p0, n0, w0, m, tolerance, facing, rays, touch, sums, spread, i0, i1):
    """One pose in full. sums: mating area, area at twice the distance, area times gap, points that mate, overlap."""
    stack, far, out, c, hint = np.empty(128, np.int64), np.empty(64), np.empty(6), np.empty(3), np.empty((1, 2), np.int64)
    for i in range(i0, i1):
        x = m[0, 0] * p0[i, 0] + m[0, 1] * p0[i, 1] + m[0, 2] * p0[i, 2] + m[0, 3]
        y = m[1, 0] * p0[i, 0] + m[1, 1] * p0[i, 1] + m[1, 2] * p0[i, 2] + m[1, 3]
        z = m[2, 0] * p0[i, 0] + m[2, 1] * p0[i, 1] + m[2, 2] * p0[i, 2] + m[2, 3]
        if x <= all_lo[0] - 1 or x >= all_hi[0] + 1 or y <= all_lo[1] - 1 or y >= all_hi[1] + 1 or z <= all_lo[2] - 1 or z >= all_hi[2] + 1:
            continue
        hint[0, 0] = -1
        d = np.sqrt(_nearest(rows, back, turn, lo, hi, x, y, z, 2 * tolerance, stack, far, out, hint, 0))
        if d < 2 * tolerance:
            f = 0.0
            for k in range(3):
                c[k] = m[k, 0] * n0[i, 0] + m[k, 1] * n0[i, 1] + m[k, 2] * n0[i, 2]
                f += c[k] * out[k]
            if f < facing:
                sums[1] += w0[i]
                if d < tolerance:
                    touch[i] = True
                    sums[0] += w0[i]
                    sums[2] += w0[i] * d
                    sums[3] += 1
                    for k in range(3):
                        for h in range(3):
                            spread[k, h] += w0[i] * c[k] * c[h]
        if d > tolerance and _within(rows, back, lo, hi, x, y, z, rays, 1, stack) and _within(rows, back, lo, hi, x, y, z, rays, 3, stack):
            if d > 1e8:
                hint[0, 0] = -1
                d = np.sqrt(_nearest(rows, back, turn, lo, hi, x, y, z, 1e8, stack, far, out, hint, 0))
            sums[4] += w0[i] * d


@jit
def _sunk(rows, back, turn, lo, hi, all_lo, all_hi, p0, w0, m, tolerance, rays, sums, i0, i1):
    """The overlap alone: area times depth of the points that are inside."""
    stack, far, out, hint = np.empty(128, np.int64), np.empty(64), np.empty(6), np.empty((1, 2), np.int64)
    for i in range(i0, i1):
        x = m[0, 0] * p0[i, 0] + m[0, 1] * p0[i, 1] + m[0, 2] * p0[i, 2] + m[0, 3]
        y = m[1, 0] * p0[i, 0] + m[1, 1] * p0[i, 1] + m[1, 2] * p0[i, 2] + m[1, 3]
        z = m[2, 0] * p0[i, 0] + m[2, 1] * p0[i, 1] + m[2, 2] * p0[i, 2] + m[2, 3]
        if x <= all_lo[0] or x >= all_hi[0] or y <= all_lo[1] or y >= all_hi[1] or z <= all_lo[2] or z >= all_hi[2]:
            continue
        if _within(rows, back, lo, hi, x, y, z, rays, 1, stack) and _within(rows, back, lo, hi, x, y, z, rays, 3, stack):
            hint[0, 0] = -1
            d = np.sqrt(_nearest(rows, back, turn, lo, hi, x, y, z, 1e8, stack, far, out, hint, 0))
            if d > tolerance:
                sums[0] += w0[i] * d


@jit
def _border(items, start, box, parts, order, touch, e0, m, other, other_start, other_box, other_parts, near, close):
    """Border points that have a mating surface point within `near`, and how many of those meet a border of the other part."""
    stack, far = np.empty(64, np.int64), np.empty(64)
    rim = met = 0
    for i in range(len(e0)):
        x, y, z = e0[i, 0], e0[i, 1], e0[i, 2]
        top, stack[0], found = 1, 1, False
        while top and not found:
            top -= 1
            k = stack[top]
            if _off(box, k, x, y, z) * 0.999999 >= near * near:
                continue
            if k < parts:
                stack[top], stack[top + 1] = 2 * k, 2 * k + 1
                top += 2
                continue
            for j in range(start[k - parts], start[k - parts + 1]):
                if touch[order[j]] and (items[j, 0] - x) ** 2 + (items[j, 1] - y) ** 2 + (items[j, 2] - z) ** 2 < near * near:
                    found = True
                    break
        if found:
            rim += 1
            u = m[0, 0] * x + m[0, 1] * y + m[0, 2] * z + m[0, 3]
            v = m[1, 0] * x + m[1, 1] * y + m[1, 2] * z + m[1, 3]
            w = m[2, 0] * x + m[2, 1] * y + m[2, 2] * z + m[2, 3]
            met += _nearest_point(other, other_start, other_box, other_parts, u, v, w, close, stack, far)[1] >= 0
    return rim, met


_pool = None
_lock = threading.Lock()
_idle = [THREADS - 1]                       # threads of the pool that wait for work


@quick
def _facing(items, n, t, start, box, parts, x, y, z, nn, tt, limit, stack, far):
    """The nearest point of an outline that is closer than `limit` and is seen from the other side: its row, or -1."""
    best, found = limit * limit, -1
    top, stack[0], far[0] = 1, 1, _off(box, 1, x, y, z) * 0.999999
    while top:
        top -= 1
        if far[top] >= best:
            continue
        i = stack[top]
        while i < parts:
            i *= 2
            d, e = _off(box, i, x, y, z) * 0.999999, _off(box, i + 1, x, y, z) * 0.999999
            if e < d:
                if d < best:
                    stack[top], far[top] = i, d
                    top += 1
                i, d = i + 1, e
            elif e < best:
                stack[top], far[top] = i + 1, e
                top += 1
            if d >= best:
                i = -1
                break
        if i < 0:
            continue
        for j in range(start[i - parts], start[i - parts + 1]):
            d = (items[j, 0] - x) ** 2 + (items[j, 1] - y) ** 2 + (items[j, 2] - z) ** 2
            if d < best and n[j, 0] * nn[0] + n[j, 1] * nn[1] + n[j, 2] * nn[2] < -0.8 and t[j, 0] * tt[0] + t[j, 1] * tt[1] + t[j, 2] * tt[2] < -0.8:
                best, found = d, j
    return found


@jit
def _follow(items, an, at, start, box, parts, x, n, t, m):
    """Pull an outline onto another one that runs the other way. Changes m, and returns how many points run together."""
    stack, far, nn, tt = np.empty(64, np.int64), np.empty(64), np.empty(3), np.empty(3)
    p, q = np.empty((len(x), 3)), np.empty((len(x), 3))
    for s in range(5):
        reach = (1.5, 0.8, 0.5, 0.4, 0.45)[s]
        got = 0
        for i in range(len(x)):
            for a in range(3):
                nn[a] = m[a, 0] * n[i, 0] + m[a, 1] * n[i, 1] + m[a, 2] * n[i, 2]
                tt[a] = m[a, 0] * t[i, 0] + m[a, 1] * t[i, 1] + m[a, 2] * t[i, 2]
            j = _facing(items, an, at, start, box, parts, m[0, 0] * x[i, 0] + m[0, 1] * x[i, 1] + m[0, 2] * x[i, 2] + m[0, 3],
                        m[1, 0] * x[i, 0] + m[1, 1] * x[i, 1] + m[1, 2] * x[i, 2] + m[1, 3],
                        m[2, 0] * x[i, 0] + m[2, 1] * x[i, 1] + m[2, 2] * x[i, 2] + m[2, 3], nn, tt, reach, stack, far)
            if j >= 0:
                for a in range(3):
                    p[got, a], q[got, a] = x[i, a], items[j, a]
                got += 1
        if s == 4:
            return got
        if got < 6:
            return 0
        ca, cb, h = np.zeros(3), np.zeros(3), np.zeros((3, 3))
        for i in range(got):
            for a in range(3):
                ca[a] += q[i, a] / got
                cb[a] += p[i, a] / got
        for i in range(got):
            for a in range(3):
                for b in range(3):
                    h[a, b] += (p[i, a] - cb[a]) * (q[i, b] - ca[b])
        u, sv, vt = np.linalg.svd(h)
        if sv[1] < 1e-3 * max(sv[0], 1e-9):
            return 0                            # a straight line leaves the turn open
        flip = np.sign(np.linalg.det(u) * np.linalg.det(vt))
        for a in range(3):
            for b in range(3):
                m[a, b] = vt[0, a] * u[b, 0] + vt[1, a] * u[b, 1] + flip * vt[2, a] * u[b, 2]
            m[a, 3] = ca[a] - m[a, 0] * cb[0] - m[a, 1] * cb[1] - m[a, 2] * cb[2]
    return 0


@inline
def _pierces(p, q, a, b, c, least):
    """How far the ends of the line p-q lie on either side of the triangle it passes through, or 0 when it misses."""
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    size = np.sqrt(nx * nx + ny * ny + nz * nz)
    if size < 1e-14:
        return 0.0
    dp = ((p[0] - a[0]) * nx + (p[1] - a[1]) * ny + (p[2] - a[2]) * nz) / size
    dq = ((q[0] - a[0]) * nx + (q[1] - a[1]) * ny + (q[2] - a[2]) * nz) / size
    if not (dp > least and dq < -least or dp < -least and dq > least):
        return 0.0
    t = dp / (dp - dq)
    x, y, z = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])
    for k in range(3):
        g, h = (a, b) if k == 0 else (b, c) if k == 1 else (c, a)
        ex, ey, ez = h[0] - g[0], h[1] - g[1], h[2] - g[2]
        wx, wy, wz = x - g[0], y - g[1], z - g[2]
        if (ey * wz - ez * wy) * nx + (ez * wx - ex * wz) * ny + (ex * wy - ey * wx) * nz <= 1e-9 * size * size:
            return 0.0
    return min(abs(dp), abs(dq))


@jit
def _meet(v, f, order, start, box, parts, least, i0, i1, out):
    """Pairs of triangles without a common corner of which one is pierced by an edge of the other."""
    stack, n = np.empty(128, np.int64), 0
    for i in range(i0, i1):
        a = f[i]
        lo0 = min(v[a[0], 0], v[a[1], 0], v[a[2], 0])
        lo1 = min(v[a[0], 1], v[a[1], 1], v[a[2], 1])
        lo2 = min(v[a[0], 2], v[a[1], 2], v[a[2], 2])
        hi0 = max(v[a[0], 0], v[a[1], 0], v[a[2], 0])
        hi1 = max(v[a[0], 1], v[a[1], 1], v[a[2], 1])
        hi2 = max(v[a[0], 2], v[a[1], 2], v[a[2], 2])
        top, stack[0] = 1, 1
        while top:
            top -= 1
            k = stack[top]
            if box[k, 0] > hi0 or box[k, 1] > hi1 or box[k, 2] > hi2 or box[k, 3] < lo0 or box[k, 4] < lo1 or box[k, 5] < lo2:
                continue
            if k < parts:
                stack[top], stack[top + 1] = 2 * k, 2 * k + 1
                top += 2
                continue
            for r in range(start[k - parts], start[k - parts + 1]):
                j = order[r]
                if j <= i:
                    continue
                b = f[j]
                if a[0] == b[0] or a[0] == b[1] or a[0] == b[2] or a[1] == b[0] or a[1] == b[1] or a[1] == b[2] \
                        or a[2] == b[0] or a[2] == b[1] or a[2] == b[2]:
                    continue
                hit = False
                for c in range(3):
                    if _pierces(v[a[c]], v[a[(c + 1) % 3]], v[b[0]], v[b[1]], v[b[2]], least) > 0 or \
                            _pierces(v[b[c]], v[b[(c + 1) % 3]], v[a[0]], v[a[1]], v[a[2]], least) > 0:
                        hit = True
                        break
                if hit:
                    if n < len(out):
                        out[n, 0], out[n, 1] = i, j
                    n += 1
    return n


def crossing_pairs(v, f, least: float = 1e-4) -> np.ndarray:
    """Pairs of triangles that pass through each other by more than `least` mm, (n,2)."""
    if len(f) < 2:
        return np.empty((0, 2), np.int64)
    v, f = np.ascontiguousarray(v, np.float64), np.ascontiguousarray(f, np.int64)
    t = v[f]
    lo, hi = t.min(1), t.max(1)
    lo, hi = np.nextafter(lo.astype(np.float32), np.float32(-np.inf)), np.nextafter(hi.astype(np.float32), np.float32(np.inf))
    order, start, box, parts = _tree(lo, hi)

    def some(span):
        size = 1024
        while True:
            out = np.empty((size, 2), np.int64)
            n = _meet(v, f, order, start, box, parts, least, *span, out)
            if n <= size:
                return out[:n]
            size = n
    return np.concatenate(shared(some, spans(len(f), 5000)))


class _Job:
    """A list of work that several threads take from, one item at a time."""
    def __init__(self, work, items):
        self.work, self.items, self.next, self.left = work, items, itertools.count(), len(items)
        self.out, self.error, self.lock, self.done = [None] * len(items), None, threading.Lock(), threading.Event()

    def help(self):
        while True:
            i = next(self.next)
            if i >= len(self.items):
                return
            try:
                if self.error is None:
                    self.out[i] = self.work(self.items[i])
            except BaseException as e:          # noqa: BLE001  it is raised again by the one who asked
                self.error = e
            with self.lock:
                self.left -= 1
                if not self.left:
                    self.done.set()


def _hand(job):
    try:
        job.help()
    finally:
        with _lock:
            _idle[0] += 1


def shared(work, items) -> list:
    """work(item) for all items, with the help of the threads that have nothing to do. The results keep their order.
    Whoever asks works along, so work that is shared out may share out work itself."""
    global _pool
    items = list(items)
    if len(items) < 2 or THREADS < 2:
        return [work(x) for x in items]
    job = _Job(work, items)
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(THREADS)
        n = max(min(len(items) - 1, _idle[0]), 0)
        _idle[0] -= n
        for _ in range(n):
            _pool.submit(_hand, job)
    job.help()
    job.done.wait()
    if job.error is not None:
        raise job.error
    return job.out


def set_threads(n: int):
    """Use at most n threads from the next list of work on. What comes out is the same with any number."""
    global THREADS, _pool
    with _lock:
        n = max(1, min(int(n), MOST))
        if n != THREADS:
            _idle[0] += n - THREADS             # threads at work now come back to the new count
            THREADS = n
            old, _pool = _pool, None
            if old is not None:
                old.shutdown(wait=False)


def spans(n: int, least: int):
    """Cut n items into pieces for shared(), none smaller than `least`. Always the same ones, so that sums come out the same."""
    k = max(1, min(60, n // least))
    cut = np.linspace(0, n, k + 1).astype(int)
    return list(zip(cut[:-1].tolist(), cut[1:].tolist()))
