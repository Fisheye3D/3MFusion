"""Nearest-surface and ray queries, using Open3D's Embree ray casting scene.

Only Open3D's compiled core is used. Its Python package also imports web
plotting tools that 3MFusion never calls, so those imports are satisfied with
empty modules when the real ones are not installed.
"""
from __future__ import annotations

import importlib.util
import sys
import types

import numpy as np
from scipy.spatial import cKDTree


def _load():
    fake = []
    for name in ("plotly", "dash", "flask", "nbformat"):
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = types.ModuleType(name)
            fake.append(name)
    if "plotly" in fake:
        for sub, attr in (("graph_objects", None), ("subplots", "make_subplots")):
            m = types.ModuleType("plotly." + sub)
            if attr:
                setattr(m, attr, None)
            sys.modules["plotly." + sub] = m
            setattr(sys.modules["plotly"], sub, m)
            fake.append("plotly." + sub)
    if "dash" in fake:
        for attr in ("html", "dcc", "Dash"):
            setattr(sys.modules["dash"], attr, None)
    if "open3d.ml" not in sys.modules:              # machine learning extras; older versions want scikit-learn for them
        sys.modules["open3d.ml"] = types.ModuleType("open3d.ml")
        fake.append("open3d.ml")
    try:
        import open3d
    finally:
        for name in fake:
            sys.modules.pop(name, None)
    return open3d


o3d = _load()
_T = o3d.core.Tensor
CHUNK = 2_000_000
RAYS = np.random.default_rng(42).normal(size=(11, 3)).astype(np.float32)
RAYS /= np.linalg.norm(RAYS, axis=1, keepdims=True)


class SurfaceIndex:
    """Fast queries against one triangle set. Coordinates are recentred so that
    the 32-bit floats used by Embree keep their precision far from the origin."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, compact: bool = False, normals=None):
        """compact: every vertex is used, so the faces can be taken as they are."""
        self.count = len(faces)
        if compact:
            v, inv = vertices, faces
        else:
            used, inv = np.unique(faces, return_inverse=True)
            v = vertices[used]
        self.origin = (v.min(0) + v.max(0)) / 2 if len(v) else np.zeros(3)
        self.v = v - self.origin
        self.f = inv.reshape(-1, 3)
        self._normals = normals
        self._scene = None

    @property
    def normals(self):
        if self._normals is None:
            n = np.cross(self.v[self.f[:, 1]] - self.v[self.f[:, 0]], self.v[self.f[:, 2]] - self.v[self.f[:, 0]])
            self._normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        return self._normals

    @property
    def scene(self):
        """Embree's search tree, built when it is first asked for: on millions of triangles that takes seconds."""
        if self._scene is None:
            s = o3d.t.geometry.RaycastingScene()
            if self.count:
                s.add_triangles(_T(self.v.astype(np.float32)), _T(self.f.astype(np.uint32)))
            self._scene = s
        return self._scene

    def closest(self, points: np.ndarray, exact: bool = True):
        """(distance, face index, closest point - query point).

        Without `exact` the answer keeps Embree's 32-bit precision, about a
        hundred-thousandth of the model size, and takes half the time."""
        n = len(points)
        if self.count == 0 or n == 0:
            return np.full(n, 1e9), np.zeros(n, np.int64), np.zeros((n, 3))
        fid = np.empty(n, np.int64)
        vec = np.empty((n, 3))
        for i in range(0, n, CHUNK):
            q = points[i:i + CHUNK] - self.origin
            r = self.scene.compute_closest_points(_T(q.astype(np.float32)))
            ids = r["primitive_ids"].numpy().astype(np.int64)
            fid[i:i + CHUNK] = ids
            coarse = r["points"].numpy().astype(np.float64) - q
            if not exact:
                vec[i:i + CHUNK] = coarse
                continue
            fine = _closest_on_triangles(q, self.v[self.f[ids]]) - q
            # On needle-thin triangles the double precision formula can lose to
            # Embree's own answer. Keep whichever point is closer.
            worse = np.einsum("ij,ij->i", fine, fine) > np.einsum("ij,ij->i", coarse, coarse) + 1e-7
            fine[worse] = coarse[worse]
            vec[i:i + CHUNK] = fine
        return np.sqrt(np.einsum("ij,ij->i", vec, vec)), fid, vec

    def largest_distance(self, points: np.ndarray, limit: int = 400) -> float:
        """The largest distance from any point to the surface.

        Embree's 32-bit search can miss a needle-thin triangle and report a
        distance that is too large. The worst points are therefore measured
        again against every nearby triangle in double precision. Points beyond
        `limit` keep the first figure, so the result is never too small.
        """
        d, _, _ = self.closest(points)
        tri = self.v[self.f]
        # The missed triangles are long ones, and one of them can spoil thousands
        # of points, so those are compared with all long triangles at once.
        bad = np.argsort(-d)[:5000]
        bad = bad[d[bad] > 1e-4]
        if len(bad):
            long = np.argsort(-np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(1))[:4000]
            for i in range(0, len(bad), 100):
                p = np.repeat(points[bad[i:i + 100]] - self.origin, len(long), 0)
                q = _closest_on_triangles(p, np.tile(tri[long], (len(p) // len(long), 1, 1)))
                e = np.linalg.norm(q - p, axis=1).reshape(-1, len(long)).min(1)
                d[bad[i:i + 100]] = np.minimum(d[bad[i:i + 100]], e)
        lo, hi = tri.min(1), tri.max(1)
        worst = 0.0
        for n, i in enumerate(np.argsort(-d)):
            if d[i] <= max(worst, 1e-5) or n >= limit:
                return max(worst, float(d[i]) if n >= limit else 0.0)
            p = points[i] - self.origin
            c = np.flatnonzero((lo <= p + d[i]).all(1) & (hi >= p - d[i]).all(1))
            if len(c) == 0:
                worst = max(worst, float(d[i]))
                continue
            q = _closest_on_triangles(np.broadcast_to(p, (len(c), 3)), tri[c])
            worst = max(worst, min(float(d[i]), float(np.linalg.norm(q - p, axis=1).min())))
        return worst

    def inside(self, points: np.ndarray, votes: int = 3) -> np.ndarray:
        """Whether each point is enclosed, by counting ray crossings.

        A ray through an edge or a flawed spot can miscount, and then every point
        behind that spot is wrong. So three rays must agree, and points where they
        do not get eight more. One vote is for rough work only."""
        out = np.empty(len(points), bool)
        for i in range(0, len(points), CHUNK):
            q = (points[i:i + CHUNK] - self.origin).astype(np.float32)
            if votes == 1:
                out[i:i + CHUNK] = self._odd(q, RAYS[0])
                continue
            n = sum(self._odd(q, d).astype(np.int8) for d in RAYS[:3])
            here = n == 3
            split = np.flatnonzero((n > 0) & (n < 3))
            if len(split):
                more = n[split] + sum(self._odd(q[split], d).astype(np.int8) for d in RAYS[3:])
                here[split] = more > len(RAYS) / 2
            out[i:i + CHUNK] = here
        return out

    def _odd(self, q, direction):
        rays = np.concatenate([q, np.broadcast_to(direction, q.shape)], axis=1)
        return self.scene.count_intersections(_T(rays)).numpy() % 2 == 1

    def cast(self, points: np.ndarray, direction: np.ndarray):
        """First hit along one direction, or one for each point: (distance or inf, face index or -1)."""
        t = np.empty(len(points))
        fid = np.empty(len(points), np.int64)
        d = np.asarray(direction, np.float32)
        for i in range(0, len(points), CHUNK):
            q = (points[i:i + CHUNK] - self.origin).astype(np.float32)
            r = self.scene.cast_rays(_T(np.concatenate([q, np.broadcast_to(d if d.ndim == 1 else d[i:i + CHUNK], q.shape)], axis=1)))
            t[i:i + CHUNK] = r["t_hit"].numpy()
            fid[i:i + CHUNK] = r["primitive_ids"].numpy().astype(np.int64)
        fid[~np.isfinite(t)] = -1
        return t, fid


class LineIndex:
    """Distance to a set of line segments, in double precision.

    Embree only knows triangles. Lines passed to it as flat triangles gave wrong
    distances on ARM processors, so the nearest pieces of the lines are found with
    a tree of their middles instead, and measured exactly."""

    def __init__(self, segments: np.ndarray):
        s = np.asarray(segments, float).reshape(-1, 2, 3)
        self.a, self.d = s[:, 0], s[:, 1] - s[:, 0]
        self.dd = np.maximum(np.einsum("ij,ij->i", self.d, self.d), 1e-300)
        self.count = len(s)
        if self.count == 0:
            return
        long = np.linalg.norm(self.d, axis=1)
        size = max(float(np.median(long)), float(long.sum()) / (4 * self.count + 20_000), 1e-9)
        k = np.maximum(np.ceil(long / size), 1).astype(np.int64)
        self.own = np.repeat(np.arange(self.count), k)
        at = (np.arange(len(self.own)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[self.own]
        self.half = float((long / k).max()) / 2
        self.tree = cKDTree(self.a[self.own] + at[:, None] * self.d[self.own])

    def closest(self, points: np.ndarray):
        """(distance, segment index, closest point - query point)."""
        p = np.asarray(points, float).reshape(-1, 3)
        n = len(p)
        dist, sid, vec = np.full(n, 1e9), np.zeros(n, np.int64), np.zeros((n, 3))
        if self.count == 0 or n == 0:
            return dist, sid, vec
        todo, k = np.arange(n), 8
        while len(todo):
            k = min(k, self.tree.n)
            again = []
            for i in range(0, len(todo), max(4_000_000 // k, 1)):
                j = todo[i:i + max(4_000_000 // k, 1)]
                far, near = self.tree.query(p[j], k=np.arange(1, k + 1), workers=-1)
                own = self.own[near]
                q = p[j][:, None] - self.a[own]
                t = np.clip(np.einsum("ijk,ijk->ij", q, self.d[own]) / self.dd[own], 0, 1)
                w = t[..., None] * self.d[own] - q
                e = np.einsum("ijk,ijk->ij", w, w)
                b = e.argmin(1)
                r = np.arange(len(j))
                dist[j], sid[j], vec[j] = np.sqrt(e[r, b]), own[r, b], w[r, b]
                again.append(j[far[:, -1] - self.half < dist[j]])      # a piece not looked at could still be closer
            if k == self.tree.n or k >= 512:                           # then the rest is as good as equally far
                break
            todo, k = np.concatenate(again), k * 4
        return dist, sid, vec


def _closest_on_triangles(p, tri):
    """Closest point on each paired triangle, in double precision (region tests
    by barycentric sign, after the classic formulation in computational geometry)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    n = np.cross(ab, ac)
    nn = dot(n, n)
    ap = p - a
    safe = np.where(nn > 0, nn, 1)
    w = dot(np.cross(ab, ap), n) / safe
    v = dot(np.cross(ap, ac), n) / safe
    best = a + v[:, None] * ab + w[:, None] * ac
    out = np.flatnonzero((nn <= 0) | (v < 0) | (w < 0) | (v + w > 1))
    if len(out):
        q = p[out]
        cand, dist = None, None
        for s, e in ((a[out], b[out]), (b[out], c[out]), (c[out], a[out])):
            d = e - s
            t = np.clip(dot(q - s, d) / np.maximum(dot(d, d), 1e-300), 0, 1)
            x = s + t[:, None] * d
            r = dot(q - x, q - x)
            if cand is None:
                cand, dist = x, r
            else:
                m = r < dist
                cand[m], dist[m] = x[m], r[m]
        best[out] = cand
    return best
