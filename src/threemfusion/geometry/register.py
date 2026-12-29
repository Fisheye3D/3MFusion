"""Find out where a loose part belongs by the shape of its mating surfaces.

Two surfaces that were one cut lie on each other and face opposite ways. The
search looks for the pose where most area does that and least volume overlaps:

1. every rotation in question is tried at every shift at once, by correlating
   the two surfaces' normals on a grid (a Fourier transform);
2. the best poses are refined on the real surfaces;
3. each is measured, and gets a confidence from what was measured.

Positions come out as 4x4 matrices. Nothing is ever scaled or deformed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field

import numpy as np
from scipy import fft
from scipy.ndimage import binary_erosion, distance_transform_edt, maximum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .seams import STEP, Outlines
from .implicit import Cancelled
from .contact import Field, Rim
from .nearest import SurfaceIndex

TOLERANCE = 0.35        # mm between two surfaces that still count as mated (print clearance)
BATCH = 12              # rotations handled in one step
FACING = -0.8           # cosine between normals that face each other


def sample(v, f, count: int, seed: int = 0):
    """Random points spread evenly over a surface: (points, normals, area per point)."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    a = np.linalg.norm(n, axis=1) / 2
    total = a.sum()
    if total <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    rng = np.random.default_rng(seed)
    pick = np.searchsorted(np.cumsum(a), (np.arange(count) + rng.random(count)) / count * total).clip(0, len(f) - 1)
    r = rng.random((count, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    t = v[f[pick]]
    p = t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0])
    return p, n[pick] / (2 * a[pick, None]), total / count


def creases(v, f, angle: float = 40.0, spacing: float = 0.5, limit: int = 20000):
    """Points along the sharp edges. A cut leaves one around its border."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    sharp = same[np.einsum("ij,ij->i", n[owner[same]], n[owner[same + 1]]) < np.cos(np.radians(angle))]
    a, b = v[e[sharp, 0]], v[e[sharp, 1]]
    k = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / spacing), 1).astype(int)
    if k.sum() == 0:
        return np.zeros((0, 3))
    i = np.repeat(np.arange(len(k)), k)
    t = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[i]
    p = a[i] + t[:, None] * (b - a)[i]
    if len(p) > limit:
        p = p[np.random.default_rng(0).choice(len(p), limit, replace=False)]
    return p


def cover(v, f, gap: float = 1.0):
    """Points so close together that every spot of the surface has one within `gap` mm."""
    t = v[f]
    m = np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / gap).astype(int)
    out = [t[m <= 1].mean(1)]
    for k in np.unique(m[m > 1]):
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        a, b = a[a + b <= k] / k, b[a + b <= k] / k
        out.append((np.stack([a, b, 1 - a - b], 1) @ t[m == k]).reshape(-1, 3))
    p = np.concatenate(out)
    _, i = np.unique(np.floor(p * 2).astype(np.int64) @ np.array([1 << 40, 1 << 20, 1]), return_index=True)
    return p[i]


def flats(v, f, least: float = 4.0, limit: int = 16):
    """The largest flat faces: [(area, normal, middle)]."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    a = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(2 * a[:, None], 1e-30)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    i, j = owner[same], owner[same + 1]
    # Slivers have no reliable direction, so they never keep a face from growing.
    level = (np.einsum("ij,ij->i", n[i], n[j]) > np.cos(np.radians(0.7))) | (np.minimum(a[i], a[j]) < 1e-5)
    _, of = connected_components(coo_matrix((np.ones(level.sum()), (i[level], j[level])), (len(f), len(f))), directed=False)
    size = np.bincount(of, a)
    out = []
    for k in np.argsort(-size):
        if size[k] < least or len(out) >= limit:
            break
        m = of == k
        mean = (n[m] * a[m, None]).sum(0) / size[k]
        if np.linalg.norm(mean) > 0.9995:           # else it is a gently curved face
            out.append((float(size[k]), mean / np.linalg.norm(mean), (v[f[m]].mean(1) * a[m, None]).sum(0) / size[k]))
    return out


class Piece:
    """One part, prepared once. Everything stays in the part's own coordinates."""

    def __init__(self, v, f):
        self.v, self.f = np.asarray(v, float), np.asarray(f)
        self.index = SurfaceIndex(self.v, self.f)
        c = self.index.v
        t = c[self.index.f]
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        self.area = float(np.linalg.norm(cross, axis=1).sum() / 2)
        self.volume = abs(float(np.einsum("ij,ij->i", t[:, 0], cross).sum() / 6))
        self.p, self.n, self.w = sample(self.v, self.f, int(np.clip(self.area * 5, 4000, 30000)))
        self.edges = creases(self.v, self.f)
        self.cover = cover(self.v, self.f)
        self.flats = flats(self.v, self.f)
        self.rim = Rim(self.v, self.f, self.index)
        self.lo, self.hi = (self.v.min(0), self.v.max(0)) if len(self.v) else (np.zeros(3), np.zeros(3))
        self._outline = None

    @property
    def outline(self) -> Outlines:
        if self._outline is None:
            self._outline = Outlines(self.v, self.f)
        return self._outline


def _move(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


class _Merged:
    """Several surfaces in one search tree, so that a query costs one call."""

    def __init__(self, items):
        self.v = np.concatenate([_move(m, i.v + i.origin) for i, m in items])
        start = np.cumsum([0] + [len(i.v) for i, _ in items[:-1]])
        self.f = np.concatenate([i.f + s for (i, _), s in zip(items, start)])
        self.normals = np.concatenate([i.normals @ m[:3, :3].T for i, m in items])
        self.index = SurfaceIndex(self.v, self.f, compact=True, normals=self.normals)


class Shape:
    """A rigid group of parts: pieces, each with its motion."""

    def __init__(self, pieces, motions=None):
        self.pieces, self.motions, self.back, self.box = [], [], [], []
        self.lo, self.hi, self.area = np.full(3, np.inf), np.full(3, -np.inf), 0.0
        self.p, self.n, self.edges, self.w = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        self.owner = np.zeros(0, int)               # which piece each point is on
        self._trees: list = []                      # (index, motion, back motion, lo, hi)
        pieces = list(pieces)
        for q, m in zip(pieces, [np.eye(4)] * len(pieces) if motions is None else motions):
            self.add(q, np.asarray(m, float))

    def add(self, q: Piece, m: np.ndarray):
        """Put one more piece into the group. Faces that mate inside it are taken."""
        c = _move(m, np.array([[x, y, z] for x in (q.lo[0], q.hi[0]) for y in (q.lo[1], q.hi[1]) for z in (q.lo[2], q.hi[2])]))
        p, n, e = _move(m, q.p), q.n @ m[:3, :3].T, _move(m, q.edges)
        tree = (q.index, m, np.linalg.inv(m), c.min(0), c.max(0))
        if self.pieces:
            free, keep = self._free(self._trees, p, n, e)
            mine, held = self._free([tree], self.p, self.n, self.edges)
            p, n, e = p[free], n[free], e[keep]
            self.p, self.n, self.w, self.edges, self.owner = self.p[mine], self.n[mine], self.w[mine], self.edges[held], self.owner[mine]
        self.p, self.n = np.concatenate([self.p, p]), np.concatenate([self.n, n])
        self.w, self.edges = np.concatenate([self.w, np.full(len(p), q.w)]), np.concatenate([self.edges, e])
        self.owner = np.concatenate([self.owner, np.full(len(p), len(self.pieces))])
        self.pieces.append(q)
        self.motions.append(m)
        self.back.append(tree[2])
        self.box.append(tree[3:])
        self._trees.append(tree)
        if len(self._trees) > 4:
            t = _Merged([(i, k) for i, k, *_ in self._trees])
            self._trees = [(t.index, np.eye(4), np.eye(4), t.v.min(0), t.v.max(0))]
        self.lo, self.hi = np.minimum(self.lo, tree[3]), np.maximum(self.hi, tree[4])
        self.centre = (self.lo + self.hi) / 2
        self.radius = float(np.linalg.norm(self.hi - self.lo) / 2)
        self.area += q.area
        self.tree = cKDTree(self.edges) if len(self.edges) else None
        self._field, self._fields, self._whole, self._lines, self._flats = None, {}, None, None, None

    def newest(self, start: int) -> "Shape":
        """The same group, but offering only the free surfaces of the pieces from `start` on."""
        return self.only(self.owner >= start)

    def only(self, i) -> "Shape":
        """The same group, but offering only some of its free surface points."""
        s = copy.copy(self)
        s.p, s.n, s.w, s.owner = self.p[i], self.n[i], self.w[i], self.owner[i]
        if len(s.p):                                # there is nothing to find anywhere else
            s.lo, s.hi = np.maximum(self.lo, s.p.min(0) - 4), np.minimum(self.hi, s.p.max(0) + 4)
        s._field, s._flats, s._whole = None, None, self._whole or self
        return s

    def field(self, h: float):
        """The distance grid with cells of about this size. A few sizes serve all parts."""
        if self._whole:                             # a copy that offers less, but the same parts are in the way
            return self._whole.field(h)
        k = round(2 * np.log2(h))
        if k not in self._fields:
            self._fields[k] = Field(self, 2 ** (k / 2))
        return self._fields[k]

    def around(self, point, reach: float) -> "Shape":
        """The same group, but offering only the free surfaces near a point."""
        s, i = copy.copy(self), ((self.p - point) ** 2).sum(1) < reach ** 2
        s.p, s.n, s.w, s.owner = self.p[i], self.n[i], self.w[i], self.owner[i]
        s.lo, s.hi = np.maximum(self.lo, point - reach), np.minimum(self.hi, point + reach)
        s.centre, s._field, s._flats, s._whole = (s.lo + s.hi) / 2, None, None, self._whole or self
        return s

    def lines(self):
        """The outlines of all faces: points, the face's normal, the direction, the normal of the face beyond, a search tree."""
        if self._whole:
            return self._whole.lines()
        if self._lines is None:
            x, n, t, o = [], [], [], []
            for q, m in zip(self.pieces, self.motions):
                a, r = q.outline, m[:3, :3].T
                x.append(_move(m, a.x))
                n.append(a.frame[:, :, 1] @ r)
                t.append(a.frame[:, :, 2] @ r)
                o.append(np.einsum("nij,nj->ni", a.frame[:, :, :2], a.out) @ r)
            of = np.repeat(np.arange(len(x)), [len(k) for k in x])
            x, n, t, o, plain = *(np.concatenate(k) for k in (x, n, t, o)), np.concatenate([q.outline.plain for q in self.pieces])
            if len(self.pieces) > 1 and len(x):
                # Two parts of the group whose faces lie side by side make one face. The seam between them is no outline of it.
                d, j = cKDTree(x).query(x, 8, distance_upper_bound=0.6, workers=-1)
                j = np.where(np.isfinite(d), j, 0)
                inner = (np.isfinite(d) & (of[j] != of[:, None]) & (np.einsum("ikj,ij->ik", n[j], n) > 0.9) & (np.einsum("ikj,ij->ik", t[j], t) < -0.7)).any(1)
                x, n, t, o, plain = x[~inner], n[~inner], t[~inner], o[~inner], plain[~inner]
            self._lines = x, n, t, o, cKDTree(x) if len(x) else None, plain
        return self._lines

    def flats(self):
        """The flat faces that are not taken yet, largest first."""
        if self._flats is None:
            self._flats = self._free_flats()
        return self._flats

    def _free_flats(self):
        out = [(a, m[:3, :3] @ n, _move(m, c)) for q, m in zip(self.pieces, self.motions) for a, n, c in q.flats]
        if not out or not len(self.p):
            return []
        near = cKDTree(self.p).query_ball_point([c for _, _, c in out], 2.0)
        free = [len(i) > 0 and bool((self.n[i] @ n > 0.95).any()) or a > 60 and _some(self, a, n, c) for i, (a, n, c) in zip(near, out)]
        return sorted((x for x, ok in zip(out, free) if ok), key=lambda x: -x[0])

    @staticmethod
    def _free(trees, p, n, e):
        d, fn, _ = _closest(trees, p, 2 * TOLERANCE)
        return (~((d < TOLERANCE) & (np.einsum("ij,ij->i", n, fn) < FACING)), _closest(trees, e, 2 * TOLERANCE)[0] > TOLERANCE)

    def closest(self, q, reach: float = 1e9):
        """(distance, normal there, closest point). Beyond `reach` the distance is only known to be larger."""
        if reach > 50 or len(q) < 2000:
            return _closest(self._trees, q, reach)
        # Most points are far from everything, and those cost the most time. A rough grid of distances sorts them out.
        i = np.flatnonzero(self._least(q) <= reach)
        d, n, p = np.full(len(q), 1e9), np.zeros((len(q), 3)), np.array(q, float)
        if len(i):
            d[i], n[i], p[i] = _closest(self._trees, q[i], reach)
        return d, n, p

    def _least(self, q):
        """A distance that the surface surely keeps from each point."""
        if self._field is None:
            c = max(1.0, float((self.hi - self.lo).max()) / 150)
            size = np.ceil((self.hi - self.lo) / c).astype(int) + 13
            start = self.lo - 6 * c
            free = np.ones(size, bool)
            for piece, m in zip(self.pieces, self.motions):
                i = np.clip(np.floor((_move(m, piece.cover) - start) / c).astype(int), 0, size - 1)
                free[i[:, 0], i[:, 1], i[:, 2]] = False
            self._field = (c, start, size, (distance_transform_edt(free) * c - 1.74 * c - 2.0).astype(np.float32))
        c, start, size, field = self._field
        i = np.floor((q - start) / c).astype(int)
        inner = ((i >= 0) & (i < size)).all(1)
        i = np.clip(i, 0, size - 1)
        # Outside the grid the point is at least six cells from the box; the nearest cell gives no more than that away.
        return np.where(inner, field[i[:, 0], i[:, 1], i[:, 2]], 0.0)

    def inside(self, q, votes: int = 3):
        out = np.zeros(len(q), bool)
        for piece, back, (lo, hi) in zip(self.pieces, self.back, self.box):
            i = np.flatnonzero(((q > lo) & (q < hi)).all(1) & ~out)
            if len(i):
                out[i] = piece.index.inside(_move(back, q[i]), votes)
        return out


def _closest(trees, q, reach):
    best = np.full(len(q), 1e9)
    normal, point = np.zeros((len(q), 3)), np.array(q, float)
    if len(trees) > 2 and len(q):               # the nearest part first, so that the others have few points left to answer for
        c = (q.min(0) + q.max(0)) / 2
        trees = sorted(trees, key=lambda t: float((np.maximum(np.maximum(t[3] - c, c - t[4]), 0) ** 2).sum()))
    for index, m, back, lo, hi in trees:
        r = np.minimum(best, reach)[:, None]
        i = np.flatnonzero(((q > lo - r) & (q < hi + r)).all(1))
        if len(i) == 0:
            continue
        local = _move(back, q[i])
        d, fid, vec = index.closest(local, exact=False)
        better = d < best[i]
        j = i[better]
        best[j] = d[better]
        normal[j] = index.normals[fid[better]] @ m[:3, :3].T
        point[j] = _move(m, (local + vec)[better])
    return best, normal, point


@dataclass
class Fit:
    """One measured pose of the moving shape."""
    matrix: np.ndarray
    area: float = 0.0           # mm2 of its surface that mates
    share: float = 0.0          # that area as a share of its whole surface
    overlap: float = 0.0        # mm3 inside the fixed shape beyond the tolerance
    gap: float = 0.0            # mean distance over the mated area
    fade: float = 0.0           # how much more would touch at twice the distance: 0 for faces made for each other
    lock: float = 0.0           # 1 when the mating faces keep the part from sliding, 0.5 for a flat contact or a corner
    seam: float = 0.0           # share of the mating border that meets a border of the other part
    flow: float = 0.0           # for a flat contact: how surely the outside runs on across its seam, from 0 to 1
    score: float = 0.0
    confidence: float = 0.0
    spread: float = 0.0         # how many ways the mating surface faces; 0 = one flat face
    notes: list = field(default_factory=list)


def rotations(n: int) -> np.ndarray:
    """n evenly spread rotations (super-Fibonacci spirals on the quaternion sphere)."""
    s = np.arange(n) + 0.5
    t, d = s / n, 2 * np.pi * s
    r, q = np.sqrt(t), np.sqrt(1 - t)
    a, b = d / np.sqrt(2), d / 1.533751168755204288
    return Rotation.from_quat(np.stack([r * np.sin(a), r * np.cos(a), q * np.sin(b), q * np.cos(b)], 1)).as_matrix()


def _splat(grid_shape, origin, h, p, w):
    """Spread weighted points over the 8 cells around each. w: (n,k) -> (k, grid)."""
    x = (p - origin) / h
    i = np.floor(x).astype(np.int64)
    ok = ((i >= 0) & (i + 1 < grid_shape)).all(1)
    if not ok.all():
        x, i, w = x[ok], i[ok], w[ok]
    out = np.zeros((w.shape[1], *grid_shape), np.float32)
    if len(i) == 0:
        return out
    t = x - i
    lo = i.min(0)
    box = i.max(0) + 2 - lo                     # only the cells that are touched
    i -= lo
    idx, k = [], []
    for c in range(8):
        o = np.array([c >> 2 & 1, c >> 1 & 1, c & 1])
        j = i + o
        idx.append((j[:, 0] * box[1] + j[:, 1]) * box[2] + j[:, 2])
        k.append(np.prod(np.where(o, t, 1 - t), axis=1))
    idx, k = np.concatenate(idx), np.concatenate(k)
    at = tuple(slice(a, a + n) for a, n in zip(lo, box))
    for d in range(w.shape[1]):
        out[d][at] = np.bincount(idx, np.tile(w[:, d], 8) * k, minlength=int(np.prod(box))).reshape(box)
    return out


def _splat_many(grid_shape, origin, h, p, w):
    """_splat for several clouds of the same size: (b,n,3) and (b,n,k) -> (b, k, grid)."""
    b, n, k = w.shape
    x = (p - np.asarray(origin, np.float32)) / np.float32(h)
    i = np.floor(x).astype(np.int64)
    t = x - i
    ok = ((i >= 0) & (i + 1 < grid_shape)).all(2).ravel()
    size = int(np.prod(grid_shape))
    unit = np.array([grid_shape[1] * grid_shape[2], grid_shape[2], 1])
    base = (i @ unit + np.arange(b)[:, None] * size).ravel()
    near = np.stack([1 - t, t]).reshape(2, -1, 3)
    out = np.zeros((k, b * size), np.float32)
    w = w.reshape(-1, k)
    at, how = [], []
    for c in range(8):
        o = (c >> 2 & 1, c >> 1 & 1, c & 1)
        at.append((base + int(np.dot(o, unit)))[ok])
        how.append((near[o[0], :, 0] * near[o[1], :, 1] * near[o[2], :, 2])[ok])
    at, how = np.concatenate(at), np.concatenate(how)
    for d in range(k):
        out[d] = np.bincount(at, np.tile(w[ok, d], 8) * how, minlength=b * size)
    return out.reshape(k, b, *grid_shape).swapaxes(0, 1)


def _interior(shape: Shape, h: float) -> np.ndarray:
    """Points on an h grid that lie at least about one cell deep inside."""
    ax = [np.arange(a + h / 2, b, h) for a, b in zip(shape.lo, shape.hi)]
    if min(map(len, ax)) < 3:
        return np.zeros((0, 3))
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    full = shape.inside(g.reshape(-1, 3), 1).reshape(g.shape[:3])
    return g[binary_erosion(full)]


def search(fixed: Shape, moving: Shape, rots: np.ndarray, keep: int = 24, cells: int = 128, cancelled=lambda: False,
           progress=lambda f: None, workers: int = 8):
    """The best coarse poses over all shifts: [(score, 4x4)], best first."""
    if len(rots) > 1000:
        # A look at a rougher grid drops most rotations at a fifth of the cost.
        best = _search(fixed, moving, rots, 0, cells, 1.7, cancelled, lambda f: progress(0.6 * f), workers)
        return _search(fixed, moving, rots[np.argsort(-best)[:400]], keep, cells, 1.0, cancelled,
                       lambda f: progress(0.6 + 0.4 * f), workers)
    return _search(fixed, moving, rots, keep, cells, 1.0, cancelled, progress, workers)


def _search(fixed, moving, rots, keep, cells, coarse, cancelled, progress, workers):
    """One pass. A coarse one only returns the best score of each rotation."""
    size = (fixed.hi - fixed.lo) + 2 * moving.radius
    h = max(moving.radius / 12, float(size.max()) / cells, 0.35) * coarse
    margin = 3
    shape = tuple(int(fft.next_fast_len(int(np.ceil(s / h)) + 2 * margin, real=True)) for s in size)
    origin = fixed.lo - moving.radius - margin * h
    sigma = 0.9 * h
    norm = np.sqrt(2 * np.pi) * sigma
    k = [2 * np.pi * fft.fftfreq(s, h) for s in shape[:2]] + [2 * np.pi * fft.rfftfreq(shape[2], h)]
    blur = np.exp(-0.5 * sigma ** 2 * (k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None] ** 2)).astype(np.float32)
    blur *= norm / h ** 3
    fa = fft.rfftn(_splat(shape, origin, h, fixed.p, fixed.n * fixed.w[:, None]), axes=(1, 2, 3), workers=workers)
    fa = np.conj(fa) * blur
    solid_a, solid_b = _interior(fixed, h), _interior(moving, h)
    occ = None
    if len(solid_a) and len(solid_b):
        occ = np.conj(fft.rfftn(_splat(shape, origin, h, solid_a, np.ones((len(solid_a), 1)))[0], workers=workers))
        occ *= h ** 3 / h              # one cell depth of overlap undoes the area it covers
    m = moving
    pick = np.random.default_rng(1).permutation(len(m.p))[:8000 if coarse == 1 else 2500]
    mp, mn, mw = m.p[pick] - m.centre, m.n[pick], m.w[pick] * len(m.p) / len(pick)
    sb = solid_b - m.centre if len(solid_b) else solid_b
    mass = 1.0
    if coarse > 1 and len(sb) > 3000:
        mass = len(sb) / 3000
        sb = sb[np.random.default_rng(2).permutation(len(sb))[:3000]]
    mid = origin + h * np.array([s // 2 for s in shape])
    found = []
    each = 6 if len(rots) > 20 else 60
    half = h * np.array([s // 2 for s in shape])

    def many(i):
        """The best score of some rotations at once: few large steps keep all processor cores busy."""
        if cancelled():
            raise Cancelled()
        turn = np.swapaxes(rots[i:i + BATCH], 1, 2).astype(np.float32)
        fb = fft.rfftn(_splat_many(shape, -half, h, mp @ turn, (mn @ turn) * mw[:, None]), axes=(2, 3, 4), overwrite_x=True)
        s = -np.einsum("kxyz,bkxyz->bxyz", fa, fb)
        if occ is not None:
            s -= occ * fft.rfftn(_splat_many(shape, -half, h, sb @ turn, np.full((len(turn), len(sb), 1), mass, np.float32))[:, 0], axes=(1, 2, 3))
        return fft.irfftn(s, shape, axes=(1, 2, 3), overwrite_x=True).reshape(len(turn), -1).max(1)

    if coarse > 1:
        mp, mn, mw, sb = (np.asarray(x, np.float32) for x in (mp, mn, mw, sb))
        fa = fa.astype(np.complex64)
        occ = occ if occ is None else occ.astype(np.complex64)
        todo, out = range(0, len(rots), BATCH), []
        with ThreadPoolExecutor(workers) as ex:
            for i, x in zip(todo, ex.map(many, todo)):
                out.append(x)
                progress((i + BATCH) / (len(rots) + BATCH))
        return np.concatenate(out)

    def one(i):
        if cancelled():
            raise Cancelled()
        r = rots[i]
        fb = fft.rfftn(_splat(shape, -half, h, mp @ r.T, (mn @ r.T) * mw[:, None]), axes=(1, 2, 3))
        s = -(fa * fb).sum(0)
        if occ is not None:
            s -= occ * fft.rfftn(_splat(shape, -half, h, sb @ r.T, np.full((len(sb), 1), mass))[0])
        c = fft.irfftn(s, shape)
        top = []
        flat = c.ravel()
        # peaks only, or one broad flat contact would hide all others
        cand = np.flatnonzero((c >= maximum_filter(c, 3, mode="wrap")).ravel() & (flat > 0))
        cand = cand[np.argsort(-flat[cand])[:200]]
        cand = cand[np.argsort(-flat[cand])]
        ijk = np.array(np.unravel_index(cand, shape)).T
        # c[lag] pairs fixed cell x with moving cell x + lag; both grids share `mid` as origin
        at = mid - np.where(ijk > np.array(shape) // 2, ijk - np.array(shape), ijk) * h
        while len(cand) and len(top) < each:
            top.append((float(flat[cand[0]]), at[0]))
            far = ((at - at[0]) ** 2).sum(1) > (2.5 * h) ** 2
            cand, at = cand[far], at[far]
        return [(s, i, t) for s, t in top]

    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, range(len(rots)))):
            found += r
            progress((i + 1) / len(rots))
    found.sort(key=lambda x: -x[0])
    out = []
    for s, i, t in found:
        m4 = np.eye(4)
        m4[:3, :3] = rots[i]
        m4[:3, 3] = t - rots[i] @ m.centre
        out.append((s, m4))
        if len(out) >= keep:
            break
    return out, h


def _some(shape, area, n, c) -> bool:
    """Whether a face with a hole in its middle still has free points around it."""
    q = shape.p - c
    return bool(((np.abs(q @ n) < 0.05) & (shape.n @ n > 0.99) & ((q ** 2).sum(1) < area)).any())


def end_to_end(fixed: Shape, moving: Shape, limit: int = 1200, step: float = 15.0) -> list:
    """Poses that put a flat face of one on a flat face of about the same size of the other, in every turn.
    A tapered plug tolerates hardly any tilt, so trying many rotations in all directions misses its sleeve."""
    pairs = [(min(a, b), n, c, k, e) for a, n, c in fixed.flats()[:24] for b, k, e in moving.flats()[:12] if 0.7 < a / b < 1.45]
    pairs.sort(key=lambda x: -x[0])
    out = []
    for _, n, c, k, e in pairs[:int(limit * step / 360)]:
        first = Rotation.align_vectors([-n], [k])[0]
        for t in np.arange(0, 360, step):
            m = np.eye(4)
            m[:3, :3] = (Rotation.from_rotvec(n * np.radians(t)) * first).as_matrix()
            m[:3, 3] = c - m[:3, :3] @ e
            out.append(m)
    return out


def _solve(p, d, n, w, centre, turn: bool):
    """Small motion that best moves points p by d along the directions n."""
    j = np.concatenate([np.cross(p - centre, n), n], 1) if turn else n
    a = (j * w[:, None]).T @ j
    a += np.eye(len(a)) * 1e-4 * max(np.trace(a) / len(a), 1e-12)
    x = np.linalg.solve(a, (j * w[:, None]).T @ d)
    m = np.eye(4)
    if turn:
        m[:3, :3] = Rotation.from_rotvec(np.clip(x[:3], -0.2, 0.2)).as_matrix()
        x = x[3:]
    m[:3, 3] = centre - m[:3, :3] @ centre + x
    return m


def refine(fixed: Shape, moving: Shape, matrix: np.ndarray, reach: float, turn: bool = True, steps: int = 40,
           points: int = 8000):
    """Settle the mating surfaces onto each other. Only facing surfaces pull;
    sharp borders pull towards each other, which places flat cuts."""
    pick = np.random.default_rng(2).permutation(len(moving.p))[:points]
    p0, n0, w0 = moving.p[pick], moving.n[pick], moving.w[pick]
    e0 = moving.edges[np.random.default_rng(3).permutation(len(moving.edges))[:3000]]
    tree = fixed.tree
    m = matrix.copy()
    every = p0, n0, w0, e0
    for s in range(steps):
        r = max(reach * (0.82 ** s), 0.25)
        if s % 6 == 0:                          # in between, points far from any contact are left out
            p0, n0, w0, e0 = every
        p, n = p0 @ m[:3, :3].T + m[:3, 3], n0 @ m[:3, :3].T
        near = ((p > fixed.lo - r) & (p < fixed.hi + r)).all(1)
        if near.sum() < 20:
            return m
        p, n, w = p[near], n[near], w0[near]
        d, fn, q = fixed.closest(p, r)
        hold = np.flatnonzero(near)[d < 1.6 * r + 0.3]
        p0, n0, w0 = p0[hold], n0[hold], w0[hold]
        ok = (d < r) & (np.einsum("ij,ij->i", n, fn) < -0.6)
        if ok.sum() < 12:
            return m
        p, fn, q, w = p[ok], fn[ok], q[ok], w[ok] * (1 - (d[ok] / r) ** 2) ** 2
        P, D, N, W = [p], [np.einsum("ij,ij->i", q - p, fn)], [fn], [w]
        if tree is not None and len(e0):
            e = e0 @ m[:3, :3].T + m[:3, 3]
            de, ie = tree.query(e, distance_upper_bound=1.6 * r + 0.3)
            hit = de < r
            e0 = e0[np.isfinite(de)]
            if hit.sum() > 10:
                e, t, we = e[hit], fixed.edges[ie[hit]], (1 - (de[hit] / r) ** 2) ** 2
                we *= 0.25 * w.sum() / max(we.sum(), 1e-9)
                for a in np.eye(3):
                    P.append(e)
                    D.append((t - e) @ a)
                    N.append(np.broadcast_to(a, e.shape))
                    W.append(we)
        P, D, N, W = np.concatenate(P), np.concatenate(D), np.concatenate(N), np.concatenate(W)
        step = _solve(P, D, N, W, p.mean(0), turn)
        m = step @ m
        if r <= 0.25 and np.abs(step - np.eye(4)).max() < 5e-5:
            break
    u, _, vt = np.linalg.svd(m[:3, :3])         # rounding must not turn into scaling
    m[:3, :3] = u @ vt
    return m


def _lock(n, w) -> float:
    """1 when the mating faces keep the part from sliding any way, less for a
    plain flat contact: two flat faces meet by chance, a relief hardly ever."""
    if len(n) < 4:
        return 0.5
    return 0.5 + 0.5 * min(float(np.linalg.eigvalsh((n * w[:, None]).T @ n / w.sum())[0]) / 0.02, 1.0)


def glance(fixed: Shape, moving: Shape, matrix: np.ndarray, points: int = 2500, tolerance: float = 1.0) -> float:
    """A quick score to sort roughly settled poses. measure() has the last word."""
    pick = np.random.default_rng(4).permutation(len(moving.p))[:points]
    p, n = _move(matrix, moving.p[pick]), moving.n[pick] @ matrix[:3, :3].T
    w = moving.w[pick] * len(moving.p) / len(pick)
    near = ((p > fixed.lo - tolerance) & (p < fixed.hi + tolerance)).all(1)
    if not near.any():
        return 0.0
    p, n, w = p[near], n[near], w[near]
    d, fn, _ = fixed.closest(p, 4 * tolerance)
    ok = (d < tolerance) & (np.einsum("ij,ij->i", n, fn) < FACING)
    deep = fixed.inside(p, 1) & (d > tolerance)
    return float((w[ok] * (1 - d[ok] / tolerance)).sum() * _lock(n[ok], w[ok]) - (w[deep] * np.minimum(d[deep], 4 * tolerance)).sum())


def swallowed(fixed: Shape, moving: Shape, matrix: np.ndarray, tolerance: float = TOLERANCE) -> float:
    """The overlap seen from the other side. A small part of `fixed` deep inside `moving` meets none
    of its surface, so measure() alone would not notice it."""
    back = np.linalg.inv(matrix)
    p = _move(back, fixed.p)
    near = np.flatnonzero(((p > moving.lo) & (p < moving.hi)).all(1))
    if len(near) == 0:
        return 0.0
    pick = near[np.random.default_rng(5).permutation(len(near))[:20000]]
    pick = pick[moving.inside(p[pick], 1)]
    pick = pick[moving.inside(p[pick])]
    if len(pick) == 0:
        return 0.0
    d = moving.closest(p[pick])[0]
    w = fixed.w[pick] * max(len(near) / 20000, 1.0)
    return float((w * d)[d > tolerance].sum())


def settle(fixed: Shape, moving: Shape, matrices, reach: float, steps: int, points: int, look_at: int, tolerance: float = 1.0):
    """refine() and glance() in a short form for many poses at once: (scores, matrices).

    All poses share every query, which keeps all processor cores busy."""
    m = np.array(matrices, float)
    k = len(m)
    if k == 0:
        return np.zeros(0), m
    pick = np.random.default_rng(2).permutation(len(moving.p))[:points]
    p0, n0, w0 = moving.p[pick], moving.n[pick], moving.w[pick]
    e0 = moving.edges[np.random.default_rng(3).permutation(len(moving.edges))[:points // 2]]
    tree = fixed.tree if len(e0) else None

    def look(p, r):
        """Distance, normal and nearest point for the points close enough to matter."""
        flat = p.reshape(-1, 3)
        near = np.flatnonzero(((flat > fixed.lo - r) & (flat < fixed.hi + r)).all(1))
        d, fn, q = np.full(len(flat), 1e9), np.zeros_like(flat), flat.copy()
        if len(near):
            d[near], fn[near], q[near] = fixed.closest(flat[near], r)
        return d.reshape(p.shape[:2]), fn.reshape(p.shape), q.reshape(p.shape)
    for s in range(steps):
        r = max(reach * (0.82 ** s), 0.25)
        turn = np.swapaxes(m[:, :3, :3], 1, 2)
        p, n = p0 @ turn + m[:, None, :3, 3], n0 @ turn
        d, fn, q = look(p, r)
        ok = (d < r) & (np.einsum("kij,kij->ki", n, fn) < -0.6)
        go = ok.sum(1) >= 12
        w = np.where(ok, w0 * (1 - np.minimum(d / r, 1) ** 2) ** 2, 0)
        c = (p * ok[..., None]).sum(1) / np.maximum(ok.sum(1), 1)[:, None]
        j = np.concatenate([np.cross(p - c[:, None], fn), fn], 2)
        jw = np.swapaxes(j * w[..., None], 1, 2)
        a, b = jw @ j, np.einsum("kin,kn->ki", jw, np.einsum("kij,kij->ki", q - p, fn))
        if tree is not None:
            e = e0 @ turn + m[:, None, :3, 3]
            de, ie = tree.query(e.reshape(-1, 3), distance_upper_bound=r, workers=-1)
            hit = np.isfinite(de)
            t = np.where(hit[:, None], fixed.edges[np.minimum(ie, len(fixed.edges) - 1)], 0).reshape(e.shape)
            hit = hit.reshape(k, -1)
            we = np.where(hit, (1 - np.minimum(de.reshape(k, -1) / r, 1) ** 2) ** 2, 0)
            we *= (0.25 * w.sum(1) / np.maximum(we.sum(1), 1e-9) * (hit.sum(1) > 10))[:, None]
            for axis in np.eye(3):
                j = np.concatenate([np.cross(e - c[:, None], axis), np.broadcast_to(axis, e.shape)], 2)
                jw = np.swapaxes(j * we[..., None], 1, 2)
                a += jw @ j
                b += np.einsum("kin,kn->ki", jw, (t - e) @ axis)
        a += np.eye(6) * np.maximum(1e-4 * np.trace(a, axis1=1, axis2=2) / 6, 1e-12)[:, None, None]
        x = np.linalg.solve(a, b[..., None])[..., 0] * go[:, None]
        rot = Rotation.from_rotvec(np.clip(x[:, :3], -0.2, 0.2)).as_matrix()
        m[:, :3, 3] = np.einsum("kij,kj->ki", rot, m[:, :3, 3] - c) + c + x[:, 3:]
        m[:, :3, :3] = rot @ m[:, :3, :3]
    u, _, vt = np.linalg.svd(m[:, :3, :3])
    m[:, :3, :3] = u @ vt
    pick = np.random.default_rng(4).permutation(len(moving.p))[:look_at]
    turn = np.swapaxes(m[:, :3, :3], 1, 2)
    p, n, w = moving.p[pick] @ turn + m[:, None, :3, 3], moving.n[pick] @ turn, moving.w[pick] * len(moving.p) / len(pick)
    d, fn, _ = look(p, 4 * tolerance)
    ok = (d < tolerance) & (np.einsum("kij,kij->ki", n, fn) < FACING)
    far = np.flatnonzero(((d > tolerance) & (p > fixed.lo).all(2) & (p < fixed.hi).all(2)).ravel())
    deep = np.zeros(d.size, bool)
    deep[far] = fixed.inside(p.reshape(-1, 3)[far], 1)
    deep = deep.reshape(d.shape)
    score = [(w[o] * (1 - x[o] / tolerance)).sum() * _lock(q[o], w[o]) - (w[z] * np.minimum(x[z], 4 * tolerance)).sum()
             for o, x, q, z in zip(ok, d, n, deep)]
    return np.array(score), m


def turns_freely(fixed: Shape, moving: Shape, matrix: np.ndarray) -> bool:
    """Whether the mating faces would let the part turn in place, as a ball in a
    cup does. Then the contact itself does not prove that the turn is right."""
    pick = np.random.default_rng(6).permutation(len(moving.p))[:4000]
    p, n, w = _move(matrix, moving.p[pick]), moving.n[pick] @ matrix[:3, :3].T, moving.w[pick]
    d, fn, _ = fixed.closest(p, 1.0)
    ok = (d < TOLERANCE) & (np.einsum("ij,ij->i", n, fn) < FACING)
    if ok.sum() < 6:
        return True
    p, n, w = p[ok], n[ok], w[ok] / w[ok].sum()
    p = p - w @ p
    p /= max(np.sqrt(w @ (p ** 2).sum(1)), 1e-9)
    j = np.concatenate([np.cross(p, n), n], 1)
    e, v = np.linalg.eigh((j * w[:, None]).T @ j)
    return bool((np.linalg.norm(v[:3, e < 0.004], axis=0) > 0.3).any())


def align_seam(fixed: Shape, moving: Shape, matrix, steps: int = 8):
    """Pull a flat contact into place by its outline alone, where the outside runs on across it. A flat face slides freely,
    and a border that belongs to something else must not drag it along."""
    x, n, t, o, tree, _ = fixed.lines()
    y0, k0, u0, p0, own, _ = moving.lines()
    m = matrix.copy()
    if tree is None or own is None:
        return m
    for s in range(steps):
        reach, r = max(1.2 * 0.7 ** s, 0.25), m[:3, :3].T
        y = _move(m, y0)
        near = np.flatnonzero(((y > fixed.lo - 1.5) & (y < fixed.hi + 1.5)).all(1))
        if len(near) < 20:
            return matrix
        y = y[near]
        d, j = tree.query(y, distance_upper_bound=reach)
        hit = np.flatnonzero(np.isfinite(d))
        i, j = near[hit], j[hit]
        ok = (np.einsum("ij,ij->i", n[j], k0[i] @ r) < -0.9) & (np.einsum("ij,ij->i", t[j], u0[i] @ r) < -0.7) & (np.einsum("ij,ij->i", o[j], p0[i] @ r) > np.cos(np.radians(12)))
        if ok.sum() < 20:
            return matrix
        a, b, face, along, w = y[hit][ok], x[j[ok]], n[j[ok]], t[j[ok]], (1 - (d[hit][ok] / reach) ** 2) ** 2
        side = np.cross(face, along)
        off = b - a
        m = _solve(np.concatenate([a, a]), np.concatenate([np.einsum("ij,ij->i", off, face), np.einsum("ij,ij->i", off, side)]),
                   np.concatenate([face, side]), np.concatenate([w, w]), a.mean(0), True) @ m
    u, _, vt = np.linalg.svd(m[:3, :3])
    m[:3, :3] = u @ vt
    return m


def _runs_on(a: Shape, b: Shape, m) -> tuple[float, float]:
    """Where the outlines of b's faces lie on a: the share of them where the surface beyond the outline goes on over a without
    a bend, and its length in mm. This also works where one side has no edge, because the cut runs out in a shallow angle."""
    x, n, t, o, _, plain = b.lines()
    if not len(x):
        return 0.0, 0.0
    r = m[:3, :3].T
    y = _move(m, x)
    g = ((y > a.lo - 1) & (y < a.hi + 1)).all(1)
    y, n, t, o, plain = y[g], n[g] @ r, t[g] @ r, o[g] @ r, plain[g]
    if len(y) < 8:
        return 0.0, 0.0
    d, k, _ = a.closest(y + 0.8 * np.cross(n, t), 1.0)      # a little inside the face: does it touch there?
    on = (d < 0.35) & (np.einsum("ij,ij->i", k, n) < FACING)
    if on.sum() < 8:
        return 0.0, 0.0
    y, n, o, plain = y[on], n[on], o[on], plain[on]
    way = np.cross(o, t[on])
    way *= np.sign(np.einsum("ij,ij->i", way, n))[:, None]
    d, k, _ = a.closest(y + 0.8 * way, 1.0)
    ok = (d < 0.3) & (np.einsum("ij,ij->i", k, o) > np.cos(np.radians(12)))
    return float(ok.mean()), float((ok & ~plain).sum()) * STEP


def _flow(fixed: Shape, moving: Shape, matrix, seam: float) -> float:
    """How surely a seam is one that a cut left. The outlines of both faces then run together to a hair, and the outside of the
    model runs on across them without a bend. Faces that only happen to have a similar outline bend there."""
    x, n, t, o, tree, _ = fixed.lines()
    y, k, u, p, own, plain = moving.lines()
    if tree is None or own is None:
        return 0.0
    y = _move(matrix, y)
    near = np.flatnonzero(((y > fixed.lo - 1) & (y < fixed.hi + 1)).all(1))
    if len(near) < 8:
        return 0.0
    r = matrix[:3, :3].T
    y, k, u, p = y[near], k[near] @ r, u[near] @ r, p[near] @ r
    d, j = tree.query(y, 6, distance_upper_bound=0.6)
    hit = np.isfinite(d)
    j = np.where(hit, j, 0)
    ok = hit & (np.einsum("ikj,ij->ik", n[j], k) < -0.9) & (np.einsum("ikj,ij->ik", t[j], u) < -0.7)
    row = np.flatnonzero(ok.any(1))
    if len(row) < 8:
        return 0.0
    first = ok[row].argmax(1)
    d, j = d[row, first], j[row, first]
    close = d < 0.2
    smooth = close & (np.einsum("ij,ij->i", o[j], p[row]) > np.cos(np.radians(5)))
    length = (smooth & ~plain[near[row]]).sum() * STEP
    share = smooth.mean() * min(max((seam - 0.3) / 0.4, 0), 1)
    whole = min(max((seam - 0.85) / 0.1, 0), 1) * min(max((close.mean() - 0.92) / 0.05, 0), 1)      # a lid need not be flush with its box
    exact = min(max((share - 0.4) / 0.4, 0), 1) * min(length / 20, 1)
    one, other = _runs_on(fixed, moving, matrix), _runs_on(moving, fixed, np.linalg.inv(matrix))
    runs = min(max((max(one[0], other[0]) - 0.5) / 0.3, 0), 1) * min(max(one[1], other[1]) / 20, 1)
    return float(max(0.85 * runs + 0.15 * exact, 0.9 * whole))


def measure(fixed: Shape, moving: Shape, matrix: np.ndarray, tolerance: float = TOLERANCE) -> Fit:
    p, n = moving.p @ matrix[:3, :3].T + matrix[:3, 3], moving.n @ matrix[:3, :3].T
    r = Fit(matrix)
    near = ((p > fixed.lo - 1) & (p < fixed.hi + 1)).all(1)
    if not near.any():
        return r
    d, fn, _ = fixed.closest(p[near], 3.0)
    face = np.einsum("ij,ij->i", n[near], fn)
    ok = (d < tolerance) & (face < FACING)
    w = moving.w[near]
    r.area = float(w[ok].sum())
    r.fade = float(w[(d < 2 * tolerance) & (face < FACING)].sum() / max(r.area, 1e-9)) - 1
    r.share = r.area / max(moving.area, 1e-9)
    r.gap = float(np.average(d[ok], weights=w[ok])) if ok.any() else 0.0
    if ok.sum() > 3:
        e = np.linalg.eigvalsh((n[near][ok] * w[ok, None]).T @ n[near][ok] / w[ok].sum())
        r.spread = float(1 - e[-1])
    inside = np.flatnonzero(d > tolerance)
    inside = inside[fixed.inside(p[near][inside], 1)]       # one ray sorts out nearly all, three decide on the rest
    inside = inside[fixed.inside(p[near][inside])]
    deep = inside[d[inside] > 2.9]
    d[deep] = fixed.closest(p[near][deep])[0]
    r.overlap = float((w[inside] * d[inside]).sum())        # skin under the surface: a close upper guess of volume
    if len(moving.edges) and len(fixed.edges) and ok.any():
        e = moving.edges @ matrix[:3, :3].T + matrix[:3, 3]
        q = cKDTree(p[near][ok]).query(e, distance_upper_bound=1.0)[0]
        rim = e[np.isfinite(q)]
        if len(rim) > 10:
            r.seam = float((fixed.tree.query(rim)[0] < 0.5).mean())
    r.lock = _lock(n[near][ok], w[ok])
    # A flat face lies on any other flat face, so there the outline has to tell, and a large area says little.
    flat = min(max((0.75 - r.lock) / 0.2, 0), 1)
    if flat and r.area > 0:
        # With damaged edges only the rough outline is left, which is worth a guess.
        r.flow = max(_flow(fixed, moving, matrix, r.seam), 0.6 * min(max((r.seam - 0.8) / 0.15, 0), 1) * min(r.area / 1000, 1))
    edge = (1 - flat) * (0.4 + 0.6 * min(r.seam / 0.5, 1)) + flat * (0.1 + 0.9 * r.flow)
    r.score = r.area * edge * r.lock - 3 * r.overlap
    return r
