"""Give parts room, without touching what can be seen.

Three rules hold for every change made here:
  * material is only taken from surfaces that are covered in the finished
    assembly, and never within GUARD of a surface that can be seen;
  * a change that would split a part, thin a wall too far, or alter any view of
    the assembly from outside is refused, with the reason;
  * the input parts are never changed. A new part is returned next to a record
    of what was removed, and the caller keeps the original.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from ..model import Part
from .carve import carve
from .implicit import isosurface
from .insertion import Paths
from .nearest import SurfaceIndex
from .register import Shape, _move, rotations, sample
from .solid import NotSolid, make_solid, shells

GUARD = 0.6             # mm kept untouched next to every visible surface
MIN_WALL = 0.8          # mm, thinner walls than this do not print well
PRESETS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


@dataclass
class Record:
    """What one change did to one part."""
    row: int
    part: str
    mode: str
    accepted: bool = False
    reason: str = ""
    clearance: float = 0.0
    volume_before: float = 0.0
    volume_after: float = 0.0
    removed: float = 0.0
    location: tuple = ()
    min_wall: float | None = None               # beside the new surfaces, None = not measurable
    outside_change: float | None = None         # mm, largest change seen from outside
    outside_same: bool | None = None
    path_free: bool | None = None
    direction: tuple = ()
    new_faces: np.ndarray | None = None         # centres of the new surfaces, for the display

    def text(self) -> str:
        if not self.accepted:
            return "%s: not changed. %s" % (self.part, self.reason)
        s = "%s: %.2f mm³ of %.1f mm³ removed (%.2f %%) near (%.1f, %.1f, %.1f)." % (
            self.part, self.removed, self.volume_before, 100 * self.removed / max(self.volume_before, 1e-9), *self.location)
        s += " The outside of the assembly is unchanged." if self.outside_same else ""
        if self.min_wall is not None:
            s += " Thinnest wall beside the change: %.2f mm." % self.min_wall
        if self.path_free is not None:
            s += " The part can now be inserted." if self.path_free else " The way in is still blocked."
        return s


class Outside:
    """The assembly as seen from all around."""

    def __init__(self, parts, motions, views: int = 26, size: int = 260):
        self.shape = _scene(parts, motions)
        self.dirs = rotations(views)[:, :, 2]
        self.size = size
        self.centre, self.radius = (self.shape.lo + self.shape.hi) / 2, float(np.linalg.norm(self.shape.hi - self.shape.lo) / 2)
        self.before = self.views(self.shape)

    def views(self, shape):
        out = []
        g = (np.arange(self.size) + 0.5) / self.size * 2 - 1
        a, b = np.meshgrid(g, g, indexing="ij")
        for d in self.dirs:
            u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(d, u)
            o = self.centre - d * 1.2 * self.radius + self.radius * (a[..., None] * u + b[..., None] * v)
            t, _ = shape.index.cast(o.reshape(-1, 3), d)
            out.append(np.where(np.isfinite(t), t, 0).reshape(self.size, self.size))
        return np.array(out)

    def compare(self, parts, motions, tolerance: float = 0.03) -> tuple[bool, float]:
        """(unchanged, largest change in mm). A lone pixel can look down a
        hair-thin seam, so only changes of two neighbouring pixels count."""
        after = self.views(_scene(parts, motions))
        d = np.abs(after - self.before)
        near = np.maximum.reduce([np.roll(d, s, a) for a in (1, 2) for s in (1, -1)])
        d = np.minimum(d, near)
        return bool(d.max() <= tolerance), float(d.max())

    def visible(self, p, n) -> np.ndarray:
        """Which surface points can be seen from outside."""
        out = np.zeros(len(p), bool)
        start = p + 0.05 * n
        for d in _BALL:
            i = np.flatnonzero(~out & (n @ d > 0.05))
            if len(i):
                out[i] = ~np.isfinite(self.shape.index.cast(start[i], d)[0])
        return out


_BALL = rotations(90)[:, :, 2]


class _Scene:
    def __init__(self, v, f):
        self.index = SurfaceIndex(v, f, compact=True)
        self.lo, self.hi = v.min(0), v.max(0)


def _scene(parts, motions) -> _Scene:
    vs, fs, n = [], [], 0
    for i, m in motions.items():
        vs.append(_move(m, parts[i].vertices))
        fs.append(parts[i].faces + n)
        n += len(parts[i].vertices)
    return _Scene(np.concatenate(vs), np.concatenate(fs))


class _Sweep:
    """The space a body passes through when it leaves along d, grown by a margin.

    Seen along d, that is everything above the lowest point of the body in each
    column, so a height map describes it."""

    def __init__(self, bodies, d, margin: float, lo, hi):
        self.d = d = np.asarray(d, float) / np.linalg.norm(d)
        u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        self.axes = np.array([u, np.cross(d, u), d])
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ self.axes.T
        self.a, b = c[:, :2].min(0) - 1 - margin, c[:, :2].max(0) + 1 + margin
        self.h = h = max(0.1, float(np.prod(b - self.a) / 1_500_000) ** 0.5)
        n = np.ceil((b - self.a) / h).astype(int) + 1
        g = np.stack(np.meshgrid(*(self.a[k] + h * np.arange(n[k]) for k in (0, 1)), indexing="ij"), -1).reshape(-1, 2)
        low = np.full(len(g), np.inf)
        start = min(float((_corners(s) @ d).min()) for s, _ in bodies) - 1
        o = np.c_[g, np.full(len(g), start)] @ self.axes
        for shape, (m, back) in bodies:
            t, _ = shape.index.cast(_move(back, o), back[:3, :3] @ d)
            low = np.minimum(low, start + t)
        low = low.reshape(n)
        k = int(np.ceil(margin / h))
        if k:
            y, x = np.mgrid[-k:k + 1, -k:k + 1]
            low = minimum_filter(low, footprint=x * x + y * y <= (margin / h) ** 2 + 1, mode="constant", cval=np.inf)
        miss = ~np.isfinite(low)
        self.empty = bool(miss.all())
        if self.empty:
            return
        self.edge = (distance_transform_edt(miss) - distance_transform_edt(~miss)) * h
        near = distance_transform_edt(miss, return_distances=False, return_indices=True)
        self.low = low[tuple(near)] - margin

        self._range: dict = {}

    def bounds(self, p, r):
        """Lowest and highest value field() can take within r of each point."""
        if r not in self._range:
            k = 2 * int(np.ceil(r / self.h)) + 3
            self._range[r] = minimum_filter(self.low, k, mode="nearest"), maximum_filter(self.low, k, mode="nearest")
        q = p @ self.axes.T
        ij = np.clip(np.round((q[:, :2] - self.a) / self.h).astype(int), 0, np.array(self.low.shape) - 1)
        e = self.edge[ij[:, 0], ij[:, 1]]
        a, b = (x[ij[:, 0], ij[:, 1]] - q[:, 2] for x in self._range[r])
        return np.maximum(a - r, e - r - self.h), np.maximum(b + r, e + r + self.h)

    def field(self, p):
        """Negative inside the swept space."""
        q = p @ self.axes.T
        at = ((q[:, :2] - self.a) / self.h).T
        return np.maximum(map_coordinates(self.low, at, order=1, mode="nearest") - q[:, 2],
                          map_coordinates(self.edge, at, order=1, mode="nearest"))


def _corners(s):
    lo, hi = s.box
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class _Body:
    def __init__(self, piece, m):
        self.index = piece.index
        c = _move(m, np.array([[x, y, z] for x in (piece.lo[0], piece.hi[0]) for y in (piece.lo[1], piece.hi[1]) for z in (piece.lo[2], piece.hi[2])]))
        self.box = c.min(0), c.max(0)


class Workshop:
    """All changes to one assembly. `parts` holds the current state."""

    def __init__(self, parts, motions: dict, cancelled=lambda: False):
        self.parts = list(parts)
        self.motions = {i: np.asarray(m, float) for i, m in motions.items()}
        self.cancelled = cancelled
        self.outside = Outside(self.parts, self.motions)

    def _seen(self, i, lo, hi):
        """Distance function to the visible surface of part i inside a box."""
        p = self.parts[i]
        v = _move(self.motions[i], p.vertices)
        t = v[p.faces]
        near = ((t.max(1) > lo - 3) & (t.min(1) < hi + 3)).all(1)
        if not near.any():
            return lambda q: np.full(len(q), 1e9)
        f = p.faces[near]
        area = np.linalg.norm(np.cross(t[near][:, 1] - t[near][:, 0], t[near][:, 2] - t[near][:, 0]), axis=1).sum() / 2
        s, n, _ = sample(v, f, int(np.clip(area * 16, 20000, 400000)))
        s = s[self.outside.visible(s, n)]
        if len(s) == 0:
            return lambda q: np.full(len(q), 1e9)
        tree = cKDTree(s)
        return lambda q: tree.query(q, workers=-1)[0]

    def _cut(self, i, fld, lo, hi, rec: Record, lipschitz=None, cells=None):
        """Take {fld < 0} out of part i, and check the result."""
        part, m = self.parts[i], self.motions[i]
        size = np.maximum(hi - lo, 0.1)
        h = max(0.2, float(size.max()) / 400)

        def check():
            if self.cancelled():
                from .register import Cancelled
                raise Cancelled()
        box = lambda q: np.maximum(lo - q, q - hi).max(1)
        v, f = isosurface(lambda q: np.maximum(fld(q), box(q)), lo, hi, h, lipschitz, cell_filter=cells, bisect=4, check=check)
        if len(f) == 0:
            rec.reason = "There is nothing hidden to remove here."
            return None
        back = np.linalg.inv(m)
        try:
            before = make_solid(part.vertices, part.faces)[0]
            new, _ = carve(part, [Part("relief", _move(back, v), f)])
            after = make_solid(new.vertices, new.faces)[0]
        except NotSolid:
            rec.reason = "The part is not a closed solid, so nothing can be cut from it safely. Repair it first."
            return None
        except ValueError as e:
            rec.reason = "The cut is not possible: %s." % e
            return None
        rec.volume_before, rec.volume_after = before.volume(), after.volume()
        rec.removed = rec.volume_before - rec.volume_after
        if rec.removed < 1e-3:
            rec.reason = "There is nothing hidden to remove here."
            return None
        if shells(new.faces, len(new.vertices))[0] > shells(part.faces, len(part.vertices))[0]:
            keep = _drop_dust(new, part)
            if keep is None:
                rec.reason = "The cut would break the part into pieces."
                return None
            new = keep
        # new surfaces: not on the old one
        p, n, _ = sample(new.vertices, new.faces, 60000)
        d = SurfaceIndex(part.vertices, part.faces).closest(p, exact=False)[0]
        fresh = d > 0.01
        if fresh.any():
            p, n = p[fresh], n[fresh]
            rec.new_faces = _move(m, p[:: max(len(p) // 4000, 1)])
            rec.location = tuple(map(float, _move(m, p).mean(0)))
            t = SurfaceIndex(new.vertices, new.faces)
            wall = np.array([t.cast(p[k:k + 1] - 1e-3 * n[k], -n[k])[0][0] for k in range(0, len(p), max(len(p) // 1500, 1))])
            wall = wall[np.isfinite(wall)]
            rec.min_wall = float(np.percentile(wall, 1)) if len(wall) else None
        else:
            rec.location = tuple(map(float, (lo + hi) / 2))
        trial = list(self.parts)
        trial[i] = new
        rec.outside_same, rec.outside_change = self.outside.compare(trial, self.motions)
        if not rec.outside_same:
            rec.reason = "It would change the visible outside by %.2f mm." % rec.outside_change
            return None
        return new

    # -- hidden interference relief ----------------------------------------
    def relieve(self, rows, rest, d, clearance: float = 0.15, progress=lambda f, m="": None):
        """Open a hidden way so that `rows` can leave along d past `rest`.
        Returns (new parts by row, records). An empty dict means refused."""
        d = np.asarray(d, float) / np.linalg.norm(d)
        paths = Paths(self.parts, {k: self.motions[k] for k in [*rows, *rest]}, cancelled=self.cancelled)
        hit = {j: sum(paths.blocked(i, j, d)[0] for i in rows) for j in rest}
        hit = [j for j, a in hit.items() if a > 0.05 * max(paths.limit(rows), 1e-9)]
        if not hit:
            return {}, []
        options = []
        for k, (movers, targets, way) in enumerate(((rows, hit, d), (hit, rows, -d))):
            progress(0.1 + 0.4 * k, "Trying to give room in " + ("the parts around it" if k == 0 else "the part itself"))
            bodies = [(_Body(paths.piece[i], self.motions[i]), (self.motions[i], paths.back[i])) for i in movers]
            new, recs = {}, []
            for j in targets:
                lo, hi = paths.box[j]
                rec = Record(j, self.parts[j].name, "Hidden interference relief", clearance=clearance, direction=tuple(way))
                recs.append(rec)
                sweep = _Sweep(bodies, way, clearance, lo, hi)
                if sweep.empty:
                    continue
                seen = self._seen(j, lo, hi)
                # only the part of the box where the sweep really meets the target
                pts = paths.pts[j]
                q = np.concatenate([pts, *[pts - s * paths.nrm[j] for s in (0.5, 1.5, 4)]])
                q = q[sweep.field(q) < 0.3]
                if len(q) == 0:
                    continue
                a, b = np.maximum(q.min(0) - 1.0, lo - 0.3), np.minimum(q.max(0) + 1.0, hi + 0.3)

                def cells(c, r):
                    low, high = sweep.bounds(c, r)
                    out = np.maximum(a - c, c - b).max(1)
                    k = (low <= 0) & (out <= r)
                    g = GUARD - seen(c[k])
                    k[k] = (g <= r) & (np.maximum.reduce([high[k], g + r, out[k] + r]) >= 0)
                    return k
                part = self._cut(j, lambda x: _guarded(sweep.field(x), seen, x), a, b, rec, cells=cells)
                if part is not None:
                    new[j] = part
            if new:
                trial = list(self.parts)
                for j, p in new.items():
                    trial[j] = p
                after = Paths(trial, {k: self.motions[k] for k in [*rows, *rest]}, cancelled=self.cancelled)
                left = sum(after.blocked(i, j, d)[0] for i in rows for j in rest)
                free = left <= after.limit(rows)
                for r in recs:
                    r.path_free = free
                    r.accepted = r.row in new and free
                    if r.row in new and not free:
                        r.reason = "The part would still be held by surfaces that can be seen, so cutting here would not help."
                thin = [r for r in recs if r.accepted and r.min_wall is not None and r.min_wall < MIN_WALL / 2]
                for r in thin:
                    r.accepted, r.reason = False, "A wall of only %.2f mm would remain." % r.min_wall
                if free and not thin:
                    options.append((sum(r.removed for r in recs if r.accepted), new, [r for r in recs if r.accepted]))
                    continue
            options.append((np.inf, {}, recs))
        cost, new, recs = min(options, key=lambda o: o[0])
        if not np.isfinite(cost):
            recs = [r for o in options for r in o[2] if r.reason]
        progress(1.0, "")
        return new, recs

    # -- surface clearance --------------------------------------------------
    def clearance(self, row, rest, faces: float, walls: float | None = None, d=None, progress=lambda f, m="": None):
        """Set part `row` back from the hidden faces it shares with `rest`.
        faces: gap between faces that meet head on; walls: gap along walls that
        slide past each other (pegs, plugs), told apart by the insertion direction d.
        The gap runs out to nothing just before it could be seen."""
        walls = faces if walls is None else walls
        top = max(faces, walls)
        rec = Record(row, self.parts[row].name, "Surface clearance", clearance=top, direction=tuple(d) if d is not None else ())
        paths = Paths(self.parts, {k: self.motions[k] for k in [row, *rest]}, cancelled=self.cancelled)
        near = [j for j in rest if paths._near(row, j) and len(paths.touching(row, j))]
        if not near:
            rec.reason = "It touches no other part."
            return {}, [rec]
        shape = Shape([paths.piece[j] for j in near], [self.motions[j] for j in near])
        lo, hi = np.maximum(paths.box[row][0] - 0.5, shape.lo - 1), np.minimum(paths.box[row][1] + 0.5, shape.hi + 1)
        seen = self._seen(row, lo, hi)
        other = [self._seen(j, lo, hi) for j in near]
        d = None if d is None else np.asarray(d, float) / np.linalg.norm(d)
        kinds = []
        if d is not None and walls != faces:
            v = [_move(self.motions[j], self.parts[j].vertices) for j in near]
            f = np.concatenate([self.parts[j].faces + sum(len(x) for x in v[:k]) for k, j in enumerate(near)])
            v = np.concatenate(v)
            n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            flat = np.abs(n @ d) > 0.5 * np.linalg.norm(n, axis=1)
            kinds = [(SurfaceIndex(v, f[k], compact=True), gap) for k, gap in ((flat, faces), (~flat, walls)) if k.any()]

        def fld(x):
            dist = shape.closest(x)[0]
            c = np.full(len(x), top)
            if kinds:                       # the nearer to its own limit counts
                each = np.array([t.closest(x, exact=False)[0] - gap for t, gap in kinds])
                c = dist - each.min(0)
            dist = np.where(shape.inside(x), -dist, dist)
            out = dist - c
            k = np.flatnonzero(np.abs(dist) < 4 * top + 1)
            depth = np.minimum.reduce([seen(x[k])] + [o(x[k]) for o in other])
            fade = np.clip((depth - 0.3) / 1.0, 0, 1)
            out[k] = np.where(fade > 0, dist[k] - c[k] * fade, np.maximum(dist[k], 0) + 0.02)
            return out
        progress(0.3, "Shaping the gap")
        new = self._cut(row, fld, lo, hi, rec, lipschitz=1.8)
        if new is None:
            return {}, [rec]
        rec.accepted = True
        return {row: new}, [rec]


def _guarded(f, seen, x):
    k = np.flatnonzero(f < 0.5)
    if len(k):
        f = f.copy()
        f[k] = np.maximum(f[k], GUARD - seen(x[k]))
    return f


def _drop_dust(new: Part, old: Part):
    """Undo a split that only left crumbs. Returns None for a real break."""
    from dataclasses import replace
    n, lab = shells(new.faces, len(new.vertices))
    want = shells(old.faces, len(old.vertices))[0]
    t = new.vertices[new.faces]
    vol = np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6, minlength=n)
    order = np.argsort(-np.abs(vol))
    crumbs = order[want:]
    # A crumb is only dropped when it was cut loose by the change, not when it was a detail of the model.
    if np.abs(vol[crumbs]).max() > 0.05:
        return None
    keep = ~np.isin(lab, crumbs)
    if new.paint is not None and len(new.paint.faces) != len(new.faces):
        return None
    used, inv = np.unique(new.faces[keep], return_inverse=True)
    f = inv.reshape(-1, 3)
    paint = None
    if new.paint is not None:
        paint = replace(new.paint, vertices=new.vertices[used], faces=f, labels=new.paint.labels[keep], parent=np.arange(len(f)))
    return replace(new, vertices=new.vertices[used], faces=f, paint=paint)
