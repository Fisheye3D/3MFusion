"""Can the parts be put together, in which order, and from which side?

A finished arrangement is taken apart on paper. A part comes off along a
straight line when nothing left in place stands in its way. The order in which
parts come off, reversed, is the order in which to put them together. Parts that
cannot leave along any straight line are reported with the parts that hold them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .register import Cancelled, Piece, _move, rotations

FLEX = 0.12             # mm a wall may give way; also swallows the roughness of printed-to-fit surfaces
PRESS = (0.2, 0.3, 0.45)   # mm, what snap pegs and tight plugs of printed plastic can give
SAMPLES = 3000
TOLL = 300              # samples for a first look in every direction

AXES = {"+X (right)": (1, 0, 0), "-X (left)": (-1, 0, 0), "+Y (back)": (0, 1, 0), "-Y (front)": (0, -1, 0),
        "+Z (up)": (0, 0, 1), "-Z (down)": (0, 0, -1)}


def name_direction(d) -> str:
    d = np.asarray(d, float) / max(np.linalg.norm(d), 1e-12)
    name, axis = max(AXES.items(), key=lambda a: np.dot(a[1], d))
    angle = float(np.degrees(np.arccos(np.clip(np.dot(axis, d), -1, 1))))
    return name if angle < 3 else "%s, tilted %.0f° [%.2f, %.2f, %.2f]" % (name, angle, *d)


@dataclass
class Step:
    rows: list                              # parts that move together
    direction: np.ndarray                   # the way they travel INTO the assembly
    free: bool = True
    blockers: dict = field(default_factory=dict)        # row -> mm2 in the way
    distance: float = 0.0                   # how far the parts travel until they are clear, mm
    tried: int = 0                          # directions looked at
    press: float = 0.0                      # mm the parts must give way, when they can still be pressed or snapped in


@dataclass
class Plan:
    base: int
    steps: list                             # in assembly order
    notes: list = field(default_factory=list)

    def step_of(self, row):
        return next((s for s in self.steps if row in s.rows), None)


class Paths:
    """Straight-line collisions between placed parts, remembered per pair and direction."""

    def __init__(self, parts, motions: dict, flex: float = FLEX, pieces=None, cancelled=lambda: False):
        self.parts, self.motions, self.flex, self.cancelled = parts, motions, flex, cancelled
        self.rows = sorted(motions)
        self.piece = {i: (pieces[i] if pieces is not None else Piece(parts[i].vertices, parts[i].faces)) for i in self.rows}
        self.back = {i: np.linalg.inv(m) for i, m in motions.items()}
        self.pts, self.nrm, self.w, self.box = {}, {}, {}, {}
        for i in self.rows:
            q, m = self.piece[i], motions[i]
            pick = np.random.default_rng(i).permutation(len(q.p))[:SAMPLES]
            self.pts[i], self.nrm[i] = _move(m, q.p[pick]), q.n[pick] @ m[:3, :3].T
            self.w[i] = q.w * len(q.p) / max(len(pick), 1)
            c = _move(m, np.array([[x, y, z] for x in (q.lo[0], q.hi[0]) for y in (q.lo[1], q.hi[1]) for z in (q.lo[2], q.hi[2])]))
            self.box[i] = c.min(0), c.max(0)
        self._block: dict = {}
        self._touch: dict = {}
        self._all: dict = {}
        self.good: list = []                # directions that worked for other parts, neighbours often share one

    def touching(self, i, j):
        """Outward normals of i where it lies on j, one per sample."""
        if (i, j) not in self._touch:
            lo, hi = self.box[j]
            near = ((self.pts[i] > lo - 0.4) & (self.pts[i] < hi + 0.4)).all(1)
            p, n = self.pts[i][near], self.nrm[i][near]
            q = self.piece[j]
            d, fid, _ = q.index.closest(_move(self.back[j], p), exact=False)
            fn = q.index.normals[fid] @ self.motions[j][:3, :3].T
            self._touch[i, j] = n[(d < 0.4) & (np.einsum("ij,ij->i", n, fn) < -0.7)]
        return self._touch[i, j]

    def _hits(self, i, j, d, flex, points: bool = False, step: int = 1):
        """Share of i's samples that run into j when i moves along d, as an area, and the first distance."""
        lo, hi = self.box[j]
        p, n = self.pts[i][::step], self.nrm[i][::step]
        side = p - flex * n                    # a slightly thinner part, so that sliding walls pass
        t1 = np.full(len(p), np.inf)
        t0 = np.full(len(p), -np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            for a in range(3):                      # rays that miss the other part's box cannot hit it
                u, v = (lo[a] - side[:, a]) / d[a], (hi[a] - side[:, a]) / d[a]
                if abs(d[a]) < 1e-9:
                    miss = (side[:, a] < lo[a]) | (side[:, a] > hi[a])
                    t1[miss] = -np.inf
                else:
                    t0, t1 = np.maximum(t0, np.minimum(u, v)), np.minimum(t1, np.maximum(u, v))
        k = np.flatnonzero((t1 >= np.maximum(t0, 0)))
        if len(k) == 0:
            return p[:0] if points else (0.0, np.inf)
        local = self.back[j][:3, :3] @ d
        t, fid = self.piece[j].index.cast(_move(self.back[j], side[k]), local)
        ok = np.isfinite(t)
        ok[ok] = self.piece[j].index.normals[fid[ok]] @ local < -0.02       # entering, not leaving
        if points:
            return p[k[ok]]
        return float(ok.sum() * self.w[i] * step), float(np.percentile(t[ok], 2)) if ok.any() else np.inf

    def blocked(self, i, j, d, flex=None):
        """(area in the way, distance to it) when i leaves along d and j stays."""
        flex = self.flex if flex is None else flex
        key = (i, j, flex, *np.round(d, 4))
        if key not in self._block:
            if self.cancelled():
                raise Cancelled()
            a, s = self._hits(i, j, d, flex)
            b, t = self._hits(j, i, -d, flex)
            self._block[key] = max(a, b), min(s, t)
        return self._block[key]

    def hit_points(self, i, j, d):
        """Surface points of both parts that collide when i leaves along d."""
        return np.concatenate([self._hits(i, j, d, self.flex, True), self._hits(j, i, -d, self.flex, True)])

    def _candidates(self, group, rest):
        n = [self.touching(i, j) * 1.0 for i in group for j in rest if self._near(i, j)]
        n = np.concatenate(n) if n else np.zeros((0, 3))
        out = [np.array(a, float) for a in AXES.values()]
        if len(n):
            m = -n.mean(0)
            if np.linalg.norm(m) > 0.05:
                out.append(m / np.linalg.norm(m))
            for v in np.linalg.eigh(n.T @ n)[1].T[:2]:         # along the walls of a plug
                out += [v, -v]
        ball = _BALL
        if len(n):
            wall = (n @ ball.T > 0.1).mean(0)                    # share of the mating faces that push against each way
            order = np.argsort(wall, kind="stable")
            out += list(ball[order[:14]])
            cost = [(n @ d > 0.1).mean() for d in out]
            tidy = [0 if k < 6 else 0.02 for k in range(len(out))]      # a plain axis wins when it is as good
            out = [out[k] for k in np.argsort(np.array(cost) + tidy, kind="stable")]
        return out[:16]

    def _near(self, i, j):
        return not ((self.box[i][0] > self.box[j][1] + 0.5).any() or (self.box[j][0] > self.box[i][1] + 0.5).any())

    def limit(self, group):
        area = sum(self.piece[i].area for i in group)
        return max(0.5, min(0.002 * area, 4.0))

    def best(self, group, rest, wide: bool = True):
        """The way out with the least in it: (direction, area, {row: area}, tried)."""
        best, plain, tried = None, None, 0
        for ways in (lambda: self._candidates(group, rest), lambda: self.good, lambda: self._sweep(group, rest))[:3 if wide else 2]:
            for d in ways():
                by = {}
                for j in rest:
                    a = sum(self.blocked(i, j, d)[0] for i in group)
                    if a > 0:
                        by[j] = a
                total = sum(by.values())
                tried += 1
                if best is None or total < best[1]:
                    best = d, total, by
                if total <= self.limit(group):
                    if not any(np.dot(d, g) > 0.9999 for g in self.good):
                        self.good = [d, *self.good][:12]
                    return *best, tried
            plain = plain or best
        if best[1] > 0.7 * plain[1]:
            best = plain                    # an odd angle that hardly helps only makes the advice harder to follow
        return *best, tried + (len(_WIDE) if wide else 0)

    def _toll(self, i, j, dirs):
        """The area in the way of i leaving j along each of many directions, from few samples."""
        total = np.zeros((2, len(dirs)))
        for side, (a, b, ds) in enumerate(((i, j, dirs), (j, i, -dirs))):
            step = max(len(self.pts[a]) // TOLL, 1)
            p, n = self.pts[a][::step], self.nrm[a][::step]
            o = np.repeat((p - self.flex * n)[None], len(ds), 0).reshape(-1, 3)
            d = np.repeat(ds, len(p), 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = (self.box[b][0] - o) / d, (self.box[b][1] - o) / d
            near, far = np.nanmax(np.minimum(u, v), 1), np.nanmin(np.maximum(u, v), 1)
            k = np.flatnonzero(far >= np.maximum(near, 0))
            if len(k) == 0:
                continue
            turn = self.back[b][:3, :3]
            t, fid = self.piece[b].index.cast(_move(self.back[b], o[k]), d[k] @ turn.T)
            ok = np.isfinite(t)
            ok[ok] = np.einsum("ij,ij->i", self.piece[b].index.normals[fid[ok]], d[k[ok]] @ turn.T) < -0.02
            total[side] = np.bincount(k[ok] // len(p), minlength=len(ds)) * self.w[a] * step
        return total.max(0)

    def _around(self, i, j):
        if (i, j) not in self._all:
            if self.cancelled():
                raise Cancelled()
            self._all[i, j] = self._toll(i, j, _WIDE)
        return self._all[i, j]

    def _sweep(self, group, rest):
        """The most open directions of all around, found with few samples and then turned to fit."""
        total = sum(self._around(i, j) for i in group for j in rest)
        dirs = _WIDE[np.argsort(total, kind="stable")[:4]]
        pairs = [(i, j) for i in group for j in rest if self._near(i, j)]
        for angle in (0.12, 0.06, 0.03, 0.015):
            ways = [dirs]
            for d in dirs:
                u = np.cross(d, np.eye(3)[np.argmin(np.abs(d))])
                u /= np.linalg.norm(u)
                v, t = np.cross(d, u), (np.arange(6) * np.pi / 3)[:, None]
                e = d + angle * (np.cos(t) * u + np.sin(t) * v)
                ways.append(e / np.linalg.norm(e, axis=1)[:, None])
            ways = np.concatenate(ways)
            cost = sum((self._toll(i, j, ways) for i, j in pairs), np.zeros(len(ways)))
            dirs = ways[np.argsort(cost, kind="stable")[:4]]
        return list(dirs)

    def press(self, group, rest, d) -> float:
        """How much the parts must give way to pass along d, or 0 when that is more than a snap fit can take."""
        for flex in PRESS:
            if sum(self.blocked(i, j, d, flex)[0] for i in group for j in rest) <= self.limit(group):
                return flex
        return 0.0

    def clear_distance(self, group, rest, d) -> float:
        """How far the group travels until the boxes no longer meet along d."""
        if not rest:
            return 0.0
        own = min((self.pts[i] @ d).min() for i in group)
        return float(max(max((self.pts[j] @ d).max() for j in rest) - own, 0.0))


_BALL = rotations(120)[:, :, 2]
_WIDE = rotations(200)[:, :, 2]


def plan(paths: Paths, progress=lambda f, m="": None) -> Plan:
    """An order in which the parts go together."""
    rows = paths.rows
    base = max(rows, key=lambda i: paths.piece[i].volume)
    total = max(len(rows) - 1, 1)
    done = [0]
    notes: list[str] = []

    def take_apart(left: set, base: int) -> list[Step]:
        """Steps that take everything off `base`, first removed first."""
        out: list[Step] = []
        memo: dict = {}
        looked: set = set()                     # parts whose every side was looked at
        while len(left) > 1:
            free = []
            for i in sorted(left - {base}, key=lambda i: paths.piece[i].volume):
                old = memo.get(i)
                if old is None or not (set(old[2]) <= left) or old[1] <= paths.limit([i]):
                    memo[i] = paths.best([i], sorted(left - {i}), wide=False)
                    looked.discard(i)
                if memo[i][1] <= paths.limit([i]):
                    free.append(i)
                    d, _, _, tried = memo[i]
                    out.append(Step([i], -d, True, {}, paths.clear_distance([i], sorted(left - {i}), d), tried))
                    left = left - {i}
                    done[0] += 1
                    progress(done[0] / total, "Checking the way in for '%s'" % paths.parts[i].name)
            if free:
                continue
            for i in sorted(left - {base} - looked, key=lambda i: memo[i][1] / max(paths.piece[i].area, 1e-9)):
                memo[i] = paths.best([i], sorted(left - {i}))           # look all around, until one comes off
                looked.add(i)
                if memo[i][1] <= paths.limit([i]):
                    free = [i]
                    break
            if free:
                continue
            # Nothing leaves alone. Perhaps some parts leave together.
            found = None
            for i in sorted(left - {base}, key=lambda i: memo[i][1]):
                group, seen = {i}, 0
                while len(group) != seen and len(group) < len(left) - 1:
                    seen = len(group)
                    d, area, by, tried = paths.best(sorted(group), sorted(left - group))
                    if area <= paths.limit(group):
                        found = group, d, tried
                        break
                    more = {j for j in by if j != base and by[j] > 0.1 * area}
                    group |= more
                if found:
                    break
            if found and len(found[0]) > 1:
                group, d, tried = found
                rest = left - group
                out.append(Step(sorted(group), -d, True, {}, paths.clear_distance(sorted(group), sorted(rest), d), tried))
                left = rest
                inner = max(group, key=lambda i: paths.piece[i].volume)
                out += take_apart(set(group), inner)
                done[0] += 1
                continue
            i = min(left - {base}, key=lambda i: memo[i][1] / max(paths.piece[i].area, 1e-9))
            d, area, by, tried = memo[i]
            out.append(Step([i], -d, False, {j: a for j, a in by.items() if a > 0.05 * area},
                            paths.clear_distance([i], sorted(left - {i}), d), tried, paths.press([i], sorted(left - {i}), d)))
            left = left - {i}
            done[0] += 1
        return out

    steps = take_apart(set(rows), base)
    return Plan(base, steps[::-1], notes)
