"""What is known about how the parts lie to each other.

Several searches propose places for pairs of parts. Every proposal is settled, refined and measured once, for its pair,
and the result is kept. When parts have grown into groups, the places of all their pairs are carried into the groups'
frames. Those that agree add up, and only the few best are measured again, against the neighbours they really meet."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import native
from .register import Cancelled, Fit, Shape, align_seam, measure, refine, settle, swallowed

SURFACE, OUTLINE, TRIANGLES, LAYOUT, FACES = "surface", "outline", "triangles", "layout", "faces"
WORDS = {SURFACE: "the surfaces fit each other", OUTLINE: "the outlines of both faces run together", TRIANGLES: "both sides of the cut have the same triangles",
         FACES: "both plain faces have the same shape",
         LAYOUT: "it agrees with where the file has it"}


@dataclass
class Proposal:
    fixed: int                  # the larger part
    moving: int
    matrix: np.ndarray          # how the smaller one lies on it
    worth: float
    kind: str
    seen: bool = False


@native.jit
def _mean_way(p, step, d):
    total, n = 0.0, 0
    for i in range(0, len(p), step):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        total += np.sqrt((d[0, 0] * x + d[0, 1] * y + d[0, 2] * z + d[0, 3]) ** 2 + (d[1, 0] * x + d[1, 1] * y + d[1, 2] * z + d[1, 3]) ** 2 +
                         (d[2, 0] * x + d[2, 1] * y + d[2, 2] * z + d[2, 3]) ** 2)
        n += 1
    return total / max(n, 1)


def shift(a, b, shape: Shape) -> float:
    """How far apart two poses put the points of a shape, on average."""
    return _mean_way(shape.p, max(len(shape.p) // 200, 1), np.ascontiguousarray(a - b))


def same_pose(a, b, shape: Shape) -> bool:
    return shift(a, b, shape) < 0.03 * shape.radius + 0.5


def looks_same(a, b, shape: Shape) -> bool:
    """Whether the part fills the same space in both poses: symmetric, or only shifted a little,
    like a peg that has room at the ends of its socket."""
    d = np.linalg.inv(b) @ a
    p = shape.p[:: max(len(shape.p) // 1500, 1)]
    most, nearly, all_ = np.percentile(shape.closest(p @ d[:3, :3].T + d[:3, 3])[0], (60, 90, 99.5))
    return bool(all_ < 1.5 and (nearly < 0.5 or most < 0.3))     # a small knob on one side is enough to tell them apart


class Evidence:
    def __init__(self, shape, cancelled=lambda: False):
        self.shape, self.cancelled = shape, cancelled       # shape(i): part i alone
        self.lists: dict = {}                               # part -> kind -> its proposals, best first
        self.fits: dict = {}                                # (fixed, moving) -> [(Fit, kinds)]
        self.version: dict = {}                             # (fixed, moving) -> how often its fits changed
        self.whole: list = []                               # places of groups that a search of the grown figure found
        self.cache: dict = {}
        self.proposed: list = []                            # [(score, pose)] of what places() last had to choose from, best first
        self.checked = 0

    def add(self, a: int, b: int, m, worth: float, kind: str):
        if self.shape(b).area > self.shape(a).area:
            a, b, m = b, a, np.linalg.inv(m)
        self.lists.setdefault(b, {}).setdefault(kind, []).append(Proposal(a, b, np.asarray(m, float), float(worth), kind))

    def look(self, group, depth: int, others) -> bool:
        """Check the first proposals of every kind between a group of parts and others. True when something was new."""
        kinds: dict = {}
        for b in (*group, *others):
            for kind, x in self.lists.get(b, {}).items():
                kinds.setdefault(kind, []).extend(p for p in x if (p.fixed in group and b in others) or (b in group and p.fixed in others))
        todo: dict = {}
        for x in kinds.values():
            x.sort(key=lambda p: -p.worth)
            for p in x[:depth]:
                if not p.seen and p.worth > 0.15 * x[0].worth:
                    p.seen = True
                    todo.setdefault((p.fixed, p.moving), []).append(p)
        if len(todo) > 1:
            native.shared(lambda i: self.shape(i).ready(), sorted({i for pair in todo for i in pair}))
        native.shared(lambda x: self._check(*x[0], x[1]), todo.items())     # every pair is a matter of its own
        return bool(todo)

    def _check(self, a: int, b: int, new: list):
        if self.cancelled():
            raise Cancelled()
        fixed, moving = self.shape(a), self.shape(b)
        old = self.fits.setdefault((a, b), [])
        fresh = []
        for p in new:
            for f, kinds in old:
                if same_pose(p.matrix, f.matrix, moving):
                    kinds.add(p.kind)
                    break
            else:
                fresh.append(p)
        if not fresh:
            return
        near = max(0.8, 0.05 * moving.radius)
        score, m = settle(fixed, moving, [p.matrix for p in fresh], near, 4, 1000, 2000)
        for k, p in enumerate(fresh):               # these are exact already, and settling a flat face could only make it slip
            if p.kind in (OUTLINE, TRIANGLES, FACES):
                m[k] = p.matrix
        got = []
        for k in np.argsort(-score):
            if score[k] <= max(0.25 * score.max(), 0) or len(got) >= 12:
                break
            if len(got) >= 6 and (fresh[k].kind != OUTLINE or score[k] < 0.6 * score.max()):
                continue                            # only a row of equal holes is looked at in full
            twin = next((x for x in got if same_pose(m[k], x[0], moving)), None)
            if twin:
                twin[1].add(fresh[k].kind)
            elif len(got) >= 6 and any(looks_same(m[k], x[0], moving) for x in got):
                continue                            # a round plug in another of its turns is no other hole
            else:
                got.append((m[k], {fresh[k].kind}))
        fits = native.shared(lambda x: self.fine(fixed, moving, x[0], *((near,) if not x[1] & {OUTLINE, TRIANGLES, FACES} else (0.5, True))), got)
        for f, (q, kinds) in zip(fits, got):
            twin = next((x for x in old if same_pose(f.matrix, x[0].matrix, moving)), None)
            if twin:
                twin[1].update(kinds)
                if f.score > twin[0].score:
                    old[next(n for n, x in enumerate(old) if x is twin)] = f, twin[1]
            elif f.score > 0:
                old.append((f, kinds))
        old.sort(key=lambda x: -x[0].score)
        self.version[a, b] = self.version.get((a, b), 0) + 1

    def fine(self, fixed, moving, m, reach=0.8, exact=False) -> Fit:
        """Settle a pose and measure it. exact: it comes from outlines or equal faces, or was settled before. A plug with a little room all around sits
        in the middle of its hole there, and settling would only pull it against one of the walls."""
        self.checked += 1
        f = measure(fixed, moving, refine(fixed, moving, m, reach, points=4000, steps=14))
        if exact and f.lock > 0.6 and f.overlap > 1:
            q = measure(fixed, moving, m)
            if q.score > 1.1 * f.score and q.overlap < 0.25 * f.overlap:
                f = q
        if f.lock < 0.6 and f.area > 0:
            q = measure(fixed, moving, align_seam(fixed, moving, f.matrix))
            if q.score > 0.97 * f.score and q.flow >= f.flow:
                f = q
        more = swallowed(fixed, moving, f.matrix) - f.overlap
        if more > 0:
            f.overlap += more
            f.score -= 3 * more
        return f

    def judge_group(self, core: Shape, k: Shape, poses, most: int = 4) -> list:
        """The best of many places of a group that a search of the grown figure found, refined and measured."""
        poses = np.asarray(poses, float)
        if not len(poses):
            return []
        near = max(0.8, 0.05 * k.radius)
        score, m = settle(core, k, poses[:80], near, 4, 1000, 2000)
        got: list = []
        for i in np.argsort(-score):
            if score[i] <= max(0.3 * score.max(), 0) or len(got) >= most:
                break
            if not any(same_pose(m[i], q, k) for q in got) and sum(looks_same(m[i], q, k) for q in got) < 2:
                got.append(m[i])
        if self.cancelled():
            raise Cancelled()
        return [f for f in native.shared(lambda q: self.fine(core.ready(), k.ready(), q, near), got) if f.score > 0]

    def version_of(self, at, own) -> int:
        return sum(self.version.get((a, b), 0) + self.version.get((b, a), 0) for a in at for b in own)

    def promise(self, at, own) -> float:
        """The best that is known between two groups, without measuring anything."""
        best = max((f.score for a, b, _, f in self.whole if a in at and b in own), default=0.0)
        for a in at:
            for b in own:
                for x in (self.fits.get((a, b)), self.fits.get((b, a))):
                    if x:
                        best = max(best, x[0][0].score)
        return best

    def places(self, core: Shape, at: dict, k: Shape, own: dict, allowed=lambda m: True, most: int = 4) -> list:
        """The best places of a group on another: [(Fit, kinds, how many pairs agree)]. at, own: {part: motion inside its group}"""
        sets = self._sets(at, k, own, allowed)
        out, tried, free = [], 0, False
        self.proposed = [(s[1], s[0]) for s in sets[:12]]
        ahead: dict = {}
        for n, (m, score, kinds, pairs) in enumerate(sets[:60]):
            # The first few may all be taken, as when the other arm sits in its socket already. Then the search goes on to a free one.
            if tried >= (most if free else 6 * most) or (score < 0.3 * sets[0][1] and free):        # no rival
                break
            if any(looks_same(m, q.matrix, k) for q, *_ in out):       # a round peg in all its turns is one place
                continue
            tried += 1
            if n not in ahead:                  # the next few as well, side by side
                todo = range(n, min(n + most, len(sets)))
                if len(todo) > 1:
                    core.ready(), k.ready()
                ahead.update(zip(todo, native.shared(lambda i: self._measured(core, at, k, own, sets[i][0], sets[i][3]), todo)))
            f = ahead[n]
            if f.score > 0 and not any(same_pose(f.matrix, q.matrix, k) or looks_same(f.matrix, q.matrix, k) for q, *_ in out):
                out.append((f, kinds, max(len(pairs), 1)))
                free = free or f.score > 0.3 * score
        out.sort(key=lambda x: -x[0].score)
        return out

    def _sets(self, at: dict, k: Shape, own: dict, allowed=lambda m: True) -> list:
        """The proposals for two groups, equal ones taken together, best first: [[pose, score, kinds, pairs]]"""
        found = []                      # (pose, score, kinds, pairs)
        for a, ma in at.items():
            for b, mb in own.items():
                for f, kinds in self.fits.get((a, b), ()):
                    found.append((ma @ f.matrix @ np.linalg.inv(mb), f, kinds, (a, b)))
                for f, kinds in self.fits.get((b, a), ()):
                    found.append((ma @ np.linalg.inv(f.matrix) @ np.linalg.inv(mb), f, kinds, (b, a)))
        for a, b, m, f in self.whole:
            if a in at and b in own:
                found.append((at[a] @ m @ np.linalg.inv(own[b]), f, {SURFACE}, None))
        sets: list = []
        for m, f, kinds, pair in sorted(found, key=lambda x: -x[1].score):
            if not allowed(m):
                continue
            for s in sets:
                if same_pose(m, s[0], k):
                    if pair and pair not in s[3]:
                        s[1] += f.score
                        s[3][pair] = f
                    s[2].update(kinds)
                    break
            else:
                sets.append([m, f.score, set(kinds), {pair: f} if pair else {}])
        sets.sort(key=lambda s: -s[1])
        return sets

    def ahead(self, todo, most: int = 3):
        """Measure the likeliest places of several groups side by side, so that places() finds them done.
        todo: [(core, at, k, own)]"""
        jobs = [(core, at, k, own, s[0], s[3]) for core, at, k, own in todo for s in self._sets(at, k, own)[:most]]
        if len(jobs) > 1:
            native.shared(lambda s: s.ready(), list({id(x): x for core, _, k, *_ in jobs for x in (core, k)}.values()))
            native.shared(lambda x: self._measured(*x), jobs)

    def _measured(self, core, at, k, own, m, pairs) -> Fit:
        """The fit of the whole group there. Parts of the figure that are nowhere near change nothing, so the last result stays good."""
        if self.cancelled():
            raise Cancelled()
        near = set()
        for a, ma in at.items():
            sa = self.shape(a)
            for b, mb in own.items():
                x, y = _box(sa, ma), _box(self.shape(b), m @ mb)
                if (x[0] < y[1] + 1).all() and (y[0] < x[1] + 1).all():
                    near.add(a)
                    break
        if len(own) == 1 and len(at) == 1 and len(pairs) == 1:
            (a, b), f = next(iter(pairs.items()))
            if a in at:                         # measured already, only in the parts' own frames
                return _carried(f, at[a] @ f.matrix @ np.linalg.inv(own[b]))
        lead = min(near) if near else None
        key = frozenset(near), frozenset(own)
        rel = None if lead is None else np.linalg.inv(at[lead]) @ m
        for q, f in self.cache.get(key, ()):
            if rel is not None and shift(q, rel, k) < 0.05:
                return _carried(f, at[lead] @ f.matrix)
        f = self.fine(core, k, m, exact=True)
        if lead is not None:
            self.cache.setdefault(key, []).append((rel, _carried(f, np.linalg.inv(at[lead]) @ f.matrix)))
        return f


def _carried(f: Fit, m) -> Fit:
    from dataclasses import replace
    return replace(f, matrix=m)


def _box(s: Shape, m):
    c, h = (s.lo + s.hi) / 2, (s.hi - s.lo) / 2
    c, h = m[:3, :3] @ c + m[:3, 3], np.abs(m[:3, :3]) @ h
    return c - h, c + h
