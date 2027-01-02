"""Put loose parts back together.

Evidence is used in the order of how far it can be trusted:

1. positions the file itself keeps (one object with several parts, or the
   slicer's assembly view), each checked against the geometry;
2. connector holes the slicer's cut tool left in both halves of a cut;
3. the shape of the mating surfaces, see register.py.

Nothing here changes a part. The result is one rigid motion per part, how sure
it is, and why. A part that fits nowhere stays where it was and is reported.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from . import contact, exact, flats, native, seams, versions, volume
from .evidence import FACES, LAYOUT, OUTLINE, SURFACE, TRIANGLES, Evidence
from .evidence import WORDS as EVIDENCE
from .evidence import looks_same as _looks_same
from .evidence import same_pose as _same_pose
from .evidence import shift as _shift
from .relax import relax
from .register import Cancelled, Fit, Piece, Shape, end_to_end, glance, measure, refine, rotations, search, settle, swallowed, turns_freely
from .solid import NotSolid, make_solid, to_arrays
from .symmetry import turns

SAVED, CONNECTOR, MATCHED, KEPT, UNCERTAIN, UNPLACED = \
    "saved", "connector", "matched", "kept", "uncertain", "unplaced"
WORDS = {SAVED: "Original 3MF transform recovered", CONNECTOR: "Connector geometry matched", MATCHED: "Complementary cut surfaces matched",
         KEPT: "The part the others were fitted to", UNCERTAIN: "Placement remains uncertain", UNPLACED: "No place found"}
ALONE = "saved with the others, but it touches none of them"
LAID = "the file only lays it beside the others, and no surface of it matches another part well enough"
_PLAIN = re.compile(r"(part|object|body|mesh|solid|component|piece|volume|shape|obj|stl|untitled|model)?[\s_\-.]*\d*$")     # names that programs give, which say nothing
SPARE = "the figure already has this part, so it may be a second copy"
PIN = "it has the shape of a dowel or a pin, and no hole was found that clearly holds it"
NAMED_PIN = "the file calls it a connector, and no hole was found that clearly holds it"
# What people and programs call the loose pieces that hold others together
_JOINER = re.compile(r"(?<![a-z])(dowel|connect[eo]u?r|conn?ect[oe]r|connettor[ei]|verbinder|stift|zapfen|goujon|tourillon|perno|spina)e?s?(?![a-z])", re.I)
SURE = 0.75             # from here on a match is accepted
CLEAR = 0.97            # accepted at once. Anything less waits until every other place has been compared
LIKELY = 0.4            # below this the part is not moved at all
ALL_TURNS = os.environ.get("ASSEMBLE_TURNS", "1") != "0"    # try every way a symmetric plug fits with what hangs on it. 0 to compare
HOLES_CHOOSE = ALL_TURNS and os.environ.get("ASSEMBLE_HOLES", "1") != "0"     # a hole keeps the part that fills it best, and sends a weaker one away. Without the turns it made certain mistakes. 0 to compare


@dataclass
class Placement:
    matrix: np.ndarray                      # motion from the current pose
    basis: str = UNPLACED
    confidence: float = 0.0
    partners: list = field(default_factory=list)        # rows of the parts it touches
    area: float = 0.0                       # mm2 of mating surface
    overlap: float = 0.0                    # mm3
    gap: float = 0.0
    reason: str = ""
    others: list = field(default_factory=list)          # further motions from the chosen place to others that also fit: (matrix, confidence)
    group: int = 0                          # parts with the same number form one assembly
    evidence: list = field(default_factory=list)        # what speaks for this place, in words
    faces: list = field(default_factory=list)           # mm2 of contact with each of the partners
    extra: str = ""                         # why a part without a place may not belong in the figure at all
    version: bool = False                   # it is another version of other parts, so it was never looked at


@dataclass
class Assembly:
    placements: list
    contacts: list = field(default_factory=list)        # (row, row, area, overlap)
    notes: list = field(default_factory=list)
    journal: list = field(default_factory=list)         # why each place was taken or turned down, in words


def _m(values) -> np.ndarray:
    return np.asarray(values, float).reshape(4, 4)


def rigid(a: np.ndarray, tol: float = 2e-3) -> bool:
    return bool(np.abs(a[:3, :3] @ a[:3, :3].T - np.eye(3)).max() < tol and np.linalg.det(a[:3, :3]) > 0)


def _clean(a: np.ndarray) -> np.ndarray:
    """The nearest exact rotation, so that a saved position never scales a part."""
    u, _, vt = np.linalg.svd(a[:3, :3])
    a = a.copy()
    a[:3, :3] = u @ vt
    return a


SMALL = 1500.0          # mm2 of surface. Larger parts are told apart by their shape


def doubtful(rows, motions: dict, pieces, cancelled=lambda: False) -> dict:
    """The small ones of `rows` that nothing firm holds well, and how well that holds them: {part: score}. An eye in a plain
    hollow fits other hollows too, and what sits on a doubtful part is as doubtful. motions: of all parts of the figure."""
    rows = [i for i in rows if pieces[i].area < SMALL]
    box = {i: pieces.box(i, m) for i, m in motions.items()}
    near = {i: [j for j in motions if j != i and (box[i][0] < box[j][1] + 1).all() and (box[j][0] < box[i][1] + 1).all()] for i in rows}
    loose: set = set()
    todo = set(rows)

    def held_by_firm(i):
        held = [j for j in near[i] if j not in loose]
        return measure(pieces.group({j: motions[j] for j in held}), pieces.single(i), motions[i]) if held else Fit(motions[i])
    while todo:
        new = set()
        for i in sorted(todo):
            if cancelled():
                raise Cancelled()
            f = held_by_firm(i)
            well = max(f.seam, f.flow) >= 0.6 or f.area >= 200 or f.share >= 0.6 or f.seam >= 0.45 and f.share >= 0.4
            if not well or f.share < 0.15:
                new.add(i)
        loose |= new
        todo = {i for i in rows if i not in loose and any(j in new for j in near[i])}
    return {i: held_by_firm(i).score for i in loose}


class _Pieces:
    """Every part, prepared once and shared by all searches."""

    def __init__(self, parts):
        self.parts = parts
        self.done: dict[int, Piece] = {}
        self.solids: dict[int, object] = {}
        self.meshes: dict[int, object] = {}
        self.groups: dict = {}
        self.alone: dict[int, Shape] = {}
        self.boxes: dict[int, np.ndarray] = {}

    def bounds(self, i: int) -> np.ndarray:
        if i not in self.boxes:
            self.boxes[i] = self.parts[i].bounds()
        return self.boxes[i]

    def __getitem__(self, i: int) -> Piece:
        if i not in self.done:
            self.done[i] = Piece(self.parts[i].vertices, self.parts[i].faces)
        return self.done[i]

    def box(self, i: int, m: np.ndarray):
        return _box(self.bounds(i), m)

    def prepare(self, rows):
        native.shared(self.__getitem__, rows)

    def shape(self, i: int) -> Shape:
        return Shape([self[i]])

    def single(self, i: int) -> Shape:
        """The same as shape(), and remembered. Only to be looked at."""
        if i not in self.alone:
            self.alone[i] = self.shape(i)
        return self.alone[i]

    def group(self, members: dict) -> Shape:
        """members: row -> motion"""
        return Shape([self[i] for i in members], list(members.values()))

    def group_seen(self, members: dict) -> Shape:
        """The same as group(), and remembered. Only to be looked at: a group that grows must be its own."""
        key = tuple((i, m.tobytes()) for i, m in members.items())
        if key not in self.groups:
            if len(self.groups) > 24:
                self.groups.pop(next(iter(self.groups)))
            self.groups[key] = self.group(members)
        return self.groups[key]

    def solid(self, i: int):
        """The part as a solid, or None when it is not closed."""
        if i not in self.solids:
            try:
                self.solids[i] = make_solid(self.parts[i].vertices, self.parts[i].faces)[0]
            except (NotSolid, ValueError):
                self.solids[i] = None
        return self.solids[i]

    def over(self, i: int, a: np.ndarray, j: int, b: np.ndarray, limit: float):
        """Whether two parts share more than so many mm3, or None when a part is not closed. Measured along columns,
        which takes milliseconds. Only when that comes close to the limit are the solids cut."""
        for k in (i, j):
            if k not in self.meshes:
                s = self.solid(k)
                self.meshes[k] = None if s is None else volume.Solid(*to_arrays(s))
        if self.meshes[i] is None or self.meshes[j] is None:
            return None
        v, off = volume.shared(self.meshes[i], a, self.meshes[j], b)
        if abs(v - limit) > 3 * off + 0.02 * limit:
            return v > limit
        return self.overlap(i, a, j, b) > limit

    def overlap(self, i: int, a: np.ndarray, j: int, b: np.ndarray):
        """The exact shared volume in mm3, or None when a part is not closed."""
        p, q = self.solid(i), self.solid(j)
        if p is None or q is None:
            return None
        return max((p.transform(a[:3]) ^ q.transform(b[:3])).volume(), 0.0)


def _box(bounds, m):
    lo, hi = bounds
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ m[:3, :3].T + m[:3, 3]
    return c.min(0), c.max(0)


def contacts(parts, motions: dict, pieces: _Pieces, cancelled=lambda: False, exact: bool = False):
    """Mating area and overlap of every pair of parts whose boxes meet: {(i, j): Fit}"""
    box = {i: _box(pieces.bounds(i), m) for i, m in motions.items()}
    rows = sorted(motions)
    pairs = [(i, j) for k, i in enumerate(rows) for j in rows[k + 1:]
             if not ((box[i][0] > box[j][1] + 0.4).any() or (box[j][0] > box[i][1] + 0.4).any())]
    pieces.prepare(sorted({i for p in pairs for i in p}))
    shapes = {i: pieces.single(i) for i in {i for p in pairs for i in p}}
    native.shared(lambda i: shapes[i].ready(), shapes)

    def one(pair):
        if cancelled():
            raise Cancelled()
        i, j = pair
        small, big = (i, j) if shapes[i].area < shapes[j].area else (j, i)
        f = measure(shapes[big], shapes[small], np.linalg.inv(motions[big]) @ motions[small])
        f.overlap = min(f.overlap, pieces[i].volume, pieces[j].volume)
        return pair, f

    out = {p: f for p, f in native.shared(one, pairs) if f.area > 0 or f.overlap > 0.5}
    if exact:
        # Two parts of about the same size in one place have no surface inside each other, so only the volume tells.
        for i, j in pairs:
            if (i, j) not in out and _on_top(pieces[i], motions[i], pieces[j], motions[j]):
                v = pieces.overlap(i, motions[i], j, motions[j])
                if v is not None and v > 0.5:
                    out[i, j] = Fit(np.eye(4), overlap=v)
        for (i, j), f in out.items():
            if f.overlap > 0.5 or _on_top(pieces[i], motions[i], pieces[j], motions[j]):
                v = pieces.overlap(i, motions[i], j, motions[j])
                f.overlap = f.overlap if v is None else v
    return out


def _at(m, p) -> np.ndarray:
    return m[:3, :3] @ p + m[:3, 3]


def _turned(a, b) -> float:
    """The angle between two motions, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))))


def _clash(f: Fit, small: float) -> bool:
    """Two parts that pass through each other further than a tight fit would."""
    return f.overlap > max(0.05 * small, 1.0) and f.overlap > 0.15 * f.area


def confidence(f: Fit, rival: float, moving_area: float, known_turn: bool, few: bool = False) -> tuple[float, str]:
    """How sure a match is, from 0 to 1, and the reason for a doubt. few: the model has only two or three parts."""
    if f.area <= 0:
        return 0.0, "no surface of it lies against another part"
    seam = max(f.seam, f.flow)
    # A plug with play around it: held from all sides, along an edge, over a real area, and its contact does not grow any
    # further. Of 37 wrong places that fade in eight models none had that; the arm of one figure has.
    loose = float(np.clip((0.16 - f.grows) / 0.04, 0, 1) * np.clip((seam - 0.4) / 0.15, 0, 1) * np.clip((f.spread - 0.2) / 0.1, 0, 1)
                  * np.clip((f.area - 200) / 200, 0, 1) * np.clip((0.02 - f.overlap / f.area) / 0.01, 0, 1)) if f.lock > 0.95 else 0.0
    fade = f.fade * (1 - loose)
    lead = 1 - max(rival, 0) / max(f.score, 1e-9)
    s = {"lead": np.clip(lead / 0.22, 0, 1),
         # On a few mm2 almost any crumb fits somewhere: a piece of lettering found 4 mm2 on a bird's foot.
         "size": np.clip(f.area / max(min(0.10 * moving_area, 1000.0), 8.0), 0, 1) ** 0.5,
         # A small block finds a flat spot of its size almost anywhere, so half of it must be held.
         "hold": np.clip(f.area / max(min(0.5 * moving_area, 100.0), 1e-9), 0, 1) ** 1.5,
         # A plug finds more than one hole. Held by little of itself, its outline has to agree clearly: a sword handle in the
         # hole of a knee has 0.47, and what belongs 0.6 and more.
         "plug": np.clip(max((f.share - 0.15) / 0.15, (f.area - 100) / 100, (seam - 0.4) / 0.2), 0.5, 1),
         "overlap": np.exp(-max(f.overlap / max(f.area, 1e-9) - 0.03, 0) / 0.15),
         "gap": np.clip(1.3 - f.gap / 0.35, 0, 1),
         # A loose joint, such as a waist on a big square peg, fades too, but nothing touches on 20 cm2 in passing.
         "chance": np.clip((0.35 + 0.2 * np.clip((f.area - 1000) / 1000, 0, 1) - fade) / 0.2, 0, 1),
         # What can still slide, on a flat face or along a corner, is only settled by its outline. Where the outline lines
         # up but a smoothed edge hides whether the outside runs on over the seam, it is worth a guess and never more, and
         # only where few parts could go wrong.
         "shape": np.clip(max((f.lock - 0.5) / 0.25, (f.flow - 0.4) / 0.4, few * 0.45 * np.clip((f.seam - 0.75) / 0.1, 0, 1)), 0, 1),
         # A cup stands on any floor. Nearly flat contact needs an outline that fits at least in part.
         "floor": np.clip(max(seam / 0.2, (f.spread - 0.05) / 0.15), 0, 1),
         # The sole of a shoe stands on the back of a chair too, even with its outline along an edge. Nearly flat faces that
         # belong together fit to their very border (fade up to 0.01 in fifteen real models); the shoe had 0.13.
         "crisp": np.clip(max((0.12 - fade) / 0.07, (f.spread - 0.06) / 0.04, f.flow / 0.5), 0.45, 1),
         # A strap lies snugly on a sleeve as well. Where a part belongs, the border of the contact follows an
         # edge of the other part (0.31 and more in nine real models, 0.25 for blocks
         # on square pegs, 0.17 and less where it was wrong), or most
         # of the part is enclosed. A contact that fades out is no exact fit, so there the border has to say more.
         "border": np.clip(max((seam - 0.1) / (0.13 + 2 * fade), (f.share - 0.3) / (0.15 + 2 * fade)), 0.5, 1)}
    why = {"lead": "another position fits almost as well", "size": "only a small part of its surface mates",
           "hold": "too little of it is held, and a flat spot of that size is easy to find",
           "plug": "it is held by a small part of itself, and other holes may fit it too",
           "overlap": "it cuts into its neighbour", "gap": "a gap remains between the surfaces",
           "chance": "it only touches in passing, like a ball on a table",
           "shape": "it could still slide there, and its outline does not line up",
           "floor": "it only stands on a flat spot, and its outline does not line up",
           "crisp": "it stands on a nearly flat spot, and the contact fades out towards its border",
           "border": "it lies snugly there, but nothing marks its outline"}
    # Two equally good places leave a coin toss, however well the part fits either.
    c = float(np.prod([v for k, v in s.items() if k != "lead"]) ** 0.75) * (0.5 + 0.5 * s["lead"])
    if known_turn:
        c = c ** 0.8                # the file already gave the rotation, so far less could go wrong
    worst = min(s, key=s.get)
    if f.seam > 0.85:
        why["shape"] = "its outline lines up there, but the face is flat and the outside does not clearly run on over the seam"
    return min(c, 0.99), "" if s[worst] > 0.8 else why[worst]


def _play(fixed: Shape, moving: Shape, a, b) -> bool:
    """Whether two places are the same one within the play of a loose joint: where it is held, nothing moves by more than
    0.8 mm. A peg that is turned on, or sits in another hole, moves further."""
    p = moving.p[:: max(len(moving.p) // 6000, 1)]
    q = p @ a[:3, :3].T + a[:3, 3]
    held = fixed.closest(q)[0] < 0.7
    return bool(held.sum() > 20 and np.percentile(np.linalg.norm(q[held] - (p[held] @ b[:3, :3].T + b[:3, 3]), axis=1), 95) < 0.8)


def match(fixed: Shape, moving: Shape, turns: np.ndarray, known: bool, cancelled=lambda: False, progress=lambda f: None,
          starts=(), twins: int = 0, look: Shape | None = None, only=None, refs: int = 0):
    """Poses of `moving` against `fixed`, best first: [(Fit, confidence, reason)].

    twins: how many equal parts are still waiting. Each may take one of the other
    places that fit as well, so those places are no reason for doubt.
    look: `fixed` with only its newest surfaces to search on, because `starts` holds what
    an earlier search of the rest had found."""
    near = max(1.0, 1.2 * contact.cell(moving))
    if only is not None:                # the places are known already, they only have to be looked at
        h = max(moving.radius / 20, 0.4)
        found = only
    elif known:
        found, h = search(look or fixed, moving, turns, keep=60, cancelled=cancelled, progress=lambda f: progress(0.7 * f))
        found = [m for _, m in found]
        if found:
            m = np.array([*starts, *found])
            found = list(contact.settle(moving, fixed.field(contact.cell(moving)), m[:, :3, :3], m[:, :3, 3], 2.5 * h, 40)[1])
            h = max(moving.radius / 20, 0.4)
    else:
        h = max(moving.radius / 20, 0.4)
        found = list(contact.places(look or fixed, moving, keep=60, refs=refs, cancelled=cancelled, more=[*starts, *end_to_end(look or fixed, moving)])[1])
        progress(0.7)
    todo = [np.asarray(s) for s in starts] + found

    def rough(poses, *how, reach=2.5 * h):
        """Settle the poses roughly, best first."""
        out = []
        for i in range(0, len(poses), 100):
            if cancelled():
                raise Cancelled()
            out += zip(*settle(fixed, moving, poses[i:i + 100], reach, *how))
        return sorted(out, key=lambda x: -x[0])

    if len(todo) > 120:                 # a quick look at all of them, a better one at the best
        todo = [m for _, m in rough(todo, 3, 500, 800)[:80]]

    def fine(m, steps=40, reach=near):
        if cancelled():
            raise Cancelled()
        f = measure(fixed, moving, refine(fixed, moving, m, reach, points=5000, steps=steps))
        return max(f, measure(fixed, moving, m), key=lambda f: f.score)      # now and then the start was better already

    settled_score = 0.0
    settled: list = []                  # one at a time: every query already uses all processor cores
    for score, m in rough(todo, 3, 1200, 2500, reach=near):
        # A square peg fits one socket in many turns. Two tries for each place leave room for the other places.
        if score > 0.3 * settled_score and len(settled) < 8 and not any(_same_pose(m, q, moving) for q in settled) and \
                sum(_looks_same(m, q, moving) for q in settled) < 2:
            settled.append(m)
            settled_score = max(settled_score, score)
    progress(0.85)
    fits: list[Fit] = []
    fixed.ready(), moving.ready()
    tried = native.shared(lambda m: fine(m, 12), settled)
    tried.sort(key=lambda f: -f.score)  # the careful look is for those that may win
    tried = native.shared(lambda x: fine(x[1].matrix, reach=0.5) if x[0] < 3 and x[1].score > 0.5 * tried[0].score else x[1], enumerate(tried))
    for f in sorted(tried, key=lambda f: -f.score):
        if not any(_same_pose(f.matrix, q.matrix, moving) or _looks_same(f.matrix, q.matrix, moving) for q in fits):
            fits.append(f)
    fits.sort(key=lambda f: -f.score)
    fits = [f for f in fits if f.score > 0][:6]
    for f in fits:
        more = swallowed(fixed, moving, f.matrix) - f.overlap
        if more > 0:
            f.overlap += more
            f.score -= 3 * more
    fits = sorted((f for f in fits if f.score > 0), key=lambda f: -f.score)
    out = []
    for k, f in enumerate(fits):
        rivals = sorted((g.score for g in fits if g is not f), reverse=True)
        rival = rivals[twins] if len(rivals) > twins else 0.0
        c, why = confidence(f, rival, moving.area, known)
        out.append((f, c, why))
    return out


_CONNECTOR = re.compile(r"^(.*-\d+)_([AB])$")


def _connector_pairs(parts):
    """Relative motions that lay the connector holes of two cut halves on each other: [(i, j, motion of j)]"""
    out = []
    holes = []
    for p in parts:
        t, own = p.transform, {}
        for name, m in p.metadata.get("connectors", {}).items():
            k = _CONNECTOR.match(name)
            if k:
                own[k[1], k[2]] = t @ _m(m)
        holes.append(own)
    for i in range(len(parts)):
        for j in range(len(parts)):
            if i == j or parts[i].source != parts[j].source or parts[i].metadata.get("cut") != parts[j].metadata.get("cut"):
                continue                        # every cut numbers its holes from 1, so the cut itself must be the same
            shared = [n for n, side in holes[i] if side == "A" and (n, "B") in holes[j]]
            if not shared:
                continue
            a = [holes[i][n, "A"] for n in shared]
            b = [holes[j][n, "B"] for n in shared]
            for flip in (np.diag([1., 1, 1, 1]), np.diag([1., -1, -1, 1]), np.diag([-1., 1, -1, 1]), np.diag([-1., -1, 1, 1])):
                c = [_clean(x @ flip @ np.linalg.inv(y)) for x, y in zip(a, b)]
                at = [m[:3, :3] @ y[:3, 3] + m[:3, 3] - x[:3, 3] for m in c[:1] for x, y in zip(a, b)]
                if max(np.linalg.norm(x) for x in at) < 0.3:         # every shared hole must agree
                    out.append((i, j, c[0], len(shared)))
    return out


def _noted_holes(p) -> dict:
    """Connector holes that the file notes for a part: {(name, side): (frame of the cutter, [both ends of each of its axes])}"""
    t, out = p.transform, {}
    for name, m in p.metadata.get("connectors", {}).items():
        k = _CONNECTOR.match(name)
        ends = p.metadata.get("holes", {}).get(name)
        if k and ends:
            out[k[1], k[2]] = t @ _m(m), [np.reshape(e, (2, 3)) @ t[:3, :3].T + t[:3, 3] for e in ends]
    return out


def _cut_halves(parts, rows, pieces, cancelled):
    """Halves that the file's cut record names: [(score, i, j, motion of j, fit)]. Both halves keep the frame of the cut, and
    each notes its own half of the connector, so their distance along the connector is known. Only the direction is not:
    the surfaces must show one clear way."""
    hole = {i: _noted_holes(parts[i]) for i in rows if parts[i].metadata.get("cut")}
    out = []
    for i, j in ((i, j) for i in hole for j in hole if i != j):
        if parts[i].metadata["cut"] != parts[j].metadata["cut"] or parts[i].source != parts[j].source:
            continue
        shared = [n for n, side in hole[i] if side == "A" and (n, "B") in hole[j]]
        if not shared:
            continue
        a, b = [hole[i][n, "A"] for n in shared], [hole[j][n, "B"] for n in shared]
        straight = _clean(a[0][0] @ np.linalg.inv(b[0][0]))
        found = []
        for e, o in zip(a[0][1], b[0][1]):
            half = e[1] - e[0]
            half = half * (1 + np.linalg.norm(o[1] - o[0]) / max(np.linalg.norm(half), 1e-9)) / 2
            for sign in (1, -1):
                if cancelled():
                    raise Cancelled()
                m = straight.copy()
                m[:3, 3] += a[0][0][:3, 3] + sign * half - (m[:3, :3] @ b[0][0][:3, 3] + m[:3, 3])
                if max(np.linalg.norm(m[:3, :3] @ y[0][:3, 3] + m[:3, 3] - x[0][:3, 3] - sign * half) for x, y in zip(a, b)) > 0.5:
                    continue                    # every shared hole must agree
                f = measure(pieces.shape(i), pieces.shape(j), m)
                if f.area < 4:
                    continue
                h = measure(pieces.shape(i), pieces.shape(j), refine(pieces.shape(i), pieces.shape(j), m, 0.5))
                if h.area - 3 * h.overlap > f.area - 3 * f.overlap and _shift(h.matrix, m, pieces.shape(j)) < 1:
                    f = h
                found.append((f.area - 3 * f.overlap, f))
        found.sort(key=lambda x: -x[0])
        if not found:
            continue
        score, f = found[0]
        other = next((x for x, h in found[1:] if _shift(h.matrix, f.matrix, pieces.shape(j)) > 1), 0)
        if score > max(20.0, 0.04 * min(pieces[i].area, pieces[j].area)) and f.overlap < 0.02 * f.area and other < 0.5 * score:
            out.append((score, i, j, f.matrix, f))
    return sorted(out, key=lambda x: -x[0])


def _pins(parts, rows, g, pieces, result, mark, cancelled):
    """Put the loose pins of a slicer's cut into the holes of that cut. The file tells which pins belong to which cut and
    where its holes are, and the surfaces have to confirm it. A half hole ends at the cut, and there is the middle of its pin.
    Returns how many went in."""
    from ..io.read_3mf import hole_axes
    filled, n = set(), 0
    for d in rows:
        cut = parts[d].metadata.get("cut")
        if not parts[d].metadata.get("dowel") or len(g.members(g.of[d])) > 1:
            continue
        v = parts[d].vertices
        mid = (v.min(0) + v.max(0)) / 2
        own = [(e[1] - e[0], (e[0] + e[1]) / 2) for e in hole_axes(v, parts[d].faces)]
        best = None
        for i in rows:
            if i == d or parts[i].metadata.get("cut") != cut or parts[i].source != parts[d].source:
                continue
            fixed = None
            for (name, _), (_, ends) in _noted_holes(parts[i]).items():
                if (cut, name) in filled:
                    continue
                fixed = fixed or pieces.group_seen(g.members(g.of[i]))
                for e in ends:
                    half = e[1] - e[0]
                    deep = np.linalg.norm(half)
                    for along, _ in own:
                        if not 0.6 * np.linalg.norm(along) < 2 * deep < 1.6 * np.linalg.norm(along) + 1:
                            continue
                        z = half / deep
                        side = [x[1] - x[0] for x in ends if abs((x[1] - x[0]) @ z) < 0.1 * np.linalg.norm(x[1] - x[0])][:1]
                        mine = [x for x, _ in own if abs(x @ along) < 0.1 * np.linalg.norm(x) * np.linalg.norm(along)][:2]
                        for s, x, y in ((s, x, y) for s in (1, -1) for x in side for y in mine):
                            to = np.column_stack([x / np.linalg.norm(x), np.cross(z, x / np.linalg.norm(x)), z])
                            a = s * along / np.linalg.norm(along)
                            y = y / np.linalg.norm(y)
                            turn = to @ np.column_stack([y, np.cross(a, y), a]).T
                            for at in e:
                                if cancelled():
                                    raise Cancelled()
                                m = np.eye(4)
                                m[:3, :3], m[:3, 3] = turn, at - turn @ mid
                                f = measure(fixed, pieces.shape(d), g.at[i] @ _clean(m))
                                if best is None or f.area - 3 * f.overlap > best[0].area - 3 * best[0].overlap:
                                    best = f, i, (cut, name), fixed
        if best is None:
            continue
        f, i, hole, fixed = best
        h = measure(fixed, pieces.shape(d), refine(fixed, pieces.shape(d), f.matrix, 0.5))
        f = h if h.area - 3 * h.overlap > f.area - 3 * f.overlap else f
        if f.area < 0.3 * pieces[d].area or f.overlap > max(1.0, 0.01 * pieces[d].volume):
            continue                            # the surfaces do not confirm it: the normal search decides
        g.join(g.of[i], g.of[d], _clean(f.matrix) @ np.linalg.inv(g.at[d]))
        filled.add(hole)
        mark(d, CONNECTOR, 0.97)
        result[d].evidence.append("the file says that this pin belongs to this cut, and it fits the hole")
        if result[i].basis == UNPLACED:
            mark(i, KEPT, 1.0)
        n += 1
    return n


class _Groups:
    """Rigid groups of parts. at[i] is the motion of part i inside its group."""

    def __init__(self, n):
        self.of = list(range(n))
        self.at = [np.eye(4) for _ in range(n)]

    def members(self, g):
        return {i: self.at[i] for i, h in enumerate(self.of) if h == g}

    def join(self, g, h, motion):
        """Put group h into g after moving it by `motion`."""
        for i, k in enumerate(self.of):
            if k == h:
                self.at[i] = _clean(motion @ self.at[i])
                self.of[i] = g

    def all(self):
        return sorted(set(self.of))


def _saved_layouts(parts):
    """Each way the file places its parts: [(title, {row: motion}, trusted as a whole)]"""
    out = []
    items: dict = {}
    for i, p in enumerate(parts):
        if "placed" in p.metadata and "item" in p.metadata:
            items.setdefault((p.source, p.metadata["item"]), []).append(i)
    for rows in items.values():
        if len(rows) > 1:
            out.append(("one object with several parts",
                        {i: _m(parts[i].metadata["placed"]) @ np.linalg.inv(parts[i].transform) for i in rows}, True))
    frames: dict = {}
    for i, p in enumerate(parts):
        if "assembled" in p.metadata:
            frames.setdefault((p.source, p.metadata["frame"]), []).append(i)
    for rows in frames.values():
        if len(rows) > 1:
            out.append(("the slicer's assembly view",
                        {i: _m(parts[i].metadata["assembled"]) @ np.linalg.inv(parts[i].transform) for i in rows}, False))
    offs: dict = {}
    for i, p in enumerate(parts):
        if "source_offset" in p.metadata and "placed" in p.metadata:
            offs.setdefault(p.source, []).append(i)
    for rows in offs.values():
        if len(rows) > 1:
            d = {}
            for i in rows:
                m = np.eye(4)
                m[:3, 3] = parts[i].metadata["source_offset"]
                d[i] = m @ np.linalg.inv(parts[i].transform)
            out.append(("the original coordinates", d, False))
    return [(t, {i: _clean(m) for i, m in d.items() if rigid(m)}, whole) for t, d, whole in out]


def _whole_view(parts) -> list:
    """The slicer's assembly view of a whole file: [{row: motion}]. Pieces kept as separate objects are often put
    together only there, but just as often it is where they happened to lie, so every place has to be confirmed."""
    files: dict = {}
    for i, p in enumerate(parts):
        if "assembled" in p.metadata:
            files.setdefault(p.source, {})[i] = _m(p.metadata["assembled"]) @ np.linalg.inv(p.transform)
    return [{i: _clean(m) for i, m in d.items() if rigid(m)} for d in files.values() if len({parts[i].metadata["frame"] for i in d}) > 1]


def _use_view(parts, layout, g, pieces, mark, result, cancelled) -> int:
    """Join the groups that the assembly view shows together, each only if its surfaces confirm the place by the same
    rule as a place that was searched. Returns how many parts got their place."""
    fits = contacts(parts, layout, pieces, cancelled)
    near: dict = {}
    for (i, j), f in fits.items():
        if g.of[i] != g.of[j] and f.area > max(2, 0.02 * min(pieces[i].area, pieces[j].area)):
            near.setdefault(i, {})[j] = near.setdefault(j, {})[i] = f.area
    fits = None
    tried, placed = set(), 0
    for core in sorted(near, key=lambda i: -pieces[i].area):
        if core in tried:
            continue
        refused: set = set()
        while True:
            have = [i for i in g.members(g.of[core]) if i in layout]
            tried.update(have)
            ask: dict = {}
            for i in have:
                for j, area in near.get(i, {}).items():
                    if g.of[j] != g.of[core] and g.of[j] not in refused:
                        ask[g.of[j]] = ask.get(g.of[j], 0) + area
            if not ask:
                break
            if cancelled():
                raise Cancelled()
            k = max(ask, key=ask.get)
            j = next(i for i in g.members(k) if i in layout)
            m = g.at[core] @ np.linalg.inv(layout[core]) @ layout[j] @ np.linalg.inv(g.at[j])
            fixed, moving = pieces.group(g.members(g.of[core])), pieces.group(g.members(k))
            f = measure(fixed, moving, m)
            f.overlap = max(f.overlap, swallowed(fixed, moving, m))
            c, _ = confidence(f, 0.0, moving.area, True)
            if c < 0.75:
                refused.add(k)              # the search still gets it as a proposal
                continue
            new = list(g.members(k))
            g.join(g.of[core], k, m)
            refused.clear()
            for i in [*new, *have]:
                if result[i].basis == UNPLACED:
                    mark(i, SAVED, 0.97)
                    result[i].evidence.append("the slicer's assembly view shows it there, and its surfaces fit")
                    placed += 1
    return placed


def _kept_coordinates(parts) -> dict:
    """Separate files made from one model often still have its coordinates. Nothing says so, so this only proposes places."""
    return {i: _clean(m) for i, p in enumerate(parts) if "placed" not in p.metadata for m in [np.linalg.inv(p.transform)] if rigid(m)}


def _use_layout(parts, layout, whole, g, pieces, mark, result, cancelled, loose) -> list:
    """Join the parts whose places in `layout` agree with their shapes. Returns the others.
    Parts that touch nothing may only have been laid out for printing, so such a layout goes to `loose` too."""
    if len(layout) < 2:
        return []
    fits = contacts(parts, layout, pieces, cancelled)
    unit = {i: g.of[i] for i in layout}         # parts already joined stand or fall together
    size: dict = {}
    for i in layout:
        size[unit[i]] = size.get(unit[i], 0) + pieces[i].volume
    good = [(i, j) for (i, j), f in fits.items() if f.area > max(2, 0.004 * min(pieces[i].area, pieces[j].area))]
    bad: set = set()
    if not whole:
        cut = {unit[i] for i in layout if "connectors" in parts[i].metadata}
        while True:
            load: dict = {}
            for (i, j), f in fits.items():
                a, b = unit[i], unit[j]
                if a != b and not {a, b} & bad and _clash(f, min(pieces[i].volume, pieces[j].volume)):
                    for u in (a, b):            # a cut piece is the likelier one to have lost its place
                        load[u] = load.get(u, 0) + f.overlap / max(size[u], 1e-9) * (3 if u in cut else 1)
            if not load:
                break
            bad.add(max(load, key=load.get))
        touching = {unit[i] for p in good for i in p if unit[p[0]] != unit[p[1]] and not {unit[p[0]], unit[p[1]]} & bad}
        bad |= cut - touching
        if not touching - bad:
            return []                           # nothing touches: a mere layout, not an assembly
    ok = [i for i in layout if unit[i] not in bad]
    if not ok:
        return []
    met = {i for p in good for i in p if unit[p[0]] not in bad and unit[p[1]] not in bad}
    first = ok[0]
    for i in ok[1:]:
        if g.of[i] != g.of[first]:
            g.join(g.of[first], g.of[i], g.at[first] @ np.linalg.inv(layout[first]) @ layout[i] @ np.linalg.inv(g.at[i]))
    for i in ok:
        if result[i].basis == UNPLACED:
            sure = i in met
            mark(i, SAVED, 0.97 if sure else 0.85, "" if sure else ALONE)
    loose.append({i: layout[i] for i in ok})
    return [i for i in layout if unit[i] in bad]


def assemble(parts, rows=None, use_saved: bool = True, search_free: bool = True, budget: float = 900.0,
             progress=lambda f, m="": None, cancelled=lambda: False, sorted_out: "Sorted | None" = None, use: dict | None = None) -> Assembly:
    """Work out a motion for every part in `rows` (default: all).

    `sorted_out`: what sort_out() found for the same parts, so that it is not done twice.
    `use`: {row: True or False} when a person has decided which objects belong together. Then nothing else is left out."""
    t0 = time.time()
    tell, top = progress, [0.0]

    def progress(f, m=""):              # groups that come apart again must not turn the bar back
        top[0] = max(top[0], f)
        tell(top[0], m)
    n = len(parts)
    rows = list(range(n)) if rows is None else sorted(rows)
    chosen = set(rows)
    pieces = _Pieces(parts)
    g = _Groups(n)
    result = [Placement(np.eye(4)) for _ in range(n)]
    notes: list[str] = []
    journal: list[str] = []
    doubts: dict = {}                           # (part, part) -> the best place between their groups that was not taken

    def mark(i, basis, conf, reason="", others=()):
        r = result[i]
        r.basis, r.confidence, r.reason, r.others = basis, conf, reason, list(others)

    # 0. Other versions of the same thing ------------------------------------
    progress(0.01, "Reading the names and plates")

    def check():
        if cancelled():
            raise Cancelled()
    if sorted_out is None or sorted_out.rows != rows:
        sorted_out = sort_out(parts, rows, cancelled=cancelled, pieces=pieces)
    pieces, halves = sorted_out.pieces, sorted_out.halves
    other = versions.Versions()
    other.layouts = sorted_out.other.layouts
    for i in rows:
        if use is None and i in sorted_out.other.aside:
            other.put(i, sorted_out.other.kind[i], sorted_out.other.aside[i])
        elif use is not None and not use.get(i, True):
            other.put(i, sorted_out.other.kind.get(i, versions.UNWANTED), sorted_out.other.aside.get(i, "you left it out"))
    if other.aside:
        rows = [i for i in rows if i not in other.aside]
        chosen = set(rows)
        for why in dict.fromkeys(other.aside.values()):
            k = sum(w == why for w in other.aside.values())
            kind = next(other.kind[i] for i, w in other.aside.items() if w == why)
            notes.append("%d %s set aside (%s): %s. 'Choose objects...' changes that." % (k, "part was" if k == 1 else "parts were", kind.lower(), why))

    # 1. Positions the file keeps ------------------------------------------
    loose: list = []                            # saved places of parts that touch nothing there
    refused: list = []                          # saved places that cut too far into a neighbour, with everything around them
    for layout in other.layouts:                # the same parts, already put together
        layout = {i: m for i, m in layout.items() if i in chosen and result[i].basis == UNPLACED}
        _use_layout(parts, layout, True, g, pieces, mark, result, cancelled, loose)
        for i in layout:
            if result[i].basis == SAVED and not result[i].evidence:
                result[i].evidence.append("the file also holds these parts already put together, and this one lies there in the same place")
    if use_saved:
        progress(0.02, "Checking the positions saved in the file")
        for title, layout, whole in _saved_layouts(parts):
            layout = {i: m for i, m in layout.items() if i in chosen}
            left = _use_layout(parts, layout, whole, g, pieces, mark, result, cancelled, loose)
            # A file can hold the same model twice in one place, for example whole
            # and in pieces. What clashed with the first may fit together by itself.
            while len(left) > 1:
                again = _use_layout(parts, {i: layout[i] for i in left}, False, g, pieces, mark, result, cancelled, loose)
                if len(again) >= len(left):
                    break
                left = again
            if left:
                refused.append((layout, left))
            for i in left:
                notes.append("The saved position of '%s' does not fit the other parts, so it was not used." % parts[i].name)
        for layout in _whole_view(parts):
            k = _use_view(parts, {i: m for i, m in layout.items() if i in chosen}, g, pieces, mark, result, cancelled)
            if k:
                notes.append("%d parts were put where the slicer's assembly view shows them. Their surfaces confirm it." % k)

    firm = {i: i for i in rows}                 # parts with the same number are held together exactly
    for i in rows:
        firm[i] = g.of[i]

    def bind(i, j):
        a, b = firm[i], firm[j]
        for k in rows:
            if firm[k] == b:
                firm[k] = a

    # 2. Connector holes of the slicer's cut tool ----------------------------
    for score, i, j, m, f in halves:
        if g.of[i] == g.of[j] or not {i, j} <= chosen:
            continue
        g.join(g.of[i], g.of[j], g.at[i] @ m @ np.linalg.inv(g.at[j]))
        bind(i, j)
        for k in (i, j):
            if result[k].basis == UNPLACED:
                mark(k, CONNECTOR, 0.97)
            result[k].evidence.append("the file says that it was cut from '%s', and the holes and surfaces agree" % parts[i + j - k].name)
    links = []
    for i, j, m, count in _connector_pairs(parts):
        if i in chosen and j in chosen:
            f = measure(pieces.shape(i), pieces.shape(j), m)
            links.append((f.area - 3 * f.overlap, i, j, m, count, f))
    links.sort(key=lambda x: -x[0])
    for score, i, j, m, _, f in links:
        if g.of[i] == g.of[j] or score < 0.04 * min(pieces[i].area, pieces[j].area) or f.area < 4:
            continue
        g.join(g.of[i], g.of[j], g.at[i] @ m @ np.linalg.inv(g.at[j]))
        bind(i, j)
        for k in (i, j):
            if result[k].basis == UNPLACED:
                mark(k, CONNECTOR, 0.95, "")

    k = _pins(parts, rows, g, pieces, result, mark, cancelled)
    if k:
        notes.append("%d loose %s put into the holes that the file names for %s." % (k, "pin was" if k == 1 else "pins were", "it" if k == 1 else "them"))
    for i in rows:
        if result[i].basis == CONNECTOR and parts[i].metadata.get("dowel"):
            bind(next(k for k in rows if k != i and g.of[k] == g.of[i]), i)

    # 3. Cuts that still have the same triangles on both sides -----------------
    single = pieces.single
    def has_room(here: dict, more: dict) -> bool:
        """Whether the parts `more` keep out of those that are there. Measured by volume, because an equal
        part in the very same place has no surface that lies inside the other."""
        for k, m in more.items():
            lo, hi = _box(pieces.bounds(k), m)
            for x, at in here.items():
                a, b = _box(pieces.bounds(x), at)
                if (lo > b).any() or (a > hi).any():
                    continue
                if cancelled():
                    raise Cancelled()
                most = max(0.05 * min(pieces[k].volume, pieces[x].volume), 1.0)
                over = pieces.over(k, m, x, at, most)
                if over is None:               # not closed: near surfaces must do
                    f = measure(pieces.shape(x), pieces.shape(k), np.linalg.inv(at) @ m)
                    same = _equal(pieces[k], pieces[x]) and _shift(m, at, pieces.shape(k)) < 1
                    over = (pieces[k].volume if same else f.overlap) > most
                if over:
                    return False
        return True

    ev = Evidence(single, cancelled)
    if search_free and len({g.of[i] for i in rows}) > 1:
        progress(0.05, "Comparing the cut faces")
        same = exact.table({i: (parts[i].vertices, parts[i].faces) for i in rows}, cancelled)
        cuts = []
        for (i, j), got in same.items():
            if g.of[i] == g.of[j]:
                continue
            for m, area, count, error, thick in got[:6]:
                ev.add(i, j, m, area, TRIANGLES)
            m, area, count, error, thick = got[0]
            # One place, many triangles and no flat spot: that does not happen by chance.
            if count >= 12 and thick > 0.15 and error < 0.01 and area > 4 and (len(got) < 2 or got[1][1] < 0.5 * area):
                cuts.append((area, i, j, m))
        # A lone second copy of a large part waits for the end, so that the others do not spread over both.
        big = [i for i in rows if pieces[i].area > 0.25 * max(pieces[k].area for k in rows)]
        second = {j for i in big for j in big if i < j and parts[i].color == parts[j].color and len(g.members(g.of[j])) == 1 and _equal(pieces[i], pieces[j])}
        for area, i, j, m in sorted(cuts, key=lambda x: -x[0]):
            if g.of[i] == g.of[j] or {i, j} & second:
                continue
            f = measure(single(i), single(j), m)
            if f.area < 0.5 * area or f.overlap > max(1.0, 0.1 * f.area):
                continue
            place = {**g.members(g.of[i]), **{k: g.at[i] @ m @ np.linalg.inv(g.at[j]) @ x for k, x in g.members(g.of[j]).items()}}
            mine = g.members(g.of[j])
            if any((_equal(pieces[a], pieces[b]) or _on_top(pieces[a], place[a], pieces[b], place[b])) and not has_room({b: place[b]}, {a: place[a]})
                   for a in mine for b in place if b not in mine):
                continue                        # a second copy of a part that is there already, or a spare one like it
            if len(place) > 2 and any(_clash(f, min(pieces[a].volume, pieces[b].volume)) for (a, b), f in contacts(parts, place, pieces, cancelled).items() if (a in mine) != (b in mine)):
                continue
            g.join(g.of[i], g.of[j], g.at[i] @ m @ np.linalg.inv(g.at[j]))
            bind(i, j)
            for k in (i, j):
                if result[k].basis == UNPLACED:
                    mark(k, MATCHED, 0.99)
                result[k].evidence.append("%s (%.0f mm\u00b2 with '%s')" % (EVIDENCE[TRIANGLES], area, parts[i + j - k].name))

    # 4. Mating surfaces -----------------------------------------------------
    # Sure matches first, every group with every other one. A guess is made only
    # when nothing sure is left, because one wrong part would mislead the rest.
    alive = [k for k in g.all() if set(g.members(k)) & chosen]
    if len(alive) > 1 or loose:
        progress(0.08, "Preparing the parts")
        pieces.prepare(rows)
        shapes = {k: pieces.group(g.members(k)) for k in alive}
        first = lambda k: next(iter(g.members(k)))
        every = rotations(2300)
        total = len(alive) - 1
        seen: dict = {}                         # (group, group, any rotation) -> (their sizes, the places found)
        guess: dict = {}
        alike: dict = {}                        # (part, part) -> how one lies on the other
        late = False
        waiting: list = []
        backup: set = set()                     # copies that waited: they may join a figure, nothing joins them

        def twin(k, q):
            """The motion that lays the single part of group k on that of group q, or None."""
            a, b = first(k), first(q)
            if (a, b) not in alike:
                alike[a, b] = _lay_on(pieces[a], pieces[b]) if parts[a].color == parts[b].color and _equal(pieces[a], pieces[b]) else None
            m = alike[a, b]
            return None if m is None else shapes[q].motions[0] @ m @ np.linalg.inv(shapes[k].motions[0])

        layouts = [(t, {i: m for i, m in d.items() if i in chosen}) for t, d, _ in _saved_layouts(parts)] if use_saved else []
        layouts += [("the slicer's assembly view", {i: m for i, m in d.items() if i in chosen}) for d in _whole_view(parts)] if use_saved else []
        if use_saved:
            layouts.append(("the coordinates the files kept", {i: m for i, m in _kept_coordinates(parts).items() if i in chosen}))

        def propose(a, k, m, worth, kind):
            """Note a place of group k on group a for the pairs of parts that meet there."""
            pairs = []
            for i, x in g.members(a).items():
                for j, y in g.members(k).items():
                    rel = np.linalg.inv(x) @ m @ y
                    lo, hi = _box(pieces.bounds(j), rel)
                    p, q = pieces.bounds(i)
                    common = np.minimum(hi, q) - np.maximum(lo, p)
                    if (common > -0.5).all():
                        pairs.append((float(np.prod(common + 1)), i, j, rel))
            for _, i, j, rel in sorted(pairs, key=lambda x: -x[0])[:3]:
                ev.add(i, j, rel, worth, kind)

        def outlines():
            """Compare the outlines of the cut faces of all parts that are not together yet."""
            own = dict(zip(rows, native.shared(lambda i: pieces[i].outline, rows)))
            order = sorted(rows, key=lambda i: -single(i).area)
            pairs = [(i, j) for n, i in enumerate(order) for j in order[n + 1:] if g.of[i] != g.of[j]]
            gap = 2.2 * max(single(i).radius for i in rows)
            row = seams.Row({i: own[i] for i in order}, {i: pieces.bounds(i) for i in order}, gap)
            progress(0.1, "Comparing the outlines of the cut faces")
            todo = [j for j in order if len(own[j].x)] if len(set(g.of[i] for i in rows)) > 1 else []

            def compare(j):
                if cancelled():
                    raise Cancelled()
                return row.matches(own[j], single(j).centre, single(j).radius)
            for i in order:
                single(i)
            if todo:
                row.tree = seams._tree(row)
            for j, found in zip(todo, native.shared(compare, todo)):
                for i, m, length in found:
                    if g.of[i] != g.of[j] and single(i).area >= single(j).area:
                        ev.add(i, j, m, length, OUTLINE)
            # The shape of a plain face says little. Among many parts chance matches would push better places aside.
            if len({g.of[i] for i in rows}) < 4:
                plain = {i: flats.faces(single(i)) for i in rows}
                for i, j in pairs:
                    if g.of[i] != g.of[j]:
                        for share, m in flats.matches(single(i), single(j), 3, plain[i], plain[j]):
                            if share > 0.85:
                                ev.add(i, j, m, share ** 4 * min(plain[i][0][0], plain[j][0][0]), FACES)
            for _, layout in layouts:
                for (i, j) in pairs:
                    if i in layout and j in layout:
                        propose(g.of[i], g.of[j], g.at[i] @ np.linalg.inv(layout[i]) @ layout[j] @ np.linalg.inv(g.at[j]), 1.0, LAYOUT)

        def scout(new=None):
            """Search every part once against all others. What fits where is remembered, also when groups grow.
            new: groups that came apart since; only places with one of them are still unknown."""
            done_scouts.clear()
            scene = contact.Scene({k: shapes[k] for k in alive})
            for at, k in enumerate(sorted(alive, key=lambda k: -shapes[k].area)):
                if time.time() - t0 > budget:
                    return
                base.update({i: k for i in g.members(k)})
                say = "Looking for the places of '%s' (%d of %d)" % (parts[first(k)].name, at + 1, len(alive))
                progress(0.18 + 0.12 * at / len(alive), say)
                small = {q for q in alive if q == k or shapes[q].area < 0.98 * shapes[k].area}
                if new is not None and k not in new:
                    small |= set(alive) - new
                if len(small) == len(alive):
                    continue
                twin_of = next((q for q in done_scouts if len(shapes[q].pieces) == 1 == len(shapes[k].pieces) and twin(k, q) is not None), None)
                if twin_of is not None:
                    m = _lay_on(pieces[first(k)], pieces[first(twin_of)])
                    for p in ev.lists.get(first(twin_of), {}).get(SURFACE, []):
                        if p.fixed != first(k):
                            ev.add(p.fixed, first(k), p.matrix @ m, p.worth, SURFACE)
                    continue
                for q, s, m in scene.places(shapes[k], small, more=end_to_end(scene, shapes[k]), cancelled=cancelled):
                    propose(q, k, m, s * shapes[k].area, SURFACE)
                if cancelled():
                    raise Cancelled()
                done_scouts.append(k)

        base: dict = {}                         # the group each part was in when all places on single groups were searched

        def between(core, k, since: int):
            """The free surface where a place for k can touch several of the groups that were searched one by one, or None
            when there is none. since: only what the pieces from this one on have brought."""
            s = shapes[core]
            of = {id(q): i for i, q in pieces.done.items()}
            rows = [of.get(id(q), -1) for q in s.pieces]
            groups = {}
            for n, i in enumerate(rows):
                groups.setdefault(base.get(i, i), []).append(n)
            if len(groups) < 2 or since >= len(s.pieces):
                return None
            reach = 1.5 * shapes[k].radius
            pick = [q.p[:: max(len(q.p) // 1500, 1)] @ m[:3, :3].T + m[:3, 3] for q, m in zip(s.pieces, s.motions)]
            _, first_, back = np.unique(np.floor(s.p / (0.15 * reach)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
            at_ = s.p[first_]                   # one point for each small cell is enough to tell what is near
            near = np.zeros(len(at_), int)
            for g_ in groups.values():
                near += cKDTree(np.concatenate([pick[n] for n in g_])).query(at_, distance_upper_bound=reach, workers=-1)[0] < reach
            ok = near > 1
            if since:
                ok &= cKDTree(np.concatenate(pick[since:])).query(at_, distance_upper_bound=reach, workers=-1)[0] < reach
            ok = ok[back.ravel()]
            return s.only(ok) if ok.sum() > 20 else None

        stamps: dict = {}                       # how much was known about a pair when it was last judged
        done_scouts: list = []
        searched: dict = {}                     # (group, group) -> their sizes when one was searched all over the other
        late_look = False                       # search the grown figure too, for what fits only between several parts

        laid: dict = {}

        def lay(a, b):
            if (a, b) not in laid:
                laid[a, b] = _lay_on(pieces[a], pieces[b]) if _equal(pieces[a], pieces[b]) else None
            return laid[a, b]

        def same_figure(at, own) -> bool:
            key = frozenset(at), frozenset(own)
            if len(at) != len(own) or len(at) < 2:
                return False
            if key not in figures:
                figures[key] = twice(at, own)
            return figures[key]
        figures: dict = {}

        def twice(at, own) -> bool:
            """Whether two groups hold equal parts in the same arrangement: the figure is there twice. Flat sides of
            two such copies can lie flush against each other just like the two sides of a cut."""
            areas = [sorted(pieces.shape(q).area for q in x) for x in (at, own)]
            if not np.allclose(*areas, rtol=0.01):
                return False
            i = min(at, key=lambda q: -pieces.shape(q).area)
            for j in own:
                if lay(j, i) is None:
                    continue
                over = at[i] @ lay(j, i) @ np.linalg.inv(own[j])       # the second figure laid on the first
                left = set(own) - {j}
                for a in at:
                    if a != i:
                        hit = next((b for b in left if lay(b, a) is not None and
                                    _looks_same(over @ own[b], at[a] @ lay(b, a), pieces.shape(b))), None)
                        if hit is None:
                            break
                        left.discard(hit)
                else:
                    return True
            return False

        apart: dict = {}                        # (part, part) -> the places of the second on the first, searched as a pair

        def pairwise(core, k, own):
            """Places of a larger group from a search of its parts on the single parts of the figure. A search of all parts at
            once is coarser and can miss the right one. Each pair is searched once."""
            if len(own) < 2 or core != max(alive, key=lambda q: shapes[q].area) or shapes[k].area < 0.02 * shapes[core].area:
                return []
            out = []
            for j, n in own.items():
                if single(j).area < 0.2 * shapes[k].area:
                    continue
                for i, m in g.members(core).items():
                    if single(i).area < 0.3 * single(j).area:
                        continue
                    if (i, j) not in apart:
                        if cancelled():
                            raise Cancelled()
                        a, b = single(i), single(j)
                        found = contact.places(a, b, keep=30, cancelled=cancelled, more=end_to_end(a, b))[1]
                        apart[i, j] = [(f.score, f.matrix) for f in ev.judge_group(a, b, found) if f.lock > 0.6 or f.flow > 0.6]
                    known = apart[i, j]
                    if ALL_TURNS:               # which way round a symmetric plug sits only matters for what hangs on it
                        known = known + [(f.score, f.matrix) for f, _ in ev.fits.get((i, j), ())] + [
                            (f.score, np.linalg.inv(f.matrix)) for f, _ in ev.fits.get((j, i), ())]
                        known = [(q, a @ x @ b) for q, x in known for a in (turned(i) if len(shapes[core].pieces) > 1 else (np.eye(4),)) for b in turned(j)]
                    out += [(q, m @ x @ np.linalg.inv(n)) for q, x in known]
            best: list = []
            for q, x in sorted(out, key=lambda x: -x[0]):
                if len(best) >= 240:
                    break
                if not any(_same_pose(x, y, shapes[k]) for y in best):
                    best.append(x)
            if len(best) > 40:                  # a quick look tells which of them are worth a careful one
                score = np.concatenate([settle(shapes[core], shapes[k], best[a:a + 80], 0.5, 1, 600, 1200)[0] for a in range(0, len(best), 80)])
                best = [best[a] for a in np.argsort(-score)[:40]]
            return best

        def turned(i) -> list:
            if i not in ways:
                ways[i] = turns(single(i)) if single(i).area < 20000 else [np.eye(4)]
            return ways[i]
        ways: dict = {}

        def other_turns(core, k, m, without=()) -> list:
            """Places like m, with k turned on a symmetric plug that one of the groups brought along. Each is measured."""
            at, own = ({i: x for i, x in g.members(q).items() if i not in without} for q in (core, k))
            a, b, out = pieces.group_seen(at) if without else shapes[core], pieces.group_seen(own) if without else shapes[k], []
            back = np.linalg.inv(m)

            def same(shape, x) -> bool:         # whether the motion x lays the shape on itself
                p = shape.p[:: max(len(shape.p) // 1500, 1)] @ x[:3, :3].T + x[:3, 3]
                if ((p < shape.lo - 1) | (p > shape.hi + 1)).any(1).mean() > 0.05 or (shape.closest(p[::40])[0] > 0.5).mean() > 0.15:
                    return False                # a few points tell nearly always
                return np.percentile(shape.closest(p)[0], 98) < 0.3
            pivots = [(i, x) for i, x in at.items() if len(at) > 1 and pieces[i].area < 0.5 * a.area] + [
                (j, m @ x) for j, x in own.items() if len(own) > 1 and pieces[j].area < 0.5 * b.area]
            for i, x in pivots:
                other, where = (b, back @ x) if i in at else (a, x)
                p = single(i).p[:: max(len(single(i).p) // 400, 1)] @ where[:3, :3].T + where[:3, 3]
                near = ((p > other.lo - 0.3) & (p < other.hi + 0.3)).all(1)
                if near.mean() < 0.15 or (other.closest(p[near])[0] < 0.3).sum() < 0.15 * len(p):
                    continue                    # it does not sit in the other group
                for t in turned(i)[1:]:
                    n = x @ t @ np.linalg.inv(x) @ m
                    if any(_same_pose(n, y, b) for y in (m, *(f.matrix for f in out))) or same(b, back @ n) or same(a, n @ back):
                        continue
                    out.append(measure(a, b, n))
            return sorted((f for f in out if f.score > 0), key=lambda f: -f.score)

        def known_of(at, own) -> int:
            """Grows whenever something new is known about two groups."""
            return ev.version_of(at, own) + len(ev.whole)

        whole_look: dict = {}                   # (group, its size) -> how large the figure was that it was searched on as a whole
        shut: dict = {}                         # (core, k) -> [(score, pose)] of the places proposed for them, also where something is in the way

        eased: dict = {}                        # (core, k, sizes, pose) -> what became of a place once all its parts settled together

        def ease(core, k, f):
            """A square peg pushed all the way into a torso stands a few tenths of a millimetre off, and then the trousers seem
            to cut into the torso. So before a good joint is turned down for that, all parts settle together, and the
            joint is measured as it is then. No part may move far for it, and none is changed: the group settles for real
            once the place is taken."""
            at, own = g.members(core), {j: f.matrix @ m for j, m in g.members(k).items()}
            key = core, k, len(at), len(own), tuple(np.round(f.matrix, 2).ravel())
            if key not in eased:
                both, eased[key] = {**at, **own}, None
                new = relax({i: single(i) for i in both}, both, firm, clearance=True)
                back = at[core] @ np.linalg.inv(new[core])
                new = {i: back @ m for i, m in new.items()}
                if max(_shift(new[i], both[i], single(i)) for i in both) < 1.0:
                    h = measure(pieces.group({i: new[i] for i in at}), pieces.group({j: new[j] for j in own}), np.eye(4))
                    if h.overlap < 0.2 * f.overlap and h.score > f.score:
                        eased[key] = replace(h, matrix=f.matrix)
            return eased[key]

        pulled: dict = {}                       # (core, k) -> the size at which plugs were drawn back

        def drawn_back(core, k) -> list:
            """Places of a plug that had to stop earlier. The search of two parts pushes a plug to the bottom of its hole. With a
            belt around it, or on a longer pin, the real place is a little further out, and the deepest one cuts into the belt.
            So a plug that is blocked at the bottom is drawn back along its own length until nothing is in its way."""
            at, own = g.members(core), g.members(k)
            tries = []
            for i in at:
                for j in own:
                    both = [(f, f.matrix) for f, _ in ev.fits.get((i, j), ())] + [(f, np.linalg.inv(f.matrix)) for f, _ in ev.fits.get((j, i), ())]
                    small = min(single(i).area, single(j).area)
                    tries += [(f, i, j, at[i] @ x @ np.linalg.inv(own[j])) for f, x in both if f.lock > 0.9 and f.seam > 0.5 and f.area > max(40, 0.15 * small)]
            out: list = []
            for f, i, j, m in sorted(tries, key=lambda x: -x[0].area)[:6]:
                if cancelled():
                    raise Cancelled()
                if any(_same_pose(m, x, shapes[k]) for x, _ in out):
                    continue
                deepest = measure(shapes[core], shapes[k], m)
                out.append((m, None))
                if deepest.overlap < 1:
                    continue                    # nothing in its way
                a, b = single(i), single(j)
                x = np.linalg.inv(at[i]) @ m @ own[j]
                held = a.closest(b.p @ x[:3, :3].T + x[:3, 3])[0] < 0.35
                if held.sum() < 50:
                    continue
                n = b.n[held] @ x[:3, :3].T @ at[i][:3, :3].T
                pick = np.random.default_rng(4).permutation(len(shapes[k].p))[:4000]
                poses = [m]
                for way in np.linalg.eigh((n * b.w[held][:, None]).T @ n)[1].T:
                    for far in (*np.arange(-4, 0, 0.4), *np.arange(0.4, 4.1, 0.4)):
                        poses.append(m.copy())
                        poses[-1][:3, 3] += far * way
                quick = native.shared(lambda s: [glance(shapes[core], shapes[k], poses[q], pick) for q in range(*s)], native.spans(len(poses), 2))
                quick = [x for s in quick for x in s]
                some = [(touching - cut, q, poses[q]) for q, (touching, cut) in enumerate(quick) if q and cut < 0.4 * quick[0][1]]
                best = max((measure(shapes[core], shapes[k], y) for _, _, y in sorted(some, reverse=True)[:4]), key=lambda h: h.score, default=None)
                if best is None or best.score <= 0 or best.overlap > 0.3 * deepest.overlap:
                    continue
                h = measure(shapes[core], shapes[k], refine(shapes[core], shapes[k], best.matrix, 0.5))
                best = h if h.score > best.score else best
                x = np.linalg.inv(at[i]) @ best.matrix @ own[j]
                if measure(a, b, x).area > max(30, 0.15 * f.area) and best.area > 0.6 * f.area:      # it still is in the hole, and held as well as before
                    out[-1] = m, best
            return [f for _, f in out if f is not None]

        deep = False                            # whether parts of joined groups are searched on each other one by one, which is slow
        paired: dict = {}                       # (core, k) -> the size at which that was done
        bars: dict = {}

        def bar(k) -> bool:
            """Whether a group is one plain pin and nothing else."""
            i = first(k)
            if len(shapes[k].pieces) > 1:
                return False
            if i not in bars:
                bars[i] = _is_pin(pieces[i])
            return bars[i]

        def attempt(core, k, free):
            """The best places of group k on the core, worked out again only when one of them has grown."""
            old, size = seen.get((core, k, free)), (len(shapes[core].pieces), len(shapes[k].pieces))
            wide = late_look and free           # look everywhere on the figure, or only at the places proposed for the pairs
            at, own = g.members(core), g.members(k)
            news = known_of(at, own)
            pairs = wide and deep and size[1] > 1 and paired.get((core, k)) != size
            if old and old[0] == size and not pairs and (searched.get((core, k)) == size if wide else stamps.get((core, k, free)) == news):
                return old[1]
            if cancelled():
                raise Cancelled()
            if same_figure(at, own) or bar(core) and bar(k):       # two pins lie flat end to end, and that says nothing
                seen[core, k, free], stamps[core, k, free], searched[core, k] = (size, []), news, size
                return []
            for q in alive:                     # an equal part was tried here already: its places are the same
                m = twin(k, q) if free and q != k and size[1] == 1 and len(shapes[q].pieces) == 1 else None
                same = seen.get((core, q, free)) if m is not None else None
                if same and same[0] == size and (searched.get((core, q)) == size if wide else stamps.get((core, q, free)) == known_of(at, g.members(q))):
                    if wide:
                        searched[core, k] = size
                    else:
                        stamps[core, k, free] = news
                    got = [(replace(f, matrix=f.matrix @ m), c, why) for f, c, why in same[1]]
                    seen[core, k, free] = (size, got)
                    if got and got[0][1] > guess.get(k, (0,))[0]:
                        guess[k] = got[0][1:]
                    return got
            starts = ()
            if old and old[0][1] == size[1]:    # only the parts added since then are new to it
                starts = [f.matrix for f, _, _ in old[1]]
            a = parts[first(k)]
            twins = 0 if size[1] > 1 else sum(
                len(shapes[q].pieces) == 1 and q != k and abs(shapes[q].area / max(shapes[k].area, 1e-9) - 1) < 0.005 and
                parts[first(q)].color == a.color for q in {*alive, *waiting})
            done = (total + 1 - len(alive)) / total
            say = "Fitting '%s' %s (%d left)" % (a.name, "in every rotation" if wide else "at the places found", len(alive) - 1)
            progress(0.3 + 0.65 * done, say)
            known = {base.get(i) for i in at}, {base.get(i) for i in own}
            look = shapes[core]
            if wide and None not in known[0] | known[1]:
                since = searched.get((core, k), (0, 0))         # what was searched before needs no second search
                # All parts of a joined group were searched on their own already, and places() adds up what they found.
                # Only the last few groups are worth a second search as a whole.
                look = between(core, k, since[0] if since[1] == size[1] else 0) if len(known[1]) == 1 else shapes[core] if len(alive) < 6 else None
                # A large group gets one search on the whole figure, and another when the figure has grown by half: the right
                # place of a figure's second arm was the best free one, and no pair of parts had proposed it.
                if look is None and size[1] > 1 and shapes[k].area > 0.02 * shapes[core].area and core == max(alive, key=lambda q: shapes[q].area) and (
                        shapes[core].area > 1.5 * whole_look.get((k, size[1]), 0)):
                    look, whole_look[k, size[1]] = shapes[core], shapes[core].area
                if look is None and len(alive) < 4 and len(at) == len(own) == 1 and not since[1]:
                    look = shapes[core]         # the search over all parts at once can miss a place that a search of just two finds
                if since == size:
                    look = None                 # done before, and only the search part by part is new
            poses = pairwise(core, k, own) if pairs else []
            if pairs:
                paired[core, k] = size
            if wide and look is not None:
                more = [*starts, *end_to_end(look, shapes[k])]
                poses = [*poses, *contact.places(look, shapes[k], keep=60, cancelled=cancelled, more=more)[1]]
            if len(poses):
                if cancelled():
                    raise Cancelled()
                for f in ev.judge_group(shapes[core], shapes[k], poses):
                    ev.whole.append((core, k, np.linalg.inv(at[core]) @ f.matrix @ own[k], f))
                news += 1
            if True:
                turns = None if free else _own_turns(parts, g, core, k)
                stamps[core, k, free] = news
                fits = ev.places(shapes[core], at, shapes[k], own, (lambda m: True) if free else
                                 lambda m: any(np.trace(m[:3, :3].T @ r) > 1 + 2 * np.cos(np.radians(8)) for r in turns))
                if HOLES_CHOOSE:
                    shut[core, k] = ev.proposed
                got = []
                same = [(i, j) for i in at for j in own if _alike(pieces[i], pieces[j])]
                fits = [x for x in fits if all(has_room({i: at[i]}, {j: x[0].matrix @ own[j]}) for i, j in same
                                               if _equal(pieces[i], pieces[j]) or _on_top(pieces[i], at[i], pieces[j], x[0].matrix @ own[j]))]     # no two parts in one place
                if fits and fits[0][0].lock > 0.6 and fits[0][0].overlap > 0.5:     # worth a careful look before it is doubted
                    f = measure(shapes[core], shapes[k], refine(shapes[core], shapes[k], fits[0][0].matrix, 0.6))
                    if f.score > fits[0][0].score:
                        fits[0] = f, *fits[0][1:]
                if ALL_TURNS and free and fits and max(size) > 1:
                    f, kinds, agree = fits[0]
                    more = [measure(shapes[core], shapes[k], refine(shapes[core], shapes[k], x.matrix, 0.5))
                            for x in other_turns(core, k, f.matrix)[:3] if x.score > 0.5 * f.score]
                    fits = sorted(fits + [(x, kinds, 1) for x in more if not any(_same_pose(x.matrix, y[0].matrix, shapes[k]) for y in fits)], key=lambda x: -x[0].score)
                if fits and max(size) > 1 and fits[0][0].overlap > 1:
                    for n, (f, kinds, agree) in enumerate(fits[:2]):
                        if f.lock > 0.7 and f.overlap > 1 and f.score > 0.5 * fits[0][0].score and confidence(f, 0.0, shapes[k].area, not free, len(rows) < 4)[1].startswith("it cuts"):
                            fits[n] = ease(core, k, f) or f, kinds, agree
                    fits.sort(key=lambda x: -x[0].score)
                # Three or more equal parts, such as the plugs of a row of holes: the flat side of one always fits that of another.
                row = None
                if size[1] == 1:
                    own_kind = [i for i in at if parts[i].color == a.color and _equal(pieces[i], pieces[first(k)])]
                    if own_kind and twins + len(own_kind) > (2 if size[0] == 1 else 1):     # a single core is one of the twins
                        row = pieces.group_seen({i: at[i] for i in own_kind})
                    elif size[0] == 1 and not twins and sum(parts[first(q)].color == a.color == parts[first(core)].color and len(shapes[q].pieces) == 1 and q != core and
                                                            _equal(pieces[first(q)], pieces[first(core)]) for q in {*alive, *waiting}) > 1:
                        row = shapes[core]      # and so does the flat side of an odd one among them
                stacked = []
                for f, kinds, agree in fits:
                    rivals = sorted((x[0].score for x in fits if x[0] is not f and not (
                        f.fade > 0.15 and x[0].score > 0.78 * f.score and _play(shapes[core], shapes[k], f.matrix, x[0].matrix))), reverse=True)
                    c, why = confidence(f, rivals[twins] if len(rivals) > twins else 0.0, shapes[k].area, not free, len(rows) < 4)
                    if LAYOUT in kinds and c > 0.1:         # the file has it there too, and that is not by chance
                        c, why = c ** 0.35, "" if c ** 0.35 > 0.9 else why
                    f.notes = [EVIDENCE[x] for x in sorted(kinds)] + (["%d neighbours agree" % agree] if agree > 1 else [])
                    if row is not None and (h := measure(row, shapes[k], f.matrix)).area > 0.5 * f.area and h.lock < 0.85:
                        stacked.append((f, min(c, 0.3), "it only lies flat against an equal part, which fits everywhere"))
                        continue
                    got.append((f, c, why))
                got += stacked
            if not free and search_free and got and got[0][1] >= SURE and turns_freely(shapes[core], shapes[k], got[0][0].matrix):
                # Its contact fits other turns too. Its own turn counts, unless another one is clearly better.
                other = attempt(core, k, True)
                if other and other[0][0].score > 1.04 * got[0][0].score:
                    got = other
            seen[core, k, free] = (size, got)
            if got:
                f, c, why = got[0]
                doubts[first(core), first(k)] = c, why, f.area
            if wide:
                searched[core, k] = size
            if got and got[0][1] > guess.get(k, (0,))[0]:
                guess[k] = got[0][1:]
            return got

        def send_away(out, core, k):
            """Take parts out of two groups that are about to be joined. They look for another place."""
            for i in out:
                journal.append("Taken back: '%s' gave way to a larger joint between '%s' and '%s'" % (parts[i].name, parts[first(core)].name, parts[first(k)].name))
                g.of[i] = i
                mark(i, UNPLACED, 0.0)
                result[i].evidence = []
                alive.append(i)
                shapes[i] = pieces.group(g.members(i))
            for q in (core, k):
                shapes[q] = pieces.group(g.members(q))
            for key in [x for x in seen if x[0] in (core, k) or x[1] in (core, k)]:
                del seen[key]
            ev.cache.clear()

        def accept(core, k, got, basis):
            f, c, why = got[0]
            if HOLES_CHOOSE and basis == MATCHED and max(len(shapes[core].pieces), len(shapes[k].pieces)) > 1 and f.overlap > 1:
                # The joint is clear, and small parts that were put in its way before are not.
                at, own = g.members(core), {j: f.matrix @ m for j, m in g.members(k).items()}
                out = in_the_way(at, own, core, k, 0.1)
                if out and all(pieces[i].area < f.area for i in out) and (core, k, frozenset(out)) not in pushed:
                    pushed.add((core, k, frozenset(out)))
                    send_away(out, core, k)
            moved_in = set(g.members(k))
            large = min(len(moved_in), len(g.members(core))) > 2 or (len(moved_in) + len(g.members(core))) % 6 == 0
            what = "'%s'" % parts[first(k)].name + (" and %d parts with it" % (len(moved_in) - 1) if len(moved_in) > 1 else "")
            journal.append("%s: %s to '%s', confidence %.0f %%, %.0f mm\u00b2 of contact, because %s%s" % (
                "Taken as a guess" if basis == UNCERTAIN else "Taken", what, parts[first(core)].name, 100 * c, f.area,
                " and ".join(dict.fromkeys(f.notes)) or "its surfaces fit there", ". Doubt: " + why if why else ""))
            larger = shapes[k].area > shapes[core].area
            for q, m in zip(shapes[k].pieces, shapes[k].motions):
                shapes[core].add(q, _clean(f.matrix @ m))
            _accept(g, core, k, f, c, why, [(q.matrix @ np.linalg.inv(f.matrix), cc) for q, cc, _ in got[1:4]], mark, result, basis, larger)
            for i in g.members(core):
                if i in moved_in:
                    result[i].evidence = [*result[i].evidence, *f.notes]
            alive.remove(k)
            if large or any(key[:2] == (core, k) and x is not None and np.array_equal(x.matrix, f.matrix) for key, x in eased.items()):
                settle_all(core)

        def settle_all(core):
            """Let all joints of a figure settle together, so that small errors do not add up along it."""
            at = g.members(core)
            new = relax({i: single(i) for i in at}, at, firm, clearance=True)
            back = np.linalg.inv(new[core])             # the first part stays the frame of its group
            new = {i: _clean(back @ m) for i, m in new.items()}
            sum_of = lambda q: sum(f.score for f in contacts(parts, q, pieces, cancelled).values()) if len(at) < 12 else 0.0
            if max(_shift(new[i], at[i], single(i)) for i in at) < 0.02 or sum_of(new) < sum_of(at):
                return
            for i, m in new.items():
                g.at[i] = m
            shapes[core] = pieces.group(new)
            ev.cache.clear()

        def clear(core, k, got) -> bool:
            """Whether the best place is beyond doubt: it holds the part, or a flat face whose whole outline lines up.
            The same faces of two equal parts, or of a left and a right one, line up as well, so those have to wait."""
            if not got or got[0][1] < CLEAR:
                return False
            if got[0][0].lock > 0.75:
                return True
            return got[0][0].flow > 0.8 and not any(abs(pieces[i].area / pieces[j].area - 1) < 0.01 for i in g.members(core) for j in g.members(k))

        def results_on(core, k):
            """What the parts that still wait fit on the same group, as far as it was worked out: (part, its places)."""
            for (a, q, _), (size, got) in list(seen.items()):
                if a == core and q != k and q in alive and q not in backup and got and size[1] == len(shapes[q].pieces):
                    yield q, got

        def same_spot(k, m, q, n) -> bool:
            """Whether two groups cannot both be there."""
            for i, x in g.members(k).items():
                for j, y in g.members(q).items():
                    a, b = _box(pieces.bounds(i), m @ x), _box(pieces.bounds(j), n @ y)
                    if (a[0] < b[1]).all() and (b[0] < a[1]).all():
                        if pieces.over(i, m @ x, j, n @ y, 0.1 * min(pieces[i].volume, pieces[j].volume)):
                            return True
            return False

        def outbid(core, k, f) -> bool:
            """Whether another part that still waits fits the same spot clearly better. An eye finds some hold in the hole of a
            button as well, and nobody would notice until the button is left over."""
            def wins(q, x, c, at) -> bool:
                return x.score > 1.25 * f.score and c >= LIKELY and max(x.seam, x.flow) >= max(f.seam, f.flow) - 0.1 and same_spot(k, f.matrix, q, at)
            if any(wins(q, x, c, x.matrix) for q, got in results_on(core, k) for x, c, _ in got[:3]):
                return True
            # A larger group is never laid on a smaller one, but it may want the same hole: the torso of a clown and its
            # head had the same square peg, and the head took the hole in the trousers.
            return any(wins(q, x, c, np.linalg.inv(x.matrix)) for (q, b, _), (size, got) in list(seen.items())
                       if b == core and q != k and q in alive and q not in backup and got and size[0] == len(shapes[q].pieces) for x, c, _ in got[:3])

        def shared_out(core, k, got):
            """Two parts may want the same two spots, as a left and a right button. Each alone hardly tells them apart, but
            what both say adds up: the other spot only counts as far as the other part would not miss it."""
            if len(got) < 2 or got[0][1] < LIKELY or got[0][2] != "another position fits almost as well":
                return got
            f, c, why = got[0]
            other = got[1][0]
            if len(got) > 2 and got[2][0].score > 0.78 * f.score:
                return got                      # more than two spots
            for q, theirs in results_on(core, k):
                x = theirs[0][0]
                if theirs[0][1] < LIKELY or not 0.8 < x.score / f.score < 1.25 or not same_spot(k, other.matrix, q, x.matrix):
                    continue
                here = max((y.score for y, *_ in theirs[1:] if same_spot(k, f.matrix, q, y.matrix)), default=0.0)
                better, why = confidence(f, other.score + here - x.score, shapes[k].area, False, len(rows) < 4)
                if better > c:
                    return [(f, better, why), *got[1:]]
            return got

        def left_over(core, k, f) -> bool:
            """Whether k is the copy of a large part, and the one in the figure sits much deeper in its place."""
            if k not in backup or len(shapes[k].pieces) > 1:
                return False
            at, i = g.members(core), first(k)
            for j in at:
                if parts[i].color == parts[j].color and _equal(pieces[i], pieces[j]) and len(at) > 1:
                    if f.share < 0.6 * measure(pieces.group({q: m for q, m in at.items() if q != j}), pieces.shape(j), at[j]).share:
                        return True
            return False

        def grow(core) -> bool:
            """Add every smaller group that clearly fits and interlocks. True when there was one."""
            nonlocal late, deep
            grown = False
            moved = True
            while moved and not late:
                moved = False
                for free, deep in ((False, False), (True, False), *([(True, True)] if late_look and (len(alive) <= 4 or len(apart) < len(rows) and time.time() - t0 < budget / 2) else [])) if search_free else ((False, False),):
                    for k in sorted((k for k in alive if k != core and shapes[k].area <= shapes[core].area), key=lambda k: -shapes[k].area):
                        if time.time() - t0 > budget:
                            late, deep = True, False
                            return grown
                        got = shared_out(core, k, attempt(core, k, free))
                        if clear(core, k, got) and not left_over(core, k, got[0][0]) and not outbid(core, k, got[0][0]):
                            if result[first(core)].basis == UNPLACED:
                                mark(first(core), KEPT, 1.0)
                            accept(core, k, got, MATCHED)
                            moved = grown = True
                    if moved:
                        break                   # the new surfaces may settle others without turning them
            deep = False
            return grown

        def best_place(core, k):
            got = attempt(core, k, False)
            return attempt(core, k, True) if search_free and not clear(core, k, got) else got

        def in_the_way(at, own, core, k, share: float = 0.05) -> set:
            """The parts that the places of two groups leave no room for, the smaller one of each pair. Empty when one of them cannot give way."""
            out = set()
            for i, x in sorted(at.items(), key=lambda x: x[0] != core):     # the two that must stay come first
                for j, y in sorted(own.items(), key=lambda x: x[0] != k):
                    s = i if pieces[i].volume < pieces[j].volume else j
                    a, b = _box(pieces.bounds(i), x), _box(pieces.bounds(j), y)
                    if s in out or (a[0] > b[1]).any() or (b[0] > a[1]).any():
                        continue
                    if pieces.over(i, x, j, y, max(share * pieces[s].volume, 1.0)):
                        if s in (core, k) or result[s].basis not in (MATCHED, UNCERTAIN):
                            return set()
                        out.add(s)
            return out

        def make_way(core, k, got) -> bool:
            """A small plug may sit in a hole that a peg of a large part fills. When a much better joint is only blocked by
            such parts, they leave their place and look for another one."""
            f = got[0][0] if got else None
            key = core, k, len(shapes[core].pieces), len(shapes[k].pieces), ev.version_of(g.members(core), g.members(k))
            if key in pushed or len(shapes[core].pieces) == len(shapes[k].pieces) == 1:     # of two single parts none can give way
                return False
            pushed.add(key)
            tight = f is not None and f.lock >= 0.7 and f.overlap >= max(1.0, 0.02 * f.area)
            at, mine, best = g.members(core), g.members(k), None
            for worth, m in ([(f.score, f.matrix)] if tight else []) + shut.get((core, k), []):
                if best and worth < 0.5 * best[0].score:
                    break
                own = {j: m @ x for j, x in mine.items()}
                out = in_the_way(at, own, core, k)
                if not out:
                    continue
                rest = pieces.group_seen({i: x for i, x in at.items() if i not in out}), pieces.group_seen({j: x for j, x in mine.items() if j not in out})
                h = measure(*rest, m)
                if h.score < 0.4 * max(worth, best[0].score if best else 0, 1.5 * f.score if f else 0):
                    continue
                h = measure(*rest, refine(*rest, m, 0.5))
                if h.lock >= 0.7 and all(pieces[i].area <= h.area for i in out) and (best is None or h.score > best[0].score) and (
                        f is None or h.score > 1.5 * f.score) and confidence(h, 0.0, rest[1].area, False)[0] >= CLEAR:
                    best = h, out, rest
            if best is None:
                return False
            f, out, _ = best
            if (core, k, frozenset(out)) in pushed or ALL_TURNS and any(x.score > 0.8 * f.score for x in other_turns(core, k, f.matrix, out)):
                return False                    # sent away once already, or it is open which way round the larger joint goes
            pushed.add((core, k, frozenset(out)))
            send_away(out, core, k)
            return True
        pushed: set = set()

        def better_elsewhere(core, k, f, depth) -> bool:
            """Whether group k holds clearly better on another group. Where the outlines run together that is not asked.
            A foot also stands well on the coffee in a cup, but better on its leg."""
            if f.seam > 0.6 or f.flow > 0.6:
                return False
            ev.look(g.members(k), max(depth, 5), {a for a in chosen if g.of[a] not in (k, core)})
            for q in alive:
                if q not in (core, k) and q not in backup:
                    a, b = (q, k) if shapes[q].area >= shapes[k].area else (k, q)
                    if ev.promise(g.members(a), g.members(b)) > 0:
                        got = best_place(a, b)
                        if got and got[0][1] >= LIKELY and got[0][0].score > 1.1 * f.score:
                            return True
            return False

        def draw(core, k) -> bool:
            """Propose the places of drawn back plugs, once for every size of the two groups."""
            at, own = g.members(core), g.members(k)
            size = len(at), len(own)
            if not search_free or max(size) < 2 or pulled.get((core, k)) == size:
                return False
            pulled[core, k] = size
            found = drawn_back(core, k)
            for f in found:
                ev.whole.append((core, k, np.linalg.inv(at[core]) @ f.matrix @ own[k], f))
            return len(found) > 0

        def join_best() -> bool:
            """Join what clearly fits, the best evidence of the whole model first. Few proposals are checked at first,
            and more only where nothing clear came of them."""
            nonlocal late
            grown = False
            depths = (1, 4, 12, 40) if search_free else (12, 40)
            for depth in depths:
                fresh = True
                while fresh:
                    fresh = False
                    for k in sorted(alive, key=lambda k: -shapes[k].area)[1:]:      # the largest one is looked at from the others
                        if time.time() - t0 > budget:
                            late = True
                            return grown
                        ev.look(g.members(k), depth, {a for a in chosen if g.of[a] != k})
                    order = sorted(alive, key=lambda k: -shapes[k].area)
                    pairs = [(ev.promise(g.members(core), g.members(k)), core, k) for n, core in enumerate(order) for k in order[n + 1:] if core not in backup]
                    changed: set = set()
                    pairs = sorted((x for x in pairs if x[0] > 0), reverse=True)
                    for n, (worth, core, k) in enumerate(pairs):
                        if n % 8 == 0:          # the next few pairs, side by side
                            ev.ahead([(shapes[a], g.members(a), shapes[b], g.members(b)) for _, a, b in pairs[n:n + 8]
                                      if not {a, b} & changed and stamps.get((a, b, True)) != known_of(g.members(a), g.members(b))])
                        if core in changed or k in changed:
                            continue
                        if time.time() - t0 > budget:
                            late = True
                            return grown
                        got = shared_out(core, k, best_place(core, k))
                        if not clear(core, k, got) and depth == depths[-1] and draw(core, k):
                            got = shared_out(core, k, best_place(core, k))
                        if not clear(core, k, got):
                            if depth < depths[-1] or not make_way(core, k, got):      # slow, so only when all else is done
                                continue
                            got = shared_out(core, k, best_place(core, k))
                            if not clear(core, k, got):
                                continue
                        if ev.look(g.members(k), max(depth, 5), g.members(core)):       # before it is final: is there another place as good?
                            got = shared_out(core, k, best_place(core, k))
                        if clear(core, k, got) and (better_elsewhere(core, k, got[0][0], depth) or outbid(core, k, got[0][0])):
                            continue
                        if clear(core, k, got) and not left_over(core, k, got[0][0]):
                            if result[first(core)].basis == UNPLACED:
                                mark(first(core), KEPT, 1.0)
                            accept(core, k, got, MATCHED)
                            fresh = grown = True
                            changed |= {core, k}
            return grown

        def by_layout() -> bool:
            """An exploded layout is wrong as a whole, but groups of parts often still lie right in it. The parts that
            are placed tell where the layout's frame went, and the frame tells where the others belong."""
            for title, layout in layouts:
                for core in sorted(alive, key=lambda k: -shapes[k].area):
                    at = g.members(core)
                    frames: list = []
                    for i in sorted((i for i in at if i in layout), key=lambda i: -pieces[i].area):
                        m = at[i] @ np.linalg.inv(layout[i])
                        for x in frames:
                            if _shift(m @ layout[i], x[0] @ layout[i], single(i)) < 0.8:
                                x[1].append(i)
                                break
                        else:
                            frames.append((m, [i]))
                    for m, who in sorted(frames, key=lambda x: -len(x[1])):
                        for k in sorted((k for k in alive if k != core and k not in backup), key=lambda k: -shapes[k].area):
                            j = next((j for j in g.members(k) if j in layout), None)
                            if j is None or shapes[k].area > shapes[core].area:
                                continue
                            t = m @ layout[j] @ np.linalg.inv(g.at[j])
                            key = frozenset(at), frozenset(g.members(k)), title, who[0]
                            if key in asked:
                                continue
                            asked.add(key)
                            start = measure(shapes[core], shapes[k], t)
                            if start.area < max(2, 0.004 * shapes[k].area) or start.overlap > max(0.1 * start.area, 0.5):
                                continue
                            f = ev.fine(shapes[core], shapes[k], t, 0.5)
                            if _shift(f.matrix, t, shapes[k]) > 0.8 or f.overlap > max(0.1 * f.area, 0.5):
                                continue
                            if not all(has_room({x: at[x]}, {y: f.matrix @ o}) for x in at for y, o in g.members(k).items() if _on_top(pieces[x], at[x], pieces[y], f.matrix @ o)):
                                continue
                            c, why = confidence(f, 0.0, shapes[k].area, True)
                            if c < (0.25 if len(who) > 1 else 0.6):
                                continue
                            f.notes = ["%s: it agrees with %s of '%s'" % (title, "%d placed parts, such as that" % len(who) if len(who) > 1 else "the place", parts[who[0]].name)]
                            if result[first(core)].basis == UNPLACED:
                                mark(first(core), KEPT, 1.0)
                            accept(core, k, [(f, 0.95 if len(who) > 1 else 0.85, "")], SAVED)
                            return True
            return False
        asked: set = set()

        def settled_by_layout() -> bool:
            """Each part that finds its place this way can tell where the next one belongs."""
            changed = False
            while len(alive) > 1 and not late and by_layout():
                changed = True
            return changed

        def set_free() -> bool:
            """Everything sure is in place now. Whatever still touches nothing was perhaps only laid out
            there for printing, so it may look for a better place."""
            changed = False
            for core in {g.of[i] for layout in loose for i in layout}:
                at = g.members(core)
                near: dict = {i: {i} for i in at}
                for (i, j), f in contacts(parts, at, pieces, cancelled).items():
                    if f.area > max(2, 0.004 * min(pieces[i].area, pieces[j].area)):
                        near[i].add(j)
                        near[j].add(i)
                sets, left = [], set(at)
                while left:
                    own, todo = set(), {left.pop()}
                    while todo:
                        own |= todo
                        todo = set().union(*(near[i] for i in todo)) - own
                    left -= own
                    sets.append(own)
                if len(sets) < 2:
                    continue
                changed = True
                alive.remove(core)
                for own in sets:                # all of them first, or a set would still count parts of the next one as its own
                    for i in own:
                        g.of[i] = min(own)
                for own in sets:
                    if len(own) == 1 and result[min(own)].basis == SAVED:
                        mark(min(own), UNPLACED, 0.0)
                    alive.append(min(own))
                    shapes[min(own)] = pieces.group(g.members(min(own)))
                for key in [x for x in seen if x[0] in at or x[1] in at]:
                    del seen[key]
                ev.cache.clear()
                for i in at:
                    guess.pop(i, None)
            return changed

        def clear_out() -> bool:
            """A part without a place may belong where small parts sit that nothing firm holds. It gets the spot when it
            fits much better there than they do, and they look for another one."""
            core = max(alive, key=lambda q: shapes[q].area)
            at = g.members(core)
            wait = [k for k in alive if k != core and k not in backup and len(g.members(k)) == 1]
            if not wait or len(at) < 4:
                return False
            hold = doubtful([i for i in at if result[i].basis == MATCHED], at, pieces, cancelled)
            firm = {i: m for i, m in at.items() if i not in hold}
            if not hold or core not in firm:
                return False
            base_ = pieces.group(firm)
            for k in sorted(wait, key=lambda q: -shapes[q].area):
                for f, *_ in ev.places(base_, firm, shapes[k], g.members(k)):
                    if max(f.seam, f.flow) < 0.6 or f.lock < 0.75 or f.overlap > 0.02 * pieces[k].volume:
                        continue
                    out = {i for i in hold if pieces.over(k, f.matrix, i, at[i], 0.1 * min(pieces[i].volume, pieces[k].volume))}
                    if not out or (k, frozenset(out)) in cleared or any(f.score < 1.3 * hold[i] for i in out):
                        continue
                    if not has_room({i: m for i, m in firm.items()}, {k: f.matrix}):
                        continue
                    cleared.add((k, frozenset(out)))
                    send_away(out, core, k)
                    accept(core, k, [(f, 0.75, "")], MATCHED)
                    return True
            return False

        def other_hole() -> bool:
            """Two equal plugs can sit in the two halves of one joint, each of them well. Then that joint does not close, and the
            next one has no plug. Before anything is guessed, one plug after the other tries another hole that fits it as well.
            When that lets nothing fit, it goes back."""
            nonlocal moved_plug

            def put(i, m):
                core = g.of[i]
                g.at[i] = m
                shapes[core] = pieces.group(g.members(core))
                for key in [x for x in seen if core in x[:2]]:
                    del seen[key]
                ev.cache.clear()
            if moved_plug:
                i, m, groups = moved_plug
                moved_plug = None
                if len(alive) >= groups and g.of[i] in alive and len(g.members(g.of[i])) > 1:
                    put(i, m)
                    journal.append("Put back: '%s', because the other hole did not help" % parts[i].name)
            plugs = [i for i in rows if result[i].basis == MATCHED and i not in swapped and g.of[i] in alive and g.of[i] not in backup and i != g.of[i]
                     and len(g.members(g.of[i])) > 1 and _is_pin(pieces[i])]
            for i in plugs:
                core = g.of[i]
                if not any(j != i and g.of[j] != core and _equal(pieces[i], pieces[j]) for j in plugs):
                    continue
                swapped.add(i)
                at = g.members(core)
                rest = {j: m for j, m in at.items() if j != i}
                base_, own = pieces.group(rest), {i: at[i]}
                now = measure(base_, pieces.group(own), np.eye(4))
                for f, *_ in ev.places(base_, rest, pieces.group(own), own):
                    if f.lock < 0.75 or f.score < 0.9 * now.score or not has_room(rest, {i: f.matrix @ at[i]}):
                        continue
                    if pieces.over(i, f.matrix @ at[i], i, at[i], 0.1 * pieces[i].volume):
                        continue                # the same hole, turned
                    moved_plug = i, at[i], len(alive)
                    put(i, _clean(f.matrix @ at[i]))
                    journal.append("Tried in another hole: '%s', which fits both equally well" % parts[i].name)
                    return True
            return False
        moved_plug, swapped = None, set()

        def share_a_plug() -> str:
            """A loose plug belongs half into one part and half into the next. When both halves of a joint have got an equal plug
            of their own, they never close. Each plug tells where its hole is, so the joint is known: the free half of one plug
            goes where the other one sits. That one is taken out and looks for another hole. Returns how sure the new joint is, or nothing."""
            stuck, sticks_out = [], {}
            for i in rows:
                k = g.of[i]
                at = g.members(k)
                if result[i].basis != MATCHED or k not in alive or k in backup or len(at) < 2 or pieces[i].volume > 0.2 * max(pieces[j].volume for j in at if j != i):
                    continue
                if not any(j != i and g.of[j] != k and _equal(pieces[i], pieces[j]) for j in rows):
                    continue
                f = measure(pieces.group({j: m for j, m in at.items() if j != i}), pieces.single(i), at[i])
                if 0.35 * pieces[i].area < f.area < 0.8 * pieces[i].area and f.lock > 0.7:
                    stuck.append(i)
                    both = pieces.group({**{j: m for j, m in at.items() if j != i}, i: at[i]})      # what is left of its surface is free
                    sticks_out[i] = both.p[both.owner == len(at) - 1].mean(0) - _at(at[i], pieces[i].p.mean(0))
            found = []
            for i in stuck:
                for j in stuck:
                    a, b = g.of[i], g.of[j]         # the plug i is taken out of a, and the one of b goes into its hole
                    key = i, j, len(g.members(a)), len(g.members(b))
                    if a == b or key in shared or shapes[a].area < shapes[b].area or not _equal(pieces[i], pieces[j]):
                        continue
                    shared.add(key)
                    if cancelled():
                        raise Cancelled()
                    at, own = {q: m for q, m in g.members(a).items() if q != i}, g.members(b)
                    host, here, there = pieces.group(at), _box_frame(pieces[i]), _box_frame(pieces[j])
                    best = []
                    out, back = (sticks_out[q] / max(float(np.linalg.norm(sticks_out[q])), 1e-9) for q in (i, j))
                    for turned in _BOX_TURNS:
                        m = g.at[i] @ here @ turned @ np.linalg.inv(there) @ np.linalg.inv(g.at[j])
                        if (m[:3, :3] @ back) @ out > -0.9:     # its free half has to point into the hole
                            continue
                        # A hole may be deeper than half a plug, so the other half comes in from outside until the faces meet.
                        long = np.ptp(pieces[i].p @ here[:3, :3], axis=0).max()
                        slid = []
                        for t in np.arange(0, long, 0.5):
                            n = m.copy()
                            n[:3, 3] += t * out
                            slid.append(measure(host, shapes[b], n))
                        f = max(slid, key=lambda f: f.score)
                        f = measure(host, shapes[b], refine(host, shapes[b], f.matrix, 0.5))
                        if f.area < 0.3 * pieces[j].area or _clash(f, pieces[j].volume):
                            continue
                        if not any(_same_pose(f.matrix, x.matrix, shapes[b]) for x in best) and has_room(at, {q: f.matrix @ m for q, m in own.items()}):
                            best.append(f)
                    best.sort(key=lambda f: -f.score)
                    if best:
                        c, why = confidence(best[0], 0.0, shapes[b].area, False)
                        if len(best) > 1 and best[1].score > 0.8 * best[0].score:       # the spot is known, which way round is not
                            c, why = min(c, 0.5), "the plug also goes in turned round"
                        found.append((c, best[0].score, i, a, b, best, why))
            # Two hands and two cuffs: a cuff that takes either hand as well does not tell which one is right. Then they stay apart.
            for c, score, i, a, b, best, why in sorted(found, key=lambda x: -x[1]):
                rival = max((x[1] for x in found if x[5] is not best and {x[3], x[4]} & {a, b}), default=0.0)
                sure = c >= SURE
                if c < LIKELY or rival > 0.8 * score:
                    continue
                best[0].notes = [*best[0].notes, "the free half of a plug goes into the hole of another equal one"]
                send_away([i], a, b)
                ways = [(best[0], c if sure else min(c, 0.6), why), *((f, 0.9 * min(c, 0.6), why) for f in best[1:3])]
                accept(a, b, ways, MATCHED if sure else UNCERTAIN)
                return MATCHED if sure else UNCERTAIN
            return ""
        shared: set = set()

        def near_view() -> bool:
            """Many files show the figure in the slicer's assembly view, but only roughly: the parts stand a few millimetres
            off, or a little apart as in a drawing. When the parts that found their place by their shape lie about where that
            view has them, the view tells about where the others belong. They are searched there only, and are judged by
            their surfaces like any other place."""
            core = max(alive, key=lambda k: shapes[k].area)
            if core in backup:
                return False
            at = g.members(core)
            for layout in rough:
                proof = [i for i in at if i in layout and result[i].basis == MATCHED]
                if len(proof) < 4:
                    continue
                way = {i: at[i] @ np.linalg.inv(layout[i]) for i in at if i in layout}      # all the same if the view were exact
                middle = {i: _at(layout[i], pieces.bounds(i).mean(0)) for i in way}
                off = lambda m: {i: float(np.linalg.norm(_at(m, middle[i]) - _at(way[i], middle[i]))) for i in way}
                lead = min(proof, key=lambda i: np.median(list(off(way[i]).values())))
                lead, far = way[lead], off(way[lead])
                size = 2 * shapes[core].radius
                agree = [i for i in proof if far[i] < 0.1 * size and _turned(way[i], lead) < 12]
                if len(agree) < max(4, 0.8 * len(proof)):
                    continue
                reach = float(np.clip(1.5 * max(far[i] for i in agree), 4, 0.12 * size))
                best = None
                for k in alive:
                    own = g.members(k)
                    shown = [i for i in own if i in layout]
                    key = k, len(own), len(at)
                    if k == core or not shown or k in backup or key in asked:
                        continue
                    asked.add(key)
                    i = max(shown, key=lambda i: pieces[i].area)
                    start = lead @ layout[i] @ np.linalg.inv(own[i])
                    # Groups whose own parts are elsewhere than the view has them are no single thing to look for.
                    if any(np.linalg.norm(_at(lead @ layout[j], pieces.bounds(j).mean(0)) - _at(start @ own[j], pieces.bounds(j).mean(0))) > reach for j in shown):
                        continue
                    steps = np.linspace(-reach, reach, 2 * int(np.clip(np.ceil(reach / 2.5), 2, 4)) + 1)
                    poses = np.repeat(start[None], len(steps) ** 3, 0)
                    poses[:, :3, 3] += np.stack(np.meshgrid(steps, steps, steps), -1).reshape(-1, 3)
                    scores, poses = settle(shapes[core], shapes[k], poses, 3.0, 30, 1500, 3000)
                    found = []
                    for n in np.argsort(-scores)[:40]:
                        if cancelled():
                            raise Cancelled()
                        m = poses[n]
                        if len(found) > 5 or any(_same_pose(m, f.matrix, shapes[k]) for f in found):
                            continue
                        f = measure(shapes[core], shapes[k], refine(shapes[core], shapes[k], m, 1.0))
                        c = shapes[k].centre
                        if np.linalg.norm(_at(f.matrix, c) - _at(start, c)) < 1.75 * reach and _turned(f.matrix, start) < 20 and f.area > 0 and not any(
                                _same_pose(f.matrix, x.matrix, shapes[k]) for x in found):
                            found.append(f)
                    found = sorted((f for f in found if has_room(at, {j: f.matrix @ m for j, m in own.items()})), key=lambda f: -f.score)
                    if not found:
                        continue
                    f = found[0]
                    f.notes = ["the slicer's assembly view shows it close by"]
                    rival = found[1].score if len(found) > 1 else 0.0
                    c, why = confidence(f, rival, shapes[k].area, False)
                    if c >= SURE:               # seen from the other side it may cut in further. Then it is no more than a guess
                        deep, doubt = confidence(replace(f, overlap=max(f.overlap, swallowed(shapes[core], shapes[k], f.matrix))), rival, shapes[k].area, False)
                        if deep < SURE:
                            c, why = 0.6, doubt
                    if c >= LIKELY and (best is None or c > best[2]):
                        best = k, f, c, why
                if best:
                    k, f, c, why = best
                    asked.difference_update([x for x in asked if x[0] != k])
                    accept(core, k, [(f, c, why)], MATCHED if c >= SURE else UNCERTAIN)
                    return True
            return False
        def as_saved() -> bool:
            """A part that found no place by its shape, in a file whose other parts are all where it has them. If its saved
            place cuts only a little further into a neighbour than a tight fit does, that is still the best place known."""
            for layout, left in refused:
                for i in left:
                    k = g.of[i]
                    if result[i].basis != UNPLACED or len(g.members(k)) > 1 or k not in alive:
                        continue
                    others = [j for j in layout if j not in left]
                    core = max({g.of[j] for j in others}, key=lambda q: shapes[q].area)
                    there = [j for j in others if g.of[j] == core]
                    if core not in alive or len(there) < max(4, 0.8 * len(others)):
                        continue
                    way = g.at[there[0]] @ np.linalg.inv(layout[there[0]])
                    if sum(_shift(way @ layout[j], g.at[j], pieces.shape(j)) < 1.0 for j in there) < 0.9 * len(there):
                        continue
                    f = measure(shapes[core], shapes[k], way @ layout[i] @ np.linalg.inv(g.at[i]))
                    if f.area < 0.02 * pieces[i].area or f.overlap > 0.12 * pieces[i].volume:
                        continue
                    f.notes = ["the file has it here"]
                    accept(core, k, [(f, 0.6, "it cuts into its neighbour a little further than a tight fit does")], UNCERTAIN)
                    notes[:] = [x for x in notes if x != "The saved position of '%s' does not fit the other parts, so it was not used." % parts[i].name]
                    return True
            return False

        asked: set = set()
        views: dict = {}
        for i in rows:
            if "assembled" in parts[i].metadata:
                views.setdefault(parts[i].source, {})[i] = _m(parts[i].metadata["assembled"]) @ np.linalg.inv(parts[i].transform)
        rough = [{i: _clean(m) for i, m in d.items() if rigid(m)} for d in views.values()] if search_free else []

        def back_to_saved() -> bool:
            """Parts that found no sure place go where the file has them, unless a sure match proved that
            the file only lays its parts out for printing."""
            changed = False
            while loose:
                layout = loose.pop(0)
                if not layout:
                    continue
                frame = {i: g.at[i] @ np.linalg.inv(m) for i, m in layout.items()}
                first_of: dict = {}
                moved = [i for i in layout if _shift(frame[i] @ layout[i], frame[first_of.setdefault(g.of[i], i)] @ layout[i], pieces.shape(i)) > 1.0]
                if moved:
                    notes.append("The file only lays some parts out side by side: '%s' fits elsewhere. "
                                 "The saved positions of parts that touch nothing were not used." % parts[moved[0]].name)
                    continue
                core = max(first_of, key=lambda k: shapes[k].area)
                for k, i in first_of.items():
                    if k == core:
                        continue
                    m = frame[first_of[core]] @ np.linalg.inv(frame[i])
                    place = {j: g.at[j] for j in g.members(core)}
                    place.update({j: m @ g.at[j] for j in g.members(k)})
                    if any(_clash(f, min(pieces[a].volume, pieces[b].volume)) for (a, b), f in contacts(parts, place, pieces, cancelled).items()
                           if (a in g.members(k)) != (b in g.members(k))):
                        continue
                    for q, own in zip(shapes[k].pieces, shapes[k].motions):
                        shapes[core].add(q, _clean(m @ own))
                    g.join(core, k, m)
                    alive.remove(k)
                    changed = True
                for i in layout:
                    if g.of[i] == core and result[i].basis == UNPLACED:
                        mark(i, SAVED, 0.85, ALONE)
            return changed

        def copies():
            """Large equal parts in two groups: [(part, its copy in the smaller group)]. Eyes, wheels and
            connector blocks are equal too, so only parts of a figure's own size count, and only in the same color."""
            big = [i for k in alive for i in g.members(k) if pieces[i].area > 0.25 * largest]
            out = []
            for i in big:
                for j in big:
                    a, b = g.of[i], g.of[j]
                    if a != b and parts[i].color == parts[j].color and _equal(pieces[i], pieces[j]) and (shapes[a].area, -i) > (shapes[b].area, -j):
                        out.append((i, j))
            return out

        def merge_copies() -> bool:
            """The file may hold a part twice, for example with and without a pocket for the filament
            change. Matching then builds half of the figure on each. Everything that sits on the copy moves
            to the first one, but only when all of it has room there: two complete figures stay two."""
            for i, j in copies():
                a, b = g.of[i], g.of[j]
                rest = [k for k in g.members(b) if k != j]
                if not rest or len(g.members(a)) < 2:
                    continue
                m = _lay_on(pieces[j], pieces[i])
                if m is None:
                    continue
                m = g.at[i] @ m @ np.linalg.inv(g.at[j])
                here = g.members(a)
                place = {**here, **{k: _clean(m @ g.at[k]) for k in rest}}
                if not has_room(here, {k: place[k] for k in rest}):
                    continue
                for k in rest:
                    g.at[k], g.of[k] = place[k], a
                alive.remove(b)
                g.of[j] = j if j not in g.of else b
                mark(j, UNPLACED, 0.0, SPARE)
                spare.add(j)
                shapes[g.of[j]] = pieces.group(g.members(g.of[j]))
                for layout in loose:
                    layout.pop(j, None)
                shapes[a] = pieces.group(g.members(a))
                for key in [x for x in seen if x[0] in (a, b) or x[1] in (a, b)]:
                    del seen[key]
                ev.cache.clear()
                notes.append("The file holds '%s' twice. The parts that were fitted to the two copies are now together on one of them." % parts[i].name)
                return True
            return False

        def open_now():
            """The pairs whose last result still holds."""
            return [(a, k, f) for (a, k, f), (size, got) in seen.items() if a in alive and k in alive and got and
                    size == (len(shapes[a].pieces), len(shapes[k].pieces))]

        def outdone(x) -> bool:
            """Whether the same part holds clearly better on another group. A close rival there lowers its confidence, but
            that is no reason to prefer a worse place without one."""
            score = seen[x][1][0][0].score
            return any(y[1] == x[1] and y[0] != x[0] and seen[y][1][0][0].score > 1.1 * score and seen[y][1][0][1] >= LIKELY for y in open_now())

        def guesses():
            """A copy that found no sure place is no part of the figure, so nothing is guessed onto it, nor it onto
            the rest. Two figures that share a large part are two of a kind, and are not guessed onto each other."""
            two = {frozenset((g.of[i], g.of[j])) for i, j in copies() if min(len(g.members(g.of[i])), len(g.members(g.of[j]))) > 1}
            return [x for x in open_now() if not {x[0], x[1]} & backup and frozenset(x[:2]) not in two and not outdone(x) and not outbid(x[0], x[1], seen[x][1][0][0])]

        def settle_found(clear: bool):
            """The time is up, but places already found are not thrown away. Those that were not compared
            with every other place are only a best guess. Places on a group that grew are checked again."""
            tried = set()
            while time.time() - t0 < 1.15 * budget:
                found = [(got[0][1], x) for x, (_, got) in seen.items()
                         if x not in tried and not {x[0], x[1]} & backup and x[0] in alive and x[1] in alive and got and got[0][1] >= (CLEAR if clear else LIKELY)]
                if not found:
                    return
                core, k, free = x = max(found, key=lambda y: y[0])[1]
                got = attempt(core, k, free)
                sure = bool(got) and got[0][1] >= CLEAR and got[0][0].lock > 0.75
                if not got or got[0][1] < LIKELY or clear and not sure:
                    tried.add(x)
                    continue
                if result[first(core)].basis == UNPLACED:
                    mark(first(core), KEPT, 1.0)
                f, c, why = got[0]
                if not sure:
                    got = [(f, min(c, 0.7), "the time limit was reached before every other place was compared"), *got[1:]]
                accept(core, k, got, MATCHED if sure else UNCERTAIN)
                tried.clear()

        # A lone copy of a large part waits, so that the others do not spread over both.
        largest = max(pieces[i].area for i in rows)
        spare: set = set()                      # copies that stay out of the figure
        for i, j in copies():
            if len(g.members(g.of[j])) == 1 and g.of[j] in alive and g.of[i] in alive and _lay_on(pieces[j], pieces[i]) is not None:
                waiting.append(j)
                alive.remove(g.of[j])
        # Loose pins that the file names as such fit many holes and say nothing about the figure. Two dozen of them in a
        # file of 75 parts were tried in every hole of every part, over and over. They look for their holes at the end.
        # A connector that holds a body together is far larger and takes part like any other piece.
        whole = sum(pieces[i].volume for i in rows)
        pins = [i for i in rows if (parts[i].metadata.get("dowel") or _JOINER.search(parts[i].name)) and pieces[i].volume < 0.001 * whole
                and g.of[i] in alive and len(g.members(g.of[i])) == 1]
        if len(pins) < len(alive) - 1:
            waiting += pins
            alive = [k for k in alive if k not in {g.of[i] for i in pins}]
        freed = guessed = False
        cleared: set = set()
        if len(alive) > 1:
            if search_free:
                while merge_copies():
                    pass
                outlines()
                join_best()                     # the slower search is only for what the cut faces leave open
                while len(alive) > 1 and not late and settled_by_layout():
                    join_best()
            if len(alive) > 1 and not late:
                scout()
        while (len(alive) > 1 or loose or waiting) and not late:
            changed = len(alive) > 1 and join_best()
            if not changed and not late and len(alive) > 1:
                changed = settled_by_layout()
            for core in sorted(alive, key=lambda k: -shapes[k].area) if late_look and not changed else ():
                if core in alive and core not in backup and not late:
                    changed |= grow(core)
                    if late_look and (changed or len(shapes[core].pieces) == 1):
                        break                   # the largest ones only, and the remembered places first again
                    if not changed and len(alive) > 8 and any(seen[x][1][0][1] >= CLEAR for x in open_now()):
                        break                   # with many parts, do not compare every one with every other first
            if changed or late:
                if late_look:
                    late_look = False
                continue
            if search_free and len(alive) > 1 and not late_look and not guessed:
                late_look = True
                continue
            # Plain flat faces can meet by chance, so these come last, and the best of them first.
            sure = [x for x in open_now() if seen[x][1][0][1] >= SURE and not left_over(x[0], x[1], seen[x][1][0][0]) and not outdone(x)
                    and not outbid(x[0], x[1], seen[x][1][0][0])]
            if sure:
                core, k, _ = best = max(sure, key=lambda x: (seen[x][1][0][0].lock > 0.75, round(float(seen[x][1][0][1]), 1), seen[x][1][0][0].score))
                if result[first(core)].basis == UNPLACED:
                    mark(first(core), KEPT, 1.0)
                accept(core, k, seen[best][1], MATCHED)
                continue
            if waiting:                         # does the figure need it after all, like the second half of a ball?
                alive = sorted([*alive, *waiting])
                for j in waiting:               # with a figure around the first one, the copy may well be left over
                    if j in pins or any(j != i and parts[i].color == parts[j].color and _equal(pieces[i], pieces[j]) and len(g.members(g.of[i])) > 1 for i in rows):
                        backup.add(j)
                waiting.clear()
                continue
            if merge_copies():
                continue
            if not freed:
                freed = True
                if set_free():
                    total = max(total, len(alive) - 1)
                    if not late:
                        was = {k: {base.get(i) for i in g.members(k)} for k in alive}
                        scout({k for k in alive if any(was[k] & was[q] for q in alive if q != k)})
                    continue
            if back_to_saved():
                continue
            if clear_out():
                continue
            if search_free and not guessed and other_hole():
                continue
            if search_free and (joined := share_a_plug()):
                guessed |= joined == UNCERTAIN
                continue
            if rough and near_view():
                continue
            if refused and as_saved():
                continue
            best = max(guesses(), key=lambda x: seen[x][1][0][1], default=None)
            if best is None or seen[best][1][0][1] < LIKELY:
                break
            core, k, _ = best
            if result[first(core)].basis == UNPLACED:
                mark(first(core), KEPT, 1.0)
            accept(core, k, seen[best][1], UNCERTAIN)
            guessed = True                      # nothing is searched all over on ground that is a guess itself
        if late:
            settle_found(True)
        alive.extend(waiting)
        backup.update(waiting)
        if late:
            merge_copies()
        back_to_saved()
        if late:
            settle_found(False)
            notes.append("The search was stopped after %d seconds. The parts not tried yet are marked." % budget)
        for k in alive:
            if len(g.members(k)) > 2 and not late:
                settle_all(k)
        main = max(alive, key=lambda k: shapes[k].area)
        for k in alive:
            for i in g.members(k):
                if result[i].basis == UNPLACED and k == main:
                    mark(i, KEPT, 1.0)
                elif result[i].basis == UNPLACED:
                    c, why = guess.get(k, (0.0, ""))
                    twice = len(g.members(k)) == 1 and c < LIKELY and any(
                        g.of[j] == main and parts[i].color == parts[j].color and _copy(pieces[i], pieces[j]) for j in rows if j != i)
                    if i in pins and not twice:
                        mark(i, UNPLACED, 0.0, NAMED_PIN)
                        continue
                    if i in spare or i in backup or twice:
                        mark(i, UNPLACED, 0.0, SPARE)
                        continue
                    mark(i, UNPLACED, c, "the time limit was reached before it was tried" if late and k not in guess else
                         "the time limit was reached before its place was settled" if late and c >= LIKELY else
                         why or ("the place it fits is taken by another part" if c >= LIKELY else "no surface of it matches another part well enough"))

    # Result ----------------------------------------------------------------
    motions = {i: g.at[i] for i in range(n)}
    for i, j in _swap_by_color(parts, [i for i in rows if result[i].basis == MATCHED], motions, g.of, pieces):
        result[i].others, result[j].others = [], []
        notes.append("'%s' and '%s' are equal and changed places, so that each sits beside parts of its own color." % (parts[i].name, parts[j].name))
    progress(0.95, "Trying similar parts in each other's place")
    for i, j in _exchange(rows, motions, g, pieces, result, cancelled):
        for a, b in ((i, j), (j, i)):
            if result[a].basis == MATCHED:
                mark(a, UNCERTAIN, min(result[a].confidence, 0.6), "it may have to change places with '%s', which is much like it" % parts[b].name, result[a].others)
    progress(0.96, "Measuring the assembly")
    fits = {}
    for k in g.all():                           # separate assemblies may lie across each other
        fits.update(contacts(parts, {i: motions[i] for i in g.members(k) if i in chosen}, pieces, cancelled, exact=True))
    for (i, j), (c, why, area) in sorted(doubts.items(), key=lambda x: -x[1][0])[:300]:
        if g.of[i] != g.of[j]:
            journal.append("Turned down: '%s' to '%s', confidence %.0f %%, %.0f mm\u00b2 of contact%s" % (
                parts[j].name, parts[i].name, 100 * c, area, ", because " + why if why else ", because a better place was found or room was missing"))
    out = Assembly(result, [(i, j, f.area, f.overlap) for (i, j), f in fits.items() if f.area > 1 or f.overlap > 1], notes, journal)
    for i in rows:
        r = result[i]
        r.matrix, r.group = motions[i], g.of[i]
        mine = [(j if i == a else a, f) for (a, j), f in fits.items() if i in (a, j)]
        r.partners = [k for k, f in sorted(mine, key=lambda x: -x[1].area) if f.area > 1]
        r.faces = [round(f.area, 1) for _, f in sorted(mine, key=lambda x: -x[1].area) if f.area > 1]
        r.area = float(sum(f.area for _, f in mine))
        r.overlap = float(sum(f.overlap for _, f in mine))
        r.gap = float(np.average([f.gap for _, f in mine], weights=[f.area + 1e-9 for _, f in mine])) if mine else 0.0
    _stand_alone(parts, rows, result, pieces, fits, mark)
    for k in {r.group for r in result}:         # nothing firm holds these, so they stay a guess
        at = {i: motions[i] for i in g.members(k)}
        for i in doubtful([i for i in at if i in chosen and result[i].basis == MATCHED], at, pieces, cancelled) if len(at) > 3 else ():
            mark(i, UNCERTAIN, min(result[i].confidence, 0.6), "only a little of it is held, and a spot like that is easy to find", result[i].others)
    # A tongue lies snugly in a sleeve as well. Without much of its outline or of its surface held, it needs a look.
    for i in rows:
        if result[i].basis != MATCHED or result[i].confidence <= 0.7 or len(result[i].partners) > 1:     # several hold it
            continue
        lo, hi = _box(pieces.bounds(i), motions[i])
        near = {j: motions[j] for j in g.members(g.of[i]) if j != i and all((a < hi + 1).all() and (b > lo - 1).all() for a, b in [_box(pieces.bounds(j), motions[j])])}
        if near:
            f = measure(pieces.group(near), pieces.shape(i), motions[i])
            if f.seam < 0.45 and f.share < 0.45 and 1 < f.area < 1000:
                mark(i, UNCERTAIN, 0.7, "it lies snugly there, but little of its outline lines up", result[i].others)
    # An equal part shows how deep this one should sit.
    deep = {i: result[i].area / max(pieces[i].area, 1e-9) for i in rows if result[i].partners}
    for i in deep:
        best = max((deep[j] for j in deep if j != i and _equal(pieces[i], pieces[j])), default=0.0)
        if result[i].basis == MATCHED and best > 0.5 and deep[i] < 0.6 * best:
            mark(i, UNCERTAIN, min(result[i].confidence, 0.45), "an equal part sits much deeper in its place", result[i].others)
    for i in _cutting(fits, result, pieces):
        mark(i, UNCERTAIN, min(result[i].confidence, 0.6), "it cuts into its neighbour", result[i].others)
    for i, why in possible_extras(parts, rows, result, pieces).items():
        result[i].extra = why
    for i, why in other.aside.items():
        mark(i, UNPLACED, 0.0, why)
        # What lies in one object stays together.
        item = (parts[i].source, parts[i].metadata.get("item", i))
        result[i].extra, result[i].version = why, True
        result[i].group = g.of[next(j for j in other.aside if (parts[j].source, parts[j].metadata.get("item", j)) == item)]
    progress(1.0, "Assembly finished")
    return out


@dataclass
class Sorted:
    """What the objects of a file are, found out before anything is put together."""
    rows: list
    pieces: object
    halves: list
    other: versions.Versions
    kind: dict                  # row -> what it is, see versions.PART and the words beside it
    why: dict                   # row -> how that is known


def sort_out(parts, rows=None, progress=lambda f, m="": None, cancelled=lambda: False, pieces=None) -> Sorted:
    """Look at every object of a file before the search: parts, loose connectors, other versions, complete figures, optional
    pieces and leftovers. Names, plates and cut records give the hints, and equal shapes prove what can be proven."""
    def check():
        if cancelled():
            raise Cancelled()
    rows = list(range(len(parts))) if rows is None else sorted(rows)
    chosen, pieces = set(rows), pieces or _Pieces(parts)
    progress(0.1, "Reading the names and plates")
    halves = _cut_halves(parts, rows, pieces, cancelled)
    sure = {(i, j) for _, i, j, _, _ in halves}
    joiner = {i: "the slicer's cut tool made it" if parts[i].metadata.get("dowel") else "its name says so" if _JOINER.search(parts[i].name) else
              "it is a plain short bar" if _is_pin(pieces[i]) else "" for i in rows}
    progress(0.5, "Comparing the objects with each other")
    other = versions.find(parts, rows, lambda i, j: _lay_on(pieces[i], pieces[j]), check, [(i, j, m) for _, i, j, m, _ in halves] +
                          [(i, j, m) for i, j, m, _ in _connector_pairs(parts) if i in chosen and j in chosen and (i, j) not in sure])
    kind = {i: other.kind.get(i) or (versions.CONNECTOR if joiner[i] else versions.PART) for i in rows}
    beside = {i for i in rows if "plate" not in parts[i].metadata and any("plate" in parts[j].metadata for j in rows if parts[j].source == parts[i].source)}
    return Sorted(rows, pieces, halves, other, kind, {i: other.aside.get(i) or ", and ".join(filter(None, (joiner[i], "it lies on no plate" if i in beside else ""))) for i in rows})


def _stand_alone(parts, rows, result, pieces, fits, mark):
    """Nothing is sure about a part that touches no other one. Where the file has it only counts when a part that is sure
    itself holds it there: a guess that happens to lie against it proves nothing. What stands on the same floor as the parts
    beside it was laid out for printing."""
    def floor(i):
        return float((parts[i].vertices[:, 2]).min())
    # A few parts that hold each other, and were put there together only because the file has them there, are no surer than one.
    for group in {r.group for r in result}:
        own = [i for i in rows if result[i].group == group]
        bases = [i for i in own if result[i].basis == KEPT]
        if not bases:
            continue
        net = {i: i for i in own}
        for (a, b), f in fits.items():
            if f.area > 2 and a in net and b in net and net[a] != net[b]:
                old = net[b]
                net = {i: net[a] if k == old else k for i, k in net.items()}
        area = {k: sum(pieces[i].area for i in own if net[i] == k) for k in set(net.values())}
        largest = max(area, key=area.get)
        for i in own:
            if net[i] != largest and len(area) > 1 and any(net[j] == net[i] for j in bases):
                mark(i, UNCERTAIN, 0.6, "it touches only parts that have no sure place themselves", result[i].others)
    open_ = [i for i in rows if result[i].reason == ALONE]
    firm = {i for i in rows if result[i].basis in (SAVED, CONNECTOR, MATCHED, KEPT) and i not in open_}
    grown = True
    while grown:
        grown = False
        for i in [i for i in open_ if i not in firm]:
            if any(i in (a, b) and (a if b == i else b) in firm and f.area > max(2, 0.05 * pieces[i].area) and not _clash(f, pieces[i].volume)
                   for (a, b), f in fits.items()):
                firm.add(i)
                mark(i, SAVED, 0.97, "", result[i].others)
                grown = True
    groups: dict = {}
    for i in rows:
        groups.setdefault(result[i].group, []).append(i)
    for i in rows:
        r = result[i]
        if i in open_ and i not in firm:
            beside = [floor(j) for j in rows if j != i and parts[j].source == parts[i].source]
            flat = sum(abs(z - floor(i)) < 0.05 for z in beside) >= max(1, 0.5 * len(beside))
            if not flat and not ("plate" not in parts[i].metadata and any("plate" in parts[j].metadata for j in rows if parts[j].source == parts[i].source)):
                mark(i, UNCERTAIN, 0.6, ALONE, r.others)
                continue
        elif r.partners or r.basis not in (MATCHED, UNCERTAIN) or len(groups[r.group]) < 2:
            continue                            # the rest: its neighbour was taken elsewhere, and it was left behind in the air
        mark(i, UNPLACED, 0.0, LAID if i in open_ else "no surface of it matches another part well enough")
        r.matrix, r.evidence = np.eye(4), []
    for own in groups.values():                 # every part without a place is a group of its own
        out = [i for i in own if result[i].basis == UNPLACED]
        if len(own) < 2 or not out:
            continue
        stay = [i for i in own if i not in out]
        for i in stay:
            result[i].group = result[i].group if result[i].group in stay else stay[0]
        for i in out:
            result[i].group = i


def possible_extras(parts, rows, result: list, pieces) -> dict:
    """The parts without a place that may not belong in the figure at all, and why: {row: reason}. People add dowels,
    spares and other versions of a part to their files. This only ever says "may", and never for a part that has a place."""
    out = {}
    placed = [i for i in rows if result[i].basis != UNPLACED]
    whole = sum(pieces[i].volume for i in rows)
    size = {i: np.sort(np.ptp(pieces[i].v, axis=0)) for i in rows}
    for i in rows:
        if result[i].basis != UNPLACED:
            continue
        twin = next((j for j in placed if parts[i].color == parts[j].color and _copy(pieces[i], pieces[j])), None)
        # A name alone says little, and so does a size. The same name on a part of the same size is another version of it.
        name = parts[i].name.strip().lower()
        other = next((j for j in placed if len(name) > 2 and not _PLAIN.match(name) and parts[j].name.strip().lower() == name and
                      (np.abs(np.log(size[i][1:] / np.maximum(size[j][1:], 1e-9))) < 0.15).all()), None)
        if result[i].reason == SPARE or twin is not None:
            out[i] = SPARE
        elif other is not None:
            out[i] = "the figure already has a part with the name '%s' and about this size, so it may be another version of it" % parts[other].name
        elif pieces[i].volume < 0.03 * whole and _is_pin(pieces[i]):
            out[i] = PIN
        elif parts[i].metadata.get("dowel") or (_JOINER.search(parts[i].name) and pieces[i].volume < 0.1 * whole):
            out[i] = NAMED_PIN
    return out


def _box_frame(a: Piece) -> np.ndarray:
    """The middle of a part and its three main directions."""
    _, x = np.linalg.eigh(np.cov(a.p.T))
    x[:, 0] *= np.sign(np.linalg.det(x))
    m = np.eye(4)
    q = a.p @ x
    m[:3, :3], m[:3, 3] = x, x @ (q.min(0) + q.max(0)) / 2
    return m


def _box_turns() -> list:
    """The 24 ways to put a box into a box."""
    out = []
    for p in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        for signs in np.ndindex(2, 2, 2):
            m = np.eye(4)
            m[:3, :3] = np.eye(3)[list(p)] * (1 - 2 * np.array(signs))[:, None]
            if np.linalg.det(m[:3, :3]) > 0:
                out.append(m)
    return out


_BOX_TURNS = _box_turns()


def _is_pin(a: Piece) -> bool:
    """Whether a part is a plain short bar: nowhere hollow, and with straight sides that all run along it. A nose or an eye
    is about as long and as round, but it has no straight side."""
    p = a.p - (a.lo + a.hi) / 2
    _, x = np.linalg.eigh(np.cov(p.T))
    p, n = p @ x[:, ::-1], a.n @ x[:, ::-1]         # along the bar first
    size = np.ptp(p, axis=0)
    if not 3 <= size[0] <= 60 or size[1:].min() < 1 or size[0] < 1.2 * size[1:].max() or size[1:].max() > 3 * size[1:].min():
        return False
    side = np.abs(n[np.abs(p[:, 0] - (p[:, 0].min() + p[:, 0].max()) / 2) < 0.3 * size[0], 0])
    if len(side) < 50 or np.mean(side < 0.05) < 0.95:
        return False
    try:
        return a.volume > 0.85 * ConvexHull(a.v).volume
    except QhullError:
        return False


def _cutting(fits: dict, result: list, pieces) -> list:
    """Two parts cannot fill one place, so of each pair that shares real volume one is no longer called certain:
    the one that less surface holds. What the file itself says stays."""
    out: set = set()
    for (i, j), f in sorted(fits.items(), key=lambda x: -x[1].overlap):
        if f.overlap <= max(0.05 * min(pieces[i].volume, pieces[j].volume), 1.0) or {i, j} & out or UNCERTAIN in (result[i].basis, result[j].basis):
            continue
        weak = [q for q in (i, j) if result[q].basis == MATCHED]
        if weak:
            out.add(min(weak, key=lambda q: result[q].area))
    return sorted(out)


def _exchange(rows, motions: dict, g, pieces, result: list, cancelled) -> list:
    """Pairs of small parts that are much like each other, of which one fits the other's place clearly better than its own,
    or which fit about as well when they change places.
    A left and a right eye differ by little, and once both sockets are filled neither part sees the other one any more, so
    each looks certain. On so little surface the difference is no proof for the other way round either: one figure's
    pupils fits the wrong eye better. So nothing is moved, and both are only called a guess."""
    found = [i for i in rows if result[i].basis in (MATCHED, UNCERTAIN)]
    axes = {}

    def frame(i):
        """The main directions of a part around its middle."""
        if i not in axes:
            p = pieces[i].p
            _, x = np.linalg.eigh(np.cov((p - p.mean(0)).T))
            x[:, 0] *= np.sign(np.linalg.det(x))
            axes[i] = p.mean(0), x
        return axes[i]
    size = {i: np.sort(np.ptp(pieces[i].v @ frame(i)[1], axis=0)) for i in found}        # along its own directions, however it lies in the file
    flips = Rotation.create_group("O").as_matrix()
    ev = Evidence(pieces.single, cancelled)

    def instead(rest, k, q) -> Fit:
        """The best fit of part k where q is now."""
        (ck, xk), (cq, xq) = frame(k), frame(q)
        poses = []
        for r in flips:
            m = np.eye(4)
            m[:3, :3] = xq @ r @ xk.T
            m[:3, 3] = cq - m[:3, :3] @ ck
            poses.append(motions[q] @ m)
        fits = ev.judge_group(rest, pieces.single(k), poses)
        here = motions[q][:3, :3] @ cq + motions[q][:3, 3]
        fits = [f for f in fits if np.linalg.norm(f.matrix[:3, :3] @ ck + f.matrix[:3, 3] - here) < 0.25 * np.linalg.norm(size[q])]
        return max(fits, key=lambda f: f.score, default=None)

    def around(k, q, *without) -> Shape:
        """What lies around the place of part q, without the two parts in question."""
        lo, hi = _box(pieces.bounds(q), motions[q])
        lo, hi = lo - 2, hi + 2
        return pieces.group_seen({x: motions[x] for x in g.members(g.of[q]) if x not in (k, q, *without) and all(
            (a < hi).all() and (b > lo).all() for a, b in [_box(pieces.bounds(x), motions[x])])})

    # Where the outlines run together, or a wide face holds the part, there is nothing to doubt.
    small = [i for i in found if pieces[i].area <= 1500]
    pairs = [(i, j) for n, i in enumerate(small) for j in small[n + 1:] if g.of[i] == g.of[j] and {MATCHED} & {result[i].basis, result[j].basis} and
             _alike(pieces[i], pieces[j]) and not _equal(pieces[i], pieces[j]) and (np.abs(np.log(size[i] / np.maximum(size[j], 1e-9))) < 0.25).all()]
    some = sorted({i for x in pairs for i in x})
    now = dict(zip(some, native.shared(lambda i: measure(around(i, i), pieces.single(i), motions[i]), some)))
    weak = {i for i, f in now.items() if max(f.seam, f.flow) < 0.6 and f.area < 300}

    def doubt(x) -> bool:
        if cancelled():
            raise Cancelled()
        here = there = 0.0
        for a, b in (x, x[::-1]):
            if a in weak:
                f, own = instead(around(a, b), a, b), measure(around(a, a, b), pieces.single(a), motions[a]).score
                if f is not None and f.score > 1.15 * own:
                    return True
                here, there = here + own, there + (f.score if f is not None else -np.inf)
        return weak >= set(x) and there > 0.9 * here        # changed over, the two fit just as well
    pairs = [x for x in pairs if weak & set(x)]
    return [x for x, no in zip(pairs, native.shared(doubt, pairs)) if no]


def _alike(a: Piece, b: Piece) -> bool:
    """Near enough in size to fill the same place."""
    return 0.7 < a.volume / max(b.volume, 1e-9) < 1.43 and 0.7 < a.area / max(b.area, 1e-9) < 1.43


def _on_top(a: Piece, at, b: Piece, on) -> bool:
    """Whether two parts of about the same size could fill the same place: their centres then nearly meet."""
    if not _alike(a, b):
        return False
    p, q = (m[:3, :3] @ ((x.lo + x.hi) / 2) + m[:3, 3] for x, m in ((a, at), (b, on)))
    return bool(np.linalg.norm(p - q) < 0.15 * min(np.linalg.norm(a.hi - a.lo), np.linalg.norm(b.hi - b.lo)))


def _equal(a: Piece, b: Piece) -> bool:
    return abs(a.area / max(b.area, 1e-9) - 1) < 0.002 and abs(a.volume / max(b.volume, 1e-9) - 1) < 0.002


def _copy(a: Piece, b: Piece) -> bool:
    """Whether one part is the other, and not its mirror image: a left hand is no second right hand."""
    return _equal(a, b) and _lay_on(a, b) is not None


def _lay_on(a: Piece, b: Piece):
    """The motion that lays part a exactly on the equal part b, or None when they differ after all."""
    if len(a.v) == len(b.v) and len(a.f) == len(b.f) and np.array_equal(a.f, b.f):     # the same mesh, laid down twice
        ca, cb = a.v.mean(0), b.v.mean(0)
        u, _, vt = np.linalg.svd((a.v - ca).T @ (b.v - cb))
        m = np.eye(4)
        m[:3, :3] = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        m[:3, 3] = cb - m[:3, :3] @ ca
        if np.abs(a.v @ m[:3, :3].T + m[:3, 3] - b.v).max() < 0.01:
            return m
    pick = np.random.default_rng(4).permutation(len(a.p))
    ca, cb, tree = a.p.mean(0), b.p.mean(0), cKDTree(b.p)
    few = a.p[pick[:120]] - ca
    turns = rotations(2300)
    off = tree.query((few @ np.swapaxes(turns, 1, 2) + cb).reshape(-1, 3))[0].reshape(len(turns), -1).mean(1)
    p, target, best = a.p[pick[:2000]], Shape([b]), None
    for k in np.argsort(off)[:6]:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = turns[k], cb - turns[k] @ ca
        for _ in range(60):
            x = p @ m[:3, :3].T + m[:3, 3]
            d, _, q = target.closest(x)
            if d.max() < 0.01:
                break
            u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (q - q.mean(0)))
            step = np.eye(4)
            step[:3, :3] = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            step[:3, 3] = q.mean(0) - step[:3, :3] @ x.mean(0)
            m = step @ m
        if best is None or d.max() < best[0]:
            best = float(d.max()), m
        if best[0] < 0.01:
            break
    return best[1] if best[0] < 0.05 else None


def _swap_by_color(parts, rows, motions, group, pieces) -> list:
    """Equal parts of different colors fit each other's places. Each goes where its neighbours have its color."""
    out = []
    boxes = {}

    def near(i):
        """Colors of the parts around the place of part i."""
        lo, hi = boxes[i]
        return [parts[j].color for j in boxes if group[j] == group[i] and j != i and not _equal(pieces[i], pieces[j]) and
                (boxes[j][0] < hi + 0.5).all() and (boxes[j][1] > lo - 0.5).all()]

    for i, j in ((i, j) for i in rows for j in rows if i < j):
        p, q = parts[i], parts[j]
        if group[i] != group[j] or p.color == q.color or not _equal(pieces[i], pieces[j]):
            continue
        if not boxes:
            boxes = {k: _box(x.bounds(), motions[k]) for k, x in enumerate(parts)}
        at_i, at_j = near(i), near(j)
        if at_i.count(q.color) + at_j.count(p.color) > at_i.count(p.color) + at_j.count(q.color):
            m = _lay_on(pieces[i], pieces[j])
            if m is None:
                continue
            motions[i], motions[j] = _clean(motions[j] @ m), _clean(motions[i] @ np.linalg.inv(m))
            boxes[i], boxes[j] = _box(p.bounds(), motions[i]), _box(q.bounds(), motions[j])
            out.append((i, j))
    return out


def _accept(g, core, k, f, c, why, others, mark, result, basis, larger=False):
    """Join group k to the core. A guess is the guess of the smaller side: a figure that is sure in itself stays sure
    when something small is put to it, whichever of the two is moved."""
    turned = basis == UNCERTAIN and larger
    if turned:
        for i in g.members(core):
            mark(i, basis, c, why, [(_clean(np.linalg.inv(m)), x) for m, x in others])
    for i in g.members(k):
        result[i].others = [(_clean(f.matrix @ m @ np.linalg.inv(f.matrix)), x) for m, x in result[i].others]      # they move along with it
        if turned:
            if result[i].basis == UNPLACED:
                mark(i, KEPT, 1.0)
        elif result[i].basis in (UNPLACED, KEPT) or basis == UNCERTAIN:
            mark(i, basis, c, why, others)
        else:
            result[i].confidence = min(result[i].confidence, c)
            result[i].others = others if len(g.members(k)) == 1 else result[i].others
    g.join(core, k, f.matrix)


def _own_turns(parts, g, core, k) -> np.ndarray:
    """Rotations worth trying first: as the parts lie now, as they were modelled,
    and as the slicer's assembly view shows them."""
    a, b = next(iter(g.members(core))), next(iter(g.members(k)))
    out = [np.eye(3)]
    both = [(np.linalg.inv(p.transform), p) for p in (parts[a], parts[b])]
    # as modelled: undo the turn each part got on the plate
    ra, rb = (_clean(g.at[i] @ parts[i].transform)[:3, :3] for i in (a, b))
    out.append(ra @ rb.T)
    if all("assembled" in p.metadata for _, p in both):
        ra, rb = (_clean(g.at[i] @ parts[i].transform @ np.linalg.inv(_m(parts[i].metadata["assembled"])))[:3, :3] for i in (a, b))
        out.append(ra @ rb.T)
    keep = []
    for r in out:
        if all(np.abs(r - q).max() > 0.02 for q in keep):
            keep.append(r)
    return np.array(keep)


def fit_selected(parts, chosen, rest, every: bool = True, snap: bool = False, progress=lambda f, m="": None,
                 cancelled=lambda: False):
    """Places for the parts `chosen`, moved as one, on the parts `rest`: [(Fit, confidence, reason)], best first.
    snap: only settle onto the surfaces next to the present position."""
    pieces = _Pieces(parts)
    progress(0.05, "Preparing the parts")
    pieces.prepare([*chosen, *rest])
    fixed, moving = (pieces.group({i: np.eye(4) for i in g}) for g in (rest, chosen))
    if snap:
        best = None
        for reach in (1.5, 4.0):
            f = measure(fixed, moving, refine(fixed, moving, np.eye(4), reach))
            if best is None or f.score > best.score:
                best = f
        c, why = confidence(best, 0.0, moving.area, True)
        return [(best, c, why)] if best.area > 0 else []
    got = match(fixed, moving, np.eye(3)[None], True, cancelled, lambda f: progress(0.1 + 0.3 * f, "Trying its present orientation"))
    if every and not (got and got[0][1] >= SURE):
        more = match(fixed, moving, rotations(2300), False, cancelled, lambda f: progress(0.4 + 0.6 * f, "Trying every rotation"),
                     starts=[f.matrix for f, _, _ in got])
        got = more or got
    return got


def _set_down(moving: Shape, point, normal, turns) -> list:
    """Poses that lay the part on a spot: for each turn, the side that then points at the surface touches it there."""
    out = []
    p = moving.p[:: max(len(moving.p) // 4000, 1)]
    for r in turns:
        q = p @ r.T
        h = q @ normal
        low = q[h < h.min() + 0.05 * moving.radius].mean(0)
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = point - low + normal * (low @ normal - h.min())
        out.append(m)
    return out


def _hold_against(grip, facing, point, normal) -> list:
    """Poses that put one spot of the part on the clicked spot, face to face, in every turn and slightly tilted."""
    first = Rotation.align_vectors([-normal], [facing])[0]
    side = np.cross(normal, [1, 0, 0] if abs(normal[0]) < 0.8 else [0, 1, 0])
    side /= np.linalg.norm(side)
    out = []
    for tilt, ways in ((0, 1), (25, 6), (50, 8)):
        for w in range(ways):
            axis = Rotation.from_rotvec(normal * 2 * np.pi * w / ways).apply(side)
            for t in np.arange(0, 360, 15):
                r = (Rotation.from_rotvec(axis * np.radians(tilt)) * Rotation.from_rotvec(normal * np.radians(t)) * first).as_matrix()
                m = np.eye(4)
                m[:3, :3] = r
                m[:3, 3] = point - r @ grip
                out.append(m)
    return out


def fit_at(parts, chosen, rest, point, normal, grip=None, progress=lambda f, m="": None, cancelled=lambda: False):
    """Places for the parts `chosen`, moved as one, at a spot somebody pointed to on the parts `rest`:
    [(Fit, confidence, reason)], best first. There is always at least one, because the spot itself is given.

    grip: (point, normal) on the part itself, when somebody also pointed to where it touches."""
    point, normal = np.asarray(point, float), np.asarray(normal, float)
    pieces = _Pieces(parts)
    progress(0.02, "Preparing the parts")
    pieces.prepare(chosen)
    moving = pieces.group({i: np.eye(4) for i in chosen})
    size = moving.radius
    reach = max(1.5 * size, 5.0)
    close = [i for i in rest if (parts[i].bounds()[0] < point + reach + size).all() and (parts[i].bounds()[1] > point - reach - size).all()]
    pieces.prepare(close)
    fixed = pieces.group({i: np.eye(4) for i in close})
    look = fixed.around(point, reach)

    def off(m) -> float:
        """How far the spot is from the surface of the part in this pose"""
        return float(moving.closest(((point - m[:3, 3]) @ m[:3, :3])[None])[0][0])

    if grip is not None:
        hold, facing = (np.asarray(x, float) for x in grip)

    def allowed(m, loose=1.0) -> bool:
        if off(m) > loose * here:
            return False
        return grip is None or bool(np.linalg.norm(m[:3, :3] @ hold + m[:3, 3] - point) < loose * max(0.3 * size, 2.0) and
                                    (m[:3, :3] @ facing) @ normal < (-0.35 if loose == 1 else -0.2))

    def settled(poses, *how, pull):
        out = []
        for i in range(0, len(poses), 100):
            if cancelled():
                raise Cancelled()
            out += zip(*settle(fixed, moving, poses[i:i + 100], pull, *how))
        return sorted(out, key=lambda x: -x[0])
    here = max(0.35 * size, 2.0)                # nobody hits a spot exactly
    start, h = [], 1.0
    if len(look.p) > 50:
        progress(0.1, "Trying every rotation at the spot")
        own = np.eye(3)[None]
        turns = rotations(2300)
        if grip is not None:
            turns = turns[turns @ facing @ normal < -0.35]
        a, h = search(look, moving, own, keep=60, cancelled=cancelled)
        b, h = search(look, moving, turns, keep=900, cancelled=cancelled,
                      progress=lambda f: progress(0.1 + 0.5 * f, "Trying every rotation at the spot"))
        start = [m for _, m in [*a, *b]]
        start += end_to_end(look, moving)
    down = _set_down(moving, point, normal, np.concatenate([np.eye(3)[None], rotations(150)])) if grip is None else \
        _hold_against(hold, facing, point, normal)
    start = [m for m in start if allowed(m, 1.5 + h / here)] + down
    progress(0.65, "Settling the part")
    start = [m for _, m in settled(start, 3, 500, 800, pull=2.5 * h)[:120]]
    progress(0.75, "Settling the part")
    poses: list = []
    for score, m in settled(start, 8, 1200, 2500, pull=2.0 * h):
        if len(poses) < 14 and allowed(m) and not any(_same_pose(m, q, moving) for q in poses) and \
                sum(_looks_same(m, q, moving) for q in poses) < 2:
            poses.append(m)
    fits: list[Fit] = []
    for k, m in enumerate(poses):
        if cancelled():
            raise Cancelled()
        progress(0.85 + 0.14 * k / len(poses), "Measuring the places")
        f = measure(fixed, moving, refine(fixed, moving, m, 1.2 * h, points=5000))
        more = swallowed(fixed, moving, f.matrix) - f.overlap
        if more > 0:
            f.overlap += more
            f.score -= 3 * more
        if allowed(f.matrix):
            fits.append(f)
    best: list[Fit] = []
    for f in sorted(fits, key=lambda f: -f.score):
        if not any(_same_pose(f.matrix, q.matrix, moving) or _looks_same(f.matrix, q.matrix, moving) for q in best):
            best.append(f)
    good = [f for f in best if f.score > 0][:6]
    if not good:                                # nothing mates here, so the part is only laid on the spot
        m = min(down[:1] + best[:3], key=lambda x: x.overlap if isinstance(x, Fit) else swallowed(fixed, moving, x))
        f = m if isinstance(m, Fit) else measure(fixed, moving, m)
        return [(f, 0.0, "no surface of it lies against another part here, so it was only laid on the spot")]
    out = []
    for f in good:
        rival = max((g.score for g in good if g is not f), default=0.0)
        c, why = confidence(f, rival, moving.area, False)
        out.append((f, c, why))
    return out


def connector_fit(parts, chosen, rest):
    """The motion that brings connector holes of `chosen` onto their counterparts in `rest`, or None."""
    pieces = _Pieces(parts)
    best = None
    for i, j, m, count in _connector_pairs(parts):
        for a, b, k in ((i, j, m), (j, i, np.linalg.inv(m))):
            if a in rest and b in chosen:
                f = measure(pieces.shape(a), pieces.shape(b), k)
                if f.area > 4 and (best is None or f.score > best.score):
                    best = f
    return best
