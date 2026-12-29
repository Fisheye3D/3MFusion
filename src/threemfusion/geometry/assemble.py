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

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import contact, exact, flats, seams
from .evidence import FACES, LAYOUT, OUTLINE, SURFACE, TRIANGLES, Evidence
from .evidence import WORDS as EVIDENCE
from .evidence import looks_same as _looks_same
from .evidence import same_pose as _same_pose
from .evidence import shift as _shift
from .relax import relax
from .register import Cancelled, Fit, Piece, Shape, end_to_end, measure, refine, rotations, search, settle, swallowed, turns_freely
from .solid import NotSolid, make_solid

SAVED, CONNECTOR, MATCHED, KEPT, UNCERTAIN, UNPLACED = \
    "saved", "connector", "matched", "kept", "uncertain", "unplaced"
WORDS = {SAVED: "Original 3MF transform recovered", CONNECTOR: "Connector geometry matched", MATCHED: "Complementary cut surfaces matched",
         KEPT: "The part the others were fitted to", UNCERTAIN: "Placement remains uncertain", UNPLACED: "No place found"}
ALONE = "saved with the others, but it touches none of them"
SPARE = "the figure already has this part, so it may be a second copy"
SURE = 0.75             # from here on a match is accepted
CLEAR = 0.97            # accepted at once. Anything less waits until every other place has been compared
LIKELY = 0.4            # below this the part is not moved at all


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


class _Pieces:
    """Every part, prepared once and shared by all searches."""

    def __init__(self, parts):
        self.parts = parts
        self.done: dict[int, Piece] = {}
        self.solids: dict[int, object] = {}
        self.boxes: dict[int, np.ndarray] = {}

    def bounds(self, i: int) -> np.ndarray:
        if i not in self.boxes:
            self.boxes[i] = self.parts[i].bounds()
        return self.boxes[i]

    def __getitem__(self, i: int) -> Piece:
        if i not in self.done:
            self.done[i] = Piece(self.parts[i].vertices, self.parts[i].faces)
        return self.done[i]

    def prepare(self, rows):
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(self.__getitem__, rows))

    def shape(self, i: int) -> Shape:
        return Shape([self[i]])

    def group(self, members: dict) -> Shape:
        """members: row -> motion"""
        return Shape([self[i] for i in members], list(members.values()))

    def overlap(self, i: int, a: np.ndarray, j: int, b: np.ndarray):
        """The exact shared volume in mm3, or None when a part is not closed."""
        for k in (i, j):
            if k not in self.solids:
                try:
                    self.solids[k] = make_solid(self.parts[k].vertices, self.parts[k].faces)[0]
                except (NotSolid, ValueError):
                    self.solids[k] = None
        p, q = self.solids[i], self.solids[j]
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
    shapes = {i: Shape([pieces[i]]) for i in {i for p in pairs for i in p}}

    def one(pair):
        if cancelled():
            raise Cancelled()
        i, j = pair
        small, big = (i, j) if shapes[i].area < shapes[j].area else (j, i)
        f = measure(shapes[big], shapes[small], np.linalg.inv(motions[big]) @ motions[small])
        f.overlap = min(f.overlap, pieces[i].volume, pieces[j].volume)
        return pair, f

    with ThreadPoolExecutor(6) as ex:
        out = {p: f for p, f in ex.map(one, pairs) if f.area > 0 or f.overlap > 0.5}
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


def _clash(f: Fit, small: float) -> bool:
    """Two parts that pass through each other further than a tight fit would."""
    return f.overlap > max(0.05 * small, 1.0) and f.overlap > 0.15 * f.area


def confidence(f: Fit, rival: float, moving_area: float, known_turn: bool, few: bool = False) -> tuple[float, str]:
    """How sure a match is, from 0 to 1, and the reason for a doubt. few: the model has only two or three parts."""
    if f.area <= 0:
        return 0.0, "no surface of it lies against another part"
    seam = max(f.seam, f.flow)
    lead = 1 - max(rival, 0) / max(f.score, 1e-9)
    s = {"lead": np.clip(lead / 0.22, 0, 1),
         "size": np.clip(f.area / max(min(0.10 * moving_area, 1000.0), 4.0), 0, 1) ** 0.5,
         # A small block finds a flat spot of its size almost anywhere, so half of it must be held.
         "hold": np.clip(f.area / max(min(0.5 * moving_area, 100.0), 1e-9), 0, 1) ** 1.5,
         "overlap": np.exp(-max(f.overlap / max(f.area, 1e-9) - 0.03, 0) / 0.15),
         "gap": np.clip(1.3 - f.gap / 0.35, 0, 1),
         # A loose joint, such as a waist on a big square peg, fades too, but nothing touches on 20 cm2 in passing.
         "chance": np.clip((0.35 + 0.2 * np.clip((f.area - 1000) / 1000, 0, 1) - f.fade) / 0.2, 0, 1),
         # What can still slide, on a flat face or along a corner, is only settled by its outline. Where the outline lines
         # up but a smoothed edge hides whether the outside runs on over the seam, it is worth a guess and never more, and
         # only where few parts could go wrong.
         "shape": np.clip(max((f.lock - 0.5) / 0.25, (f.flow - 0.4) / 0.4, few * 0.45 * np.clip((f.seam - 0.75) / 0.1, 0, 1)), 0, 1),
         # A cup stands on any floor. Nearly flat contact needs an outline that fits at least in part.
         "floor": np.clip(max(seam / 0.2, (f.spread - 0.05) / 0.15), 0, 1),
         # A strap lies snugly on a sleeve as well. Where a part belongs, the border of the contact follows an
         # edge of the other part (0.31 and more in nine real models, 0.25 for blocks
         # on square pegs, 0.17 and less where it was wrong), or most
         # of the part is enclosed. A contact that fades out is no exact fit, so there the border has to say more.
         "border": np.clip(max((seam - 0.1) / (0.13 + 2 * f.fade), (f.share - 0.3) / (0.15 + 2 * f.fade)), 0.5, 1)}
    why = {"lead": "another position fits almost as well", "size": "only a small part of its surface mates",
           "hold": "too little of it is held, and a flat spot of that size is easy to find",
           "overlap": "it cuts into its neighbour", "gap": "a gap remains between the surfaces",
           "chance": "it only touches in passing, like a ball on a table",
           "shape": "it could still slide there, and its outline does not line up",
           "floor": "it only stands on a flat spot, and its outline does not line up",
           "border": "it lies snugly there, but nothing marks its outline"}
    # Two equally good places leave a coin toss, however well the part fits either.
    c = float(np.prod([v for k, v in s.items() if k != "lead"]) ** 0.75) * (0.5 + 0.5 * s["lead"])
    if known_turn:
        c = c ** 0.8                # the file already gave the rotation, so far less could go wrong
    worst = min(s, key=s.get)
    if f.seam > 0.85:
        why["shape"] = "its outline lines up there, but the face is flat and the outside does not clearly run on over the seam"
    return min(c, 0.99), "" if s[worst] > 0.8 else why[worst]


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
        found = list(contact.places(look or fixed, moving, keep=60, refs=refs, full=refs > 0, cancelled=cancelled, more=[*starts, *end_to_end(look or fixed, moving)])[1])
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
    tried = [fine(m, 12) for m in settled]
    tried.sort(key=lambda f: -f.score)  # the careful look is for those that may win
    tried = [fine(f.matrix, reach=0.5) if k < 3 and f.score > 0.5 * tried[0].score else f for k, f in enumerate(tried)]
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
            if i == j or parts[i].source != parts[j].source:
                continue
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
             progress=lambda f, m="": None, cancelled=lambda: False) -> Assembly:
    """Work out a motion for every part in `rows` (default: all)."""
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

    # 1. Positions the file keeps ------------------------------------------
    loose: list = []                            # saved places of parts that touch nothing there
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
            for i in left:
                notes.append("The saved position of '%s' does not fit the other parts, so it was not used." % parts[i].name)

    firm = {i: i for i in rows}                 # parts with the same number are held together exactly
    for i in rows:
        firm[i] = g.of[i]

    def bind(i, j):
        a, b = firm[i], firm[j]
        for k in rows:
            if firm[k] == b:
                firm[k] = a

    # 2. Connector holes of the slicer's cut tool ----------------------------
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

    # 3. Cuts that still have the same triangles on both sides -----------------
    alone: dict = {}

    def single(i) -> Shape:
        if i not in alone:
            alone[i] = pieces.shape(i)
        return alone[i]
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
                v = pieces.overlap(k, m, x, at)
                if v is None:               # not closed: near surfaces must do
                    f = measure(pieces.shape(x), pieces.shape(k), np.linalg.inv(at) @ m)
                    same = _equal(pieces[k], pieces[x]) and _shift(m, at, pieces.shape(k)) < 1
                    v = pieces[k].volume if same else f.overlap
                if v > max(0.05 * min(pieces[k].volume, pieces[x].volume), 1.0):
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
            with ThreadPoolExecutor(8) as ex:
                own = dict(zip(rows, ex.map(lambda i: pieces[i].outline, rows)))
            order = sorted(rows, key=lambda i: -single(i).area)
            pairs = [(i, j) for n, i in enumerate(order) for j in order[n + 1:] if g.of[i] != g.of[j]]
            gap = 2.2 * max(single(i).radius for i in rows)
            row = seams.Row({i: own[i] for i in order}, {i: pieces.bounds(i) for i in order}, gap)
            for n, j in enumerate(order):
                if cancelled():
                    raise Cancelled()
                progress(0.1 + 0.08 * n / len(order), "Comparing the outlines of the cut faces")
                if not len(own[j].x) or len(set(g.of[i] for i in rows)) < 2:
                    continue
                for i, m, length in row.matches(own[j], single(j).centre, single(j).radius):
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

        def same_figure(at, own):
            """Whether two groups hold equal parts in the same arrangement: the figure is there twice. Flat sides of
            two such copies can lie flush against each other just like the two sides of a cut."""
            areas = [sorted(pieces.shape(q).area for q in x) for x in (at, own)]
            if len(at) != len(own) or len(at) < 2 or not np.allclose(*areas, rtol=0.01):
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

        def attempt(core, k, free):
            """The best places of group k on the core, worked out again only when one of them has grown."""
            old, size = seen.get((core, k, free)), (len(shapes[core].pieces), len(shapes[k].pieces))
            wide = late_look and free           # look everywhere on the figure, or only at the places proposed for the pairs
            at, own = g.members(core), g.members(k)
            news = sum(ev.version.get((a, b), 0) + ev.version.get((b, a), 0) for a in at for b in own) + len(ev.whole)
            if old and old[0] == size and (searched.get((core, k)) == size if wide else stamps.get((core, k, free)) == news):
                return old[1]
            if cancelled():
                raise Cancelled()
            if same_figure(at, own):
                seen[core, k, free], stamps[core, k, free], searched[core, k] = (size, []), news, size
                return []
            for q in alive:                     # an equal part was tried here already: its places are the same
                m = twin(k, q) if free and q != k and size[1] == 1 and len(shapes[q].pieces) == 1 else None
                same = seen.get((core, q, free)) if m is not None and wide else None
                if same and same[0] == size and searched.get((core, q)) == size:
                    if wide:
                        searched[core, k] = size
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
                if look is None and len(alive) < 4 and len(at) == len(own) == 1 and not since[1]:
                    look = shapes[core]         # the search over all parts at once can miss a place that a search of just two finds
            if wide and look is not None:
                more = [*starts, *end_to_end(look, shapes[k])]
                poses = contact.places(look, shapes[k], keep=60, cancelled=cancelled, more=more)[1]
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
                got = []
                same = [(i, j) for i in at for j in own if _alike(pieces[i], pieces[j])]
                fits = [x for x in fits if all(has_room({i: at[i]}, {j: x[0].matrix @ own[j]}) for i, j in same
                                               if _equal(pieces[i], pieces[j]) or _on_top(pieces[i], at[i], pieces[j], x[0].matrix @ own[j]))]     # no two parts in one place
                if fits and fits[0][0].lock > 0.6 and fits[0][0].overlap > 0.5:     # worth a careful look before it is doubted
                    f = measure(shapes[core], shapes[k], refine(shapes[core], shapes[k], fits[0][0].matrix, 0.6))
                    if f.score > fits[0][0].score:
                        fits[0] = f, *fits[0][1:]
                for f, kinds, agree in fits:
                    rivals = sorted((x[0].score for x in fits if x[0] is not f), reverse=True)
                    c, why = confidence(f, rivals[twins] if len(rivals) > twins else 0.0, shapes[k].area, not free, len(rows) < 4)
                    if LAYOUT in kinds and c > 0.1:         # the file has it there too, and that is not by chance
                        c, why = c ** 0.35, "" if c ** 0.35 > 0.9 else why
                    f.notes = [EVIDENCE[x] for x in sorted(kinds)] + (["%d neighbours agree" % agree] if agree > 1 else [])
                    got.append((f, c, why))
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

        def accept(core, k, got, basis):
            f, c, why = got[0]
            moved_in = set(g.members(k))
            large = min(len(moved_in), len(g.members(core))) > 2 or (len(moved_in) + len(g.members(core))) % 6 == 0
            what = "'%s'" % parts[first(k)].name + (" and %d parts with it" % (len(moved_in) - 1) if len(moved_in) > 1 else "")
            journal.append("%s: %s to '%s', confidence %.0f %%, %.0f mm\u00b2 of contact, because %s%s" % (
                "Taken as a guess" if basis == UNCERTAIN else "Taken", what, parts[first(core)].name, 100 * c, f.area,
                " and ".join(dict.fromkeys(f.notes)) or "its surfaces fit there", ". Doubt: " + why if why else ""))
            for q, m in zip(shapes[k].pieces, shapes[k].motions):
                shapes[core].add(q, _clean(f.matrix @ m))
            _accept(g, core, k, f, c, why, [(q.matrix @ np.linalg.inv(f.matrix), cc) for q, cc, _ in got[1:4]], mark, result, basis)
            for i in g.members(core):
                if i in moved_in:
                    result[i].evidence = [*result[i].evidence, *f.notes]
            alive.remove(k)
            if large:
                settle_all(core)

        def settle_all(core):
            """Let all joints of a figure settle together, so that small errors do not add up along it."""
            at = g.members(core)
            new = relax({i: single(i) for i in at}, at, firm)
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
            nonlocal late
            grown = False
            moved = True
            while moved and not late:
                moved = False
                for free in (False, True) if search_free else (False,):
                    for k in sorted((k for k in alive if k != core and shapes[k].area <= shapes[core].area), key=lambda k: -shapes[k].area):
                        if time.time() - t0 > budget:
                            late = True
                            return grown
                        got = attempt(core, k, free)
                        if clear(core, k, got) and not left_over(core, k, got[0][0]):
                            if result[first(core)].basis == UNPLACED:
                                mark(first(core), KEPT, 1.0)
                            accept(core, k, got, MATCHED)
                            moved = grown = True
                    if moved:
                        break                   # the new surfaces may settle others without turning them
            return grown

        def best_place(core, k):
            got = attempt(core, k, False)
            return attempt(core, k, True) if search_free and not clear(core, k, got) else got

        def make_way(core, k, got) -> bool:
            """A small plug may sit in a hole that a peg of a large part fills. When a much better joint is only blocked by
            such parts, they leave their place and look for another one."""
            f = got[0][0] if got else None
            if f is None or f.lock < 0.7 or f.overlap < max(1.0, 0.02 * f.area) or (core, k, len(shapes[core].pieces), len(shapes[k].pieces)) in pushed:
                return False
            pushed.add((core, k, len(shapes[core].pieces), len(shapes[k].pieces)))
            at, own = g.members(core), {j: f.matrix @ m for j, m in g.members(k).items()}
            out = set()
            for i, x in at.items():
                for j, y in own.items():
                    a, b = _box(pieces.bounds(i), x), _box(pieces.bounds(j), y)
                    if (a[0] < b[1]).all() and (b[0] < a[1]).all():
                        v = pieces.overlap(i, x, j, y)
                        s = i if pieces[i].volume < pieces[j].volume else j
                        if v is not None and v > max(0.05 * pieces[s].volume, 1.0):
                            out.add(s)
            if not out or out & {core, k} or any(result[i].basis != MATCHED or pieces[i].area > f.area for i in out):
                return False
            rest = pieces.group({i: m for i, m in at.items() if i not in out}), pieces.group({j: m for j, m in g.members(k).items() if j not in out})
            c, _ = confidence(measure(*rest, f.matrix), 0.0, rest[1].area, False)
            if c < CLEAR:
                return False
            for i in out:
                journal.append("Taken back: '%s' gave way to a larger joint between '%s' and '%s'" % (parts[i].name, parts[first(core)].name, parts[first(k)].name))
                g.of[i] = i
                mark(i, UNPLACED, 0.0)
                result[i].evidence = []
                alive.append(i)
                shapes[i] = pieces.group(g.members(i))
            for q, r in ((core, rest[0]), (k, rest[1])):
                shapes[q] = r
            for key in [x for x in seen if x[0] in (core, k) or x[1] in (core, k)]:
                del seen[key]
            ev.cache.clear()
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
                    for worth, core, k in sorted(pairs, reverse=True):
                        if worth <= 0:
                            break
                        if core in changed or k in changed:
                            continue
                        if time.time() - t0 > budget:
                            late = True
                            return grown
                        got = best_place(core, k)
                        if not clear(core, k, got):
                            if not make_way(core, k, got):
                                continue
                            got = best_place(core, k)
                            if not clear(core, k, got):
                                continue
                        if ev.look(g.members(k), max(depth, 5), g.members(core)):       # before it is final: is there another place as good?
                            got = best_place(core, k)
                        if clear(core, k, got) and better_elsewhere(core, k, got[0][0], depth):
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
                for own in sets:
                    for i in own:
                        g.of[i] = min(own)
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
            return [x for x in open_now() if not {x[0], x[1]} & backup and frozenset(x[:2]) not in two and not outdone(x)]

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
        freed = guessed = False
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
            sure = [x for x in open_now() if seen[x][1][0][1] >= SURE and not left_over(x[0], x[1], seen[x][1][0][0]) and not outdone(x)]
            if sure:
                core, k, _ = best = max(sure, key=lambda x: (seen[x][1][0][0].lock > 0.75, round(float(seen[x][1][0][1]), 1), seen[x][1][0][0].score))
                if result[first(core)].basis == UNPLACED:
                    mark(first(core), KEPT, 1.0)
                accept(core, k, seen[best][1], MATCHED)
                continue
            if waiting:                         # does the figure need it after all, like the second half of a ball?
                alive = sorted([*alive, *waiting])
                for j in waiting:               # with a figure around the first one, the copy may well be left over
                    if any(j != i and parts[i].color == parts[j].color and _equal(pieces[i], pieces[j]) and len(g.members(g.of[i])) > 1 for i in rows):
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
                        g.of[j] == main and parts[i].color == parts[j].color and _equal(pieces[i], pieces[j]) for j in rows if j != i)
                    if i in spare or i in backup or twice:
                        mark(i, UNPLACED, 0.0, SPARE)
                        continue
                    mark(i, UNPLACED, c, "the time limit was reached before it was tried" if late and k not in guess else
                         "the time limit was reached before its place was settled" if late and c >= LIKELY else
                         why or "no surface of it matches another part well enough")

    # Result ----------------------------------------------------------------
    motions = {i: g.at[i] for i in range(n)}
    for i, j in _swap_by_color(parts, [i for i in rows if result[i].basis == MATCHED], motions, g.of, pieces):
        result[i].others, result[j].others = [], []
        notes.append("'%s' and '%s' are equal and changed places, so that each sits beside parts of its own color." % (parts[i].name, parts[j].name))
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
    for i in rows:                              # what was matched later may touch it
        if result[i].reason == ALONE and result[i].partners:
            mark(i, SAVED, 0.97, "", result[i].others)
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
    progress(1.0, "Assembly finished")
    return out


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


def _lay_on(a: Piece, b: Piece):
    """The motion that lays part a exactly on the equal part b, or None when they differ after all."""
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


def _accept(g, core, k, f, c, why, others, mark, result, basis):
    for i in g.members(k):
        if result[i].basis in (UNPLACED, KEPT) or basis == UNCERTAIN:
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
