"""Find out which objects of a file are another version of the rest, before anything is put together.

People pack more than one version into a project: the parts for one color each and the same figure in one
object for a multi-color printer, or a choice of two bases. Names and plates say so, and equal shapes prove it.
Such an object is set aside with the reason. Where it shows the same parts already put together, it also tells
where the separate ones belong. Nothing is removed from the file.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial.transform import Rotation

from .nearest import SurfaceIndex

CHOICE = re.compile(r"(?<![a-z])(option(al)?|alternat(iv)?e|alternativ[ao]?|bonus|opcional|opci[oó]n)(?![a-z])", re.I)
SINGLE = re.compile(r"(?<![a-z])(no|non|not|without|sin|sem|senza|ohne|sans)[\s_-]*(ams|mmu)(?![a-z])", re.I)
VARIANT = re.compile(r"(?<![a-z])(ams|mmu|multi[\s_-]?colou?r|single[\s_-]?colou?r|one[\s_-]?colou?r|painted|version|variant|one[\s_-]?piece|"
                     r"complete|full|assembled|preview|no|non|not|without|sin|sem|senza|ohne|sans)(?![a-z])", re.I)
WHOLE = re.compile(r"(?<![a-z])(complete|completo|completa|assembled|whole|one[\s_-]?piece|all[\s_-]?in[\s_-]?one|finished)(?![a-z])", re.I)
EXTENT = re.compile(r"(?<![a-z])(with|mit|con|com|avec)(?![a-z])", re.I)      # "eyes with surround", "eyes without surround"


# What an object of a file can be. The words are the ones people read.
PART, CONNECTOR, VERSION, FIGURE, OPTION, NOTE, LEFTOVER, UNWANTED = (
    "Part", "Connector", "Another version", "Complete figure", "Optional", "Printed note", "Leftover", "Left out by you")


class Versions:
    def __init__(self):
        self.aside: dict[int, str] = {}         # row -> why it is not used, for example because it is another version of something
        self.kind: dict[int, str] = {}          # row -> what it is then, in one word
        self.layouts: list[dict] = []           # {row: motion}: places read from an object that holds the parts put together

    def put(self, row: int, kind: str, why: str) -> None:
        self.aside[row], self.kind[row] = why, kind


def _plate(p) -> str:
    return p.metadata.get("plate_name", "")


def _says(p) -> bool:
    """Whether a name near the part speaks of a version."""
    return any(CHOICE.search(x) or VARIANT.search(x) for x in (_plate(p), p.group or "") if x)


def _sizes(p):
    v = p.vertices - p.vertices.mean(0)
    a, b, c = v[p.faces[:, 0]], v[p.faces[:, 1]], v[p.faces[:, 2]]
    n = np.cross(b - a, c - a)
    return abs(float(np.einsum("ij,ij->", a, n)) / 6), float(np.linalg.norm(n, axis=1).sum() / 2)


def _moments(v, f):
    """Volume, middle and second moments of a closed mesh, taken around the origin."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    s = a + b + c
    second = (np.einsum("i,ij,ik->jk", vol, s, s) + sum(np.einsum("i,ij,ik->jk", vol, x, x) for x in (a, b, c))) / 20
    return float(vol.sum()), (vol[:, None] * s).sum(0) / 4, second


def _form(moments) -> np.ndarray:
    """Volume and main second moments of several meshes together: the same wherever the thing lies and however it is turned."""
    v, c, s = (sum(x) for x in zip(*moments))
    return np.array([abs(v), *np.cbrt(np.abs(np.linalg.eigvalsh(s / v - np.outer(c, c) / v ** 2)))])


def _frame(moments):
    """The middle of several meshes together and their main directions."""
    v, c, s = (sum(x) for x in zip(*moments))
    _, x = np.linalg.eigh(s / v - np.outer(c, c) / v ** 2)
    x[:, 0] *= np.sign(np.linalg.det(x))
    return c / v, x


def _in_one(halves, whole) -> bool:
    """Whether two cut pieces, laid together, have the outside of one whole part. `halves`: [(v, f), (v, f)]"""
    v, f = whole
    index = SurfaceIndex(v, f)
    pick = np.random.default_rng(2)

    def spots(v, f, n):
        t = v[f]
        k = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a = np.linalg.norm(k, axis=1)
        i = pick.choice(len(f), n, p=a / a.sum())
        w = pick.dirichlet((1, 1, 1), n)
        return np.einsum("ij,ijk->ik", w, t[i]), k[i] / np.maximum(a[i], 1e-30)[:, None]
    each = [spots(*h, 6000)[0] for h in halves]
    p = np.concatenate(each)
    q, _ = spots(v, f, 6000)
    ca, xa = _frame([_moments(*h) for h in halves])
    cb, xb = _frame([_moments(v, f)])
    few, start = p[::40], []
    for turn in Rotation.create_group("O").as_matrix():
        m = xb @ turn @ xa.T
        start.append((np.minimum(index.closest((few - ca) @ m.T + cb, exact=False)[0], 2).mean(), m))

    def settle(p, m, at, reaches):
        """Lay the points on the whole part, led by those that are already close."""
        for reach in reaches:
            x = p @ m.T + at
            d, _, to = index.closest(x, exact=False)
            ok = d < max(reach, np.quantile(d, 0.4))
            x, y = x[ok], (x + to)[ok]
            u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
            k = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            m, at = k @ m, k @ at + y.mean(0) - k @ x.mean(0)
        return m, at
    for _, m in sorted(start, key=lambda x: x[0])[:4]:
        m, at = settle(p[::4], m, cb - m @ ca, [6, 3, 2] * 12)
        left = np.ones(len(q), bool)                # spots of the whole that neither piece covers
        held = []
        for h, mine in zip(halves, each):           # each by itself: the cut may have left a gap between them
            a, b = settle(mine[::2], m, at, [3, 1.5, 0.8, 0.4, 0.4] * 8)
            held.append((index.closest(mine @ a.T + b, exact=False)[0] < 0.15).mean())
            left &= SurfaceIndex(*h).closest((q - b) @ a, exact=False)[0] > 0.15
        if min(held) > 0.5 and left.mean() < 0.2:   # the rest of each piece is its cut face and the holes in it
            return True
    return False


def find(parts, rows, lay_on, check=lambda: None, joined=()) -> Versions:
    """`lay_on(i, j)` gives the motion that lays part i exactly on part j, or None when they differ.
    `joined`: (i, j, motion of j onto i) for pieces that the slicer's cut tool made from one part."""
    out = Versions()
    items: dict = {}
    for i in rows:
        if "item" in parts[i].metadata:
            items.setdefault((parts[i].source, parts[i].metadata["item"]), []).append(i)
    many = {k: r for k, r in items.items() if len(r) > 1}
    option = [k for k, r in items.items() if CHOICE.search(_plate(parts[r[0]])) or CHOICE.search(parts[r[0]].group or parts[r[0]].name or "")]
    color = lambda i: 1 if parts[i].paint is None else len(np.unique(parts[i].paint.labels))
    twice = len(items) == 2 and len({color(r[0]) > 1 for r in items.values()}) == 2
    if len(items) < 3 and not many and not option and not twice:
        return out
    size = {i: _sizes(parts[i]) for i in rows}
    volume = lambda some: sum(size[i][0] for i in some)
    where = {i: k for k, r in items.items() for i in r}
    known: dict = {}

    def same(i, j):
        """The motion from part i onto its equal j, or None."""
        if (i, j) not in known:
            check()
            (a, b), (c, d) = size[i], size[j]
            near = abs(a - c) <= 0.002 * max(a, c, 1e-9) and abs(b - d) <= 0.002 * max(b, d, 1e-9)
            known[i, j] = lay_on(i, j) if near else None
        return known[i, j]

    # 1. An object that holds the same parts already put together.
    def again(a, b) -> bool:
        """Whether two objects are the same, part for part."""
        left = list(items[b])
        for i in items[a] if len(items[a]) == len(left) else [None]:
            j = next((j for j in left if i is not None and same(i, j) is not None), None)
            if j is None:
                return False
            left.remove(j)
        return True
    for k in sorted(many, key=lambda k: -len(many[k])):
        whole = many[k]
        rest = [i for i in rows if where.get(i) != k and i not in out.aside]
        rest = [i for i in rest if not (where.get(i) in many and again(k, where[i]))]
        layout: dict = {}
        found = []
        for w in sorted(whole, key=lambda i: -size[i][0]):
            for i in sorted((i for i in rest if i not in layout), key=lambda i: parts[i].color != parts[w].color):
                m = same(i, w)
                if m is not None:
                    layout[i] = m
                    found.append(w)
                    break
        if len(found) < 2 or volume(found) < 0.8 * volume(whole):
            continue
        # A wheel in one piece and the parts of a second wheel look just like this. So either a name has to speak
        # of a version, or the object has to be most of the figure.
        if not any(_says(parts[i]) for i in whole) and volume(whole) < 0.5 * volume(rest):
            continue
        for i in whole:
            out.put(i, VERSION, "'%s' holds the same parts already put together, so it is another version of them" % (parts[i].group or parts[i].name))
        out.layouts.append(layout)

    # 2. The same part names on two plates whose names only differ in the version.
    def key(k):
        r = items[k]
        names = sorted(parts[i].name.strip().lower() for i in r)
        plate = _plate(parts[r[0]])
        base = re.sub(r"[\W_]+", " ", EXTENT.sub(" ", VARIANT.sub(" ", plate))).strip().lower()
        return (tuple(names), base) if len(r) > 1 and base and VARIANT.search(plate) and not all(re.fullmatch(r"[\W\d_]*", n) for n in names) else None
    alike: dict = {}
    for k in many:
        if key(k) is not None and not set(items[k]) & out.aside.keys():
            alike.setdefault(key(k), []).append(k)
    for group in alike.values():
        plates = {_plate(parts[items[k][0]]) for k in group}
        if len(plates) < 2:
            continue
        keep = sorted(group, key=lambda k: (not SINGLE.search(_plate(parts[items[k][0]])), k))[0]
        main = lambda k: np.sort(np.ptp(parts[max(items[k], key=lambda i: size[i][1])].vertices, axis=0))[1:]
        for k in group:
            if _plate(parts[items[k][0]]) != _plate(parts[items[keep][0]]) and (np.abs(np.log(main(k) / np.maximum(main(keep), 1e-9))) < 0.2).all():
                for i in items[k]:
                    out.put(i, VERSION, "plate '%s' holds another version of the parts on plate '%s'" % (_plate(parts[i]), _plate(parts[items[keep][0]])))

    # 3. A part that is there whole, and also cut in two to fit the printer.
    for i, j, m in joined:
        if {i, j} & out.aside.keys() or i not in size or j not in size:
            continue
        both = size[i][0] + size[j][0]
        for k in rows:
            if k in (i, j) or k in out.aside or "connectors" in parts[k].metadata or abs(size[k][0] / max(both, 1e-9) - 1) > 0.04:
                continue
            check()
            moved = parts[j].vertices @ m[:3, :3].T + m[:3, 3]
            mid = parts[i].vertices.mean(0)
            a = _form([_moments(parts[i].vertices - mid, parts[i].faces), _moments(moved - mid, parts[j].faces)])
            b = _form([_moments(parts[k].vertices - parts[k].vertices.mean(0), parts[k].faces)])
            if (np.abs(a / b - 1) < 0.06).all() and _in_one([(parts[i].vertices, parts[i].faces), (moved, parts[j].faces)], (parts[k].vertices, parts[k].faces)):
                out.put(k, VERSION, "it is '%s' and '%s' in one piece" % (parts[i].name, parts[j].name))

    # 4. The figure the others were taken from: they are called after it, it is the largest thing in the file, and it is about
    # as much as all of them together. A body whose ears and paws are called after it is far more than those.
    for k, r in items.items():
        name = (parts[r[0]].group or parts[r[0]].name).strip()
        name = re.sub(r"\.(stl|obj|3mf|step|stp)$", "", name, flags=re.I)
        if len(name) < 4 or set(r) & out.aside.keys():
            continue
        others = [q for q, o in items.items() if q != k and re.fullmatch(re.escape(name) + r"(\.(stl|obj|3mf|step|stp))?[_\s-]\d+", (parts[o[0]].group or parts[o[0]].name).strip(), re.I)]
        children = [i for q in others for i in items[q] if i not in out.aside]
        if len(others) > 1 and sum(size[i][1] for i in r) >= max(sum(size[i][1] for i in o) for o in items.values()) and 0.8 < volume(r) / max(volume(children), 1e-9) < 1.5:
            for i in r:
                out.put(i, FIGURE, "it looks like the complete figure: the largest object in the file, and others are called after it")

    # The same without such names: one object is as much as all the others together, to a thousandth, as it is when they were
    # split from it. With a name that says so, a looser fit will do, because of gaps and hollow parts.
    if not any(kind == FIGURE for kind in out.kind.values()):
        rest = [i for i in rows if i not in out.aside]
        for k, r in items.items():
            others = volume([i for i in rest if where.get(i) != k])
            named = WHOLE.search((parts[r[0]].group or parts[r[0]].name).replace("_", " "))
            if set(r) & out.aside.keys() or len(rest) - len(r) < 3 or others <= 0:
                continue
            ratio = volume(r) / others
            if abs(ratio - 1) < 0.001 or named and 0.85 < ratio < 1.2:
                for i in r:
                    out.put(i, FIGURE, "it looks like the complete figure: it has as much material as all the other parts together")
                break

    # 5. What the file itself calls a choice.
    rest = [i for i in rows if i not in out.aside and where.get(i) not in option]
    extra = [i for k in option for i in items[k] if i not in out.aside]
    if len(rest) > 1 and volume(rest) > 0.3 * volume(rest + extra):
        for i in extra:
            plate = _plate(parts[i])
            out.put(i, OPTION, "the file calls its plate '%s'" % plate if CHOICE.search(plate) else "the file calls it '%s'" % (parts[i].group or parts[i].name))

    # 6. A note to the person who prints it, made with the slicer's text tool: flat letters in an object of their own.
    for k, r in items.items():
        if all(re.fullmatch(r"text(_shape)?[\s_-]*\d*", (parts[i].group or parts[i].name).strip(), re.I) for i in r) and not set(r) & out.aside.keys() and len(r) < len(rows):
            side = np.sort(np.ptp(np.concatenate([parts[i].vertices for i in r]) , axis=0))
            if side[0] < 0.1 * side[2]:
                for i in r:
                    out.put(i, NOTE, "it is flat text, which looks like a note and not like a part of the figure")

    # 7. The loose pins of a cut whose pieces are all another version.
    for i in rows:
        if parts[i].metadata.get("dowel") and i not in out.aside:
            mates = [j for j in rows if parts[j].metadata.get("cut") == parts[i].metadata.get("cut") and parts[j].source == parts[i].source and not parts[j].metadata.get("dowel")]
            if mates and all(j in out.aside for j in mates):
                out.put(i, VERSION, "it holds '%s' together, which is another version" % parts[mates[0]].name)

    # 8. The same object painted in several colors and plain: one for a multi-color printer, one for every other.
    for i in rows:
        if i not in out.aside and color(i) > 1:
            plain = next((j for j in rows if j not in out.aside and color(j) == 1 and same(i, j) is not None), None)
            if plain is not None:
                out.put(i, VERSION, "it is '%s' once more, painted in %d colors" % (parts[plain].name, color(i)))

    # 9. What lies beside the plates is never printed. That alone is no proof: in one real file connectors lie there that
    # fill holes of the figure exactly. But a second copy of something that is on a plate was left over.
    for source in {parts[i].source for i in rows}:
        mine = [i for i in rows if parts[i].source == source and i not in out.aside]
        on = [i for i in mine if "plate" in parts[i].metadata]
        if 2 * len(on) < len(mine) or len(on) < 2:
            continue
        for i in mine:
            if "plate" in parts[i].metadata:
                continue
            twin = next((j for j in on if same(i, j) is not None), None)
            if twin is not None:
                out.put(i, LEFTOVER, "it lies on no plate, and '%s' on a plate is the same part" % parts[twin].name)
    return out
