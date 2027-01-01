"""Models with known right answers for measuring the assembly engine. Everything is made by code.

A case is a whole object that was cut up. Every part keeps the place it really has ("truth"), then it is centred,
turned and moved so that nothing but its shape can give the answer. Variations make the cut faces differ from each
other the way real files do: meshed again, with clearance, smoothed, with noise, with holes."""
from __future__ import annotations

from dataclasses import dataclass, field

import manifold3d as m3
import numpy as np

from threemfusion.geometry.solid import to_arrays
from threemfusion.model import Part

M = m3.Manifold


@dataclass
class Case:
    name: str
    kind: str                                   # B cut apart, C mechanical, D not settled by the shape alone
    parts: list                                 # as they lie before assembling
    truth: list                                 # motion that brings each part home, or None for a part that belongs nowhere
    open: set = field(default_factory=set)      # parts whose place the shape does not settle: they may not be called sure
    note: str = ""


def turned(rng) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def place(r, t=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


# Whole objects --------------------------------------------------------------
def lump(rng, size, at=(0, 0, 0), bumps=0.06, edge=2.0):
    """An ellipsoid with a gently uneven surface."""
    size = np.array(size, float)
    k, a = rng.normal(size=(6, 3)) * 2.2, rng.uniform(0, 6.3, 6)

    def warp(p):
        n = p / np.linalg.norm(p, axis=1, keepdims=True)
        return n * (1 + bumps * np.sin(n @ k.T + a).sum(1) / 2)[:, None] * size + at
    return M.sphere(1, int(np.clip(6.3 * size.max() / edge / 4, 6, 60)) * 4).warp_batch(warp)


def critter(rng):
    """A small animal: body, head, ears, arms, feet. No two sides are alike."""
    j = lambda s=1.0: rng.normal(size=3) * s
    s = lump(rng, (24, 20, 28), (0, 0, 0)) + lump(rng, (20, 18, 18), np.array([1, -3, 38]) + j())
    s += lump(rng, (6, 3.5, 9), np.array([-13, 0, 56]) + j()) + lump(rng, (6, 3.5, 9), np.array([14, 0, 56]) + j())
    s += lump(rng, (7, 8, 14), np.array([-24, -6, 6]) + j(2)) + lump(rng, (7, 8, 14), np.array([24, -8, 4]) + j(2))
    s += lump(rng, (9, 14, 7), np.array([-12, -14, -24]) + j(2)) + lump(rng, (9, 14, 7), np.array([12, -13, -24]) + j(2))
    s += lump(rng, (6, 5, 5), np.array([1, -19, 34]) + j(0.5))
    return max(s.decompose(), key=lambda p: p.volume())         # nothing may float beside it


def housing(rng):
    """A machined block with a boss, steps and holes."""
    s = M.cube((80, 46, 30), True) + M.cylinder(24, 15, 15, 96).translate((-18, 2, 10)) + M.cube((22, 30, 14), True).translate((26, -4, 20))
    s -= M.cylinder(80, 7, 7, 64).translate((-18, 2, -40)) + M.cylinder(60, 3, 3, 48).translate((30, 14, -30)) + M.cylinder(60, 3, 3, 48).translate((-33, -17, -30))
    return s - M.cube((14, 60, 8), True).translate((8, 0, -13))


# Cutting --------------------------------------------------------------------
def sheet(rng, centre, normal, wave, reach=140.0, shift=0.0):
    """Everything on one side of an uneven sheet."""
    k, a = rng.normal(size=(5, 2)) * (0.16 if wave < 3 else 0.10), rng.uniform(0, 6.3, 5)
    z = np.asarray(normal, float) / np.linalg.norm(normal)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.7 else [0, 1, 0])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z], 1)

    def side(shift, length=3.0):
        s = M.cube((reach, reach, reach), True).translate((0, 0, -reach / 2))
        if wave:
            s = s.refine_to_length(length)

        def warp(p):
            q = p.copy()
            top = p[:, 2] > -1e-6
            q[top, 2] += shift + wave * np.sin(p[top, :2] @ k.T + a).sum(1) / 2.2
            return q @ r.T + centre
        return s.warp_batch(warp)
    return side


def pieces_of(s, share=0.0):
    return [p for p in s.decompose() if p.volume() > max(share, 1e-3)]


def cut(rng, s, count, wave, gap=0.0, same=False):
    """Cut the largest piece again and again until there are `count`. same: both sides of a cut get the same triangles."""
    parts = [s]
    least = 0.12 * s.volume() / count
    while len(parts) < count:
        parts.sort(key=lambda p: -p.volume())
        for tries in range(400):
            at = min(tries // 60, len(parts) - 1)           # the largest does not always come apart into just two
            p = parts[at]
            lo, hi = np.array(p.bounding_box()).reshape(2, 3)
            side = sheet(rng, (lo + hi) / 2 + rng.normal(size=3) * 0.08 * (hi - lo), rng.normal(size=3) / (hi - lo) ** 0.5 * (hi - lo) ** 1.0, wave)
            low, high = p ^ side(-gap / 2), p - side(gap / 2, 3.0 if same else 2.3)
            a, b = pieces_of(low), pieces_of(high)
            if len(a) == len(b) == 1 and min(a[0].volume(), b[0].volume()) > least * (1 - tries / 500):
                parts[at:at + 1] = [a[0], b[0]]
                break
        else:
            raise RuntimeError("no cut found")
    return parts


# Making the meshes differ ---------------------------------------------------
def mesh(s, how, rng, k):
    """how: exact, remeshed, rough. Vertices and triangles of a part."""
    if how == "exact":
        return to_arrays(s)
    s = s.simplify(0.01 + 0.012 * (k % 3))
    v, f = to_arrays(s.refine_to_length(1.6 + 0.5 * (k % 3)))
    if how == "remeshed":
        return v, f
    import trimesh                              # smoothed after the cut, a little noise, a few triangles missing
    t = trimesh.Trimesh(v, f, process=False)
    trimesh.smoothing.filter_taubin(t, iterations=4)
    v = np.asarray(t.vertices) + rng.normal(size=v.shape) * 0.012
    keep = np.ones(len(f), bool)
    keep[rng.choice(len(f), 3, replace=False)] = False
    return v, f[keep]


def case(name, kind, solids, how="exact", seed=1, names=None, colors=None, decoys=(), open=(), note="", keep=False):
    rng = np.random.default_rng(seed + 100)
    parts, truth = [], []
    for k, s in enumerate([*solids, *decoys]):
        v, f = mesh(s, how, rng, k)
        c = v.mean(0)
        m = place(turned(rng), rng.uniform(-150, 150, 3))
        if keep:
            c, m = np.zeros(3), np.eye(4)
        home = np.eye(4)
        home[:3, 3] = c
        home = home @ np.linalg.inv(m)
        v = (v - c) @ m[:3, :3].T + m[:3, 3]
        n = names[k] if names and k < len(names) else "Part %02d" % (k + 1)
        parts.append(Part(n, v, f, (colors or [0] * 99)[k], group=n, source="%s.stl" % n))
        truth.append(home if k < len(solids) else None)
    return Case(name, kind, parts, truth, set(open), note)


# Sections on separate plugs ------------------------------------------------
def on_plugs(rng, sections, room=0.1, halves=True, flat=True, sides=4):
    """A figure in sections that hold together by separate square plugs, as large figures for printing in colors do.
    Each section is cut once more, so that plugs and pieces of a section find each other before the sections do.
    Returns the pieces of the sections, the plugs, and the plugs' size."""
    whole = critter(rng)
    hole = lambda q: (M.cube((8 - 2 * q, 8 - 2 * q, 14 - 2 * q), True) if sides == 4 else M.cylinder(14 - 2 * q, 4.6 - q, 4.6 - q, sides, True))
    for _ in range(400):
        parts, plugs = [whole], []
        while len(parts) < sections:
            parts.sort(key=lambda p: -p.volume())
            p = parts[0]
            lo, hi = np.array(p.bounding_box()).reshape(2, 3)
            c, n = (lo + hi) / 2 + rng.normal(size=3) * 0.06 * (hi - lo), rng.normal(size=3) * (hi - lo)
            n /= np.linalg.norm(n)
            side = sheet(rng, c, n, 0.0 if flat else 2.0)(0.0)
            a, b = pieces_of(p ^ side), pieces_of(p - side)
            x = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.7 else [0, 1, 0])
            x /= np.linalg.norm(x)
            m = np.concatenate([np.stack([x, np.cross(n, x), n], 1), np.asarray(c)[:, None]], 1)
            plug, slot = hole(room).transform(m), hole(0).transform(m)
            wall = (M.cube((13, 13, 20), True)).transform(m)
            if len(a) != 1 or len(b) != 1 or (wall - p).volume() > 0.01 or any((slot ^ q).volume() > 0 for q in plugs) or min(a[0].volume(), b[0].volume()) < 0.1 * whole.volume():
                break
            parts[:1] = [a[0] - slot, b[0] - slot]
            plugs.append(plug)
        else:
            if not halves:
                return parts, plugs
            out = []
            for p in parts:
                try:
                    out += cut(rng, p, 2, 1.0, 0.0, True)
                except RuntimeError:
                    break
            else:
                return out, plugs
    raise RuntimeError("no way to cut it was found")


def plug_cases(seed=1):
    """The hard question of large figures: which way round a section sits on its plug, and which plug belongs into a hole."""
    r = lambda k: np.random.default_rng(seed * 1000 + 50 + k)
    for sections in (2, 3, 4):
        def make(n=sections, name="plug-%d-sections" % sections):
            parts, plugs = on_plugs(r(n), n)
            return case(name, "C", [*parts, *plugs], "remeshed", seed)
        yield make

    def strays(name="plug-strays"):
        parts, plugs = on_plugs(r(9), 3)
        wrong = [M.cube((7.4, 7.4, 22), True), M.cylinder(18, 3.6, 3.6, 6, True), M.cube((7.6, 5, 9), True)]
        return case(name, "D", [*parts, *plugs], "remeshed", seed, decoys=wrong, note="three pins of something else fit the holes loosely")
    yield strays


# The cases ------------------------------------------------------------------
def two(wave, how, gap, seed, body=critter):
    rng = np.random.default_rng(seed)
    return cut(rng, body(rng), 2, wave, gap, how == "exact")


def inlaid(rng, room):
    """A critter with eyes, a nose, a badge and buttons set into pockets."""
    s = critter(rng)
    # (shape, axis, how far in)
    tools = []
    disc = lambda r, h, n=48: M.cylinder(h, r, r, n)
    oval = M.cylinder(60, 1, 1, 48).scale((3.4, 2.4, 1))
    star = M.cylinder(60, 6, 6, 5) + M.cylinder(60, 6, 6, 5).rotate((0, 0, 36)).scale((0.8, 0.8, 1))
    for q, x, z in ((oval, -7, 43), (oval, 8, 43), (star, 1, 4), (disc(2.2, 60), 0, 18), (disc(3.0, 60), 2, -10)):
        tools.append(q.rotate((90, 0, 0)).translate((x, -6 if z > 30 else -8, z)))      # reaches out to the front
    out, body = [], s
    for t in tools:
        lo, hi = np.array((t ^ s).bounding_box()).reshape(2, 3)
        front = lo[1]
        deep = front + 5.0
        t = t.trim_by_plane((0, -1, 0), -deep)
        body = body - t
        c = np.array(t.bounding_box()).reshape(2, 3).mean(0)
        size = np.ptp(np.array(t.bounding_box()).reshape(2, 3), 0)
        small = t.translate(-c).scale((1 - 2 * room / size[0], 1, 1 - 2 * room / size[2])).translate(c).trim_by_plane((0, -1, 0), -(deep - room)) if room else t
        out.append(pieces_of(small ^ s)[0])
    return [body, *out]


def dovetail(room):
    prof = lambda r: m3.CrossSection([[(-6 - r, 0), (6 + r, 0), (9 + r, 6 + r), (-9 - r, 6 + r)]])
    rail = prof(0).extrude(40).translate((0, 0, 0))
    a = M.cube((44, 14, 50)).translate((-22, 0, 0)) - prof(room).extrude(41 + room).translate((0, 0, -1)) + M.cylinder(8, 5, 5, 32).translate((12, 7, 50))
    b = M.cube((36, 9, 46)).translate((-20, -9, 0)) + rail + M.cube((8, 8, 12)).translate((4, -17, 5))
    return [a, b]


def keyed_shaft(room):
    shaft = M.cylinder(50, 6, 6, 64) + M.cube((4, 4, 24), True).translate((6, 0, 30)) + M.cylinder(6, 11, 11, 64).translate((0, 0, 12)) + M.cube((6, 14, 5), True).translate((3, 0, 3))
    hub = M.cylinder(24, 18, 18, 96).translate((0, 0, 18 + room)) - M.cylinder(60, 6 + room, 6 + room, 64) - M.cube((4 + 2 * room, 4 + 2 * room, 60), True).translate((6, 0, 30))
    return [hub + M.cube((10, 8, 24)).translate((14, -4, 18 + room)), shaft]


def lid(room):
    box = M.cube((60, 40, 30)) - M.cube((54, 34, 30)).translate((3, 3, 3)) + M.cube((8, 6, 10)).translate((60, 6, 5))
    top = M.cube((60, 40, 4)).translate((0, 0, 30)) + M.cube((54 - 2 * room, 34 - 2 * room, 5)).translate((3 + room, 3 + room, 25)) + M.sphere(5, 32).translate((14, 10, 35))
    return [box, top]


def pinned(rng, room, pins, body=housing):
    """A flat cut, held by round pins that are parts of their own."""
    s = body(rng)
    low, high = s.split_by_plane((0.0, 0.0, 1.0), 2.0)
    at = [(-32, 14, 2.4), (30, -14, 2.4), (4, 16, 1.6)][:pins]
    low, high = pieces_of(low)[0], pieces_of(high)[0]
    out = []
    for x, y, r in at:
        hole = M.cylinder(14 + 2 * room, r + room, r + room, 48).translate((x, y, -5 - room))
        low, high = low - hole, high - hole
        out.append(M.cylinder(14, r, r, 48).translate((x, y, -5)))
    return [low, high, *out]


def ears(rng, room):
    """Left and right ears are mirror images. Each fits only its own side."""
    head = lump(rng, (22, 18, 20), bumps=0.0)
    ear = (lump(rng, (7, 4, 10), (17, 0, 18)) + M.cylinder(9, 2.5, 2.5, 5).translate((13, 0.5, 8)))
    left = ear.mirror((1, 0, 0))
    grown = lambda e: e if not room else e + e.translate((room, 0, 0)) + e.translate((-room, 0, 0)) + e.translate((0, room, 0)) + e.translate((0, -room, 0))
    return [head - grown(ear) - grown(left), ear, left]


def all_cases(seed=1):
    r = lambda k: np.random.default_rng(seed * 1000 + k)
    for wave, word in ((0.0, "flat"), (2.0, "wavy"), (5.0, "torn")):
        for how, gap, tag in (("exact", 0, "exact"), ("remeshed", 0, "remeshed"), ("remeshed", 0.2, "gap"), ("rough", 0.1, "rough")):
            yield lambda w=wave, h=how, g=gap, n="2-%s-%s" % (word, tag): case(n, "B", two(w, h, g, seed * 7 + int(w)), h, seed)
    for count in (5, 10, 20, 40):
        for how, gap, tag in (("exact", 0, "exact"), ("remeshed", 0.15, "gap")):
            yield lambda c=count, h=how, g=gap, n="%d-wavy-%s" % (count, tag): case(n, "B", cut(r(c), critter(r(c)), c, 2.0 if c < 20 else 1.2, g, h == "exact"), h, seed)
    yield lambda: case("10-flat-gap", "B", cut(r(5), critter(r(5)), 10, 0.0, 0.1), "remeshed", seed, note="flat faces: only their outlines tell them apart")
    for room, how, tag in ((0, "exact", "exact"), (0.15, "remeshed", "gap")):
        yield lambda q=room, h=how, t=tag: case("inlays-" + t, "B", inlaid(r(6), q), h, seed, ["Body", "Eye R", "Eye L", "Star", "Button", "Button big"], [0, 1, 1, 2, 3, 3])
    for f, n in ((dovetail, "dovetail"), (keyed_shaft, "keyed-shaft"), (lid, "lid")):
        # The lid also fits turned by 180 degrees. Only its knob would sit elsewhere, and the box does not tell where.
        yield lambda f=f, n=n: case(n, "D" if n == "lid" else "C", f(0.15), "remeshed", seed, open={1} if n == "lid" else ())
    yield lambda: case("housing-3-pins", "C", pinned(r(7), 0.1, 3), "remeshed", seed)
    yield lambda: case("mirrored-ears", "C", ears(r(8), 0.12), "remeshed", seed)
    ball = M.sphere(16, 96)
    yield lambda: case("ball-halves", "D", list(ball.split_by_plane((0.0, 0.0, 1.0), 0.0)), "remeshed", seed, note="every turn looks the same, so any is right")
    peg = lambda q: M.cube((6 - 2 * q, 6 - 2 * q, 8 - q)).translate((-3 + q, -3 + q, q))
    knob = M.cube((14, 14, 6), True).translate((0, 0, 11)) + M.cube((10, 5, 5), True).translate((8, 1, 11))
    block = M.cube((60, 30, 8)).translate((-15, -15, 0)) + M.sphere(5, 24).translate((-15, -15, 4))
    yield lambda: case("square-peg", "D", [block - peg(0), knob + peg(0.1)], "remeshed", seed, open=[1], note="four turns fit equally well")
    yield lambda: case("two-equal-holes", "D", [block - peg(0) - peg(0).translate((28, 3, 0)), knob + peg(0.1)], "remeshed", seed, open=[1], note="two holes and four turns")
    yield lambda: case("decoys", "D", two(2.0, "remeshed", 0.1, seed + 40), "remeshed", seed,
                       decoys=[lump(r(9), (12, 9, 7)), M.cube((16, 12, 9)), M.cylinder(9, 6, 6, 48)], note="three parts belong to something else")
    yield lambda: case("missing-part", "D", [p for k, p in enumerate(cut(r(11), critter(r(11)), 6, 2.0, 0.1)) if k != 2], "remeshed", seed, note="one part is not there")
    yield lambda: case("coordinates-kept", "A", cut(r(12), critter(r(12)), 12, 2.0, 0.1), "remeshed", seed, keep=True, note="separate files that kept the coordinates of the whole")
