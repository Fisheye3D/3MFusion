"""Small split models with known right answers, all made by code. Sizes are in mm."""
import json
import zipfile

import manifold3d as m3
import numpy as np

from threemfusion.geometry.solid import to_arrays
from threemfusion.model import Part


def body(s, name, color=0, length=1.5):
    v, f = to_arrays(s.refine_to_length(length) if length else s)
    return Part(name, v, f, color, group=name, source="made.3mf")


def turn(axis, degrees, move=(0, 0, 0)):
    a = np.array(axis, float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(degrees)
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
    m[:3, 3] = move
    return m


def wave(p):
    return 1.6 * np.sin(p[:, 0] / 5) + 1.2 * np.cos(p[:, 1] / 4 + p[:, 0] / 9)


def torn_block():
    """A block torn in two along an irregular surface."""
    def shape(z0, z1, at_top):
        s = m3.Manifold.cube((40, 28, z1 - z0)).translate((0, 0, z0)).refine_to_length(1.5)

        def warp(p):
            q = p.copy()
            q[:, 2] += wave(p) * (np.abs(p[:, 2] - (z1 if at_top else z0)) < 1e-6)
            return q
        return s.warp_batch(warp)
    return [body(shape(0, 12, True), "Lower", 0, 0), body(shape(12, 24, False), "Upper", 1, 0)]


def ball_in_cup():
    """Curved mating faces with two flat sides, so that only one turn fits."""
    ball = m3.Manifold.sphere(10, 96) - m3.Manifold.cube((20, 40, 40), True).translate((17, 0, 0)) - m3.Manifold.cube((40, 20, 40), True).translate((0, 18, 0))
    cup = m3.Manifold.cube((36, 34, 16), True).translate((0, 0, -9)) - ball
    return [body(cup, "Cup"), body(ball, "Ball", 1)]


def pegged():
    """A flat cut that only the two pegs of different size settle."""
    a = m3.Manifold.cube((40, 26, 8)) - m3.Manifold.cylinder(5, 4, 4, 48).translate((9, 8, 3)) - m3.Manifold.cylinder(5, 2.5, 2.5, 48).translate((31, 17, 3))
    b = m3.Manifold.cube((40, 26, 7)).translate((0, 0, 8)) + m3.Manifold.cylinder(5, 4, 4, 48).translate((9, 8, 3)) + m3.Manifold.cylinder(5, 2.5, 2.5, 48).translate((31, 17, 3))
    return [body(a, "Socket"), body(b, "Pegs", 1)]


def tower():
    """Five parts in a chain, each joint of another shape, so that errors would add up."""
    foot = [(20, 14), (14, 18), (17, 9), (9, 15)]

    def peg(k, z):                              # a rectangle with a key, because a plain one fits after half a turn too
        w, d = foot[k]
        key = m3.Manifold.cube((4, 4, 3), True).translate((w / 2 - 2, d / 2 + 1, 0))
        return (m3.Manifold.cube((w, d, 3), True) + key).translate((1.5 * (k % 2), k - 1.5, z))

    out, z = [], 0.0
    for k in range(5):
        s = m3.Manifold.cube((26, 24, 10), True).translate((0, 0, z + 5))
        if k < 4:
            s += peg(k, z + 11.5)
        if k > 0:
            s -= peg(k - 1, z + 1.5)
        s += m3.Manifold.sphere(3, 24).translate((13, -8 + 3 * k, z + 5))       # each block looks different outside
        out.append(body(s, "Block %d" % (k + 1), k % 4))
        z += 10
    return out


def figure():
    """The tower with an arm, a nose and a foot, so that every side looks different."""
    more = [((22, 6, 6), (22, 4, 36), 1), ((6, 12, 8), (-2, -17, 44), 2), ((14, 10, 8), (-18, 5, 4), 3)]
    return tower() + [body(m3.Manifold.cube(size, True).translate(at), "Limb %d" % k, c) for k, (size, at, c) in enumerate(more)]


def face_with_eyes():
    """Two equal eyes for two equal holes: both ways round are right."""
    eye = m3.Manifold.cylinder(6, 4, 4, 48)
    head = m3.Manifold.cube((44, 30, 14), True).translate((0, 0, 1)) + m3.Manifold.cylinder(6, 5, 5, 48).translate((16, 13, 5))
    eyes = [eye.translate((x, 0, 3)) for x in (-9, 9)]
    return [body(head - eyes[0] - eyes[1], "Head"), body(eyes[0], "Eye", 1), body(eyes[1], "Eye", 1)]


def plug_and_sleeve():
    """A long tapered plug with six sides, 0.1 mm smaller than its sleeve. It tolerates hardly any tilt.
    One side is cut flat, so that only one turn is right."""
    def cone(low, high, r0, r1):
        return m3.Manifold.cylinder(high - low, r0, r1, 6).translate((0, 0, low)).trim_by_plane((1, 0, 0), -r0 * 0.55)
    sleeve = m3.Manifold.cylinder(34, 13, 15, 64) - cone(10, 34.01, 6, 10)
    plug = cone(10.1, 34, 5.9, 9.9) + m3.Manifold.sphere(13, 48).translate((2, 0, 48))
    return [body(sleeve, "Sleeve"), body(plug, "Plug", 1)]


def two_square_pegs():
    """Two blocks on square pegs of equal size. The pegs have the colors of their blocks, and 0.4 mm of room at the ends.
    A round pin on each block leaves only one turn, because a square peg alone allows four."""
    peg = m3.Manifold.cube((5, 5, 9), True)
    slot = m3.Manifold.cube((5.1, 5.1, 9.8), True)
    out = []
    for k, x in enumerate((0, 60)):
        a = m3.Manifold.cube((30, 20 + 4 * k, 12)).translate((x, 0, 0))
        out.append((a, slot.rotate((0, 0, 20 + 25 * k)).translate((x + 9 + 8 * k, 11, 12))))
    base = m3.Manifold.cube((100, 30, 6)).translate((-5, -3, 12))
    pin = lambda x, r: m3.Manifold.cylinder(3, r, r, 32).translate((x + 25, 5, 12))
    low = [a - s + pin(x, 2) for (a, s), x in zip(out, (0, 60))]
    base = base - pin(0, 2.05) - pin(60, 2.05)
    for _, s in out:
        base = base - s
    pegs = [peg.rotate((0, 0, 20 + 25 * k)).translate((60 * k + 9 + 8 * k, 11, 12)) for k in (0, 1)]
    return [body(base, "Base", 0), body(low[0], "Left", 1), body(low[1], "Right", 2), body(pegs[0], "Peg L", 1), body(pegs[1], "Peg R", 2)]


def hooked():
    """A foot turned in under a ledge: it cannot be pulled out, and all of the ledge is hidden."""
    stem = m3.Manifold.cube((8, 8, 14), True).translate((0, 0, 0))
    foot = m3.Manifold.cube((14, 8, 4), True).translate((3, 0, -5))
    peg = stem + foot + m3.Manifold.cube((22, 22, 4), True).translate((0, 0, 9))
    block = m3.Manifold.cube((40, 40, 20), True).translate((0, 0, -3)) - stem - foot
    return [body(block, "Block"), body(peg, "Hook", 1)]


def caged():
    """A ball inside a closed box."""
    box = m3.Manifold.cube((30, 30, 30), True) - m3.Manifold.sphere(10, 64)
    return [body(box, "Box"), body(m3.Manifold.sphere(10, 64), "Inner", 1)]


def scatter(parts, seed=1):
    """Turn and move every part but the first. Returns the parts and the motions that were used."""
    r = np.random.default_rng(seed)
    out, used = [parts[0]], [np.eye(4)]
    for k, p in enumerate(parts[1:]):
        m = turn(r.normal(size=3), r.uniform(40, 170), (70 * (k + 1), 15, r.uniform(-20, 20)))
        q = p.moved(m)
        q.transform = np.eye(4)                 # nothing may give the answer away
        out.append(q)
        used.append(m)
    return out, used


def error(parts, motions, truth, against=0):
    """Largest distance of any vertex from its right place, seen from part `against`."""
    base = np.linalg.inv(motions[against] @ truth[against])
    worst = 0.0
    for p, m, t in zip(parts, motions, truth):
        a = base @ m
        there = p.vertices @ a[:3, :3].T + a[:3, 3]
        b = np.linalg.inv(t)
        want = p.vertices @ b[:3, :3].T + b[:3, 3]
        worst = max(worst, float(np.linalg.norm(there - want, axis=1).max()))
    return worst


# Files ----------------------------------------------------------------------
def _mesh(p):
    return "<mesh><vertices>%s</vertices><triangles>%s</triangles></mesh>" % (
        "".join('<vertex x="%.6f" y="%.6f" z="%.6f"/>' % tuple(v) for v in p.vertices),
        "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(f) for f in p.faces))


def _t(m):
    return " ".join("%.9f" % x for x in m[:3].T.ravel())


def bambu_file(path, parts, plate, assembled=None, unit="millimeter"):
    """Each part is its own object, placed on the plate by `plate`, and
    in the slicer's assembly view by `assembled` (None: not stored)."""
    obj = "".join('<object id="%d" type="model">%s</object>' % (i + 1, _mesh(p)) for i, p in enumerate(parts))
    top = "".join('<object id="%d" type="model"><components><component objectid="%d"/></components></object>' % (i + 101, i + 1) for i in range(len(parts)))
    items = "".join('<item objectid="%d" transform="%s"/>' % (i + 101, _t(m)) for i, m in enumerate(plate))
    model = ('<?xml version="1.0" encoding="UTF-8"?><model unit="%s" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             '<resources>%s%s</resources><build>%s</build></model>' % (unit, obj, top, items))
    cfg = "".join('<object id="%d"><metadata key="name" value="%s"/><metadata key="extruder" value="%d"/><part id="%d" subtype="normal_part">'
                  '<metadata key="name" value="%s"/></part></object>' % (i + 101, p.name, p.color + 1, i + 1, p.name) for i, p in enumerate(parts))
    if assembled is not None:
        cfg += "<assemble>%s</assemble>" % "".join(
            '<assemble_item object_id="%d" instance_id="0" transform="%s" offset="0 0 0"/>' % (i + 101, _t(m)) for i, m in enumerate(assembled))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", "<config>%s</config>" % cfg)
        z.writestr("Metadata/project_settings.config", json.dumps({"filament_colour": ["#FFFFFF", "#DC1E1E", "#1E3CDC", "#1EA046"]}))
    return path
