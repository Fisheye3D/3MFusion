"""Original demonstration models, generated from code.

Run `python -m threemfusion.samples.build <folder>` to write them as 3MF files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import manifold3d as m3
import numpy as np

from ..geometry.boundary import brush
from ..geometry.solid import to_arrays
from ..geometry.surface import drop_degenerate
from ..io.write import write_3mf
from ..model import Color, Document, Paint, Part, parse_hex

M = m3.Manifold


def _palette(**colors) -> list[Color]:
    return [Color(k.replace("_", " ").capitalize(), parse_hex(v)) for k, v in colors.items()]


def ellipsoid(center, radii, segments=96) -> M:
    return M.sphere(1.0, segments).scale(radii).translate(center)


def capsule(a, b, ra, rb, segments=32) -> M:
    return M.batch_hull([M.sphere(ra, segments).translate(a), M.sphere(rb, segments).translate(b)])


def lathe(profile, segments=128) -> M:
    """Revolve (radius, height) points around Z."""
    return M.revolve(m3.CrossSection([np.array(profile, float)]), segments)


def tube_path(points, radii, segments=24) -> M:
    return M.batch_boolean([capsule(points[i], points[i + 1], radii[i], radii[i + 1], segments)
                            for i in range(len(points) - 1)], m3.OpType.Add)


def painted_union(name: str, items: list[tuple[M, int]]) -> Part:
    """Fuse solids into one body whose surface remembers each solid's color."""
    owner, solids = {}, []
    for s, c in items:
        s = s.as_original()
        owner[s.original_id()] = c
        solids.append(s)
    body = M.batch_boolean(solids, m3.OpType.Add)
    mesh = body.to_mesh64()
    runs = np.array(mesh.run_index).astype(np.int64) // 3
    label = np.repeat([owner[int(i)] for i in mesh.run_original_id], np.diff(runs)).astype(np.int32)
    v, f = to_arrays(body)
    ok = drop_degenerate(f)
    f, label = f[ok], label[ok]
    return Part(name, v, f, int(np.bincount(label).argmax()), Paint(v, f, label, np.arange(len(f))), name)


def mushroom_lantern() -> Document:
    pal = _palette(purple_cap="#7B3FA0", teal_spots="#1FB5A8", amber_underside="#F2A33A", ivory_stem="#EFE6D0",
                   green_base="#4C8C4A")
    t = np.linspace(0, np.pi / 2, 40)
    cap = lathe([(0, 46)] + [(34 * np.cos(a) ** 0.85, 46 + 26 * np.sin(a)) for a in t[:-1]] + [(0, 72)])
    gills = lathe([(0, 40)] + [(8, 40), (20, 42), (30, 45), (33, 46.5), (0, 46.5)])
    stem = lathe([(0, 4), (11, 4), (9, 14), (7.5, 26), (8, 38), (9, 42), (0, 42)])
    base = ellipsoid((0, 0, 3), (24, 22, 6)) ^ M.cube((80, 80, 20), True).translate((0, 0, 10))
    items = [(cap, 0), (gills, 2), (stem, 3), (base, 4)]
    for i in range(7):                                  # moss tufts and leaves round the base
        a = i * 2 * np.pi / 7 + 0.3
        items.append((ellipsoid((17 * np.cos(a), 16 * np.sin(a), 6.5), (4.5, 4.5, 4), 48), 4))
    part = painted_union("Enchanted Mushroom Lantern", items)
    # The spots are paint on the smooth cap, not separate shapes.
    spots = [(0.05, 1.45, 6.0)] + [(k * 2 * np.pi / 5, 0.95, 4.6) for k in range(5)] + \
            [(k * 2 * np.pi / 7 + 0.4, 0.42, 3.4) for k in range(7)]
    for az, el, r in spots:
        rad = 34 * np.cos(el) ** 0.85
        p = np.array([rad * np.cos(az), rad * np.sin(az), 46 + 26 * np.sin(el)])
        part.paint = brush(part.paint, p, r, 1, only=0)
    return Document([part], pal)


def hummingbird() -> Document:
    pal = _palette(turquoise_body="#20A4B0", copper_wings="#B8683A", ivory_beak="#F1E9D2", dark_joints="#2B2F36",
                   gold_details="#D9A92C")
    items = [
        (tube_path([(-20, 0, 20), (-8, 0, 26), (6, 0, 33), (15, 0, 40)], [4.5, 9.5, 9.0, 6.0], 48), 0),
        (ellipsoid((20, 0, 45), (8.5, 7.5, 7.5)), 0),
        (capsule((26, 0, 45.5), (50, 0, 49), 1.9, 0.8), 2),
        (ellipsoid((23.5, 6.2, 47), (2.4, 1.8, 2.4), 48), 3),
        (ellipsoid((23.5, -6.2, 47), (2.4, 1.8, 2.4), 48), 3),
    ]
    collar = M.cylinder(2.4, 7.6, 7.6, 64, True).rotate((0, 48, 0)).translate((13.8, 0, 38.6))
    items.append((collar, 4))
    for side in (1, -1):
        hinge = np.array([0, side * 9.0, 33])
        items.append((ellipsoid(hinge, (4.2, 4.2, 4.2), 64), 3))
        for k in range(6):                              # overlapping feather blades
            a = np.radians(8 + 21 * k)
            length = 40 - 4.2 * k
            d = np.array([-np.sin(a) * 0.95, side * np.cos(a), 0.55 * np.cos(a)])
            tip = hinge + d * length
            blade = M.batch_hull([M.sphere(1.7, 24).translate(hinge), ellipsoid(hinge + d * length * .6, (3.8, 3.4, 1.5), 32),
                                  M.sphere(1.3, 24).translate(tip)])
            items.append((blade, 1))
        items.append((M.sphere(1.7, 32).translate(hinge + np.array([0, side * 3.6, 1.6])), 4))
    for k in (-1, 0, 1):                                # tail feathers and rivets
        items.append((M.batch_hull([M.sphere(2.4, 24).translate((-19, 0, 20)),
                                    ellipsoid((-40, 9 * k, 9 + abs(k)), (4, 3, 1.5), 32)]), 1))
    for x, z in ((-14, 31.6), (-6, 36.2), (2, 40.2)):
        items.append((M.sphere(1.6, 32).translate((x, 0, z)), 4))
    post = lathe([(0, 0), (15, 0), (15, 2.5), (6, 4.5), (3, 8), (2.6, 24), (0, 24)]).translate((-2, 0, 0))
    items.append((post, 3))
    return Document([painted_union("Clockwork Hummingbird", items)], pal)


def airship() -> Document:
    """Separate parts, already in their assembled positions, for the Assemble workspace."""
    pal = _palette(cream_envelope="#E8D9B5", walnut_hull="#7A4A2B", brass_engine="#C9982E", red_wings="#A93A32",
                   steel_propeller="#8C96A0", glass_cockpit="#7FC4D6")
    env = ellipsoid((0, 0, 40), (48, 17, 17))
    hull = tube_path([(-20, 0, 12), (0, 0, 10), (20, 0, 13)], [5, 8, 5], 48)
    struts = M.batch_boolean([capsule((x, 0, 14), (x, 0, 30), 1.8, 1.8) for x in (-14, 0, 14)], m3.OpType.Add)
    hull = (hull + struts) - env
    cockpit = ellipsoid((22, 0, 16), (6, 5, 5)) - hull
    engine = M.cylinder(12, 4.5, 4.5, 48, True).rotate((0, 90, 0)).translate((-28, 0, 12)) - hull
    prop = M.batch_boolean([M.cylinder(4, 2, 2, 32, True).rotate((0, 90, 0)).translate((-36, 0, 12))] +
                           [ellipsoid((-36.5, 0, 6.5), (0.9, 2.2, 6.5), 32).translate((0, 0, -12)).rotate((k * 120, 0, 0))
                            .translate((0, 0, 12)).translate((0, 0, 0)) for k in range(3)], m3.OpType.Add) - engine
    doc = Document(palette=pal)
    items = [("Envelope", env, 0), ("Hull", hull, 1), ("Cockpit", cockpit, 5), ("Engine", engine, 2), ("Propeller", prop, 4)]
    for side, name in ((1, "Left wing"), (-1, "Right wing")):
        wing = M.batch_hull([ellipsoid((-6, side * 6, 11), (7, 2, 1.6), 32), ellipsoid((-10, side * 30, 14), (4, 2, 1.1), 32)])
        items.append((name, wing - hull, 3))
    for name, s, c in items:
        v, f = to_arrays(s)
        doc.parts.append(Part(name, v, f, c, group="Steampunk Airship"))
    return doc


SAMPLES = {"enchanted-mushroom-lantern": mushroom_lantern, "clockwork-hummingbird": hummingbird,
           "steampunk-airship": airship}


def write_all(folder) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, make in SAMPLES.items():
        doc = make()
        write_3mf(doc.parts, doc.palette, folder / (name + ".3mf"), doc.parts[0].group)
        out.append(folder / (name + ".3mf"))
    return out


if __name__ == "__main__":
    for p in write_all(sys.argv[1] if len(sys.argv) > 1 else "samples"):
        print(p)
