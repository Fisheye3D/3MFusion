"""Alignment pins and matching sockets between two mating parts.

All pins of a pair point the same way, because the parts could not be pushed
together otherwise. A pin is only placed where both parts are thick enough to
hold it, which is measured, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import manifold3d as m3
import numpy as np

from ..model import Part
from .nearest import SurfaceIndex
from .partition import project_paint
from .solid import make_solid, to_arrays
from .validate import sample


@dataclass
class PinSettings:
    count: int = 2
    diameter: float = 4.0
    length: float = 6.0             # mm that the pin reaches into the other part
    clearance: float = 0.2          # mm, socket diameter minus pin diameter
    wall: float = 1.0               # mm of material to leave around a socket
    square: bool = False            # square pins also stop a single pin from turning


@dataclass
class PinResult:
    male: Part
    female: Part
    positions: np.ndarray
    axis: np.ndarray
    notes: list[str] = field(default_factory=list)


def _peg(p, axis, start, end, width, square, chamfer) -> m3.Manifold:
    """A pin along `axis`, from start to end mm measured from p, with a bevelled tip."""
    n, r = (4, width / np.sqrt(2)) if square else (48, width / 2 / np.cos(np.pi / 48))
    c = min(chamfer, (end - start) * 0.4, width * 0.2)
    body = m3.Manifold.cylinder(end - start - c, r, r, n)
    if c > 0:
        body = m3.Manifold.batch_hull([body, m3.Manifold.cylinder(end - start, r - c, r - c, n)])
    z = np.asarray(axis, float)
    x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return body.transform(np.column_stack([x, y, z, p + z * start]))


def add_pins(male: Part, female: Part, st: PinSettings, reach: float = 0.6) -> PinResult:
    """Add pins to `male` and sockets to `female`. `reach` is the largest gap
    between two faces that still count as mating."""
    a, _ = make_solid(male.vertices, male.faces)
    b, _ = make_solid(female.vertices, female.faces)
    (va, fa), (vb, fb) = to_arrays(a), to_arrays(b)
    ia, ib = SurfaceIndex(va, fa), SurfaceIndex(vb, fb)
    pts, fid = sample(va, fa, 60_000, np.random.default_rng(2))
    d, other, _ = ib.closest(pts)
    na = ia.normals[fid]
    touch = (d < reach) & (np.einsum("ij,ij->i", na, ib.normals[other]) < -0.8)
    if touch.sum() < 20:
        raise ValueError("%s and %s have no mating faces. Pins need two parts that touch." % (male.name, female.name))
    axis = na[touch].sum(0)
    if np.linalg.norm(axis) < 0.2 * touch.sum():
        raise ValueError("The mating face wraps around, so no single push direction exists. Pins would lock these parts apart.")
    axis /= np.linalg.norm(axis)
    pts = pts[touch & (na @ axis > 0.6)]
    # Material needed around the axis: the socket's corner radius plus the wall.
    r = (st.diameter + st.clearance) / 2 * (np.sqrt(2) if st.square else 1)
    need = r + st.wall
    pts = pts[:4000]
    ok = np.ones(len(pts), bool)
    whole = SurfaceIndex(*to_arrays(_joined(a, b, axis, reach)))
    x = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    x /= np.linalg.norm(x)
    ang = np.arange(16) * np.pi / 8
    ring = need * (np.cos(ang)[:, None] * x + np.sin(ang)[:, None] * np.cross(axis, x))
    for t in np.linspace(0.1, 1, 8):
        for index, sign in ((ib, 1), (ia, -1)):
            # The axis must run inside its own part and end a wall short of the far side.
            # Around it, any material of the pair will do, because the mating face can be curved.
            i = np.flatnonzero(ok)
            q = pts[i] + axis * sign * ((st.length + st.wall) * t + reach / 2)
            ok[i] = index.inside(q) & whole.inside((q[:, None] + ring).reshape(-1, 3)).reshape(-1, len(ring)).all(1)
    pts = pts[ok]
    if len(pts) == 0:
        raise ValueError("There is no spot where both parts are thick enough for a %.1f x %.1f mm pin. Try a smaller one."
                         % (st.diameter, st.length))
    flat = pts - np.outer(pts @ axis, axis)
    first = np.linalg.norm(flat - flat.mean(0), axis=1).argmax() if st.count > 1 else \
        np.linalg.norm(flat - flat.mean(0), axis=1).argmin()
    chosen = [int(first)]
    gap = np.linalg.norm(flat - flat[first], axis=1)
    while len(chosen) < st.count:               # spread out: always take the farthest free spot
        k = int(gap.argmax())
        if gap[k] < 2 * need:
            break
        chosen.append(k)
        gap = np.minimum(gap, np.linalg.norm(flat - flat[k], axis=1))
    pos = pts[chosen]
    notes = []
    if len(chosen) < st.count:
        notes.append("Only %d of %d pins fit at this size." % (len(chosen), st.count))
    # The gap between the parts, if any, is bridged by the pin.
    pins = [_peg(p, axis, -st.length, st.length, st.diameter, st.square, 0.6) for p in pos]
    holes = [_peg(p, axis, -reach, st.length + max(st.clearance, 0.2), st.diameter + st.clearance, st.square, 0) for p in pos]
    new_a = m3.Manifold.batch_boolean([a, *pins], m3.OpType.Add)
    new_b = m3.Manifold.batch_boolean([b, *holes], m3.OpType.Subtract)
    clash = (new_a ^ new_b).volume() - (a ^ b).volume()
    if clash > 1e-3:
        raise ValueError("The pins would collide with %s (%.2f mm³), so nothing was changed." % (female.name, clash))

    def part(src, s):
        v, f = to_arrays(s)
        paint = project_paint(v, f, src.paint, src.color, 0.2) if src.paint is not None else None
        return replace(src, vertices=v, faces=f, paint=paint, report=None)
    return PinResult(part(male, new_a), part(female, new_b), pos, axis, notes)


def _joined(a: m3.Manifold, b: m3.Manifold, axis, reach) -> m3.Manifold:
    """The pair with any clearance gap closed, whose surface is only the outside."""
    grown = m3.Manifold.batch_boolean([a, a.translate(axis * reach * 0.5), a.translate(axis * reach), b,
                                       b.translate(-axis * reach * 0.5)], m3.OpType.Add)
    return grown


def test_coupon(st: PinSettings, clearances=(0.1, 0.15, 0.2, 0.25, 0.3, 0.4)) -> list[Part]:
    """A strip of sockets with rising clearance and one loose pin, to find the
    fit that suits a printer. Notches count the sockets: 1 is the tightest."""
    pitch = st.diameter + max(clearances) + 5
    h = st.length + 2
    strip = m3.Manifold.cube((pitch * len(clearances), st.diameter + 8, h))
    y = (st.diameter + 8) / 2
    up = np.array([0, 0, 1.0])
    for i, c in enumerate(clearances):
        strip -= _peg(np.array([pitch * (i + .5), y, 2]), up, 0, st.length + 1, st.diameter + c, st.square, 0)
        for k in range(i + 1):
            strip -= m3.Manifold.cube((0.8, 1.2, h + 2)).translate((pitch * i + 1.2 + 1.6 * k, -0.2, -1))
    grip = m3.Manifold.cylinder(3, st.diameter, st.diameter, 48)
    pin = (grip + _peg(np.zeros(3), up, 1, 3 + st.length, st.diameter, st.square, 0.6)).translate((-st.diameter * 2, y, 0))
    return [Part(n, *to_arrays(s), 0, group="Fit test") for n, s in (("Fit test strip", strip), ("Fit test pin", pin))]


test_coupon.__test__ = False            # a feature, not a pytest test
