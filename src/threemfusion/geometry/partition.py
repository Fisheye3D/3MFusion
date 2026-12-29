"""Turn a painted surface into separate solid parts.

A painted surface says nothing about the inside of a model, so the inside has
to be divided by a rule. Three rules are offered:

  THROUGH    just under the surface every point belongs to the nearest color.
             Deeper down a smooth surface spans the painted border. The parts
             fill the whole model.
  INLAY      as THROUGH, but only down to a chosen depth. The body keeps the rest.
  DIRECTED   the painted area is pushed into the model along one direction.

Each rule is a scalar field. Its zero surface is extracted as a closed cutter,
and Manifold divides the original solid with it. Both sides of a cut come from
the same operation, so they share exactly the same mating surface, and the
outside of the model keeps its original triangles.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dfield
from enum import Enum
from typing import Callable

import manifold3d as m3
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import cg
import numpy as np

from ..model import Paint, Part
from .implicit import Cancelled, isosurface
from .issues import Issue
from .nearest import SurfaceIndex
from .solid import Shells, from_arrays, make_solid, to_arrays
from .surface import edge_table, face_areas, regions, split_edges


class Strategy(str, Enum):
    THROUGH = "through"
    INLAY = "inlay"
    DIRECTED = "directed"


QUALITY = {"draft": 0.6, "standard": 0.35, "fine": 0.2}
MIN_PIECE = 0.3                 # mm³, loose bits below this join their neighbour
DUST = 0.01                     # mm³, loose bits below this cannot be printed and are left out
MIN_AREA = 0.5                  # mm², smaller regions cannot become a part of their own
FINISH = 5e-4                   # mm
SKIN = 1.0                      # mm, below this depth the cut follows the painted border exactly
REACH = 3.0                     # mm, scale that makes the smooth inner field comparable to a distance
GRID_NODES = 1_200_000


@dataclass
class SplitSettings:
    strategy: Strategy = Strategy.THROUGH
    depth: float = 2.0                          # mm, INLAY and DIRECTED
    direction: tuple = (0.0, 0.0, 1.0)          # DIRECTED: which way the part is pulled out
    by_region: bool = False                     # one part per connected region, not per color
    resolution: float = 0.35                    # mm, sampling step of the cut surfaces
    clearance: float = 0.0                      # mm, total gap between mating faces
    body: int | None = None                     # color that keeps the rest; None = the largest


@dataclass
class SplitResult:
    parts: list[Part]
    original: m3.Manifold
    solids: list[m3.Manifold]
    resolution: float
    notes: list[str] = dfield(default_factory=list)
    issues: list = dfield(default_factory=list)         # areas that could not be split


Progress = Callable[[float, str], None]


def effective_resolution(size: np.ndarray, wanted: float) -> float:
    """Coarsen the step on very large models so that memory stays bounded."""
    return max(wanted, float(np.max(size)) / 900)


class _Blend:
    """A smooth field inside the solid: -1 on the surface that belongs to the
    part, +1 on the rest, and in between the steady state of heat flow.

    Plain distances copy every bump of the outside deep into the model, and they
    say nothing behind an inner corner, where all points are equally far from
    both colors. The zero surface of this field is smooth in both cases. It is
    solved on a coarse grid; close to the outside the distances take over.
    """

    def __init__(self, solid_index: SurfaceIndex, inner: SurfaceIndex, rest: SurfaceIndex, lo, hi, h, check):
        size = hi - lo
        self.g = g = max(h, float(np.prod(size) / GRID_NODES) ** (1 / 3))
        n = np.ceil(size / g).astype(int) + 3
        self.lo = (lo + hi) / 2 - (n - 1) / 2 * g
        p = self.lo + np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, 3) * g
        check()
        free = solid_index.inside(p)
        grid = free.reshape(n)
        for axis in range(3):                       # the outermost layer is never inside
            np.moveaxis(grid, axis, 0)[[0, -1]] = False
        # Graded near the border, so that the border may lie between grid points.
        u = np.clip((inner.closest(p, exact=False)[0] - rest.closest(p, exact=False)[0]) / g, -1, 1)
        check()
        ids = np.full(len(p), -1)
        ids[free] = np.arange(free.sum())
        at = np.flatnonzero(free)
        if len(at):
            rhs = np.zeros(len(at))
            ii, jj = [], []
            for k in (n[1] * n[2], n[2], 1):
                for o in (at - k, at + k):
                    f = free[o]
                    ii.append(np.flatnonzero(f))
                    jj.append(ids[o[f]])
                    rhs[~f] += u[o[~f]]
            ii, jj = np.concatenate(ii), np.concatenate(jj)
            m = sparse.csr_matrix((np.full(len(ii), -1.0), (ii, jj)), shape=(len(at),) * 2) + sparse.identity(len(at)) * 6
            u[at] = cg(m, rhs, x0=u[at], rtol=1e-4, maxiter=600, callback=lambda _: check())[0]
        self.u = u.reshape(n)

    def __call__(self, p):
        return map_coordinates(self.u, ((p - self.lo) / self.g).T, order=1, mode="nearest")


def _cutter(solid_index: SurfaceIndex, inner: SurfaceIndex, rest: SurfaceIndex, st: SplitSettings, lo, hi, h, check):
    margin = 1.5 * h
    blend = _Blend(solid_index, inner, rest, lo, hi, h, check)

    def through(p):
        d_in = inner.closest(p, exact=False)[0]
        # Close the cutter just outside the solid.
        shell = d_in - margin
        far = np.flatnonzero(d_in > margin * 0.5)
        if len(far):
            ds = solid_index.closest(p[far], exact=False)[0]
            shell[far] = np.where(solid_index.inside(p[far]), -ds, ds) - margin
        out = shell
        if st.strategy is Strategy.INLAY:
            out = np.maximum(out, d_in - st.depth)
        # The other colors only matter where the point is not already outside.
        # Skipped points get a lower bound of the field, which is all that the
        # search needs there.
        need = np.flatnonzero(out < 2 * h)
        a, b = d_in[need], rest.closest(p[need], exact=False)[0]
        t = np.minimum(np.minimum(a, b) / SKIN, 1)
        out[need] = np.maximum(out[need], (1 - t) * (a - b) + t * REACH * blend(p[need]))
        return out
    return isosurface(through, lo, hi, h, 2.05, check=check)


def _directed_cutter(paint: Paint, mine: np.ndarray, st: SplitSettings, h, check):
    d = np.asarray(st.direction, float)
    d = d / np.linalg.norm(d)
    margin = 1.5 * h
    index = SurfaceIndex(paint.vertices, paint.faces)
    pts = paint.vertices[np.unique(paint.faces[mine])]
    ends = np.concatenate([pts + d * margin, pts - d * (st.depth + margin)])
    lo, hi = ends.min(0) - h, ends.max(0) + h
    facing = mine & (index.normals @ d > 1e-6)      # only surfaces that can be pulled out this way
    patch = SurfaceIndex(paint.vertices, paint.faces[mine])

    def field(p):
        t, fid = index.cast(p - d * margin, d)
        return np.where((fid >= 0) & facing[fid] & (t < st.depth + margin), -1.0, 1.0)

    def near(c, half):
        return patch.closest(c)[0] <= st.depth + margin + half
    return isosurface(field, lo, hi, h, None, near, bisect=8, continuous=False, check=check)


def _tidy(a: m3.Manifold, b: m3.Manifold, h: float):
    """Hand slivers and unprintably small loose bits to the other side, so that
    no volume is lost."""
    def sort(s):
        q = Shells(s)
        thin = 2 * q.volume / np.maximum(q.area, 1e-12)
        bad = (q.volume > 0) & ((q.volume < MIN_PIECE) | (thin < 0.02 * h))         # a hollow has a negative volume and stays
        return q, bad
    if a.is_empty() or b.is_empty():
        return a, b
    (qa, ba), (qb, bb) = sort(a), sort(b)
    if not ba.any() and not bb.any():
        return a, b
    # A sliver with nothing on the other side to join must stay where it is.
    if bb.all():
        return a + b, m3.Manifold()
    if ba.all():
        return m3.Manifold(), a + b
    return qa.take(~ba) + qb.take(bb), qb.take(~bb) + qa.take(ba)


def _without_dust(s: m3.Manifold) -> tuple[m3.Manifold, int]:
    if s.is_empty():
        return s, 0
    q = Shells(s)
    keep = np.abs(q.volume) >= DUST
    if not keep.any() or keep.all():
        return s, 0
    return q.take(keep), int((~keep).sum())


def project_paint(v, f, paint: Paint, inside_color: int, min_edge: float, outer_tolerance: float = 1e-3) -> Paint | None:
    """Carry paint over to another mesh of the same surface, dividing triangles
    along the color borders down to `min_edge` mm. Faces that were not on the
    painted surface get `inside_color`. Returns None for a single color."""
    index = SurfaceIndex(paint.vertices, paint.faces)
    parent = np.arange(len(f))

    def look(points):
        d, fid, _ = index.closest(points)
        return np.where(d <= outer_tolerance, paint.labels[fid], inside_color)
    label = look(v[f].mean(1))
    todo = np.ones(len(f), bool)
    for _ in range(14):
        i = np.flatnonzero(todo)
        if len(i) == 0:
            break
        tri = v[f[i]]
        c = tri.mean(1, keepdims=True)
        probe = np.concatenate([tri * 0.98 + c * 0.02, (tri + np.roll(tri, -1, 1)) / 2 * 0.98 + c * 0.02], 1)
        long = np.linalg.norm(tri - np.roll(tri, -1, 1), axis=2)
        differs = (look(probe.reshape(-1, 3)).reshape(-1, 6) != label[i, None]).any(1)
        need = differs & (long.max(1) > min_edge)
        if not need.any():
            break
        edges, sides = edge_table(f)
        mark = np.zeros(len(edges), bool)
        s = sides[i[need]]
        mark[s[long[need] > 0.6 * long[need].max(1, keepdims=True)]] = True
        v, f2, src = split_edges(v, f, edges, sides, mark)
        changed = mark[sides].any(1)[src]
        f, parent = f2, parent[src]
        label = label[src]
        label[changed] = look(v[f[changed]].mean(1))
        todo = changed
    if (label == label[0]).all():
        return None
    return Paint(v, f, label.astype(np.int32), parent)


def split_part(part: Part, palette, settings: SplitSettings, colors: set[int] | None = None,
               region_ids: set[int] | None = None, progress: Progress = lambda f, m: None,
               cancelled: Callable[[], bool] = lambda: False) -> SplitResult:
    """Split one part. `colors` or `region_ids` limit which areas are taken off;
    with neither, every color is separated. The input part is not changed."""
    def check():
        if cancelled():
            raise Cancelled()

    progress(0.0, "Checking the solid")
    solid, notes = make_solid(part.vertices, part.faces)
    solid, dust = _without_dust(solid)
    if dust:
        notes.append("Left out %s without any real volume that the model contained." % ("a loose flake" if dust == 1 else "%d loose flakes" % dust))
    paint = part.surface()
    rid, info = regions(paint)
    color_area = np.bincount(paint.labels, face_areas(paint.vertices, paint.faces), minlength=len(palette))

    # Give every face the key of the piece it belongs to. Key -1 stays with the body.
    chosen = np.ones(len(paint.faces), bool)
    if region_ids is not None:
        chosen = np.isin(rid, list(region_ids))
    elif colors is not None:
        chosen = np.isin(paint.labels, list(colors))
    key = rid.astype(np.int64) if settings.by_region else paint.labels.astype(np.int64)
    key = np.where(chosen, key, -1)
    area = face_areas(paint.vertices, paint.faces)
    if settings.by_region:
        small = [i for i, a in enumerate(np.bincount(rid, area)) if 0 < a < MIN_AREA]
        few = np.isin(key, small)
        if few.any() and not few.all():
            notes.append("%d painted specks under %.1f mm² are too small to print. They stay with their neighbour."
                         % (len(np.unique(key[few])), MIN_AREA))
            key[few] = -1 if (key == -1).any() else int(np.bincount(rid, area).argmax())
    keys, inv = np.unique(key, return_inverse=True)
    size = np.bincount(inv, area)
    order = [int(k) for k in keys[np.argsort(size)]]
    if len(order) < 2:
        raise ValueError("There is nothing to separate: this selection covers the whole part, or none of it.")
    if -1 in order:
        body = -1
    elif settings.body is not None and settings.body in order and not settings.by_region:
        body = settings.body
    else:
        body = order[-1]
    order.remove(body)

    h = effective_resolution(np.ptp(part.vertices, axis=0), settings.resolution)
    if h > settings.resolution:
        notes.append("The model is large, so cut surfaces use a %.2f mm step." % h)
    lo, hi = part.vertices.min(0) - 2 * h, part.vertices.max(0) + 2 * h
    solid_index = SurfaceIndex(*to_arrays(solid))
    left, left_faces = solid, np.ones(len(key), bool)
    pieces: list[tuple[int, m3.Manifold]] = []
    names = {r["id"]: r for r in info}

    def label_of(k):
        return int(names[k]["label"]) if settings.by_region else k

    trouble: list[Issue] = []

    def skip(k, mine, text):
        text %= palette[label_of(k)].name
        notes.append(text)
        trouble.append(Issue(part.name, "not split", text.rstrip("."), paint.vertices[paint.faces[mine]].mean(1),
                             "Its shape is complete, but it is printed in the color of that neighbour. A finer quality or another method may work."))

    for n, k in enumerate(order):
        check()
        progress(0.05 + 0.8 * n / len(order), "Cutting %s (%d of %d)" % (palette[label_of(k)].name, n + 1, len(order)))
        mine = key == k
        if settings.strategy is Strategy.DIRECTED:
            cv, cf = _directed_cutter(paint, mine, settings, h, check)
        else:
            cv, cf = _cutter(solid_index, SurfaceIndex(paint.vertices, paint.faces[mine]),
                             SurfaceIndex(paint.vertices, paint.faces[left_faces & ~mine]), settings, lo, hi, h, check)
        cutter = from_arrays(cv, cf)
        if cutter is None and len(cf):
            skip(k, mine, "%s: the cut surface for this area did not close. It stays with its neighbour.")
            continue
        if cutter is None:
            skip(k, mine, "%s: no solid could be formed for this area. It stays with its neighbour.")
            continue
        # Rebuilt from its arrays so that the looser precision of the simplified
        # cutter does not spread to the outside of the model.
        cutter = from_arrays(*to_arrays(cutter.simplify(0.04 * h))) or cutter
        got, rest = (_without_dust(x)[0] for x in _tidy(*left.split(cutter), h))
        left_faces &= ~mine
        if got.is_empty():
            skip(k, mine, "%s: this area is too small to cut at this quality. It stays with its neighbour.")
            continue
        if rest.is_empty():
            notes.append("%s took all that was left of the model." % palette[label_of(k)].name)
        left = rest
        pieces.append((k, got))
        if left.is_empty():
            break
    if not left.is_empty():
        pieces.append((body, left))
    exact = [s for _, s in pieces]
    if settings.clearance > 0:
        progress(0.87, "Opening the fit clearance")
        pieces = _with_clearance(pieces, settings.clearance, h, notes, check)
    progress(0.92, "Building the parts")
    parts = []
    count: dict[str, int] = {}
    for k, s in pieces:
        check()
        # Collapse edges shorter than the precision of an STL file. This moves
        # nothing by more than FINISH, and check_split measures the result.
        fine = _without_dust(s.simplify(FINISH))[0]
        v, f = to_arrays(fine if not fine.is_empty() else s)
        if k == -1:
            color = part.color if (paint.labels[~chosen] == part.color).any() else \
                int(np.bincount(paint.labels[~chosen], area[~chosen]).argmax())
            keep = Paint(paint.vertices, paint.faces, np.where(chosen, color, paint.labels).astype(np.int32), paint.parent)
            newpaint = project_paint(v, f, keep, color, h) if len(np.unique(paint.labels[~chosen])) > 1 else None
            name = part.name + " - body"
        else:
            color, newpaint = label_of(k), None
            name = "%s - %s" % (part.name, palette[color].name)
        count[name] = count.get(name, 0) + 1
        if count[name] > 1:
            name = "%s %d" % (name, count[name])
        parts.append(Part(name, v, f, color, newpaint, part.group or part.name, part.source,
                          transform=part.transform.copy(),
                          metadata={**part.metadata, "split_from": part.name, "strategy": settings.strategy.value,
                                    "clearance": settings.clearance}))
    progress(1.0, "Split finished")
    return SplitResult(parts, solid, exact, h, notes, trouble)


def _with_clearance(pieces, gap, h, notes, check):
    """Trim both sides of every mating face by half the gap."""
    r = gap / 2
    h = min(h, max(0.45 * gap, 0.12))                    # a coarser step would leave the gap too narrow at the rims
    arrays = [to_arrays(s) for _, s in pieces]
    index = [SurfaceIndex(v, f) for v, f in arrays]
    boxes = [(v.min(0), v.max(0)) for v, _ in arrays]
    out = []
    for i, (k, s) in enumerate(pieces):
        check()
        v, f = arrays[i]
        near = [j for j in range(len(pieces)) if j != i and (boxes[j][0] <= boxes[i][1] + h).all()
                and (boxes[j][1] >= boxes[i][0] - h).all()]
        # Mating faces lie on another part and face it.
        c = v[f].mean(1)
        touch = np.zeros(len(f), bool)
        for j in near:
            d, fid, _ = index[j].closest(c)
            touch |= (d < 1e-3) & (np.einsum("ij,ij->i", index[j].normals[fid], index[i].normals) < -0.9)
        if not touch.any():
            out.append((k, s))
            continue
        mate = SurfaceIndex(v, f[touch])

        def field(p):
            """Negative in the slab that is removed: from r inside the mating
            face to a little way beyond it."""
            d, fid, vec = mate.closest(p)
            beyond = np.einsum("ij,ij->i", vec, mate.normals[fid]) < 0
            q = np.flatnonzero(d < 3 * h)
            if len(q):              # near the face the solids themselves decide the side
                mine = index[i].inside(p[q])
                theirs = np.zeros(len(q), bool)
                for j in near:
                    theirs |= index[j].inside(p[q])
                beyond[q] = np.where(mine != theirs, theirs, beyond[q])
            return np.maximum(-r - np.where(beyond, d, -d), d - 2 * h - r)
        cv, cf = isosurface(field, v.min(0) - 3 * h - r, v.max(0) + 3 * h + r, h, None,
                            lambda c, half: mate.closest(c)[0] <= 2 * h + r + half, check=check)
        slab = from_arrays(cv, cf)
        if slab is None:
            raise RuntimeError("The clearance surface did not close.")
        slab = from_arrays(*to_arrays(slab.simplify(min(0.04 * h, 0.1 * r))))
        q = Shells(s - slab)
        kept = (q.volume > h ** 3) | (q.volume < 0)
        if not (q.volume[kept] > 0).any():
            notes.append("One part is thinner than the clearance, so it was left at full size.")
            out.append((k, s))
            continue
        out.append((k, q.take(kept)))
    return out
