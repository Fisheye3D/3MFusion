"""Measure split results. Every figure here is computed, never assumed."""
from __future__ import annotations

from dataclasses import dataclass, field

import manifold3d as m3
import numpy as np

from ..model import Paint, Part
from .nearest import LineIndex, SurfaceIndex
from .solid import SELF_CHECK_LIMIT, Diagnosis, Shells, crossing_faces, diagnose, from_arrays, to_arrays
from .surface import boundary_segments, face_areas, regions


@dataclass
class PartReport:
    diagnosis: Diagnosis
    is_solid: bool
    pieces: int
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.is_solid and not self.problems


@dataclass
class SplitReport:
    parts: list[PartReport]
    original_volume: float = 0.0
    parts_volume: float = 0.0
    missing_volume: float = 0.0         # in the original, in no part
    extra_volume: float = 0.0           # in a part, not in the original
    overlap_volume: float = 0.0         # in two parts at once
    surface_deviation: float = 0.0      # mm, largest distance from the outside to the parts
    color_border_error: float = 0.0     # mm, 99th percentile distance of wrongly colored surface from its border
    color_border_max: float = 0.0       # mm, largest such distance found
    color_area_error: float = 0.0       # share of the painted area that ended up in another color
    unowned_area: float = 0.0           # mm2 of the painted outside that lies in no part
    clearance_volume: float = 0.0       # removed on purpose
    crossings: int = 0                  # triangle pairs in the parts that pass through each other
    crossings_before: int = 0           # the same in the original, before it was cut
    lost: list = field(default_factory=list)    # painted areas that took another color: (label, mm2, points)
    specks: list = field(default_factory=list)  # the same for areas up to SPECK, all of them looked at: (label, mm2, points)
    buried: list = field(default_factory=list)  # such areas that lie in a fold inside the solid, where no part can show them
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and all(p.ok for p in self.parts)


SPECK = 0.2         # mm2. Painted areas up to this size are too small for the samples and are looked at one by one


def check_part(v, f, full: bool = True) -> PartReport:
    d = diagnose(v, f, self_intersections=full)
    s = from_arrays(v, f)
    pieces = Shells(s).volume if s is not None else []
    r = PartReport(d, s is not None, len(pieces) if s is not None else d.components)
    if d.open_edges:
        r.problems.append("%d open edges" % d.open_edges)
    if d.nonmanifold_edges:
        # Two corners of a solid may touch along an edge. The solid is still closed.
        (r.warnings if s is not None else r.problems).append("%d edges are shared by more than two faces" % d.nonmanifold_edges)
    if d.flipped_edges:
        r.problems.append("%d edges with inconsistent direction" % d.flipped_edges)
    if s is None and not r.problems:
        r.problems.append("not a closed solid")
    if s is not None and s.volume() <= 0:
        r.problems.append("inside out or without volume")
    if d.self_intersections:
        r.warnings.append("%d triangle pairs cross each other" % d.self_intersections)
    if d.self_intersections is None:
        r.warnings.append("self-intersections were not checked (large mesh)")
    tiny = int((np.asarray(pieces) < 0.5).sum())
    if tiny:
        r.warnings.append("%d loose pieces are smaller than 0.5 mm³" % tiny)
    return r


def sample(v, f, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    a = face_areas(v, f)
    i = rng.choice(len(f), n, p=a / a.sum())
    r = rng.random((n, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    t = v[f[i]]
    return t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0]), i


def _normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def outside_moved(parts: SurfaceIndex, original: SurfaceIndex, points, normals) -> float:
    """How far the outside of the original lies from the parts at most.
    `points` lie on the original, each with the normal of its face.

    A mesh can fold into itself and carry sheets that lie inside its own solid.
    Cutting may dissolve those. They are not the outside, so only points with
    material on one side and air on the other count."""
    far = np.flatnonzero(parts.closest(points)[0] > 1e-3)
    buried = original.inside(points[far] + 2e-3 * normals[far]) & original.inside(points[far] - 2e-3 * normals[far])
    return parts.largest_distance(np.delete(points, far[buried], 0))


def check_split(original: m3.Manifold, solids: list[m3.Manifold], parts: list[Part], paint: Paint | None = None,
                expected_colors: np.ndarray | None = None, samples: int = 200_000,
                resolution: float = 0.35) -> SplitReport:
    """Compare the parts with the original.

    `solids` are the parts before clearance was opened. `expected_colors` gives
    the color each paint face should end up in; by default its own.
    """
    r = SplitReport([])
    for p in parts:
        p.report = check_part(p.vertices, p.faces)
        r.parts.append(p.report)
        if not p.report.ok:
            r.problems.append("%s: %s" % (p.name, ", ".join(p.report.problems)))
    vol = original.volume()
    r.original_volume = vol
    r.parts_volume = sum(s.volume() for s in solids)
    whole = m3.Manifold.batch_boolean(list(solids), m3.OpType.Add)
    r.missing_volume = max((original - whole).volume(), 0.0)
    r.extra_volume = max((whole - original).volume(), 0.0)
    r.overlap_volume = max(r.parts_volume - whole.volume(), 0.0)
    tol = max(1e-5 * vol, 1e-3)
    for name in ("missing", "extra", "overlap"):
        x = getattr(r, name + "_volume")
        if x > tol:
            r.problems.append("%s volume of %.4f mm³" % (name, x))
    finished = 0.0
    for p in parts:
        s = from_arrays(p.vertices, p.faces)
        finished += s.volume() if s is not None else 0.0
    r.clearance_volume = max(r.parts_volume - finished, 0.0)

    rng = np.random.default_rng(1)
    ov, of = to_arrays(original)
    r.crossings = sum(p.diagnosis.self_intersections or 0 for p in r.parts)
    if r.crossings and len(of) <= SELF_CHECK_LIMIT:
        r.crossings_before = len(crossing_faces(ov, of))
        r.warnings.append("%d triangle pairs cross each other in the parts. The model had %d before the split, so %s." % (
            r.crossings, r.crossings_before, "they came with the file" if r.crossings <= r.crossings_before else "%d are new" % (r.crossings - r.crossings_before)))
    pts, of_face = sample(ov, of, samples, rng)
    arrays = [to_arrays(s) for s in solids]
    off = np.cumsum([0] + [len(v) for v, _ in arrays])
    allv = np.concatenate([v for v, _ in arrays])
    allf = np.concatenate([f + o for (_, f), o in zip(arrays, off)])
    r.surface_deviation = outside_moved(SurfaceIndex(allv, allf), SurfaceIndex(ov, of), pts, _normals(ov, of[of_face]))
    if r.surface_deviation > 0.01:
        r.problems.append("the outside moved by up to %.3f mm" % r.surface_deviation)

    if paint is not None and len(solids) == len(parts):
        want = paint.labels if expected_colors is None else expected_colors
        q, qi = sample(paint.vertices, paint.faces, samples, rng)
        # Step just under the surface, so that only the part that owns it is there.
        n = _normals(paint.vertices, paint.faces)
        # The specks follow the samples, one point for each of their faces.
        ids, info = regions(Paint(paint.vertices, paint.faces, want, paint.parent))
        size = np.array([x["area"] for x in info])
        fine = np.flatnonzero(size[ids] <= SPECK)
        spot = np.concatenate([q, paint.vertices[paint.faces[fine]].mean(1)])
        inner = spot - n[np.concatenate([qi, fine])] * 2e-3
        got = np.full(len(spot), -1)
        for (v, f), p in zip(arrays, parts):
            hit = SurfaceIndex(v, f).inside(inner)
            if p.paint is None:
                got[hit] = p.color
            else:
                _, fid, _ = SurfaceIndex(p.paint.vertices, p.paint.faces).closest(spot[hit])
                got[hit] = p.paint.labels[fid]
        whole = SurfaceIndex(ov, of)
        if len(fine):
            weight = face_areas(paint.vertices, paint.faces)[fine]
            total = np.bincount(ids[fine], weight, len(info))
            kept = np.bincount(ids[fine], weight * (got[len(q):] == want[fine]), len(info))
            seen = whole.inside(inner[len(q):]) & ~whole.inside(2 * spot[len(q):] - inner[len(q):])
            shown = np.bincount(ids[fine], weight * seen, len(info))
            for k in np.flatnonzero((total > 0) & (kept < 0.5 * total)):
                (r.specks if shown[k] > 0.5 * total[k] else r.buried).append((info[k]["label"], info[k]["area"], spot[len(q):][ids[fine] == k]))
            r.specks.sort(key=lambda x: -x[1])
            r.buried.sort(key=lambda x: -x[1])
        got = got[:len(q)]
        inner = inner[:len(q)]
        known = got >= 0
        none = np.flatnonzero(~known)           # in no part. A sheet that lies inside the solid is not the outside
        none = none[whole.inside(inner[none]) & ~whole.inside(q[none] + n[qi[none]] * 2e-3)] if len(none) else none
        each = float(face_areas(paint.vertices, paint.faces).sum()) / len(q)
        r.unowned_area = len(none) * each
        if r.unowned_area > max(0.5, 1e-4 * each * len(q)):
            r.problems.append("%.2f mm² of the painted surface lies in no part" % r.unowned_area)
        wrong = known & (got != want[qi])
        r.color_area_error = float(wrong.sum() / max(known.sum(), 1))
        there = np.bincount(ids[qi[known]], minlength=len(info))
        gone = np.bincount(ids[qi[wrong]], minlength=len(info))
        for k in np.flatnonzero((there >= 4) & (gone > 0.75 * there)):
            if info[k]["area"] > SPECK:
                r.lost.append((info[k]["label"], info[k]["area"], q[wrong & (ids[qi] == k)]))
        r.lost.sort(key=lambda x: -x[1])
        seg = boundary_segments(Paint(paint.vertices, paint.faces, want, paint.parent))
        if wrong.any() and len(seg):
            e = LineIndex(seg).closest(q[wrong])[0]
            r.color_border_error = float(np.percentile(e, 99))
            r.color_border_max = float(e.max())
            if r.color_border_max > resolution:
                r.warnings.append("%.1f%% of the painted surface ended up in a part of another color, up to %.1f mm from "
                                  "its border" % (100 * r.color_area_error, r.color_border_max))
    return r
