"""The slow operations behind the buttons. They run in a worker thread, take
data in and give data back, and never touch a widget."""
from __future__ import annotations

import io
import weakref
from dataclasses import dataclass, field, replace

import manifold3d as m3
import numpy as np

from ..geometry import picture
from ..geometry import solid as sol
from ..geometry.boundary import smooth_borders
from ..geometry.carve import carve
from ..geometry.connectors import add_pins
from ..geometry.implicit import Cancelled
from ..geometry.issues import Issue, find_issues
from ..geometry.partition import SplitSettings, Strategy, project_paint, split_part
from ..geometry.plane_cut import cut_plane
from ..geometry.surface import boundary_segments, face_areas, regions
from ..geometry.validate import SplitReport, check_part, check_split
from ..io.project import load_project
from ..io.read_3mf import has_negative_parts
from ..io.read_mesh import read_any
from ..model import Color, Document, Paint, Part


@dataclass
class Outcome:
    """New parts to preview. `reports` pairs a title with a SplitReport."""
    parts: list[Part]
    title: str
    reports: list[tuple[str, SplitReport]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)          # geometry.issues.Issue, shown in red


def import_files(paths, progress, cancelled) -> Document:
    doc, far = Document(), 0.0
    for i, p in enumerate(paths):
        def tell(f, m="", i=i):
            nonlocal far
            if cancelled():
                raise Cancelled()
            far = max(far, (i + f) / len(paths))        # a bar that runs backwards only confuses
            progress(far, m)
        tell(0, "Opening the file")
        reading = 0.65 if str(p).lower().endswith(".3mf") and has_negative_parts(p) else 0.92
        new = read_any(p, lambda f, m="": tell(reading * f, m))
        _cut_out(new, lambda f, m: tell(reading + (0.95 - reading) * f, m))
        for name, data in new.pictures:
            try:
                doc.pictures.append({"path": str(p), "inner": name, "rgba": picture.load(io.BytesIO(data)), "box": None, "view": None})
            except (OSError, ValueError, SyntaxError):
                doc.note("info", "The picture '%s' in this file could not be read." % name.rsplit("/", 1)[-1])
        analyse(new.parts, lambda f, m="": tell(0.95 + 0.05 * f, m))      # remembered, so that the window need not wait for it
        doc.extend(new)
    progress(1, "Import finished")
    return doc


def open_project(path, progress, cancelled):
    """Read a project, and find its color regions here rather than in the window."""
    loaded = load_project(path)

    def tell(f, m=""):
        if cancelled():
            raise Cancelled()
        progress(0.5 + 0.5 * f, m)
    analyse(loaded[0].parts, tell)
    return loaded


def _cut_out(doc: Document, progress=lambda f, m: None) -> None:
    """Apply the project's negative volumes, as a slicer does when it slices."""
    key = lambda p: (p.group, p.metadata.get("item"))       # two objects can share a name
    groups = {key(c) for c in doc.cutters}
    total, n = max(sum(len(p.faces) for p in doc.parts if key(p) in groups), 1), 0
    for group in groups:
        tools = [c for c in doc.cutters if key(c) == group]
        done: set[str] = set()
        for i, p in enumerate(doc.parts):
            if key(p) != group:
                continue
            progress(n / total, "Cutting the negative parts out of '%s'" % p.name)
            n += len(p.faces)
            try:
                try:
                    doc.parts[i], names = carve(p, tools)
                except sol.NotSolid:            # a few open edges must not keep a hole from being cut
                    v, f, _ = sol.repair(p.vertices, p.faces)
                    q = replace(p, vertices=v, faces=f)
                    if p.paint is not None:
                        q.paint = project_paint(v, f, p.paint, p.color, 0.2, outer_tolerance=0.02)
                    doc.parts[i], names = carve(q, tools)
                    doc.note("info", "'%s' had small defects. They were repaired so that its negative parts could be cut out." % p.name)
                done |= set(names)
            except ValueError as e:
                doc.note("warning", "The negative parts of this project could not be cut out of '%s': %s" % (p.name, e))
        if done:
            doc.note("info", "Cut out the project's negative parts: %s." % ", ".join(sorted(done)))
    doc.cutters = []


def _mended(p):
    """The part with tiny defects repaired, or None when a repair would change more than that."""
    v, f, log = sol.repair(p.vertices, p.faces)
    old, new = float(face_areas(p.vertices, p.faces).sum()), float(face_areas(v, f).sum())
    if abs(new - old) > 1e-3 * old:
        return None, log
    return replace(p, vertices=v, faces=f), log


def split(parts, rows, palette, settings: SplitSettings, colors, region_sel, progress, cancelled) -> Outcome:
    """Split the parts at `rows`. `colors` is a set or None; `region_sel` maps a row to region ids or is None."""
    out, reports, notes, issues = [], [], [], []
    todo = set(rows)
    n = 0

    def wanted(i, p):
        labs = set(p.used_colors())
        return i in todo and len(labs) > 1 and (region_sel is None or region_sel.get(i)) and \
            (colors is None or (labs & colors and labs - colors))
    todo = {i for i, p in enumerate(parts) if wanted(i, p)}
    for i, p in enumerate(parts):
        only_r = region_sel.get(i) if region_sel is not None else None
        if i not in todo:
            out.append(p)
            continue
        base = n / max(len(todo), 1)
        # The first quarter of the steps takes about half of the time, so the bar is stretched to run evenly.
        step = lambda f, m, b=base: progress(b + float(np.interp(0.85 * f, (0, 0.26, 0.49, 0.78, 0.85), (0, 0.45, 0.6, 0.83, 0.86))) / max(len(todo), 1), m)
        st = replace(settings, by_region=True) if only_r else settings
        cut = lambda q: split_part(q, palette, st, colors if not only_r else None, only_r, step, cancelled)
        try:
            try:
                r = cut(p)
            except sol.NotSolid:            # a few turned faces or pinholes need no visit to the Repair workspace
                q, log = _mended(p)
                if q is None:
                    raise
                r = cut(q)
                notes += ["%s: tiny defects were repaired before the split. %s" % (p.name, x) for x in log]
        except sol.NotSolid as e:           # say where, keep the part, and go on with the others
            found = find_issues(p)
            if len(todo) == 1 and not found:
                raise
            notes.append("%s was not split and stays as it is. %s" % (p.name, e))
            issues += found
            out.append(p)
            n += 1
            continue
        issues += r.issues
        progress(base + 0.87 / max(len(todo), 1), "Measuring the parts of %s" % p.name)
        rep = check_split(r.original, r.solids, r.parts, r.paint if p.paint is not None else None, resolution=r.resolution)
        if colors is not None or only_r:
            # Unselected colors stay on the body on purpose; the body keeps their paint.
            rep.warnings = [w for w in rep.warnings if "another color" not in w]
        else:
            issues += [Issue(p.name, "lost color area", "%.1f mm² of %s are too fine for the cut and took the color around them" % (
                area, palette[c].name), at, "The shape is complete. A finer quality or a wider painted area keeps the color.") for c, area, at in rep.lost[:40]]
            if len(rep.lost) > 40:
                notes.append("%s: %d more painted areas were too fine for the cut." % (p.name, len(rep.lost) - 40))
        reports.append((p.name, rep))
        notes += ["%s: %s" % (p.name, x) for x in r.notes]
        out += r.parts
        n += 1
    if not reports and not issues:
        raise ValueError("Nothing was split. Choose a painted part, and select some but not all of its colors.")
    names = {Strategy.THROUGH: "Through-body split", Strategy.INLAY: "Inlay split", Strategy.DIRECTED: "Directed split"}
    return Outcome(out, names[settings.strategy], reports, notes,
                   {"strategy": settings.strategy.value, "depth": settings.depth, "clearance": settings.clearance,
                    "resolution": settings.resolution, "direction": list(map(float, settings.direction)),
                    "by_region": settings.by_region, "smallest": settings.smallest, "colors": sorted(colors) if colors else None}, issues)


def split_area(parts, i, mask, palette, settings: SplitSettings, soften, progress, cancelled) -> Outcome:
    """Cut the faces in `mask` off part `i` as a part of their own. `soften` smooths the border by about so many mm."""
    p = parts[i]
    s = p.surface()
    if not mask.any() or mask.all():
        raise ValueError("The area covers the whole part. Choose a smaller angle." if mask.any() else "Click on the area to cut off first.")
    new = len(palette)
    paint = Paint(s.vertices, s.faces, np.where(mask, new, s.labels).astype(np.int32), s.parent)
    if soften > 0:
        progress(0.0, "Smoothing the border of the area")
        paint = smooth_borders(paint, soften, {new}).paint
    todo = list(parts)
    todo[i] = replace(p, paint=paint)
    names = [*palette, Color("area", (255, 140, 0))]
    o = split(todo, [i], names, replace(settings, by_region=False, body=None), {new}, None, progress, cancelled)
    color = int(np.bincount(s.labels[mask], s_area(s)[mask]).argmax())
    done = False
    for k, q in enumerate(o.parts):
        if q.color == new:
            # The new part has the colors that its surface had before.
            again = project_paint(q.vertices, q.faces, s, color, 0.2) if len(np.unique(s.labels[mask])) > 1 else None
            o.parts[k], done = replace(q, color=color, paint=again), True
    if not done:
        raise ValueError("This area could not be cut off. " + " ".join(o.notes[-1:]))
    o.title = "Area split"
    o.details.pop("colors", None)
    return o


def s_area(paint):
    return face_areas(paint.vertices, paint.faces)


def smooth(parts, rows, strength, colors, grow, progress, cancelled) -> Outcome:
    out, notes = list(parts), []
    for n, i in enumerate(rows):
        p = parts[i]
        if p.paint is None:
            continue
        progress(n / len(rows), "Smoothing the borders of %s" % p.name)
        r = smooth_borders(p.paint, strength, colors, grow)
        notes += ["%s: %s" % (p.name, x) for x in r.notes]
        notes.append("%s: borders moved by up to %.2f mm." % (p.name, r.max_shift))
        out[i] = replace(p, paint=r.paint)
    return Outcome(out, "Border smoothing", notes=notes, details={"strength": strength, "grow": {str(k): v for k, v in grow.items()}})


def stray_spots(parts, rows, palette, level, colors, progress, cancelled) -> Outcome:
    """Color Split AI Assist: propose the color around them for spots that look like leftovers of a conversion. The
    paint of the project only changes when the user keeps the proposal."""
    from ..geometry import details, stray      # not loaded unless somebody uses it
    out, notes, found, area, rows_, changed = list(parts), [], 0, 0.0, [], {}
    rgb = [c.rgb for c in palette]
    for n, i in enumerate(rows):
        p = parts[i]
        if cancelled():
            from ..geometry.implicit import Cancelled
            raise Cancelled()
        if p.paint is None or len(p.used_colors()) < 2:
            continue
        progress(n / len(rows), "Looking for stray spots on %s" % p.name)
        d, which = stray.find(p.paint, rgb, level, colors)
        if not len(which):
            continue
        out[i] = replace(p, paint=details.absorb(p.paint, d, which))
        found += len(which)
        area += float(d.area[which].sum())
        for name, k, a in d.count(which, palette):
            old = changed.get(name, (0, 0.0))
            changed[name] = (old[0] + k, old[1] + a)
    if not found:
        raise ValueError("The AI found no stray spots. The paint stays as it is.")
    notes.append("The AI calls %d spots stray, %.1f mm\u00b2 together. Please compare with Show original before you keep it." % (found, area))
    notes.append("They would take the color around them: %s." % details.words(sorted(((k, *v) for k, v in changed.items()), key=lambda x: -x[2])))
    return Outcome(out, "Stray spots", notes=notes, details={"level": level, "spots": found, "area": area})


def fix(parts, rows, mode, value, progress, cancelled) -> Outcome:
    """mode: "repair", "simplify" or "rebuild"."""
    out, notes = list(parts), []
    for n, i in enumerate(rows):
        p = parts[i]
        progress(n / len(rows), "%s %s" % ({"repair": "Repairing", "simplify": "Simplifying", "rebuild": "Rebuilding"}[mode], p.name))
        before = len(p.faces)
        if mode == "repair":
            v, f, log = sol.repair(p.vertices, p.faces, value)
            notes += ["%s: %s" % (p.name, x) for x in log] or ["%s: nothing needed repair." % p.name]
        elif mode == "simplify":
            v, f = sol.simplify(p.vertices, p.faces, value)
        else:
            def check():
                from ..geometry.implicit import Cancelled
                if cancelled():
                    raise Cancelled()
            v, f = sol.rebuild(p.vertices, p.faces, value, check)
        notes.append("%s: %d triangles became %d." % (p.name, before, len(f)))
        paint = p.paint
        if paint is not None and mode != "repair":
            paint = project_paint(v, f, paint, p.color, max(value, 0.2), outer_tolerance=2 * value + 0.01)
        q = replace(p, vertices=v, faces=f, paint=paint)
        q.report = check_part(v, f)
        out[i] = q
    return Outcome(out, {"repair": "Repair", "simplify": "Simplification", "rebuild": "Rebuild"}[mode], notes=notes,
                   details={"value": value})


def plane(parts, rows, normal, offset, keep, progress, cancelled) -> Outcome:
    out, reports = [], []
    for i, p in enumerate(parts):
        if i not in rows:
            out.append(p)
            continue
        progress(0.2, "Cutting %s" % p.name)
        new, original, solids = cut_plane(p, normal, offset, keep)
        if keep == "both":
            reports.append((p.name, check_split(original, solids, new)))
        else:
            for q in new:
                q.report = check_part(q.vertices, q.faces)
        out += new
    return Outcome(out, "Plane cut", reports, details={"normal": list(map(float, normal)), "offset": offset, "keep": keep})


def union(parts, rows, progress, cancelled) -> Outcome:
    chosen = [parts[i] for i in rows]
    solids = []
    for p in chosen:
        progress(0.1, "Checking %s" % p.name)
        solids.append(sol.make_solid(p.vertices, p.faces)[0])
    whole = m3.Manifold.batch_boolean(solids, m3.OpType.Add)
    v, f = sol.to_arrays(whole)
    q = Part(" + ".join(p.name for p in chosen)[:80], v, f, chosen[0].color, group=chosen[0].group)
    q.report = check_part(v, f)
    k = len(whole.decompose())
    notes = ["The parts became one solid in one color."]
    if k > 1:
        notes.append("Some parts do not touch, so the result still has %d separate pieces." % k)
    return Outcome([p for i, p in enumerate(parts) if i not in set(rows)] + [q], "Boolean union", notes=notes)


def pins(parts, male, female, st, progress, cancelled) -> Outcome:
    progress(0.1, "Looking for places that can hold a pin")
    r = add_pins(parts[male], parts[female], st)
    out = list(parts)
    out[male], out[female] = r.male, r.female
    for q in (r.male, r.female):
        q.report = check_part(q.vertices, q.faces)
    return Outcome(out, "Connectors", notes=["Added %d pins to %s, with sockets in %s." % (len(r.positions), r.male.name, r.female.name),
                                             *r.notes],
                   details={"count": len(r.positions), "diameter": st.diameter, "length": st.length, "clearance": st.clearance})


def inspect(parts, progress, cancelled) -> tuple[list, list]:
    """A report for each part, and all problem areas."""
    out, issues = [], []
    for i, p in enumerate(parts):
        progress(i / max(len(parts), 1), "Inspecting %s" % p.name)
        r = p.report or check_part(p.vertices, p.faces)
        out.append(r)
        if r.problems or r.warnings:
            issues += find_issues(p)
    return out, issues


@dataclass
class Analysis:
    region_ids: list            # per part: region id per surface face
    info: list                  # per part: region dicts
    borders: list               # per part: segments


def analyse(parts, progress=lambda f, m="": None, cancelled=lambda: False) -> Analysis:
    a = Analysis([], [], [])
    for i, p in enumerate(parts):
        progress(i / max(len(parts), 1), "Finding the color regions of %s" % p.name)
        if p.paint is None:
            n = len(p.faces)
            a.region_ids.append(np.zeros(n, np.int64))
            a.info.append([{"id": 0, "label": p.color, "area": 0.0, "faces": n}])
            a.borders.append(np.zeros((0, 2, 3)))
        else:
            ids, info, lines = _regions(p.paint)
            a.region_ids.append(ids)
            a.info.append(info)
            a.borders.append(lines)
    return a


_known: dict = {}           # id of the vertices -> what was found on that surface


def _regions(paint) -> tuple:
    """The regions and color borders of a surface, remembered as long as the surface exists. Arrays are never
    edited in place, so the same arrays mean the same surface. New numbers for the same colors change no region."""
    k, new = id(paint.vertices), paint.labels
    seen = _known.get(k)
    if seen and seen[0]() is paint.vertices and seen[1]() is paint.faces and len(new):
        old, ids, info, lines = seen[2:]
        if new is old:
            return ids, info, lines
        table = np.full(int(old.max()) + 1, -1, np.int64)
        table[old] = new
        used = table[np.unique(old)]
        if (table[old] == new).all() and len(np.unique(used)) == len(used):
            info = [{**r, "label": int(table[r["label"]])} for r in info]
            _known[k] = (*seen[:2], new, ids, info, lines)
            return ids, info, lines
    ids, info = regions(paint)
    lines = boundary_segments(paint)
    _known[k] = (weakref.ref(paint.vertices, lambda _: _known.pop(k, None)), weakref.ref(paint.faces), new, ids, info, lines)
    return ids, info, lines
