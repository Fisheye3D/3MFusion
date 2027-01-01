"""Run one real model file through the program's own operations, export it, read
the export back, and write down what was measured. Usage:

    python scripts/test_model.py assemble MODEL.3mf OUTPUT_FOLDER [seconds]
    python scripts/test_model.py split    MODEL.3mf OUTPUT_FOLDER [draft|standard|fine]

Writes result.json, report.md, the exported 3MF and pictures. Models and results
stay on this computer: test-results/ is not part of the repository.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from threemfusion.geometry.solid import diagnose
from threemfusion.app import assembly_ops as ao  # noqa: E402
from threemfusion.app import operations as ops  # noqa: E402
from threemfusion.geometry import assemble as asm  # noqa: E402
from threemfusion.geometry.insertion import name_direction  # noqa: E402
from threemfusion.geometry.issues import find_issues  # noqa: E402
from threemfusion.geometry.partition import QUALITY, SplitSettings, Strategy  # noqa: E402
from threemfusion.io.project import save_project  # noqa: E402
from threemfusion.io.write import write_3mf  # noqa: E402
from threemfusion.model import Document  # noqa: E402

FRONT = ((0.35, -1, 0.25), (-0.35, 1, 0.25))
FLAT = ((0, -0.25, 1), (0, -0.25, -1))              # wall art lies on its back


def draw(parts, palette, path, marks=None, views=None, ghost=(), size=800, tint=None):
    if views is None:
        b = np.array([p.bounds() for p in parts if len(p.faces)])
        size3 = b[:, 1].max(0) - b[:, 0].min(0)
        views = FLAT if size3[2] < 0.35 * size3[:2].min() else FRONT
    pl = pv.Plotter(off_screen=True, shape=(1, len(views)), window_size=(size * len(views), size), border=False)
    table = np.array([c.rgb for c in palette] or [(200, 200, 200)], np.uint8)
    for k, v in enumerate(views):
        pl.subplot(0, k)
        pl.background_color = "#4a5568"
        for i, p in enumerate(parts):
            if len(p.faces) == 0:
                continue
            s = p.surface()
            m = pv.PolyData.from_regular_faces(s.vertices.astype(np.float32), s.faces)
            if tint is not None:
                pl.add_mesh(m, color=tint[i], opacity=0.15 if i in ghost else 1.0)
            else:
                m.cell_data["c"] = table[s.labels]
                pl.add_mesh(m, scalars="c", rgb=True, opacity=0.15 if i in ghost else 1.0)
        if marks is not None and len(marks):
            pl.add_mesh(pv.PolyData(marks[:: max(len(marks) // 20000, 1)].astype(np.float32)), color="#ff3b30", point_size=6, lighting=False)
        pl.camera_position = [v, (0, 0, 0), (0, 0, 1)]
        pl.reset_camera()
        pl.camera.zoom(1.25)
    pl.screenshot(str(path))
    pl.close()


def volume(p) -> float:
    t = (p.vertices - p.vertices.mean(0))[p.faces]     # from its own middle: a mesh with holes has no volume that holds everywhere
    return float(np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6)


def surface(p) -> float:
    t = p.vertices[p.faces]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def compare(parts, palette, path) -> dict:
    """Read an export back and compare it with what was written."""
    d = ops.import_files([str(path)], lambda f, m="": None, lambda: False)
    r = {"parts_written": len(parts), "parts_read": len(d.parts), "names_equal": [p.name for p in parts] == [p.name for p in d.parts]}
    if len(parts) == len(d.parts):
        r["largest_position_error_mm"] = max(float(np.abs(a.bounds() - b.bounds()).max()) for a, b in zip(parts, d.parts))
        r["largest_volume_error"] = max(abs(volume(a) - volume(b)) / max(abs(volume(a)), 1e-9) for a, b in zip(parts, d.parts))
        r["triangles_equal"] = all(len(a.faces) == len(b.faces) for a, b in zip(parts, d.parts))
        r["colors_equal"] = all(sorted(palette[c].rgb for c in a.used_colors()) == sorted(d.palette[c].rgb for c in b.used_colors())
                                for a, b in zip(parts, d.parts))
        r["largest_surface_error"] = max(abs(surface(a) - surface(b)) / max(surface(a), 1e-9) for a, b in zip(parts, d.parts))
    r["ok"] = bool(r["names_equal"] and r.get("colors_equal") and r.get("largest_position_error_mm", 1) < 0.01 and
                   r.get("largest_volume_error", 1) < 1e-4 and r.get("largest_surface_error", 1) < 1e-4)
    return r


class Clock:
    def __init__(self):
        self.t, self.last, self.times = time.time(), "", {}

    def __call__(self, f, m=""):
        if m and m != self.last:
            print("%6.0f s %3.0f%% %s" % (time.time() - self.t, 100 * f, m), flush=True)
            self.last = m

    def mark(self, name, t0):
        self.times[name] = round(time.time() - t0, 1)


def scattered(parts):
    """The parts side by side, for the picture of what came in."""
    out, x, y, row = [], 0.0, 0.0, 0.0
    width = 3 * max(np.ptp(p.bounds(), axis=0)[0] for p in parts) + 40
    for p in sorted(parts, key=lambda p: -np.ptp(p.bounds(), axis=0)[2]):
        b = p.bounds()
        s = b[1] - b[0]
        if x + s[0] > width:
            x, y, row = 0.0, y + row + 5, 0.0
        m = np.eye(4)
        m[:3, 3] = [x - b[0][0], y - b[0][1], -b[0][2]]
        out.append(p.moved(m))
        x += s[0] + 5
        row = max(row, s[1])
    return out


def assemble(path: Path, out: Path, budget: float) -> dict:
    say, quiet = Clock(), lambda: False
    t = time.time()
    doc = ops.import_files([str(path)], say, quiet)
    say.mark("import", t)
    parts, pal = doc.parts, doc.palette
    draw(scattered(parts), pal, out / "1-original-components.png", views=((0.2, -1, 1.6),))
    start = {"volume": [volume(p) for p in parts], "faces": [len(p.faces) for p in parts]}
    t = time.time()
    o = _auto(parts, budget, say, quiet)
    say.mark("assemble", t)
    save_project(out / "assembled.3mfusion", Document(o.parts, pal), None, [], {})
    choice = choose(o, pal, doc.pictures, out, say, quiet)
    done = o.parts
    note = [p.metadata["placement"] for p in done]
    sure = (asm.SAVED, asm.CONNECTOR, asm.MATCHED, asm.KEPT)
    groups: dict = {}
    for i, q in enumerate(note):
        groups.setdefault(q["group"], []).append(i)
    main = max(groups.values(), key=lambda g: sum(abs(start["volume"][i]) for i in g))
    color = {asm.SAVED: "#4c9be8", asm.CONNECTOR: "#9d7be8", asm.MATCHED: "#35c46a", asm.KEPT: "#d8dee9", asm.UNCERTAIN: "#ffb020", asm.UNPLACED: "#ff3b30"}
    draw([done[i] for i in main], pal, out / "3-proposed-assembly.png")
    draw([done[i] for i in main], pal, out / "2-detected-relationships.png", tint=[color[note[i]["status"]] for i in main])
    t = time.time()
    checks = [ao.check(done, g, say, quiet) for g in sorted(groups.values(), key=lambda g: g is not main) if len(g) > 1 or len(groups) == 1]
    plans = [p for c in checks for p in c.plans]
    contacts = [q for c in checks for q in c.contacts.values()]
    collisions = [x for c in checks for x in c.collisions]
    say.mark("check", t)
    draw(done, pal, out / "4-completed-assembly.png")
    several = sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)
    for k, g in enumerate(several[:4] if len(groups) > 1 else [], 1):       # small in the picture of everything
        draw([done[i] for i in g], pal, out / ("4-completed-assembly-group-%d.png" % k))
    problem = [i for i, q in enumerate(note) if q["status"] in (asm.UNCERTAIN, asm.UNPLACED)]
    marks = [x[3] for x in collisions]
    if problem or marks:
        draw(done, pal, out / "5-problem-components.png", np.concatenate(marks) if marks else None,
             ghost=[i for i in range(len(done)) if i not in problem] if problem else range(len(done)))
    f = out / "assembled.3mf"
    write_3mf(done, pal, f, assembled=True)
    t = time.time()
    back = compare(done, pal, f)
    say.mark("read back", t)
    steps = [s for p in plans for s in p.steps]
    count = lambda s: sum(q["status"] == s for q in note)
    r = {"kind": "assemble", "file": path.name, "parts": len(parts), "triangles": sum(start["faces"]), "colors": len(doc.used_colors()),
         "placed": sum(q["status"] in sure for q in note), "uncertain": count(asm.UNCERTAIN), "unplaced": count(asm.UNPLACED),
         "by": {s: count(s) for s in color}, "assemblies": sorted((len(g) for g in groups.values()), reverse=True),
         "mating_pairs": sum(q.area > 1 for q in contacts), "mating_area": round(sum(q.area for q in contacts), 1),
         "collisions": [[done[i].name, done[j].name, round(v, 2)] for i, j, v, _ in collisions],
         "ways_free": sum(s.free for s in steps), "ways_press": sum(not s.free and bool(s.press) for s in steps),
         "ways_blocked": [[" + ".join(done[i].name for i in s.rows), {done[j].name: round(a, 1) for j, a in s.blockers.items()}, s.tried]
                          for s in steps if not s.free and not s.press],
         "order": [x for p in plans for x in [done[p.base].name + " (start)"] + ["%s: %s%s" % (
                   " + ".join(done[i].name for i in s.rows), name_direction(s.direction),
                   "" if s.free else " (push, %.2f mm)" % s.press if s.press else " (blocked)") for s in p.steps]],
         "geometry_unchanged": all(len(p.faces) == n for p, n in zip(done, start["faces"])) and
         max(abs(volume(p) - v) / max(abs(v), 1e-9) for p, v in zip(done, start["volume"])) < 1e-6,
         "export": back, "choice": choice, "seconds": say.times, "notes": o.notes, "import_messages": [d.level + ": " + d.message for d in doc.diagnostics],
         "table": [[p.name, asm.WORDS[q["status"]], q["confidence"], q["reason"], q["area"], q["overlap"], q["neighbors"]] for p, q in zip(done, note)]}
    md = ["# Assembly test: %s" % path.name, "",
          "%d parts, %s triangles, %d colors." % (r["parts"], "{:,}".format(r["triangles"]), r["colors"]), "",
          "- Placed with certainty: %d. Best guess, flagged in the app: %d. No place found: %d." % (r["placed"], r["uncertain"], r["unplaced"]),
          "- Separate assemblies: %s" % ", ".join("%d parts" % n for n in r["assemblies"]),
          "- Mating surfaces: %d pairs, %.0f mm²" % (r["mating_pairs"], r["mating_area"]),
          "- Collisions: %d" % len(r["collisions"]), *["  - %s and %s share %.2f mm³" % tuple(x) for x in r["collisions"]],
          "- Ways in: %d free, %d need a push or a snap, %d blocked" % (r["ways_free"], r["ways_press"], len(r["ways_blocked"])),
          *["  - %s is held by %s (%d directions tried)" % (a, ", ".join("%s (%.0f mm²)" % x for x in b.items()), n) for a, b, n in r["ways_blocked"]],
          "- Geometry of every part unchanged: %s" % ("yes" if r["geometry_unchanged"] else "NO"),
          "- Export read back with the same parts, places and colors: %s (%s)" % ("yes" if back["ok"] else "NO", json.dumps(back)),
          "- Time: %s" % ", ".join("%s %.0f s" % x for x in say.times.items()), "", "## Parts", "",
          "| Part | Basis | Confidence | Doubt | Mating mm² | Overlap mm³ | Touches |", "| --- | --- | --- | --- | --- | --- | --- |",
          *["| %s | %s | %.2f | %s | %.0f | %.2f | %s |" % (*t[:6], ", ".join(t[6])) for t in r["table"]], "", "## Building order", "",
          *["%d. %s" % (k, s) for k, s in enumerate(r["order"], 1)], "", "## Messages", "", *["- " + n for n in [*r["import_messages"], *r["notes"]]], ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return r


def choose(o, pal, items, out, say, quiet) -> dict:
    """What the pictures in the file say about the parts with several places. Changes nothing in `o`."""
    rows = [i for i, p in enumerate(o.parts) if len((p.metadata.get("placement") or {}).get("others") or []) and p.metadata["placement"]["status"] == "uncertain"]
    r = {"open": len(rows), "names": [o.parts[i].name for i in rows]}
    if not rows:
        return r
    if items:
        t = time.time()
        r["pictures"] = ao.choose_by_pictures(o.parts, rows, pal, [{**q, "box": q.get("box")} for q in items], say, quiet).notes
        say.mark("pictures", t)
    return r


def _auto(parts, budget, say, quiet):
    return ao.auto_assemble(parts, list(range(len(parts))), True, True, budget, say, quiet)


def split(path: Path, out: Path, quality: str) -> dict:
    say, quiet = Clock(), lambda: False
    t = time.time()
    doc = ops.import_files([str(path)], say, quiet)
    say.mark("import", t)
    parts, pal = doc.parts, doc.palette
    draw(parts, pal, out / "1-original.png")
    t = time.time()
    o = ops.split(parts, list(range(len(parts))), pal, SplitSettings(Strategy.THROUGH, resolution=QUALITY[quality]), None, None, say, quiet)
    say.mark("split and check", t)
    draw(o.parts, pal, out / "2-split-together.png")
    b = np.array([p.bounds() for p in o.parts])
    centre = (b[:, 0].min(0) + b[:, 1].max(0)) / 2
    apart = []
    for p in o.parts:
        m = np.eye(4)
        m[:3, 3] = 0.6 * (p.bounds().mean(0) - centre)
        apart.append(p.moved(m))
    draw(apart, pal, out / "3-split-apart.png")
    before = [i for p in parts for i in find_issues(p)]
    if o.issues or before:
        draw(parts, pal, out / "4-problem-areas.png", np.concatenate([i.points for i in [*o.issues, *before]]), ghost=range(len(parts)))
    f = out / "split.3mf"
    write_3mf(o.parts, pal, f, assembled=True)
    back = compare(o.parts, pal, f)
    say.mark("total", say.t)
    reps = [{"part": n, "ok": r.ok, "problems": r.problems, "warnings": r.warnings, "volume_before": r.original_volume, "volume_after": r.parts_volume,
             "missing": r.missing_volume, "overlap": r.overlap_volume, "extra": r.extra_volume, "outside_moved_mm": r.surface_deviation,
             "border_moved_mm": r.color_border_max} for n, r in o.reports]
    r = {"kind": "split", "file": path.name, "parts_in": len(parts), "triangles": sum(len(p.faces) for p in parts), "colors": len(doc.used_colors()),
         "parts_out": len(o.parts), "closed": sum(diagnose(p.vertices, p.faces).open_edges == 0 for p in o.parts), "reports": reps, "quality": quality,
         "ok": bool(reps) and all(x["ok"] for x in reps) and back["ok"] and not any(i.kind == "not split" for i in o.issues), "issues": [i.line() for i in o.issues],
         "issues_in_original": [i.line() for i in before], "export": back,
         "seconds": say.times, "notes": o.notes, "import_messages": [d.level + ": " + d.message for d in doc.diagnostics],
         "table": [[p.name, len(p.faces), round(volume(p), 2)] for p in o.parts]}
    md = ["# Split test: %s" % path.name, "", "%d parts in, %s triangles, %d colors. Through-body split, %s quality: %d parts out. Result: %s." % (
        r["parts_in"], "{:,}".format(r["triangles"]), r["colors"], quality, r["parts_out"], "pass" if r["ok"] else "NOT passed"), ""]
    for x in reps:
        md += ["- %s: volume %.2f mm³ before, %.2f after; missing %.2g, doubled %.2g, extra %.2g mm³; outside moved %.4f mm; colour border within %.2f mm"
               % (x["part"], x["volume_before"], x["volume_after"], x["missing"], x["overlap"], x["extra"], x["outside_moved_mm"], x["border_moved_mm"]),
               *["  - Problem: " + y for y in x["problems"]], *["  - Warning: " + y for y in x["warnings"]]]
    md += ["- Export read back with the same parts, places and colors: %s" % ("yes" if back["ok"] else "NO: " + json.dumps(back)),
           "- Time: %s" % ", ".join("%s %.0f s" % y for y in say.times.items()), "", "| Part | Triangles | Volume mm³ |", "| --- | --- | --- |",
           *["| %s | %d | %.2f |" % tuple(y) for y in r["table"]], "", "## Areas that could not be processed", "",
           *(["- " + y for y in r["issues"]] or ["None."]), "", "## Defects in the original file", "", *(["- " + y for y in r["issues_in_original"]] or ["None found."]),
           "", "## Messages", "", *["- " + n for n in [*r["import_messages"], *r["notes"]]], ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return r


if __name__ == "__main__":
    kind, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dst.mkdir(parents=True, exist_ok=True)
    if kind == "assemble":
        result = assemble(src, dst, float(sys.argv[4]) if len(sys.argv) > 4 else 1800)
    else:
        result = split(src, dst, sys.argv[4] if len(sys.argv) > 4 else "standard")
    (dst / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Finished", src.name, {k: v for k, v in result.items() if isinstance(v, (int, bool))})
