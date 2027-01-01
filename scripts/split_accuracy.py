"""Compare the paint of a model with the parts the splitter makes of it.

    python scripts/split_accuracy.py MODEL.3mf OUT.json [draft|standard|fine]

ENGINE=folder/src measures another version of the program. Every painted triangle
is looked at: a large one in many places, a small one in its middle. A place counts
as right when the part just under it has the color that is painted there.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("ENGINE") or str(Path(__file__).resolve().parents[1] / "src"))

import manifold3d as m3  # noqa: E402

from threemfusion.app import operations as ops  # noqa: E402
from threemfusion.geometry import partition  # noqa: E402
from threemfusion.geometry.nearest import LineIndex, SurfaceIndex  # noqa: E402
from threemfusion.geometry.solid import NotSolid, Shells, crossing_faces, diagnose, from_arrays, to_arrays  # noqa: E402
from threemfusion.geometry.validate import _normals, outside_moved  # noqa: E402
from threemfusion.geometry.surface import boundary_segments, face_areas, regions  # noqa: E402

UNDER = 2e-3        # mm
LIMIT = int(os.environ.get("CROSS", "100000"))


def places(v, f, step=0.01, most=150):
    a = face_areas(v, f)
    k = np.clip(np.ceil(a / step), 1, most).astype(int)
    i = np.repeat(np.arange(len(f)), k)
    r = np.random.default_rng(3).random((len(i), 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    r[k[i] == 1] = 1 / 3
    t = v[f[i]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0]), n, i, (a / k)[i]


def measure(part, result, palette):
    paint = part.surface()
    q, n, face, w = places(paint.vertices, paint.faces)
    got = np.full(len(q), -1)
    arrays = [to_arrays(s) for s in result.solids]
    for (v, f), p in zip(arrays, result.parts):
        hit = SurfaceIndex(v, f).inside(q - n * UNDER)
        got[hit] = p.color
    want = paint.labels[face]
    wrong = (got != want) & (got >= 0)
    total = w.sum()
    out = {"painted_mm2": round(float(total), 1), "accuracy": float(w[got == want].sum() / total),
           "wrong_share": float(w[wrong].sum() / total), "in_no_part_share": float(w[got < 0].sum() / total), "colors": {}}
    # A mesh can fold into itself. Paint in such a fold lies on no outside of the
    # solid, so nothing can be right there. These figures leave the folds out.
    whole = SurfaceIndex(*to_arrays(result.original))
    real = whole.inside(q - n * UNDER) & ~whole.inside(q + n * UNDER)
    out["outside"] = {"share": float(w[real].sum() / total), "wrong_share": float(w[wrong & real].sum() / w[real].sum()),
                      "in_no_part_mm2": float(w[real & (got < 0)].sum())}
    for c in np.unique(want):
        both, a, b = w[(got == c) & (want == c)].sum(), w[want == c].sum(), w[got == c].sum()
        out["colors"][palette[c].name] = {"painted_mm2": round(float(a), 2), "in_parts_mm2": round(float(b), 2),
                                          "precision": round(float(both / max(b, 1e-9)), 5), "recall": round(float(both / a), 5),
                                          "iou": round(float(both / max(a + b - both, 1e-9)), 5)}
    rid, info = regions(paint)
    area = np.array([r["area"] for r in info])
    kept = np.bincount(rid[face], w * (got == want), minlength=len(info)) / np.maximum(np.bincount(rid[face], w, minlength=len(info)), 1e-30)
    out["regions"] = {name: {"count": int(m.sum()), "kept": int((kept[m] > 0.5).sum()), "kept_area_share": round(float((kept * area)[m].sum() / max(area[m].sum(), 1e-9)), 4)}
                      for name, m in (("under 0.5 mm2", area < 0.5), ("0.5 to 5 mm2", (area >= 0.5) & (area < 5)), ("over 5 mm2", area >= 5))}
    seg = boundary_segments(paint)
    e = LineIndex(seg).closest(q[wrong])[0] if wrong.any() else np.zeros(1)
    out["wrong_mm_from_border"] = {"median": round(float(np.median(e)), 4), "p99": round(float(np.percentile(e, 99)), 4), "max": round(float(e.max()), 4)}
    strokes = np.isin(rid[face], np.flatnonzero(kept < 0.5))
    out["wrong_in_lost_regions_share"] = float(w[wrong & strokes].sum() / total)
    out["wrong_beside_borders_share"] = float(w[wrong & ~strokes].sum() / total)
    return out


def solids(result):
    vol, parts = result.original.volume(), sum(s.volume() for s in result.solids)
    whole = m3.Manifold.batch_boolean(list(result.solids), m3.OpType.Add)
    r = {"volume": vol, "parts_minus_original": parts - vol, "missing": (result.original - whole).volume(),
         "extra": (whole - result.original).volume(), "overlap": parts - whole.volume()}
    rng = np.random.default_rng(1)
    ov, of = to_arrays(result.original)
    a = face_areas(ov, of)
    at = of[rng.choice(len(of), 200_000, p=a / a.sum())]
    pts = ov[at].mean(1)
    av = [to_arrays(s) for s in result.solids]
    off = np.cumsum([0] + [len(v) for v, _ in av])
    r["outside_moved_mm"] = SurfaceIndex(np.concatenate([v for v, _ in av]), np.concatenate([f + o for (_, f), o in zip(av, off)]))
    r["outside_moved_mm"] = outside_moved(r["outside_moved_mm"], SurfaceIndex(ov, of), pts, _normals(ov, at))
    r["parts"] = []
    for p in result.parts:
        d = diagnose(p.vertices, p.faces, self_intersections=False)
        s = from_arrays(p.vertices, p.faces)
        q = Shells(s).volume if s is not None else np.zeros(0)
        r["parts"].append({"name": p.name, "triangles": len(p.faces), "solid": s is not None, "open_edges": d.open_edges,
                           "shared_edges": d.nonmanifold_edges, "flipped": d.flipped_edges, "crossings": len(crossing_faces(p.vertices, p.faces)) if len(p.faces) < 1000 * LIMIT else None,
                           "pieces": int((q > 0).sum()), "hollows": int((q < 0).sum()), "least_piece_mm3": float(q[q > 0].min()) if (q > 0).any() else None,
                           "volume": round(float(d.volume), 2)})
    return r


def peak_memory() -> int:
    """The most memory this program has used so far, in bytes."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "peak", "now", "a", "b", "c", "d", "e", "f")]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.peak


def main():
    path, out, quality = sys.argv[1], Path(sys.argv[2]), (sys.argv[3:] or ["standard"])[0]
    quiet = (lambda f, m="": None, lambda: False)
    t = time.time()
    doc = ops.import_files([path], *quiet)
    r = {"engine": str(Path(partition.__file__).parents[2]), "model": Path(path).name, "quality": quality, "load_s": round(time.time() - t, 1), "splits": []}
    for p in doc.parts:
        if len(p.used_colors()) < 2:
            continue
        stage, last, at = {}, "", time.time()

        def tell(f, m=""):
            nonlocal last, at
            m = m.split(" (")[0].split(" ")[0]
            if m != last:
                now = time.time()
                if last:
                    stage[last] = round(stage.get(last, 0) + now - at, 2)
                last, at = m, now
        t = time.time()
        st = partition.SplitSettings(resolution=partition.QUALITY[quality])
        try:
            s = partition.split_part(p, doc.palette, st, progress=tell)
        except NotSolid:                        # as the program does it
            p = ops._mended(p)[0]
            s = partition.split_part(p, doc.palette, st, progress=tell)
        x = {"part": p.name, "triangles": len(p.surface().faces), "split_s": round(time.time() - t, 1), "stages": stage, "step": s.resolution, "notes": s.notes}
        x["split_peak_gb"] = round(peak_memory() / 2 ** 30, 2)
        x.update(measure(p, s, doc.palette))
        x["solids"] = solids(s)
        r["splits"].append(x)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    for x in r["splits"]:
        b = x["solids"]
        print("%s  %s  split %.1f s (load %.1f)  wrong %.3f%% (lost regions %.3f, beside borders %.3f)  in no part %.3f%%  worst %.2f mm from a border" % (
            r["model"], quality, x["split_s"], r["load_s"], 100 * x["wrong_share"], 100 * x["wrong_in_lost_regions_share"],
            100 * x["wrong_beside_borders_share"], 100 * x["in_no_part_share"], x["wrong_mm_from_border"]["max"]))
        print("  on the real outside (%.3f%% of the paint): wrong %.3f%%, in no part %.4f mm2" % (
            100 * x["outside"]["share"], 100 * x["outside"]["wrong_share"], x["outside"]["in_no_part_mm2"]))
        print("  small regions kept: %s" % {k: "%d of %d" % (v["kept"], v["count"]) for k, v in x["regions"].items()})
        print("  missing %.5f extra %.5f overlap %.5f mm3, outside moved %.5f mm, peak %.1f GB" % (b["missing"], b["extra"], b["overlap"], b["outside_moved_mm"], x["split_peak_gb"]))
        for p in b["parts"]:
            print("  ", p)
        print("  ", x["stages"], *x["notes"], sep="\n   ")


if __name__ == "__main__":
    main()
