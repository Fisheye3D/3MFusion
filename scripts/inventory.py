"""What a folder of 3MF files holds: plates, objects, names, paint, stored places and versions. Reads only.

inventory.py OUT.json FILE.3mf..."""
import json, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from threemfusion.io.read_mesh import read_any  # noqa: E402


def about(path):
    t = time.time()
    d = read_any(path)
    parts, rows = d.parts, []
    for p in parts:
        m = p.metadata
        paint = getattr(p, "paint", None)
        colors = len(np.unique(paint.labels)) if paint is not None and hasattr(paint, "labels") else 1
        rows.append({"name": p.name, "group": p.group or "", "plate": m.get("plate_name") or str(m.get("plate", "")), "triangles": len(p.faces), "colors": colors, "color": int(p.color),
                     "size": np.round(np.ptp(p.vertices, 0), 1).tolist(), "has": sorted(k for k in m if k in ("assembled", "cut", "connectors", "dowel", "holes"))})
    return {"file": path.name, "seconds": round(time.time() - t, 1), "parts": len(parts), "plates": dict(Counter(r["plate"] for r in rows)), "painted": sum(r["colors"] > 1 for r in rows),
            "with place": sum("assembled" in r["has"] for r in rows), "cut": sum("cut" in r["has"] for r in rows), "pictures": len(getattr(d, "pictures", []) or []),
            "messages": [str(x) for x in getattr(d, "messages", [])][:6], "rows": rows}


def main():
    out, old = Path(sys.argv[1]), {}
    if out.exists():
        old = json.loads(out.read_text("utf-8"))
    for f in map(Path, sys.argv[2:]):
        if f.name in old and "error" not in old[f.name]:
            continue
        try:
            r = about(f)
        except Exception as e:
            r = {"file": f.name, "error": "%s: %s" % (type(e).__name__, str(e)[:200])}
        old[f.name] = r
        out.write_text(json.dumps(old, indent=1, ensure_ascii=False), "utf-8")
        print(f.name[:48].ljust(49), r.get("error") or "%3d parts %2d plates %2d painted %3d placed %2d cut %5.1f s  %d triangles" % (
            r["parts"], len(r["plates"]), r["painted"], r["with place"], r["cut"], r["seconds"], sum(x["triangles"] for x in r["rows"])), flush=True)


if __name__ == "__main__":
    main()
