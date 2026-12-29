"""Time import, split and check for the samples and a large sphere. Prints a Markdown table."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from fixtures import PALETTE, painted_sphere  # noqa: E402
from threemfusion.geometry.partition import SplitSettings, split_part  # noqa: E402
from threemfusion.geometry.validate import check_split  # noqa: E402
from threemfusion.io.read_mesh import read_any  # noqa: E402

print("| Model | Triangles | Parts | Import | Split | Check | Missing or doubled volume | Outside moved | Border moved (99% / most) | Result |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")


def go(name, part, palette, load):
    t = time.time(); r = split_part(part, palette, SplitSettings()); a = time.time() - t
    t = time.time(); q = check_split(r.original, r.solids, r.parts, part.paint, resolution=r.resolution); b = time.time() - t
    print("| %s | %s | %d | %.1f s | %.1f s | %.1f s | %.1e mm³ | %.4f mm | %.2f / %.2f mm | %s |" % (
        name, format(len(part.faces), ","), len(r.parts), load, a, b, max(q.missing_volume, q.extra_volume, q.overlap_volume),
        q.surface_deviation, q.color_border_error, q.color_border_max, "pass" if q.ok else "; ".join(q.problems)), flush=True)


for f in sorted((ROOT / "samples").glob("*.3mf")):
    t = time.time(); d = read_any(f); load = time.time() - t
    for p in (p for p in d.parts if p.paint is not None and len(set(p.paint.labels.tolist())) > 1):
        go(f.stem.replace("-", " ").title(), p, d.palette, load)
go("Large painted sphere", painted_sphere(7), PALETTE, 0)
