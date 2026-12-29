"""`3MFusion --self-test report.txt [model]`: run the main workflow without a
window and write what happened. Used to check packaged builds, which have no
console. Returns 0 only when every check passed."""
from __future__ import annotations

import tempfile
import time
import traceback
from pathlib import Path


def _reassemble() -> tuple[str, bool]:
    """Two pegged halves, one of them turned and moved away, must find each other again."""
    import manifold3d as m3
    import numpy as np

    from .app import assembly_ops as ao
    from .geometry import assemble as asm
    from .geometry.solid import to_arrays
    from .model import Part

    peg = lambda r, h, x, y: m3.Manifold.cylinder(5, r, r, 48).translate((x, y, h))
    low = m3.Manifold.cube((40, 26, 8)) - peg(4, 3, 9, 8) - peg(2.5, 3, 31, 17)
    top = m3.Manifold.cube((40, 26, 7)).translate((0, 0, 8)) + peg(4, 3, 9, 8) + peg(2.5, 3, 31, 17)
    parts = [Part(n, *to_arrays(q.refine_to_length(1.5)), k) for k, (n, q) in enumerate((("Socket", low), ("Pegs", top)))]
    a, b = np.radians(70), np.radians(35)
    away = np.eye(4)
    away[:3, :3] = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    away[:3, 3] = 80, 15, -12
    loose = parts[1].moved(away)
    loose.transform = np.eye(4)                 # nothing may give the answer away
    x = asm.assemble([parts[0], loose])
    back = np.linalg.inv(x.placements[0].matrix) @ x.placements[1].matrix @ away
    off = float(np.linalg.norm(parts[1].vertices @ (back[:3, :3].T - np.eye(3)) + back[:3, 3], axis=1).max())
    there = [q.moved(y.matrix) for q, y in zip([parts[0], loose], x.placements)]
    c = ao.check(there, [0, 1], lambda f, m="": None, lambda: False)
    free = sum(q.free for q in c.plan.steps) if c.plan else 0
    ok = x.placements[1].basis == asm.MATCHED and off < 0.1 and not c.collisions and free == 1
    return "reassembly: %s, %.3f mm from its place, %d collisions, %d free way in" % (x.placements[1].basis, off, len(c.collisions), free), ok


def run(args: list[str]) -> int:
    report = Path(args[0]) if args else Path("3mfusion-self-test.txt")
    lines, ok = [], False
    try:
        from . import __version__
        from .geometry.partition import SplitSettings, split_part
        from .geometry.validate import check_part, check_split
        from .io.read_mesh import read_any
        from .io.write import write_3mf
        from .samples.build import mushroom_lantern
        lines.append("3MFusion %s" % __version__)
        t = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            if len(args) > 1:
                doc = read_any(args[1])
            else:
                s = mushroom_lantern()
                write_3mf(s.parts, s.palette, Path(tmp) / "in.3mf")
                doc = read_any(Path(tmp) / "in.3mf")
            p = next(q for q in doc.parts if q.paint is not None)
            r = split_part(p, doc.palette, SplitSettings(resolution=0.6))
            q = check_split(r.original, r.solids, r.parts, p.paint, resolution=r.resolution)
            write_3mf(r.parts, doc.palette, Path(tmp) / "out.3mf")
            back = read_any(Path(tmp) / "out.3mf")
            solid = all(check_part(b.vertices, b.faces, full=False).ok for b in back.parts)
        fitted, together = _reassemble()
        from .app import main_window            # noqa: F401  proves that the interface libraries load
        lines += ["parts %d, reopened %d, all closed solids %s" % (len(r.parts), len(back.parts), solid),
                  "volume %.3f -> %.3f mm3, missing %.2g, overlap %.2g" % (q.original_volume, q.parts_volume, q.missing_volume, q.overlap_volume),
                  "problems: %s" % (q.problems or "none"), fitted, "%.1f s" % (time.time() - t)]
        ok = q.ok and solid and together and len(back.parts) == len(r.parts)
    except Exception:
        lines.append(traceback.format_exc())
    lines.append("PASS" if ok else "FAIL")
    report.write_text("\n".join(lines) + "\n", "utf-8")
    return 0 if ok else 1
