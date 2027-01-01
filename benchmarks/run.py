"""Run the assembly engine on the cases with known answers.  python benchmarks/run.py OUT.json [all, or part of a name] [seed]

ENGINE=folder/src measures another version of the engine with the same cases and the same judge."""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("ENGINE") or str(Path(__file__).parents[1] / "src"), str(Path(__file__).parent)]
from models import all_cases, plug_cases  # noqa: E402
from threemfusion.geometry import assemble as asm  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from threemfusion.geometry.nearest import SurfaceIndex  # noqa: E402
from threemfusion.geometry.register import sample  # noqa: E402

SURE = (asm.SAVED, asm.CONNECTOR, asm.MATCHED, asm.KEPT)


def memory() -> float:
    """The most memory this program has used so far, in MB. Windows only, elsewhere 0."""
    if os.name != "nt":
        return 0.0
    x = (ctypes.c_size_t * 10)()
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()), x, ctypes.sizeof(x))
    return x[1] / 1e6                           # two 32-bit fields, then PeakWorkingSetSize


def depth(case, r) -> float:
    """How deep a part of the result reaches into another one, in mm."""
    worst, index = 0.0, {}
    for i, j, _, _ in r.contacts:
        for a, b in ((i, j), (j, i)):
            if b not in index:
                index[b] = SurfaceIndex(case.parts[b].vertices, case.parts[b].faces)
            m = np.linalg.inv(r.placements[b].matrix) @ r.placements[a].matrix
            p = sample(case.parts[a].vertices, case.parts[a].faces, 4000, 1)[0] @ m[:3, :3].T + m[:3, 3]
            p = p[index[b].inside(p)]
            if len(p):
                worst = max(worst, float(np.percentile(index[b].closest(p)[0], 99)))
    return worst


def judge(case, r) -> dict:
    """Compare every place with the right one. A part is also right where an equal part belongs, or turned onto itself."""
    q = r.placements
    n = len(case.parts)
    real = [i for i in range(n) if case.truth[i] is not None]
    points = {i: sample(case.parts[i].vertices, case.parts[i].faces, 3000, i)[0] for i in range(n)}
    at = lambda m, p: p @ m[:3, :3].T + m[:3, 3]
    home = {i: at(case.truth[i], points[i]) for i in real}
    surface = {i: SurfaceIndex(case.parts[i].vertices, case.parts[i].faces) for i in real}
    size = {i: float(np.prod(np.ptp(points[i], 0))) for i in real}

    def bulk(p):
        t = p.vertices[p.faces]
        x = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return np.linalg.norm(x, axis=1).sum() / 2, abs(np.einsum("ij,ij->i", t[:, 0], x).sum() / 6)
    mass = {i: bulk(case.parts[i]) for i in real}
    equal = {i: [j for j in real if all(abs(a / b - 1) < 0.03 for a, b in zip(mass[i], mass[j]))] for i in real}
    # Parts that touch in the right answer. With one missing in between, a model can be in two pieces that share nothing.
    tree = {i: cKDTree(home[i]) for i in real}
    near = {i: {j for j in real if j != i and (tree[j].query(home[i], distance_upper_bound=1.0)[0] < 1.0).sum() > 8} for i in real}
    piece, left = {}, set(real)
    while left:
        own, todo = set(), {min(left)}
        while todo:
            own |= todo
            todo = set().union(*(near[i] for i in todo)) - own
        left -= own
        piece.update({i: min(own) for i in own})

    def frame(group, anchor):
        """How the result lies in the right answer: first by one part, then by all parts that are about right."""
        base = case.truth[anchor] @ np.linalg.inv(q[anchor].matrix)
        for _ in range(3):
            pairs = [(at(q[i].matrix, points[i][::10]), home[i][::10]) for i in group]
            pairs = [(a, b) for a, b in pairs if np.linalg.norm(at(base, a) - b, axis=1).max() < 3]
            if not pairs:
                break
            a, b = (np.concatenate(x) for x in zip(*pairs))
            u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            base = np.eye(4)
            base[:3, :3] = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            base[:3, 3] = b.mean(0) - base[:3, :3] @ a.mean(0)
        return base
    best = None
    for anchor in sorted(real, key=lambda i: -size[i])[:6]:                 # the frame most parts agree with
        base = frame([i for i in real if q[i].group == q[anchor].group], anchor)
        others = {}
        rows = []
        for i in range(n):
            here = q[i].group == q[anchor].group
            sure = q[i].basis in SURE
            if case.truth[i] is None:
                rows.append(dict(part=i, state="decoy joined, called sure" if here and sure else "decoy joined, as a guess" if here else "decoy left out"))
                continue
            m = base @ q[i].matrix
            off = np.inf
            if not here and piece[i] != piece[anchor]:                      # nothing it touches is missing there
                k = piece[i], q[i].group
                if k not in others:
                    own = [j for j in real if (piece[j], q[j].group) == k]
                    others[k] = frame(own, max(own, key=lambda j: size[j]))
                m, here = others[k] @ q[i].matrix, not any(piece[j] == piece[i] and q[j].group != q[i].group and size[j] > size[i] for j in real)
            if here:
                for j in equal[i]:
                    p = at(np.linalg.inv(case.truth[j]) @ m, points[i])
                    off = min(off, float(np.percentile(surface[j].closest(p)[0], 98)))
            d = m @ np.linalg.inv(case.truth[i])
            c = home[i].mean(0)
            row = dict(part=i, off=off, shift=float(np.linalg.norm(d[:3, :3] @ c + d[:3, 3] - c)),
                       turn=float(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))), confidence=q[i].confidence)
            good = off < 0.6
            row["state"] = "apart" if not here else ("right" if good else "wrong") + (", sure" if sure else ", guess")
            rows.append(row)
        score = sum(x["state"].startswith("right") for x in rows)
        if best is None or score > best[0]:
            best = score, rows, anchor
    _, rows, anchor = best
    count = lambda *s: sum(x["state"] in s for x in rows)
    err = [x for x in rows if x["state"].startswith("right") and x["part"] != anchor and x["turn"] < 5 and x["shift"] < 2]
    # Where several places are equally right, one of them marked as a guess is the best answer there is.
    for x in rows:
        if x["part"] in case.open and x["state"] == "wrong, guess" and q[x["part"]].others:
            x["state"] = "right, guess"
    open_sure = [i for i in case.open if q[i].basis in SURE and q[i].group == q[anchor].group and i != anchor]
    # A place with several equal answers may be shown as a guess, never as certain.
    return dict(parts=len(real), right=count("right, sure", "right, guess"), right_sure=count("right, sure"), wrong_sure=count("wrong, sure"), wrong_guess=count("wrong, guess"),
                apart=count("apart"), decoys_sure=count("decoy joined, called sure"), open_called_sure=len(open_sure),
                shift_mm=max([x["shift"] for x in err], default=0.0), turn_deg=max([x["turn"] for x in err], default=0.0), off_mm=max([x["off"] for x in err], default=0.0),
                complete=count("right, sure", "right, guess") == len(real) and not count("decoy joined, called sure", "decoy joined, as a guess") and not open_sure, rows=rows)


def main():
    out, want, seed = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "", int(sys.argv[3]) if len(sys.argv) > 3 else 1
    want = "" if want == "all" else want
    done = []
    for make in (plug_cases if want.startswith("plug") else all_cases)(seed):
        name = make.__defaults__[-1] if make.__defaults__ and isinstance(make.__defaults__[-1], str) else ""
        if want and name and not any(w in name for w in want.split(",")) and "-" in name:
            continue
        c = make()
        if want and not any(w in c.name for w in want.split(",")):
            continue
        t, stages, now = time.time(), {}, ["start", time.time()]

        def progress(f, m=""):
            stages[now[0]] = stages.get(now[0], 0.0) + time.time() - now[1]
            now[:] = m.split("'")[0].split("(")[0].strip() or now[0], time.time()
        try:
            r = asm.assemble(c.parts, budget=300, progress=progress)
        except Exception as e:                  # noqa: BLE001  a crash is a result too
            print("%-20s CRASHED %r" % (c.name, e), flush=True)
            done.append(dict(name=c.name, kind=c.kind, crashed=repr(e), seconds=time.time() - t))
            continue
        x = dict(name=c.name, kind=c.kind, seconds=round(time.time() - t, 2), triangles=sum(len(p.faces) for p in c.parts), stages={k: round(v, 2) for k, v in stages.items()})
        x.update(memory_mb=round(memory()), gap_mm=max(p.gap for p in r.placements), depth_mm=depth(c, r), **judge(c, r))
        done.append(x)
        print("%-20s %s  %6.1f s  %2d of %2d right (%d sure)  wrong: %d sure, %d guess  apart %d  decoys %d  open sure %d  off %.3f mm %.3f deg" % (
            c.name, "ok  " if x["complete"] else "FAIL", x["seconds"], x["right"], x["parts"], x["right_sure"], x["wrong_sure"], x["wrong_guess"], x["apart"],
            x["decoys_sure"], x["open_called_sure"], x["off_mm"], x["turn_deg"]), flush=True)
        out.write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    ok = [x for x in done if "crashed" not in x]
    s = sorted(x["seconds"] for x in ok)
    print("complete %d of %d; parts right %d of %d; wrong but called sure %d; seconds: median %.1f, 95 %% %.1f, sum %.0f" % (
        sum(x["complete"] for x in ok), len(done), sum(x["right"] for x in ok), sum(x["parts"] for x in ok), sum(x["wrong_sure"] for x in ok),
        np.median(s), np.percentile(s, 95), sum(s)))


if __name__ == "__main__":
    main()
