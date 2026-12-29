"""Tables from the results of run.py.  python benchmarks/summary.py NAME=file.json,file.json ...

Each NAME is one version of the engine, its files are the random versions of the cases."""
import json
import sys

import numpy as np

SIZES = (("2 parts", lambda x: x["parts"] == 2), ("3 to 6 parts", lambda x: 2 < x["parts"] <= 6), ("10 to 12 parts", lambda x: 6 < x["parts"] <= 12),
         ("20 parts", lambda x: x["parts"] == 20), ("40 parts", lambda x: x["parts"] == 40))


def main():
    runs = {}
    for a in sys.argv[1:]:
        name, files = a.split("=")
        runs[name] = [x for f in files.split(",") for x in json.load(open(f, encoding="utf-8"))]
    ok = {n: [x for x in r if "crashed" not in x] for n, r in runs.items()}
    names = list(runs)
    line = lambda *c: print("| " + " | ".join(str(x) for x in c) + " |")
    line("Measure", *names)
    line("---", *["---:"] * len(names))
    total = lambda r, k: sum(x[k] for x in r)
    worst = lambda r, k: max((x[k] for x in r), default=0)
    for what, f in (("Cases", lambda r: len(r)), ("Complete and right", lambda r: total(r, "complete")), ("Parts in the right place", lambda r: "%d of %d" % (total(r, "right"), total(r, "parts"))),
                    ("Wrong place, called certain", lambda r: total(r, "wrong_sure")), ("Wrong place, marked as a guess", lambda r: total(r, "wrong_guess")),
                    ("Left apart", lambda r: total(r, "apart")), ("Foreign parts joined as certain", lambda r: total(r, "decoys_sure")),
                    ("Ambiguous place called certain", lambda r: total(r, "open_called_sure")),
                    ("Of all places called certain, wrong", lambda r: "%.1f %%" % (100 * total(r, "wrong_sure") / max(total(r, "wrong_sure") + total(r, "right_sure"), 1))),
                    ("Distance of the right parts from their exact place, median of the cases", lambda r: "%.3f mm" % np.median([x["off_mm"] for x in r])),
                    ("Distance of the right parts from their exact place, worst", lambda r: "%.3f mm" % worst(r, "off_mm")), ("Turn of the right parts, worst", lambda r: "%.2f°" % worst(r, "turn_deg")),
                    ("Mean gap left, worst", lambda r: "%.3f mm" % worst(r, "gap_mm")), ("Depth of overlap, worst", lambda r: "%.3f mm" % worst(r, "depth_mm")),
                    ("Memory, highest", lambda r: "%.0f MB" % worst(r, "memory_mb"))):
        line(what, *[f(ok[n]) for n in names])
    print()
    line("Time", *[n + ": median, average, 95 %" for n in names])
    line("---", *["---:"] * len(names))
    for size, want in (*SIZES, ("all", lambda x: True)):
        cells = []
        for n in names:
            s = [x["seconds"] for x in ok[n] if want(x)]
            cells.append("%.1f, %.1f, %.1f s" % (np.median(s), np.mean(s), np.percentile(s, 95)) if s else "")
        line(size, *cells)
    for n in names:
        rows = [y for x in ok[n] for y in x["rows"] if "off" in y and np.isfinite(y["off"])]
        print("\n%s: how often a stated confidence was right\n" % n)
        line("Confidence", "Parts", "Right")
        line("---", "---:", "---:")
        for lo, hi in ((0.4, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, 0.97), (0.97, 1.01)):
            s = [y["state"].startswith("right") for y in rows if lo <= y["confidence"] < hi]
            if s:
                line("%.0f to %.0f %%" % (100 * lo, 100 * min(hi, 1)), len(s), "%.0f %%" % (100 * np.mean(s)))
        stages = {}
        for x in ok[n]:
            for k, v in x.get("stages", {}).items():
                stages[k] = stages.get(k, 0) + v
        if stages:
            print("\n%s: where the time goes\n" % n)
            line("Stage", "Share")
            line("---", "---:")
            for k, v in sorted(stages.items(), key=lambda q: -q[1]):
                if v > 0.005 * sum(stages.values()):
                    line(k, "%.0f %%" % (100 * v / sum(stages.values())))


if __name__ == "__main__":
    main()
