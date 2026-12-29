"""Compare ways to find how two parts go together, on part pairs whose right answer is known.
python benchmarks/methods.py OUT.json

Every method gets the same two parts, turned and moved at random, and returns poses, best first. The surfaces of
two halves face each other, so methods that compare normals or features get the second part with its normals turned
round; its cut face then looks like the cut face of the first."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).parents[1] / "src"), str(Path(__file__).parent)]
from models import all_cases  # noqa: E402
from threemfusion.geometry import contact  # noqa: E402
from threemfusion.geometry.register import Piece, Shape, sample  # noqa: E402

from threemfusion.geometry.nearest import o3d  # noqa: E402

REG = o3d.pipelines.registration
NAMES = ("2-flat-gap", "2-wavy-exact", "2-wavy-gap", "2-wavy-rough", "2-torn-exact", "2-torn-gap", "2-torn-rough", "5-wavy-exact", "5-wavy-gap",
         "10-wavy-exact", "10-wavy-gap", "10-flat-gap", "inlays-exact", "inlays-gap", "dovetail", "keyed-shaft", "lid", "mirrored-ears")


def cloud(p, step, flip):
    x, n, _ = sample(p.vertices, p.faces, 60000, 1)
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x))
    c.normals = o3d.utility.Vector3dVector(-n if flip else n)
    return c.voxel_down_sample(step)


def features(c, step):
    return REG.compute_fpfh_feature(c, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * step, max_nn=100))


def polish(a, b, m, step):
    return REG.registration_icp(b, a, step, m, REG.TransformationEstimationPointToPlane()).transformation


def fpfh_ransac(a, b, step):
    x, y = cloud(a, step, False), cloud(b, step, True)
    r = REG.registration_ransac_based_on_feature_matching(
        y, x, features(y, step), features(x, step), True, 1.5 * step, REG.TransformationEstimationPointToPoint(False), 3,
        [REG.CorrespondenceCheckerBasedOnEdgeLength(0.9), REG.CorrespondenceCheckerBasedOnDistance(1.5 * step), REG.CorrespondenceCheckerBasedOnNormal(0.5)],
        REG.RANSACConvergenceCriteria(400000, 0.999))
    return [polish(x, y, r.transformation, step)]


def fpfh_fgr(a, b, step):
    x, y = cloud(a, step, False), cloud(b, step, True)
    r = REG.registration_fgr_based_on_feature_matching(y, x, features(y, step), features(x, step), REG.FastGlobalRegistrationOption(maximum_correspondence_distance=step))
    return [polish(x, y, r.transformation, step)]


def many_icp(a, b, step, flip=True):
    """Whole surfaces from 60 starting turns, centre on centre."""
    x, y = cloud(a, 1.5 * step, False), cloud(b, 1.5 * step, flip)
    rng, out = np.random.default_rng(0), []
    ca, cb = np.asarray(x.points).mean(0), np.asarray(y.points).mean(0)
    from models import turned
    for _ in range(60):
        m = np.eye(4)
        m[:3, :3] = turned(rng)
        m[:3, 3] = ca - m[:3, :3] @ cb
        for d in (12 * step, 3 * step):
            r = REG.registration_icp(y, x, d, m, REG.TransformationEstimationPointToPlane())
            m = r.transformation
        out.append((r.fitness, m))
    return [m for _, m in sorted(out, key=lambda q: -q[0])[:10]]


def many_icp_plain(a, b, step):
    return many_icp(a, b, step, False)


def triangles(a, b, step):
    from threemfusion.geometry import exact
    return [m for m, *_ in exact.common(a.vertices, a.faces, b.vertices, b.faces)][:10]


def outlines(a, b, step):
    from threemfusion.geometry import seams
    return [m for m, _ in seams.common(a.vertices, a.faces, b.vertices, b.faces)]


def surface_search(a, b, step):
    x, y = (Shape([Piece(p.vertices, p.faces)]) for p in (a, b))
    return list(contact.places(x, y, keep=40)[1])


METHODS = dict(fpfh_ransac=fpfh_ransac, fpfh_fgr=fpfh_fgr, icp_60_starts=many_icp, icp_60_plain_normals=many_icp_plain, same_triangles=triangles, outlines=outlines, surface_search=surface_search)


def pairs():
    for make in all_cases(1):
        c = make()
        if c.name not in NAMES:
            continue
        x = [sample(p.vertices, p.faces, 20000, 2)[0] @ t[:3, :3].T + t[:3, 3] for p, t in zip(c.parts, c.truth)]
        trees = [cKDTree(p) for p in x]
        for i in range(len(x)):
            for j in range(len(x)):
                if len(x) > 2 and len(c.parts[i].vertices) < len(c.parts[j].vertices) or len(x) == 2 and i > j or i == j:
                    continue
                share = (trees[i].query(x[j], distance_upper_bound=0.8)[0] < 0.8).mean()
                if share > 0.12:                # one side of a joint this large should be enough to place it
                    yield c, i, j, share


def main():
    rows = []
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(METHODS)
    for k in [k for k in METHODS if k not in only]:
        del METHODS[k]
    for c, i, j, share in pairs():
        a, b = c.parts[i], c.parts[j]
        want = np.linalg.inv(c.truth[i]) @ c.truth[j]
        p = sample(b.vertices, b.faces, 2000, 3)[0]
        there = cKDTree(sample(b.vertices, b.faces, 30000, 4)[0] @ want[:3, :3].T + want[:3, 3])
        step = max(np.ptp(b.vertices, 0).max() / 40, 0.5)
        for name, f in METHODS.items():
            t = time.time()
            try:
                got = f(a, b, step)
            except Exception as e:              # noqa: BLE001
                got = []
                print(name, repr(e)[:90])
            t = time.time() - t
            off = [float(np.percentile(there.query(p @ m[:3, :3].T + m[:3, 3])[0], 95)) for m in got]
            limit = 1.5
            rows.append(dict(case=c.name, i=i, j=j, share=float(share), method=name, seconds=t, first=bool(off and off[0] < limit), any=bool(off and min(off) < limit)))
        print(c.name, i, j, "%.2f" % share, {r["method"]: (r["first"], r["any"], round(r["seconds"], 2)) for r in rows[-len(METHODS):]}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for name in METHODS:
        r = [x for x in rows if x["method"] == name]
        kind = lambda q, k: "%3d/%-3d" % (sum(x[k] for x in r if q(x["case"])), sum(q(x["case"]) for x in r))
        print("%-22s first %s  among all %s  exact cuts %s  gap or rough %s  median %.2f s  95%% %.2f s" % (
            name, kind(lambda c: True, "first"), kind(lambda c: True, "any"), kind(lambda c: "exact" in c, "first"), kind(lambda c: "exact" not in c, "first"),
            np.median([x["seconds"] for x in r]), np.percentile([x["seconds"] for x in r], 95)))


if __name__ == "__main__":
    main()
