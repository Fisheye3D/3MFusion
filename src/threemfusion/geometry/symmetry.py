"""The ways a shape can be turned without looking different.

A square plug fits its hole in four or eight ways, and all of them look the same, so a search reports one. Once the plug
is glued to a head, only one of them sets the head on straight. Docking of symmetric protein complexes has the same
question and answers it by going through the turns of the symmetry instead of searching each of them."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

ANGLES = (30, 45, 60, 72, 90, 120, 135, 144, 150, 180)
MOST = 48


def turns(shape) -> list:
    """All motions that lay the shape on itself, the one that does nothing first. Round shapes only give the steps of ANGLES."""
    weight = shape.w / shape.w.sum()
    middle = weight @ shape.p
    d = shape.p - middle
    axes = list(np.linalg.eigh((d * weight[:, None]).T @ d)[1].T)
    faces, count = np.unique(np.round(shape.n, 2), axis=0, return_counts=True)         # flat faces have axes too
    for a in faces[np.argsort(-count)[:12]]:
        a = a / max(np.linalg.norm(a), 1e-9)
        if all(abs(a @ b) < 0.999 for b in axes):
            axes.append(a)
    p = shape.p[:: max(len(shape.p) // 600, 1)]
    near = max(0.08, 0.02 * shape.radius)
    far = 0.1 * shape.radius                    # less than this apart is the same turn
    apart = lambda a, b: np.linalg.norm(p @ (a - b)[:3, :3].T + (a - b)[:3, 3], axis=1).mean()
    out = [np.eye(4)]
    for a in axes:
        for r in Rotation.from_rotvec(np.radians([*ANGLES, *(-x for x in ANGLES[:-1])])[:, None] * a).as_matrix():
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = r, middle - r @ middle
            if any(apart(m, x) < far for x in out):
                continue
            q = p @ r.T + m[:3, 3]
            if (q[::12] < shape.lo - 1).any() or (q[::12] > shape.hi + 1).any():
                continue
            if (shape.closest(q[::20])[0] > 3 * near + 0.5).any():
                continue                        # a few points tell nearly always
            off = shape.closest(q)[0]
            if np.percentile(off, 95) < near and off.max() < 3 * near + 0.5:
                out.append(m)
    for a in out[1:]:                           # two turns after each other are one more
        for b in out[1:]:
            if len(out) >= MOST:
                return out
            m = a @ b
            if not any(apart(m, x) < far for x in out):
                out.append(m)
    return out
