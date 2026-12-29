"""Two plain faces fit each other in every turn. What settles their place is the shape of the faces, seen from above.

Both faces are drawn as small pictures. For every turn the picture of one is moved over the other, all shifts at once
with a Fourier transform, and the turn and shift where they cover each other best is refined on a finer picture. This also
works where the edge was smoothed or damaged, so that there is no sharp outline to follow."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.fft import irfft2, next_fast_len, rfft2


def _frame(n):
    x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.7 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n])            # rows: into the plane of the face, n is up


def _on(shape, n, c):
    return (shape.n @ n > 0.9) & (np.abs((shape.p - c) @ n) < 0.3)


def faces(shape, most: int = 3) -> list:
    """[(area, normal, centre)] of the largest plain faces. A little noise breaks a face into many flat spots, so each
    spot gathers everything that lies in its plane."""
    out = []
    for _, n, c in shape.flats()[:15]:
        n, c = np.asarray(n, float), np.asarray(c, float)
        if any(k @ n > 0.98 and abs((c - d) @ k) < 0.4 for _, k, d in out):
            continue
        for _ in range(4):
            on = _on(shape, n, c)
            if on.sum() < 50:
                break
            p = shape.p[on]
            c = p.mean(0)
            k = np.linalg.eigh((p - c).T @ (p - c))[1][:, 0]
            n = k * np.sign(k @ n)
        else:
            # A wavy cut has flat patches too. In a plain face nearly everything around the plane lies in it.
            on, q = _on(shape, n, c), (shape.p - c) @ _frame(n).T
            lo, hi = q[on].min(0), q[on].max(0)
            around = (shape.n @ n > 0.5) & (np.abs(q[:, 2]) < 2) & ((q[:, :2] > lo[:2]) & (q[:, :2] < hi[:2])).all(1)
            if on.sum() > 0.8 * around.sum() and not any(k @ n > 0.98 and abs((c - d) @ k) < 0.4 for _, k, d in out):
                out.append((float(shape.w[on].sum()), n, c))
    return sorted((x for x in out if x[0] > max(40.0, 0.05 * shape.area)), key=lambda x: -x[0])[:most]     # a small spot is flat anywhere


def _face(shape, n, c):
    p = shape.p[_on(shape, n, c)]
    q = (p - c) @ _frame(n).T
    return q[:, :2]


def _picture(q, h, size):
    i = np.floor(q / h).astype(int) + size // 2
    i = i[((i >= 0) & (i < size)).all(1)]
    a = np.zeros((size, size), np.float32)
    a[i[:, 0], i[:, 1]] = 1
    return ndimage.binary_closing(a, iterations=2).astype(np.float32)


def _spread(q):
    """How far the points lie from their centre. It does not change when the face is turned."""
    q = q - q.mean(0)
    return np.r_[np.quantile(np.linalg.norm(q, axis=1), np.linspace(0.1, 0.9, 9)), np.sqrt(np.linalg.eigvalsh(q.T @ q / len(q)))]


def _best(a, b, h, turns, at=None, near=None):
    """[(share that both cover, turn, shift)] of the points b on the points a, for each turn."""
    reach = max(np.abs(a).max(), np.linalg.norm(b, axis=1).max())
    size = next_fast_len(int(2.2 * reach / h) * 2, True)
    pa = _picture(a, h, size)
    fa, sa, out = rfft2(pa), pa.sum(), []
    for t in turns:
        co, si = np.cos(t), np.sin(t)
        pb = _picture(b @ [[co, si], [-si, co]], h, size)
        both = irfft2(fa * np.conj(rfft2(pb)), (size, size))
        if near is not None:
            s = np.fft.fftfreq(size, 1 / size) * h
            both = np.where((np.abs(s[:, None] - at[0]) < near) & (np.abs(s[None] - at[1]) < near), both, 0)
        k = np.unravel_index(int(both.argmax()), both.shape)
        shift = np.where(np.array(k) > size // 2, np.array(k) - size, k) * h
        out.append((float(both[k] / max(sa + pb.sum() - both[k], 1)), float(t), shift))
    return out


def matches(fixed, moving, keep: int = 3, own=None, other=None) -> list:
    """[(share of both faces that they cover together, motion of `moving` onto `fixed`)], best first.
    own, other: the faces of both, when they are known already."""
    out = []
    for a, n, c in faces(fixed) if own is None else own:
        for b, k, d in faces(moving) if other is None else other:
            if not 0.8 < b / a < 1.25:
                continue
            # The moving face lies upside down on the fixed one.
            p, q = _face(fixed, n, c), _face(moving, k, d) * [1, -1]
            if min(len(p), len(q)) < 100 or np.abs(_spread(p) - _spread(q)).max() > 0.16 * np.sqrt(a / np.pi):
                continue
            h = max(np.sqrt(a) / 32, 1.2 * np.sqrt(a / len(p)), 1.2 * np.sqrt(b / len(q)))
            first = sorted(_best(p, q, h, np.radians(np.arange(0, 360, 3))), key=lambda x: -x[0])
            if first[0][0] < 0.7:           # the finer picture never makes up for that much
                continue
            peaks = []
            for s, t, x in first:
                if all(abs((t - u + np.pi) % (2 * np.pi) - np.pi) > 0.2 or np.linalg.norm(x - y) > 5 * h for _, u, y in peaks):
                    peaks.append((s, t, x))
                if len(peaks) == keep:
                    break
            for s, t, x in peaks:
                if s < 0.6:
                    continue
                fine = max(h / 3, 1.2 * np.sqrt(a / len(p)), 1.2 * np.sqrt(b / len(q)))
                s, t, x = max(_best(p, q, fine, t + np.radians(np.linspace(-3, 3, 13)), x, 3 * h), key=lambda y: y[0])
                co, si = np.cos(t), np.sin(t)
                m = np.eye(4)
                m[:3, :3] = _frame(n).T @ np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]]) @ np.diag([1, -1, -1.0]) @ _frame(k)
                m[:3, 3] = c + _frame(n).T @ [x[0], x[1], 0] - m[:3, :3] @ d
                out.append((s, m))
    return sorted(out, key=lambda x: -x[0])[:2 * keep]
