"""Compare an arrangement of parts with a picture of the finished model.

A picture is weak evidence: the lens, the light and the background are unknown.
So it never places a part. It finds the side the picture was taken from, says
how well outline and colors agree, and tells which of several places that fit
the geometry looks more like the picture. The model is never stretched to it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2
from scipy.ndimage import binary_fill_holes, binary_opening, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from .implicit import Cancelled
from .nearest import SurfaceIndex

SIZE = 72
FINE = 240              # for telling the places of small parts apart
MAX_PIXELS = 40_000_000


@dataclass
class View:
    direction: np.ndarray           # from the model towards the camera
    up: np.ndarray
    outline: float                  # overlap of the outlines, 0 to 1
    color: float                    # agreement of the colors inside, 0 to 1
    near: float = 0.0               # perspective: model radius / camera distance, 0 from far away

    @property
    def score(self):
        return 0.7 * self.outline + 0.3 * self.color


def load(path) -> np.ndarray:
    """An RGBA picture, at most 1600 pixels wide. path: a file, or an open one."""
    with Image.open(path, formats=("PNG", "JPEG", "WEBP", "BMP")) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("This picture is too large.")
        im = im.convert("RGBA")
        im.thumbnail((1600, 1600))
        return np.array(im)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab colors, where distances are about as large as they look."""
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.9505, 1, 1.089])
    f = np.where(x > 0.008856, np.cbrt(np.maximum(x, 1e-9)), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _mixture(x: np.ndarray, k: int) -> list:
    """The points as a few clouds: (share, centre, inverse covariance, log determinant)"""
    x = x + np.random.default_rng(0).normal(0, 0.05, x.shape)       # drawings have areas of exactly one color
    _, own = kmeans2(x, min(k, max(len(x) // 20, 1)), minit="++", seed=0, iter=12)
    out = []
    for i in range(own.max() + 1):
        s = x[own == i]
        if len(s) >= 8:
            c = np.cov(s.T) + np.eye(x.shape[1]) * 4
            out.append((len(s) / len(x), s.mean(0), np.linalg.inv(c), np.linalg.slogdet(c)[1]))
    return out


def _surprise(clouds, x) -> np.ndarray:
    """How little each point fits into the clouds (negative log likelihood)"""
    p = np.stack([np.log(w) - 0.5 * (d + np.einsum("ij,jk,ik->i", x - m, c, x - m)) for w, m, c, d in clouds], 1)
    return -np.logaddexp.reduce(p, 1)


def _cut(rgba: np.ndarray, box=None, size: int = 170) -> np.ndarray:
    """Tell the model from the background by a minimal cut: pixels go to the side whose colors they fit, and the
    border runs where neighbours differ. What the background looks like is learned from the edge of the picture,
    or from around the box, and both sides are learned anew a few times."""
    full_h, full_w = rgba.shape[:2]
    s = size / max(full_h, full_w)
    h, w = max(int(full_h * s), 8), max(int(full_w * s), 8)
    color = _lab(np.array(Image.fromarray(rgba[..., :3]).resize((w, h), Image.LANCZOS)).astype(float))
    color[..., 0] *= 0.8                                    # shadows matter less than hue
    yy, xx = np.mgrid[0:h, 0:w]
    if box is None:
        x0, y0, x1, y1 = 0.04 * w, 0.02 * h, 0.96 * w, 0.985 * h
        ring = (yy < 0.05 * h) | (xx < 0.07 * w) | (xx >= 0.93 * w) | (yy >= 0.97 * h) & ((xx < 0.2 * w) | (xx > 0.8 * w))
    else:
        x0, y0, x1, y1 = (v * s for v in box)
        ring = None
    inside = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    ring = (~inside if ring is None or not ring.any() else ring).ravel()
    if ring.sum() < 30:
        raise ValueError("Leave some background around the model.")
    off = np.sqrt(((yy - (y0 + y1) / 2) / (y1 - y0) * 2) ** 2 * 0.8 + ((xx - (x0 + x1) / 2) / (x1 - x0) * 2) ** 2)
    middle = 3 * (1 - off.ravel())                          # a model is more likely in the middle
    # The light on a background changes slowly over the picture, so there the place counts too.
    place = np.stack([yy, xx], -1) / max(h, w) * 60
    wide, color, inside = np.concatenate([color, place], -1).reshape(-1, 5), color.reshape(-1, 3), inside.ravel()
    at = np.arange(h * w).reshape(h, w)
    a, b, far = (np.concatenate(z) for z in zip(*[(p.ravel(), q.ravel(), np.full(p.size, d)) for p, q, d in (
        (at[:, :-1], at[:, 1:], 1), (at[:-1], at[1:], 1), (at[:-1, :-1], at[1:, 1:], 1.41), (at[:-1, 1:], at[1:, :-1], 1.41))]))
    step = ((color[a] - color[b]) ** 2).sum(1)
    bond = 30 * np.exp(-step / (2 * step.mean() + 1e-9)) / far + 0.5
    m, n = None, h * w
    for _ in range(5):
        if m is None:
            q = _surprise(_mixture(color[ring], 6), color)
            e = np.clip(q - np.percentile(q[ring], 90) - 1 + middle, -6, 6)
        elif min(m.sum(), (~m).sum()) < 30:
            break
        else:
            e = np.clip(_surprise(_mixture(wide[~m], 7), wide) - _surprise(_mixture(color[m], 7), color) - np.log(3600) + middle, -25, 25)
        e[~inside] = -1000
        yes, no = np.flatnonzero(e > 0), np.flatnonzero(e <= 0)
        g = coo_matrix(((np.concatenate([e[yes], -e[no], bond, bond]) * 100).astype(np.int32),
                        (np.concatenate([np.full(len(yes), n), no, a, b]), np.concatenate([yes, np.full(len(no), n + 1), b, a]))),
                       shape=(n + 2, n + 2)).tocsr()
        rest = g - maximum_flow(g, n, n + 1).flow
        rest.data = np.maximum(rest.data, 0)
        rest.eliminate_zeros()
        new = np.zeros(n + 2, bool)
        new[breadth_first_order(rest, n, return_predecessors=False)] = True
        same = m is not None and (new[:n] != m).mean() < 0.002
        m = new[:n]
        if same:
            break
    m = binary_fill_holes(m.reshape(h, w))
    lab, k = label(m)
    if k:
        size = np.bincount(lab.ravel())[1:]
        m = np.isin(lab, 1 + np.flatnonzero(size > 0.15 * size.max()))
    if not 0.01 < m.mean() < 0.97:
        raise ValueError("The model could not be told apart from the background of this picture.")
    return np.array(Image.fromarray(m).resize((full_w, full_h), Image.NEAREST))


def cut_out(rgba: np.ndarray, box) -> np.ndarray:
    """The thing inside a box (x0, y0, x1, y1) somebody drew around the model."""
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = rgba.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError("Draw a larger box around the model.")
    k = max(max(x1 - x0, y1 - y0) // 4, 8)
    a, b, c, d = max(y0 - k, 0), min(y1 + k, h), max(x0 - k, 0), min(x1 + k, w)
    out = np.zeros((h, w), bool)
    out[a:b, c:d] = _cut(rgba[a:b, c:d], (x0 - c, y0 - a, x1 - c, y1 - a))
    return out


def foreground(rgba: np.ndarray) -> np.ndarray:
    """The thing in the middle of the picture that differs from its border."""
    solid = rgba[..., 3] >= 128
    if (~solid).mean() > 0.05 and solid.mean() > 0.02:      # it comes with its own cut-out
        return binary_fill_holes(solid)
    return _cut(rgba)


def _fit(mask, rgb, size=SIZE):
    """Crop to the outline and scale to a common square, keeping proportions."""
    y, x = np.where(mask)
    y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
    s = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    g = (np.arange(size) + 0.5) / size - 0.5
    yy = np.floor(cy + g * s).astype(int)
    xx = np.floor(cx + g * s).astype(int)
    ok = (yy[:, None] >= 0) & (yy[:, None] < mask.shape[0]) & (xx[None] >= 0) & (xx[None] < mask.shape[1])
    yy, xx = np.clip(yy, 0, mask.shape[0] - 1), np.clip(xx, 0, mask.shape[1] - 1)
    return mask[np.ix_(yy, xx)] & ok, rgb[np.ix_(yy, xx)]


def _spread(views, n):
    """The best views that differ from each other."""
    out = []
    for v in views:
        if len(out) < n and all(v.direction @ w.direction < 0.95 or v.up @ w.up < 0.9 for w in out):
            out.append(v)
    return out


class Comparer:
    def __init__(self, rgba: np.ndarray, box=None):
        self.outline = cut_out(rgba, box) if box is not None else foreground(rgba)
        self.mask, self.rgb = _fit(self.outline, rgba[..., :3].astype(float))
        self.fine = _fit(self.outline, rgba[..., :3].astype(float), FINE)

    def scene(self, parts, palette):
        """parts: Part list. Returns (index, rgb per face, centre, radius)."""
        vs, fs, cs, n = [], [], [], 0
        table = np.array([c.rgb for c in palette], float)
        for p in parts:
            s = p.surface()
            vs.append(s.vertices)
            fs.append(s.faces + n)
            cs.append(table[s.labels])
            n += len(s.vertices)
        v = np.concatenate(vs)
        lo, hi = v.min(0), v.max(0)
        return SurfaceIndex(v, np.concatenate(fs), compact=True), np.concatenate(cs), (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)

    def _see(self, scene, d, up, near, n):
        """What a camera on side d sees: (mask, colors)"""
        index, colors, centre, radius = scene
        right = np.cross(up, d)
        right /= np.linalg.norm(right)
        up = np.cross(d, right)
        g = ((np.arange(n) + 0.5) / n * 2 - 1) * radius
        o = centre + d * 1.5 * radius + g[None, :, None] * right - g[:, None, None] * up
        o = o.reshape(-1, 3)
        ray = np.broadcast_to(-d, o.shape)
        if near:
            eye = centre + d * radius / near
            ray = centre + (o - centre - d * 1.5 * radius) * 1.15 - eye
            ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
            o = eye + ray * (radius / near - 1.5 * radius)
        t, f = index.cast(o, ray)
        light = 0.45 + 0.55 * np.abs(index.normals[f] @ d)
        return (f >= 0).reshape(n, n), (colors[f] * light[:, None]).reshape(n, n, 3)

    def tell_apart(self, tries, palette, view: View, part: int) -> tuple[list, list] | None:
        """tries: arrangements that differ in one part. How well each agrees with the picture, looking only
        where they differ, and how well the part itself does there (0 where it is hidden). None when the
        difference cannot be seen from this side. part: the one that moves, as its place in each arrangement."""
        mask, photo = self.fine
        seen = []
        for parts in [*tries, [p for k, p in enumerate(tries[0]) if k != part]]:
            m, rgb = self._see(self.scene(parts, palette), view.direction, view.up, view.near, 320)
            if not m.any():
                return None
            seen.append(_fit(m, rgb, FINE))
        without = seen.pop()

        def other(a, b):
            d = (a[0] != b[0]) | (a[0] & b[0] & (np.abs(a[1] - b[1]).max(2) > 25))
            return binary_opening(d, np.ones((2, 2)))           # single pixels along an edge say nothing
        differ = np.any([other(s, seen[0]) for s in seen[1:]], 0)
        if differ.sum() < 12:
            return None
        out, own = [], []
        for m, c in seen:
            both = m & mask
            x, y = (z / max(np.percentile(z[both], 95), 1) if both.any() else z for z in (c, photo))
            agree = np.where(both, np.clip(1 - np.linalg.norm(x - y, axis=2) / 0.9, 0, 1), m == mask)
            out.append(float(agree[differ].mean()))
            shown = other((m, c), without)
            own.append(float(agree[shown].mean()) if shown.sum() >= 12 else 0.0)
        return out, own

    def look(self, scene, d, up, near: float = 0.0):
        m, rgb = self._see(scene, d, up, near, 96)
        if not m.any():
            return View(d, up, 0, 0, near)
        a, c = _fit(m, rgb)
        both = a & self.mask
        iou = both.sum() / max((a | self.mask).sum(), 1)
        if both.any():
            x, y = c[both], self.rgb[both]
            # compare hue and relative brightness; the light of the photo is unknown
            x, y = (z / max(np.percentile(z, 95), 1) for z in (x, y))
            col = float(np.clip(1 - np.linalg.norm(x - y, axis=1).mean() / 0.9, 0, 1))
        else:
            col = 0.0
        return View(d, up, float(iou), col, near)

    def find(self, parts, palette, progress=lambda f, m="": None, cancelled=lambda: False, near: View | None = None,
             scene=None) -> View:
        """The side of the model that looks most like the picture. The model is
        taken to stand upright, first along Z, then along the other axes."""
        scene = scene or self.scene(parts, palette)
        best = None
        ups = [np.array(u, float) for u in ((0, 0, 1), (0, 1, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0), (-1, 0, 0))] if near is None else [near.up]

        def ring(up, tilts, turns):
            a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
            a = a - up * (a @ up)
            a /= np.linalg.norm(a)
            b = np.cross(up, a)
            return [np.cos(e) * (np.cos(t) * a + np.sin(t) * b) + np.sin(e) * up for e in tilts for t in turns]
        found = []
        if near is None:
            for k, up in enumerate(ups):
                if cancelled():
                    raise Cancelled()
                progress(0.6 * k / len(ups), "Looking at the model from all sides")
                found += [self.look(scene, d, up) for d in ring(up, np.radians([-10, 10, 30]), np.radians(np.arange(0, 360, 15)))]
        else:
            found = [self.look(scene, near.direction, near.up, near.near)]
        found.sort(key=lambda v: -v.score)
        for k, v in enumerate(_spread(found, 8)):
            step = 8.0
            while step > 0.8:
                if cancelled():
                    raise Cancelled()
                side = np.cross(v.up, v.direction)
                s = np.radians(step)
                tries = []
                for a, b in ((s, 0), (-s, 0), (0, s), (0, -s)):
                    d = v.direction + a * side + b * v.up
                    tries.append(self.look(scene, d / np.linalg.norm(d), v.up, v.near))
                for a in (s, -s):
                    tries.append(self.look(scene, v.direction, v.up * np.cos(a) + side * np.sin(a), v.near))
                for a in (0.0, 0.12, 0.2, 0.3):
                    if a != v.near:
                        tries.append(self.look(scene, v.direction, v.up, a))
                w = max(tries, key=lambda x: x.score)
                if w.score > v.score:
                    v = w
                else:
                    step /= 2
            progress(0.6 + 0.05 * (k + 1), "Refining the point of view")
            if best is None or v.score > best.score:
                best = v
        return best
