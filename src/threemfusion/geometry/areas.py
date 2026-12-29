"""Smart fill: pick an area of a surface by its shape.

A plain fill that stops at sharp edges runs out through every gap in a crease, and stops at every stitch of a
knitted surface. So the surface is first looked at with details below a chosen size averaged away. It is divided
into many small calm patches, and the patches are joined, always the pair with the weakest crease first. What counts
is the average bend along the whole border between two patches, so a small gap does not join them. The order of
joining is kept, so that every angle can be looked up at once.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

from .implicit import Cancelled
from .surface import face_adjacency


NARROW = 40            # degrees that a very narrow bridge between two patches counts for


def usual_detail(vertices) -> float:
    """A detail size that suits a model of this size, in mm."""
    return float(np.clip(0.015 * np.linalg.norm(np.ptp(vertices, axis=0)), 0.2, 10))


def _groups(pairs, n):
    return connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n)), directed=False)


class Areas:
    def __init__(self, vertices, faces, detail: float, outer: bool = False, progress=lambda f, m="": None, cancelled=lambda: False):
        """detail: bumps and grooves below this size (mm) are ignored. outer: stop at edges that stick out as
        well, like those of a box, and not only at creases that go inwards."""
        def check():
            if cancelled():
                raise Cancelled()
        progress(0.0, "Reading the shape of the surface")
        tri = vertices[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2
        self.area = np.linalg.norm(cross, axis=1)
        centre = tri.mean(1)
        pairs, _, _ = face_adjacency(faces)
        h = detail / 2
        cell = np.floor((centre - centre.min(0)) / h).astype(np.int64)
        same = (cell[pairs[:, 0]] == cell[pairs[:, 1]]).all(1)
        k, self.node = _groups(pairs[same], len(faces))
        check()
        progress(0.3, "Reading the shape of the surface")
        weight = np.bincount(self.node, self.area, k) + 1e-12
        normal = np.stack([np.bincount(self.node, cross[:, a], k) for a in range(3)], 1)
        place = np.stack([np.bincount(self.node, centre[:, a] * self.area, k) for a in range(3)], 1)
        e = np.unique(np.sort(self.node[pairs], 1), axis=0)
        self.edges = e = e[e[:, 0] != e[:, 1]]
        a, b = e.T
        near = coo_matrix((np.ones(len(e)), (a, b)), shape=(k, k))
        self.near = near = (near + near.T).tocsr() + diags(np.ones(k))
        count = np.asarray(near.sum(1)).ravel()
        total = weight.copy()
        for _ in range(4):                                  # spreads over about the size of a detail
            normal, place, total = near @ (normal / count[:, None]), near @ (place / count[:, None]), near @ (total / count)
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        place /= total[:, None]
        d = place[b] - place[a]
        far = np.linalg.norm(d, axis=1) + 0.25 * h
        bend = np.degrees(np.arccos(np.clip((normal[a] * normal[b]).sum(1), -1, 1))) * np.minimum(2 * detail / far, 4)
        if not outer:
            bend = np.where(((normal[b] - normal[a]) * d).sum(1) < 0, bend, 0)
        check()
        progress(0.6, "Looking for creases")
        self._join(k, a, b, bend, near, count, check)
        self.size = np.bincount(self.patch[self.node], self.area, self.count + len(self.link))
        for n, (p, q) in enumerate(self.link):
            self.size[self.count + n] = self.size[p] + self.size[q]
        progress(1.0, "Looking for creases")

    def _join(self, k, a, b, bend, near, count, check):
        # A patch is what runs down to the same calm place, as water would.
        src, dst = np.r_[a, b], np.r_[b, a]
        calm = np.bincount(src, np.r_[bend, bend], k) / np.maximum(np.bincount(src, minlength=k), 1)
        for _ in range(2):
            calm = near @ (calm / count) / (near @ (1 / count))
        order = np.lexsort((calm[dst], src))
        first = np.r_[True, src[order][1:] != src[order][:-1]] if len(order) else np.zeros(0, bool)
        q, w = src[order][first], dst[order][first]
        to = np.arange(k)
        to[q] = np.where(calm[w] < calm[q], w, q)
        m, self.patch = _groups(np.stack([np.arange(k), to], 1), k)
        u, z = self.patch[a], self.patch[b]
        ok = u != z
        key, inv = np.unique(np.minimum(u, z)[ok].astype(np.int64) * m + np.maximum(u, z)[ok], return_inverse=True)
        sums, counts = np.bincount(inv, bend[ok], len(key)), np.bincount(inv, minlength=len(key))
        side = [{} for _ in range(m)]
        big = np.bincount(self.patch, minlength=m).tolist()
        heap = []

        def crease(s, c, p, q):
            # A border that is short for the size of the smaller patch is a narrow bridge, and counts as a crease as well.
            return s / c + NARROW * max(0.0, 1 - c / (1.5 * min(big[p], big[q]) ** 0.5))
        for x, s, c in zip(key.tolist(), sums.tolist(), counts.tolist()):
            p, q = divmod(x, m)
            side[p][q] = side[q][p] = (s, c)
            heap.append((crease(s, c, p, q), p, q))
        heapq.heapify(heap)
        self.count, self.link, self.angle = m, [], []
        while heap:
            w, p, q = heapq.heappop(heap)
            if side[p] is None or side[q] is None:
                continue
            if len(self.link) % 2000 == 0:
                check()
            new = {}
            for x in (p, q):
                for y, (s, c) in side[x].items():
                    if y != p and y != q:
                        s0, c0 = new.get(y, (0.0, 0))
                        new[y] = s0 + s, c0 + c
                side[x] = None
            n = len(side)
            side.append(new)
            big.append(big[p] + big[q])
            self.link.append((p, q))
            self.angle.append(w)
            for y, v in new.items():
                side[y].pop(p, None)
                side[y].pop(q, None)
                side[y][n] = v
                heapq.heappush(heap, (crease(*v, y, n), y, n))
        self.up = np.full(m + len(self.link), -1)
        for n, (p, q) in enumerate(self.link):
            self.up[p] = self.up[q] = m + n

    def at(self, face: int, angle: float) -> np.ndarray:
        """The faces around `face` that no crease of `angle` degrees or more separates from it."""
        start = int(self.node[face])
        x = int(self.patch[start])
        while self.up[x] >= 0 and self.angle[self.up[x] - self.count] < angle:
            x = int(self.up[x])
        todo, patches = [x], np.zeros(self.count, bool)
        while todo:
            y = todo.pop()
            if y < self.count:
                patches[y] = True
            else:
                todo += self.link[y - self.count]
        inside = patches[self.patch]
        if inside.all():
            return np.ones(len(self.node), bool)
        # A smooth border, without tongues and loose bits
        count = np.asarray(self.near.sum(1)).ravel()
        soft = inside.astype(float)
        for _ in range(3):
            soft = self.near @ soft / count
        tidy = soft > 0.5
        if tidy[start]:
            inside = tidy
        a, b = self.edges.T
        n, group = _groups(self.edges[inside[a] == inside[b]], len(inside))
        size = np.bincount(group[self.node], self.area, n)
        here = group[start]
        small = size < 0.05 * size[here]
        inside = np.where(inside, group == here, small[group])      # small islands belong to what surrounds them
        # Such an island may have touched something else, so keep one piece only.
        n, group = _groups(self.edges[inside[a] & inside[b]], len(inside))
        return (inside & (group == group[start]))[self.node]
