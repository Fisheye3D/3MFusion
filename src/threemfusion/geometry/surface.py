"""Operations on triangle surfaces: welding, conforming splits, regions."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..model import Paint


def _hash(v: np.ndarray) -> np.ndarray:
    """A 64-bit number for each position. Equal positions get equal numbers."""
    b = np.ascontiguousarray(v, np.float64).view(np.uint64)
    h = np.zeros(len(b), np.uint64)
    for i, k in enumerate((0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)):
        h ^= b[:, i] * np.uint64(k)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def weld(vertices: np.ndarray, faces: np.ndarray, tolerance: float = 0.0):
    """Join vertices at the same position. Returns (vertices, faces)."""
    v = np.asarray(vertices, np.float64) + 0.0          # turns -0.0 into 0.0
    key = np.round(v / tolerance) + 0.0 if tolerance > 0 else v
    _, first, inverse = np.unique(_hash(key), return_index=True, return_inverse=True)
    if (key[first][inverse] == key).all():              # no two positions shared a number
        order = np.argsort(first, kind="stable")        # keep the order the mesh came in
        rank = np.empty(len(order), np.int64)
        rank[order] = np.arange(len(order))
        return v[first[order]], rank[inverse][np.asarray(faces, np.int64)]
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[first], inverse.reshape(-1)[np.asarray(faces, np.int64)]


def drop_degenerate(faces: np.ndarray) -> np.ndarray:
    """Mask of faces that use three different vertices."""
    return (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])


def edge_table(faces: np.ndarray):
    """Unique undirected edges, and the edge index of each face side (m,3).
    Side i runs from corner i to corner i+1."""
    e = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
    e = np.sort(e, axis=1)
    n = int(faces.max()) + 1 if len(faces) else 1
    key, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
    return np.stack([key // n, key % n], axis=1), inv.reshape(-1, 3)


def split_edges(vertices, faces, edges, sides, marked, midpoint=None):
    """Split the marked edges once, keeping the mesh conforming.

    `midpoint` optionally gives an existing vertex for each marked edge.
    Returns (vertices, faces, source face index).
    """
    mid = np.full(len(edges), -1, np.int64)
    if midpoint is None:
        ids = np.flatnonzero(marked)
        new = vertices[edges[ids]].mean(axis=1)
        mid[ids] = len(vertices) + np.arange(len(ids))
        vertices = np.concatenate([vertices, new])
    else:
        mid[marked] = midpoint[marked]
    m = mid[sides]
    count = (m >= 0).sum(1)
    out, src = [faces[count == 0]], [np.flatnonzero(count == 0)]

    def add(idx, *tris):
        for t in tris:
            out.append(np.stack(t, axis=1))
            src.append(idx)

    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        i = np.flatnonzero((count == 1) & (m[:, k] >= 0))       # only side k
        a, b, c, p = faces[i, k], faces[i, k1], faces[i, k2], m[i, k]
        add(i, (a, p, c), (p, b, c))
        i = np.flatnonzero((count == 2) & (m[:, k] < 0))        # sides k1 and k2
        a, b, c, p, q = faces[i, k], faces[i, k1], faces[i, k2], m[i, k1], m[i, k2]
        add(i, (a, b, p), (a, p, q), (q, p, c))
    i = np.flatnonzero(count == 3)
    a, b, c, p, q, r = *faces[i].T, *m[i].T
    add(i, (a, p, r), (p, b, q), (r, q, c), (p, q, r))
    return vertices, np.concatenate(out), np.concatenate(src)


def make_conforming(vertices, faces, max_rounds: int = 40, progress=lambda f: None):
    """Split edges wherever a vertex sits on their midpoint.

    Slicer paint halves edges on one side only. Midpoints are computed the same
    way on both sides, so an exact position match finds every such vertex.
    Returns (vertices, faces, source face index).
    """
    vertices, faces = weld(vertices, faces)
    keep = np.flatnonzero(drop_degenerate(faces))
    faces, src = faces[keep], keep
    key = _hash(vertices)
    order = np.argsort(key)
    key = key[order]
    for n in range(max_rounds):
        progress(1 - 0.75 ** n)                 # it seldom takes more than a few rounds
        edges, sides = edge_table(faces)
        mids = vertices[edges].mean(axis=1) + 0.0
        at = order[np.minimum(np.searchsorted(key, _hash(mids)), len(key) - 1)]
        hit = (vertices[at] == mids).all(1)
        if not hit.any():
            break
        vertices, faces, s = split_edges(vertices, faces, edges, sides, hit, at)
        # A triangle whose own corner is the midpoint of its long side has no
        # area. Left in, its halves would double in every round.
        keep = drop_degenerate(faces)
        faces, src = faces[keep], src[s][keep]
    return vertices, faces, src


def build_paint(tris: np.ndarray, labels: np.ndarray, parent: np.ndarray, progress=lambda f: None) -> Paint:
    """Make a conforming Paint from loose leaf triangles (m,3,3)."""
    v, f, s = make_conforming(tris.reshape(-1, 3), np.arange(len(tris) * 3).reshape(-1, 3), progress=progress)
    return Paint(v, f, np.asarray(labels, np.int32)[s], np.asarray(parent, np.int64)[s])


def face_areas(v, f) -> np.ndarray:
    return np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2


def face_adjacency(faces: np.ndarray):
    """Pairs of faces that share an edge, and the edge index of each pair."""
    edges, sides = edge_table(faces)
    flat = sides.reshape(-1)
    order = np.argsort(flat, kind="stable")
    same = np.flatnonzero(flat[order][1:] == flat[order][:-1])
    pairs = np.stack([order[same] // 3, order[same + 1] // 3], axis=1)
    return pairs, flat[order][same], edges


def regions(paint: Paint):
    """Connected same-color regions. Returns (region id per face, info list)."""
    pairs, _, _ = face_adjacency(paint.faces)
    same = paint.labels[pairs[:, 0]] == paint.labels[pairs[:, 1]]
    p = pairs[same]
    m = len(paint.faces)
    n, ids = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(m, m)), directed=False)
    areas = np.bincount(ids, face_areas(paint.vertices, paint.faces), minlength=n)
    labels = np.zeros(n, np.int32)
    labels[ids] = paint.labels
    counts = np.bincount(ids, minlength=n)
    info = [{"id": i, "label": int(labels[i]), "area": float(areas[i]), "faces": int(counts[i])} for i in range(n)]
    return ids, info


def boundary_segments(paint: Paint) -> np.ndarray:
    """Line segments (k,2,3) where two colors meet."""
    pairs, eid, edges = face_adjacency(paint.faces)
    diff = paint.labels[pairs[:, 0]] != paint.labels[pairs[:, 1]]
    return paint.vertices[edges[np.unique(eid[diff])]]
