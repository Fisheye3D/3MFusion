"""Cut the negative volumes of a slicer project, such as keyholes, out of its parts."""
from __future__ import annotations

from dataclasses import replace

import manifold3d as m3
import numpy as np

from ..model import Paint, Part
from .solid import make_solid, to_arrays


def _numbered(v, f):
    """A solid whose triangles remember their row in `f`, or None."""
    try:
        s = m3.Manifold(m3.Mesh64(vert_properties=np.ascontiguousarray(v, np.float64),
                                  tri_verts=np.ascontiguousarray(f, np.uint64), face_id=np.arange(len(f), dtype=np.uint64)))
        return s if s.status() == m3.Error.NoError and not s.is_empty() and s.volume() > 0 else None
    except m3.ManifoldError:
        return None


def carve(part: Part, cutters: list[Part]) -> tuple[Part, list[str]]:
    """`part` without the volume of `cutters`, and the names of the cutters that
    touched it. The paint stays as it was; the new walls get the part's own color.
    Raises NotSolid when the part or a cutter is not closed."""
    tools = [(c, make_solid(c.vertices, c.faces)[0]) for c in cutters
             if (c.bounds()[0] < part.bounds()[1]).all() and (c.bounds()[1] > part.bounds()[0]).all()]
    if not tools:
        return part, []
    paint = part.surface()
    solid, labels = _numbered(paint.vertices, paint.faces), paint.labels
    if solid is None:
        if part.paint is not None:
            raise ValueError("its painted surface is not closed")
        solid = make_solid(part.vertices, part.faces)[0]
        solid = _numbered(*to_arrays(solid))
        labels = np.full(solid.num_tri(), part.color, np.int32)
    names = []
    own = set(np.array(solid.to_mesh64().run_original_id).tolist())
    volume = solid.volume()
    for c, tool in tools:
        solid = solid - tool
        if volume - solid.volume() > 1e-6:
            names.append(c.name)
        volume = solid.volume()
    if not names:
        return part, []
    if solid.is_empty():
        raise ValueError("nothing would be left of it")
    m = solid.to_mesh64()
    index, source = np.array(m.run_index).astype(np.int64) // 3, np.array(m.face_id).astype(np.int64)
    new = np.full(len(source), part.color, np.int32)
    for a, b, i in zip(index[:-1], index[1:], np.array(m.run_original_id).tolist()):
        if i in own:
            new[a:b] = labels[source[a:b]]
    v, f = np.array(m.vert_properties)[:, :3], np.array(m.tri_verts).astype(np.int64)
    if len(m.merge_from_vert):
        j = np.arange(len(v))
        j[np.array(m.merge_from_vert).astype(np.int64)] = np.array(m.merge_to_vert).astype(np.int64)
        used, inv = np.unique(j[f], return_inverse=True)
        v, f = v[used], inv.reshape(-1, 3)
    painted = Paint(v, f, new, np.arange(len(f))) if len(np.unique(new)) > 1 or (new != part.color).any() else None
    return replace(part, vertices=v, faces=f, paint=painted, report=None), names
