"""Flat cuts with closed faces."""
from __future__ import annotations

import numpy as np

from ..model import Part
from .partition import project_paint
from .solid import make_solid, to_arrays


def cut_plane(part: Part, normal, offset: float, keep: str = "both") -> tuple[list[Part], object, list]:
    """Cut at normal·x = offset. `keep` is "both", "above" or "below".
    Returns the kept parts, the original solid and both solids."""
    solid, _ = make_solid(part.vertices, part.faces)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    above, below = solid.split_by_plane(tuple(n), float(offset))
    if above.is_empty() or below.is_empty():
        raise ValueError("The plane does not pass through %s." % part.name)
    parts, solids = [], []
    for side, s in (("above", above), ("below", below)):
        solids.append(s)
        if keep not in ("both", side):
            continue
        v, f = to_arrays(s)
        paint = project_paint(v, f, part.paint, part.color, 0.2) if part.paint is not None else None
        color = part.color
        if part.paint is not None and paint is None:
            from .nearest import SurfaceIndex
            c = v[f].mean(1)
            d, fid, _ = SurfaceIndex(part.paint.vertices, part.paint.faces).closest(c)
            color = int(np.bincount(part.paint.labels[fid[d < 1e-3]]).argmax())
        parts.append(Part("%s - %s" % (part.name, "A" if side == "above" else "B"), v, f, color, paint,
                          part.group or part.name, part.source, metadata=dict(part.metadata)))
    return parts, solid, solids
