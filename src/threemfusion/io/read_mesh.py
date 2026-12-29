"""STL and OBJ import, and the entry point that picks a reader."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from ..geometry.surface import build_paint, drop_degenerate, weld
from ..model import Document, Part
from .package import ImportError3MF
from .read_3mf import read_3mf

DEFAULT_RGB = (150, 160, 172)


def _finish(doc: Document, path: Path, name: str, v, f, labels=None, group=""):
    if len(f) == 0:
        return
    if not np.isfinite(v).all():
        raise ImportError3MF("%s contains invalid coordinates." % path.name)
    v, f = weld(v, f)
    ok = drop_degenerate(f)
    f = f[ok]
    if len(f) == 0:
        return
    paint, color = None, doc.color_index(DEFAULT_RGB, "Unpainted") if labels is None else int(np.bincount(labels).argmax())
    if labels is not None and len(np.unique(labels[ok])) > 1:
        paint = build_paint(v[f], labels[ok], np.arange(len(f)))
    used, inv = np.unique(f, return_inverse=True)
    doc.parts.append(Part(name, v[used], inv.reshape(-1, 3), color, paint, group or path.stem, str(path)))


def read_stl(path: Path) -> Document:
    doc = Document()
    try:
        m = trimesh.load_mesh(str(path), file_type="stl", process=False)
        v, f = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    except Exception as e:
        raise ImportError3MF("%s is not a readable STL file: %s" % (path.name, e)) from e
    _finish(doc, path, path.stem, v, f)
    doc.note("info", "STL files have no units or colors. %s was read as millimetres." % path.name)
    return doc


def _read_mtl(path: Path) -> dict:
    out, cur = {}, None
    for line in path.read_text("utf-8", "replace").splitlines():
        w = line.split()
        if len(w) > 1 and w[0] == "newmtl":
            cur = " ".join(w[1:])
        elif len(w) >= 4 and w[0] == "Kd" and cur:
            try:
                out[cur] = tuple(int(round(255 * min(max(float(x), 0), 1))) for x in w[1:4])
            except ValueError:
                pass
    return out


def read_obj(path: Path) -> Document:
    doc = Document()
    verts, mats, objs, cur = [], {}, {}, path.stem
    mat = -1
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                w = line.split()
                if not w:
                    continue
                if w[0] == "v":
                    verts.append((float(w[1]), float(w[2]), float(w[3])))
                elif w[0] == "f":
                    ids = [int(x.split("/", 1)[0]) for x in w[1:]]
                    ids = [i - 1 if i > 0 else len(verts) + i for i in ids]
                    lst = objs.setdefault(cur, [])
                    for k in range(1, len(ids) - 1):
                        lst.append((ids[0], ids[k], ids[k + 1], mat))
                elif w[0] == "o" and len(w) > 1:
                    cur = " ".join(w[1:])
                elif w[0] == "mtllib":
                    # Only a file beside the OBJ is read, whatever path it names.
                    side = path.parent / Path(line.split(None, 1)[1].strip().replace("\\", "/")).name
                    if side.is_file():
                        mats.update(_read_mtl(side))
                    else:
                        doc.note("warning", "The material file %s is missing, so colors are unknown." % side.name)
                elif w[0] == "usemtl":
                    name = " ".join(w[1:])
                    mat = doc.color_index(mats[name], name, "OBJ material") if name in mats else -1
    except (ValueError, IndexError) as e:
        raise ImportError3MF("%s is not a readable OBJ file: %s" % (path.name, e)) from e
    v = np.array(verts, float).reshape(-1, 3)
    for name, rows in objs.items():
        a = np.array(rows, np.int64)
        if a[:, :3].min() < 0 or a[:, :3].max() >= len(v):
            raise ImportError3MF("%s refers to vertices that do not exist." % path.name)
        labels = a[:, 3]
        if (labels >= 0).any():
            if (labels < 0).any():
                labels = np.where(labels < 0, doc.color_index(DEFAULT_RGB, "Unpainted"), labels)
        else:
            labels = None
        _finish(doc, path, name, v, a[:, :3], labels, path.stem)
    return doc


def read_any(path, progress=lambda f, m="": None) -> Document:
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".3mf":
        return read_3mf(path, progress)
    if kind not in (".stl", ".obj"):
        raise ImportError3MF("%s files are not supported. Use 3MF, STL or OBJ." % (kind or "These"))
    doc = read_stl(path) if kind == ".stl" else read_obj(path)
    if not doc.parts:
        raise ImportError3MF("%s contains no triangles." % path.name)
    return doc
