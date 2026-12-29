"""The native .3mfusion project: a ZIP with one JSON file and one array file.

It keeps the untouched source parts as well as the current ones, so any
operation can be undone or repeated after reopening.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .. import __version__
from ..model import Color, Diagnostic, Document, Paint, Part
from .package import ImportError3MF, Package
from .write import _write

FORMAT = 1


def _pack(doc: Document, prefix: str, arrays: dict) -> dict:
    parts = []
    for i, p in enumerate(doc.parts):
        k = "%s%d_" % (prefix, i)
        arrays[k + "v"], arrays[k + "f"], arrays[k + "t"] = p.vertices, p.faces, p.transform
        if p.paint is not None:
            arrays[k + "pv"], arrays[k + "pf"] = p.paint.vertices, p.paint.faces
            arrays[k + "pl"], arrays[k + "pp"] = p.paint.labels, p.paint.parent
        parts.append({"name": p.name, "color": p.color, "group": p.group, "source": p.source, "visible": p.visible,
                      "painted": p.paint is not None, "metadata": p.metadata,
                      "original": _pack(Document([p.original]), k + "o", arrays) if p.original is not None else None})
    return {"parts": parts, "palette": [[c.name, list(c.rgb), c.source] for c in doc.palette],
            "diagnostics": [[d.level, d.message] for d in doc.diagnostics], "metadata": doc.metadata}


def _unpack(d: dict, prefix: str, a) -> Document:
    doc = Document(palette=[Color(n, tuple(rgb), s) for n, rgb, s in d["palette"]],
                   diagnostics=[Diagnostic(*x) for x in d["diagnostics"]], metadata=d["metadata"])
    for i, p in enumerate(d["parts"]):
        k = "%s%d_" % (prefix, i)
        paint = Paint(a[k + "pv"], a[k + "pf"], a[k + "pl"], a[k + "pp"]) if p["painted"] else None
        doc.parts.append(Part(p["name"], a[k + "v"], a[k + "f"], p["color"], paint, p["group"], p["source"],
                              p["visible"], a[k + "t"], p["metadata"]))
        q = doc.parts[-1]
        if len(q.faces) and (q.faces.min() < 0 or q.faces.max() >= len(q.vertices)) or q.color >= len(doc.palette):
            raise ImportError3MF("The project file is damaged.")
        if p.get("original"):
            q.original = _unpack({**p["original"], "palette": d["palette"]}, k + "o", a).parts[0]
    return doc


def save_project(path, doc: Document, source: Document | None, history: list[dict], settings: dict) -> None:
    arrays: dict = {}
    meta = {"format": FORMAT, "version": __version__, "history": history, "settings": settings,
            "current": _pack(doc, "c", arrays), "source": _pack(source, "s", arrays) if source else None}
    b = io.BytesIO()
    np.savez(b, **arrays)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("project.json", json.dumps(meta))
        z.writestr("arrays.npz", b.getvalue())
    _write(path, out.getvalue())


def load_project(path):
    """Returns (document, source document or None, history, settings)."""
    pkg = Package(Path(path))
    try:
        meta = json.loads(pkg.read("project.json"))
        if meta.get("format", 0) > FORMAT:
            raise ImportError3MF("This project was made by a newer version of 3MFusion.")
        with np.load(io.BytesIO(pkg.read("arrays.npz")), allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        return (_unpack(meta["current"], "c", a), _unpack(meta["source"], "s", a) if meta["source"] else None,
                meta["history"], meta["settings"])
    except (KeyError, ValueError, TypeError, IndexError) as e:
        if isinstance(e, ImportError3MF):
            raise
        raise ImportError3MF("The project file is damaged: %s" % e) from e
    finally:
        pkg.close()
