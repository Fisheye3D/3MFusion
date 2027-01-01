"""3MF, STL and ZIP export."""
from __future__ import annotations

import io
import json
import os
import re
import zipfile
from datetime import date
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from .. import __version__
from ..model import Color, Document, Part
from .paint_code import encode

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


def safe_name(name: str, used: set[str]) -> str:
    """A file name that is valid on every system and not yet in `used`."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:100] or "part"
    if s.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *("COM%d" % i for i in range(1, 10)),
                                   *("LPT%d" % i for i in range(1, 10))}:
        s = "_" + s
    base, n = s, 2
    while s.lower() in used:
        s, n = "%s (%d)" % (base, n), n + 1
    used.add(s.lower())
    return s


def _apart(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The corners as an STL stores them, no two of them alike. An STL has no numbers for its corners, so a slicer joins
    those in the same place. Where two sheets of a closed part touch, or a corner was rounded onto the next one, that
    tears the surface. Such corners are kept apart by the smallest step the format knows, about 0.00001 mm."""
    w = v.astype("<f4")
    if not len(f):
        return w
    n = len(v)
    a, b = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]).astype(np.int64), np.concatenate([f[:, 1], f[:, 2], f[:, 0]]).astype(np.int64)
    if not np.array_equal(np.sort(a * n + b), np.sort(b * n + a)):
        return w                                # an open mesh, or one that leaves the joining to the reader
    used = np.unique(f)
    for turn in range(60):
        order = used[np.lexsort(w[used].T)]
        same = order[1:][(w[order[1:]] == w[order[:-1]]).all(1)]
        if not len(same):
            break
        k = (turn // 2) % 3
        w[same, k] = np.nextafter(w[same, k], np.float32(np.inf if turn % 2 else -np.inf))
    return w


def stl_bytes(v: np.ndarray, f: np.ndarray, title: str = "") -> bytes:
    t = _apart(v, f)[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(f), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, t
    head = ("3MFusion " + title).encode("ascii", "replace")[:80].ljust(80, b" ")
    return head + np.uint32(len(f)).tobytes() + rec.tobytes()


def _write(path, data: bytes) -> None:
    """Write beside the target first, so a failure never leaves a broken file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_stl(part: Part, path) -> None:
    _write(path, stl_bytes(part.vertices, part.faces, part.name))


def _mesh_xml(v, f, tri_attrs=None) -> str:
    out = ["   <mesh>\n    <vertices>\n"]
    out.append("".join('     <vertex x="%.9g" y="%.9g" z="%.9g"/>\n' % tuple(p) for p in v.tolist()))
    out.append("    </vertices>\n    <triangles>\n")
    if tri_attrs is None:
        out.append("".join('     <triangle v1="%d" v2="%d" v3="%d"/>\n' % tuple(t) for t in f.tolist()))
    else:
        out.append("".join('     <triangle v1="%d" v2="%d" v3="%d"%s/>\n' % (*t, a) for t, a in zip(f.tolist(), tri_attrs)))
    out.append("    </triangles>\n   </mesh>\n")
    return "".join(out)


def bytes_3mf(parts: list[Part], palette: list[Color], title: str = "", assembled: bool = True) -> tuple[bytes, list[str]]:
    """Build a 3MF. Returns the file and notes on what it does not carry.

    `assembled` keeps all parts under one parent object, so a slicer moves them
    together. Otherwise each part is its own object. Positions are the same.
    """
    if not parts:
        raise ValueError("There are no parts to export.")
    notes = []
    used = sorted({c for p in parts for c in p.used_colors()})
    slot = {c: i for i, c in enumerate(used)}
    x = ['<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="%s">\n' % CORE,
         ' <metadata name="Title">%s</metadata>\n' % quoteattr(title or "3MFusion export")[1:-1],
         ' <metadata name="Application">3MFusion-%s</metadata>\n' % __version__,
         ' <metadata name="CreationDate">%s</metadata>\n' % date.today().isoformat(),
         ' <resources>\n  <basematerials id="1">\n']
    for c in used:
        x.append('   <base name=%s displaycolor="%sFF"/>\n' % (quoteattr(palette[c].name), palette[c].hex))
    x.append("  </basematerials>\n")
    ids = []
    for i, p in enumerate(parts):
        oid = i + 2
        ids.append(oid)
        x.append('  <object id="%d" type="model" name=%s pid="1" pindex="%d">\n' % (oid, quoteattr(p.name), slot[p.color] if p.color in slot else 0))
        if p.paint is None:
            x.append(_mesh_xml(p.vertices, p.faces))
        else:
            # Paint is written twice: as standard 3MF materials and as slicer paint.
            attr = {c: ' pid="1" p1="%d" paint_color="%s"' % (slot[c], encode(slot[c] + 1)) for c in p.used_colors()}
            attr[p.color] = ""
            x.append(_mesh_xml(p.paint.vertices, p.paint.faces, [attr[c] for c in p.paint.labels.tolist()]))
        x.append("  </object>\n")
    parent = len(parts) + 2
    if assembled:
        x.append('  <object id="%d" type="model" name=%s>\n   <components>\n' % (parent, quoteattr(title or "Assembly")))
        x += ['    <component objectid="%d"/>\n' % i for i in ids]
        x.append("   </components>\n  </object>\n")
    build = [parent] if assembled else ids
    x.append(" </resources>\n <build>\n")
    x += ['  <item objectid="%d"/>\n' % i for i in build]
    x.append(" </build>\n</model>\n")

    def extruder(p):
        return slot.get(p.color, 0) + 1
    m = ['<?xml version="1.0" encoding="UTF-8"?>\n<config>\n']
    groups = [(parent, title or "Assembly", list(zip(ids, parts)))] if assembled else \
        [(i, p.name, [(i, p)]) for i, p in zip(ids, parts)]
    for oid, name, items in groups:
        m.append('  <object id="%d">\n    <metadata key="name" value=%s/>\n    <metadata key="extruder" value="%d"/>\n'
                 % (oid, quoteattr(name), extruder(items[0][1])))
        for pid, p in items:
            m.append('    <part id="%d" subtype="normal_part">\n      <metadata key="name" value=%s/>\n'
                     '      <metadata key="extruder" value="%d"/>\n    </part>\n' % (pid, quoteattr(p.name), extruder(p)))
        m.append("  </object>\n")
    m.append("</config>\n")
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                               ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                               ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
                               ' <Default Extension="config" ContentType="text/plain"/>\n</Types>\n',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                       ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>\n',
        "3D/3dmodel.model": "".join(x),
        "Metadata/model_settings.config": "".join(m),
        "Metadata/project_settings.config": json.dumps({"filament_colour": [palette[c].hex for c in used]}, indent=1),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name, data in files.items():
            z.writestr(name, data)
    if len(used) > 32:
        notes.append("This project has %d colors. Slicers support at most 32 filaments." % len(used))
    return buf.getvalue(), notes


def write_3mf(parts, palette, path, title: str = "", assembled: bool = True) -> list[str]:
    data, notes = bytes_3mf(parts, palette, title or Path(path).stem, assembled)
    _write(path, data)
    return notes


def write_each(parts: list[Part], palette, folder, kind: str = "stl") -> list[Path]:
    """One file per part. Returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    used = {p.stem.lower() for p in folder.glob("*." + kind)}       # never overwrite
    out = []
    for p in parts:
        path = folder / (safe_name(p.name, used) + "." + kind)
        if kind == "stl":
            write_stl(p, path)
        else:
            write_3mf([p], palette, path, p.name, assembled=False)
        out.append(path)
    return out


def write_zip(parts: list[Part], palette, path, kind: str = "stl") -> None:
    buf, used = io.BytesIO(), set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        lines = ["File, color"]
        for p in parts:
            name = safe_name(p.name, used) + "." + kind
            data = stl_bytes(p.vertices, p.faces, p.name) if kind == "stl" else bytes_3mf([p], palette, p.name, False)[0]
            z.writestr(name, data)
            lines.append("%s, %s" % (name, palette[p.color].hex))
        z.writestr("colors.csv", "\n".join(lines) + "\n")
    _write(path, buf.getvalue())


def lost_metadata(doc: Document) -> list[str]:
    """What the source file held that an export does not carry over."""
    out = []
    if doc.metadata.get("Application", "").startswith(("Bambu", "Orca")) or \
            any(c.source.startswith("filament") for c in doc.palette):
        out.append("Print settings, filament profiles, plates and thumbnails from the source project are not exported. "
                   "Choose them again in your slicer.")
    return out
