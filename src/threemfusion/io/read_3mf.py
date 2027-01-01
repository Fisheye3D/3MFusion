"""3MF import: core spec, production paths, material colors and slicer paint."""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path

import numpy as np

from ..geometry.surface import build_paint, drop_degenerate
from ..model import Color, Document, Part, parse_hex
from .package import ImportError3MF, Package, parse_xml
from .numbers import read_list
from .paint_code import PaintCodeError, decode, expand

UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
PAINT_ATTRS = ("paint_color", "slic3rpe:mmu_segmentation")
OTHER_PAINT = {"paint_supports": "support", "paint_seam": "seam", "paint_fuzzy_skin": "fuzzy skin",
               "slic3rpe:custom_supports": "support", "slic3rpe:custom_seam": "seam"}
# Used only when a file names filaments but gives no colors for them.
FALLBACK = ["#D9D9D9", "#E4572E", "#2E86AB", "#F3A712", "#4CAF50", "#8E44AD", "#111111", "#A8763E"]
MAX_DEPTH = 32


def _local(name: str) -> str:
    return name.rsplit(":", 1)[-1]


def _attr(a: dict, name: str):
    """An attribute by local name, whatever its namespace prefix."""
    if name in a:
        return a[name]
    for k, v in a.items():
        if k.endswith(":" + name):
            return v
    return None


def parse_transform(text: str | None) -> np.ndarray:
    m = np.eye(4)
    if text:
        try:
            v = np.array([float(x) for x in text.split()])
        except ValueError as e:
            raise ImportError3MF("Invalid transform: %r" % text[:60]) from e
        if len(v) != 12 or not np.isfinite(v).all():
            raise ImportError3MF("Invalid transform: %r" % text[:60])
        m[:3, :] = v.reshape(4, 3).T
    return m


class _Object:
    def __init__(self, oid, name, pid, pindex, kind):
        self.id, self.name, self.pid, self.pindex, self.kind = oid, name, pid, pindex, kind
        self.v: list = []
        self.t: list = []
        self.props: dict[int, tuple] = {}
        self.paint: dict[int, str] = {}
        self.components: list = []


_BLOCK = re.compile(rb"<(vertices|triangles)>")
_PLAIN = {b"vertices": ((b'<vertex x="', b'" y="', b'" z="'), np.float64),
          b"triangles": ((b'<triangle v1="', b'" v2="', b'" v3="'), np.int64)}


def _lift_meshes(data: bytes, progress=lambda f: None):
    """Take the plain coordinate and index lists out of the XML, because reading
    millions of elements one by one is slow and needs gigabytes. Only lists in
    exactly the usual form are lifted. Everything else stays for the XML parser."""
    lists = []

    def lift(name, i, e):
        """The list between two places as an array, or None."""
        a = read_list(data, i, e, name)
        if a is not None:
            return a
        words, kind = _PLAIN[name]
        n = data.count(words[0], i, e)
        if n < 1000 or any(data.count(w, i, e) != n for w in words[1:]):
            return None
        body = data[i:e]
        for w in words:
            body = body.replace(w, b" ")
        body = body.replace(b'" />', b" ").replace(b'"/>', b" ")
        if body.translate(None, b"0123456789+-.eE \r\n\t"):
            return None
        try:
            a = np.fromstring(body, kind, sep=" ")
        except (ValueError, DeprecationWarning):
            return None
        return (a.reshape(-1, 3), None) if len(a) == 3 * n else None
    rest, done, at = [], 0, 0
    while m := _BLOCK.search(data, at):
        progress(m.start() / len(data))
        close = b"</%s>" % m[1]
        at = data.find(close, m.end())
        if at < 0:
            break
        a = lift(m[1], m.end(), at)
        at += len(close)
        if a is not None:
            lists.append(a)
            rest += [data[done:m.start()], b'<%s lifted="%d"/>' % (m[1], len(lists) - 1)]
            done = at
    return b"".join([*rest, data[done:]]), lists


class _ModelFile:
    """One .model XML part of the package."""

    def __init__(self, data: bytes, doc: Document, name: str, progress=lambda f: None):
        self.objects: dict[str, _Object] = {}
        self.items: list = []
        self.groups: dict[str, list] = {}       # property group id -> [(rgb, name)]
        self.metadata: dict[str, str] = {}
        self.scale = 1.0
        cur: _Object | None = None
        group: list | None = None
        meta: str | None = None
        unknown: set[str] = set()
        data, lists = _lift_meshes(data, lambda f: progress(0.6 * f))

        def meant(a):
            """The material and the paint code in the attributes of a triangle."""
            unknown.update(k for k in a if k in OTHER_PAINT)
            paint = None
            for k in PAINT_ATTRS:
                paint = a.get(k) or paint
            return (a.get("pid"), a.get("p1"), a.get("p2"), a.get("p3")) if "p1" in a or "pid" in a else None, paint

        def take(sets, rows, which):
            """The same for a whole list at once."""
            props, paint = zip(*map(meant, sets))
            for got, to in ((props, cur.props), (paint, cur.paint)):
                some = np.array([g is not None for g in got])[which]
                to.update(zip(rows[some].tolist(), map(got.__getitem__, which[some].tolist())))

        def start(tag, a):
            nonlocal cur, group, meta
            t = _local(tag)
            if t == "vertex":
                cur.v.append((a["x"], a["y"], a["z"]))
            elif t == "triangle":
                i = len(cur.t)
                cur.t.append((a["v1"], a["v2"], a["v3"]))
                if len(a) > 3:
                    props, paint = meant(a)
                    if props:
                        cur.props[i] = props
                    if paint:
                        cur.paint[i] = paint
            elif t in ("vertices", "triangles") and "lifted" in a:
                got, more = lists[int(a["lifted"])]
                setattr(cur, "v" if t == "vertices" else "t", got)
                if more:
                    take(*more)
            elif t == "object":
                cur = _Object(a["id"], a.get("name", ""), a.get("pid"), a.get("pindex"), a.get("type", "model"))
                self.objects[cur.id] = cur
            elif t == "component":
                cur.components.append((a["objectid"], _attr(a, "path"), parse_transform(a.get("transform"))))
            elif t == "item":
                self.items.append((a["objectid"], _attr(a, "path"), parse_transform(a.get("transform")),
                                   a.get("printable", "1") != "0"))
            elif t in ("basematerials", "colorgroup"):
                group = self.groups[a["id"]] = []
            elif t == "base":
                group.append((parse_hex(a.get("displaycolor", "")), a.get("name", "")))
            elif t == "color":
                if group is not None:
                    group.append((parse_hex(a.get("color", "")), ""))
            elif t in ("texture2dgroup", "compositematerials", "multiproperties"):
                group = None
                doc.note("warning", "This file uses 3MF '%s' colors, which 3MFusion does not read yet. "
                                    "Surfaces colored that way are shown in their object's color." % t)
            elif t in ("beamlattice", "slicestack", "displacementmesh", "booleans"):
                doc.note("warning", "This file uses the 3MF '%s' feature, which 3MFusion ignores." % t)
            elif t == "metadata":
                meta = a.get("name")
                if meta:
                    self.metadata[meta] = ""
            elif t == "model":
                unit = a.get("unit", "millimeter")
                if unit not in UNITS:
                    raise ImportError3MF("Unknown unit %r." % unit)
                self.scale = UNITS[unit]

        def end(tag):
            nonlocal meta
            if _local(tag) == "metadata":
                meta = None

        def text(s):
            if meta:
                self.metadata[meta] += s
        try:
            parse_xml(data, start, end, text, lambda f: progress(0.6 + 0.4 * f))
        except (KeyError, AttributeError) as e:
            raise ImportError3MF("%s is not a valid 3MF model: missing %s" % (name, e)) from e
        for k in sorted(unknown):
            doc.note("info", "The %s painting in this file is not a color, so it is not carried over." % OTHER_PAINT[k])


class _SlicerInfo:
    """Filament colors and per-object settings written by slicers."""

    def __init__(self, pkg: Package, doc: Document):
        self.colors: list = []
        self.objects: dict[str, dict] = {}      # object id -> {name, extruder, parts, volumes}
        self.plates: dict[str, list] = {}       # object id -> the plate of each of its copies: {id, name}
        self.assembled: dict[tuple, np.ndarray] = {}    # (object id, None or place in the object) -> 4x4
        self.app = ""
        self.cuts: list[str] = []               # for each object in order: the number shared by all that came from one cut, or ""
        if pkg.has("Metadata/cut_information.xml"):
            txt = pkg.read("Metadata/cut_information.xml").decode("utf-8", "replace")
            for block in re.split(r"<object\b", txt)[1:]:
                k = re.search(r'^[^>]*\bid="(\d{1,7})"[^>]*>\s*<cut_id\b[^>]*\bid="(\d{1,20})"', block)
                if k and 0 < int(k[1]) < 100_000:
                    self.cuts += [""] * (int(k[1]) - len(self.cuts))
                    self.cuts[int(k[1]) - 1] = "" if k[2] == "0" else k[2]
        if pkg.has("Metadata/project_settings.config"):
            try:
                cfg = json.loads(pkg.read("Metadata/project_settings.config").decode("utf-8", "replace"))
                self.colors = [parse_hex(c) for c in cfg.get("filament_colour", [])]
            except (ValueError, AttributeError, TypeError):
                doc.note("warning", "The slicer settings could not be read, so filament colors are guessed.")
        elif pkg.has("Metadata/Slic3r_PE.config"):
            txt = pkg.read("Metadata/Slic3r_PE.config").decode("utf-8", "replace")
            found = dict(re.findall(r"^;\s*(extruder_colour|filament_colour)\s*=\s*(.*)$", txt, re.M))
            fil = [parse_hex(c) for c in found.get("filament_colour", "").split(";")]
            ext = [parse_hex(c) for c in found.get("extruder_colour", "").split(";")]
            n = max(len(fil), len(ext))
            fil += [None] * (n - len(fil))
            ext += [None] * (n - len(ext))
            self.colors = [e or f for e, f in zip(ext, fil)]
        for name in ("Metadata/model_settings.config", "Metadata/Slic3r_PE_model.config"):
            if pkg.has(name):
                self._objects(pkg.read(name))

    def _objects(self, data: bytes):
        obj = part = plate = None

        def start(tag, a):
            nonlocal obj, part, plate
            if tag == "plate":
                plate = {"id": "", "name": ""}
            elif tag == "metadata" and plate is not None:
                k, v = a.get("key"), a.get("value", "")
                if k in ("plater_id", "plater_name"):
                    plate[k[7:]] = v
                elif k == "object_id":
                    self.plates.setdefault(v, []).append(plate)     # one entry for each copy, in order
            elif tag == "object":
                obj = self.objects[a.get("id", "")] = {"parts": {}, "volumes": []}
                part = None
            elif tag == "part" and obj is not None:
                part = obj["parts"][a.get("id", "")] = {"subtype": a.get("subtype", "normal_part")}
            elif tag == "assemble_item":
                # Bambu Studio and OrcaSlicer keep the finished model's layout here,
                # apart from where the pieces lie on the plates.
                try:
                    where = int(a["volume_id"]) if "volume_id" in a else None
                    m = parse_transform(a["transform"])
                    if a.get("instance_id", "0") == "0" and abs(np.linalg.det(m[:3, :3])) > 1e-12:
                        self.assembled[a["object_id"], where] = m
                except (KeyError, ValueError, ImportError3MF):
                    pass            # only a hint, so a damaged one is simply not used
            elif tag == "volume" and obj is not None:
                part = {"first": int(a.get("firstid", 0)), "last": int(a.get("lastid", -1)), "subtype": "normal_part"}
                obj["volumes"].append(part)
            elif tag == "metadata" and obj is not None:
                k, v = a.get("key"), a.get("value", "")
                target = obj if part is None or a.get("type") == "object" else part
                if k in ("name", "extruder") or k in ("source_offset_x", "source_offset_y", "source_offset_z") and target is part:
                    target[k] = v
                elif k == "volume_type" and v != "ModelPart":
                    target["subtype"] = "negative_part" if v == "NegativeVolume" else v
                elif k == "modifier" and v == "1":
                    target["subtype"] = "modifier"

        def end(tag):
            nonlocal obj, part, plate
            if tag == "object":
                obj = None
            elif tag == "plate":
                plate = None
            elif tag in ("part", "volume"):
                part = None
        parse_xml(data, start, end)


def _filament(info: dict | None, *fallbacks) -> int:
    for d in (info, *fallbacks):
        try:
            n = int((d or {}).get("extruder", 0))
        except ValueError:
            n = 0
        if n > 0:
            return n
    return 1


def _assembled_place(slicer: _SlicerInfo, top: str, part: str, inner: np.ndarray) -> dict:
    """Where the slicer's assembly view shows a part: "assembled" is the matrix
    from the part's own coordinates, "frame" names the parts it was laid out with."""
    out = {}
    try:
        info = slicer.objects.get(top, {}).get("parts", {}).get(part, {})
        off = [float(info["source_offset_" + a]) for a in "xyz"]
        if max(map(abs, off)) > 1e-3:
            out["source_offset"] = off      # added to the mesh, it gives the coordinates in the original file
    except (KeyError, ValueError):
        pass
    whole = slicer.assembled.get((top, None))
    parts = list(slicer.objects.get(top, {}).get("parts", {}))
    own = slicer.assembled.get((top, parts.index(part))) if part in parts else None
    if own is None:
        own = inner                         # older files only place the whole object
    else:
        out["in_object"] = own.ravel().tolist()     # before the object as a whole was moved: often the place in the original figure
    if whole is not None:
        out["assembled"] = (whole @ own).ravel().tolist()
        out["frame"] = " ".join("%.3f" % x for x in whole[:3, 3])
    return out


def hole_axes(v: np.ndarray, f: np.ndarray, most: int = 6) -> list:
    """The directions in which a connector can lie, largest flat faces first. Each is given by the middle of both of its ends."""
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    n = n[area > 1e-9] / area[area > 1e-9][:, None]
    area = area[area > 1e-9]
    found, left = [], np.ones(len(n), bool)
    while left.any() and len(found) < 400:
        k = np.flatnonzero(left)[np.argmax(area[left])]
        same = np.abs(n @ n[k]) > 0.999
        found.append((float(area[same].sum()), n[k]))
        left &= ~same
    out = []
    mid = (v.min(0) + v.max(0)) / 2
    for _, d in sorted(found, key=lambda x: -x[0])[:most]:
        h = (v - mid) @ d
        out.append(np.array([mid + h.min() * d, mid + h.max() * d]))
    return out


def _connectors(doc: Document) -> None:
    """Note on each part where the slicer's cut tool put its connector holes. Both
    halves of a cut carry the same hole, named "...-1_A" and "...-1_B"."""
    for p in doc.parts:
        own = {c.name: (np.linalg.inv(p.transform) @ c.transform).ravel().tolist() for c in doc.cutters
               if c.metadata["item"] == p.metadata["item"] and re.search(r"-\d+_[AB]$", c.name) and abs(np.linalg.det(p.transform[:3, :3])) > 1e-12}
        if own:
            p.metadata["connectors"] = own
            m = np.linalg.inv(p.transform)
            p.metadata["holes"] = {c.name: [(e @ m[:3, :3].T + m[:3, 3]).ravel().tolist() for e in hole_axes(c.vertices, c.faces)]
                                   for c in doc.cutters if c.metadata["item"] == p.metadata["item"] and c.name in own and len(c.faces) < 50_000}


def _cuts(doc: Document, cuts: list) -> None:
    """Note on each part which cut of the slicer it came from, and which ones are the loose pins that go into its holes.
    A pin has no holes, is an object of its own, and is small beside the pieces that have them."""
    alone = {}
    for p in doc.parts:
        alone[p.metadata["item"]] = alone.get(p.metadata["item"], 0) + 1
        k = p.metadata["item"]
        if isinstance(k, int) and k < len(cuts) and cuts[k]:
            p.metadata["cut"] = cuts[k]
    for cut in {p.metadata["cut"] for p in doc.parts if "cut" in p.metadata}:
        group = [p for p in doc.parts if p.metadata.get("cut") == cut]
        size = [float(np.ptp(p.vertices, axis=0).max()) for p in group]
        bodies = [n for p, n in zip(group, size) if "connectors" in p.metadata]
        for p, n in zip(group, size):
            if bodies and "connectors" not in p.metadata and alone[p.metadata["item"]] == 1 and n < 0.7 * max(bodies):
                p.metadata["dowel"] = True


PICTURE_FOLDERS = ("auxiliaries/model pictures/", "auxiliaries/profile pictures/")
COVER = "auxiliaries/.thumbnails/thumbnail_middle.png"
MAX_PICTURES, MAX_PICTURE_BYTES = 12, 20 * 1024**2


def own_pictures(pkg: Package) -> list:
    """The photos a project brings along, as (name, bytes): those of the model first, then those of the print
    profile, each once. The small cover only when there is nothing better."""
    found = [n for folder in PICTURE_FOLDERS for n in pkg.names if n.startswith(folder) and n.endswith((".png", ".jpg", ".jpeg", ".webp"))]
    out, seen = [], set()
    for n in found or [n for n in pkg.names if n == COVER]:
        if len(out) == MAX_PICTURES or pkg.names[n].file_size > MAX_PICTURE_BYTES:
            continue
        try:
            data = pkg.read(n)
        except ImportError3MF:
            continue                            # a damaged picture is no reason to refuse the model
        if data not in seen:
            seen.add(data)
            out.append((pkg.names[n].filename, data))
    return out


def picture_from(path, name: str) -> bytes:
    pkg = Package(path)
    try:
        return pkg.read(name)
    finally:
        pkg.close()


def read_3mf(path, progress=lambda f, m="": None) -> Document:
    """`progress` may raise an exception to stop the reading."""
    path = Path(path)
    doc = Document()
    pkg = Package(path)
    try:
        _read(pkg, path, doc, progress)
        doc.pictures = own_pictures(pkg)
    finally:
        pkg.close()
    if not doc.parts:
        raise ImportError3MF("No printable objects were found in %s." % path.name)
    return doc


def has_negative_parts(path) -> bool:
    """Whether the project cuts shapes out of its parts, which adds to the time an import takes."""
    try:
        pkg = Package(path)
    except (ImportError3MF, OSError, ValueError):
        return False                        # the reading itself will say what is wrong
    try:
        name = "Metadata/model_settings.config"
        return pkg.has(name) and b"negative_part" in pkg.read(name)
    except (ImportError3MF, OSError, ValueError):
        return False
    finally:
        pkg.close()


def _read(pkg: Package, path: Path, doc: Document, progress) -> None:
    root = "3D/3dmodel.model"
    if pkg.has("_rels/.rels"):
        def rel(tag, a):
            nonlocal root
            if _local(tag) == "Relationship" and a.get("Type", "").endswith("/3dmodel"):
                root = a.get("Target", root)
        parse_xml(pkg.read("_rels/.rels"), rel)
    files: dict[str, _ModelFile] = {}
    total = max(sum(i.file_size for n, i in pkg.names.items() if n.endswith(".model")), 1)
    read = built = 0.0                      # share of the bytes read, share of the objects built
    weight = 0.7                            # what reading takes of all the work

    def tell(text, more=0.0):
        progress(min(weight * (read + more) + (1 - weight) * built, 1.0), text)

    def within(f):
        """Progress inside one large painted object"""
        progress(min(weight * read + (1 - weight) * (built + f / max(len(main.items), 1)), 1.0), "Building the painted colors")

    def load(name: str) -> _ModelFile:
        key = Package.normal(name).lower()
        nonlocal read, weight
        if key not in files:
            tell("Unpacking")
            data = pkg.read(name)
            part = len(data) / total
            # Painted triangles are cut up into their colors, which takes about as long as reading them.
            weight -= 0.25 * part * min(data.count(b"paint_color=") / max(data.count(b"<triangle "), 1), 1)
            files[key] = _ModelFile(data, doc, name, lambda f: tell("Reading the shapes", part * f))
            read += part
        return files[key]

    main = load(root)
    slicer = _SlicerInfo(pkg, doc)
    doc.metadata = {k: v for k, v in main.metadata.items() if v}
    app = main.metadata.get("Application", "")
    doc.metadata["Application"] = app
    slicer_file = bool(slicer.objects or slicer.colors)
    missing_colors = False

    def filament_color(n: int) -> int:
        nonlocal missing_colors
        rgb = slicer.colors[n - 1] if n <= len(slicer.colors) else None
        if rgb is None:
            missing_colors = True
            rgb = parse_hex(FALLBACK[(n - 1) % len(FALLBACK)])
            # A made-up color must not merge with a real one or with another filament.
            while any(c.rgb == rgb and c.source != "filament %d" % n for c in doc.palette):
                rgb = (rgb[0], rgb[1], (rgb[2] + 1) % 256)
        # Filaments stay separate even when two of them share a color.
        for i, c in enumerate(doc.palette):
            if c.source == "filament %d" % n:
                return i
        doc.palette.append(Color("Filament %d" % n, rgb, "filament %d" % n))
        return len(doc.palette) - 1

    def material(mf: _ModelFile, pid, index) -> int | None:
        g = mf.groups.get(pid or "")
        try:
            rgb, name = g[int(index or 0)]
        except (TypeError, IndexError, ValueError):
            return None
        if rgb is None:
            return None
        c = doc.color_index(rgb, name, "3MF material")
        if name and doc.palette[c].name.startswith("Filament "):
            doc.palette[c].name = name
        return c

    def emit(mf: _ModelFile, o: _Object, m: np.ndarray, top: _Object, group: str):
        info = slicer.objects.get(top.id, {})
        part = info.get("parts", {}).get(o.id)
        sub = (part or {}).get("subtype", "normal_part")
        if sub not in ("normal_part", "negative_part"):
            doc.note("warning", "'%s' is a slicer helper volume (%s), not a printed part, so it was left out."
                     % ((part or {}).get("name", o.name or o.id), sub.replace("_", " ")))
            return
        if o.kind != "model" and sub != "negative_part":     # slicers store those as type "other"
            doc.note("info", "Object '%s' has type '%s', so it was left out." % (o.name or o.id, o.kind))
            return
        try:
            v = np.array(o.v, dtype=np.float64).reshape(-1, 3)
            f = np.array(o.t, dtype=np.int64).reshape(-1, 3)
        except ValueError as e:
            raise ImportError3MF("Object %s contains an invalid number." % o.id) from e
        if len(f) == 0:
            return
        if f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
            raise ImportError3MF("Object %s refers to vertices that do not exist." % o.id)
        v = (v @ m[:3, :3].T + m[:3, 3]) * mf.scale
        if np.linalg.det(m[:3, :3]) < 0:
            f = f[:, ::-1]
        if sub == "negative_part":
            doc.cutters.append(Part((part or {}).get("name") or o.name or "Negative part", v, f, group=group,
                                    transform=m.copy(), metadata={"item": item}))
            return
        place = _assembled_place(slicer, top.id, o.id, np.linalg.pinv(main.items[item][2]) @ m)
        name = (part or {}).get("name") or o.name or info.get("name") or top.name or "Object %s" % o.id
        vols = info.get("volumes") or []
        if len(vols) > 1:               # PrusaSlicer keeps several parts in one mesh
            for i, vol in enumerate(vols):
                if vol["subtype"] == "negative_part":
                    doc.cutters.append(Part(vol.get("name") or "Negative part", v, f[max(vol["first"], 0):vol["last"] + 1],
                                            group=group, metadata={"item": item}))
                    continue
                if vol["subtype"] != "normal_part":
                    doc.note("warning", "'%s' is a slicer helper volume, so it was left out." % vol.get("name", i))
                    continue
                r = np.arange(max(vol["first"], 0), min(vol["last"], len(f) - 1) + 1)
                if len(r):
                    make(mf, o, v, f, r, vol.get("name") or "%s %d" % (name, i + 1), group, m,
                         _filament(vol, info), {})
        else:
            make(mf, o, v, f, np.arange(len(f)), name, group, m, _filament(part, vols[0] if vols else None, info), place)

    def make(mf, o, v, f, rows, name, group, m, filament, place):
        obj_mat = material(mf, o.pid, o.pindex) if o.pid else None
        painted = [i for i in rows.tolist() if i in o.paint] if o.paint else []
        if slicer_file or painted or obj_mat is None and not o.props:
            base = filament_color(filament) if (slicer_file or painted) else doc.color_index(parse_hex(FALLBACK[0]), "Unpainted")
            if not slicer_file and not painted and obj_mat is not None:
                base = obj_mat
        else:
            base = obj_mat if obj_mat is not None else doc.color_index(parse_hex(FALLBACK[0]), "Unpainted")
        labels = np.full(len(f), base, np.int32)
        if o.props:
            mixed = 0
            for i, (pid, p1, p2, p3) in o.props.items():
                pick = p1
                if p2 is not None and p3 is not None and not (p1 == p2 == p3):
                    mixed += 1
                    pick = p2 if p2 == p3 else p1
                c = material(mf, pid or o.pid, pick if pick is not None else o.pindex)
                if c is not None:
                    labels[i] = c
            if mixed:
                doc.note("warning", "%d triangles of '%s' blend several vertex colors. Each was given its main color."
                         % (mixed, name))
        good = drop_degenerate(f[rows])
        paint = None
        if painted:
            bad = 0
            cache: dict[str, int] = {}
            plain = np.ones(len(f), bool)
            leaf_t, leaf_l, leaf_p = [], [], []
            color = functools.cache(filament_color)     # filaments get their place in the palette in the order they are met
            whole, cut = [], {}                         # code -> color of a triangle that is not cut up, else -1; code -> tree
            which = np.empty(len(painted), np.int64)
            for k, code in enumerate(map(o.paint.__getitem__, painted)):
                n = cache.get(code)
                if n is None:
                    n = cache[code] = len(whole)
                    try:
                        tree = decode(code)
                    except PaintCodeError:
                        tree, bad = -1, bad + 1
                    whole.append((color(tree) if tree > 0 else -1) if isinstance(tree, int) else -2)
                    if whole[-1] == -2:
                        cut[n] = tree
                        for _, s in expand(tree, np.eye(3)):
                            s and color(s)
                which[k] = n
            painted, got = np.array(painted), np.array(whole)[which]
            labels[painted[got >= 0]] = got[got >= 0]
            todo = np.flatnonzero(got == -2)
            plain[painted[todo]] = False
            for n, k in enumerate(todo.tolist()):
                if n % 20000 == 0:
                    within(0.3 * n / len(todo))
                i = int(painted[k])
                for t, s in expand(cut[int(which[k])], v[f[i]]):
                    leaf_t.append(t)
                    leaf_l.append(color(s) if s else base)
                    leaf_p.append(i)
            if bad:
                doc.note("warning", "%d paint codes in '%s' could not be understood. Those triangles use the part's "
                                    "own color." % (bad, name))
            r = rows[plain[rows] & good]
            tris = v[f[r]]
            if leaf_t:
                tris = np.concatenate([tris, np.array(leaf_t)])
            paint = build_paint(tris, np.concatenate([labels[r], np.array(leaf_l, np.int32)]),
                                np.concatenate([r, np.array(leaf_p, np.int64)]), lambda f: within(0.3 + 0.7 * f))
        elif len(np.unique(labels[rows])) > 1 or labels[rows[0]] != base:
            r = rows[good]
            paint = build_paint(v[f[r]], labels[r], r)
        g = f if len(rows) == len(f) else f[rows]
        used = np.zeros(len(v), bool)
        used[g.ravel()] = True
        idx, inv = np.flatnonzero(used), (np.cumsum(used) - 1)[g]
        doc.parts.append(Part(name=name, vertices=v[idx], faces=inv.reshape(-1, 3), color=int(base), paint=paint,
                              group=group, source=str(path), transform=m.copy(),
                              metadata={"object_id": o.id, "filament": filament, "item": item, "placed": m.ravel().tolist(), **place, **plate}))

    def walk(mf: _ModelFile, oid: str, m, top, group, depth, trail):
        o = mf.objects.get(oid)
        if o is None:
            raise ImportError3MF("The build refers to object %s, which does not exist." % oid)
        key = (id(mf), oid)
        if depth > MAX_DEPTH or key in trail:
            raise ImportError3MF("Object %s contains itself." % oid)
        if len(o.t):
            emit(mf, o, m, top or o, group)
        for cid, cpath, cm in o.components:
            walk(load(cpath) if cpath else mf, cid, m @ cm, top or o, group, depth + 1, trail | {key})

    # Known filaments go first, so that a material with the same color joins its filament.
    for n in range(1, len(slicer.colors) + 1):
        if slicer.colors[n - 1] is not None:
            filament_color(n)
    hidden = item = 0
    plate: dict = {}
    copies: dict = {}
    for item, (oid, p, m, printable) in enumerate(main.items):
        mf = load(p) if p else main
        o = mf.objects.get(oid)
        info = slicer.objects.get(oid, {})
        built = item / len(main.items)
        tell("Building '%s'" % (info.get("name") or (o.name if o else "") or "object %s" % oid))
        hidden += not printable
        at = slicer.plates.get(oid, [])[copies.get(oid, 0):][:1]
        copies[oid] = copies.get(oid, 0) + 1
        plate = {"plate": at[0]["id"], **({"plate_name": at[0]["name"]} if at[0]["name"] else {})} if at else {}
        walk(mf, oid, m, None, info.get("name") or (o.name if o else "") or "Object %s" % oid, 0, frozenset())
    _connectors(doc)
    _cuts(doc, slicer.cuts)
    used = doc.used_colors()
    used = sorted(set(used) | {p.color for p in doc.parts})
    remap = np.zeros(max(len(doc.palette), 1), np.int32)
    remap[used] = np.arange(len(used))
    doc.palette = [doc.palette[i] for i in used]
    for p in doc.parts:
        p.color = int(remap[p.color])
        if p.paint is not None:
            p.paint.labels = remap[p.paint.labels]
    if hidden:
        doc.note("info", "%d objects are marked as not printable in the source file. They were imported anyway." % hidden)
    if missing_colors:
        doc.note("warning", "This file does not say which color each filament has, so 3MFusion chose display colors. "
                            "The regions themselves are correct.")
