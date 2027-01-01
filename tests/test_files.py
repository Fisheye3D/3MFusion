import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fixtures import PALETTE, painted_sphere, two_color_cube

from threemfusion.geometry.solid import diagnose
from threemfusion.geometry.surface import face_areas
from threemfusion.io.package import ImportError3MF
from threemfusion.io.project import load_project, save_project
from threemfusion.io.read_mesh import read_any
from threemfusion.io.write import write_3mf, write_each, write_stl, write_zip
from threemfusion.model import Document

DATA = Path(__file__).parent / "data"
CORE = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
TETRA = ('<mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="0" y="10" z="0"/>'
         '<vertex x="0" y="0" z="10"/></vertices><triangles><triangle v1="0" v2="2" v3="1"%s/>'
         '<triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="0" v2="3" v3="2"/></triangles></mesh>')


def package(path, model, **extra):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("3D/3dmodel.model", model)
        for k, v in extra.items():
            z.writestr(k.replace("__", "/"), v)
    return path


def color_areas(doc):
    out = {}
    for p in doc.parts:
        s = p.surface()
        for c, a in zip(s.labels, face_areas(s.vertices, s.faces)):
            h = doc.palette[c].hex
            out[h] = out.get(h, 0) + a
    return out


def test_painted_3mf_round_trip(tmp_path):
    p = painted_sphere()
    write_3mf([p], PALETTE, tmp_path / "a.3mf")
    d = read_any(tmp_path / "a.3mf")
    assert color_areas(d) == pytest.approx(color_areas(Document([p], PALETTE)), rel=1e-6)
    assert d.parts[0].name == "sphere" and not d.diagnostics
    assert np.allclose(d.parts[0].bounds(), p.bounds())


def test_file_saved_by_orcaslicer_keeps_its_paint():
    """tests/data/orca_resaved_ball.3mf: our ball, opened and saved again by OrcaSlicer."""
    d = read_any(DATA / "orca_resaved_ball.3mf")
    assert [c.hex for c in d.palette] == ["#FFFFFF", "#FF0000", "#0000FF"]
    assert np.bincount(d.parts[0].paint.labels).tolist() == [2964, 1032, 1124]
    assert diagnose(d.parts[0].vertices, d.parts[0].faces).watertight


def test_bambu_layout_with_separate_object_file(tmp_path):
    """Components in another file, a rotated build item, filament 2 as the object's own color and one painted face."""
    root = ('<model unit="millimeter" %s xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            '<metadata name="Application">BambuStudio-02.00.03.54</metadata><resources><object id="9" type="model">'
            '<components><component p:path="/3D/Objects/o.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>'
            '</components></object></resources><build><item objectid="9" transform="0 1 0 -1 0 0 0 0 1 100 50 0"/>'
            '</build></model>' % CORE)
    obj = '<model unit="millimeter" %s><resources><object id="1" type="model">%s</object></resources><build/></model>' \
          % (CORE, TETRA % ' paint_color="4"')
    cfg = ('<config><object id="9"><metadata key="name" value="Thing"/><metadata key="extruder" value="2"/>'
           '<part id="1" subtype="normal_part"><metadata key="name" value="Shell"/></part></object></config>')
    f = package(tmp_path / "b.3mf", root, **{"3D__Objects__o.model": obj, "Metadata__model_settings.config": cfg,
                "Metadata__project_settings.config": json.dumps({"filament_colour": ["#FF0000", "#00FF00FF"]})})
    d = read_any(f)
    p = d.parts[0]
    assert (p.name, p.group) == ("Shell", "Thing")
    assert color_areas(d) == pytest.approx({"#FF0000": 50, "#00FF00": 100 + np.sqrt(3) * 50})
    # Local x (5..15) becomes world y (55..65); local y (0..10) becomes world -x (90..100).
    assert np.allclose(p.bounds(), [[90, 55, 0], [100, 65, 10]])


def test_prusaslicer_paint_attribute(tmp_path):
    m = '<model unit="inch" %s xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06"><resources><object id="1">%s</object>' \
        '</resources><build><item objectid="1"/></build></model>' % (CORE, TETRA % ' slic3rpe:mmu_segmentation="8"')
    d = read_any(package(tmp_path / "p.3mf", m, **{"Metadata__Slic3r_PE.config": "; extruder_colour = #112233;#445566\n"}))
    assert set(color_areas(d)) == {"#112233", "#445566"}
    assert np.allclose(d.parts[0].bounds()[1], 254)       # inches became millimetres


def test_standard_materials_and_color_groups(tmp_path):
    m = ('<model %s xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"><resources>'
         '<basematerials id="5"><base name="Oak" displaycolor="#805020"/></basematerials>'
         '<m:colorgroup id="6"><m:color color="#00FFFF"/><m:color color="#FF00FF80"/></m:colorgroup>'
         '<object id="1" pid="5" pindex="0">%s</object></resources><build><item objectid="1"/></build></model>'
         % (CORE, TETRA % ' pid="6" p1="1"'))
    d = read_any(package(tmp_path / "m.3mf", m))
    assert color_areas(d) == pytest.approx({"#FF00FF": 50, "#805020": 100 + np.sqrt(3) * 50})
    assert d.palette[d.parts[0].color].name == "Oak"


def test_unknown_color_data_is_reported(tmp_path):
    m = '<model %s><resources><texture2dgroup id="7"/><object id="1">%s</object></resources><build><item objectid="1"/>' \
        '</build></model>' % (CORE, TETRA % ' paint_color="ZZ" paint_seam="4"')
    text = " ".join(x.message for x in read_any(package(tmp_path / "u.3mf", m)).diagnostics)
    assert "texture2dgroup" in text and "could not be understood" in text and "seam" in text


@pytest.mark.parametrize("model", [
    '<!DOCTYPE x [<!ENTITY a "b">]><model/>', "<model", '<model unit="parsec" %s/>' % CORE,
    '<model %s><resources><object id="1"><components><component objectid="1"/></components></object></resources>'
    '<build><item objectid="1"/></build></model>' % CORE,
    '<model %s><resources/><build><item objectid="4"/></build></model>' % CORE,
    '<model %s><resources><object id="1">%s</object></resources><build><item objectid="1"/></build></model>'
    % (CORE, (TETRA % "").replace('v3="3"', 'v3="99"'))])
def test_bad_files_give_a_clear_error(tmp_path, model):
    with pytest.raises(ImportError3MF):
        read_any(package(tmp_path / "x.3mf", model))


def test_zip_bomb_is_refused(tmp_path):
    with pytest.raises(ImportError3MF, match="compression"):
        read_any(package(tmp_path / "z.3mf", b"\0" * (30 * 1024**2)))


def test_not_a_zip(tmp_path):
    (tmp_path / "n.3mf").write_bytes(b"hello")
    with pytest.raises(ImportError3MF):
        read_any(tmp_path / "n.3mf")


def test_stl_and_obj(tmp_path):
    p = two_color_cube()
    write_stl(p, tmp_path / "c.stl")
    q = read_any(tmp_path / "c.stl").parts[0]
    d = diagnose(q.vertices, q.faces)
    assert d.watertight and d.volume == pytest.approx(8000)
    (tmp_path / "ascii.stl").write_text(trimesh.creation.box((1, 2, 3)).export(file_type="stl_ascii"))
    assert diagnose(*(lambda a: (a.vertices, a.faces))(read_any(tmp_path / "ascii.stl").parts[0])).volume == pytest.approx(6)
    (tmp_path / "m.mtl").write_text("newmtl a\nKd 1 0 0\nnewmtl b\nKd 0 0 1\n")
    (tmp_path / "t.obj").write_text("mtllib m.mtl\no tet\nv 0 0 0\nv 10 0 0\nv 0 10 0\nv 0 0 10\nusemtl a\nf 1 3 2\n"
                                    "usemtl b\nf 1/1 2/2 4/3\nf -3 -2 -1\nf 1 4 3\n")
    o = read_any(tmp_path / "t.obj")
    assert o.parts[0].name == "tet" and color_areas(o)["#FF0000"] == pytest.approx(50)


@pytest.mark.parametrize("assembled", [True, False])
def test_export_passes_lib3mf_strict_reading(tmp_path, assembled):
    a, b = two_color_cube(), painted_sphere(3)
    a.paint = b.paint = None
    b.color = 2
    f = tmp_path / "s.3mf"
    write_3mf([a, b], PALETTE, f, assembled=assembled)
    lib3mf = pytest.importorskip("lib3mf")          # it has no build for Linux on ARM
    m = lib3mf.get_wrapper().CreateModel()
    r = m.QueryReader("3mf")
    r.SetStrictModeActive(True)
    r.ReadFromFile(str(f))
    it, names = m.GetMeshObjects(), []
    while it.MoveNext():
        o = it.GetCurrentMeshObject()
        assert o.IsManifoldAndOriented()
        names.append(o.GetName())
    assert names == ["cube", "sphere"]
    assert m.GetBuildItems().Count() == (1 if assembled else 2)


def test_folder_export_never_overwrites(tmp_path):
    p = two_color_cube()
    p.name = 'a/b:"c"'
    first = write_each([p, p], PALETTE, tmp_path)
    second = write_each([p], PALETTE, tmp_path)
    assert len({*first, *second}) == 3 and all(x.exists() for x in first + second)
    write_zip([p, p], PALETTE, tmp_path / "z.zip")
    with zipfile.ZipFile(tmp_path / "z.zip") as z:
        assert len(z.namelist()) == 3
        assert trimesh.load(io.BytesIO(z.read(z.namelist()[0])), file_type="stl").volume == pytest.approx(8000)


def test_project_round_trip(tmp_path):
    p = painted_sphere(3)
    doc = Document([p], PALETTE, metadata={"k": "v"})
    save_project(tmp_path / "p.3mfusion", doc, doc, [{"op": "import"}], {"quality": "fine"})
    d, s, h, st = load_project(tmp_path / "p.3mfusion")
    assert np.array_equal(d.parts[0].paint.labels, p.paint.labels) and np.array_equal(s.parts[0].vertices, p.vertices)
    assert h == [{"op": "import"}] and st["quality"] == "fine" and d.metadata == {"k": "v"}
    (tmp_path / "bad.3mfusion").write_bytes(b"no")
    with pytest.raises(ImportError3MF):
        load_project(tmp_path / "bad.3mfusion")


def test_negative_part_is_cut_out_and_paint_stays(tmp_path):
    """A slicer's negative volume, such as a keyhole, stored as its own object of type "other"."""
    from threemfusion.app.operations import import_files
    cube = two_color_cube()
    block = trimesh.creation.box((4, 4, 6))
    block.apply_translation((5, 0, -10))                # 3 mm deep, in the bottom of the half with color 1

    def mesh(v, f, codes=None):
        return "<mesh><vertices>%s</vertices><triangles>%s</triangles></mesh>" % (
            "".join('<vertex x="%r" y="%r" z="%r"/>' % tuple(map(float, x)) for x in v),
            "".join('<triangle v1="%d" v2="%d" v3="%d"%s/>' % (*t, codes[i] if codes else "") for i, t in enumerate(f)))
    codes = [' paint_color="8"' if c else "" for c in cube.paint.labels]
    model = ('<model unit="millimeter" %s><resources><object id="1" type="model">%s</object><object id="2" type="other">%s</object>'
             '<object id="3" type="model"><components><component objectid="1"/><component objectid="2"/></components></object>'
             '</resources><build><item objectid="3"/></build></model>'
             % (CORE, mesh(cube.vertices, cube.faces, codes), mesh(block.vertices, block.faces)))
    cfg = ('<config><object id="3"><metadata key="extruder" value="1"/><part id="1" subtype="normal_part"/>'
           '<part id="2" subtype="negative_part"><metadata key="name" value="keyhole"/></part></object></config>')
    f = package(tmp_path / "n.3mf", model, **{"Metadata__model_settings.config": cfg,
                "Metadata__project_settings.config": json.dumps({"filament_colour": ["#FF0000", "#00FF00"]})})
    d = import_files([f], lambda *a: None, lambda: False)
    (p,), x = d.parts, diagnose(d.parts[0].vertices, d.parts[0].faces)
    assert x.watertight and x.volume == pytest.approx(8000 - 4 * 4 * 3)
    assert any("keyhole" in n.message and n.level == "info" for n in d.diagnostics)
    # The green half loses the 4 x 4 mm opening. The new walls and floor get the part's own color.
    assert color_areas(d) == pytest.approx({"#FF0000": 1200 + 4 * 4 * 3 + 16, "#00FF00": 1200 - 16})


def test_an_stl_keeps_touching_sheets_apart():
    """Two closed blocks that share an edge only: read back by place, every edge must still have two triangles."""
    import trimesh as tm
    from threemfusion.io.write import stl_bytes
    a, b = tm.creation.box((10, 10, 10)), tm.creation.box((10, 10, 10)).apply_translation((10, 10, 0))
    v, f = np.concatenate([a.vertices, b.vertices]) + 100, np.concatenate([a.faces, b.faces + len(a.vertices)])
    data = stl_bytes(v, f)
    t = np.frombuffer(data, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), len(f), 84)["v"].reshape(-1, 3)
    _, i = np.unique(t, axis=0, return_inverse=True)
    i = i.ravel().reshape(-1, 3)
    edges = np.sort(np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]]]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert np.abs(t - v[f].reshape(-1, 3)).max() < 1e-4
