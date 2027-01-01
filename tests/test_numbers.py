"""The quick way to read long lists of numbers gives exactly what Python's own reading gives, or declines."""
import numpy as np
import pytest

from threemfusion.io.numbers import read_list


def listed(rows, form='<vertex x="%s" y="%s" z="%s"/>', gap="\n   "):
    return (gap + gap.join(form % tuple(r) for r in rows) + gap).encode()


@pytest.mark.parametrize("form", ["%.9g", "%.6f", "%.4e", "%r", "%d"])
def test_every_number_is_the_same_to_the_last_bit(form):
    x = np.random.default_rng(1).normal(scale=120, size=(5000, 3))
    if form == "%r":
        x = x.astype(np.float32).astype(float).round(7)
    text = [[form % float(c) for c in r] for r in x]
    data = b"before" + listed(text) + b"after"
    a = read_list(data, 6, len(data) - 5, b"vertices")[0]
    assert a is not None and np.array_equal(a, [[float(c) for c in r] for r in text])


def test_triangles_and_a_space_before_the_end():
    t = np.random.default_rng(2).integers(0, 3_000_000, (400_000, 3))
    data = listed(t, '<triangle v1="%d" v2="%d" v3="%d" />', "\r\n\t")
    a, more = read_list(data, 0, len(data), b"triangles")
    assert more is None
    assert a.dtype == np.int64 and np.array_equal(a, t)


@pytest.mark.parametrize("odd", ['<vertex x="1" y="2" z="3" paint="4"/>', '<vertex x="1" y="" z="3"/>', '<vertex x="nan" y="2" z="3"/>',
                                 '<vertex x="1" y="2" z="0.12345678901234567890123"/>', '<vertex x="1" y="2" z="1e-40"/>', "<!-- x -->", '<vertex x="1" y="2" z="3"'])
def test_anything_unusual_is_left_to_the_slow_way(odd):
    data = listed(np.ones((2000, 3))) + odd.encode()
    assert read_list(data, 0, len(data), b"vertices") is None


def test_attributes_of_triangles_are_sorted_out():
    r = np.random.default_rng(3)
    t, kind = r.integers(0, 90_000, (150_000, 3)), r.integers(0, 4, 150_000)
    tails = ["", ' paint_color="1C"', '  pid="5"\n p1="2" ', ' paint_color="4/8" paint_supports="4"']
    body = [b'<triangle v1="%d" v2="%d" v3="%d"%s/>' % (*x, tails[k].encode()) for x, k in zip(t.tolist(), kind)]
    data = b"\n ".join(body)
    a, (sets, rows, which) = read_list(data, 0, len(data), b"triangles")
    want = [None, {"paint_color": "1C"}, {"pid": "5", "p1": "2"}, {"paint_color": "4/8", "paint_supports": "4"}]
    assert np.array_equal(a, t) and np.array_equal(rows, np.flatnonzero(kind))
    assert all(sets[w] == want[kind[i]] for i, w in zip(rows, which))


@pytest.mark.parametrize("tail", [' a="1" a="2"', " a=1", ' a="&lt;"', ' a="1"b="2"', " a='1'", ' a="\u00e9"', ' v1="3"', ' "'])
def test_odd_attributes_are_left_to_the_slow_way(tail):
    data = (listed(np.ones((2000, 3)), '<triangle v1="%d" v2="%d" v3="%d"/>').decode() + '<triangle v1="1" v2="2" v3="3"%s/>' % tail).encode()
    assert read_list(data, 0, len(data), b"triangles") is None


def test_a_painted_file_reads_the_same_both_ways(tmp_path, monkeypatch):
    """Whole and cut up paint, materials and colors, read in compiled code and by the XML parser."""
    import trimesh
    from test_files import CORE, package

    from threemfusion.io import read_3mf as r
    from threemfusion.io.paint_code import PaintCodeError, decode
    rng, codes = np.random.default_rng(4), []
    while len(codes) < 40:                                          # codes of triangles that are cut up
        c = "".join(rng.choice(list("0123456789ABCDEF"), rng.integers(2, 12)))
        try:
            if not isinstance(decode(c), int):
                codes.append(c)
        except PaintCodeError:
            pass
    m = trimesh.creation.icosphere(subdivisions=4, radius=20)
    tails = ["", ' paint_color="4"', ' paint_color="8"', ' paint_color="1C"', ' paint_color="ZZ"', ' pid="7" p1="1"', ' pid="7" p1="0" p2="1" p3="1"', *(' paint_color="%s" paint_seam="4"' % c for c in codes)]
    which = rng.integers(0, len(tails), len(m.faces))
    xml = '<model unit="millimeter" %s><resources><basematerials id="7"><base name="a" displaycolor="#112233"/><base name="b" displaycolor="#FF0000"/></basematerials>' % CORE
    xml += '<object id="1" type="model"><mesh><vertices>%s</vertices><triangles>%s</triangles></mesh></object></resources><build><item objectid="1"/></build></model>' % (
        "".join('<vertex x="%r" y="%r" z="%r"/>' % tuple(map(float, v)) for v in m.vertices),
        "".join('<triangle v1="%d" v2="%d" v3="%d"%s/>' % (*f, tails[k]) for f, k in zip(m.faces.tolist(), which)))
    f = package(tmp_path / "a.3mf", xml)
    quick = r.read_3mf(f)
    monkeypatch.setattr(r, "read_list", lambda *a: None)
    slow = r.read_3mf(f)
    a, b = quick.parts[0], slow.parts[0]
    assert [c.rgb for c in quick.palette] == [c.rgb for c in slow.palette] and quick.diagnostics == slow.diagnostics and len(quick.diagnostics) > 1
    assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces) and a.color == b.color
    for k in ("vertices", "faces", "labels", "parent"):
        assert np.array_equal(getattr(a.paint, k), getattr(b.paint, k))
