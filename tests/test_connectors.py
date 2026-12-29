import numpy as np
import pytest
import trimesh
from fixtures import PALETTE, painted_sphere, part, two_color_cube

from threemfusion.geometry.connectors import PinSettings, add_pins, test_coupon as coupon
from threemfusion.geometry.partition import SplitSettings, split_part
from threemfusion.geometry.plane_cut import cut_plane
from threemfusion.geometry.solid import from_arrays
from threemfusion.geometry.validate import check_part


def solid(p):
    return from_arrays(p.vertices, p.faces)


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("gap", [0.0, 0.3])
def test_pins_fit_their_sockets(square, gap):
    r = split_part(two_color_cube(), PALETTE, SplitSettings(resolution=0.5, clearance=gap))
    a, b = r.parts
    st = PinSettings(2, 4, 5, 0.3, square=square)
    q = add_pins(a, b, st)
    assert len(q.positions) == 2 and check_part(q.male.vertices, q.male.faces).ok and check_part(q.female.vertices, q.female.faces).ok
    assert (solid(q.male) ^ solid(q.female)).volume() < 1e-2
    area = 16 if square else np.pi * 4
    assert solid(q.male).volume() - solid(a).volume() == pytest.approx(2 * area * (5 + gap / 2), rel=0.08)
    # Side play is half the clearance all round: a small sideways push is free, a larger one collides.
    side = np.cross(q.axis, [0, 0, 1])
    pin = solid(q.male) - solid(a)
    assert (pin.translate(tuple(side * 0.12)) ^ solid(q.female)).volume() < 1e-2
    assert (pin.translate(tuple(side * 0.30)) ^ solid(q.female)).volume() > 0.1


def test_pins_stay_inside_the_model():
    p = painted_sphere()
    p.paint = None
    (a, b), whole, _ = cut_plane(p, (0, 0, 1), 3.0)
    q = add_pins(a, b, PinSettings(3, 3, 5, 0.2))
    both = solid(q.male) + solid(q.female)
    assert len(q.positions) == 3 and (both - whole).volume() < 1e-3


def test_thin_parts_are_refused():
    m = trimesh.creation.box((20, 20, 3))
    (a, b), _, _ = cut_plane(part(m, np.zeros(12)), (0, 0, 1), 0)
    with pytest.raises(ValueError, match="thick enough"):
        add_pins(a, b, PinSettings(1, 4, 5))
    b = b.moved(np.array([[1, 0, 0, 50], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    with pytest.raises(ValueError, match="no mating"):
        add_pins(a, b, PinSettings(1, 1, 1))


def test_fit_coupon_is_printable():
    for p in coupon(PinSettings()):
        assert check_part(p.vertices, p.faces).ok


def test_plane_cut_volumes_and_paint():
    p = two_color_cube()
    parts, whole, solids = cut_plane(p, (0, 0, 1), 4)
    assert sorted(solid(x).volume() for x in parts) == pytest.approx([2400, 5600])
    assert all(set(x.used_colors()) == {0, 1} for x in parts)
    n = np.array([1, 1, 0]) / np.sqrt(2)
    assert [solid(x).volume() for x in cut_plane(p, n, 0, "above")[0]] == pytest.approx([4000])
    with pytest.raises(ValueError):
        cut_plane(p, (0, 0, 1), 50)
