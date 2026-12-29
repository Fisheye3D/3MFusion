"""Flat cuts whose edges were smoothed: only the shape of the faces, seen from above, tells how they belong together."""
import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from threemfusion.geometry import flats
from threemfusion.geometry.register import Piece, Shape


def _halves():
    a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    r = 20 + 3 * np.sin(a) + 2.5 * np.cos(2 * a + 0.4) + 1.5 * np.sin(3 * a + 1)
    outline = m3.CrossSection([np.c_[r * np.cos(a), r * np.sin(a)]])
    # Both ends taper away from the cut, so only the cut faces have the same shape.
    low, top = (trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], m.tri_verts) for m in (
        outline.mirror([0, 1]).extrude(15, scale_top=(0.6, 0.6)).rotate([180, 0, 0]).to_mesh(), outline.extrude(9, scale_top=(0.7, 0.7)).to_mesh()))
    return low, top


def _shape(mesh):
    return Shape([Piece(np.array(mesh.vertices), np.array(mesh.faces))])


def test_two_flat_faces_are_matched_by_their_shape():
    low, top = _halves()
    away = np.eye(4)
    away[:3, :3], away[:3, 3] = Rotation.from_euler("xyz", [40, 75, 200], degrees=True).as_matrix(), [70, -30, 12]
    top.apply_transform(away)
    found = flats.matches(_shape(low), _shape(top))
    assert found and found[0][0] > 0.9
    error = np.linalg.norm(trimesh.transform_points(top.vertices, found[0][1]) - trimesh.transform_points(top.vertices, np.linalg.inv(away)), axis=1)
    assert error.max() < 1.0            # a start for the exact fit, not the end of it


def test_a_wavy_cut_is_no_flat_face():
    x, y = np.meshgrid(np.linspace(-20, 20, 81), np.linspace(-20, 20, 81), indexing="ij")
    top = np.c_[x.ravel(), y.ravel(), (1.6 * np.sin(x / 2.2) * np.cos(y / 2.7)).ravel()]
    i = np.arange(81 * 81).reshape(81, 81)
    f = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]])
    low = trimesh.creation.box([40, 40, 10])
    low.apply_translation([0, 0, -8])
    sheet = trimesh.util.concatenate([trimesh.Trimesh(top, f, process=False), low])
    assert all(abs(n[2]) < 0.99 or c[2] < -2 for _, n, c in flats.faces(_shape(sheet)))
