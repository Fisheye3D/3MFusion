"""Original test models, all made by code. Sizes are in mm."""
import numpy as np
import trimesh

from threemfusion.geometry.surface import build_paint
from threemfusion.io.paint_code import expand
from threemfusion.model import Color, Paint, Part

PALETTE = [Color("White", (255, 255, 255)), Color("Red", (220, 30, 30)), Color("Blue", (30, 60, 220)),
           Color("Green", (30, 160, 70))]


def part(mesh, labels, name="part"):
    v, f = np.array(mesh.vertices, float), np.array(mesh.faces, np.int64)
    return Part(name, v, f, 0, Paint(v, f, np.asarray(labels, np.int32), np.arange(len(f))), name)


def two_color_cube():
    m = trimesh.creation.box((20, 20, 20)).subdivide().subdivide()
    return part(m, m.triangles_center[:, 0] > 0, "cube")


def painted_sphere(sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=15)
    c = m.triangles_center
    return part(m, np.where(c[:, 2] > 9, 1, np.where(c[:, 0] > 8, 2, 0)), "sphere")


def mechanical():
    """A gear blank with a painted bore ring and painted teeth tips."""
    import manifold3d as m3
    from threemfusion.geometry.solid import to_arrays
    s = m3.Manifold.cylinder(8, 14, 14, 96)
    for k in range(8):
        s += m3.Manifold.cube((8, 5, 8), False).translate((11, -2.5, 0)).rotate((0, 0, 45 * k))
    s -= m3.Manifold.cylinder(20, 4, 4, 64, True)
    v, f = to_arrays(s.refine_to_length(2.0))
    m = trimesh.Trimesh(v, f, process=False)
    r = np.linalg.norm(m.triangles_center[:, :2], axis=1)
    return part(m, np.where(r > 15, 1, np.where(r < 6.5, 2, 0)), "gear")


def islands():
    m = trimesh.creation.icosphere(subdivisions=5, radius=15)
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    near = (m.triangles_center / 15 @ dirs.T).max(1) > np.cos(0.25)
    return part(m, near, "islands")


def curved():
    """A torus painted in a twisting band of four colors."""
    m = trimesh.creation.torus(14, 5, major_sections=96, minor_sections=48)
    c = m.triangles_center
    a = np.arctan2(c[:, 1], c[:, 0])
    b = np.arctan2(c[:, 2], np.linalg.norm(c[:, :2], axis=1) - 14)
    return part(m, ((b + a) % (2 * np.pi) / (np.pi / 2)).astype(int) % 4, "torus")


def tiny_region():
    m = trimesh.creation.icosphere(subdivisions=5, radius=10)
    lab = np.zeros(len(m.faces), int)
    lab[np.argmax(m.triangles_center[:, 2])] = 1            # one triangle, about 0.1 mm²
    lab[m.triangles_center[:, 0] > 7] = 2
    return part(m, lab, "tiny")


def open_box():
    m = trimesh.creation.box((10, 10, 10))
    return np.array(m.vertices), np.array(m.faces)[m.face_normals[:, 0] < 0.5]      # no +X side


def fin_box():
    """A closed box with a loose triangle standing on one edge."""
    m = trimesh.creation.box((10, 10, 10))
    v, f = np.array(m.vertices), np.array(m.faces)
    return np.concatenate([v, [[0, 0, 20.0]]]), np.concatenate([f, [[f[0, 0], f[0, 1], len(v)]]])


def painted_with_codes(trees, mesh):
    """Paint a mesh with slicer paint trees and return the part."""
    t, lab, par = [], [], []
    tri = np.array(mesh.triangles)
    for i in range(len(tri)):
        for q, s in expand(trees.get(i, 0), tri[i]):
            t.append(q), lab.append(s), par.append(i)
    v, f = np.array(mesh.vertices), np.array(mesh.faces)
    return Part("coded", v, f, 0, build_paint(np.array(t), np.array(lab), np.array(par)))
