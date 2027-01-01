"""What the slicer notes about its own cuts: which halves and which loose pins belong together, and where."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from threemfusion.geometry import assemble as asm
from threemfusion.io.read_3mf import _cuts, hole_axes
from threemfusion.model import Part


def _pose(seed):
    m = np.eye(4)
    m[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    m[:3, 3] = np.random.default_rng(seed).uniform(-80, 80, 3)
    return m


def _cylinder(r, low, high, tilt):
    c = trimesh.creation.cylinder(r, high - low, sections=40)
    c.apply_translation((0, 0, (low + high) / 2))
    c.apply_transform(tilt)
    return c


def _put(mesh, pose, name, item, **more):
    v = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    return Part(name, v, np.asarray(mesh.faces), source="one.3mf", transform=pose, metadata={"item": item, **more})


def _cut(number, size, seed, item):
    """Two plain blocks cut flat, with a pin of 8 mm in two half holes. The hole's frame is turned, as slicers leave it."""
    tilt = np.eye(4)
    tilt[:3, :3] = Rotation.from_euler("x", 90 * 0).as_matrix()
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("xyz", (35, 0, 20), degrees=True).as_matrix()
    low, high = trimesh.creation.box((size, size, 20)), trimesh.creation.box((size, size, 20))
    low.apply_translation((3, 2, -10))
    high.apply_translation((3, 2, 10))
    holes = {"A": _cylinder(3.1, -4.1, 0, tilt), "B": _cylinder(3.1, 0, 4.1, tilt)}
    out = []
    for body, side in ((low, "A"), (high, "B")):
        pose = _pose(seed + (side == "B"))
        hole = holes[side]
        whole = trimesh.boolean.difference([body, hole], engine="manifold")
        at = np.eye(4)
        at[:3, 3] = (hole.vertices.min(0) + hole.vertices.max(0)) / 2
        name = "Connector-1_" + side
        out.append(_put(whole, pose, "half " + side, item, cut=number, connectors={name: (at @ frame).ravel().tolist()},
                        holes={name: [e.ravel().tolist() for e in hole_axes(hole.vertices, np.asarray(hole.faces))]}))
        item += 1
    return out + [_put(_cylinder(3, -4, 4, tilt), _pose(seed + 2), "pin", item, cut=number, dowel=True)]


@pytest.mark.parametrize("seed", [1, 5])
def test_halves_and_pin_go_where_the_record_says(seed):
    parts = _cut("77", 40, seed, 0) + _cut("78", 40, seed + 10, 3)      # equal cuts: only the number tells them apart
    r = asm.assemble(parts, list(range(6)), False, True)
    for a, b, pin in ((0, 1, 2), (3, 4, 5)):
        back = [np.linalg.inv(parts[k].transform) @ np.linalg.inv(r.placements[k].matrix) for k in (a, b, pin)]
        assert r.placements[a].group == r.placements[b].group == r.placements[pin].group
        assert np.allclose(back[1], back[0], atol=0.15) or np.allclose(np.linalg.inv(back[1]) @ back[0], np.eye(4), atol=0.15)
        for k in (a, b, pin):
            assert r.placements[k].basis == asm.CONNECTOR
        m = np.linalg.inv(r.placements[a].matrix @ parts[a].transform) @ r.placements[pin].matrix @ parts[pin].transform
        assert np.linalg.norm(m[:3, 3]) < 0.3 and abs(m[2, 2]) > 0.999     # in the middle of the cut and along the hole


def test_a_record_that_the_surfaces_contradict_is_not_used():
    parts = _cut("77", 40, 1, 0)
    other = _cut("77", 40, 20, 0)[1]
    other.metadata["holes"] = {k: [(np.reshape(e, (2, 3)) + (0, 0, 9)).ravel().tolist() for e in v] for k, v in other.metadata["holes"].items()}
    m = np.reshape(other.metadata["connectors"]["Connector-1_B"], (4, 4)).copy()
    m[:3, 3] += (0, 0, 9)                       # a hole that is noted outside of its own part
    other.metadata["connectors"]["Connector-1_B"] = m.ravel().tolist()
    pieces = asm._Pieces([parts[0], other])
    assert asm._cut_halves([parts[0], other], [0, 1], pieces, lambda: False) == []


def test_pins_of_a_cut_are_told_from_its_pieces():
    big, small = trimesh.creation.box((40, 40, 20)), trimesh.creation.cylinder(3, 8)
    parts = [_put(big, np.eye(4), "a", 0, connectors={"Connector-1_A": []}), _put(big, np.eye(4), "b", 1, connectors={"Connector-1_B": []}),
             _put(small, np.eye(4), "pin", 2), _put(small, np.eye(4), "loose", 3)]
    _cuts(SimpleNamespace(parts=parts), ["5", "5", "5", ""])
    assert [p.metadata.get("cut") for p in parts] == ["5", "5", "5", None]
    assert [bool(p.metadata.get("dowel")) for p in parts] == [False, False, True, False]
