"""The graphics card only saves time: without it, or when it fails, the processor finds the same places."""
import numpy as np
import pytest
import trimesh

from threemfusion.geometry import contact, gpu
from threemfusion.geometry.register import Piece, Shape


@pytest.fixture(autouse=True)
def again():
    """Every test looks for the card anew."""
    before = list(gpu._card)
    gpu._card.clear()
    yield
    gpu._card[:] = before


def pair():
    block = trimesh.creation.box((30, 24, 20))
    hole = trimesh.creation.box((8, 6, 10))
    hole.apply_translation((5, 3, 8))
    peg = trimesh.creation.box((7.8, 5.8, 16))
    block = trimesh.boolean.difference([block, hole], engine="manifold")
    return [Shape([Piece(np.asarray(m.vertices, float), np.asarray(m.faces))], [np.eye(4)]) for m in (block, peg)]


def seated(m):
    """Whether the peg is in the hole: its axis upright, and its middle over that of the hole."""
    return abs(m[2, 2]) > 0.99 and np.hypot(m[0, 3] - 5, m[1, 3] - 3) < 0.6


def test_without_a_card_the_processor_does_it(monkeypatch):
    monkeypatch.setenv("THREEMFUSION_GPU", "0")
    assert gpu.card() is None
    _, poses = contact.places(*pair())
    assert any(seated(m) for m in poses[:5])


def test_a_card_that_fails_is_given_up_and_the_processor_goes_on(monkeypatch):
    if not gpu.card():
        pytest.skip("no graphics card here")
    real = contact.search

    def broken(fixed, moving, field, grid, **more):
        if grid is not None:
            raise RuntimeError("device lost")
        return real(fixed, moving, field, grid, **more)
    monkeypatch.setattr(contact, "search", broken)
    _, poses = contact.places(*pair())
    assert any(seated(m) for m in poses[:5]) and gpu.card() is None


def test_the_card_finds_the_same_best_place(monkeypatch):
    if not gpu.card():
        pytest.skip("no graphics card here")
    a, b = pair()
    score, poses = contact.places(a, b)
    monkeypatch.setenv("THREEMFUSION_GPU", "0")
    gpu._card.clear()
    a, b = pair()
    score2, poses2 = contact.places(a, b)
    assert any(seated(m) for m in poses[:5]) and abs(score[0] / score2[0] - 1) < 0.02
