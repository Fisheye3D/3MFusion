"""Distances to lines, which border smoothing, the brush and the split check rely on."""
import numpy as np
import pytest

from threemfusion.geometry.nearest import LineIndex


def exact(p, s):
    a, d = s[:, 0], s[:, 1] - s[:, 0]
    q = p[:, None] - a
    t = np.clip((q * d).sum(2) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
    return np.linalg.norm(q - t[..., None] * d, axis=2).min(1)


def ring(n=400, r=10.0):
    t = np.linspace(0, 2 * np.pi, n + 1)
    x = np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1)
    return np.stack([x[:-1], x[1:]], 1)


rng = np.random.default_rng(5)
SETS = {"ring": ring(), "one point": np.zeros((1, 2, 3)), "one long line": np.array([[[0, 0, 0], [80.0, 3, 1]]]),
        "long and short": np.concatenate([ring(300, 3), rng.uniform(-40, 40, (30, 2, 3))]), "stroke": np.array([[[0, 0, 0], [5.0, 0, 0]], [[5, 0, 0], [5, 0, 0]]])}


@pytest.mark.parametrize("name", SETS)
def test_distance_to_lines_is_exact(name):
    s = SETS[name]
    p = np.concatenate([rng.uniform(-15, 15, (800, 3)), s.mean(1)[:50] + rng.normal(0, 0.05, (len(s[:50]), 3)), [[0, 0, 0]]])
    d, i, v = LineIndex(s).closest(p)
    assert np.allclose(d, exact(p, s), atol=1e-9)
    assert np.allclose(np.linalg.norm(v, axis=1), d) and ((i >= 0) & (i < len(s))).all()


def test_no_lines():
    assert (LineIndex(np.zeros((0, 2, 3))).closest(np.zeros((3, 3)))[0] == 1e9).all()
