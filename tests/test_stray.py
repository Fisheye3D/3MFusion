"""Color Split AI Assist: stray spots go, real details stay, and nothing of it is there unless it is switched on."""
import subprocess
import sys

import numpy as np
import pytest
import trimesh as tm
from test_app import win  # noqa: F401  (a fixture)

from threemfusion.app import operations as ops
from threemfusion.geometry import stray
from threemfusion.geometry.surface import face_areas
from threemfusion.model import Color, Paint, Part

WHITE, BLACK, RED = range(3)
RGB = [[240, 240, 235], [15, 15, 15], [200, 30, 30]]


def face():
    """A ball with an eye, a light spot in it, a striped patch, and specks along a noisy border."""
    m = tm.creation.icosphere(6, 15)
    c, rng = m.triangles_center, np.random.default_rng(4)
    clean = np.where(c[:, 2] < -4, RED, WHITE)
    eye = np.linalg.norm(c - [0, -14, 5], axis=1)
    clean[eye < 4] = BLACK
    clean[np.linalg.norm(c - [1, -13.3, 6.5], axis=1) < 0.7] = WHITE
    spoiled = clean.copy()
    near = np.flatnonzero((np.abs(c[:, 2] + 4) < 1.5) & (rng.random(len(c)) < 0.12))
    spoiled[near] = rng.integers(0, 3, len(near))
    return Paint(np.array(m.vertices), np.array(m.faces, np.int64), spoiled.astype(np.int32), np.arange(len(c))), clean


def test_specks_go_and_the_light_in_the_eye_stays():
    paint, clean = face()
    part = Part("head", paint.vertices, paint.faces, WHITE, paint)
    palette = [Color(n, tuple(c)) for n, c in zip(("white", "black", "red"), RGB)]
    o = ops.stray_spots([part], [0], palette, "normal", None, lambda *a: None, lambda: False)
    got, a = o.parts[0].paint, face_areas(paint.vertices, paint.faces)
    wrong = lambda lab: a[lab != clean].sum()
    assert wrong(got.labels) < 0.6 * wrong(paint.labels)
    eye = np.linalg.norm(paint.vertices[paint.faces].mean(1) - [0, -14, 5], axis=1) < 5
    assert (got.labels[eye] == clean[eye]).all()
    assert part.paint is paint and "spots stray" in o.notes[0]
    assert got.vertices is paint.vertices and got.faces is paint.faces


def test_only_the_chosen_colors():
    paint, _ = face()
    d, which = stray.find(paint, RGB, "normal", {BLACK})
    assert len(which) and (d.label[which] == BLACK).all()


def test_a_clean_model_has_nothing_stray():
    paint, clean = face()
    part = Part("head", paint.vertices, paint.faces, WHITE, Paint(paint.vertices, paint.faces, clean.astype(np.int32), paint.parent))
    with pytest.raises(ValueError, match="stays as it is"):
        ops.stray_spots([part], [0], [Color(n, tuple(c)) for n, c in zip("wbr", RGB)], "careful", None, lambda *a: None, lambda: False)


def test_nothing_is_loaded_while_it_is_off():
    code = "import sys; sys.path.insert(0, 'src'); import threemfusion.app.main_window, threemfusion.app.operations; print('threemfusion.geometry.stray' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip() == "False"


@pytest.mark.gui
def test_the_switch(win):  # noqa: F811
    assert not win.options.split_ai.isChecked() and win.stray_row.isHidden()
    win.options.split_ai.setChecked(True)
    assert not win.stray_row.isHidden()
    win.options.reset()
    assert win.stray_row.isHidden()
