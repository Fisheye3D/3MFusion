"""The Options workspace: every option does what it says, is remembered, and can be reset."""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QCheckBox, QComboBox
from test_app import win  # noqa: F401  (a fixture)

from threemfusion.app import options_panel as op
from threemfusion.app.viewport import MICE
from threemfusion.geometry import gpu, native

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def as_before():
    yield
    op.use_cores(op.CORES)
    gpu.allow(True)


def drag(view, button, dx, dy, shift=False, ctrl=False):
    keys, pl = Qt.ShiftModifier if shift else Qt.ControlModifier if ctrl else Qt.NoModifier, view.pl
    for kind, x, y, held in ((QEvent.MouseButtonPress, 100, 100, button), (QEvent.MouseMove, 100 + dx, 100 + dy, button), (QEvent.MouseButtonRelease, 100 + dx, 100 + dy, Qt.NoButton)):
        p = QPointF(x, y)
        QApplication.sendEvent(pl, QMouseEvent(kind, p, pl.mapToGlobal(p), Qt.NoButton if kind == QEvent.MouseMove else button, held, keys))


def wheel(view, steps, x=100, y=100):
    from PySide6.QtCore import QPoint
    p = QPointF(x, y)
    QApplication.sendEvent(view.pl, QWheelEvent(p, view.pl.mapToGlobal(p), QPoint(), QPoint(0, 120 * steps), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


def camera(view):
    c = view.pl.camera
    return np.array(c.position), np.array(c.focal_point), float(np.linalg.norm(np.subtract(c.position, c.focal_point)))


def did(view, *how, **more):
    """What a drag did to the view."""
    a = camera(view)
    drag(view, *how, **more)
    b = camera(view)
    if np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]):
        return None
    return "move" if not np.allclose(a[1], b[1]) else "turn" if abs(a[2] - b[2]) < 1e-6 * a[2] else "zoom"


def test_the_mouse_does_what_each_choice_says(win):  # noqa: F811
    o, v = win.options, win.view
    for name, (_, text, table) in MICE.items():
        o.mouse.setCurrentIndex(o.mouse.findData(name))
        assert o.mouse_help.text() == text
        for button in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            for shift in (False, True):
                assert did(v, button, 40, 25, shift=shift) == table.get((button, shift)), (name, button, shift)


def test_turning_upright_moving_and_zooming(win):  # noqa: F811
    o, v = win.options, win.view
    was, up = camera(v), np.array(v.pl.camera.up)
    drag(v, Qt.LeftButton, 60, 10, ctrl=True)                       # rolls the picture, and nothing else
    assert np.allclose(camera(v)[0], was[0]) and not np.allclose(v.pl.camera.up, up)
    o.upright.setChecked(True)
    for _ in range(12):
        drag(v, Qt.LeftButton, 37, 90)
        assert np.allclose(v.pl.camera.up, (0, 0, 1)) and abs(v.view_direction()[2]) < 0.9999
    near = camera(v)[2]
    wheel(v, 1)
    assert camera(v)[2] < near
    o.reverse.setChecked(True)
    near = camera(v)[2]
    wheel(v, 1)
    assert camera(v)[2] > near
    focus = camera(v)[1]
    o.to_mouse.setChecked(True)
    wheel(v, 1)
    assert not np.allclose(camera(v)[1], focus)
    o.turn.setValue(50)
    a = v.view_direction()
    drag(v, Qt.LeftButton, 60, 0)
    half = np.degrees(np.arccos(np.clip(a @ v.view_direction(), -1, 1)))
    o.turn.setValue(100)
    a = v.view_direction()
    drag(v, Qt.LeftButton, 60, 0)
    assert np.degrees(np.arccos(np.clip(a @ v.view_direction(), -1, 1))) > 1.7 * half


def test_cores_and_graphics_card_reach_the_engine(win):  # noqa: F811
    o = win.options
    o.cores.setValue(2)
    assert native.THREADS == min(2, native.MOST)
    assert native.shared(lambda x: x * x, range(200)) == [x * x for x in range(200)]
    o.cores.setValue(1)
    assert native.THREADS == 1 and native.shared(lambda x: x + 1, range(50)) == list(range(1, 51))
    o.cores.setValue(op.CORES)
    assert native.THREADS == native.MOST and native.shared(lambda x: -x, range(300)) == [-x for x in range(300)]
    o.gpu.setChecked(False)
    assert gpu.card() is None


def test_options_are_remembered_and_reset(win):  # noqa: F811
    o, w = win.options, win
    w.set_workspace(5)
    assert w.tools.currentWidget() is o and w.pages.currentIndex() == 1
    o.theme.setCurrentIndex(o.theme.findData("light"))
    o.autosave.setCurrentIndex(o.autosave.findData(0))
    o.left_over.setChecked(False)
    o.zoom.setValue(200)
    assert not w.autosave.isActive()
    fresh = op.OptionsPanel(w)
    assert fresh.theme.currentData() == "light" and fresh.autosave.currentData() == 0 and not fresh.left_over.isChecked() and fresh.zoom.value() == 200
    w.prefs.setValue("turn_speed", "nonsense")
    assert op.read(w.prefs, "turn_speed") == 100
    o.reset()
    assert all(op.read(w.prefs, k) == d for k, d in op.DEFAULTS.items())
    assert o.theme.currentData() == "dark" and w.autosave.isActive() and w.autosave.interval() == 120_000 and o.left_over.isChecked()


def test_every_option_is_explained_and_fits_its_column(win):  # noqa: F811
    need = win.options.widget().minimumSizeHint().width()         # differs with the font of the system
    assert need <= 360 and win.tools.minimumSizeHint().width() >= need
    for c in [*win.options.findChildren(QCheckBox), *win.options.findChildren(QComboBox), *win.options.findChildren(QAbstractSpinBox)]:
        assert len(c.toolTip()) > 20
