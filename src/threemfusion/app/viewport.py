"""The 3D view. It draws what it is told and reports clicks; it changes no data."""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from ..geometry.nearest import SurfaceIndex
from ..model import Color, Part


# What dragging does: (name, explanation, {(button, with Shift): action})
_L, _M, _R = Qt.LeftButton, Qt.MiddleButton, Qt.RightButton
MICE = {
    "3mfusion": ("3MFusion", "Left button: turn. Middle button, or Shift and left button: move. Right button: zoom.",
                 {(_L, False): "turn", (_L, True): "move", (_M, False): "move", (_M, True): "move", (_R, False): "zoom", (_R, True): "zoom"}),
    "slicer": ("Like Bambu and Orca", "Left button: turn. Right or middle button: move. Wheel: zoom.",
               {(_L, False): "turn", (_L, True): "move", (_M, False): "move", (_M, True): "move", (_R, False): "move", (_R, True): "move"}),
    "swapped": ("Left moves, right turns", "Left or middle button: move. Right button: turn. Wheel: zoom.",
                {(_L, False): "move", (_L, True): "move", (_M, False): "move", (_M, True): "move", (_R, False): "turn", (_R, True): "turn"}),
    "blender": ("Like Blender", "Middle button: turn. Shift and middle button: move. Right button: zoom. The left button only selects.",
                {(_M, False): "turn", (_M, True): "move", (_R, False): "zoom", (_R, True): "zoom"}),
}


class Viewport(QWidget):
    clicked = Signal(int, int, object, bool)        # part, surface face, point, extend selection
    clicked_empty = Signal()
    stroke = Signal(int, object, object)            # part, points (n,3), view direction

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.pl = QtInteractor(self, auto_update=False)
        self.pl.reset_key_events()
        lay.addWidget(self.pl)
        self.pl.installEventFilter(self)
        self.parts: list[Part] = []
        self.actors: list = []
        self.index: dict[int, SurfaceIndex] = {}
        self.offsets: list[np.ndarray] = []
        self.explode = 0.0
        self.solid: set | None = None           # rows drawn solid while the others are ghosts; None = all solid
        self.shift: dict[int, np.ndarray] = {}  # row -> extra offset on screen, to show a way in
        self.brush = False
        self.through: set = set()               # rows that clicks pass through
        self.mouse, self.upright, self.wheel_reversed, self.zoom_to_mouse, self.turn_speed, self.zoom_speed = "3mfusion", False, False, False, 1.0, 1.0
        self._drag = None                       # [button, what it does, last place of the mouse]
        self._press = None
        self._path: list = []
        self._brush_part = -1
        self.pl.add_axes(interactive=False, line_width=3)
        self.pl.enable_trackball_style()

    def set_theme(self, c: dict):
        self.pl.set_background(c["view"], top=c["view_top"])
        self.pl.render()

    def show_parts(self, parts: list[Part], palette: list[Color], highlight=None, hidden_colors=frozenset(),
                   keep_camera: bool = True):
        """Draw the parts. `highlight` is None, or for each part a face mask to
        keep bright while everything else is dimmed."""
        first = not self.actors
        for a in self.actors:
            if a is not None:
                self.pl.remove_actor(a, render=False)
        same = len(parts) == len(self.parts) and all(a is b for a, b in zip(parts, self.parts))
        if not same:
            self.index.clear()
        self.parts, self.actors = list(parts), []
        table = np.array([c.rgb for c in palette] or [(200, 200, 200)], float)
        for i, p in enumerate(parts):
            s = p.surface()
            faces, rgb = s.faces, table[s.labels]
            if highlight is not None:
                dim = ~highlight[i] if highlight[i] is not None else np.ones(len(faces), bool)
                rgb = np.where(dim[:, None], rgb * 0.22 + 60, rgb)
            if hidden_colors:
                keep = ~np.isin(s.labels, list(hidden_colors))
                faces, rgb = faces[keep], rgb[keep]
            if not p.visible or len(faces) == 0:
                self.actors.append(None)
                continue
            mesh = pv.PolyData.from_regular_faces(s.vertices.astype(np.float32), faces)
            mesh.cell_data["rgb"] = rgb.astype(np.uint8)
            self.actors.append(self.pl.add_mesh(mesh, scalars="rgb", rgb=True, render=False, reset_camera=False,
                                                ambient=0.22, diffuse=0.8, specular=0.12, show_scalar_bar=False))
        self.set_explode(self.explode, render=False)
        self.set_ghosts(self.solid, render=False)
        if first or not keep_camera:
            self.fit(render=False)
        self.pl.render()

    def set_explode(self, amount: float, render: bool = True):
        """Move the drawn parts away from the common centre. The data does not move."""
        self.explode = amount
        vis = [p for p in self.parts if p.visible and len(p.vertices)]
        centre = np.mean([p.bounds().mean(0) for p in vis], 0) if vis else np.zeros(3)
        self.offsets = [(p.bounds().mean(0) - centre) * amount + self.shift.get(i, 0) for i, p in enumerate(self.parts)]
        for a, o in zip(self.actors, self.offsets):
            if a is not None:
                a.SetPosition(*o)
        if render:
            self.pl.render()

    def set_ghosts(self, solid: set | None, render: bool = True):
        """Draw every part except `solid` see-through."""
        self.solid = solid
        for i, a in enumerate(self.actors):
            if a is not None:
                a.prop.opacity = 1.0 if solid is None or i in solid else 0.18
        if render:
            self.pl.render()

    def set_shift(self, shift: dict):
        """Move parts on screen only, for example along their way in."""
        self.shift = shift
        self.set_explode(self.explode)

    def show_marks(self, points: np.ndarray | None, color="#ff3b30", name="marks", size: float = 7):
        """Dots drawn over everything, for places that need attention."""
        self.pl.remove_actor(name, render=False)
        if points is not None and len(points):
            p = points[np.random.default_rng(0).permutation(len(points))[:20000]]
            a = self.pl.add_mesh(pv.PolyData(p.astype(np.float32)), color=color, point_size=size, name=name, render=False,
                                 reset_camera=False, lighting=False, render_points_as_spheres=False)
            a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            a.mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-60)
        self.pl.render()

    def show_boxes(self, boxes=(), color="#ffb020"):
        """Frames around parts that need a look."""
        self.pl.remove_actor("boxes", render=False)
        if len(boxes):
            m = pv.merge([pv.Box((b[0][0], b[1][0], b[0][1], b[1][1], b[0][2], b[1][2])) for b in boxes])
            self.pl.add_mesh(m, color=color, style="wireframe", line_width=2, name="boxes", render=False, reset_camera=False, lighting=False)
        self.pl.render()

    def show_arrow(self, start=None, direction=None, length: float = 1.0, color="#2fb5a4"):
        self.pl.remove_actor("arrow", render=False)
        if start is not None:
            self.pl.add_mesh(pv.Arrow(start=start, direction=direction, scale=length, tip_length=0.2, tip_radius=0.05, shaft_radius=0.018),
                             color=color, name="arrow", render=False, reset_camera=False)
        self.pl.render()

    def look_from(self, direction, up):
        """Turn the camera so that it sees the model from `direction`."""
        vis = [p.bounds() for p in self.parts if p.visible and len(p.vertices)]
        c = (np.min([b[0] for b in vis], 0) + np.max([b[1] for b in vis], 0)) / 2 if vis else np.zeros(3)
        self.pl.camera_position = [tuple(c + np.asarray(direction) * 100), tuple(c), tuple(up)]
        self.pl.reset_camera()
        self.pl.render()

    def look_at(self, point, size: float):
        """Move close to one place without changing the direction of view."""
        d = self.view_direction()
        cam = self.pl.camera
        cam.focal_point = tuple(point)
        cam.position = tuple(np.asarray(point) + d * size * 6)
        self.pl.reset_camera_clipping_range()
        self.pl.render()

    def show_lines(self, segments: np.ndarray | None, color="#ffd24a"):
        self.pl.remove_actor("borders", render=False)
        if segments is not None and len(segments):
            n = len(segments)
            m = pv.PolyData(segments.reshape(-1, 3).astype(np.float32),
                            lines=np.c_[np.full(n, 2), np.arange(2 * n).reshape(-1, 2)].ravel())
            a = self.pl.add_mesh(m, color=color, line_width=2.5, name="borders", render=False, reset_camera=False,
                                 lighting=False)
            a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            a.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-4, -4)
        self.pl.render()

    def show_plane(self, origin=None, normal=None, size: float = 0):
        self.pl.remove_actor("plane", render=False)
        if origin is not None:
            self.pl.add_mesh(pv.Plane(center=origin, direction=normal, i_size=size, j_size=size), color="#2fb5a4", opacity=0.35, name="plane",
                             render=False, reset_camera=False, lighting=False)
        self.pl.render()

    def fit(self, render=True):
        self.pl.camera_position = [(1, -1.7, 0.9), (0, 0, 0), (0, 0, 1)]
        self.pl.reset_camera()
        if render:
            self.pl.render()

    def view_direction(self) -> np.ndarray:
        cam = self.pl.camera
        d = np.array(cam.position) - np.array(cam.focal_point)
        return d / np.linalg.norm(d)

    # Moving the view ------------------------------------------------------
    def turn_view(self, dx: float, dy: float):
        """Turn as if the model was dragged by dx and dy pixels."""
        cam, w, h = self.pl.camera, max(self.pl.width(), 1), max(self.pl.height(), 1)
        left, tip = -200 * self.turn_speed * dx / w, 200 * self.turn_speed * dy / h
        if self.upright:
            d = self.view_direction()
            high = np.degrees(np.arcsin(np.clip(d[2], -1, 1)))
            new = np.clip(high + tip, -89, 89)
            a = np.arctan2(d[1], d[0]) if abs(d[2]) < 0.9999 else np.arctan2(-cam.up[1], -cam.up[0]) * np.sign(d[2])
            a, e = a + np.radians(left), np.radians(new)
            far = np.linalg.norm(np.subtract(cam.position, cam.focal_point))
            cam.position = tuple(np.add(cam.focal_point, far * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])))
            cam.up = (0, 0, 1)
        else:
            cam.Azimuth(left)
            cam.Elevation(tip)
            cam.OrthogonalizeViewUp()
        self._moved()

    def move_view(self, dx: float, dy: float):
        """Shift the view so that the model follows the mouse."""
        cam = self.pl.camera
        d = np.subtract(cam.position, cam.focal_point)
        far = np.linalg.norm(d)
        one = 2 * far * np.tan(np.radians(cam.view_angle) / 2) / max(self.pl.height(), 1)      # mm for one pixel
        right = np.cross(cam.up, d / far)
        right /= max(np.linalg.norm(right), 1e-12)
        up = np.cross(d / far, right)
        s = one * (dy * up - dx * right)
        cam.position, cam.focal_point = tuple(cam.position + s), tuple(cam.focal_point + s)
        self._moved()

    def zoom_view(self, factor: float, at=None):
        """Come closer by this factor. at: the place of the mouse that should stay where it is."""
        x, y = (at.x() - self.pl.width() / 2, at.y() - self.pl.height() / 2) if at is not None else (0, 0)
        cam = self.pl.camera
        cam.position = tuple(cam.focal_point + np.subtract(cam.position, cam.focal_point) / factor)
        if x or y:
            self.move_view(x - x * factor, y - y * factor)
        else:
            self._moved()

    def _moved(self):
        self.pl.renderer.ResetCameraClippingRange()
        self.pl.render()

    def _navigate(self, e) -> bool:
        """Turn, move and zoom with the buttons the user chose. True when the event was used for that."""
        t = e.type()
        if t == QEvent.Wheel:
            n = e.angleDelta().y() / 120 * (-1 if self.wheel_reversed else 1)
            if n:
                self.zoom_view(1.12 ** (n * self.zoom_speed), e.position() if self.zoom_to_mouse else None)
            return True
        if t in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            if self._drag is None:
                what = MICE[self.mouse][2].get((e.button(), bool(e.modifiers() & Qt.ShiftModifier)))
                if what == "turn" and e.modifiers() & Qt.ControlModifier and not self.upright:
                    what = "roll"
                self._drag = [e.button(), what, e.position()]
            self.pl.setFocus()
            return True
        if t == QEvent.MouseMove and self._drag:
            if not e.buttons() & self._drag[0]:         # let go outside the window
                self._drag = None
                return True
            d, self._drag[2] = e.position() - self._drag[2], e.position()
            if self._drag[1] == "turn":
                self.turn_view(d.x(), d.y())
            elif self._drag[1] == "roll":
                x, y = e.position().x() - self.pl.width() / 2, e.position().y() - self.pl.height() / 2
                self.pl.camera.Roll(np.degrees(np.arctan2(y, x) - np.arctan2(y - d.y(), x - d.x())))
                self._moved()
            elif self._drag[1] == "move":
                self.move_view(d.x(), d.y())
            elif self._drag[1] == "zoom":
                self.zoom_view(1.01 ** (-d.y() * self.zoom_speed))
            return True
        if t == QEvent.MouseButtonRelease:
            if self._drag and e.button() == self._drag[0]:
                self._drag = None
            return True
        return False

    # Picking -------------------------------------------------------------
    def pick(self, x: float, y: float):
        """What is under a widget position: (part, face, point) or None."""
        r = self.pl.renderer
        k = self.pl.devicePixelRatioF()
        h = self.pl.height() * k
        ends = []
        for z in (0.0, 1.0):
            r.SetDisplayPoint(x * k, h - 1 - y * k, z)
            r.DisplayToWorld()
            w = np.array(r.GetWorldPoint())
            ends.append(w[:3] / w[3])
        d = ends[1] - ends[0]
        d /= np.linalg.norm(d)
        best = None
        for i, a in enumerate(self.actors):
            if a is None or i in self.through:
                continue
            s = self.parts[i].surface()
            if i not in self.index:
                self.index[i] = SurfaceIndex(s.vertices, s.faces)
            o = ends[0] - self.offsets[i]
            t, f = self.index[i].cast(o[None], d)
            if f[0] >= 0 and (best is None or t[0] < best[0]):
                best = (t[0], i, int(f[0]), o + d * t[0])
        return best[1:] if best else None

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
            self._press = e.position()
            if self.brush:
                hit = self.pick(e.position().x(), e.position().y())
                if hit:
                    self._brush_part, self._path = hit[0], [hit[2]]
                    return True
        elif t == QEvent.MouseMove and self._path:
            hit = self.pick(e.position().x(), e.position().y())
            if hit and hit[0] == self._brush_part and np.linalg.norm(hit[2] - self._path[-1]) > 0.05:
                self._path.append(hit[2])
                self.show_lines(np.stack([self._path[:-1], self._path[1:]], 1), "#ffffff")
            return True
        elif t == QEvent.MouseButtonRelease and e.button() == Qt.LeftButton:
            if self._path:
                path, self._path = np.array(self._path), []
                self.stroke.emit(self._brush_part, path, self.view_direction())
                return True
            if self._press is not None and (e.position() - self._press).manhattanLength() < 5 and not self.brush:
                hit = self.pick(e.position().x(), e.position().y())
                if hit:
                    self.clicked.emit(hit[0], hit[1], hit[2], bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)))
                else:
                    self.clicked_empty.emit()
            self._press = None
        return self._navigate(e) or super().eventFilter(obj, e)

    def shutdown(self):
        self.pl.close()
