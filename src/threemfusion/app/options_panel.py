"""The Options workspace: everything the user can set about the program itself. The defaults suit most people."""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QCheckBox

from ..geometry import gpu, native
from .viewport import MICE
from .widgets import Panel, button, choice, label, number

CORES = os.cpu_count() or 1
DEFAULTS = {"theme": "dark", "mouse": "3mfusion", "upright": False, "wheel_reversed": False, "zoom_to_mouse": False, "turn_speed": 100, "zoom_speed": 100,
            "cores": CORES, "gpu": True, "tell_left_over": True, "tell_done": True, "autosave": 2,
            "split_ai": False}


def read(prefs, name):
    """A saved setting, or its default when it was never set or makes no sense."""
    d, v = DEFAULTS[name], prefs.value(name)
    if isinstance(d, bool):
        return {"true": True, "false": False}.get(str(v).lower(), d)
    try:
        return d if v is None else type(d)(v)
    except (TypeError, ValueError):
        return d


def use_cores(n: int):
    """Let the whole program use at most n of the processor's threads. Results do not depend on it, only the time does."""
    n = min(max(int(n), 1), CORES)
    native.set_threads(n)
    order = [*range(0, CORES, 2), *range(1, CORES, 2)][:n]      # one thread of every core first
    try:
        if sys.platform == "win32" and CORES <= 64:
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetProcessAffinityMask.argtypes = ctypes.c_void_p, ctypes.c_size_t
            k.SetProcessAffinityMask(k.GetCurrentProcess(), sum(1 << i for i in order))
        elif hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, order)
    except OSError:
        pass                                    # then only the program's own threads are fewer


class OptionsPanel(Panel):
    def __init__(self, window):
        super().__init__()
        self.w = w = window
        get = lambda k: read(w.prefs, k)
        self.add(label("Options", "heading"), label("Every change works at once and is remembered. You never have to change anything here.", "muted"))

        self.section("3D view")
        self.mouse = self.field("Mouse buttons", choice([(m[0], k) for k, m in MICE.items()], "Which buttons turn, move and zoom the view"))
        self.mouse_help = label("", "muted")
        self.add(self.mouse_help)
        self.upright = self.check("Keep the model upright while turning", "upright", "On: the model turns like on a turntable and never tips over.\nOff: it turns freely in every direction.")
        self.reverse = self.check("Turn the wheel the other way to zoom", "wheel_reversed", "Swaps zooming in and out with the mouse wheel")
        self.to_mouse = self.check("Zoom towards the mouse pointer", "zoom_to_mouse", "On: the spot under the pointer stays where it is.\nOff: the middle of the view stays where it is.")
        self.turn = self.field("Turning speed", number(100, 25, 400, 25, " %", "How far the model turns when you drag. 100 % is normal.", 0))
        self.zoom = self.field("Zoom speed", number(100, 25, 400, 25, " %", "How much one step of the wheel zooms. 100 % is normal.", 0))

        self.section("Look")
        self.theme = self.field("Colors", choice([("Dark", "dark"), ("Light", "light")], "The colors of the window. The model keeps its own colors."))

        self.section("Speed")
        self.cores = self.field("Processor threads", number(CORES, 1, CORES, 1, " of %d" % CORES, "How many processor threads 3MFusion may use. Fewer leave more for other "
                                                          "programs, but the work takes longer.\nThe result stays the same.", 0))
        self.gpu = self.check("Use the graphics card to assemble", "gpu", "The search for matching surfaces runs on the graphics card when that works on this computer.\n"
                              "The places it finds are the same without it. Switch it off when the screen stutters or your graphics driver causes trouble.")
        self.add(label("Both only change how long the work takes. Changes count from the next time you press a button.", "muted"))

        self.section("Color splitting")
        self.split_ai = self.check("Color Split AI Assist (experimental)", "split_ai", "Adds a button to the Split workspace that looks for stray spots in the paint.\nIt comes with the program, needs no "
                                   "download and works on this computer only.\nOff means that nothing of it is loaded.")
        self.add(label("Helps with models whose colors came from a picture. It never changes the paint by itself: you see what it would do, and keep it or not.", "muted"))

        self.section("Assembly")
        self.left_over = self.check("Show a message when parts are left over", "tell_left_over", "After an automatic assembly, explains how to place the remaining parts by hand")

        self.section("Working")
        self.done = self.check("Flash the taskbar when long work is done", "tell_done", "Only when it took longer than 20 seconds and you are using another program")
        self.autosave = self.field("Save a recovery copy", choice([("Every minute", 1), ("Every 2 minutes", 2), ("Every 5 minutes", 5), ("Every 10 minutes", 10), ("Never", 0)],
                                                                  "If the program or the computer stops, it offers this copy at the next start. It stays on this computer."))
        self.section("Start over")
        self.add(button("Reset all options", self.reset, "Puts every option on this page back to how it was when you installed the app. Your projects are not touched."))
        self.end()

        for box, name in ((self.mouse, "mouse"), (self.theme, "theme"), (self.autosave, "autosave")):
            box.currentIndexChanged.connect(lambda _, b=box, n=name: self.change(n, b.currentData()))
        for box, name in ((self.turn, "turn_speed"), (self.zoom, "zoom_speed"), (self.cores, "cores")):
            box.valueChanged.connect(lambda v, n=name: self.change(n, int(v)))
        self.sync()
        if get("cores") != CORES:               # otherwise nothing is limited, and nothing has to be done
            use_cores(get("cores"))
        gpu.allow(get("gpu"))
        self.apply_view()

    def check(self, text, name, tip):
        c = QCheckBox(text)
        c.setToolTip(tip)
        c.toggled.connect(lambda on: self.change(name, on))
        self.add(c)
        return c

    def sync(self):
        """Show what is set, without setting it again."""
        self.quiet = True
        get = lambda k: read(self.w.prefs, k)
        for box, name in ((self.mouse, "mouse"), (self.theme, "theme"), (self.autosave, "autosave")):
            box.setCurrentIndex(max(box.findData(get(name)), 0))
        for box, name in ((self.turn, "turn_speed"), (self.zoom, "zoom_speed"), (self.cores, "cores")):
            box.setValue(get(name))
        for box, name in ((self.upright, "upright"), (self.reverse, "wheel_reversed"), (self.to_mouse, "zoom_to_mouse"), (self.gpu, "gpu"),
                          (self.left_over, "tell_left_over"), (self.done, "tell_done"), (self.split_ai, "split_ai")):
            box.setChecked(get(name))
        self.mouse_help.setText(MICE[self.mouse.currentData()][1])
        self.quiet = False

    def change(self, name, value):
        if self.quiet:
            return
        self.w.prefs.setValue(name, value)
        if name == "theme":
            self.w.apply_theme(value)
        elif name == "cores":
            use_cores(value)
        elif name == "gpu":
            gpu.allow(value)
        elif name == "autosave":
            self.w.set_autosave(value)
        self.mouse_help.setText(MICE[self.mouse.currentData()][1])
        self.apply_view()

    def apply_view(self):
        get, v = (lambda k: read(self.w.prefs, k)), self.w.view
        v.mouse = get("mouse") if get("mouse") in MICE else "3mfusion"
        v.upright, v.wheel_reversed, v.zoom_to_mouse = get("upright"), get("wheel_reversed"), get("zoom_to_mouse")
        self.w.stray_row.setVisible(get("split_ai"))
        v.turn_speed, v.zoom_speed = (min(max(get(k), 25), 400) / 100 for k in ("turn_speed", "zoom_speed"))

    def reset(self):
        for name in DEFAULTS:
            self.w.prefs.remove(name)
        use_cores(CORES)
        gpu.allow(True)
        self.w.apply_theme(DEFAULTS["theme"])
        self.w.set_autosave(DEFAULTS["autosave"])
        self.sync()
        self.apply_view()
        self.w.say("All options are back to how they were at first.")
