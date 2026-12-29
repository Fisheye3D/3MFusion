"""Run slow work off the interface thread, one job at a time."""
from __future__ import annotations

import logging
import math
import threading
import time
import traceback

from PySide6.QtCore import QObject, QThread, Signal

from ..geometry.implicit import Cancelled

log = logging.getLogger("3mfusion")


def _words(s: float) -> str:
    if s < 59.5:
        n, unit = max(round(s), 1), "second"
    elif s < 5400:
        n, unit = round(s / 60), "minute"
    else:
        n, unit = round(s / 1800) / 2, "hour"
    return "%g %s%s" % (n, unit, "" if n == 1 else "s")


class TimeLeft:
    """How long a job may still take, from how far it came in the time so far. The number is corrected all the time.

    It can be far off: the search for an assembly cannot know how many tries it will need, and in runs of seven real
    models its estimate was typically wrong by a factor of two, sometimes four."""

    USUAL = 0.65            # what the rest of a job took, compared to its pace so far: the middle of the recorded runs

    def __init__(self, limit: float | None = None):
        self.limit = limit
        self.f, self.end, self.last = 0.0, None, 0.0

    def text(self, t: float) -> str:
        """t: seconds since the start"""
        if self.f < 0.05 or t < (20 if self.limit else 5):
            return "working out the time left"
        if self.f >= 1:
            return "almost done"
        end = t / self.f                        # when it would end at the pace so far
        a = 1 - math.exp(-max(t - self.last, 0) / (0.1 * t))
        self.end = end if self.end is None else self.end + (end - self.end) * a
        self.last = t
        # The first steps of a job are usually the slowest. Towards the end the pace speaks for itself.
        left = max((self.USUAL + (1 - self.USUAL) * self.f) * (self.end - t), 1)
        if self.limit is not None:
            left = min(left, max(self.limit - t, 1))
        return "about %s left" % _words(left)


class _Thread(QThread):
    progressed = Signal(float, str)

    def __init__(self, work):
        super().__init__()
        self.work, self.result, self.error = work, None, None
        self.stop = threading.Event()

    def run(self):
        try:
            self.result = self.work(lambda f, m="": self.progressed.emit(float(f), m), self.stop.is_set)
        except Cancelled as e:
            self.error = e
        except MemoryError as e:
            self.error = MemoryError("There is not enough memory for this. Choose a lower quality.")
            log.error("out of memory: %s", e)
        except Exception as e:
            log.error("%s", traceback.format_exc())
            self.error = e


class Jobs(QObject):
    started = Signal(str)
    progressed = Signal(float, str)
    finished = Signal()
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread_: _Thread | None = None
        self.began, self.left = 0.0, TimeLeft()

    @property
    def busy(self) -> bool:
        return self.thread_ is not None

    def run(self, title: str, work, done, stopped=lambda: None, limit=None) -> bool:
        """`work(progress, cancelled)` runs in the background, then `done(result)` here,
        or `stopped()` when it was cancelled or failed."""
        if self.busy:
            return False
        t = self.thread_ = _Thread(work)
        self.began, self.left = time.monotonic(), TimeLeft(limit)
        t.progressed.connect(self._progress)

        def finish():
            self.thread_ = None
            self.finished.emit()
            if t.error is not None:
                stopped()
            if isinstance(t.error, Cancelled):
                self.cancelled.emit()
            elif t.error is not None:
                self.failed.emit(str(t.error) or type(t.error).__name__)
            else:
                done(t.result)
            t.deleteLater()
        t.finished.connect(finish)
        self.started.emit(title)
        t.start()
        return True

    def _progress(self, f, text):
        self.left.f = f
        self.progressed.emit(f, text)

    def time_text(self) -> str:
        if not self.busy:
            return ""
        t = time.monotonic() - self.began
        left = self.left.text(t)
        h, m, s = int(t // 3600), int(t // 60 % 60), int(t % 60)
        so_far = "%d:%02d:%02d" % (h, m, s) if h else "%d:%02d" % (m, s)
        return "%s so far" % so_far + (", " + left if left else "")

    def cancel(self):
        if self.thread_:
            self.thread_.stop.set()
