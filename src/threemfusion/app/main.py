"""Application start."""
from __future__ import annotations

import logging
import logging.handlers
import os
import subprocess
import sys
from pathlib import Path


def _compiled() -> Path | None:
    """Where the installed app keeps its compiled calculations. They are made on each computer, for its own processor."""
    if not getattr(sys, "frozen", False) or sys.platform != "win32":
        return None
    d = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "3MFusion" / "compiled"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(d))        # before numba is loaded
    return d


def _mark(d: Path) -> Path:
    s = os.stat(sys.executable)
    return d / ("ready-%d-%d" % (s.st_mtime, s.st_size))


def prepare() -> int:
    """Put a small model together, so that everything gets compiled, and remember that it was done."""
    d = _compiled()
    from ..selftest import _reassemble
    _reassemble()
    if d:
        d.mkdir(parents=True, exist_ok=True)
        _mark(d).touch()
    return 0


def prepare_soon():
    """After the first start of a new version, do that in a program of its own with low priority, so that the first assembly need not wait."""
    d = _compiled()
    if d and not _mark(d).exists():
        try:
            subprocess.Popen([sys.executable, "--prepare"], creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW)
        except OSError:
            pass                                # then it happens when it is needed first


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    _compiled()
    if "--prepare" in argv:
        return prepare()
    if "--self-test" in argv:
        from ..selftest import run
        return run(argv[argv.index("--self-test") + 1:])
    if "--window-test" in argv:
        from ..windowtest import run
        return run(argv[argv.index("--window-test") + 1:])
    from PySide6.QtCore import QStandardPaths, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication(argv[:1])
    app.setApplicationName("3MFusion")
    app.setOrganizationName("3MFusion")
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "assets" / "3mfusion.png")))
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
    log = logging.getLogger("3mfusion")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(folder / "3mfusion.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    except OSError:
        pass

    def crash(kind, value, tb):
        log.error("unexpected error", exc_info=(kind, value, tb))
        QMessageBox.critical(None, "3MFusion", "Something went wrong: %s\n\nDetails are in %s" % (value, folder / "3mfusion.log"))
    sys.excepthook = crash
    from .main_window import MainWindow
    w = MainWindow()
    w.show()
    QTimer.singleShot(2000, prepare_soon)
    files = [a for a in argv[1:] if Path(a).is_file()]
    if files:
        proj = [f for f in files if f.lower().endswith(".3mfusion")]
        w.open_project(proj[0]) if proj else w.import_files(files)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
