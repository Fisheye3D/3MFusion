"""Application start."""
from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    if "--self-test" in argv:
        from ..selftest import run
        return run(argv[argv.index("--self-test") + 1:])
    if "--window-test" in argv:
        from ..windowtest import run
        return run(argv[argv.index("--window-test") + 1:])
    from PySide6.QtCore import QStandardPaths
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
    files = [a for a in argv[1:] if Path(a).is_file()]
    if files:
        proj = [f for f in files if f.lower().endswith(".3mfusion")]
        w.open_project(proj[0]) if proj else w.import_files(files)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
