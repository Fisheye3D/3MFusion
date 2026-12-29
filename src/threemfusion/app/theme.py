"""Colors and style sheet. Dark is the default."""

DARK = dict(bg="#1b1e23", panel="#23272e", raised="#2d323b", line="#3a404b", text="#e4e7ec", muted="#98a1b0",
            accent="#2fb5a4", accent_text="#0d1513", warn="#e6b04c", bad="#ef6f6c", good="#58c48c", view="#16191d", view_top="#2a303a")
LIGHT = dict(bg="#eceef1", panel="#f8f9fb", raised="#ffffff", line="#cfd4dc", text="#1f242c", muted="#5f6877",
             accent="#0f8375", accent_text="#ffffff", warn="#9a6700", bad="#c23b38", good="#1c7f4d", view="#dfe3e9", view_top="#f7f9fb")


def style(c: dict) -> str:
    return """
* { font-family: "Segoe UI", "SF Pro Text", "Inter", "Noto Sans", sans-serif; font-size: 13px; color: %(text)s; }
QMainWindow, QDialog, #central { background: %(bg)s; }
QToolTip { background: %(raised)s; color: %(text)s; border: 1px solid %(line)s; padding: 5px; }
QMenuBar, QMenu { background: %(panel)s; } QMenuBar::item:selected, QMenu::item:selected { background: %(line)s; }
QMenu { border: 1px solid %(line)s; padding: 4px; } QMenu::item { padding: 5px 22px; } QMenu::item:disabled { color: %(muted)s; }
QToolBar { background: %(panel)s; border: 0; border-bottom: 1px solid %(line)s; padding: 4px 6px; spacing: 2px; }
QToolBar QToolButton { padding: 6px 10px; border-radius: 5px; }
QToolBar QToolButton:hover { background: %(raised)s; } QToolBar QToolButton:checked { background: %(accent)s; color: %(accent_text)s; }
QToolBar QToolButton:disabled { color: %(muted)s; } QToolBar QToolButton:checked:disabled { color: %(accent_text)s; }
QToolBar::separator { background: %(line)s; width: 1px; margin: 5px 6px; }
#panel, #scroll { background: %(panel)s; border: 0; }
QLabel { background: transparent; } #heading { font-weight: 600; font-size: 14px; } #muted { color: %(muted)s; }
#section { font-weight: 600; padding-top: 8px; border-top: 1px solid %(line)s; margin-top: 6px; }
QPushButton { background: %(raised)s; border: 1px solid %(line)s; border-radius: 5px; padding: 6px 11px; }
QPushButton:hover { border-color: %(accent)s; } QPushButton:pressed, QPushButton:checked { background: %(line)s; }
QPushButton:checked { border-color: %(accent)s; }
QPushButton:disabled { color: %(muted)s; border-color: %(line)s; background: transparent; }
QPushButton#primary { background: %(accent)s; color: %(accent_text)s; border: 0; font-weight: 600; padding: 8px 12px; }
QPushButton#primary:disabled { background: %(line)s; color: %(muted)s; }
QPushButton:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QTreeWidget:focus { border: 1px solid %(accent)s; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit { background: %(raised)s; border: 1px solid %(line)s; border-radius: 4px; padding: 4px 6px; min-height: 18px; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(line)s; selection-background-color: %(accent)s; selection-color: %(accent_text)s; }
QComboBox::drop-down { border: 0; width: 22px; }
QComboBox:disabled, QDoubleSpinBox:disabled { color: %(muted)s; background: transparent; }
QTreeWidget, QPlainTextEdit { background: %(bg)s; border: 1px solid %(line)s; border-radius: 4px; outline: 0; }
QTreeWidget::item { padding: 3px 0; } QTreeWidget::item:selected { background: %(line)s; color: %(text)s; }
QHeaderView::section { background: %(panel)s; border: 0; border-bottom: 1px solid %(line)s; padding: 4px; color: %(muted)s; }
QProgressBar { background: %(bg)s; border: 1px solid %(line)s; border-radius: 4px; height: 14px; text-align: center; font-size: 11px; }
QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }
QSplitter::handle { background: %(line)s; } QSplitter::handle:horizontal { width: 1px; } QSplitter::handle:vertical { height: 1px; }
QSlider::groove:horizontal { height: 4px; background: %(line)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(accent)s; width: 14px; margin: -5px 0; border-radius: 7px; }
QScrollBar:vertical { background: transparent; width: 10px; } QScrollBar::handle:vertical { background: %(line)s; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
#loadingTitle { font-size: 20px; font-weight: 600; } #welcomeTitle { font-size: 34px; font-weight: 700; } #welcomeTag { font-size: 15px; color: %(muted)s; }
#good { color: %(good)s; } #bad { color: %(bad)s; } #warn { color: %(warn)s; }
""" % c


def palette(c: dict):
    """The Qt palette, for the parts that the style sheet leaves to the native style."""
    from PySide6.QtGui import QColor, QPalette
    p = QPalette()
    for role, key in ((QPalette.Window, "panel"), (QPalette.WindowText, "text"), (QPalette.Base, "raised"), (QPalette.AlternateBase, "panel"),
                      (QPalette.Text, "text"), (QPalette.Button, "raised"), (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"),
                      (QPalette.HighlightedText, "accent_text"), (QPalette.PlaceholderText, "muted"), (QPalette.Accent, "accent")):
        p.setColor(role, QColor(c[key]))
    return p
