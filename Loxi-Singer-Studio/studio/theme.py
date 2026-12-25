"""Production chrome. The score and the arrangement share the same ink and cursor."""

import sys
from pathlib import Path
from string import Template

from PySide6.QtCore import QDir
from PySide6.QtWidgets import QApplication, QWidget

QDir.addSearchPath("loxi", str(Path(__file__).parent / "assets"))

FONT = {"darwin": "PingFang SC", "win32": "Microsoft YaHei UI"}.get(
    sys.platform, "Noto Sans CJK SC"
)
MONO = {"darwin": "Menlo", "win32": "Consolas"}.get(sys.platform, "Liberation Mono")

COLORS = (
    "#0d0f12",
    "#191c21",
    "#15181d",
    "#111419",
    "#272c33",
    "#3b414a",
    "#eff2f5",
    "#a6afbb",
    "#58dac5",
    "#072d2a",
    "#d6fff5",
    "#0f2325",
    "#ffb576",
    "#0d0f12",
    "#ecf2f4",
)


# Same order as the score renderer's KEYS. Keep the keyboard geometry and
# playhead hue stable while changing the canvas, note ink and grid contrast.
LIGHT = (
    "#f2f2fa", "#ffffff", "#fefeff", "#f8f8fc", "#ebebf3", "#d4d4e1",
    "#211f30", "#686677", "#cbc6ff", "#28234c", "#5945df", "#ffffff",
    "#35324e", "#f2f2fa", "#211f30",
)

# Colors shared by auxiliary windows, custom controls and the arrangement.
ROLES = {
    "surface": ("#14171b", "#fafafd"),
    "panel": ("#191c21", "#ffffff"),
    "text": ("#eff2f5", "#232339"),
    "dim": ("#bfccd4", "#565970"),
    "muted": ("#a6afbb", "#656a80"),
    "border": ("#343941", "#dedee9"),
    "grid": ("#252930", "#ededf4"),
    "soft": ("#282c32", "#f2f2fa"),
    "hover": ("#343942", "#ebeaf3"),
    "accent": ("#58dac5", "#6454ee"),
    "contrast": ("#072d2a", "#ffffff"),
    "active": ("#203d3b", "#efedff"),
    "activeText": ("#97f1df", "#5246c4"),
    "success": ("#90e8c0", "#137454"),
    "warning": ("#ffbc79", "#ae4d06"),
    "error": ("#ff958d", "#b22145"),
    "cursor": ("#ffb576", "#35324e"),
    "loop": ("#ffb576", "#8073ea"),
    "monitorInk": ("#072d2a", "#4a3fc1"),
    "monitorFill": ("#58dac5", "#e7e4ff"),
    "pianoInk": ("#391f0b", "#4a3fc1"),
    "pianoFill": ("#ffbc79", "#e7e4ff"),
    "record": ("#632c38", "#ffe1e7"),
    "pan": ("#394950", "#cfd1e3"),
    "panCenter": ("#90acae", "#7168af"),
    "wave": ("#32b5a7", "#8178cb"),
    "wavePlayed": ("#94f5df", "#4a43a3"),
    "waveField": ("#112728", "#f2f0ff"),
    "waveProgress": ("#1a3e3c", "#ded8ff"),
    "pitch": ("#beaff6", "#544698"),
}
PAINT = tuple({key: pair[i] for key, pair in ROLES.items()} for i in (0, 1))

# Clip ink, fill, selected fill, track badge, active track header
TRACKS = (
    {
        "midi": ("#65e2d0", "#193c3b", "#21514c", "#58dac5", "#193d39"),
        "vocal": ("#c7acf8", "#352b47", "#4c3962", "#c2abff", "#382e4d"),
        "audio": ("#a1c8ff", "#24354c", "#2d4767", "#81b2fc", "#253b57"),
    },
    {
        "midi": ("#4935b5", "#e3dfff", "#cfc7ff", "#7063ec", "#f0eeff"),
        "vocal": ("#753c97", "#f0e0f9", "#e1c9f4", "#7869bd", "#f0eefa"),
        "audio": ("#295c9d", "#dceafa", "#c4dcfa", "#6979ab", "#edf0f9"),
    },
)


def light():
    return QApplication.instance().property("loxiLight") is True


def colors():
    return PAINT[light()]


def style(widget, template):
    """Remember role-based styles so existing controls can change in place."""
    widget._theme_sheet = Template(template)
    widget.setStyleSheet(widget._theme_sheet.substitute(colors()))


def refresh(root):
    for widget in root.findChildren(QWidget):
        sheet = getattr(widget, "_theme_sheet", None)
        if sheet is not None:
            widget.setStyleSheet(sheet.substitute(colors()))


def windows_font():
    from PySide6.QtGui import QFont, QFontDatabase
    available = set(QFontDatabase.families())
    font = QFont()
    candidates = ["Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei"]
    font.setFamilies([name for name in candidates if name in available] or [FONT])
    font.setStyleStrategy(QFont.PreferAntialias)
    font.setHintingPreference(QFont.PreferVerticalHinting)
    return font


def chrome():
    base = """
    * { font-family: '@font'; font-size: 13px; }
    QMainWindow,QDialog { background:#0d0f12; }
    QProgressBar {background:#353b43; border:none; border-radius:2px;}
    QProgressBar::chunk {background:#58dac5; border-radius:2px;}
    QFrame#mast { background:transparent; border:none; }
    QFrame#panel,QFrame#strip,QFrame#editbar,QFrame#tracks,QFrame#field {
        border:none; border-radius:12px; background:#191c21; }
    QFrame#editbar { border-radius:9px; }
    QFrame#field { background:#21252b; border-radius:9px; }
    QLabel#wordmark { font:700 19px '@font'; color:#f7fafc; }
    QLabel#project { font:600 16px '@font'; color:#edf3f6; border:0; padding:0 5px; }
    QLabel#section { font:600 14px '@font'; }
    QLabel#time { font:13px '@mono'; }
    QLabel#clock { border:none; background:transparent; color:#f5f7fa; font:700 21px '@mono'; }
    QLabel#fieldlabel,QLabel#noteinfo,QLabel#summary {font:12px '@font'; color:#a6afbb;}
    QLabel#pitch {font:700 21px '@mono'; color:#58dac5;}
    QPushButton,QToolButton,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {
        color:#e7ecf1; font: 13px '@font'; background:#282c32; border:1px solid transparent;
        border-radius:8px; padding:4px 8px; min-height:19px; }
    QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit,QPlainTextEdit { background:#101216; border:1px solid #2b3038; }
    QComboBox::drop-down { border:0; background:transparent; width:16px; }
    QSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::up-button,QDoubleSpinBox::down-button { border:0; background:transparent; width:15px; }
    QSpinBox::down-arrow,QDoubleSpinBox::down-arrow,QComboBox::down-arrow {
        image:url(loxi:chevron-down.png); width:8px; height:5px; }
    QSpinBox::up-arrow,QDoubleSpinBox::up-arrow {image:url(loxi:chevron-up.png); width:8px; height:5px;}
    QPlainTextEdit { border-radius:9px; padding:8px; }
    QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus { border:1px solid #58dac5; background:#171c21; }
    QPushButton:hover,QToolButton:hover,QComboBox:hover {background:#343942;border-color:#424a54;}
    QPushButton:pressed,QToolButton:pressed {background:#3e464e;}
    QPushButton:disabled,QToolButton:disabled,QComboBox:disabled,QLineEdit:disabled { color:#747d88; background:#1d2025; }
    QPushButton#accent,QPushButton#play { background:#58dac5; color:#082624; font-weight:700; padding:5px 14px; border:0; border-radius:10px; }
    QPushButton#accent:hover,QPushButton#play:hover {background:#80efda;}
    QPushButton#accent:disabled {background:#263e3e; color:#a8c8c4;}
    QPushButton#strategy { color:#7ee3d5; background:#172b2c; border-radius:14px; font-size:12px; padding:4px 12px; }
    QPushButton#strategy:hover {background:#203d3b;}
    QPushButton#toolpill {color:#bac4ce; background:transparent; border:0; font-size:12px; padding:4px 7px;}
    QPushButton#toolpill:hover {background:#2b3038;}
    QPushButton#toolpill:checked {color:#79e8d7;background:#203d3b; border:0;}
    QPushButton#rec_active { background:#b54b5f; color:white; }
    QCheckBox {spacing:6px;}
    QCheckBox::indicator {width:13px;height:13px;border:1px solid #626974;border-radius:4px;background:#13161b;}
    QCheckBox::indicator:checked {width:11px;height:11px;border:2px solid #3b756d;background:#58dac5;}
    QSplitter::handle:vertical {height:8px; background:#0d0f12; border:0;}
    QSplitter::handle:vertical:hover {background:#33444b;}
    QToolTip,QMenu {background:#22262c;color:#f3f6fa; border:1px solid #424850; padding:5px;}
    QMenuBar::item {padding:4px 9px;}
    QMenu::item {padding:6px 22px; border-radius:5px;}
    QMenu::item:disabled {color:#878f98;}
    QMenu::separator {margin:4px 6px;height:1px;background:#3a4048;}
    QListWidget {border:0; background:#14171b; border-radius:10px; outline:0; padding:4px;}
    QListWidget::item { color:#dce3eb; padding:10px 12px; margin:2px; border-radius:8px; }
    QListWidget::item:selected {background:#20423e;color:#a2f5e7;}
    QListWidget::item:hover:!selected {background:#262b31;}
    QScrollBar {background:#121418; width:9px; height:9px;}
    QScrollBar::handle {background:#434b55; border-radius:4px;}
    QStatusBar {border:0;color:#a3afbb;}
    QStatusBar::item {border:none;}
    """.replace("@font", FONT).replace("@mono", MONO)

    if sys.platform == "win32":
        families = ", ".join(f"'{name}'" for name in windows_font().families())
        base += f"""
        QWidget, QLabel#project, QLabel#section, QLabel#wordmark, QLabel#fieldlabel,
        QLabel#noteinfo,QLabel#summary,QPushButton,QToolButton,QLineEdit,QComboBox,
        QSpinBox,QDoubleSpinBox {{font-family:{families};}}
        QPushButton,QToolButton,QMenuBar {{font-weight:500;}}
        QLabel#fieldlabel,QLabel#noteinfo {{font-size:13px;}}
        """
    if not light():
        return base
    return base + """
    QMainWindow,QDialog,QMenuBar,QStatusBar {background:#f2f2fa;color:#211f30;}
    QProgressBar {background:#e7e6f3;}
    QProgressBar::chunk {background:#6655f4;}
    QFrame#panel,QFrame#strip,QFrame#editbar,QFrame#tracks {background:white;}
    QFrame#field {background:#fafafd;}
    QLabel#wordmark {color:#201f31;}
    QLabel#project,QLabel#clock,QLabel#section {color:#211f30;}
    QLabel#fieldlabel,QLabel#noteinfo,QLabel#summary,QLabel#time {color:#60647b;}
    QLabel#pitch {color:#5045ae;}
    QPushButton,QToolButton,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit {
        background:#f6f6fb; color:#29283f; border-color:#f6f6fb;}
    QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit {background:white;border-color:#e8e8f1;}
    QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus,QPlainTextEdit:focus {border-color:#8479f7;background:#fff;}
    QPushButton:hover,QToolButton:hover,QComboBox:hover {background:#e9e6fb;border-color:#cfc6ff;}
    QPushButton:pressed,QToolButton:pressed {background:#dcd6ff;}
    QPushButton:disabled,QToolButton:disabled,QComboBox:disabled,QLineEdit:disabled {color:#89899d;background:#f6f6fa;}
    QPushButton#accent,QPushButton#play {background:#6655f4;color:white;}
    QPushButton#play {background:#ebe9ff;color:#4839bc;}
    QPushButton#play:hover {background:#dfdbff;}
    QPushButton#accent:hover {background:#543dbf;}
    QPushButton#accent:disabled {background:#e3dff6;color:#787292;}
    QPushButton#strategy {background:#f8f8fc;color:#59576c;}
    QPushButton#toolpill:checked {color:#5647c8;background:#efedff;}
    QPushButton#strategy:hover {background:#dcd5ff;}
    QPushButton#toolpill {color:#53576f; background:transparent; border:none;}
    QPushButton#toolpill:hover {background:#f2f0ff;}
    QCheckBox::indicator {background:#fff;border-color:#a6a7bd;}
    QCheckBox::indicator:checked {background:#8178cb;border-color:#5743bf;}
    QSplitter::handle:vertical {background:#f2f2fa;}
    QSplitter::handle:vertical:hover {background:#cbc4ff;}
    QMenu,QToolTip {background:#fff;color:#25243b;border-color:#d9d7eb;}
    QMenu::item:disabled {color:#9292a9;}
    QMenu::separator {background:#e7e6f1;}
    QListWidget {background:#fafafd;}
    QListWidget::item {color:#29283f;}
    QListWidget::item:selected {background:#e6e1ff;color:#4930ab;}
    QListWidget::item:hover:!selected {background:#efedf9;}
    QScrollBar {background:#f6f6fb;}
    QScrollBar::handle {background:#d5d5e3;}
    QScrollBar::handle:hover {background:#9287e8;}
    QStatusBar {border-color:#dedee9;}
    """
