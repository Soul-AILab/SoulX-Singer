from pathlib import Path
from PySide6.QtGui import QIcon
import argparse
import os
import sys

from PySide6.QtCore import QEvent, QThreadPool, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from studio import diagnostics, __version__
from studio.i18n import tr
from studio.instance import StudioInstance
from studio.design_window import DesignWindow
from studio.score import Score
from studio.workstation import Workstation

STYLE = """
* {font-size: 13px; color: #e0e9e7;}
QMainWindow, QDialog, QWidget {background: #192126;}
QFrame#header {background: #151d21; border-bottom: 1px solid #374349;}
QFrame#transport, QFrame#toolbar {background: #212b30; border-bottom: 1px solid #39474b;}
QFrame#side {background: #202a2f;}
QLabel, QCheckBox {background: transparent;}
QLabel#brand {font-size: 23px; font-weight: 750; color: #9ee6bd;}
QLabel#product {font-size: 20px; font-weight: 500;}
QLabel#project {border-left: 1px solid #465359; padding-left: 20px; color:#aab7b9;}
QLabel#heading {font-size: 15px; font-weight: 650;}
QLabel#muted, QLabel#summary {color: #a1b1b3; font-size:12px;}
QLabel#summary {padding:9px 12px; background:#202a2e;}
QLabel#track {background:#2c443e; color:#a0e6be; border-radius:4px; padding:9px; font-weight:650;}
QLabel#pitch {font-size:36px; font-weight:bold; color:#a2e3c3;}
QLabel#clock {font-family:monospace; font-size:22px; color:#ffd198; padding-left:14px;}
QPushButton,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {background: #2e3b40; border:1px solid #435056; border-radius:5px; padding:5px 9px; min-height:18px;}
QPushButton:hover {background:#39494e; border-color:#708b88;}
QPushButton:pressed {background:#25322e;}
QPushButton:disabled,QLineEdit:disabled {color:#849194; background:#283237;}
QPushButton#accent {background:#a4e7bf; color:#182c24; font-weight:650; padding:6px 18px;}
QPushButton#accent:hover {background:#bef6d4;}
QLineEdit:focus,QComboBox:focus {border-color:#8ad2ad;}
/* Set before construction so popup margins match the list delegate after parenting. */
QComboBox {combobox-popup: 0;}
QMenuBar,QMenu,QStatusBar {background:#192125;}
QMenuBar::item:selected,QMenu::item:selected {background:#34443f;}
QMenu::item {padding:6px 20px;}
QStatusBar {border-top:1px solid #354247;color:#acc0ba;}
QScrollBar {background:#20292e; width:12px; height:12px;}
QScrollBar::handle {background:#46585c;border-radius:4px; min-width:20px;min-height:20px;}
QScrollBar::add-line,QScrollBar::sub-line {width:0;height:0;}
QToolTip {background:#303d42;color:#f1f5f4;border:1px solid #657573;}
"""


class StudioApplication(QApplication):
    """Finder may send a document before the workbench exists or while it is busy."""

    def __init__(self, args):
        self.pending = []
        self.workbench = None
        self.opening = False
        super().__init__(args)

    def event(self, event):
        if event.type() == QEvent.FileOpen:
            url = event.url()
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".sxstudio":
                self.request_open(url.toLocalFile())
                return True
        return super().event(event)

    def request_open(self, path):
        modal = self.activeModalWidget()
        if modal is not None:
            modal.raise_()
            modal.activateWindow()
        if not path and (modal is not None or self.workbench is None):
            return
        if path not in self.pending:
            self.pending.append(path)
        if self.workbench is None:
            # Finder or a second launch can interrupt the startup guide.
            from studio.welcome import Welcome
            if isinstance(modal, Welcome):
                modal.reject()
        elif not self.opening:
            QTimer.singleShot(0, self.open_pending)

    def open_pending(self):
        if self.opening or not self.pending or self.workbench is None:
            return
        if self.activeModalWidget() is not None:
            QTimer.singleShot(150, self.open_pending)
            return
        self.opening = True
        try:
            window = self.workbench
            if window.isMinimized():
                window.showNormal()
            window.raise_()
            window.activateWindow()
            path = self.pending.pop(0)
            if path and not window.open_project_file(path, reuse=True):
                self.pending.clear()
        finally:
            self.opening = False
        if self.pending:
            QTimer.singleShot(0, self.open_pending)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", nargs="?")
    parser.add_argument(
        "--design", choices=list("ABCD"), help="open a design-review candidate"
    )
    parser.add_argument("--snapshot", help="save desktop screenshot and exit")
    args = parser.parse_args()
    # Cocoa builds its application menu during QApplication construction.
    name = "Loxi Singer Studio"
    diagnostics.install_hook()
    QApplication.setApplicationVersion(__version__)
    QApplication.setApplicationName(name)
    # Inference and FX helpers must not write bytecode into the signed app.
    if sys.platform == "darwin":
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    app = StudioApplication([name] if sys.platform == "darwin" else sys.argv[:1])
    app.setApplicationDisplayName(name)
    # Keep the bundle's padded Finder icon in the Dock after launch. The
    # edge-to-edge artwork belongs to the in-app header and welcome screen.
    root = Path(__file__).resolve().parent
    if sys.platform != "darwin":
        app.setWindowIcon(QIcon(str(root / "studio/assets/loxi.png")))
    elif not getattr(sys, "frozen", False) and not (root / "loxi.icns").is_file():
        app.setWindowIcon(QIcon(str(root / "studio/assets/loxi.icns")))
    app.setStyle("Fusion")
    if sys.platform == "win32":
        from studio.theme import windows_font
        app.setFont(windows_font())
    if not args.design and not args.snapshot:
        try:
            app.instance_owner = StudioInstance(app)
            if not app.instance_owner.primary(args.project):
                return 0
        except OSError as exc:
            diagnostics.record("instance.error", error=type(exc).__name__)
            QMessageBox.warning(None, name, tr("无法连接到 Studio，请检查已有窗口或稍后重试。"))
            return 1
    app.setStyleSheet(STYLE)
    window = DesignWindow(args.design) if args.design else Workstation()
    app.setPalette(window.popup_palette(app.palette()))
    if args.design:
        if args.project:
            window.load_score(Score.open(args.project), args.project)
    else:
        if sys.platform.startswith("linux") and getattr(sys, "frozen", False) and not args.snapshot:
            from studio.linux_desktop import register
            QThreadPool.globalInstance().start(register)
        if args.project:
            app.pending.insert(0, args.project)
        # Drain launch-time Apple events before deciding whether to show the guide.
        app.processEvents()
        if not (app.pending or args.snapshot or window.settings.get("welcomed")):
            app.setQuitOnLastWindowClosed(False)
            window.quick_start()
            app.setQuitOnLastWindowClosed(True)
        app.workbench = window
    window.show()
    app.open_pending()
    if args.design:
        QTimer.singleShot(50, window.review_position)
    if args.snapshot:

        def capture():
            ok = window.grab().save(args.snapshot)
            app.exit(0 if ok else 2)

        QTimer.singleShot(650, capture)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
