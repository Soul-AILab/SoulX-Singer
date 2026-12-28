"""Local, bounded event history for support. Keep raw logs out of shared reports."""
from datetime import datetime, timezone
import platform
import re
import sys
from threading import Lock

from . import __version__
from .models import home

_LIMIT = 128 * 1024
RAW_LIMIT = 2 * 1024 * 1024
_lock = Lock()
_fields = {"task", "device", "steps", "shift", "meanflow", "cached", "seconds",
           "mps_fp16", "precision_fallback", "error", "location", "source", "runtime", "phase", "code"}
_token = re.compile(r"[A-Za-z0-9_.:+-]{1,80}")


def raw_log(path, data=b"", *, reset=False):
    """Preserve the recent tail even when a resident worker runs for days."""
    try:
        with _lock:
            if path.is_symlink():
                return
            with path.open("wb" if reset else "a+b") as stream:
                data = data[-RAW_LIMIT:]
                if stream.tell() + len(data) > RAW_LIMIT:
                    keep = min(RAW_LIMIT // 2, RAW_LIMIT - len(data))
                    stream.seek(-keep, 2)
                    tail = stream.read(keep)
                    stream.truncate(0)
                    stream.write(tail)
                stream.write(data)
    except OSError:
        pass


def record(event, **fields):
    """Never pass exception messages, full jobs, project data or filenames here."""
    values = [datetime.now(timezone.utc).isoformat(timespec="seconds"), __version__, event]
    for key, value in fields.items():
        if key in _fields and value is not None and _token.fullmatch(str(value)):
            values.append(f"{key}={value}")
    try:
        with _lock:
            path = home() / "diagnostics.log"
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.is_symlink():
                return
            if path.exists() and path.stat().st_size >= _LIMIT:
                path.replace(path.with_suffix(".log.1"))
            with path.open("a", encoding="utf8") as stream:
                print(" ".join(values), file=stream)
    except OSError:
        pass  # Diagnostics must not break a render or installation.


def report(hardware):
    backend = "rocm" if hardware.get("rocm") else hardware.get("backend", "unknown")
    rows = [
        f"Loxi Singer Studio {__version__}",
        f"{platform.system()} {platform.release()} {platform.machine()} / UI Python {platform.python_version()}",
        f"Backend {backend} / RAM (GiB) {hardware.get('memory', '?')} / VRAM (MiB) {hardware.get('total', '?')}",
    ]
    if backend in ("cuda", "rocm"):
        rows.append(f"GPU {hardware.get('chip', '?')} / Driver {hardware.get('driver', '?')}")
    rows.append("")
    with _lock:
        for name in ("diagnostics.log.1", "diagnostics.log"):
            path = home() / name
            if not path.is_file() or path.is_symlink():
                continue
            try:
                with path.open("rb") as f:
                    rows.append(f.read(_LIMIT + 2048).decode("utf8", errors="replace"))
            except OSError:
                continue
    return "\n".join(rows)


def install_hook():
    previous = sys.excepthook

    def unhandled(kind, error, tb):
        while tb and tb.tb_next:
            tb = tb.tb_next
        location = f"{tb.tb_frame.f_globals.get('__name__', 'unknown')}:{tb.tb_lineno}" if tb else None
        record("ui.exception", error=kind.__name__, location=location)
        previous(kind, error, tb)

    sys.excepthook = unhandled
    record("app.start")


def show_report(window):
    from PySide6.QtCore import QIODevice, QSaveFile, QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QLabel,
                                   QMessageBox, QPlainTextEdit, QVBoxLayout)
    from .i18n import tr

    dialog = QDialog(window)
    dialog.setWindowTitle(tr("诊断报告"))
    dialog.resize(660, 430)
    layout = QVBoxLayout(dialog)
    info = QLabel(tr("仅保存下方内容，不会自动上传。原始日志可能包含文件路径，请检查后再分享。"))
    info.setWordWrap(True)
    layout.addWidget(info)
    preview = QPlainTextEdit()
    preview.setReadOnly(True)
    preview.setPlainText(report(window.hardware))
    preview.verticalScrollBar().setValue(preview.verticalScrollBar().maximum())
    layout.addWidget(preview)
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    layout.addWidget(buttons)
    buttons.rejected.connect(dialog.reject)

    def save():
        name, _ = QFileDialog.getSaveFileName(
            dialog, tr("保存诊断报告"), f"Loxi-Studio-{__version__}-diagnostics.txt", "*.txt"
        )
        if not name:
            return
        data = preview.toPlainText().encode("utf8")
        target = QSaveFile(name)
        if not (target.open(QIODevice.WriteOnly) and target.write(data) == len(data) and target.commit()):
            QMessageBox.warning(dialog, tr("保存诊断报告"), target.errorString())
            return
        dialog.accept()

    def open_folder():
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(home()))):
            QMessageBox.information(dialog, tr("日志文件夹"), str(home()))

    buttons.addButton(tr("打开日志文件夹"), QDialogButtonBox.ActionRole).clicked.connect(open_folder)
    buttons.addButton(tr("保存报告…"), QDialogButtonBox.AcceptRole).clicked.connect(save)
    dialog.exec()
    dialog.deleteLater()
