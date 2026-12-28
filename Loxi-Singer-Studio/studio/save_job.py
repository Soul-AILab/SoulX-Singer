"""Keep the existing save/close contract without blocking the event loop on file I/O."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QProgressDialog

from .i18n import tr


def save_snapshot(parent, snapshot, path, cache):
    cancel = Event()
    progress = QProgressDialog(tr("正在保存工程与素材…"), tr("取消"), 0, 0, parent)
    progress.setWindowModality(Qt.WindowModal)
    progress.setMinimumDuration(500)
    progress.canceled.connect(cancel.set)
    progress.setValue(0)
    loop = QEventLoop()
    timer = QTimer(interval=20)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="save") as pool:
        job = pool.submit(snapshot.save, path, dict(parent.renders), dict(parent.render_f0),
                          dict(parent.render_recipes), cache=cache, cancel=cancel)
        try:
            timer.timeout.connect(lambda: loop.quit() if job.done() else None)
            timer.start()
            if not job.done():
                loop.exec()
            return job.result()
        finally:
            timer.stop()
            progress.reset()
            progress.deleteLater()
