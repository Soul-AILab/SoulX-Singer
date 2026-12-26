"""Relocate Studio-owned model files without moving the entire user directory."""
import hashlib
import os
from pathlib import Path
import shutil
from threading import Event

from PySide6.QtWidgets import QWidget, QLineEdit, QLabel, QPushButton, QHBoxLayout
from PySide6.QtCore import QThread, Signal

from . import models
from .i18n import tr


def managed_paths(paths):
    root = models.model_root(paths).resolve()
    for key, entry in models.CATALOG.items():
        if paths.get(key):
            continue
        names = {f["name"]: f["size"] for f in entry["files"]}
        if key in models.ORIGINAL:
            legacy, size = models.ORIGINAL[key]
            names[legacy] = size
        if key == "svc":
            active = models.managed_files(key, paths)[0]
            checkpoint = root / key / active["name"]
            if ("revision" in active and checkpoint.is_file() and checkpoint.resolve() == checkpoint
                    and checkpoint.stat().st_size == active["size"]):
                names[active["name"]] = active["size"]
                names["active.json"] = (root / key / "active.json").stat().st_size
        for name in sorted(names):
            relative = Path(key) / name
            path = root / relative
            if path.is_file() and path.resolve() == path and path.stat().st_size == names[name]:
                yield relative


def stamp(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class MoveModels(QThread):
    progress = Signal(int)
    components = ()

    def __init__(self, source, destination, files):
        super().__init__()
        self.source, self.destination = source, destination
        self.files = files
        self.stopped = Event()
        self.error = ""
        self.verified = False
        self.created = {}
        self.originals = {}

    def cancel(self):
        self.stopped.set()

    def run(self):
        try:
            self.copy_files()
            if any(stamp(p) != expected for p, expected in self.created.items()):
                raise ValueError(tr("文件校验失败，原文件已保留。"))
            self.verified = True
        except (OSError, ValueError) as exc:
            self.error = str(exc)

    def copy_files(self):
        for relative in self.files:
            target = self.destination / relative
            if target.resolve() != target or target.exists():
                raise FileExistsError(tr("目标位置已有同名文件或链接，请选择空目录。") + str(target))
            self.originals[self.source / relative] = stamp(self.source / relative)
        total = sum(s[2] for s in self.originals.values())
        if shutil.disk_usage(self.destination).free < total:
            raise OSError(tr("模型目录可用空间不足，请更改位置或释放空间。"))
        done = 0
        last = -1
        for path, before in self.originals.items():
            target = self.destination / path.relative_to(self.source)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with path.open("rb") as src, target.open("xb") as dst:
                try:
                    while data := src.read(2**20):
                        if self.stopped.is_set():
                            raise InterruptedError(tr("已取消"))
                        dst.write(data)
                        digest.update(data)
                        done += len(data)
                        percent = done * 99 // max(1, total)
                        if percent != last:
                            self.progress.emit(percent)
                            last = percent
                    dst.flush()
                    os.fsync(dst.fileno())
                finally:
                    dst.close()
                    self.created[target] = stamp(target)
            if stamp(path) != before or models.file_digest(target, self.stopped.is_set) != digest.hexdigest():
                raise ValueError(tr("文件校验失败，原文件已保留。"))

    def cleanup(self, committed):
        # Only the GUI can commit the settings. A cancelled/failed move keeps
        # every original. Never recursively delete a user-selected folder.
        for path, before in (self.originals if committed else self.created).items():
            try:
                if committed:
                    copy = self.destination / path.relative_to(self.source)
                    if stamp(copy) != self.created[copy]:
                        yield path
                        continue
                if stamp(path) == before and path.resolve() == path:
                    path.unlink()
                else:
                    yield path
            except OSError:
                yield path


class LocationRow(QWidget):
    def __init__(self, library):
        super().__init__()
        self.library = library
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(tr("模型位置"), objectName="fieldlabel"))
        self.path = QLineEdit(readOnly=True)
        layout.addWidget(self.path, 1)
        self.button = QPushButton()
        self.button.clicked.connect(self.choose)
        layout.addWidget(self.button)
        library.changed.connect(self.refresh)
        self.refresh()

    def choose(self):
        self.library.choose_folder(self.window())

    def refresh(self):
        lib = self.library
        task = lib.tasks.get("move")
        text = str(models.model_root(lib.settings["paths"]))
        self.path.setToolTip(text)
        if task:
            text = tr("正在迁移并校验模型… {}%").format(lib.move_percent)
        if self.path.text() != text:
            self.path.setText(text)
        self.button.setText(tr("取消迁移") if task else tr("更改位置…"))
        self.button.setEnabled(not task.stopped.is_set() if task else not lib.model_tasks())
