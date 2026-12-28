"""Scratch SVS takes are private to one editor, never a project's media store."""

from contextlib import suppress
from pathlib import Path
import re
import shutil
import stat
from uuid import uuid4

from PySide6.QtCore import QLockFile

from .i18n import tr
from .models import home
from .project import render_key

MAX_BYTES = 1024**3
MAX_TAKES = 100
_ID = re.compile("[0-9a-f]{32}")


def _directory(path):
    # On Windows a junction is not reported as a symbolic link by Python 3.10.
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _lock(folder):
    lock = QLockFile(str(folder / ".owner"))
    lock.setStaleLockTime(0)  # A long session must not expire while its process is alive.
    return lock if lock.tryLock(0) else None


def _remove_take(folder):
    # Never recursively delete arbitrary content, including files saved by the user.
    if _ID.fullmatch(folder.name) and _directory(folder):
        for name in ("prompt_segment.wav", "vocal.wav"):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()


def _clear(session):
    with suppress(OSError):
        for child in session.iterdir():
            with suppress(OSError):
                _remove_take(child)


class Previews:
    def __init__(self):
        self.root = home() / "preview-cache"
        self.session = self.root / uuid4().hex
        self.owner = None

    def reap(self):
        """Reclaim crashed sessions. Concurrent editor windows keep their own lock."""
        with suppress(OSError):
            if not _directory(self.root):
                return
            for folder in self.root.iterdir():
                if not _ID.fullmatch(folder.name) or not _directory(folder):
                    continue
                if lock := _lock(folder):
                    _clear(folder)
                    lock.unlock()
                    with suppress(OSError):
                        folder.rmdir()

    def output(self):
        if not self.owner:
            self.session.mkdir(parents=True, exist_ok=True)
            self.owner = _lock(self.session)
            if not self.owner:
                raise OSError(tr("无法锁定试听缓存目录。"))
        return str(self.session / uuid4().hex)

    def keep(self, path):
        """A bounced take must survive closing Studio and restoring recovery.json."""
        src = Path(path)
        if src.parent.parent != self.session:
            return path
        dest = home() / "renders" / src.parent.name / "vocal.wav"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            try:
                shutil.copyfile(src, tmp)
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        return str(dest)

    def trim(self, window):
        if not self.owner or window.worker.busy or window.deferred_result is not None:
            return
        with suppress(OSError):
            paths = {Path(path): key for key, path in window.renders.items() if path}
            takes = []
            for folder in self.session.iterdir():
                if not _ID.fullmatch(folder.name) or not _directory(folder):
                    continue
                vocal = folder / "vocal.wav"
                if vocal not in paths:
                    with suppress(OSError):
                        _remove_take(folder)
                    continue
                (folder / "prompt_segment.wav").unlink(missing_ok=True)
                stat = vocal.stat()
                takes.append((stat.st_mtime_ns, paths[vocal], folder, stat.st_size))
            total, count = sum(t[-1] for t in takes), len(takes)
            if total <= MAX_BYTES and count <= MAX_TAKES:
                return
            # Current playback, export and the source of an edited F0 curve take
            # priority over the budget, even for a single unusually large project.
            active = set()
            for track in window.project.tracks:
                for clip in track.clips:
                    if track.kind == "midi" and clip.notes:
                        score = window.project.score(track, clip)
                        active.update((render_key(score), render_key(score.midi_only())))
            for _, key, folder, size in sorted(takes):
                if total <= MAX_BYTES and count <= MAX_TAKES:
                    break
                if key in active:
                    continue
                with suppress(OSError):
                    _remove_take(folder)
                    for mapping in (window.renders, window.render_f0, window.render_recipes):
                        mapping.pop(key, None)
                    total -= size
                    count -= 1

    def close(self):
        if self.owner:
            _clear(self.session)
            self.owner.unlock()
            self.owner = None
            with suppress(OSError):
                self.session.rmdir()
