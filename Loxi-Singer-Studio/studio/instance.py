"""Deliver desktop open requests to the workbench that owns this user profile."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QTimer, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from .models import home

_LIMIT = 128 * 1024


class StudioInstance(QObject):
    def __init__(self, app):
        super().__init__(app)
        # A QA profile must never forward a test document to the user's window.
        profile = os.path.normcase(str(home().resolve()))
        self.name = "loxi-studio-" + hashlib.sha256(os.fsencode(profile)).hexdigest()[:24]
        cache = Path(QStandardPaths.writableLocation(QStandardPaths.GenericCacheLocation))
        cache.mkdir(parents=True, exist_ok=True)
        self.lock = QLockFile(str(cache / (self.name + ".lock")))
        self.lock.setStaleLockTime(0)  # Keep a live window's lock even after hours.
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.UserAccessOption)
        self.server.newConnection.connect(self.accept)
        app.aboutToQuit.connect(self.close)

    def primary(self, path):
        """Acquire ownership before constructing a workbench or starting a worker."""
        restarting = os.environ.pop("LOXI_STUDIO_RESTART", "") == "1"
        if not self.lock.tryLock(15000 if restarting else 0):
            if self.lock.error() != QLockFile.LockFailedError:
                raise OSError("Could not lock the Studio profile")
            if not restarting and self.forward(path):
                return False
            # The old process may have just quit. Never create a duplicate on timeout.
            if not self.lock.tryLock(0):
                raise OSError("Studio is not responding")
        # Only the lock owner may remove a Unix socket left by an unclean exit.
        if os.name != "nt":
            QLocalServer.removeServer(self.name)
        if not self.server.listen(self.name):
            self.lock.unlock()
            raise OSError(self.server.errorString())
        return True

    def forward(self, path):
        data = json.dumps(str(Path(path).absolute()) if path else "", ensure_ascii=False).encode() + b"\n"
        if len(data) > _LIMIT:
            return False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            client = QLocalSocket()
            client.connectToServer(self.name)
            if not client.waitForConnected(300):
                time.sleep(0.05)
                continue
            if sys.platform == "win32":
                # Explorer started this process in the foreground. Pass that right on.
                import ctypes
                pid, _, _ = self.lock.getLockInfo()
                if pid > 0:
                    ctypes.windll.user32.AllowSetForegroundWindow(pid)
            if client.write(data) != len(data):
                return False
            client.flush()
            if not client.bytesAvailable():
                client.waitForReadyRead(15000)
            return bytes(client.readAll()) == b"OK"
        return False

    def accept(self):
        while self.server.hasPendingConnections():
            peer = self.server.nextPendingConnection()
            peer.setReadBufferSize(_LIMIT + 1)
            peer.disconnected.connect(peer.deleteLater)
            peer.readyRead.connect(self.receive)
            QTimer.singleShot(10000, peer, peer.abort)
            if peer.bytesAvailable():
                self.read_request(peer)

    @Slot()
    def receive(self):
        self.read_request(self.sender())

    def read_request(self, peer):
        if peer.bytesAvailable() > _LIMIT:
            peer.abort()
            return
        if not peer.canReadLine():
            return
        try:
            path = json.loads(bytes(peer.readLine()).decode())
            if not isinstance(path, str) or "\0" in path:
                raise ValueError
            if path and (not Path(path).is_absolute() or Path(path).suffix.lower() != ".sxstudio"):
                raise ValueError
        except (ValueError, RecursionError):
            peer.abort()
            return
        # Acknowledge receipt without blocking the launcher on the user's save prompt.
        peer.write(b"OK")
        peer.disconnectFromServer()
        self.parent().request_open(path)

    def close(self):
        if self.server.isListening():
            self.server.close()
            self.lock.unlock()
