"""Manual checks only. The model repository also publishes non-Studio releases."""

import json
import re
from urllib.error import HTTPError
from urllib.request import Request

from PySide6.QtCore import QObject, QThreadPool, QUrl, Slot
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QMessageBox

from . import __version__, models
from .i18n import tr
from .runtime import Probe

GITHUB = "https://github.com/Soul-AILab/SoulX-Singer"
RELEASES = GITHUB + "/releases"
_API = "https://api.github.com/repos/Soul-AILab/SoulX-Singer/releases"
_TAG = re.compile(r"studio-v([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})")
_LIMIT = 8 * 1024 * 1024


def latest_release():
    best = None
    for page in range(1, 6):
        request = Request(f"{_API}?per_page=100&page={page}", headers={
            "Accept": "application/vnd.github+json", "User-Agent": "Loxi-Singer-Studio",
        })
        try:
            response = models.open_download(request, timeout=8)
        except HTTPError as exc:
            if exc.code == 429 or (exc.code == 403 and (
                exc.headers.get("X-RateLimit-Remaining") == "0" or "rate limit" in str(exc).lower()
            )):
                return "rate-limited"
            raise
        with response:
            body = response.read(_LIMIT + 1)
            if len(body) > _LIMIT:
                raise ValueError("Release list too large")
            rows = json.loads(body)
            more = 'rel="next"' in response.headers.get("Link", "")
        if not isinstance(rows, list):
            raise ValueError("Invalid release list")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("tag_name"), str):
                raise ValueError("Invalid release")
            tag = _TAG.fullmatch(row["tag_name"])
            if tag and not row.get("draft") and not row.get("prerelease"):
                version = tuple(map(int, tag.groups()))
                if not best or version > best[0]:
                    best = (version, tag.group())
        if not more:
            return best
    raise ValueError("Incomplete release list")


class ReleaseNotice(QObject):
    def __init__(self, window, menu):
        super().__init__(window)
        self.window = window
        self.check = QAction(tr("检查更新…"), menu)
        self.check.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
        menu.addAction(self.check)
        self.check.triggered.connect(self.start)
        self.browse = menu.addAction(tr("查看 GitHub 发布版本…"))
        self.browse.triggered.connect(lambda: self.open_link(RELEASES))
        menu.addSeparator()
        self.star = menu.addAction(tr("喜欢我们的Singer模型吗？为开源模型点个Star！"))
        self.star.triggered.connect(lambda: self.open_link(GITHUB))

    def start(self):
        if not self.check.isEnabled():
            return
        self.check.setEnabled(False)
        self.check.setText(tr("正在检查更新…"))
        QThreadPool.globalInstance().start(Probe(latest_release, self.show_result))

    @Slot(object)
    def show_result(self, latest):
        self.check.setEnabled(True)
        self.check.setText(tr("检查更新…"))
        if not self.window.isVisible():
            return
        url = RELEASES
        if latest == "rate-limited":
            message = tr("GitHub 暂时限制了检查次数。请稍后再试，或直接查看发布页。")
        elif isinstance(latest, str):
            message = tr("无法检查更新。请检查网络连接，或稍后重试。")
        elif not latest:
            message = tr("GitHub 上暂时没有 Studio 正式版。")
        elif latest[0] > tuple(map(int, __version__.split("."))):
            message = tr("发现新版本 v{}").format(latest[1].removeprefix("studio-v"))
            url += "/tag/" + latest[1]
        else:
            message = tr("当前已是最新版本。")
        dialog = QMessageBox(self.window)
        dialog.setWindowTitle(tr("检查更新"))
        dialog.setText(message)
        dialog.setInformativeText("Loxi Singer Studio v" + __version__)
        visit = dialog.addButton(tr("查看发布页"), QMessageBox.ActionRole)
        visit.clicked.connect(lambda: self.open_link(url))
        dialog.addButton(QMessageBox.Close)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def open_link(self, url):
        if not QDesktopServices.openUrl(QUrl(url)):
            self.window.status(tr("无法打开浏览器，请检查系统默认浏览器"))
