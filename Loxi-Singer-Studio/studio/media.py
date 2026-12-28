"""Bundled MIDI browser and library entry point."""

import json
import shutil
from functools import lru_cache
from pathlib import Path

from . import theme
from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from . import audio, presets
from .voice_browser import VoiceBrowser
from .models import ENGINE
from .project import Project
from .score import LANGUAGES, import_midi
from .i18n import tr

MIDI = ENGINE / "examples/midi"


@lru_cache(maxsize=1)
def catalog():
    return json.loads((MIDI / "catalog.json").read_text(encoding="utf8"))


def load_song(entry):
    score = next(iter(import_midi(MIDI / (entry["id"] + ".mid")).values()))
    score.title = entry["title"]
    score.language = entry["language"]
    score.bpm = entry["bpm"]
    if score.language == "en":
        path = next((p for _, p in presets.voices() if p.name.startswith("EN")))
        score.reference = str(path)
        score.annotation = str(path.with_suffix(".json"))
    return score


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(110)
        self.media = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.colors()["surface"]))
        p.drawRoundedRect(self.rect(), 10, 10)
        if self.media is None:
            return
        w, h = self.width() - 28, self.height() - 26
        p.translate(14, 13)
        p.setPen(QColor(theme.colors()["border"]))
        for x in range(9):
            p.drawLine(x * w // 8, 0, x * w // 8, h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.colors()["accent"]))
        for n in self.media.notes:
            p.drawRoundedRect(
                QRectF(
                    w * n.tick / self.media.end,
                    (73 - n.pitch) * h / 15,
                    max(2, w * n.length / self.media.end - 2),
                    6,
                ),
                2,
                2,
            )


def Browser(window, voices=False):
    return VoiceBrowser(window) if voices else MidiBrowser(window)


class MidiBrowser(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle(tr("原创 MIDI 库"))
        self.resize(800, 540)
        self.player = audio.Player()
        self.data = None
        self.timer = QTimer(self, interval=150)
        self.timer.timeout.connect(self.tick)
        self.finished.connect(self.stop)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(14)
        top = QHBoxLayout()
        self.heading = QLabel(objectName="section")
        top.addWidget(self.heading)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("搜索标题或歌词"))
        top.addWidget(self.search, 1)
        self.lang = QComboBox()
        self.lang.addItem(tr("全部语言"), "")
        for code, title in LANGUAGES.items():
            self.lang.addItem(title, code)
        top.addWidget(self.lang)
        self.style_filter = QComboBox()
        self.style_filter.addItems(
            [tr("全部风格")] + sorted({e["style"] for e in catalog()})
        )
        top.addWidget(self.style_filter)
        outer.addLayout(top)
        layout = QHBoxLayout()
        self.items = QListWidget()
        self.items.setFixedWidth(265)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        layout.addWidget(self.items)
        card = QFrame(objectName="panel")
        body = QVBoxLayout(card)
        body.setContentsMargins(18, 18, 18, 18)
        body.setSpacing(10)
        layout.addWidget(card, 1)
        outer.addLayout(layout, 1)
        self.title = QLabel(objectName="project")
        self.info = QLabel(objectName="fieldlabel")
        body.addWidget(self.title)
        body.addWidget(self.info)
        self.preview = Preview()
        body.addWidget(self.preview)
        self.variant = QComboBox()
        self.variant.addItems([tr("歌词"), tr("ABC 谱")])
        body.addWidget(self.variant)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        body.addWidget(self.text, 1)
        buttons = QHBoxLayout()
        body.addLayout(buttons)
        self.listen = QPushButton(tr("试听"))
        self.listen.clicked.connect(self.play)
        buttons.addWidget(self.listen)
        buttons.addStretch()
        save = QPushButton(tr("另存…"))
        save.clicked.connect(self.save)
        buttons.addWidget(save)
        new = QPushButton(tr("新建工程"))
        new.clicked.connect(self.new_project)
        buttons.addWidget(new)
        self.use = QPushButton(tr("加入新轨"), objectName="accent")
        self.use.clicked.connect(self.insert)
        buttons.addWidget(self.use)
        self.items.currentItemChanged.connect(self.select)
        self.variant.currentIndexChanged.connect(self.select)
        self.search.textChanged.connect(self.refresh)
        self.lang.currentIndexChanged.connect(self.refresh)
        self.style_filter.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.items.clear()
        for e in catalog():
            if self.lang.currentData() and self.lang.currentData() != e["language"]:
                continue
            if (
                self.style_filter.currentIndex()
                and self.style_filter.currentText() != e.get("style")
            ):
                continue
            if (
                self.search.text().lower().strip()
                not in " ".join([e["title"], e["id"], *e.get("lyrics", [])]).lower()
            ):
                continue
            title = e["title"]
            title += (
                f"\n{LANGUAGES[e['language']]}   ·   {e['style']}   ·   {e['bpm']} BPM"
            )
            item = QListWidgetItem(title)
            item.setData(Qt.UserRole, e)
            self.items.addItem(item)
        self.heading.setText(f"{self.windowTitle()}   {self.items.count()}")
        self.use.parentWidget().setEnabled(bool(self.items.count()))
        self.items.setCurrentRow(0)
        self.select()

    def select(self, *args):
        self.stop()
        item = self.items.currentItem()
        if not item:
            self.title.setText(tr("没有匹配的素材"))
            self.info.clear()
            self.text.clear()
            self.preview.media = None
            self.preview.update()
            return
        self.data = e = item.data(Qt.UserRole)
        self.title.setText(e["title"])
        media = load_song(e)
        self.info.setText(
            tr("{}   ·   {} BPM   ·   {}/4   ·   {} 秒").format(LANGUAGES[e['language']], media.bpm, media.meter, f'{media.seconds(media.end):.1f}')
        )
        abc = (MIDI / (e["id"] + ".abc")).read_text(encoding="utf8")
        self.text.setPlainText(
            abc if self.variant.currentIndex() else "\n\n".join(e["lyrics"])
        )
        self.preview.media = media
        self.preview.update()

    def stop(self, *args):
        self.timer.stop()
        self.player.stop_reference()
        self.player.stop()
        self.listen.setText(tr("试听"))

    def play(self):
        if self.timer.isActive():
            return self.stop()
        try:
            self.player.play(audio.soundtrack(self.preview.media), 0)
            self.listen.setText(tr("停止"))
            self.timer.start()
        except Exception as exc:
            self.parent().warn(exc)

    def tick(self):
        if not (self.player.channel and self.player.channel.get_busy()):
            self.stop()

    def insert(self):
        w = self.parent()
        w.insert_scores([(self.data["title"], self.preview.media)])
        self.accept()

    def new_project(self):
        w = self.parent()
        if w.confirm_leave():
            w.load_project(Project.migrate(self.preview.media), confirm=False)
            self.accept()

    def save(self):
        name, kind = QFileDialog.getSaveFileName(
            self, tr("保存曲谱"), self.data["title"], tr("带歌词 MIDI (*.mid);;ABC 谱 (*.abc)")
        )
        if name:
            suffix = ".abc" if kind.startswith("ABC") else ".mid"
            try:
                shutil.copyfile(
                    MIDI / (self.data["id"] + suffix),
                    name if Path(name).suffix else name + suffix,
                )
            except OSError as exc:
                self.parent().warn(exc)
