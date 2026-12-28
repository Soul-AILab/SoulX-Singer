"""The inspector and the library use the same sample-range transport."""

import math
import time
from . import theme
from PySide6.QtCore import Qt, QTimer, Signal, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .arranger import waveform, audio_meta
from .theme import MONO
from .i18n import tr


def stamp(value):
    centis = round(value * 100)
    return f"{centis // 6000:02}:{(centis // 100) % 60:02}.{centis % 100:02}"


class PromptWave(QWidget):
    moved = Signal(float)
    bounds = Signal(float, float)
    error = Signal(str)

    def __init__(self, player, button, compact=False):
        super().__init__()
        self.player = player
        self.button = button
        self.compact = compact
        self.timer = QTimer(self, interval=24, timerType=Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        self.media = None
        self.peaks = []
        self.curve = []
        self.duration = self.start = self.end = self.position = 0.0
        self.drag = None
        self.setMinimumWidth(60)
        self.setFixedHeight(64 if compact else 148)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setToolTip(
            tr("点击或拖动定位，右键回到起点")
            + ("" if compact else tr("。拖动两侧手柄或按住 Shift 拖选裁剪范围。"))
        )

    def load(self, path, curve=()):
        self.stop()
        self.media = path
        self.curve = curve
        self.drag = None
        self.duration = audio_meta(str(path))[0] if path else 0.0
        self.peaks = waveform(str(path)) if self.duration else []
        if len(self.peaks):
            # Reference previews still use the full panel for quiet samples.
            self.peaks = self.peaks / (self.peaks.max() or 1.)
        self.button.setEnabled(bool(self.duration))
        self.select(0, self.duration)

    def select(self, left, right):
        self.stop()
        self.start = max(0, min(left, self.duration))
        self.end = max(self.start, min(right, self.duration))
        self._move(self.start)
        self.bounds.emit(self.start, self.end)

    def _move(self, seconds):
        self.position = min(self.end, max(self.start, seconds))
        self.moved.emit(self.position)
        self.update()

    def stop(self, reset=True):
        self.timer.stop()
        self.player.stop_reference()
        if reset:
            self._move(self.start)
        self.button.setText(tr("试听") if reset or self.position == self.start else tr("继续"))

    def play(self):
        if self.timer.isActive():
            self.stop(False)
            return
        if not self.duration:
            return
        if self.end - self.position < 0.01:
            self._move(self.start)
        try:
            self.player.play_reference(self.media, self.position, self.end)
            self.origin = time.monotonic() - self.position
            self.button.setText(tr("暂停"))
            self.timer.start()
        except Exception as exc:
            self.stop()
            self.error.emit(str(exc))

    def advance(self):
        try:
            if not self.player.reference_playing():
                self.stop()
                return
            self._move(time.monotonic() - self.origin)
        except Exception as exc:
            self.stop()
            self.error.emit(str(exc))

    def seek(self, seconds):
        resume = self.timer.isActive()
        self.stop(False)
        self._move(seconds)
        if resume and self.position < self.end:
            self.play()

    def _x(self, seconds):
        return 9 + (self.width() - 18) * seconds / (self.duration or 1)

    def seconds_at(self, event):
        return max(
            0.0,
            min(
                self.duration,
                self.duration * (event.position().x() - 9) / (self.width() - 18),
            ),
        )

    def handle(self, event):
        if not self.compact:
            for name in ("start", "end"):
                if abs(event.position().x() - self._x(getattr(self, name))) < 8:
                    return name
        return "seek"

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.stop()
        elif event.button() == Qt.LeftButton and self.duration:
            self.resume = self.timer.isActive()
            self.stop(False)
            self.drag = self.handle(event)
            if not self.compact and event.modifiers() & Qt.ShiftModifier:
                self.drag = "range"
                self.anchor = self.seconds_at(event)
            if self.drag == "seek":
                self._move(self.seconds_at(event))

    def mouseMoveEvent(self, event):
        self.setCursor(
            Qt.SizeHorCursor if self.handle(event) != "seek" else Qt.PointingHandCursor
        )
        t = self.seconds_at(event)
        if self.drag == "seek":
            self._move(t)
        elif self.drag == "start":
            self.select(min(t, self.end - 0.1), self.end)
        elif self.drag == "end":
            self.select(self.start, max(t, self.start + 0.1))
        elif self.drag == "range" and abs(t - self.anchor) >= 0.1:
            self.select(*sorted((self.anchor, t)))

    def mouseReleaseEvent(self, event):
        if self.drag and event.button() == Qt.LeftButton:
            self.mouseMoveEvent(event)
            if self.drag == "seek" and self.resume and self.position < self.end:
                self.play()
            self.drag = None

    def paintEvent(self, event):
        tones = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(tones["surface"]))
        p.drawRoundedRect(self.rect(), 9, 9)
        if not len(self.peaks):
            return
        w, h = self.width(), self.height()
        x0, x1, now = [self._x(t) for t in (self.start, self.end, self.position)]
        height = h - 21
        mid = 4 + (height * 0.3 if self.curve else height * 0.48)
        p.fillRect(QRectF(x0, 3, x1 - x0, height), QColor(tones["waveField"]))
        p.fillRect(QRectF(x0, 3, now - x0, height), QColor(tones["waveProgress"]))
        bars = (w - 18) // 3
        for i in range(bars):
            a = i * len(self.peaks) // bars
            b = max(a + 1, (i + 1) * len(self.peaks) // bars)
            amp = max(0.7, (mid - 6) * max(self.peaks[a:b]) ** 0.74)
            x = 9 + 3 * i
            color = (
                tones["panCenter"] if not x0 <= x <= x1 else tones["wavePlayed"] if x < now else tones["wave"]
            )
            p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(x, round(mid - amp), x, round(mid + amp))
        if self.curve:
            path = QPainterPath()
            previous = -1
            pitches = [(t, math.log2(hz)) for t, hz in self.curve if hz > 35]
            if pitches:
                low, high = min(v for _, v in pitches), max(v for _, v in pitches)
                for t, pitch in pitches:
                    y = (
                        height
                        - 4
                        - (pitch - low) / max(0.35, high - low) * height * 0.31
                    )
                    (path.moveTo if t - previous > 0.031 else path.lineTo)(
                        self._x(t), y
                    )
                    previous = t
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(tones["pitch"]), 1.5))
                p.drawPath(path)
        if not self.compact:
            for x in (x0, x1):
                p.fillRect(QRectF(x - 1, 3, 2, height), QColor(tones["accent"]))
                p.fillRect(QRectF(x - 4, mid - 9, 8, 18), QColor(tones["accent"]))
                p.fillRect(QRectF(x - 1, mid - 5, 2, 10), QColor(tones["contrast"]))
        p.fillRect(QRectF(now - 0.75, 2, 1.5, height + 2), QColor(tones["cursor"]))
        p.setFont(QFont(MONO))
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor(tones["cursor"]))
        p.drawText(9, h - 5, stamp(self.position))
        p.setPen(QColor(tones["dim"]))
        p.drawText(
            w - 9 - p.fontMetrics().horizontalAdvance(stamp(self.duration)),
            h - 5,
            stamp(self.duration),
        )
