"""Transport peak readout and the centered publisher link."""

import math
import time

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import QAbstractButton, QLabel

from .i18n import tr


class FooterLink(QLabel):
    URL = "https://www.loxinity.com/"

    def __init__(self, bar):
        super().__init__(bar)
        self.recolor(False)
        self.setToolTip(self.URL)
        self.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.linkActivated.connect(lambda _: QDesktopServices.openUrl(QUrl(self.URL)))
        bar.installEventFilter(self)
        bar.messageChanged.connect(self.place)
        self.place()

    def recolor(self, light):
        ink = "#575274" if light else "#b9bfd0"
        self.setText(f'<a href="{self.URL}" style="color:{ink};text-decoration:none">'
                     'Powered by Loxinity（洛希无限）</a>')

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.FontChange, QEvent.LayoutRequest):
            self.place()
        return False

    def place(self, *_):
        bar = self.parentWidget()
        self.adjustSize()
        x = (bar.width() - self.width()) // 2
        self.move(x, (bar.height() - self.height()) // 2)
        self.setVisible(x > max(345, bar.fontMetrics().horizontalAdvance(bar.currentMessage()) + 18))


class MasterMeter(QAbstractButton):
    """Stereo sample peaks, -60..0 dBFS. Hold peaks for 800 ms."""

    def __init__(self, player):
        super().__init__()
        self.player = player
        self.setFixedSize(211, 18)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(tr("主输出峰值 · 左 / 右 · dBFS"))
        self.level = [-60., -60.]
        self.peak = self.level.copy()
        self.until = [0., 0.]
        self.last = time.monotonic()
        self.timer = QTimer(self, interval=40)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.setToolTip("Master FX · " + self.accessibleName())

    def refresh(self):
        peaks = self.player.peaks
        if not peaks and max(self.peak) <= -60:
            return
        now = time.monotonic()
        decay = min(6, (now - self.last) * 36)
        self.last = now
        values = [0., 0.]
        while peaks:
            frame = peaks.popleft()
            for i in range(2):
                values[i] = max(values[i], frame[i])
        for i in range(2):
            db = 20 * math.log10(max(0.001, values[i]))
            self.level[i] = max(db, self.level[i] - decay)
            if db >= self.peak[i]:
                self.until[i] = now + 0.8
                self.peak[i] = db
            elif now >= self.until[i]:
                self.peak[i] = max(self.level[i], self.peak[i] - decay)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        painter.drawText(0, 0, 53, 18, Qt.AlignCenter, "Master FX")
        painter.translate(54, 0)
        for i, level in enumerate(self.level):
            for j in range(30):
                color = "#df4949" if j >= 29 else "#e49c19" if j >= 24 else "#24ab86"
                lit = j < (60 + level) / 2 or j == min(29, math.ceil((60 + self.peak[i]) / 2) - 1)
                painter.fillRect(2 + j * 4, 2 + 8 * i, 3, 6, QColor(color if lit else "#50778195"))
        high = max(self.peak)
        if high >= 0:
            painter.setPen(QColor("#df4949"))
        value = f"{high:+.0f}" if high > -60 else "−∞"
        painter.drawText(121, 0, 36, 18, Qt.AlignCenter, value + " dB")
