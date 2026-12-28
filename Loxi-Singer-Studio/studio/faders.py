"""Channel strip controls. The track owns the mix, the sliders only preview values."""

from . import theme
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSlider
)
from PySide6.QtCore import QPointF, QRectF, QSize
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

from .arranger import audio_meta
from .i18n import tr


class Fader(QSlider):
    def __init__(self, key, commit):
        super().__init__(Qt.Horizontal)
        self.default = 100 if key == "gain" else 0
        self.setRange(self.default - 100, self.default + 100)
        self.setTracking(False)
        self.setCursor(Qt.PointingHandCursor)
        self.valueChanged.connect(lambda value: commit(key, value / 100))
        self.setFixedHeight(20)
        theme.style(self, "QSlider {background:transparent;}")
        if key == "pan":
            theme.style(self, """
                QSlider {background:transparent;}
                QSlider::sub-page:horizontal {background:transparent;}
                QSlider::groove:horizontal {background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 $pan, stop:0.485 $pan, stop:0.49 $panCenter,
                    stop:0.51 $panCenter, stop:0.515 $pan, stop:1 $pan);}
            """)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setValue(self.default)
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        # Scrolling the arrangement must never change the mix accidentally.
        event.ignore()


class GainReadout(QLineEdit):
    def __init__(self, slider):
        super().__init__()
        self.slider = slider
        self.setFixedSize(38, 20)
        self.setAlignment(Qt.AlignCenter)
        self.setAccessibleName(tr("音量"))
        self.setToolTip(tr("双击输入音量（0–200），回车确认，Esc 取消"))
        theme.style(self, """
            QLineEdit {padding:0; min-height:0; font-size:11px; border-radius:4px;}
            QLineEdit:read-only {background:transparent; border:none; color:$dim;}
        """)
        self.validator_int = QIntValidator(0, 200, self)
        self.finish()

    def finish(self):
        self.setValidator(None)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setText(f"{self.slider.value()}%")

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton or not self.isReadOnly():
            return super().mouseDoubleClickEvent(event)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setReadOnly(False)
        self.setCursor(Qt.IBeamCursor)
        self.setValidator(self.validator_int)
        self.setText(str(self.slider.value()))
        self.setFocus()
        self.selectAll()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            if event.key() != Qt.Key_Escape:
                if not self.hasAcceptableInput():
                    self.selectAll()
                    return
                self.slider.setValue(self.validator_int.locale().toInt(self.text())[0])
            self.finish()
            self.clearFocus()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        if not self.isReadOnly():
            self.finish()
        super().focusOutEvent(event)


def monitor_icon(piano, active):
    pix = QPixmap(32, 32)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    ink = QColor(theme.colors()["pianoInk" if piano else "monitorInk"] if active else theme.colors()["muted"])
    if piano:
        p.setPen(QPen(ink, 1.15))
        p.drawRoundedRect(QRectF(2, 3, 12, 10), 1.5, 1.5)
        for x in (6, 10):
            p.fillRect(QRectF(x-1, 3, 2.1, 5.8), ink)
            p.drawLine(QPointF(x, 8.5), QPointF(x, 13))
    else:
        p.setPen(QPen(ink, 1.4, Qt.SolidLine, Qt.RoundCap))
        for i, h in enumerate((3, 8, 12, 6, 9, 3)):
            p.drawLine(QPointF(3+i*2, 8-h/2), QPointF(3+i*2, 8+h/2))
    p.end()
    return pix


class MonitorSwitch(QFrame):
    def __init__(self, commit):
        super().__init__()
        self.setObjectName("monitorSwitch")
        theme.style(self, """
            QFrame#monitorSwitch {background:$soft; border-radius:7px;}
            QPushButton {background:transparent; color:$dim; font-size:11px;
                min-height:0; padding:0; border:0; border-radius:5px;}
            QPushButton:hover {background:$hover;}
            QPushButton:checked {color:$monitorInk; background:$monitorFill; font-weight:600;}
            QPushButton#piano:checked {color:$pianoInk; background:$pianoFill;}
        """)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(0)
        self.group = QButtonGroup(self)
        for i, (key, label, hint) in enumerate((
            ("voice", tr("人声"), tr("试听合成人声。未合成且关闭自动合成时，用钢琴临时试听。")),
            ("piano", tr("钢琴"), tr("只试听本轨音符，跳过自动合成。导出仍使用合成人声。")),
        )):
            b = QPushButton(label, objectName=key)
            b.setToolTip(hint)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            b.setIconSize(QSize(16, 16))
            b.setFixedSize(52, 21)
            self.group.addButton(b, i)
            row.addWidget(b)
        self.refresh_icons()
        self.setFixedSize(108, 25)
        self.group.idClicked.connect(lambda i: commit("monitor", ("voice", "piano")[i]))

    def refresh_icons(self):
        for i, b in enumerate(self.group.buttons()):
            icon = QIcon()
            for mode in (QIcon.Normal, QIcon.Active):
                icon.addPixmap(monitor_icon(i, False), mode, QIcon.Off)
                icon.addPixmap(monitor_icon(i, True), mode, QIcon.On)
            b.setIcon(icon)


class MixRow(QHBoxLayout):
    def __init__(self, commit, preview, midi):
        super().__init__()
        self.preview = preview
        self.setContentsMargins(6, 0, 3, 0)
        self.setSpacing(3)
        self.monitor = MonitorSwitch(commit) if midi else None
        if midi:
            self.addWidget(self.monitor)
        else:
            self.channels = self.label(108)
            self.channels.setToolTip(tr("素材声道 · 轨道输出为立体声"))
        self.gain = self.add_fader("gain", tr("音量"), tr("双击恢复至 100%"), commit)
        self.pan = self.add_fader(
            "pan", tr("声像"), tr("左 / 右平衡 · 双击回到中央"), commit
        )

    def label(self, width):
        label = QLabel()
        label.setFixedWidth(width)
        label.setAlignment(Qt.AlignCenter)
        theme.style(label, "font-size:11px;color:$dim;")
        self.addWidget(label)
        return label

    def add_fader(self, key, name, hint, commit):
        self.label(29).setText(name)
        fader = Fader(key, commit)
        fader.setAccessibleName(name)
        fader.setToolTip(hint)
        self.addWidget(fader, 3 if key == "gain" else 2)
        if key == "gain":
            self.readout = readout = GainReadout(fader)
            self.addWidget(readout)
        else:
            readout = self.label(32)

        def display(value):
            if key == "gain":
                if not readout.isReadOnly():
                    return
                text = f"{value}%"
            else:
                text = ("L" if value < 0 else "R") + str(abs(value)) if value else "C"
            readout.setText(text)

        fader.sliderMoved.connect(display)
        fader.sliderMoved.connect(lambda value: self.preview(key, value / 100))
        fader.valueChanged.connect(display)
        fader.display = display
        return fader

    def sync(self, track, recording):
        self.readout.setEnabled(not recording)
        for fader, value in ((self.gain, track.gain), (self.pan, track.pan)):
            fader.setEnabled(not recording)
            if not fader.isSliderDown():
                with QSignalBlocker(fader):
                    fader.setValue(round(100 * value))
                    fader.display(fader.value())
        if self.monitor:
            self.monitor.setEnabled(not recording)
            self.monitor.group.button(int(track.monitor == "piano")).setChecked(True)
            return
        counts = {audio_meta(c.path)[2] for c in track.clips if c.path}
        if not counts:
            label = tr("空轨")
        elif len(counts) > 1:
            label = tr("混合")
        else:
            n = counts.pop()
            label = {0: "—", 1: tr("单声道"), 2: tr("立体声")}.get(n, f"{n} ch")
        self.channels.setText(label)
