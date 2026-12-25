"""Read queued PCM from the SDL library distributed with the playback driver."""

import ctypes as C
from pathlib import Path
import sys
import wave

from .audio import RATE, peak_bins

import pygame
from pygame._sdl2 import audio
from .i18n import tr


def devices():
    from .audio import Player

    Player().init()
    return audio.get_audio_device_names(True)


class AudioSpec(C.Structure):
    # SDL_AudioSpec; a null callback selects SDL's queued capture interface.
    _fields_ = [
        ("freq", C.c_int),
        ("format", C.c_uint16),
        ("channels", C.c_uint8),
        ("silence", C.c_uint8),
        ("samples", C.c_uint16),
        ("padding", C.c_uint16),
        ("size", C.c_uint32),
        ("callback", C.c_void_p),
        ("userdata", C.c_void_p),
    ]


def capture_driver():
    package = Path(pygame.__file__).parent
    if sys.platform == "win32":
        path = package / "SDL2.dll"
    elif sys.platform == "darwin":
        path = package / ".dylibs/libSDL2-2.0.0.dylib"
    else:
        path = audio.__file__
    driver = C.CDLL(str(path))
    driver.SDL_OpenAudioDevice.argtypes = [
        C.c_char_p,
        C.c_int,
        C.POINTER(AudioSpec),
        C.POINTER(AudioSpec),
        C.c_int,
    ]
    driver.SDL_OpenAudioDevice.restype = C.c_uint32
    driver.SDL_DequeueAudio.argtypes = [C.c_uint32, C.c_void_p, C.c_uint32]
    driver.SDL_DequeueAudio.restype = C.c_uint32
    driver.SDL_PauseAudioDevice.argtypes = [C.c_uint32, C.c_int]
    driver.SDL_CloseAudioDevice.argtypes = [C.c_uint32]
    driver.SDL_GetError.restype = C.c_char_p
    return driver


class Capture:
    def __init__(self, device, path):
        self.driver = capture_driver()
        spec = AudioSpec(freq=RATE, format=audio.AUDIO_S16LSB, channels=1, samples=1024)
        self.device = self.driver.SDL_OpenAudioDevice(
            device.encode() if device else None, 1, C.byref(spec), None, 0
        )
        if not self.device:
            raise OSError(self.driver.SDL_GetError().decode(errors="replace"))
        try:
            self.envelope = Envelope()
            self.buffer = C.create_string_buffer(32768)
            self.file = wave.open(str(path), "wb")
            self.file.setparams((1, 2, spec.freq, 0, "NONE", "not compressed"))
            self.driver.SDL_PauseAudioDevice(self.device, 0)
        except Exception:
            self.driver.SDL_CloseAudioDevice(self.device)
            raise

    def drain(self):
        while size := self.driver.SDL_DequeueAudio(
            self.device, self.buffer, len(self.buffer)
        ):
            data = self.buffer.raw[:size]
            self.file.writeframesraw(data)
            self.envelope.append(data)

    def close(self):
        if self.device:
            self.driver.SDL_PauseAudioDevice(self.device, 1)
            try:
                self.drain()
            finally:
                self.driver.SDL_CloseAudioDevice(self.device)
                self.device = 0
                self.file.close()


class Envelope:
    """Incremental peak bins for 16-bit mono PCM. Keep at most one partial bin."""

    def __init__(self, rate=RATE):
        self.rate = rate
        self.peaks = []
        self.pending = b""

    def append(self, data):
        import numpy as np

        raw = self.pending + data
        block = max(1, self.rate // 100)
        n = len(raw) // (2 * block) * block
        if n:
            x = np.frombuffer(raw, dtype="<i2", count=n).astype(np.float32)
            self.peaks.extend(peak_bins(x / 32768, block).tolist())
        self.pending = raw[n * 2 :]

    @property
    def seconds(self):
        frames = len(self.peaks) * max(1, self.rate // 100) + len(self.pending) // 2
        return frames / self.rate

    def snapshot(self):
        import numpy as np

        # Include the incomplete bin without consuming it before the next callback.
        peaks = np.asarray(self.peaks, dtype=np.float32)
        if len(self.pending) >= 2:
            tail = np.frombuffer(self.pending, dtype="<i2", count=len(self.pending) // 2)
            peaks = np.append(peaks, np.abs(tail.astype(np.float32)).max() / np.float32(32768))
        return peaks


def configure(window):
    from PySide6.QtWidgets import (
        QDialog,
        QDialogButtonBox,
        QFormLayout,
        QComboBox,
        QSpinBox,
        QPushButton,
        QHBoxLayout,
        QLabel,
    )
    from .midi_recording import ports
    from .roll import pitch_name

    if window.take:
        window.status(tr("请先结束录音再切换设备"))
        return
    dlg = QDialog(window)
    dlg.setWindowTitle(tr("音频设备"))
    dlg.setMinimumWidth(450)
    form = QFormLayout(dlg)
    form.setContentsMargins(20, 18, 20, 18)
    form.setSpacing(12)
    try:
        window.player.init()
        options = [
            ("audio_input", tr("录音输入"), tr("系统默认麦克风"), devices()),
            (
                "audio_output",
                tr("监听输出"),
                tr("系统默认输出"),
                audio.get_audio_device_names(False),
            ),
            ("midi_input", tr("MIDI 输入"), tr("电脑键盘 · A 至 K"), []),
        ]
    except Exception as exc:
        window.warn(exc)
        return
    boxes = {}
    for key, label, default, choices in options:
        combo = QComboBox()
        combo.addItem(default, "")
        for name in choices:
            combo.addItem(name, name)
        saved_device = window.settings.get(key, "")
        if saved_device and key != "midi_input" and combo.findData(saved_device) < 0:
            combo.addItem(saved_device + tr(" · 离线"), saved_device)
        combo.setCurrentIndex(max(0, combo.findData(saved_device)))
        boxes[key] = combo
        if key != "midi_input":
            form.addRow(label, combo)
    midi = window.midi
    midi.testing = True
    select = boxes["midi_input"]
    row = QHBoxLayout()
    row.addWidget(select, 1)
    scan = QPushButton(tr("重新扫描"))
    row.addWidget(scan)
    form.addRow(tr("MIDI 输入"), row)
    channel = QSpinBox()
    channel.setRange(0, 16)
    channel.setSpecialValueText(tr("全部通道"))
    channel.setValue(window.settings.get("midi_channel", 0))
    form.addRow(tr("MIDI 通道"), channel)
    activity = QLabel()
    activity.setWordWrap(True)
    form.addRow(tr("输入信号"), activity)

    def monitor(ch, pitch, velocity):
        if velocity:
            activity.setText(
                f"●  CH {ch}   ·   {pitch_name(pitch)}   ·   {velocity} / 127"
            )

    def failure(message):
        activity.setText("MIDI · " + message)
        buttons.button(QDialogButtonBox.Ok).setEnabled(not select.currentData())

    def preview():
        name = select.currentData()
        channel.setEnabled(bool(name))
        try:
            midi.connect_device(name, channel.value())
            activity.setText(
                tr("按下 MIDI 键测试输入") if name else tr("录制时用 A–K 演奏，Z / X 切换八度")
            )
            buttons.button(QDialogButtonBox.Ok).setEnabled(True)
        except Exception as exc:
            failure(str(exc))

    def refresh():
        name = select.currentData()
        select.blockSignals(True)
        select.clear()
        select.addItem(tr("电脑键盘 · A 至 K"), "")
        try:
            midi.close()
            for device in ports(refresh=True):
                select.addItem(device, device)
            if name and select.findData(name) < 0:
                select.addItem(name + tr(" · 离线"), name)
            select.setCurrentIndex(max(0, select.findData(name)))
            preview()
            if select.count() == 1:
                activity.setText(tr("未发现 MIDI 设备，连接后请重新扫描"))
        except Exception as exc:
            failure(str(exc))
        finally:
            select.blockSignals(False)

    form.addRow(QLabel(tr("按 * 在当前轨开始或停止录制。音频录制为 44.1 kHz 单声道。")))
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText(tr("应用"))
    buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    saved = window.settings.get("midi_input", "")
    if saved:
        select.addItem(saved, saved)
        select.setCurrentIndex(1)
    midi.activity.connect(monitor)
    midi.error.connect(failure)
    scan.clicked.connect(refresh)
    select.currentIndexChanged.connect(preview)
    channel.valueChanged.connect(preview)
    refresh()
    accepted = dlg.exec()
    midi.testing = False
    midi.activity.disconnect(monitor)
    midi.error.disconnect(failure)
    if accepted:
        changes = {key: combo.currentData() for key, combo in boxes.items()}
        try:
            if changes["audio_output"] != window.settings.get("audio_output", ""):
                window.stop()
                window.stop_reference()
                window.player.switch_output(changes["audio_output"])
            window.settings.update(changes, midi_channel=channel.value())
            window.settings_save()
            window.status(tr("已保存设备设置，按 * 开始录制"))
        except Exception as exc:
            window.warn(exc)
    try:
        midi.restore()
    except Exception as exc:
        window.status(str(exc))
    dlg.deleteLater()
