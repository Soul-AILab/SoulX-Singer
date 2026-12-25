"""Monophonic input from a computer keyboard or a shared native PortMidi stream."""

import time
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from .score import Note
from .i18n import tr


def ports(refresh=False):
    """Re-enumerate only after closing our input. PortMidi caches its device list."""
    import pygame.midi as midi

    # Some pygame wheels look under /usr/local instead of the distro ALSA path.
    if sys.platform.startswith("linux") and Path("/usr/share/alsa/alsa.conf").is_file():
        os.environ.setdefault("ALSA_CONFIG_PATH", "/usr/share/alsa/alsa.conf")
    if refresh and midi.get_init():
        midi.quit()
    midi.init()
    result = {}
    for i in range(midi.get_count()):
        info = midi.get_device_info(i)
        if info and info[2]:
            raw = info[1]
            name = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
            result[name if name not in result else f"{name} ({i})"] = i
    return result


class MidiInput(QObject):
    activity = Signal(int, int, int)
    error = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.port = None
        self.name = ""
        self.channel = 0
        self.testing = False
        self.poller = QTimer(self, interval=5, timerType=Qt.PreciseTimer)
        self.poller.timeout.connect(self.poll)

    def close(self):
        self.poller.stop()
        port, self.port = self.port, None
        self.name = ""
        if port is not None:
            try:
                port.close()
            except Exception as exc:
                self.window.status("MIDI · " + str(exc))

    def connect_device(self, name, channel, refresh=False):
        self.channel = channel
        if self.name == name and not refresh:
            return
        self.close()
        if not name:
            return
        import pygame.midi as midi

        inputs = ports(refresh)
        if name not in inputs:
            raise ValueError(
                tr("MIDI 输入设备已断开，请在「设置 → 音频设备」中重新选择")
            )
        self.port = midi.Input(inputs[name])
        self.name = name
        self.poller.start()

    def restore(self):
        s = self.window.settings
        self.connect_device(
            s.get("midi_input", ""), s.get("midi_channel", 0), refresh=not self.port
        )

    def audition(self, pitch, velocity):
        # A failed audio output should not discard a MIDI performance.
        try:
            self.window.player.audition(pitch, velocity)
        except Exception as exc:
            self.window.status(str(exc))

    def poll(self):
        import pygame.midi as midi

        try:
            if self.port is None or not self.port.poll():
                return
            packets = self.port.read(512)
            now, clock = time.monotonic(), midi.time()
            for (status, pitch, velocity, _), stamp in packets:
                channel = (status & 15) + 1
                if self.channel and self.channel != channel:
                    continue
                kind = status >> 4
                if kind == 11 and pitch in (120, 123):
                    pitch, velocity = 0, 0  # All Sound Off / All Notes Off
                elif kind not in (8, 9) or pitch == 0:
                    continue
                if kind == 8:
                    velocity = 0
                self.activity.emit(channel, pitch, velocity)
                w = self.window
                if w.take and w.take["midi"] and not w.take["stopping"]:
                    capture = w.capture
                    at = now + min(0, stamp - clock) / 1000 if stamp else now
                    if at >= capture.started - 0.001:
                        capture.hardware_note(channel, pitch, velocity, at)
                elif not w.take and (
                    self.testing or (w.isActiveWindow() and w.pair()[0].kind == "midi")
                ):
                    if velocity:
                        self.audition(pitch, velocity)
        except Exception as exc:
            self.close()
            if self.window.take and self.window.take["midi"]:
                self.window.end_record()
            self.window.status("MIDI · " + str(exc))
            self.error.emit(str(exc))


class MidiTake(QObject):
    keys = "AWSEDFTGYHUJK"

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.port = None
        self.notes = []
        self.held = None
        self.base = 60
        self.down = {}
        self.held_channel = None

    def choose(self):
        self.window.midi.restore()
        self.port = self.window.midi.port
        return True

    def hardware_note(self, channel, pitch, velocity, at):
        if velocity:
            self.held_channel = channel
        elif channel != self.held_channel or not self.held:
            return
        self.note(pitch or self.held[0], bool(velocity), at, velocity)

    def start(self, score):
        self.score = score
        self.started = time.monotonic()
        QApplication.instance().installEventFilter(self)

    def note(self, pitch, on, at=None, velocity=100):
        tick = max(
            0, self.score.ticks((time.monotonic() if at is None else at) - self.started)
        )
        if self.held and (on or pitch == self.held[0]):
            prev, begin = self.held
            self.notes.append(
                Note(
                    begin,
                    max(1, tick - begin),
                    prev,
                    "la" if self.score.language == "en" else "啦",
                )
            )
            self.held = None
        if on and pitch > 0:
            tick = max(tick, self.notes[-1].end if self.notes else 0)
            self.held = (pitch, tick)
            self.window.midi.audition(pitch, velocity)

    def eventFilter(self, obj, event):
        if event.type() not in (QEvent.KeyPress, QEvent.KeyRelease):
            return False
        key = event.key()
        if key == Qt.Key_Escape:
            if event.type() == QEvent.KeyPress and not event.isAutoRepeat():
                self.window.end_record()
            return True
        if self.port:
            return False
        char = chr(key) if 0 <= key < 128 else ""
        if not char or char not in self.keys + "ZX":
            return False
        if event.isAutoRepeat():
            return True
        if char in "ZX":
            if event.type() == QEvent.KeyPress:
                self.base = max(12, min(108, self.base + (12 if char == "X" else -12)))
        elif event.type() == QEvent.KeyPress:
            self.down[char] = self.base + self.keys.index(char)
            self.note(self.down[char], True)
        elif char in self.down:
            self.note(self.down.pop(char), False)
        return True

    def close(self):
        QApplication.instance().removeEventFilter(self)
        if self.held:
            self.note(self.held[0], False)
        self.deleteLater()
