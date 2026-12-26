"""Regression coverage for stereo balance, native MIDI and the display language."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pygame.midi as pm
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QSpinBox, QLabel, QPushButton
import soundfile as sf

from studio import audio
from studio._english import MESSAGES
from studio.live_fx import stems
from studio.project import Clip, Track, Project, mixdown
from studio.workstation import Workstation


class Channels(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "mix.wav"
        sf.write(self.source, np.tile([0.25, 0.5], (1000, 1)), audio.RATE)
        self.t = Track("audio", "a", [Clip.wave("b", self.source)], gain=0.5)
        self.p = Project("demo", 120, 4, [self.t])

    def test_balance_after_inserts_and_consistent_live_stems(self):
        np.testing.assert_allclose(mixdown(self.p, {})[0], [0.125, 0.25])
        self.t.pan = 1
        np.testing.assert_allclose(mixdown(self.p, {})[0], [0, 0.25])
        self.t.pan = -0.5
        self.t.effects = [dict(enabled=True)]
        with patch(
            "studio.fx.process", side_effect=lambda chain, bus, rate: bus[:, ::-1]
        ):
            mixed = mixdown(self.p, {})
        np.testing.assert_allclose(mixed[0], [0.25, 0.0625])
        dry, backing, gain = stems(self.p, self.t.id, {}, True, True, False, {})
        self.assertEqual(len(backing), 0)
        np.testing.assert_allclose(dry[:, ::-1] * gain, mixed[: len(dry)])

    def test_legacy_and_round_trip(self):
        self.t.pan = -0.78
        path = self.root / "test.sxstudio"
        self.p.save(path)
        self.assertEqual(Project.open(path).tracks[0].pan, -0.78)
        data = self.p.data()
        del data["tracks"][0]["pan"]
        self.assertEqual(Project.decode(data).tracks[0].pan, 0)
        for value in [-1.1, 1.01, float("nan"), True, "0"]:
            self.t.pan = value
            with self.assertRaises(ValueError):
                self.p.validate()


class Desktop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.app = QApplication.instance() or QApplication([])
        self.w = Workstation()
        self.w.show()
        self.w.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        if self.w.take:
            self.w.abort_record("test")
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def test_header_faders_and_stereo_export(self):
        w = self.w
        source = self.root / "stereo.wav"
        sf.write(source, np.tile([0.25, 0.5], (1000, 1)), audio.RATE)
        w.add_audio_path(str(source), "audio")
        self.app.processEvents()
        row = w._track_rows[-1]
        self.assertEqual(row["mixer"].channels.text(), "立体声")
        self.assertGreater(row["vol"].y(), row["name"].y() + row["name"].height() - 1)
        row["pan"].setValue(-100)
        row["vol"].setValue(50)
        self.assertEqual(w.pair()[0].pan, -1)
        path = self.root / "out.wav"
        for scope, expected in (
            ("track", [0.125, 0]),
            ("clip", [0.25, 0.5]),
        ):
            with patch("studio.export.ExportDialog.exec", return_value=1), patch(
                "studio.export.QFileDialog.getSaveFileName", return_value=(str(path), "")
            ):
                w.export_audio(scope)
            np.testing.assert_allclose(sf.read(path)[0][0], expected)
        QTest.mouseDClick(row["pan"], Qt.LeftButton)
        self.assertEqual(w.pair()[0].pan, 0)
        w.undo(False)
        self.assertEqual(w.pair()[0].pan, -1)
        w.resize_tracks(0.1)
        self.app.processEvents()
        self.assertLess(row["pan"].geometry().bottom(), row["head"].height())

    def test_portmidi_settings_monitor_and_timestamped_take(self):
        w = self.w
        port = Mock()
        port.poll.return_value = False
        samples = []

        def choose():
            dlg = self.app.activeModalWidget()
            box = dlg.findChildren(QComboBox)[2]
            scan = next(
                b for b in dlg.findChildren(QPushButton) if b.text() == "重新扫描"
            )
            scan.click()
            box.setCurrentIndex(1)
            dlg.findChild(QSpinBox).setValue(2)
            port.poll.return_value = True
            port.read.return_value = [([0x91, 60, 90, 0], 1000)]
            w.midi.poll()
            port.poll.return_value = False
            samples.extend(x.text() for x in dlg.findChildren(QLabel))
            dlg.accept()

        with (
            patch.object(pm, "init"),
            patch.object(pm, "get_init", return_value=False),
            patch.object(pm, "get_count", return_value=2),
            patch.object(
                pm,
                "get_device_info",
                side_effect=lambda i: (b"CoreMIDI", b"USB Keys", i, 1 - i, 0),
            ),
            patch.object(pm, "Input", return_value=port) as opened,
            patch.object(pm, "time", return_value=1000),
            patch.object(w.player, "audition") as hear,
        ):
            QTimer.singleShot(20, choose)
            w.audio_devices()
            opened.assert_called_once_with(1)
            self.assertTrue(any("CH 2" in s and "90 / 127" in s for s in samples))
            hear.assert_called_once_with(60, 90)
            self.assertEqual(w.settings["midi_input"], "USB Keys")
            w.add_track("midi")
            w.record(w.target[0])
            self.assertTrue(w.take)
            w.capture.started -= 1
            port.poll.return_value = True
            port.read.return_value = [
                ([0x90, 53, 88, 0], 200),
                ([0x91, 63, 90, 0], 300),
                ([0x81, 63, 10, 0], 550),
                ([0x91, 65, 77, 0], 600),
                ([0x91, 65, 0, 0], 900),
            ]
            w.midi.poll()
            w.end_record()
            notes = w.pair()[1].notes
            self.assertEqual([n.pitch for n in notes], [63, 65])
            self.assertAlmostEqual(notes[0].length, w.score.ticks(0.25), delta=1)
            self.assertAlmostEqual(notes[1].length, w.score.ticks(0.30), delta=1)
            w.record(w.target[0])
            port.read.return_value = [([0x91, 67, 90, 0], 1000)]
            w.midi.poll()
            port.poll.side_effect = OSError("unplugged")
            w.midi.poll()
            self.assertIsNone(w.take)
            self.assertIsNone(w.midi.port)
            self.assertEqual(w.pair()[1].notes[0].pitch, 67)
            port.close.assert_called_once()

    def test_display_language_next_launch_keeps_project(self):
        data = self.w.project.data()
        menu = next(
            a.menu() for a in self.w.settings_menu.actions() if "Language" in a.text()
        )
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        next(a for a in menu.actions() if a.data() == "en").trigger()
        self.assertEqual(self.w.project.data(), data)
        self.assertEqual(
            json.loads((self.root / "settings.json").read_text())["ui_language"], "en"
        )
        for key, value in MESSAGES.items():
            self.assertEqual(key.count("{}"), value.count("{}"), key)
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QThreadPool
from studio.workstation import Workstation
from studio.runtime import RuntimeDialog
from studio.score import demo
app=QApplication([])
w=Workstation()
assert w.settings_menu.title()=="Settings"
assert w.play_btn.text().endswith("Play")
assert w.score.notes==demo().notes and w.score.language=="zh"
assert w._track_rows[0]["pan"].accessibleName()=="Pan"
assert w._track_rows[0]["combo"].currentText()=="Mandarin 01"
assert RuntimeDialog(w).windowTitle()=="Inference"
w.close()
QThreadPool.globalInstance().waitForDone()
""",
            ],
            check=True,
            timeout=30,
        )
