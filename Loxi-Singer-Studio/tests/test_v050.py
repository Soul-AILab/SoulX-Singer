import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import wave

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QInputDialog, QSlider
import soundfile as sf

from studio import audio, fx, recording
from studio.effects import Effects
from studio.project import Project, Track, Clip, mixdown
from studio.workstation import Workstation


class Studio050(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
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

    def test_record_shortcut_and_device_dialog(self):
        w = self.w
        labels = []

        def choose():
            dialog = self.app.activeModalWidget()
            boxes = dialog.findChildren(QComboBox)
            labels.extend(box.currentText() for box in boxes)
            if boxes[0].count() > 1:
                boxes[0].setCurrentIndex(1)
            dialog.accept()

        QTimer.singleShot(10, choose)
        w.audio_devices()
        self.assertEqual(len(labels), 3)
        self.assertIn("midi_input", w.settings)
        w.add_track("audio")
        w.activateWindow()
        w.setFocus()
        QTest.qWait(30)
        with patch.object(
            QInputDialog, "getItem", side_effect=AssertionError("unexpected dialog")
        ):
            QTest.keyClick(w, Qt.Key_Asterisk)
            QTest.qWait(250)
            self.assertIsNotNone(w.take, w.statusBar().currentMessage())
            self.assertIs(w.lanes[-1].recording, w.take)
            self.assertIs(w.audio_canvas.live_take, w.take)
            self.assertGreater(len(w.take["envelope"].peaks), 0)
            QTest.keyClick(w, Qt.Key_8, Qt.ShiftModifier)
        self.assertIsNone(w.take)
        self.assertIsNone(w.lanes[-1].recording)
        self.assertIsNone(w.audio_canvas.live_take)
        self.assertEqual(sf.info(w.pair()[1].path).samplerate, audio.RATE)
        w.add_track("midi")
        w.setFocus()
        QTest.keyClick(w, Qt.Key_Asterisk, Qt.KeypadModifier)
        QTest.keyPress(w, Qt.Key_A)
        QTest.qWait(80)
        w.grab()
        QTest.keyRelease(w, Qt.Key_A)
        QTest.keyClick(w, Qt.Key_Asterisk)
        self.assertEqual(w.pair()[1].notes[0].pitch, 60)

    def test_envelope_partial(self):
        pcm = np.array([-32768] * 441 + [16384] * 441, "<i2").tobytes()
        env = recording.Envelope()
        for i in range(0, len(pcm), 57):
            env.append(pcm[i : i + 57])
        self.assertEqual(env.peaks, [1, 0.5])

    def test_one_menu_per_platform_event(self):
        lane = self.w.lanes[1]
        clip = lane.track.clips[0]
        pt = lane.bounds(clip).center().toPoint()
        with (
            patch.object(lane, "_show_context_menu") as show,
            patch.object(self.w, "blank_menu") as blank,
        ):
            QTest.mouseClick(lane, Qt.RightButton, pos=pt)
            event = QContextMenuEvent(QContextMenuEvent.Mouse, pt, lane.mapToGlobal(pt))
            self.app.sendEvent(lane, event)
            self.assertTrue(event.isAccepted())
            show.assert_called_once()
            self.assertIs(show.call_args.args[1], clip)
            blank.assert_not_called()

    def project(self):
        path = self.root / "track.wav"
        samples = np.zeros((4410, 2), np.float32)
        samples[0] = [0.25, 0.125]
        sf.write(path, samples, 44100)
        track = Track(
            "audio", "test", [Clip.wave("A", path), Clip.wave("B", path)], gain=0.5
        )
        return Project("test", 120, 4, [track])

    def test_pre_fader_bus_and_trust(self):
        p = self.project()
        t = p.tracks[0]
        dry = mixdown(p, {})
        item = dict(id="missing", name="Untrusted", enabled=True, params={})
        t.effects = [item]
        with patch.object(fx, "invoke") as worker:
            with self.assertRaisesRegex(ValueError, "Untrusted"):
                mixdown(p, {})
            worker.assert_not_called()
        with patch.object(
            fx, "process", side_effect=lambda chain, x, sr: x**2
        ) as process:
            result = self.w.prepare_mix(p, {})
            process.assert_called_once()
            np.testing.assert_allclose(result[0], [0.125, 0.03125])
        item["enabled"] = False
        np.testing.assert_array_equal(mixdown(Project.decode(p.data()), {}), dry)
        item["path"] = "/untrusted"
        with self.assertRaises(ValueError):
            Project.decode(p.data())

    def test_rack(self):
        plugins = {
            "a": dict(name="First", path="a", defaults={"gain": 0.5}),
            "b": dict(name="Second", path="b", defaults={}),
        }
        with patch.object(fx, "registry", return_value=plugins):
            rack = Effects(self.w)
            rack.add()
            rack.scroll.findChild(QSlider).setValue(800)
            rack.library.setCurrentRow(1)
            rack.add()
            rack.shift_insert(-1)
            rack.list.item(0).setCheckState(Qt.Unchecked)
            self.assertFalse(rack.chain[0]["enabled"])
            self.assertEqual(rack.chain[1]["params"], {"gain": 0.8})
            rack.remove()
            rack.reset()
            self.assertEqual(rack.chain[0]["params"], {})
            self.assertEqual(self.w.pair()[0].effects, rack.chain)
            self.w.undo(False)
            self.assertEqual(self.w.pair()[0].effects[0]["params"], {"gain": 0.8})
            self.w.undo(True)
            self.assertEqual(self.w.pair()[0].effects[0]["params"], {})

    @unittest.skipUnless(
        os.getenv("SOULX_TEST_VST3"), "supply a trusted VST3 effect for integration"
    )
    def test_real_plugin(self):
        status, count, errors = fx.scan([Path(os.environ["SOULX_TEST_VST3"])], Event())
        self.assertGreater(count, 0, errors)
        rack = Effects(self.w)
        rack.add()
        project = self.project()
        dry = mixdown(project, {})
        project.tracks[0].effects = rack.chain
        wet = mixdown(Project.decode(project.data()), {})
        self.assertTrue(np.isfinite(wet).all())
        self.assertGreater(np.max(np.abs(dry - wet[: len(dry)])), 1e-5)
        self.assertEqual(len(wet), len(dry) + 88200)
