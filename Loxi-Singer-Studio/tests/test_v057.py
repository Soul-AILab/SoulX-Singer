"""Partial bounces, MP3 sharing and the linked syllable control."""
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from studio.export import ExportDialog, Options, missing, mp3_rates, select, write_audio
from studio.project import Clip, Project, Track
from studio.score import Note, segments
from studio.workstation import Workstation


class Studio057(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.source = self.root / "take.wav"
        x = np.arange(44100 * 3) / 44100
        sf.write(self.source, .2 * np.sin(2 * np.pi * 440 * x), 44100)
        self.a = Track("audio", "music", [Clip.wave("a", self.source)], mute=True)
        self.b = Track("vocal", "take", [Clip.wave("b", self.source, start=960)])
        notes = [Note(0, 480, 62, "行", "zh_hang2"), Note(480, 480, 60, "风", "zh_feng1")]
        self.mid = Track("midi", "midi", [Clip("c", 2880, notes=notes)], solo=True)
        self.p = Project("Test", 120, 4, [self.mid, self.a, self.b], 480, 2880)
        self.target = self.mid.id, self.mid.clips[0].id

    def window(self):
        w = Workstation()
        w.load_project(self.p, clean=True, confirm=False)
        w.show()
        self.app.processEvents()

        def cleanup():
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            self.app.processEvents()

        self.addCleanup(cleanup)
        return w

    def test_checkbox_applies_and_restores_manual_pronunciation(self):
        w = self.window()
        w.roll.selection = {1}
        w.inspector()
        w.slur.click()
        self.assertEqual(w.lyric.text(), "-")
        self.assertFalse(w.phone.isEnabled())
        self.assertEqual(segments(w.score)[0]["phoneme"], "zh_hang2 zh_hang2")
        self.assertEqual(segments(w.score)[0]["note_type"], "2 3")
        w.slur.click()
        self.assertEqual((w.lyric.text(), w.phone.text()), ("风", "zh_feng1"))
        self.assertFalse(w.score.notes[1].slur)
        w.undo(False)
        self.assertTrue(w.slur.isChecked())
        w.lyric.setText("雨")
        self.assertFalse(w.slur.isChecked())
        self.assertTrue(w.phone.isEnabled())
        w.apply_note()
        self.assertEqual(w.score.notes[1].lyric, "雨")
        w.lyric.setText("-")
        self.assertTrue(w.slur.isChecked())
        w.apply_note()
        self.assertTrue(w.score.notes[1].slur)
        w.slur.click()
        self.assertEqual(w.lyric.text(), "雨")
        for selection in ({0}, set(), {0, 1}):
            w.roll.selection = selection
            w.inspector()
            self.assertFalse(w.slur.isEnabled())
            self.assertFalse(w.slur.isChecked())

    def test_dialog_defaults_switch_scope_and_restore_selection(self):
        w = self.window()
        w.track_ids = {self.a.id, self.b.id}
        dlg = ExportDialog(w, "selected")
        dlg.show()
        self.assertEqual(dlg.options().track_ids, (self.a.id, self.b.id))
        dlg.mode.setCurrentIndex(1)
        dlg.range.setCurrentIndex(1)
        self.assertTrue(dlg.options().loop)
        self.assertTrue(dlg.next.isEnabled())
        dlg.range.setCurrentIndex(2)
        self.assertTrue(dlg.options().dry)
        self.assertEqual(dlg.options().scope, "clip")
        self.assertFalse(dlg.mode.isEnabled())
        dlg.range.setCurrentIndex(0)
        self.assertEqual(dlg.options().track_ids, (self.a.id, self.b.id))
        self.assertEqual(dlg.options().scope, "stems")
        dlg.pick("mix")
        self.assertEqual(dlg.options().track_ids, (self.mid.id,))
        dlg.pick("none")
        self.assertFalse(dlg.next.isEnabled())
        dlg.checks[self.b.id].click()
        self.assertTrue(dlg.next.isEnabled())
        dlg.format.setCurrentText("MP3")
        self.assertTrue(dlg.bitrate.isVisible() and not dlg.depth.isVisible())
        self.assertEqual(dlg.options().bitrate, 192)
        dlg.rate.setCurrentIndex(2)
        self.assertEqual(dlg.options().bitrate, 128)
        dlg.reject()
        self.assertTrue(w.project.tracks[1].mute)
        self.assertTrue(w.project.tracks[0].solo)

    def test_no_loop_disables_range(self):
        self.p.loop_start = self.p.loop_end = 0
        dlg = ExportDialog(self.window(), "mix")
        self.assertFalse(dlg.range.model().item(1).isEnabled())
        with self.assertRaises(ValueError):
            select(self.p, self.target, Options("stems", loop=True))

    def test_half_open_loop_mute_and_stem_alignment(self):
        original = self.p.data()
        options = Options("stems", loop=True, track_ids=(self.mid.id, self.a.id, self.b.id))
        p = select(self.p, self.target, options)
        self.assertEqual(list(missing(p, {})), [])
        self.assertEqual([t.id for t in p.tracks], [self.a.id, self.b.id])
        dest = self.root / "stems"
        write_audio(p, {}, options, dest, Event())
        one, two = [sf.read(f)[0] for f in sorted(dest.iterdir())]
        self.assertEqual(one.shape, (110250, 2))
        self.assertEqual(one.shape, two.shape)
        self.assertFalse(two[:22050].any())
        np.testing.assert_allclose(one[:, 0], sf.read(self.source)[0][22050:])
        opt = replace(options, scope="mix")
        path = self.root / "loop.wav"
        write_audio(select(self.p, self.target, opt), {}, opt, path, Event())
        np.testing.assert_allclose(sf.read(path)[0], one + two)
        self.assertEqual(original, self.p.data())
        self.b.clips[0].muted = True
        self.assertEqual(len(select(self.p, self.target, opt).tracks), 1)
        self.p.loop_end += 1
        self.assertEqual(len(list(missing(select(self.p, self.target, opt), {}))), 1)

    def test_loop_processes_fx_before_trimming_and_pads_silence(self):
        self.p.loop_start, self.p.loop_end = 2880, 5760
        self.a.effects = [{"enabled": True}]
        opt = Options("mix", track_ids=(self.a.id,), loop=True)
        p = select(self.p, self.target, opt)
        path = self.root / "fx.wav"

        def echo(_, bus, rate):
            self.assertEqual(len(bus), rate * 5)
            bus[rate * 3] = .5
            return bus

        with patch("studio.fx.process", side_effect=echo):
            write_audio(p, {}, opt, path, Event())
        y, rate = sf.read(path)
        self.assertEqual(len(y), 3 * rate)
        self.assertAlmostEqual(y[0, 0], .5)
        self.assertFalse(y[1:].any())
        with self.assertRaises(ValueError):
            select(self.p, self.target, replace(opt, dry=True))

    def test_mp3_cbr_rates_and_playback(self):
        for rate in (44100, 48000, 24000):
            for kbps in mp3_rates(rate):
                with self.subTest(rate=rate, kbps=kbps):
                    opt = Options("mix", format="MP3", rate=rate, track_ids=(self.a.id,),
                                  loop=True, bitrate=kbps)
                    path = self.root / "loop.mp3"
                    write_audio(select(self.p, self.target, opt), {}, opt, path, Event())
                    info = sf.info(path)
                    self.assertEqual((info.format, info.samplerate, info.channels), ("MP3", rate, 2))
                    self.assertAlmostEqual(info.duration, 2.5, places=4)
                    self.assertAlmostEqual(path.stat().st_size * 8 / 2500, kbps, delta=.05 * kbps)
                    y, _ = sf.read(path)
                    self.assertGreater(y.std(), .1)

    def test_mp3_stems_same_length(self):
        opt = Options("stems", format="MP3", track_ids=(self.a.id, self.b.id))
        folder = self.root / "mp3"
        write_audio(select(self.p, self.target, opt), {}, opt, folder, Event())
        self.assertEqual([sf.info(f).frames for f in folder.glob("*.mp3")], [176400, 176400])
