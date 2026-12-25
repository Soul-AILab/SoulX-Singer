"""Persistence and end-to-end pitch editing regressions."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from studio import audio, runtime, recording, presets
from studio.arranger import wave_bars, waveform
from studio.project import Project, mixdown, render_key
from studio.score import Note, Score, segments
from studio.workstation import Workstation


class Studio055(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.w = self.window()

    def window(self):
        w = Workstation()
        w.show()
        self.app.processEvents()

        def close():
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            self.app.processEvents()
        self.addCleanup(close)
        return w
    def load_notes(self, source=True, mode="melody"):
        frames = [220.] * 25 + [246.] * 25 + [277.] * 25
        frames[12] = 0.
        score = Score(bpm=120, notes=[Note(480*i, 480, 57+2*i) for i in range(3)],
                      pitch_curve=[[1, 57.5], [24, 59.5], [48, 61.5]],
                      pitch_mode=mode, source_f0=frames if source else [], source_bpm=120 if source else 0)
        w = self.w
        w.load_project(Project.migrate(score), clean=True, confirm=False)
        if not source:
            w.render_f0[render_key(score.midi_only())] = frames
            w.refresh()
        w.roll.selection = {0, 1}
        return frames

    def test_move_transcribed_notes_audio_and_model_input(self):
        w = self.w
        frames = self.load_notes()
        key = render_key(w.score)
        w.renders[key] = str(presets.DEFAULT)
        w.signal_cache = object()
        QTest.keyClick(w.roll, Qt.Key_Up, Qt.ShiftModifier)
        self.assertIsNone(w.signal_cache)
        self.assertTrue(w.missing())
        self.assertEqual(w.roll.ai_f0, [v*2 for v in frames[:50]] + frames[50:])
        self.assertEqual(w.score.pitch_curve, [[1,69.5], [24,71.5], [48,61.5]])
        with patch.object(w, "launch") as launch:
            w.synthesize()
            job = launch.call_args.kwargs
            self.assertEqual(job["control"], "melody")
            f0 = np.fromstring(job["segments"][0]["f0"], sep=" ")
            np.testing.assert_allclose(f0[[0,12,30,55]], [440.,0.,492.,277.])
            self.assertGreater(f0[1], 450)
        pcm = mixdown(w.project, w.renders, vocal=False)[:, 0]
        block = pcm[int(.05*audio.RATE):int(.2*audio.RATE)]
        peak = np.argmax(abs(np.fft.rfft(block))) * audio.RATE / len(block)
        self.assertAlmostEqual(peak, 440, delta=5)
        w.undo(False)
        self.assertEqual(w.roll.ai_f0, frames)
        self.assertFalse(w.missing())

    def test_mouse_drag_preview_and_source_tempo(self):
        w = self.w
        frames = self.load_notes()
        w.change(bpm=60)
        r = w.roll
        r.center_pitch()
        start = r.rect(r.score.notes[0]).center().toPoint()
        end = start - QPoint(0, r.row * 2)
        QTest.mousePress(r.viewport(), Qt.LeftButton, pos=start)
        QTest.mouseMove(r.viewport(), end)
        curve, preview = r.preview_curves()
        self.assertEqual(curve[0][1], 59.5)
        self.assertAlmostEqual(preview[60], 246 * 2**(2/12))
        QTest.mouseRelease(r.viewport(), Qt.LeftButton, pos=end)
        self.assertEqual(len(w.score.source_f0), len(frames))
        self.assertEqual(w.roll.ai_f0, preview)
        self.assertEqual(w.score.source_f0[50:], frames[50:])

    def test_shift_generated_curve_and_reopen_without_using_old_audio(self):
        w = self.w
        original = self.load_notes(source=False)
        w.roll.transpose(-12)
        expected = [v/2 for v in original[:50]] + original[50:]
        self.assertEqual(w.roll.ai_f0, expected)
        self.assertEqual(w.score.original_f0(), expected)
        self.assertNotIn(render_key(w.score.midi_only()), w.render_f0)
        file = self.root / "song.sxstudio"
        w.project.save(file, w.renders, w.render_f0)
        w.load_project(Project.open(file), file, confirm=False)
        self.assertEqual(w.roll.ai_f0, expected)
        with patch.object(w, "launch") as launch:
            w.synthesize()
            self.assertFalse(launch.call_args.kwargs["for_pitch_base"])
        self.assertEqual(float(segments(w.score)[0]["f0"].split()[4]), 110.)
        w.change(pitch_mode="score")
        self.assertNotIn("f0", segments(w.score)[0])

    def test_midi_preview_is_replaced_by_real_take(self):
        w = self.w
        self.load_notes(source=False, mode="score")
        w.roll.transpose(12)
        self.assertEqual(w.roll.ai_f0[0], 440.)
        self.assertTrue(w.missing())
        with patch.object(w, "launch") as launch:
            w.synthesize()
            job = launch.call_args.kwargs
            self.assertNotIn("f0", job["segments"][0])
            w.job = ("svs", w.rev, job)
            w.result({"audio":str(presets.DEFAULT), "f0":[428.]*75})
        self.assertEqual(w.roll.ai_f0[0], 428.)
        self.assertFalse(w.missing())

    def test_live_wave_matches_saved_take_at_any_zoom(self):
        import wave
        w = self.w
        w.add_track("vocal")
        canvas = w.audio_canvas
        for rate, duration in [(44100, 3.113), (48000, 12.721)]:
            samples = np.zeros(round(rate * duration), dtype="<i2")
            samples[100:rate:19] = -300
            samples[rate + 3] = -4096
            samples[-1] = 1700
            raw = samples.tobytes()
            env = recording.Envelope(rate)
            for i in range(0, len(raw), 1333):
                env.append(raw[i:i+1333])
            path = self.root / f"{rate}.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, rate, 0, "NONE", ""))
                f.writeframes(raw)
            canvas.live({"start": 480, "envelope": env}, 120)
            live, ticks = canvas.peaks, canvas.clip_ticks
            canvas.grab()
            saved = waveform(str(path))
            canvas.set_clip_state(str(path), 480, round(960 * len(samples) / rate), 480, 4)
            self.assertEqual(ticks, canvas.clip_ticks)
            np.testing.assert_array_equal(live, saved)
            self.assertEqual(max(saved), .125)
            self.assertGreater(saved[-1], 0)
            for width in (24, 253, 1472):
                bars = wave_bars(saved, width)
                np.testing.assert_array_equal(bars, wave_bars(live, width))
                self.assertAlmostEqual(float(max(bars)), .125 ** .6, places=6)
            canvas.grab()

    def test_switching_visible_tracks_keeps_ruler_and_splitter_fixed(self):
        w = self.w
        w.resize(1656, 844)
        w.add_audio_path(str(presets.DEFAULT), "vocal")
        w.add_audio_path(str(presets.DEFAULT), "audio")
        w.mute_clip()
        w.editor_split.setSizes([390, 240])
        QTest.qWait(50)
        bar = w.track_area.verticalScrollBar()
        bar.setValue(0)
        def positions():
            return [obj.mapTo(w, QPoint()).y() for obj in
                    (w.ruler_strip, w.pages, w.lanes[1], w.lanes[2], w.statusBar())]
        before = positions()
        for i in (0, 2, 1, 0, 1, 2):
            row = w._track_rows[i]
            QTest.mouseClick(row["name"], Qt.LeftButton)
            QTest.qWait(30)
            self.assertEqual(w.target[0], row["id"])
            self.assertEqual(positions(), before)
