import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from engine.stages import fast_yin_f0_50hz
from engine.worker import LEAD_FRAMES, singing_target
from studio import audio, presets
from studio.pitch import (
    apply_lyrics_to_notes,
    apply_stroke,
    tokenize_lyrics,
)
from studio.project import Clip, Project, Track, mixdown, render_key
from studio.score import Note, Score, segments
from studio.workstation import Workstation


class StudioV021Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, SOULX_STUDIO_HOME=self.temp.name)
        self.env.start()
        self.w = Workstation()
        self.w.show()
        self.app.processEvents()
        self.w.roll.center_pitch()

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def test_legacy_preset_render_reopens_without_inference(self):
        wav = next(presets.voices())[1]
        ann = wav.with_suffix(".json")
        score = Score(
            notes=[Note(0, 960, 62, "梦")], reference=str(wav), annotation=str(ann)
        )
        legacy = score.data()
        for field in ("pitch_curve", "title", "meter", "backing"):
            del legacy[field]
        annotations = json.loads(ann.read_text())
        for row in annotations:
            del row["f0"]
        old_bytes = (
            json.dumps(annotations, ensure_ascii=False, indent=2) + "\n"
        ).encode()
        legacy["annotation"] = hashlib.sha256(old_bytes).hexdigest()
        legacy["reference"] = hashlib.sha256(wav.read_bytes()).hexdigest()
        key = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
        p = Project.migrate(score)
        clip = p.tracks[0].clips[0]
        clip.signature, clip.render_path = key, str(wav)
        self.w.load_project(p, clean=True, confirm=False)
        self.assertFalse(self.w.missing())
        self.w.change(pitch_curve=[[1, 61.5]])
        self.assertFalse(self.w.missing())
        self.w.change(pitch_mode="melody")
        self.assertTrue(self.w.missing())

    def test_muted_split_in_rest_preserves_span_and_mix(self):
        w = self.w
        p = Project.migrate(Score(notes=[Note(0, 480, 60), Note(1440, 480, 64)]))
        p.tracks[0].clips[0].muted = True
        w.load_project(p, clean=True, confirm=False)
        w.split_clip(*w.target, 960)
        left, right = w.project.tracks[0].clips
        self.assertEqual(w.project.span(left), 960)
        self.assertEqual(right.start, 960)
        self.assertTrue(left.muted and right.muted)
        self.assertEqual(len(mixdown(w.project, {}, vocal=False)), 0)

    def test_transcribed_f0_survives_save_before_first_render(self):
        w = self.w
        key = render_key(w.score)
        w.render_f0[key] = [220.0, 222.0]
        w.file = self.root / "transcription.sxstudio"
        self.assertTrue(w.save())
        w.load_project(Project.open(w.file), w.file, confirm=False)
        self.assertEqual(w.roll.ai_f0, [220.0, 222.0])
        self.assertEqual(w.saved, w.project.data())
        self.assertTrue(w.missing())

    def test_measured_frames_survive_local_edits_mode_switch_and_erase(self):
        w = self.w
        frames = [0., 0.] + [round(255 + 9 * np.sin(i), 1) for i in range(48)]
        s = Score(bpm=120, notes=[Note(0, 960, 60, "啦")], source_f0=frames,
                  source_bpm=120, pitch_mode="melody")
        w.load_project(Project.migrate(s), clean=True, confirm=False)
        self.assertEqual(w.roll.ai_f0, frames)
        w.change(pitch_curve=[[24, 69.]])
        part = segments(w.score)[0]
        expected = frames.copy()
        expected[25] = 440.
        self.assertEqual(list(map(float, part["f0"].split()))[:50], expected)
        melody_key = render_key(w.score)
        self.assertEqual(segments(w.score)[0], part)
        w.change(pitch_mode="score")
        self.assertNotIn("f0", segments(w.score)[0])
        self.assertEqual(render_key(w.score), render_key(s.midi_only()))
        self.assertNotEqual(render_key(w.score), melody_key)
        self.assertTrue(w.score.pitch_curve)
        w.change(pitch_mode="melody", pitch_curve=[])
        self.assertEqual(list(map(float, segments(w.score)[0]["f0"].split()))[:50], frames)

    def test_transcription_creates_a_source_layer_local_to_clip(self):
        w = self.w
        source = next(presets.voices())[1]
        clip = Clip.wave("原唱", source, 480)
        t = Track("vocal", "主唱", [clip])
        w.load_project(Project("转录", 120, 4, [t]), clean=True, confirm=False)
        w.pending = (t.id, clip.id, clip.path, False)
        w.job = ("transcribe", w.rev, {"language": "en"})
        frames = [0., 0.] + [float(i + 200) for i in range(48)]
        w.result({"notes": [(0., 1., 60, "啦")], "f0": frames})
        self.assertEqual((w.pair()[1].start, w.score.control), (480, "score"))
        self.assertEqual(w.pair()[0].language, "en")
        self.assertEqual(w.pair()[1].source_f0, frames)
        w.pitch_mode.activated.emit(w.pitch_mode.findData("melody"))
        self.assertEqual(w.score.control, "melody")
        self.assertEqual(w.score.pitch_curve, [])
        self.assertEqual(w.roll.ai_f0, frames)
        w.change(bpm=60)
        self.assertEqual(w.roll.ai_f0[50], frames[25])
        w.file = self.root / "source.sxstudio"
        self.assertTrue(w.save())
        w.load_project(Project.open(w.file), w.file, confirm=False)
        midi = w.project.tracks[1]
        w.pick(midi.id, midi.clips[0].id)
        w.split_clip(*w.target, 960)
        left, right = w.project.tracks[1].clips
        self.assertEqual(left.source_f0, frames[:25])
        self.assertEqual(right.source_f0, frames[25:])
        w.duplicate_clip()
        self.assertEqual(w.pair()[1].source_f0, right.source_f0)

    def test_pitch_modes_are_clip_local(self):
        w = self.w
        self.assertEqual([w.pitch_mode.itemData(i) for i in range(w.pitch_mode.count())],
                         ["score", "melody"])
        w.pitch_mode.activated.emit(w.pitch_mode.findData("melody"))
        self.assertEqual(w.score.control, "melody")
        w.add_clip()
        self.assertEqual(w.pitch_mode.currentData(), "score")

    def test_new_melody_clip_bootstraps_midi_once_and_preserves_baseline(self):
        w = self.w
        s = Score(bpm=120, notes=[Note(0, 960, 60, "啦")], pitch_mode="melody")
        w.load_project(Project.migrate(s), clean=True, confirm=False)
        jobs = []
        def launch(kind, keys, **params):
            jobs.append(params)
            w.job = (kind, w.rev, params)

        frames = [0.] + [258. + i % 7 for i in range(49)]
        with patch.object(w, "launch", side_effect=launch):
            w.synthesize()
            self.assertEqual(w.roll.ai_f0, [])
            self.assertEqual(jobs[0]["control"], "score")
            self.assertNotIn("f0", jobs[0]["segments"][0])
            w.result({"audio": str(next(presets.voices())[1]), "f0": frames})
            self.assertEqual(jobs[1]["control"], "melody")
            self.assertEqual(list(map(float, jobs[1]["segments"][0]["f0"].split()))[:50], frames)
            w.result({"audio": str(next(presets.voices())[1]), "f0": [320.] * 50})
            self.assertEqual(w.roll.ai_f0, frames)
            w.change(pitch_curve=[[24, 62.]])
            w.synthesize()
            self.assertEqual(len(jobs), 3)
            self.assertFalse(jobs[-1]["for_pitch_base"])
            w.change(notes=[Note(0, 960, 65, "啦")])
            self.assertEqual(w.roll.ai_f0, [])
            w.result({"audio": "stale.wav", "f0": [500.]})
            self.assertEqual(w.roll.ai_f0, [])

    def test_all_bundled_prompts_have_aligned_f0(self):
        voices = list(presets.voices())
        self.assertEqual(len(voices), 50)
        for _, wav in voices + list(presets.voices(1)):
            item = json.loads(wav.with_suffix(".json").read_text())[0]
            f0 = np.fromstring(item["f0"], sep=" ")
            self.assertTrue(np.isfinite(f0).all() and np.any(f0 > 60))
            start, end = item["time"]
            self.assertLessEqual(abs(len(f0) - (end - start) / 20), 1)

    def test_pitch_curve_draw_erase_vibrato_and_melody_segments(self):
        w = self.w
        r = w.roll
        w.load_project(
            Project.migrate(
                Score(
                    bpm=120, notes=[Note(0, 960, 60, "风"), Note(1440, 960, 64, "来")]
                )
            ),
            clean=True,
            confirm=False,
        )
        r.center_pitch()
        w.change(pitch_mode="melody")
        # Switch to Pitch Brush (P) and draw upward glide on first note
        QTest.keyClick(r, Qt.Key_P)
        self.assertEqual(r.tool, "pitch")
        p0 = QPoint(round(r.x(120)), round(r.y_midi(60.0)))
        p1 = QPoint(round(r.x(720)), round(r.y_midi(65.0)))
        QTest.mousePress(r.viewport(), Qt.LeftButton, pos=p0)
        QTest.mouseMove(r.viewport(), p1)
        QTest.mouseRelease(r.viewport(), Qt.LeftButton, pos=p1)
        self.assertGreater(len(w.score.pitch_curve), 15)

        # Verify segments() emits 50Hz F0 with exact LEAD_FRAMES alignment
        segs = segments(w.score, ai_f0=[261.6] * 50 + [0] * 25 + [329.6] * 50)
        self.assertIn("f0", segs[0])
        target = singing_target(segs[0])
        vals = [float(x) for x in target["f0"].split()]
        self.assertEqual(vals[:LEAD_FRAMES], [0.0] * LEAD_FRAMES)
        # Voiced glide rises significantly in Hz across the drawn span (frames 6..36)
        voiced = [v for v in vals[LEAD_FRAMES : LEAD_FRAMES + 45] if v > 0]
        self.assertGreater(max(voiced) - voiced[0], 75.0)
        # Rest between 960..1440 ticks (0.5s -> frames 48..72 after lead-in) stays unvoiced 0.0
        self.assertTrue(
            all(v == 0.0 for v in vals[LEAD_FRAMES + 52 : LEAD_FRAMES + 68])
        )

        # Continuous-F0 preview synth tracks the drawn upward glide
        preview_pcm = audio.soundtrack(w.score)[:, 0]
        f0_preview = fast_yin_f0_50hz(
            preview_pcm[:audio.RATE], sr=audio.RATE, hop=audio.RATE // 50
        )
        self.assertGreater(
            float(np.median(f0_preview[25:38])) - float(np.median(f0_preview[5:15])),
            40.0,
        )

        # Vibrato on second note & Eraser (E) on first note
        r.selection = {1}
        r.add_vibrato(depth_cents=80.0, rate_hz=5.8)
        QTest.keyClick(r, Qt.Key_E)
        self.assertEqual(r.tool, "erase")
        QTest.mousePress(r.viewport(), Qt.LeftButton, pos=p0)
        QTest.mouseMove(r.viewport(), p1)
        QTest.mouseRelease(r.viewport(), Qt.LeftButton, pos=p1)
        self.assertFalse(any(s <= 36 for s, _ in w.score.pitch_curve))
        self.assertTrue(any(s >= 72 for s, _ in w.score.pitch_curve))

    def test_marquee_split_monophonic_trim_inline_tab_and_batch_lyrics(self):
        w = self.w
        r = w.roll
        w.load_project(
            Project.migrate(
                Score(
                    notes=[
                        Note(0, 480, 60, "一"),
                        Note(480, 480, 62, "二"),
                        Note(960, 480, 64, "三"),
                    ]
                )
            ),
            clean=True,
            confirm=False,
        )
        r.center_pitch()
        # Marquee box select first two notes
        tl = QPoint(round(r.x(10)), round(r.y(64)))
        br = QPoint(round(r.x(900)), round(r.y(59) + r.row))
        QTest.mousePress(r.viewport(), Qt.LeftButton, pos=tl)
        QTest.mouseMove(r.viewport(), br)
        QTest.mouseRelease(r.viewport(), Qt.LeftButton, pos=br)
        self.assertEqual(r.selection, {0, 1})

        # Copy & Duplicate
        r.copy_selection()
        r.duplicate_selection()
        # Dragging duplicated notes over Note 2 auto-trimmed Note 2 instead of failing!
        self.assertGreaterEqual(len(w.score.notes), 4)
        w.score.validate()

        # Split tool (X) splits a note and marks continuation slur=True
        QTest.keyClick(r, Qt.Key_X)
        self.assertEqual(r.tool, "split")
        mid_pt = QPoint(round(r.x(240)), round(r.y(60) + r.row * 0.5))
        QTest.mouseClick(r.viewport(), Qt.LeftButton, pos=mid_pt)
        self.assertTrue(w.score.notes[1].slur)

        # Inline lyric edit + Tab stepping
        QTest.keyClick(r, Qt.Key_V)
        r.open_inline_lyric(0)
        self.assertTrue(r.inline_edit.isVisible())
        r.inline_edit.setText("春")
        QTest.keyClick(r.inline_edit, Qt.Key_Tab)
        self.assertEqual(w.score.notes[0].lyric, "春")
        self.assertEqual(r.inline_index, 1)
        r.inline_edit.setText("-")
        QTest.keyClick(r.inline_edit, Qt.Key_Return)
        self.assertFalse(r.inline_edit.isVisible())
        self.assertTrue(w.score.notes[1].slur)

        # Batch lyric tokenizer & applicator (mixed CJK, English, slur '-')
        tokens = tokenize_lyrics("风 - love [sweet] 梦")
        self.assertEqual(tokens, ["风", "-", "love", "sweet", "梦"])
        filled = apply_lyrics_to_notes(w.score.notes, tokens, start_index=0)
        self.assertEqual(
            [n.lyric for n in filled[:5]], ["风", "风", "love", "sweet", "梦"]
        )
        self.assertTrue(filled[1].slur)

    def test_arranger_clip_split_duplicate_loop_metronome_and_f0_persistence(self):
        w = self.w
        # Draw F0 curve & attach synthesized WAV + render_f0
        curve = apply_stroke([], [(60, 62.0), (420, 66.0)])
        w.change(pitch_mode="melody", pitch_curve=curve)
        wav = self.root / "rendered.wav"
        sf.write(wav, np.full(24000 * 4, 0.2, dtype=np.float32), 24000)
        sig = render_key(w.score)
        w.renders[sig] = str(wav)
        w.render_f0[sig] = [295.0] * 100
        w.render_f0[render_key(w.score.midi_only())] = [261.6] * 100

        # Save & reopen project preserves pitch_curve, render_path, AND render_f0
        proj_path = self.root / "f0_song.sxstudio"
        w.file = proj_path
        self.assertTrue(w.save())
        reopened = Project.open(proj_path)
        w.load_project(reopened, proj_path, confirm=False)
        self.assertEqual(w.score.pitch_curve, curve)
        self.assertEqual(w.roll.ai_f0, [261.6] * 100)

        # Split clip at bar 2 (tick 1920) & duplicate
        w.set_cursor(1920)
        w.split_clip_at_cursor()
        self.assertEqual(len(w.project.tracks[0].clips), 2)
        w.duplicate_clip()
        self.assertEqual(len(w.project.tracks[0].clips), 3)

        # Loop selected clip + Metronome click mixdown
        w.loop_selected_clip()
        self.assertGreater(w.project.loop_end, w.project.loop_start)
        self.assertTrue(w.loop.isChecked())
        click_mix = mixdown(Project.migrate(Score()), {}, vocal=False, metronome=True)
        self.assertGreater(len(click_mix), 24000)
        self.assertGreater(float(np.max(np.abs(click_mix))), 0.1)


if __name__ == "__main__":
    unittest.main()
