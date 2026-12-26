import os
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio.note_finder import matches
from studio.project import Clip, Project, Track
from studio.score import Note, Score, phone_for, segments
from studio.workstation import Workstation


class ReadingTests(unittest.TestCase):
    def test_hum_and_explicit_override(self):
        score = Score(notes=[Note(0, 240, 60, "嗯"), Note(240, 240, 63, "嗯", "en1")])
        self.assertEqual(segments(score)[0]["phoneme"], "zh_en4 zh_en1")
        self.assertEqual(phone_for(score.notes[0], "en"), "zh_en4")

    def test_mixed_language_readings_and_overrides(self):
        for lang in ("zh", "yue", "en"):
            self.assertEqual(phone_for(Note(0, 480, 60, "IS"), lang), "en_IH1-Z")
            self.assertEqual(phone_for(Note(0, 480, 60, "I’m"), lang), "en_AY1-M")
            self.assertEqual(phone_for(Note(0, 480, 60, "love", "en_L-AH0-V"), lang), "en_L-AH0-V")
        self.assertEqual(phone_for(Note(0, 480, 60, "is", "shi4")), "zh_shi4")
        with self.assertRaisesRegex(ValueError, "zzqxyz.*音素"):
            phone_for(Note(0, 480, 60, "zzqxyz"))

    def test_mixed_track_finds_only_unknown_words(self):
        notes = [Note(i * 480, 480, 60, token) for i, token in enumerate(("我", "is", "zzqxyz"))]
        project = Project("Test", 108, 4, [Track("midi", "Lead", [Clip("Mixed", notes=notes)])])
        self.assertEqual([hit.index for hit in matches(project, problems=True)], [2])
        self.assertEqual([hit.index for hit in matches(project, "en_IH1-Z")], [1])

    def test_english_and_phrase(self):
        t = Track(
            "midi",
            "Lead",
            [
                Clip(
                    "A",
                    notes=[
                        Note(480, 480, 61, "Wind"),
                        Note(0, 480, 60, "Soft"),
                    ],
                )
            ],
            language="en",
        )
        p = Project("Song", 108, 4, [t])
        self.assertEqual([h.index for h in matches(p, "soft WIND")], [1])
        self.assertEqual([h.index for h in matches(p, "en_W-")], [0])
        self.assertFalse(matches(p, problems=True))


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=home.name)
        env.start()
        self.addCleanup(env.stop)
        w = self.w = Workstation()
        w.resize(1320, 820)
        self.clip = Clip(
            "副歌",
            8 * 1920,
            [
                Note(0, 480, 49, "嗯"),
                Note(480, 480, 52, "风"),
                Note(90 * 480, 480, 80, "未拆"),
                Note(91 * 480, 480, 80, "错", "bad9"),
            ],
        )
        p = Project(
            "测试",
            108,
            4,
            [
                Track(
                    "midi",
                    "和声",
                    [Clip("尾声", 120 * 480, [Note(0, 480, 48, "嗯")])],
                    mute=True,
                ),
                Track("midi", "主唱", [self.clip]),
            ],
        )
        w.load_project(p, clean=True, confirm=False)
        w.show()
        w.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def test_mixed_transcript_reopens_and_submits_without_manual_phones(self):
        from pathlib import Path
        from studio import presets
        w = self.w
        clip = Clip.wave("原唱", next(presets.voices())[1], 8 * 1920)
        track = Track("vocal", "人声", [clip])
        w.load_project(Project("混唱", 120, 4, [track]), clean=True, confirm=False)
        w.pending = (track.id, clip.id, clip.path, False)
        w.job = ("transcribe", w.rev, {"language": "zh"})
        w.result({"notes": [(0., .5, 60, "我"), (.5, 1., 60, "is"), (1., 1.5, 60, "你")],
                  "f0": [260.] * 75})
        with tempfile.TemporaryDirectory() as folder:
            w.file = Path(folder) / "mixed.sxstudio"
            self.assertTrue(w.save())
            w.load_project(Project.open(w.file), w.file, confirm=False)
            midi = w.project.tracks[1]
            w.pick(midi.id, midi.clips[0].id)
            self.assertEqual(midi.language, "zh")
            self.assertFalse(w.finder.issues)
            self.assertFalse(w.score.notes[1].phone)
            with patch.object(w, "launch") as launch:
                w.synthesize()
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[0], "svs")
                part = launch.call_args.kwargs["segments"][0]
                self.assertEqual(part["phoneme"], "zh_wo3 en_IH1-Z zh_ni3")

    def test_search_focus_wrap_and_escape(self):
        w = self.w
        f = w.finder
        QTest.keyClick(w, Qt.Key_F, Qt.ControlModifier)
        self.assertTrue(f.isVisible())
        f.scope.setCurrentIndex(1)
        f.query.setText("嗯风")
        self.assertEqual(w.pair()[1], self.clip)
        self.assertEqual(w.roll.selection, {0})
        self.assertEqual(w.song_tick, self.clip.start)
        self.assertEqual(w.roll.cursor_tick, 0)
        self.assertEqual(w.roll.issue_indices, {2, 3})
        self.assertEqual(w.roll.match_indices, {0})
        f.query.setText("en4")
        self.assertEqual(f.counter.text(), "1 / 2")
        self.assertTrue(f.query.hasFocus())
        QTest.keyClick(f.query, Qt.Key_Return)
        self.assertEqual(w.pair()[1].name, "尾声")
        self.assertEqual(w.song_tick, 120 * 480)
        QTest.keyClick(f.query, Qt.Key_Return, Qt.ShiftModifier)
        self.assertEqual(w.pair()[1], self.clip)
        QTest.keyClick(f.query, Qt.Key_Escape)
        self.assertFalse(f.isVisible())
        self.assertFalse(w.roll.match_indices)
        self.assertFalse(w.history)

    def test_validate_and_fix_across_timeline(self):
        w = self.w
        f = w.finder
        w.pick(w.project.tracks[1].id, self.clip.id)
        w.zoom_arrangement(4)
        self.app.processEvents()
        with patch.object(w, "launch") as submit:
            w.synthesize()
            self.app.processEvents()
            submit.assert_not_called()
            self.assertTrue(f.isVisible())
            self.assertEqual(w.roll.selection, {2})
            self.assertTrue(w.phone.hasFocus())
            self.assertIn("未拆", w.statusBar().currentMessage())
            self.assertEqual(w.song_tick, self.clip.start + 90 * 480)
            self.assertEqual(w.roll.cursor_tick, 90 * 480)
            self.assertGreater(w.arr_scroll.value(), 0)
            self.assertTrue(
                w.roll.viewport()
                .rect()
                .contains(w.roll.rect(self.clip.notes[2]).center().toPoint())
            )
            w.lyric.setText("未")
            w.apply_note()
            self.assertEqual(len(f.issues), 1)
            f.next.click()
            self.assertEqual(w.roll.selection, {3})
            w.phone.clear()
            w.apply_note()
            self.assertFalse(f.issues)
            self.assertTrue(f.issue_button.isHidden())
            w.synthesize()
            submit.assert_called_once()
            w.undo(False)
            self.assertEqual(w.roll.issue_indices, {3})
            w.undo(True)
            self.assertFalse(w.roll.issue_indices)

    def test_background_no_focus_steal_and_waiting_playback(self):
        w = self.w
        w.live.setChecked(True)
        old = w.target
        with patch.object(w, "launch") as submit:
            w.live_render()
            self.assertEqual(w.target, old)
            self.assertFalse(w.auto_timer.isActive())
            self.assertTrue(w.finder.issue_button.isVisible())
            w.play()
            self.assertFalse(w.waiting_for_vocal)
            self.assertFalse(w.auto_timer.isActive())
            self.assertEqual(w.roll.selection, {2})
            submit.assert_not_called()

    def test_clip_search_replace_and_undo(self):
        w, f = self.w, self.w.finder
        self.assertTrue(f.isHidden())
        w.pick(w.project.tracks[1].id, self.clip.id)
        w.change(notes=[Note(0, 300, 51, "嗯"), Note(400, 240, 55, "嗯"),
                        Note(800, 300, 54, "风")])
        QTest.keyClick(w, Qt.Key_R, Qt.ControlModifier)
        self.assertTrue(f.isVisible())
        f.query.setText("嗯")
        self.assertEqual(len(f.hits), 2)
        f.replacement.setText("bogus9")
        n = len(w.history)
        f.replace_all.click()
        self.assertEqual(len(w.history), n)
        f.replacement.setText("en1")
        f.replace_all.click()
        self.assertEqual([x.phone for x in w.score.notes], ["zh_en1", "zh_en1", ""])
        self.assertEqual(len(w.history), n+1)
        self.assertFalse(w.project.tracks[0].clips[0].notes[0].phone)
        w.undo(False)
        self.assertFalse(any(x.phone for x in w.score.notes))
        f.query.setText("en4")
        f.replace_one.click()
        self.assertEqual([x.phone for x in w.score.notes], ["zh_en1", "", ""])
        self.assertEqual(w.roll.selection, {1})
        f.scope.setCurrentIndex(1)
        self.assertFalse(f.replace_all.isEnabled())
        self.assertFalse(f.replace_one.isEnabled())
        self.assertEqual(len(f.hits), 2)
        f.dismiss()
        self.assertEqual(f.scope.currentIndex(), 0)
        self.assertTrue(f.isHidden())
