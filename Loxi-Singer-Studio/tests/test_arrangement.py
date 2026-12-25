import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication, QInputDialog, QPushButton, QToolButton
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt, QThreadPool

from studio import presets
from studio.project import Clip, Project, Track, mixdown, render_key
from studio.score import Score, Note
from studio.workstation import Workstation


class ArrangementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, SOULX_STUDIO_HOME=self.temp.name)
        self.env.start()
        self.app = QApplication.instance() or QApplication([])
        self.w = Workstation()
        self.w.show()
        self.app.processEvents()
        self.path = self.root / "take.wav"
        sf.write(self.path, np.full(24000, 0.25), 24000)

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()
        self.env.stop()
        self.temp.cleanup()

    def test_library_inserts_english_prompt_without_changing_other_tracks(self):
        from studio.media import Browser

        w = self.w
        b = Browser(w, voices=True)
        b.lang.setCurrentIndex(b.lang.findData("en"))
        b.variant.setCurrentIndex(1)
        b.insert()
        original = w.pair()[0]
        self.assertTrue(original.reference.endswith("EN_SPK_0_1.flac"))
        b = Browser(w)
        b.lang.setCurrentIndex(b.lang.findData("en"))
        b.variant.setCurrentIndex(1)
        self.assertIn("K:C", b.text.toPlainText())
        b.insert()
        track = w.pair()[0]
        self.assertEqual(track.language, "en")
        self.assertTrue(track.reference.endswith("EN_SPK_0_0.flac"))
        self.assertTrue(track.annotation.endswith("EN_SPK_0_0.json"))
        self.assertEqual(w.project.find(original.id)[0].reference, original.reference)

    def test_drag_to_vocal_and_edit_shortcuts(self):
        w = self.w
        audio = Clip.wave("录音", str(self.path), 73)
        p = Project("拖放", 120, 4, [
            Track("audio", "源", [audio]), Track("vocal", "目标"), Track("midi", "旋律")
        ])
        w.load_project(p, clean=True, confirm=False)
        w.activateWindow()
        self.app.processEvents()
        source, dest, midi = w.lanes[1:]
        point = source.bounds(audio).center().toPoint()
        def drag(lane):
            target = source.mapFromGlobal(lane.mapToGlobal(point))
            QTest.mousePress(source, Qt.LeftButton, pos=point)
            QTest.mouseMove(source, target)
            QTest.mouseRelease(source, Qt.LeftButton, pos=target)
            self.app.processEvents()
        drag(midi)
        self.assertEqual(w.project, p)
        drag(dest)
        self.assertEqual(w.target, (p.tracks[1].id, audio.id))
        self.assertEqual(w.pair()[1].start, 73)
        self.assertEqual(w.project.tracks[0].clips, [])
        QTest.keyClick(dest, Qt.Key_D, Qt.ControlModifier)
        self.assertEqual(len(w.pair()[0].clips), 2)
        QTest.keyClick(dest, Qt.Key_Backspace)
        self.assertEqual(len(w.pair()[0].clips), 1)
        QTest.keyClick(dest, Qt.Key_C, Qt.ControlModifier)
        QTest.mouseClick(source, Qt.LeftButton, pos=point)
        QTest.keyClick(source, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual(w.pair()[0].kind, "audio")
        self.assertNotEqual(w.pair()[1].id, audio.id)
        QTest.keyClick(source, Qt.Key_Delete)
        self.assertFalse(w.pair()[0].clips)
        w.undo(False)
        self.assertEqual(w.pair()[1].path, str(self.path))

    def test_box_select_audio_copy_cut_paste_and_undo(self):
        from PySide6.QtCore import QPoint
        w = self.w
        rows = [Track(kind, str(i), [Clip.wave(str(i), self.path, 240 + i * 240)])
                for i, kind in enumerate(("audio", "vocal", "audio"))]
        w.load_project(Project("box", 120, 4, rows), clean=True, confirm=False)
        w.activateWindow()
        self.app.processEvents()
        a, b, c = w.lanes[1:]
        start = QPoint(4, 20)
        end = a.mapFromGlobal(b.mapToGlobal(QPoint(round(a.x_of(900)), 35)))
        QTest.mousePress(a, Qt.LeftButton, pos=start)
        QTest.mouseMove(a, end)
        QTest.mouseRelease(a, Qt.LeftButton, pos=end)
        self.assertEqual(len(w.clip_ids), 2)
        QTest.keyClick(a, Qt.Key_X, Qt.ControlModifier)
        self.assertEqual([len(t.clips) for t in w.project.tracks], [0, 0, 1])
        QTest.mouseClick(c, Qt.LeftButton, pos=start)
        QTest.keyClick(c, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual([len(t.clips) for t in w.project.tracks], [0, 0, 1])
        QTest.mouseClick(a, Qt.LeftButton, pos=start)
        w.seek(480)
        QTest.keyClick(a, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual([t.clips[0].start for t in w.project.tracks], [480, 720, 720])
        QTest.keyClick(a, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(len(w.clip_ids), 3)
        QTest.keyClick(a, Qt.Key_D, Qt.ControlModifier)
        self.assertEqual([len(t.clips) for t in w.project.tracks], [2, 2, 2])
        w.undo(False)
        self.assertEqual([len(t.clips) for t in w.project.tracks], [1, 1, 1])

    def test_track_header_and_note_deletion_are_independent(self):
        w = self.w
        w.activateWindow()
        w.add_track("audio")
        self.app.processEvents()
        name = w._track_rows[-1]["name"]
        QTest.mouseClick(name, Qt.LeftButton)
        QTest.keyClick(name, Qt.Key_Backspace)
        self.assertEqual(len(w.project.tracks), 1)
        w.roll.setFocus()
        w.roll.selection = {0}
        before = len(w.score.notes)
        QTest.keyClick(w.roll, Qt.Key_Backspace)
        self.assertEqual(len(w.score.notes), before-1)
        self.assertEqual(len(w.project.tracks), 1)

    def test_migration_relocation_and_mix(self):
        s = Score(
            "旧工程", 120, 4, [Note(0, 480, 63)], backing=str(self.path), language="yue"
        )
        old = self.root / "old.sxstudio"
        s.save(old)
        p = Project.open(old)
        self.assertEqual([t.kind for t in p.tracks], ["midi", "audio"])
        self.assertEqual(p.tracks[0].language, "yue")
        p.tracks[1].clips[0].start = 960
        p.tracks[1].solo = True
        new = self.root / "v2.sxstudio"
        p.save(new)
        self.path.unlink()
        p = Project.open(new)
        y = mixdown(p, {}, True)
        self.assertEqual(y.shape, (88200, 2))
        self.assertEqual(np.max(y[:44100]), 0)
        self.assertAlmostEqual(y[55125, 0], 0.25 * 0.65, places=4)
        p.tracks[1].mute = True
        self.assertEqual(len(mixdown(p, {})), 0)

    def finish_mix(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(3000))
        self.app.processEvents()

    def test_muted_clip_transport_and_restore_during_playback(self):
        w = self.w
        p = Project.migrate(Score(notes=[Note(0, 1920, 63)]))
        p.tracks[0].clips[0].muted = True
        p.tracks.append(Track("audio", "伴奏", [Clip.wave("伴奏", str(self.path))], mute=True))
        w.load_project(p, clean=True, confirm=False)
        w.renders[render_key(w.score)] = str(self.path)
        w.live.setChecked(False)
        w.seek(120)
        w.play_btn.click()
        self.finish_mix()
        self.assertTrue(w.playing)
        self.assertTrue(w.restore_clip_btn.isVisible())
        self.assertIn("恢复片段声音", w.statusBar().currentMessage())
        QTest.qWait(80)
        self.assertGreater(w.song_tick, 120)
        w.play_btn.click()
        self.assertFalse(w.playing)
        w.play_btn.click()
        self.assertTrue(w.playing)
        pos = w.song_tick
        w.restore_clip_btn.click()
        self.finish_mix()
        self.assertTrue(w.playing)
        self.assertGreaterEqual(w.song_tick, pos)
        self.assertGreater(np.max(w.signal_cache), 0.2)
        self.assertFalse(w.restore_clip_btn.isVisible())
        self.assertTrue(w.project.tracks[1].mute)
        w.play_btn.click()
        w.undo(False)
        self.assertTrue(w.pair()[1].muted)

    def test_play_empty_and_excluded_audio(self):
        w = self.w
        w.load_project(Project.migrate(Score()), clean=True, confirm=False)
        w.play_btn.click()
        self.finish_mix()
        self.assertFalse(w.playing)
        self.assertIn("没有可播放的片段", w.statusBar().currentMessage())
        w.add_audio_path(str(self.path), "audio")
        w.set_track(w.pair()[0].id, "mute", True)
        w.play_btn.click()
        self.finish_mix()
        self.assertTrue(w.playing)
        self.assertIn("静音（M）", w.statusBar().currentMessage())

    def test_prompt_is_track_scoped_and_in_history(self):
        w = self.w
        w.add_clip()
        w.change(notes=[Note(0, 480, 61)])
        first = w.target
        w.add_track("midi")
        other = w.target
        _, wav = next(presets.voices())
        w.set_prompt(first[0], str(wav))
        self.assertEqual(w.score.reference, "")
        w.pick(*first)
        self.assertEqual(w.score.reference, str(wav))
        t, _ = w.pair()
        self.assertEqual({w.project.score(t, c).reference for c in t.clips}, {str(wav)})
        w.undo(False)
        self.assertEqual(w.project.find(first[0])[0].reference, "")
        w.undo(True)
        path = self.root / "track.sxstudio"
        w.project.save(path)
        restored = Project.open(path)
        self.assertEqual(restored.find(other[0])[0].reference, "")
        self.assertEqual(restored.find(first[0])[0].reference, str(wav))
        self.assertFalse(
            any("reference" in c for t in restored.data()["tracks"] for c in t["clips"])
        )

    def test_async_result_respects_original_clip_and_offset(self):
        w = self.w
        w.set_cursor(960)
        w.add_audio_path(str(self.path), "audio")
        tid, cid = w.target
        w.add_audio_path(str(self.path), "audio", tid, 1920)
        other = w.target
        w.job = ("separate", w.rev, {})
        w.pending = (tid, cid, str(self.path), False)
        w.result({"audio": str(self.path), "backing": str(self.path)})
        self.assertEqual(w.target, other)
        t, c = w.project.find(tid, cid)
        self.assertTrue(c.muted)
        self.assertFalse(t.clips[1].muted)
        self.assertEqual([t.clips[0].start for t in w.project.tracks[-2:]], [960, 960])
        self.assertEqual([t.kind for t in w.project.tracks[-2:]], ["vocal", "audio"])

    def test_stale_synthesis_does_not_bounce(self):
        from studio.project import render_key

        w = self.w
        key = render_key(w.score)
        tid, cid = w.target
        w.job = ("svs", w.rev, {})
        w.pending = (tid, cid, key, True)
        w.change(bpm=136)
        w.result({"audio": str(self.path)})
        self.assertEqual(len(w.project.tracks), 1)
        self.assertNotIn(key, w.renders)

    def test_record_target_survives_track_selection(self):
        w = self.w
        original = w.target
        w.set_cursor(1920)
        menu = next(
            b.menu() for b in w.findChildren(QToolButton) if "＋ 轨道" in b.text()
        )
        menu.actions()[1].trigger()
        target = w.target[0]
        self.assertEqual(w.pair()[0].kind, "vocal")
        with patch.object(
            QInputDialog,
            "getItem",
            side_effect=lambda parent, title, label, items, *args: (items[0], True),
        ):
            b = next(
                b
                for b in w.track_area.widget().findChildren(QPushButton)
                if "录音" in b.text()
            )
            b.click()
            self.assertIsNotNone(w.take, w.statusBar().currentMessage())
            w.pick(*original)
            for _ in range(12):
                QTest.qWait(10)
                time.sleep(0.01)
            w.record(target)
        t, _ = w.project.find(target)
        self.assertEqual(len(t.clips), 1)
        self.assertEqual(t.clips[0].start, 1920)
        self.assertGreater(sf.info(t.clips[0].path).duration, 0.1)
        self.assertIsNone(w.take)

    def test_keyboard_midi_take_is_added_to_armed_track(self):
        w = self.w
        original = w.target
        w.add_track("midi")
        tid = w.target[0]
        w.set_cursor(960)
        with (
            patch.object(
                QInputDialog,
                "getItem",
                side_effect=lambda parent, title, label, items, *args: (items[0], True),
            ),
        ):
            w.record(tid)
            w.pick(*original)
            QTest.keyPress(w, Qt.Key_A)
            QTest.qWait(80)
            QTest.keyRelease(w, Qt.Key_A)
            QTest.keyClick(w, Qt.Key_X)
            QTest.keyPress(w, Qt.Key_S)
            QTest.qWait(55)
            QTest.keyRelease(w, Qt.Key_S)
            w.end_record()
        t, c = w.pair()
        self.assertEqual((t.id, c.start), (tid, 960))
        self.assertEqual([n.pitch for n in c.notes], [60, 74])
        self.assertTrue(all(n.length > 30 for n in c.notes))
        self.assertLessEqual(c.notes[0].end, c.notes[1].tick)

    def test_cached_vocal_survives_save_as_and_input_changes(self):
        w = self.w
        _, voice = next(presets.voices())
        source = self.root / "singer.wav"
        source.write_bytes(voice.read_bytes())
        w.change(reference=str(source), annotation=str(voice.with_suffix(".json")))
        from studio.project import render_key

        key = render_key(w.score)
        w.renders[key] = str(self.path)
        w.file = self.root / "arrangement.sxstudio"
        self.assertTrue(w.save())
        self.path.unlink()
        source.unlink()
        project = Project.open(w.file)
        w.load_project(project, w.file)
        self.assertFalse(w.missing())
        self.assertTrue(Path(w.render).is_file())
        w.change(bpm=125)
        self.assertTrue(w.missing())
        w.undo(False)
        self.assertFalse(w.missing())
