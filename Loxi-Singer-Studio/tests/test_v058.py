"""Saved names, stable arrangement navigation and non-destructive voice management."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from studio import presets, voices
from studio.project import Clip, Project, Track, render_key
from studio.voice_browser import AddVocal, LyricsEditor, VoiceBrowser
from studio.workstation import Workstation


class Studio058(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.w = Workstation()
        self.w.live.setChecked(False)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def test_title_first_save_as_undo_rename_and_legacy(self):
        w = self.w
        w.change(bpm=92)
        key = render_key(w.score)
        path = self.home / "演示.第二版.sxstudio"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            self.assertTrue(w.save())
        self.assertEqual(w.title.text(), path.stem)
        self.assertEqual(Project.open(path).title, path.stem)
        self.assertEqual(render_key(w.score), key)
        w.undo(False)
        self.assertEqual(w.project.title, path.stem)
        other = self.home / "副本"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(other), "")):
            self.assertTrue(w.save(True))
        w.undo(True)
        self.assertEqual(w.score.title, "副本")
        w.change(title="自定义")
        self.assertTrue(w.save())
        self.assertEqual(Project.open(other.with_suffix(".sxstudio")).title, "自定义")
        data = json.loads(path.read_text())
        data.pop("saved_stem")
        data["title"] = "山谷来风"
        path.write_text(json.dumps(data))
        self.assertEqual(Project.open(path).title, path.stem)

    def test_save_error_keeps_title_and_path(self):
        w = self.w
        before = w.project.data(), w.file
        with patch.object(QFileDialog, "getSaveFileName", return_value=("failed", "")), \
                patch.object(Project, "save", side_effect=OSError), patch.object(w, "warn"):
            self.assertFalse(w.save(True))
        self.assertEqual((w.project.data(), w.file), before)

    def test_alternating_empty_lanes_does_not_shift_content(self):
        w = self.w
        w.add_track("vocal")
        w.add_track("midi")
        self.app.processEvents()

        def layout():
            return w.editor_split.sizes(), w.lanes[0].extent, w.lanes[1].x_of(9600)

        initial = layout()
        for i in range(6):
            lane = w.lanes[2 + i % 2]
            QTest.mouseClick(lane, Qt.LeftButton, pos=QPoint(round(lane.width() * .94), 24))
            self.app.processEvents()
            self.assertEqual(layout(), initial)
            self.assertEqual(w.pair()[0].kind, "midi" if i % 2 else "vocal")
        with patch.object(w, "take", {"track": w.target[0]}):
            self.assertGreater(w._arrangement_extent(), initial[1])

    def test_vocal_action_imports_selected_clip_and_appends(self):
        w = self.w
        src = self.home / "vocal.flac"
        src.write_bytes(presets.DEFAULT.read_bytes())
        track = Track("vocal", "阿月", [Clip.wave("你好", src)], language="yue")
        w.load_project(Project("Test", 100, 4, [w.project.tracks[0], track]), confirm=False)
        before = w.project.data()
        seen = []

        def add(dlg):
            if seen:
                dlg.target.setCurrentIndex(1)
                self.assertFalse(dlg.language.isEnabled())
            dlg.accept()
            return dlg.result()

        def inspect(browser):
            seen.append(browser.take.path)
            self.assertTrue(browser.use.isHidden())
            self.assertEqual(browser.singer.language, "yue")
            self.assertTrue(browser.transcribe.isEnabled())
            self.assertFalse(browser.annotated)
            browser.reject()

        with patch.object(AddVocal, "exec", add), patch.object(VoiceBrowser, "exec", inspect):
            w._handle_lane_action("add_voice", track.id, track.clips[0].id, 0)
            w.add_voice_btn.click()
        self.assertEqual(w.project.data(), before)
        src.unlink()
        s = voices.catalog()[0]
        self.assertEqual(s.name, "阿月")
        self.assertEqual([t.name for t in s.takes], ["你好", "你好 (2)"])
        self.assertEqual([t.path for t in s.takes], seen)
        self.assertTrue(all(t.path.is_file() for t in s.takes))

    def test_preset_alias_hide_take_hide_singer_restore(self):
        b = VoiceBrowser(self.w)
        b.show()
        with patch.object(QInputDialog, "getText", side_effect=[("歌手甲", True), ("副歌", True)]):
            b.rename(True)
            b.rename(False)
        self.assertEqual(presets.label(""), "歌手甲 · 副歌")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            b.remove_singer()
        self.assertEqual(len(b.catalog), 50)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            b.remove_take()
            self.assertEqual(len(b.singer.takes), 1)
            self.assertNotEqual(b.take.path, presets.DEFAULT)
            b.remove_singer()
            self.assertEqual(len(b.catalog), 49)
            b.restore_builtin()
        self.assertEqual(len(b.catalog), 50)
        self.assertEqual(len(b.singer.takes), 2)
        self.assertEqual(presets.label(""), presets.LABELS[presets.DEFAULT.name])
        b.reject()

    def test_edit_slur_preserves_alignment_and_existing_project(self):
        w = self.w
        b = VoiceBrowser(w)
        old = b.take.path.with_suffix(".json")
        original = old.read_bytes()
        data = json.loads(original)
        dlg = LyricsEditor(b, 3)
        dlg.table.item(3, 1).setText("来")
        self.assertFalse(dlg.table.item(3, 2).text())
        dlg.table.item(3, 2).setText("invalid")
        dlg.accept()
        self.assertIsNone(dlg.result_path)
        self.assertEqual(dlg.table.currentRow(), 3)
        dlg.table.item(3, 2).setText("")
        dlg.accept()
        path = dlg.result_path
        self.assertTrue(presets.is_personal(path))
        self.assertEqual(old.read_bytes(), original)
        edited = json.loads(path.with_suffix(".json").read_text())
        for field in ("note_type", "duration", "time", "f0"):
            self.assertEqual(data[0][field], edited[0][field])
        self.assertEqual(edited[0]["text"].split()[4:6], ["来", "来"])
        self.assertEqual(edited[0]["phoneme"].split()[4:6], ["zh_lai2", "zh_lai2"])
        b.reload(path)
        b.insert()
        key = render_key(w.score)
        b = VoiceBrowser(w)
        dlg = LyricsEditor(b, 3)
        dlg.table.item(3, 2).setText("lai4")
        dlg.accept()
        self.assertNotEqual(dlg.result_path, path)
        b.reload(dlg.result_path)
        self.assertEqual(len(b.singer.takes), 1)
        self.assertEqual(b.words[3].phone, "zh_lai4")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            b.remove_singer()
        self.assertEqual(len(voices.catalog()), 50)
        self.assertEqual(render_key(w.score), key)
        self.assertEqual(json.loads(path.with_suffix(".json").read_text()), edited)
        saved = self.home / "test.sxstudio"
        w.project.save(saved)
        reopened = Project.open(saved).tracks[0]
        self.assertTrue(Path(reopened.reference).exists())
        self.assertEqual(json.loads(Path(reopened.annotation).read_text()), edited)
        b.reject()
