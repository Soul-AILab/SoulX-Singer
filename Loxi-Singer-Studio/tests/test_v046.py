import base64
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QKeySequence,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import numpy as np
import soundfile as sf

from engine.worker import Engine
from studio.runtime import RuntimeDialog, plan
from studio.project import Project, Track
from studio.score import Score, Note, export_midi, segments
from studio.workstation import Workstation


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.wav = self.root / "干声 A.WAV"
        sf.write(self.wav, np.zeros(24000), 24000)
        self.mid = self.root / "歌 词.MIDI"
        self.score = Score(bpm=60, notes=[Note(0, 480, 65, "歌")])
        export_midi(self.score, self.mid)
        self.w = w = Workstation()
        w.resize(1480, 970)
        w.show()
        w.activateWindow()
        w.live.setChecked(False)
        w.load_project(
            Project(
                "导入",
                120,
                4,
                [Track("midi", "歌声", language="yue"), Track("vocal", "人声")],
            ),
            clean=True,
            confirm=False,
        )
        self.app.processEvents()

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def drop(self, widget, paths, pos=None, mods=Qt.NoModifier, cancel=False):
        mime = QMimeData()
        mime.setUrls(
            [
                QUrl.fromLocalFile(str(path)) if isinstance(path, Path) else QUrl(path)
                for path in paths
            ]
        )
        point = pos or widget.rect().center()
        args = (Qt.CopyAction | Qt.MoveAction, mime, Qt.LeftButton, mods)
        enter = QDragEnterEvent(point, *args)
        QApplication.sendEvent(widget, enter)
        if not enter.isAccepted():
            return False
        self.assertEqual(enter.dropAction(), Qt.CopyAction)
        if cancel:
            QApplication.sendEvent(widget, QDragLeaveEvent())
            self.assertTrue(self.w.media_marker.isHidden())
            return False
        event = QDropEvent(QPointF(point), *args)
        QApplication.sendEvent(widget, event)
        self.assertTrue(self.w.media_marker.isHidden())
        self.app.processEvents()
        return event.isAccepted() and event.dropAction() == Qt.CopyAction

    def test_drop_project_anywhere_without_importing_a_clip(self):
        w = self.w
        for i in range(3):
            path = self.root / f"新 工程 {i}.SXSTUDIO"
            project = Project(f"测试 {i}", 95, 3, [Track("vocal", "新录音")])
            project.save(path)
            target = (w.lanes[1], w.roll.viewport(), w)[i]
            self.assertTrue(self.drop(target, [path]))
            self.assertEqual(w.file, str(path))
            self.assertEqual(w.project.data(), project.data())
            self.assertFalse(w.history)
            self.assertFalse(w.drop_hint)
            self.assertTrue(path.exists())

    def test_project_drop_cancel_invalid_recording_and_mixed(self):
        w = self.w
        path = self.root / "新工程.sxstudio"
        Project("新工程", 95, 3, [Track("vocal", "录音")]).save(path)
        current = w.project
        current.title = "尚未保存"
        with patch.object(w, "confirm_leave", return_value=False) as confirm:
            self.assertFalse(self.drop(w, [path]))
            confirm.assert_called_once()
        with patch.object(w, "take", {"track": "record"}):
            self.assertFalse(self.drop(w, [path]))
            self.assertFalse(w.open_project_file(path))
        self.assertFalse(self.drop(w, [path, self.wav]))
        self.assertFalse(self.drop(w, [self.mid, path]))
        self.assertFalse(self.drop(w, [path, path]))
        self.assertFalse(self.drop(w, ["https://example.org/file.sxstudio"]))
        path.write_text("invalid")
        with patch.object(w, "warn") as warn, patch.object(w, "confirm_leave") as confirm:
            self.assertFalse(self.drop(w, [path]))
            warn.assert_called_once()
            confirm.assert_not_called()
        self.assertIs(w.project, current)
        self.assertIsNone(w.file)

    def test_repeated_external_open_keeps_edits(self):
        path = self.root / "文件.sxstudio"
        self.w.project.save(path)
        self.assertTrue(self.w.open_project_file(path))
        self.w.project.title = "编辑中"
        with patch.object(self.w, "confirm_leave") as confirm:
            self.assertTrue(self.drop(self.w, [path]))
            confirm.assert_not_called()
        self.assertEqual(self.w.project.title, "编辑中")

    def test_drop_tempo_lyrics_focus_undo_redo_delete(self):
        w = self.w
        lane = w.lanes[1]
        x = round(lane.x_of(960))
        self.assertTrue(self.drop(lane, [self.mid], QPoint(x, 15)))
        t, c = w.pair()
        self.assertEqual(
            (t.name, t.language, c.start, c.notes[0].lyric, c.notes[0].length),
            ("歌声", "yue", 960, "歌", 960),
        )
        self.assertEqual(len(w.project.tracks), 2)
        self.assertTrue(w.lanes[1].hasFocus())
        QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
        self.assertFalse(w.project.tracks[0].clips)
        QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
        self.assertEqual(w.pair()[1].start, 960)
        self.assertTrue(self.drop(w.lanes[1], [self.mid], QPoint(x, 15)))
        self.assertEqual(len(w.project.tracks), 3)
        QTest.keyClick(w.lanes[3], Qt.Key_Delete)
        self.assertFalse(w.project.tracks[2].clips)
        self.assertTrue(self.mid.exists())

    def test_audio_header_and_roll_and_mixed_drop(self):
        w = self.w
        w.seek(480)
        self.assertTrue(self.drop(w._track_rows[1]["name"], [self.wav]))
        t, c = w.pair()
        self.assertEqual((t.kind, c.start, c.seconds), ("vocal", 480, 1))
        self.assertTrue(self.drop(w.lanes[1], [self.wav]))
        self.assertEqual(w.pair()[0].kind, "audio")
        w.pick(w.project.tracks[0].id, None)
        self.app.processEvents()
        before = w.project.data()
        archive = self.root / "集合.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(self.mid, "原曲.mid")
        self.assertTrue(self.drop(w.roll.viewport(), [archive, self.wav]))
        self.assertEqual(len(w.project.tracks), 5)
        self.assertEqual([t.clips[0].start for t in w.project.tracks[-2:]], [480, 480])
        w.undo(False)
        self.assertEqual(w.project.data(), before)

    def test_cancel_invalid_or_recording_does_not_import(self):
        w = self.w
        lane = w.lanes[1]
        self.assertFalse(self.drop(lane, [self.mid], cancel=True))
        self.assertFalse(self.drop(lane, ["https://example.org/song.mid"]))
        self.assertFalse(self.drop(lane, [self.wav, self.root / "info.txt"]))
        with patch.object(w, "warn") as warn:
            self.assertFalse(self.drop(lane, [self.wav, self.root / "gone.mid"]))
            warn.assert_called_once()
        with patch.object(w, "take", {"track": "record"}):
            self.assertFalse(self.drop(lane, [self.mid]))
        self.assertFalse(w.history)

    def test_scrolled_alt_drop_and_no_full_row_tint(self):
        w = self.w
        w.zoom_arrangement(3)
        w.arr_scroll.setValue(240)
        lane = w.lanes[1]
        tick = lane.tick_of(173)
        self.assertTrue(w.arr_scroll.value())
        a = lane.grab().toImage()
        lane.track_selected = False
        self.assertEqual(a, lane.grab().toImage())
        self.assertTrue(self.drop(lane, [self.mid], QPoint(173, 12), Qt.AltModifier))
        self.assertEqual(w.pair()[1].start, tick)

    def test_menu_roles(self):
        actions = {a.menuRole(): a for a in self.w.settings_menu.actions()}
        self.assertIn("关于", actions[QAction.AboutRole].text())
        self.assertEqual(
            actions[QAction.PreferencesRole].shortcut(), QKeySequence("Ctrl+,")
        )
        self.assertIs(
            actions[QAction.ApplicationSpecificRole], self.w.release_notice.check
        )

    def test_mps_profile_restore_and_auto(self):
        w = self.w
        w.hardware = dict(backend="mps", chip="M3", memory=16, free=0)
        with patch.object(sys, "platform", "darwin"):
            d = RuntimeDialog(w)
            self.assertIn("FP32", d.local.text())
            self.assertFalse(any("合批" in d.profile.itemText(i) for i in range(d.profile.count())))
            i = next(
                i for i in range(d.profile.count()) if d.profile.itemData(i)["mps_fp16"]
            )
            d.profile.setCurrentIndex(i)
            self.assertIn("混合精度", d.local.text())
            self.assertNotIn("Whisper", d.local.text())
            self.assertNotIn("扩散网络", d.local.text())
            self.assertEqual(len(d.local.text().splitlines()), 2)
            d.apply()
            self.assertTrue(w.settings["mps_fp16"])
            self.assertIn("FP16", plan(w.hardware, w.settings))
            again = RuntimeDialog(w)
            self.assertEqual(again.profile.currentIndex(), i)
            again.profile.setCurrentIndex(0)
            again.apply()
            self.assertFalse(w.settings["mps_fp16"])
            self.assertIn("FP32", plan(w.hardware, w.settings))

    def test_empty_project_drop_replaces_only_placeholder(self):
        w = self.w
        w.load_project(Project.migrate(Score()), clean=True, confirm=False)
        self.app.processEvents()
        before = w.project.data()
        self.assertTrue(self.drop(w.lanes[1], [self.mid], QPoint(0, 15)))
        self.assertEqual(len(w.project.tracks[0].clips), 1)
        self.assertTrue(w.project.tracks[0].clips[0].notes)
        w.undo(False)
        self.assertEqual(w.project.data(), before)

class CompatibilityTests(unittest.TestCase):
    def test_retired_mode_migration(self):
        score = Score(notes=[Note(0, 480, 62, "风")])
        self.assertEqual(
            Score.decode(dict(score.data(), pitch_mode="joint")).control, "score"
        )
        score.pitch_curve = [[8, 64.0]]
        self.assertEqual(
            Score.decode(dict(score.data(), pitch_mode="joint")).control, "melody"
        )
        data = Project.migrate(score).data()
        clip = data["tracks"][0]["clips"][0]
        clip.update(pitch_mode="joint", source_f0=[260.0], source_bpm=108)
        loaded = Project.decode(data)
        c = loaded.tracks[0].clips[0]
        self.assertEqual(
            (c.pitch_mode, c.pitch_curve, c.source_f0),
            ("melody", score.pitch_curve, [260.0]),
        )
        self.assertNotIn("joint", str(loaded.data()))
        clip["pitch_curve"] = []
        self.assertEqual(Project.decode(data).tracks[0].clips[0].pitch_mode, "melody")
        clip["source_f0"] = []
        self.assertEqual(Project.decode(data).tracks[0].clips[0].pitch_mode, "score")

    def test_mps_mixed_failure_retries_and_stays_fp32(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, torch=Mock()),
        ):
            e = Engine()
            e.unload = Mock()
            e.render = Mock(side_effect=[RuntimeError("unsupported dtype"), {}, {}])
            j = dict(kind="svs", output=tmp, device="mps", mps_fp16=True)
            e.run(j)
            e.run(j)
            calls = [c.args[0] for c in e.render.call_args_list]
            self.assertEqual([j["mps_fp16"] for j in calls], [True, False, False])
            self.assertTrue(
                all(j["device"] == "mps" and not j["accelerated"] for j in calls)
            )
            self.assertTrue(calls[-1]["precision_fallback"])
