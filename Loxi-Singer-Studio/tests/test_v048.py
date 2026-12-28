import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import soundfile as sf
from PySide6.QtCore import QPoint, Qt, QMimeData, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from studio import presets, voices
from annotation_checks import check_part
from studio.media import Browser
from studio.project import Project
from studio.workstation import Workstation

ZH = presets.DEFAULT
EN = ZH.with_name("EN_SPK_0_0.flac")


def result(word="你"):
    return dict(
        notes=[[0.1, 0.25, 60, word], [0.25, 0.4, 61, word], [0.5, 0.7, 60, word]],
        slurs=[False, True, False],
        f0=list(range(100, 150)),
    )


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.dict(os.environ, SOULX_STUDIO_HOME=self.tmp.name)
        p.start()
        self.addCleanup(p.stop)

    def test_100_builtin_timelines(self):
        singers = voices.catalog()
        self.assertEqual(len(singers), 50)
        for s in singers:
            for take in s.takes:
                words, curve = voices.timeline(take.path.with_suffix(".json"))
                self.assertTrue(words and curve)
                self.assertLessEqual(words[-1].end, sf.info(take.path).duration + 0.03)
                self.assertTrue(all(w.start < w.end and w.phone for w in words))
        words, _ = voices.timeline(ZH.with_suffix(".json"))
        self.assertEqual("".join(w.text for w in words[:5]), "乌云又笼罩")

    def test_import_crop_is_immutable_and_batch_failure_rolls_back(self):
        s = voices.import_takes(voices.new_singer("歌手", "zh"), [ZH, ZH])
        self.assertNotEqual(s.takes[0].name, s.takes[1].name)
        first = s.takes[0].path
        orig = first.read_bytes()
        with self.assertRaises((RuntimeError, OSError)):
            voices.import_takes(s, [ZH, Path(self.tmp.name) / "missing.wav"])
        self.assertEqual(len(list(s.folder.glob("*.flac"))), 2)
        self.assertEqual(voices.catalog()[0], s)
        s = voices.import_takes(s, [first], (0.5, 1.5))
        self.assertEqual(voices.catalog()[0], s)
        self.assertEqual(first.read_bytes(), orig)
        self.assertEqual(sf.info(s.takes[-1].path).frames, 44100)
        self.assertFalse(s.takes[-1].path.with_suffix(".json").exists())
        self.assertNotEqual(voices.new_singer("歌手", "zh").name, s.name)

    def test_transcript_timing_and_language(self):
        for lang, word in [("zh", "你"), ("en", "keep")]:
            parts = voices.prompt_annotation(result(word), lang, 1)
            part = parts[0]
            check_part(part)
            self.assertEqual(part["time"], [100, 700])
            self.assertEqual(part["note_type"], "2 3 1 2")
            self.assertTrue(part["phoneme"].startswith(lang + "_"))
            self.assertEqual(part["f0"].split(), [f"{v}.0" for v in range(105, 135)])
            path = Path(self.tmp.name) / "test.json"
            path.write_text(json.dumps(parts))
            words, curve = voices.timeline(path)
            self.assertEqual(len(words), 2)
            self.assertAlmostEqual(words[0].end, 0.4)
            self.assertEqual(curve[0], (0.1, 105))
        for bad in (
            dict(notes=[]),
            dict(result(), recognized_words=0),
            dict(result(), f0=[float("nan")] * 50),
        ):
            with self.assertRaises(ValueError):
                voices.prompt_annotation(bad, "zh", 1)


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.dict(os.environ, SOULX_STUDIO_HOME=self.tmp.name)
        p.start()
        self.addCleanup(p.stop)
        self.w = w = Workstation()
        w.live.setChecked(False)
        w.show()
        self.b = b = Browser(w, True)
        b.show()
        self.app.processEvents()

    def tearDown(self):
        self.b.reject()
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def test_settings_and_filtered_browser(self):
        self.assertEqual(self.w.settings_button.text(), "推理设置")
        with patch("studio.runtime.RuntimeDialog.exec", return_value=0) as show:
            self.w.settings_button.click()
            show.assert_called_once()
        b = self.b
        b.search.setText("not a singer")
        self.assertFalse(b.use.isEnabled())
        self.assertFalse(b.listen.isEnabled())
        self.assertFalse(b.words)
        b.search.clear()
        self.assertTrue(b.use.isEnabled())
        b.lang.setCurrentIndex(b.lang.findData("en"))
        self.assertEqual(b.items.count(), 25)

    def test_click_word_and_seek_while_playing(self):
        b = self.b
        item = b.lyrics.item(3)
        target = b.lyrics.visualItemRect(item).center()
        QTest.mouseClick(b.lyrics.viewport(), Qt.LeftButton, pos=target)
        self.assertAlmostEqual(b.preview.position, b.words[3].start)
        b.listen.click()
        QTest.qWait(120)
        self.assertGreater(b.preview.position, b.words[3].start)
        QTest.mouseClick(b.preview, Qt.LeftButton, pos=b.preview.rect().center())
        self.assertAlmostEqual(b.preview.position, b.preview.duration / 2, delta=0.06)
        self.assertTrue(b.preview.timer.isActive())
        b.listen.click()
        paused = b.preview.position
        QTest.qWait(60)
        self.assertEqual(paused, b.preview.position)
        b.listen.click()
        self.assertTrue(b.preview.player.reference_playing())
        b.variant.setCurrentIndex(1)
        self.assertFalse(b.preview.player.reference_playing())
        self.assertEqual(b.preview.position, 0)

    def test_sidebar_progress_independent_of_project(self):
        self.b.reject()
        w = self.w
        w.seek(720)
        QTest.mouseClick(w.wave, Qt.LeftButton, pos=w.wave.rect().center())
        self.assertAlmostEqual(w.wave.position, w.wave.duration / 2, delta=0.12)
        w.preview_btn.click()
        QTest.qWait(120)
        w.preview_btn.click()
        pos = w.wave.position
        self.assertGreater(pos, 4.46)
        self.assertFalse(w.player.reference_playing())
        w.preview_btn.click()
        QTest.qWait(100)
        self.assertGreater(w.wave.position, pos)
        self.assertEqual(w.song_tick, 720)
        self.assertFalse(w.playing)
        w.stop()
        self.assertEqual(w.wave.position, 0)

    def test_range_audition_crop_and_reopen(self):
        b = self.b
        wave = b.preview
        a = QPoint(9, 30)
        QTest.mousePress(wave, Qt.LeftButton, pos=a)
        QTest.mouseMove(wave, QPoint(130, 30))
        QTest.mouseRelease(wave, Qt.LeftButton, pos=QPoint(130, 30))
        self.assertGreater(wave.start, 1)
        self.assertFalse(b.use.isEnabled())
        b.start.setValue(1)
        b.end.setValue(1.2)
        b.listen.click()
        QTest.qWait(450)
        self.assertFalse(wave.timer.isActive())
        self.assertAlmostEqual(wave.position, 1)
        b.crop.click()
        self.assertTrue(b.singer.folder)
        self.assertFalse(b.words)
        self.assertAlmostEqual(wave.duration, 0.2)
        self.assertTrue(b.transcribe.isEnabled())
        self.assertEqual(voices.catalog()[0].takes[0], b.take)

    def test_transcribe_take_then_apply_save_reopen_and_remove(self):
        w, b = self.w, self.b
        before = w.project.data()
        b.import_files(voices.new_singer("青竹", "zh"), [ZH, ZH])
        b.variant.setCurrentIndex(1)
        with (
            patch("studio.window.model_files", return_value=["test"]),
            patch.object(w.worker, "submit") as submit,
        ):
            b.transcribe.click()
            job = submit.call_args.args[1]
            self.assertEqual(job["source"], str(b.take.path))
            self.assertEqual(set(job["models"]), {"asr", "pitch", "rosvot"})
            self.assertFalse(b.items.isEnabled())
            w.worker.finished.emit(result())
            self.assertFalse(Path(job["output"]).exists())
            self.assertIsNone(w.prompt_task)
            self.assertTrue(b.use.isEnabled())
            path = b.take.path
            meta = path.with_suffix(".json")
            original = meta.read_bytes()
            b.transcribe.click()
            w.worker.finished.emit(result("她"))
            self.assertNotEqual(b.take.path, path)
            self.assertEqual(meta.read_bytes(), original)
        self.assertEqual(before, w.project.data())
        b.insert()
        t = w.pair()[0]
        self.assertEqual(t.reference, str(b.take.path))
        self.assertTrue(Path(t.annotation).is_file())
        self.assertIn("青竹", w.voice_name.text())
        save = Path(self.tmp.name) / "mix.sxs"
        w.project.save(save)
        w.undo(False)
        self.assertEqual(before, w.project.data())
        w.load_project(Project.open(save), clean=True, confirm=False)
        self.assertIn("青竹", w.voice_name.text())
        other = Browser(w, True)
        self.assertEqual(other.words[0].text, "她")
        other.reject()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            b.remove_take()
        self.assertTrue(Path(t.reference).exists())

    def test_drop_appends_to_current_personal_singer(self):
        b = self.b
        b.import_files(voices.new_singer("录音棚", "zh"), [ZH])
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(ZH)), QUrl.fromLocalFile(str(EN))])
        args = (QPoint(100, 100), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        event = QDragEnterEvent(*args)
        b.dragEnterEvent(event)
        self.assertTrue(event.isAccepted())
        b.dropEvent(QDropEvent(*args))
        self.assertEqual(b.variant.count(), 3)
        self.assertEqual(b.variant.currentIndex(), 1)
        b.search.setText("录音棚")
        self.assertEqual(b.items.count(), 1)

    def test_long_audition_queues_and_stops_on_close(self):
        b = self.b
        b.listen.click()
        QTest.qWait(150)
        self.assertIsNotNone(b.preview.player.preview.get_queue())
        b.reject()
        self.assertFalse(b.preview.timer.isActive())
        self.assertIsNone(b.preview.player.stream)
        self.assertFalse(b.preview.player.reference_playing())

    def test_local_cancel_error_and_late_result(self):
        b, w = self.b, self.w
        b.import_files(voices.new_singer("Aurora", "en"), [EN])
        with patch("studio.window.model_files", return_value=["test"]), patch.object(w.worker, "submit") as submit:
            b.transcribe.click()
            self.assertEqual(submit.call_args.args[1]["language"], "en")
            w.worker.failed.emit("failed")
            self.assertIn("failed", b.hint.text())
            self.assertFalse(b.busy)
            b.transcribe.click()
            b.cancel.click()
            w.worker.finished.emit(result("keep"))
            self.assertFalse(b.take.path.with_suffix(".json").exists())
            self.assertIsNone(w.prompt_task)
            b.transcribe.click()
            w.worker.finished.emit(result("keep"))
            self.assertEqual(b.words[0].text, "keep")
            b.transcribe.click()
            b.reject()
            self.assertIsNone(w.prompt_task)
            self.assertIsNone(b.tmp)
