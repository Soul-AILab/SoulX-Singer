import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from studio.score import PPQ, Score
from studio.window import Window


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("SOULX_STUDIO_HOME")
        os.environ["SOULX_STUDIO_HOME"] = self.temp.name
        self.w = Window()
        self.w.show()
        QTest.qWait(25)
        self.w.roll.center_pitch()

    def tearDown(self):
        self.w.saved = self.w.score.data()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()
        if self.old:
            os.environ["SOULX_STUDIO_HOME"] = self.old
        else:
            os.environ.pop("SOULX_STUDIO_HOME", None)
        self.temp.cleanup()

    def test_edit_resize_move_lyrics_undo(self):
        w = self.w
        roll = w.roll
        n = w.score.notes[0]
        point = roll.rect(n).center().toPoint()
        QTest.mouseClick(roll.viewport(), Qt.LeftButton, pos=point)
        self.assertEqual(roll.selection, {0})
        w.lyric.setText("雨")
        QTest.keyClick(w.lyric, Qt.Key_Return)
        self.assertEqual(w.score.notes[0].lyric, "雨")
        QTest.mousePress(roll.viewport(), Qt.LeftButton, pos=point)
        QTest.mouseMove(roll.viewport(), point - QPoint(0, roll.row), delay=10)
        QTest.mouseRelease(
            roll.viewport(), Qt.LeftButton, pos=point - QPoint(0, roll.row)
        )
        self.assertEqual(w.score.notes[0].pitch, n.pitch + 1)
        right = roll.rect(w.score.notes[0]).topRight().toPoint() + QPoint(-3, 8)
        QTest.mousePress(roll.viewport(), Qt.LeftButton, pos=right)
        QTest.mouseMove(roll.viewport(), right - QPoint(round(roll.zoom / 4), 0))
        QTest.mouseRelease(
            roll.viewport(), Qt.LeftButton, pos=right - QPoint(round(roll.zoom / 4), 0)
        )
        self.assertEqual(w.score.notes[0].length, n.length - roll.snap)
        w.undo(False)
        self.assertEqual(w.score.notes[0].length, n.length)
        w.undo(True)
        self.assertEqual(w.score.notes[0].length, n.length - roll.snap)

    def test_draw_seek_and_transport(self):
        w = self.w
        w.load_score(Score())
        r = w.roll
        p = QPoint(round(r.x(PPQ)), round(r.y(65) + 10))
        QTest.mouseDClick(r.viewport(), Qt.LeftButton, pos=p)
        self.assertEqual((w.score.notes[0].tick, w.score.notes[0].pitch), (PPQ, 65))
        QTest.mouseClick(r.viewport(), Qt.LeftButton, pos=QPoint(round(r.x(PPQ)), 10))
        self.assertEqual(r.cursor_tick, PPQ)
        w.play()
        for _ in range(50):
            QTest.qWait(10)
            if w.playing:
                break
        self.assertTrue(w.playing, w.statusBar().currentMessage())
        w.advance()
        self.assertGreaterEqual(r.cursor_tick, PPQ)
        w.stop()
        self.assertFalse(w.playing)

    def test_old_render_never_overwrites_edit(self):
        w = self.w
        w.job = ("svs", w.rev, {"output": self.temp.name})
        w.change(bpm=144)
        w.result({"audio": "stale.wav", "seconds": 1})
        self.assertEqual(w.render_rev, -1)
        self.assertEqual(w.render, "")

    def stub_worker(self):
        w = self.w
        for target, value in (
            ("studio.window.model_files", []),
            ("studio.window.inference_python", "python"),
        ):
            patched = patch(target, return_value=value)
            patched.start()
            self.addCleanup(patched.stop)

        def submit(_, job):
            self.assertFalse(w.worker.busy)
            w.worker.busy = True
            Path(job["output"]).mkdir(parents=True)

        patched = patch.object(w.worker, "submit", side_effect=submit)
        self.addCleanup(patched.stop)
        return patched.start()

    def finish_vocal(self):
        w = self.w
        path = Path(w.job[2]["output"]) / "vocal.wav"
        sf.write(path, np.linspace(-0.2, 0.2, 48000), 24000)
        w.worker.busy = False
        w.result(dict(audio=str(path), seconds=1))

    def test_live_play_waits_for_latest_render(self):
        w = self.w
        submit = self.stub_worker()
        w.live.click()
        w.load_score(Score(notes=w.score.notes[:3]))
        self.assertTrue(w.live.isChecked())
        self.assertEqual(w.listen.currentIndex(), 1)
        w.play()
        self.assertTrue(w.waiting_for_vocal)
        w.change(bpm=132)
        w.seek(120)
        w.live_render()
        self.assertEqual(submit.call_count, 1)
        self.finish_vocal()
        self.assertEqual(w.render_rev, -1)
        self.assertTrue(w.waiting_for_vocal)
        w.live_render()
        self.finish_vocal()
        for _ in range(100):
            if w.playing:
                break
            QTest.qWait(10)
        self.assertTrue(w.playing)
        self.assertEqual(w.rev, w.render_rev)
        self.assertEqual(submit.call_count, 2)
        self.assertAlmostEqual(float(w.signal_cache[0, 0]), -0.2, places=3)

    def test_live_respects_monitor_cancel_and_error(self):
        w = self.w
        submit = self.stub_worker()
        w.live.click()
        QTest.qWait(1100)
        self.assertEqual(submit.call_count, 1)
        w.play()
        w.play()
        self.assertFalse(w.waiting_for_vocal)
        w.listen.setCurrentIndex(0)
        self.finish_vocal()
        self.assertFalse(w.playing)
        self.assertEqual(w.listen.currentIndex(), 0)
        w.listen.setCurrentIndex(1)
        w.change(bpm=140)
        w.play()
        w.worker.busy = False
        w.failed("模型缺失")
        self.assertFalse(w.waiting_for_vocal)
        self.assertFalse(w.auto_timer.isActive())
        self.assertIn("模型缺失", w.render_btn.toolTip())
        w.play()
        self.assertTrue(w.waiting_for_vocal)
        w.cancel()
        self.assertFalse(w.waiting_for_vocal)
        self.assertFalse(w.live_due)

    def test_live_generates_missing_reference_annotation(self):
        w = self.w
        self.stub_worker()
        w.change(reference="自定义.wav", annotation="")
        w.live.click()
        w.play()
        self.assertEqual(w.job[0], "transcribe")
        w.worker.busy = False
        w.result(dict(notes=[(0.0, 0.5, 64, "啊")], seconds=1))
        self.assertEqual(w.job[0], "svs")
        self.assertTrue(Path(w.job[2]["annotation"]).is_file())
        self.assertTrue(w.waiting_for_vocal)
        self.assertIn("✓", w.ann_btn.text())

    def test_switch_singer_during_live_playback(self):
        w = self.w
        submit = self.stub_worker()
        w.live.click()
        w.play()
        self.finish_vocal()
        for _ in range(100):
            if w.playing:
                break
            QTest.qWait(10)
        self.assertTrue(w.playing)
        w.change(reference="歌手二.wav", annotation="歌手二.json")
        self.assertTrue(w.live.isChecked())
        self.assertEqual(w.listen.currentIndex(), 1)
        self.assertTrue(w.waiting_for_vocal)
        w.live_render()
        self.assertEqual(submit.call_args.args[1]["reference"], "歌手二.wav")
        self.assertFalse(w.playing)
        self.finish_vocal()
        self.assertTrue(w.preparing or w.playing)

    def test_double_click_short_gap_in_both_modes(self):
        from studio.score import Note

        w = self.w
        w.load_score(Score(notes=[Note(0, 200, 65), Note(230, 200, 65)]))
        r = w.roll
        pos = QPoint(round(r.x(220)), round(r.y(64) + r.row / 2))
        QTest.mouseDClick(r.viewport(), Qt.LeftButton, pos=pos)
        self.assertEqual((w.score.notes[-1].tick, w.score.notes[-1].end), (200, 230))
        w.draw.click()
        pos = QPoint(round(r.x(510)), pos.y())
        QTest.mouseClick(r.viewport(), Qt.LeftButton, pos=pos)
        QTest.mouseDClick(r.viewport(), Qt.LeftButton, pos=pos)
        self.assertEqual(len(w.score.notes), 4)
        self.assertFalse(w.lyric.hasFocus())

    def test_recovery_and_rejected_overlap(self):
        w = self.w
        w.change(title="草稿")
        before = w.score
        w.change(notes=w.score.notes + [w.score.notes[0]])
        self.assertIs(w.score, before)
        QTest.qWait(500)
        self.assertTrue((Path(self.temp.name) / "recovery.json").exists())

    def test_job_cancel_and_restart(self):
        import sys
        from studio.jobs import Worker
        from unittest.mock import patch

        engine = Path(self.temp.name)
        (engine / "worker.py").write_text(
            'import sys,json\nfor line in sys.stdin: print(json.dumps({"result":{"audio":"ok"},"seconds":1}),flush=True)\n'
        )
        w = Worker()
        received = []
        w.finished.connect(received.append)
        with patch("studio.jobs.ENGINE", engine):
            w.submit(sys.executable, {})
            w.stop()
            w.submit(sys.executable, {})
            for _ in range(200):
                QTest.qWait(10)
                if received:
                    break
            self.assertEqual(received, [{"audio": "ok", "seconds": 1}])
            w.stop()
