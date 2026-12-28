import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import QPoint, Qt, QThreadPool
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from studio import fx, project_store
from studio.arranger import waveform
from studio.pitch import draw_pitch, PITCH_STEP
from studio.project import Clip, Track, Project, render_key
from studio.score import Note, Score
from studio.workstation import Workstation


class Studio102(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.path = self.root / "demo.sxstudio"
        self.src = self.root / "audio.wav"
        sf.write(self.src, np.full(24000, 0.1), 24000)

    def window(self):
        self.app = QApplication.instance() or QApplication([])
        w = Workstation()
        def close():
            w.saved = w.project.data()
            w.close()
            QThreadPool.globalInstance().waitForDone()
            self.app.processEvents()
        self.addCleanup(close)
        return w

    def test_reopen_after_save_never_applies_stale_document(self):
        w = self.window()
        Project("demo", 120, 4, [Track("audio", "take")]).save(self.path)
        self.assertTrue(w.open_project_file(self.path))
        w.change(title="edited")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Save) as prompt:
            self.assertTrue(w.open_project_file(self.path))
            prompt.assert_called_once()
        self.assertEqual(Project.open(self.path).title, "edited")
        self.assertEqual(w.project.title, "edited")
        self.assertEqual(w.saved, w.project.data())

    def test_reopen_discard_cancel_and_same_file_delivery(self):
        w = self.window()
        Project("demo", 120, 4, [Track("audio", "take")]).save(self.path)
        self.assertTrue(w.open_project_file(self.path))
        w.change(title="edited")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel) as prompt:
            self.assertTrue(w.open_project_file(self.path, reuse=True))
            prompt.assert_not_called()
            self.assertFalse(w.open_project_file(self.path))
            self.assertEqual(w.project.title, "edited")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Discard):
            self.assertTrue(w.open_project_file(self.path))
        self.assertEqual(w.project.title, "demo")

    def test_appended_extension_does_not_clobber_an_existing_project(self):
        w = self.window()
        Project("demo", 120, 4, [Track("audio", "keep")]).save(self.path)
        original = self.path.read_bytes()
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName",
                   return_value=(str(self.path.with_suffix("")), "")), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
            self.assertFalse(w.save(True))
        self.assertEqual(self.path.read_bytes(), original)

    def test_pack_and_relocate(self):
        w = self.window()
        p = Project("demo", 120, 4, [Track("audio", "take", [Clip.wave("take", self.src)])])
        w.load_project(p, str(self.path), confirm=False)
        w.change(title="edited")
        self.assertTrue(w.save())
        self.src.unlink()
        w.undo(False)
        self.assertTrue(Path(w.project.tracks[0].clips[0].path).is_file())
        w.undo(True)
        self.assertTrue(w.save())
        other = self.root / "second.sxstudio"
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(other), "")):
            self.assertTrue(w.save(True))
        self.assertEqual(Path(Project.open(other).tracks[0].clips[0].path).parent, other.with_suffix(".media"))

    def test_cancel_corrupt_missing(self):
        p = Project("demo", 120, 4, [Track("audio", "take", [Clip.wave("take", self.src)])])
        cache = {}
        p.save(self.path, cache=cache)
        before = self.path.read_bytes()
        p.title = "edit"
        path = Path(p.tracks[0].clips[0].path)
        cancel = Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            p.save(self.path, cancel=cancel)
        path.write_bytes(b"broken")
        with self.assertRaises(OSError):
            p.save(self.path, cache=cache)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            p.save(self.path, cache=cache)
        self.assertEqual(before, self.path.read_bytes())

    def test_draft_retention(self):
        project_store.write_draft(self.root, {"title": "previous"}, "prev")
        w = self.window()
        w.close()
        path = self.root / "recovery.json"
        self.assertEqual(json.loads(path.read_bytes())["title"], "previous")
        for i in range(15):
            project_store.write_draft(self.root, {"title": str(i)}, str(i))
        self.assertEqual(len(project_store.drafts(self.root)), 10)

    def test_replace_wave(self):
        self.assertAlmostEqual(max(waveform(self.src)), .1, places=4)
        new = self.root / "new.wav"
        sf.write(new, np.full(24000, .5), 24000)
        os.replace(new, self.src)
        self.assertAlmostEqual(max(waveform(self.src)), .5, places=4)

    def test_take_and_edits(self):
        w = self.window()
        frames = [220.] * 25 + [330.] * 25
        c = Clip("v", notes=[Note(0, 480, 57), Note(480, 480, 64)],
                 source_bpm=120, source_f0=frames)
        t = Track("midi", "take", [c])
        w.load_project(Project("demo", 120, 4, [t]), str(self.path), confirm=False)
        w.render_f0[render_key(w.score.midi_only())] = [440.] * 50
        w.refresh()
        self.assertEqual(w.roll.ai_f0[0], 440)
        w.roll.set_tool("pitch")
        self.assertEqual(w.roll.ai_f0[0], 440)
        w.roll.pitchEdited.emit([[4, 69.]])
        self.assertFalse(w.use_original.isChecked())
        self.assertEqual(w.roll.ai_f0[0], 440)
        w.use_original.click()
        self.assertEqual(w.roll.ai_f0, frames)
        w.roll.pitchEdited.emit([[4, 62.]])
        box = w.pitch_mode
        self.assertGreater(box.sizeHint().width(), box.fontMetrics().horizontalAdvance(box.currentText()) + 20)
        self.assertEqual(w.score.control, "melody")
        w.move_notes([Note(0, 480, 69), c.notes[1]], [], ([0], 0, 12))
        self.assertTrue(w.save())
        data = json.loads(self.path.read_bytes())
        self.assertNotIn("original_take", data["tracks"][0]["clips"][0])
        self.assertEqual(data["original_takes"][c.id], frames)
        w.load_project(Project.open(self.path), str(self.path), confirm=False)
        self.assertEqual(w.pair()[1].original_take, frames)
        w.restore_original_pitch()
        self.assertEqual(w.score.original_f0(), frames)
        w.undo(False)
        self.assertAlmostEqual(w.score.original_f0()[5], 440.)
        w.split_clip(t.id, c.id, 480)
        self.assertEqual([x.original_take for x in w.project.tracks[0].clips], [frames[:25], frames[25:]])

    def test_modelscope_and_auto(self):
        from io import BytesIO
        from studio import models, svc_update
        files = [f for group in models.CATALOG.values() for f in group["files"]]
        self.assertEqual(len(files), 18)
        for info in files:
            auto = models.model_urls(info, "auto")
            self.assertEqual(len(auto), 3)
            for mode, u in zip(("modelscope", "mirror", "huggingface"), auto):
                self.assertEqual(models.model_urls(info, mode), [u])
            self.assertRegex(auto[0], r"^https://www\.modelscope\.cn/models/[^/]+/[^/]+/resolve/[a-f0-9]{40}/")
        transfer = models.Transfer({}, None)
        self.assertEqual([transfer.choose(auto, i) for i in range(3)], auto)
        transfer.endpoints = dict(zip(auto, ("cn", "hf", "hf")))
        transfer.rates = dict(zip(auto, (99, 98, 100)))
        self.assertEqual([transfer.choose(auto, i) for i in range(2)], [auto[2], auto[0]])
        transfer.rates[auto[0]] = 200
        self.assertEqual(transfer.choose(auto, 1), auto[0])
        entry = dict(Path="model-svc-mf.pt", Revision="a"*40, Sha256="b"*64, Size=123)
        def metadata(url, timeout):
            return BytesIO(json.dumps({"Data":{"Files":[entry]}}).encode())
        result = svc_update.latest_ms(metadata)
        self.assertEqual(models.model_urls(result, "modelscope"), [result["url"]])
        (self.root / "active.json").write_text(json.dumps(dict(result, url="https://example.org/")))
        active = svc_update.active(self.root, models.CATALOG["svc"]["files"][0])
        self.assertEqual(active, result)
        entry["Revision"] = "../bad"
        with self.assertRaises(ValueError):
            svc_update.latest_ms(metadata)

    def test_original_switch(self):
        w = self.window()
        self.assertFalse(w.use_original.isEnabled())
        c = Clip("take", notes=[Note(0, 960, 57)], source_bpm=120, source_f0=[220.]*50,
                 pitch_curve=[[4, 59.0]])
        t = Track("midi", "take", [c, Clip("empty", start=1920, notes=[Note(0, 480, 60)])])
        w.load_project(Project("demo", 120, 4, [t]), str(self.path), confirm=False)
        w.pick(t.id, c.id)
        self.assertTrue(w.use_original.isEnabled())
        self.assertFalse(w.use_original.isChecked())
        w.use_original.click()
        self.assertEqual(w.score.control, "melody")
        self.assertEqual(w.score.original_f0(), c.source_f0)
        w.use_original.click()
        self.assertEqual(w.score.control, "score")
        self.assertTrue(w.save())
        w.load_project(Project.open(self.path), str(self.path), confirm=False)
        w.pick(t.id, c.id)
        w.change(pitch_mode="melody")
        self.assertFalse(w.score.original_f0())
        w.use_original.click()
        self.assertEqual(w.score.original_f0(), c.source_f0)
        self.assertEqual(w.score.pitch_curve, c.pitch_curve)
        w.pick(t.id, t.clips[1].id)
        self.assertFalse(w.use_original.isEnabled())
        self.assertFalse(w.use_original.isChecked())

    def test_snap_hints_and_note_menu(self):
        w = self.window()
        key = "Option" if sys.platform == "darwin" else "Alt"
        self.assertIn(w.snap.toolTip(), (
            f"移动或缩放音符时，按住 {key} 可临时取消吸附。",
            f"Hold {key} while moving or resizing notes to temporarily disable snapping.",
        ))
        for mode in ("note", "select"):
            w.tool_buttons[mode].click()
            for hint in (w.tool_buttons[mode].toolTip(), w.statusBar().currentMessage()):
                self.assertTrue(hint)
                self.assertNotRegex(hint, r"Alt|Option|吸附|snapping|\{\}")
        from PySide6.QtWidgets import QMenu
        with patch("studio.roll.QMenu", return_value=QMenu(w)) as menu:
            with patch.object(menu.return_value, "exec"):
                w.roll._open_context_menu(QPoint(), 1, QPoint())
            labels = [a.text() for a in menu.return_value.actions()]
        self.assertTrue(any("切分" in label or "Split" in label for label in labels))
        self.assertFalse(any("字头" in label or "syllable onset" in label for label in labels))

    def test_temporary_snap_override_move_and_resize(self):
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QMouseEvent
        w = self.window()
        w.show()
        note = Note(480, 480, 60)
        track = Track("midi", "lead", [Clip("take", notes=[note])])
        w.load_project(Project("demo", 120, 4, [track]), str(self.path), confirm=False)
        w.snap.setCurrentIndex(2)
        self.app.processEvents()
        roll = w.roll
        roll.center_pitch()
        view = roll.viewport()
        box = roll.rect(note).toRect()
        self.assertEqual(roll.snap, 120)
        dx = round(roll.zoom * 0.18)
        free_ticks = round(dx * 480 / roll.zoom)
        self.assertTrue(60 < free_ticks < 120)
        for x, start, length in [(box.center().x(), 1, 0), (box.left()+2, 1, -1),
                                 (box.right()-2, 0, 1)]:
            for mod, ticks in [(Qt.NoModifier, 120), (Qt.AltModifier, free_ticks), (Qt.NoModifier, 120)]:
                pos = QPoint(x, box.center().y())
                end = pos + QPoint(dx, 0)
                QTest.mousePress(view, Qt.LeftButton, mod, pos)
                self.app.sendEvent(view, QMouseEvent(
                    QEvent.MouseMove, end, view.mapToGlobal(end), Qt.NoButton, Qt.LeftButton, mod))
                QTest.mouseRelease(view, Qt.LeftButton, mod, end)
                moved = w.score.notes[0]
                self.assertEqual((moved.tick, moved.length), (480 + start*ticks, 480 + length*ticks))
                self.assertEqual((roll.snap, w.snap.currentText()), (120, "1/16"))
                w.undo(False)
                self.assertEqual(w.score.notes, [note])

    def test_relative_edits(self):
        w = self.window()
        c = Clip("take", notes=[Note(0,480,57), Note(480,480,60)], source_bpm=120,
                 source_f0=[220.]*10 + [0.]*5 + [220.]*10 + [261.]*25)
        t = Track("midi", "take", [c])
        w.load_project(Project("demo",120,4,[t]), str(self.path), confirm=False)
        w.use_original.click()
        w.show()
        self.app.processEvents()
        roll = w.roll
        roll._row_zoom = roll.row = 24
        roll.center_pitch()
        QTest.keyClick(roll, Qt.Key_T)
        self.assertTrue(w.tool_buttons["tune"].isChecked())
        pos = roll.rect(c.notes[0]).center().toPoint()
        view = roll.viewport()
        edited = QSignalSpy(roll.pitchEdited)
        QTest.mousePress(view, Qt.LeftButton, pos=pos)
        QTest.mouseMove(view, pos - QPoint(0, 12))
        self.assertAlmostEqual(dict(roll.preview_curves()[0])[6], 57.5)
        self.assertFalse(w.score.pitch_curve)
        QTest.keyClick(roll, Qt.Key_Escape)
        QTest.mouseRelease(view, Qt.LeftButton, pos=pos - QPoint(0, 12))
        self.assertEqual(edited.count(), 0)
        QTest.mousePress(view, Qt.LeftButton, pos=pos)
        QTest.mouseMove(view, pos - QPoint(0, 6))
        QTest.mouseRelease(view, Qt.LeftButton, pos=pos - QPoint(0, 12))
        self.assertEqual(edited.count(), 1)
        self.assertEqual(w.score.notes, c.notes)
        edits = dict(w.score.pitch_curve)
        self.assertAlmostEqual(edits[6], 57.5)
        self.assertNotIn(12, edits)
        self.assertLess(max(edits), 24)
        self.assertEqual(w.score.original_f0(), c.source_f0)
        w.undo(False)
        self.assertFalse(w.score.pitch_curve)

    def test_brush(self):
        stroke = [(0, 72.), (900, 72.)]
        frames = [440.] * 20 + [0.] * 10 + [440.] * 20
        score = Score(bpm=120)
        drawn = dict(draw_pitch(score, [], stroke, frames))
        self.assertTrue(drawn)
        self.assertEqual(set(drawn.values()), {72.})
        self.assertNotIn(round(480 / PITCH_STEP), drawn)
        self.assertEqual(dict(draw_pitch(score, [], stroke, []))[round(480 / PITCH_STEP)], 72)
        self.assertEqual(draw_pitch(score, [[0, 73]], [(120, 70.25)], frames),
                         [[0, 73], [6, 70.25]])

    def test_slow_pitch_edits_preserve_unvoiced_frames(self):
        from studio.pitch import composite_midi_curve, offset_pitch
        frames = [220. if i % 20 < 14 else 0. for i in range(500)]
        for bpm in (60, 78, 90, 110, 120, 135, 160, 180, 240):
            ticks = np.arange(len(frames)) / 50 * bpm * 8
            score = Score(bpm=bpm, notes=[Note(0, bpm * 80, 57)])
            for curve in (offset_pitch(score, [0], 30, frames),
                          draw_pitch(score, [], [(0, 57.3), (ticks[-1], 57.3)], frames)):
                score.pitch_curve = curve
                actual = composite_midi_curve(score, ticks, frames)
                np.testing.assert_array_equal(actual > 0, np.asarray(frames) > 0)
                self.assertAlmostEqual(np.median(actual[actual > 0]), 57.3)

    def test_off_grid_phrase_preserves_breaths_and_pitch_motion(self):
        from studio.pitch import offset_pitch, phrase_f0_string
        score = Score(bpm=120, notes=[Note(125, 2208, 62)], pitch_mode="melody")
        frames = [290. + 8 * np.sin(i * .65) for i in range(150)]
        frames[59] = 0.
        def contour():
            return np.fromstring(phrase_f0_string(score, score.notes, frames), sep=" ")
        before = contour()
        score.pitch_curve = offset_pitch(score, [0], 25, frames)
        after = contour()
        np.testing.assert_array_equal(before > 0, after > 0)
        voiced = before > 0
        shift = 1200 * np.log2(after[voiced] / before[voiced])
        self.assertAlmostEqual(np.median(shift), 25, delta=1)
        self.assertLess(np.percentile(np.abs(shift - 25), 95), 8)

    def test_group_tune_and_erase_are_single_gestures(self):
        w = self.window()
        w.show()
        c = Clip("take", notes=[Note(0,480,57), Note(480,480,57)], source_bpm=120,
                 source_f0=[220.] * 50)
        t = Track("midi", "take", [c])
        w.load_project(Project("demo",120,4,[t]), str(self.path), confirm=False)
        w.use_original.click()
        self.app.processEvents()
        roll = w.roll
        roll.center_pitch()
        view = roll.viewport()
        pos = roll.rect(c.notes[0]).center().toPoint()
        roll.selection = {0, 1}
        w.tool_buttons["tune"].click()
        QTest.mousePress(view, Qt.LeftButton, Qt.AltModifier, pos)
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QMouseEvent
        end = pos + QPoint(0, 15)
        move = QMouseEvent(QEvent.MouseMove, end, view.mapToGlobal(end), Qt.NoButton, Qt.LeftButton, Qt.AltModifier)
        self.app.sendEvent(view, move)
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, end)
        curve = w.score.pitch_curve
        self.assertEqual(dict(curve)[6], 56.85)
        self.assertEqual(dict(curve)[24], 56.85)
        self.assertEqual(dict(curve)[36], 56.85)
        roll.set_tool("erase")
        edited = QSignalSpy(roll.pitchEdited)
        QTest.mousePress(view, Qt.LeftButton, pos=pos)
        QTest.mouseMove(view, pos + QPoint(15, 0))
        QTest.mouseMove(view, pos + QPoint(25, 0))
        self.assertEqual(edited.count(), 0)
        QTest.mouseRelease(view, Qt.LeftButton, pos=pos + QPoint(25, 0))
        self.assertEqual(edited.count(), 1)
        self.assertNotIn(12, dict(w.score.pitch_curve))
        w.undo(False)
        self.assertEqual(curve, w.score.pitch_curve)

    def test_duplicate_and_internal_shells(self):
        self.assertTrue(fx.internal_shell(Path("Waves/Data/V13/Win/Shells/WaveShell-VST3.vst3")))
        self.assertFalse(fx.internal_shell(Path("Audio.bundle/VST3/Other.vst3")))
        row = dict(path="WaveShell.vst3", name="EQ", binary="same")
        rows = {"old": row, "duplicate": row, "b": dict(row, name="Gate"),
                "blocked": dict(row, name="Delay", quarantined=True)}
        self.assertEqual(list(dict(fx.visible_plugins(rows))), ["old", "b"])
        self.assertEqual(len(rows), 4)


class Latency(unittest.TestCase):
    def test_alignment(self):
        with patch.dict(sys.modules, pedalboard=Mock()):
            from engine.fx_host import AlignedRack

        class Delay:
            def __init__(self, latency):
                self.pending = np.empty((2, 0), np.float32)
                self.delay = latency

            def __call__(self, x, *args, **kwargs):
                buf = np.concatenate([self.pending, x], axis=1)
                n = max(0, buf.shape[1] - self.delay)
                self.pending = buf[:, n:]
                return buf[:, :n]

        def encode(x):
            return base64.b64encode(x.T.copy().tobytes()).decode()

        source = np.zeros((2, 32768), np.float32)
        source[:, [0, 8192, 16383]] = .8
        backing = np.zeros_like(source)
        backing[:, 8192] = .1
        for rate, n in [(44100, 1024), (48000, 512)]:
            for pre, post in [(0, 0), (747, 0), (0, 747), (1536, 747)]:
                for prime in [False, True]:
                    rack = AlignedRack([Delay(pre), Delay(post)], rate)
                    result = []
                    for i in range(0, source.shape[1], n):
                        msg = dict(active=[0])
                        if not i and prime:
                            msg.update(prime=encode(np.full((2, 2000), .2, np.float32)))
                        if post:
                            msg.update(post=[1], mix=encode(backing[:, i:i+n]), gain=[.5, .5])
                        wet = rack.process(source[:, i:i+n], msg)
                        if wet is not None:
                            result.append(wet)
                    out = np.concatenate(result, axis=1)
                    ref = source * .5 + backing if post else source
                    self.assertGreater(out.shape[1], 16383)
                    np.testing.assert_array_equal(out, ref[:, :out.shape[1]])
