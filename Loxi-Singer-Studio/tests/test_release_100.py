import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QPlainTextEdit, QWidget

from engine.soulxsinger.models.vocal_segments import inference_windows
from studio import __version__, diagnostics


class VocalWindows(unittest.TestCase):
    def test_do_not_merge_a_short_phrase_past_whisper_limit(self):
        f0 = np.ones(60 * 50)
        f0[490:510] = 0
        windows, outputs = inference_windows(f0, 50, 60)
        self.assertEqual(outputs, [(0, 10.1), (10.1, 40.1), (40.1, 60)])
        self.assertEqual(windows, outputs)

    def test_no_pitch_fallback_is_also_bounded(self):
        for curve in [np.zeros((1, 6311)), np.zeros(0)]:
            windows, outputs = inference_windows(curve, 50, 126.217)
            self.assertEqual(outputs, [(0, 30), (30, 60), (60, 90), (90, 120), (120, 126.217)])
            self.assertEqual(windows, outputs)

    def test_sparse_voicing_and_short_tail_are_not_silence(self):
        rng = np.random.default_rng(45)
        for frames in (1501, 1505, 1509, 3001, 6059):
            for sparse in (True, False):
                f0 = np.ones(frames)
                if sparse:
                    f0[rng.random(frames) < 0.99] = 0
                    f0[-1] = 1
                windows, outputs = inference_windows(f0, 50, frames / 50)
                covered = np.zeros(frames, dtype=int)
                for (a, b), (left, right) in zip(windows, outputs, strict=True):
                    self.assertLessEqual(a, left)
                    self.assertEqual(b, right)
                    self.assertLessEqual(round((b - a) * 50), 1500)
                    covered[round(left * 50):round(right * 50)] += 1
                self.assertTrue(np.all(covered[f0 > 0] == 1))
                self.assertEqual(covered.max(), 1)

    def test_context_does_not_duplicate_output(self):
        f0 = np.ones(36 * 50)
        f0[795:805] = 0
        f0[1195:1205] = 0
        windows, outputs = inference_windows(f0, 50, 36)
        self.assertEqual(windows, [(0, 16), (16, 36)])
        self.assertEqual(outputs, windows)
        f0[295:305] = 0
        windows, outputs = inference_windows(f0, 50, 36)
        self.assertEqual(windows, [(0, 16), (6, 36)])
        self.assertEqual(outputs, [(0, 16), (16, 36)])


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_rotation_and_exclusions(self):
        for name in ('engine.log', 'runtime-install.log', 'settings.json'):
            (self.root / name).write_text("confidential")
        with patch.object(diagnostics, "_LIMIT", 1):
            for event in ("app.start", "install.start", "inference.error"):
                diagnostics.record(event, task="svs", location="worker:10", error="RuntimeError",
                                   secret="confidential", source="https://user:secret@example.org/")
        text = diagnostics.report({"backend": "cuda", "rocm": True})
        self.assertIn("rocm", text)
        self.assertIn("inference.error", text)
        self.assertIn("install.start", text)
        self.assertIn("location=worker:10", text)
        for item in ["app.start", "confidential", "secret", str(self.root)]:
            self.assertNotIn(item, text)

    def test_save_exports_only_preview(self):
        app = QApplication.instance() or QApplication([])
        window = QWidget()
        window.hardware = {"backend": "cpu"}
        diagnostics.record("inference.start", task="svs", steps=4)
        output = self.root / "report.txt"
        preview = []
        def save():
            dialog = app.activeModalWidget()
            QTimer.singleShot(3000, dialog.reject)
            preview.append(dialog.findChild(QPlainTextEdit).toPlainText())
            box = dialog.findChild(QDialogButtonBox)
            next(btn for btn in box.buttons() if box.buttonRole(btn) == QDialogButtonBox.ButtonRole.AcceptRole).click()
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            QTimer.singleShot(20, save)
            diagnostics.show_report(window)
        self.assertIn(__version__, preview[0])
        self.assertIn("steps=4", preview[0])
        self.assertEqual(output.read_text(encoding="utf8"), preview[0])
        window.close()

    def test_versions(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(__version__, "1.0.1")
        for name in ("README.md", "docs/build.md", "scripts/windows.nsi",
                     "scripts/build_native.py", "scripts/build_portable.py"):
            contents = (root/name).read_text(encoding="utf8")
            self.assertIn(__version__, contents)
            self.assertNotIn("0.6.0", contents)
