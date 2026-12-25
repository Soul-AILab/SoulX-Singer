import json
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton
from studio.design_window import DesignWindow
from studio.score import PPQ
from scripts.design_draw import OUT, derive


class DesignReviewTests(unittest.TestCase):
    def test_draw(self):
        draw = json.loads(OUT.read_text())
        seeds = [r["seed"] for r in draw["candidates"]]
        self.assertEqual(len(set(seeds)), 12)
        self.assertTrue(all(len(bytes.fromhex(s)) == 32 for s in seeds))
        self.assertEqual(json.loads(json.dumps(derive(seeds))), draw)
        self.assertEqual(draw["combinations"], 495)
        for key in ("language", "layout", "component", "palette"):
            self.assertEqual(
                len(
                    {
                        draw["candidates"][i - 1]["choices"][key]
                        for i in draw["selected"]
                    }
                ),
                4,
            )

    def test_native_controls_in_each_layout(self):
        app = QApplication.instance() or QApplication([])
        for letter in "ABCD":
            with (
                self.subTest(letter=letter),
                tempfile.TemporaryDirectory() as d,
                patch.dict(os.environ, SOULX_STUDIO_HOME=d),
            ):
                with patch.object(DesignWindow, "transcription") as transcribe:
                    w = DesignWindow(letter)
                    w.show()
                    QTest.qWait(30)
                    w.review_position()
                    self.assertEqual(w.roll.selection, {4})
                    self.assertEqual(w.roll.cursor_tick, w.score.notes[4].tick)
                    w.lyric.setText("风")
                    QTest.mouseClick(w.apply_btn, Qt.LeftButton)
                    self.assertEqual(w.score.notes[4].lyric, "风")
                    w.draw.setChecked(True)
                    self.assertTrue(w.roll.pen)
                    w.snap.setCurrentIndex(0)
                    self.assertEqual(w.roll.snap, PPQ)
                    w.bpm.setValue(98)
                    self.assertEqual(w.score.bpm, 98)
                    w.undo(False)
                    self.assertEqual(w.score.bpm, 108)
                    controls = [
                        b
                        for b in w.centralWidget().findChildren(QToolButton)
                        if "音频工具" in b.text()
                    ]
                    if controls and controls[0].menu():
                        controls[0].menu().actions()[0].trigger()
                    else:
                        if controls:
                            controls[0].click()
                        next(
                            b
                            for b in w.centralWidget().findChildren(QPushButton)
                            if b.text() == "人声转乐谱"
                        ).click()
                    transcribe.assert_called_once()
                    self.assertEqual(w.roll.score, w.score)
                    self.assertEqual(
                        [a.text() for a in w.menuBar().actions()],
                        ["工程", "导出", "编辑", "播放", "设置"],
                    )
                    w.play()
                    for _ in range(300):
                        QTest.qWait(10)
                        __import__("time").sleep(0.005)
                        if w.playing:
                            break
                    self.assertTrue(w.playing, w.statusBar().currentMessage())
                    w.stop()
                    w.saved = w.score.data()
                    w.close()
                    w.deleteLater()
                    app.processEvents()
