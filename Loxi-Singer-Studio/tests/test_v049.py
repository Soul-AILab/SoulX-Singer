import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QLineEdit, QMessageBox

from app import STYLE
from studio import presets, profiles, runtime, voices
from studio.media import Browser
from studio.workstation import Workstation


class SettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.addClassCleanup(cls.app.setStyleSheet, cls.app.styleSheet())
        cls.app.setStyleSheet(STYLE)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)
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

    def test_about_and_profile(self):
        with patch.object(QMessageBox, "about") as show:
            self.w.about_studio()
        msg = show.call_args.args[2]
        self.assertIn("零样本歌声合成工作台\nLoxinity · Soul AI Lab", msg)
        self.assertNotIn("编曲", msg)
        self.assertEqual(profiles.BY_KEY["mixed"].label, "Apple GPU · FP16 混合精度")

    def test_cantonese_import_filter_and_prompt(self):
        b = Browser(self.w, True)
        b.show()
        def create():
            dlg = self.app.activeModalWidget()
            dlg.findChild(QLineEdit).setText("粤语歌手")
            lang = dlg.findChild(QComboBox)
            lang.setCurrentIndex(lang.findData("yue"))
            dlg.accept()

        QTimer.singleShot(0, create)
        b.create_singer([presets.DEFAULT])
        self.assertEqual(voices.catalog()[0].language, "yue")
        b.lang.setCurrentIndex(b.lang.findData("yue"))
        self.assertEqual(b.items.count(), 1)
        self.assertEqual(b.singer.name, "粤语歌手")
        b.preview.select(0.1, 2.2)
        b.save_crop()
        self.assertEqual(b.singer.language, "yue")
        with patch.object(self.w, "submit_job") as submit:
            b.start_job()
            self.assertEqual(submit.call_args.kwargs["language"], "zh")
            b.transcribed(dict(notes=[[0.1, 0.5, 60, "我"]], f0=[220.0]*30))
        self.assertTrue(b.use.isEnabled())
        self.assertEqual(b.words[0].phone, "yue_ngo5")
        b.reject()

    def test_short_popups_show_last_row_without_scrolling(self):
        b = Browser(self.w, True)
        d = runtime.RuntimeDialog(self.w)
        for window in (self.w, b, d):
            window.show()
            self.app.processEvents()
            for c in window.findChildren(QComboBox):
                if not c.isVisible() or not 1 < c.count() <= min(8, c.maxVisibleItems()):
                    continue
                c.showPopup()
                self.app.processEvents()
                view = c.view()
                last = view.visualRect(c.model().index(c.count() - 1, 0))
                c.hidePopup()
                self.assertLess(last.bottom(), view.viewport().height(), c.currentText())
                self.assertEqual(view.verticalScrollBar().maximum(), 0, c.currentText())
        d.reject()
        b.reject()
