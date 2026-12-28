import os
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QPoint, QThreadPool, QTimer, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from studio.model_storage import LocationRow
from studio.models import home, managed_python, incomplete_runtime, model_root
from studio.welcome import Welcome
from studio.workstation import Workstation


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.w = Workstation()
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.w.saved = self.w.project.data()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def wait(self, panel):
        end = time.monotonic() + 5
        while panel.tasks and time.monotonic() < end:
            QTest.qWait(10)
        self.assertFalse(panel.tasks)

    def test_setup_can_continue_in_the_editor(self):
        commands = [[sys.executable, "-c", "print('stage')"]] * 4
        with patch("studio.library.install_commands", return_value=commands):
            welcome = Welcome(self.w)
            welcome.show()
            welcome.install.click()
            panel = self.w.model_library()
            self.assertTrue(welcome.bar.isVisible())
            welcome.enter.click()
            self.assertFalse(welcome.isVisible())
            self.assertIn("1", self.w.library_btn.text())
            self.w.library()
            self.assertFalse(panel.isModal())
            panel.close()
            self.wait(panel)
            self.assertEqual(panel.bars["runtime"].value(), 4)
            self.assertEqual(self.w.settings["python"], str(managed_python()))
            self.assertEqual(self.w.library_btn.text(), "模型库")
            self.assertFalse(incomplete_runtime(managed_python()))

    def test_cancel_model_folder_keeps_its_own_window(self):
        self.w.settings["model_direct"] = True
        self.w.library()
        library = self.w.model_library()
        self.assertNotIn("model_direct", self.w.settings)
        self.assertFalse(hasattr(library, "direct"))
        for parent in (library, Welcome(self.w)):
            parent.show()
            self.app.processEvents()
            row = parent.findChild(LocationRow)
            before = row.path.text()
            dismissed = QSignalSpy(parent.rejected)
            pickers = []
            def cancel():
                dialog = self.app.activeModalWidget()
                if isinstance(dialog, QFileDialog):
                    pickers.append(dialog.parentWidget())
                    dialog.reject()
            with patch("studio.library.sys.platform", "darwin"):
                QTimer.singleShot(30, cancel)
                row.button.click()
            self.app.processEvents()
            self.assertEqual(pickers, [parent])
            self.assertEqual(dismissed.count(), 0)
            self.assertTrue(parent.isVisible())
            self.assertEqual(row.path.text(), before)
            parent.close()

    def test_first_run_model_location_persists(self):
        welcome = Welcome(self.w)
        row = welcome.findChild(LocationRow)
        self.assertEqual(row.path.text(), str(home() / "models"))
        destination = home() / "自选 models"
        with patch("studio.library.QFileDialog.getExistingDirectory", return_value=str(destination)):
            row.button.click()
        self.assertEqual(row.path.text(), str(destination))
        welcome.accept()
        reopened = Workstation()
        try:
            self.assertEqual(model_root(reopened.settings["paths"]), destination)
        finally:
            reopened.close()
            reopened.deleteLater()

    def test_first_run_and_rejected_python(self):
        QTimer.singleShot(10, lambda: self.app.activeModalWidget().accept())
        self.w.quick_start()
        self.assertTrue(self.w.settings["welcomed"])
        panel = self.w.model_library()
        self.w.settings["python"] = "previous"
        with patch("studio.library.install_commands", return_value=[["", "-c", "exit(1)"]]):
            panel.start("runtime", python=sys.executable)
            self.wait(panel)
        self.assertTrue(panel.runtime_error)
        self.assertEqual(self.w.settings["python"], "previous")

    def test_collapse_and_reveal(self):
        w = self.w
        sizes = w.editor_split.sizes()
        QTest.keyClick(w, Qt.Key_F4)
        self.app.processEvents()
        self.assertTrue(w.pages.isHidden())
        self.assertTrue(w.settings["hide_editor"])
        w.editor_toggle.click()
        self.app.processEvents()
        self.assertEqual(sizes, w.editor_split.sizes())
        w.editor_toggle.click()
        w.toggle_editor()
        self.assertFalse(w.pages.isHidden())
        w.toggle_editor()
        self.assertTrue(w.pages.isVisible())

    def test_audio_guide_and_appearance_names(self):
        w = self.w
        welcome = Welcome(w)
        text = " ".join(label.text() for label in welcome.findChildren(QLabel))
        self.assertIn("04    其他能力", text)
        tip = next(label.text() for label in welcome.findChildren(QLabel) if "SVC" in label.text())
        for name in ("如有需要", "音频轨", "分离人声与伴奏", "人声轨", "MIDI 和歌词转录", "SVC 换声"):
            self.assertIn(name, tip)
        self.assertNotIn("点击", tip)
        self.assertEqual([a.text() for a in w.appearance_group.actions()], ["暗色", "浅色"])
        welcome.close()

    def test_drag_editor_to_bottom_and_restore(self):
        w = self.w
        split = w.editor_split
        handle = split.handle(1)
        for page in (0, 1):
            w.pages.setCurrentIndex(page)
            self.app.processEvents()
            sizes = split.sizes()
            QTest.mousePress(handle, Qt.LeftButton, pos=handle.rect().center())
            QTest.mouseMove(handle, handle.mapFrom(split, QPoint(100, split.height() - 86)))
            self.assertLess(w.pages.height(), 96)
            QTest.mouseRelease(handle, Qt.LeftButton, pos=handle.rect().center())
            self.app.processEvents()
            self.assertTrue(w.pages.isHidden())
            self.assertTrue(w.settings["hide_editor"])
            self.assertEqual(w.editor_toggle.text(), "展开编辑区")
            QTest.keyClick(w, Qt.Key_F4)
            self.app.processEvents()
            self.assertFalse(w.pages.isHidden())
            self.assertEqual(split.sizes(), sizes)

    def test_drag_back_from_bottom_keeps_editor_open(self):
        w = self.w
        split = w.editor_split
        handle = split.handle(1)
        origin = handle.mapTo(split, handle.rect().center())
        minimum = w.pages.minimumHeight()
        QTest.mousePress(handle, Qt.LeftButton, pos=handle.rect().center())
        QTest.mouseMove(handle, handle.mapFrom(split, QPoint(100, split.height() - 16)))
        QTest.mouseMove(handle, handle.mapFrom(split, origin))
        QTest.mouseRelease(handle, Qt.LeftButton, pos=handle.rect().center())
        self.app.processEvents()
        self.assertFalse(w.pages.isHidden())
        self.assertEqual(w.pages.minimumHeight(), minimum)
        self.assertGreater(w.pages.height(), 48)

    def test_progress_recovers_without_overwriting_next_job(self):
        w = self.w
        w.progress_timer.setInterval(20)
        timeout = QSignalSpy(w.progress_timer.timeout)
        w.worker.busy = True
        w.job = ("svs", 1, {})
        w.job_progress("3/8")
        w.status("wait")
        self.assertTrue(timeout.wait(1500))
        self.assertEqual(w.statusBar().currentMessage(), "3/8")
        w.status("another")
        w.job = ("svs", 2, {})
        self.assertTrue(timeout.wait(1500))
        self.assertEqual(w.statusBar().currentMessage(), "another")
        w.worker.busy = False
        w.job = None

    def test_policy_does_not_kill_active_work(self):
        w = self.w
        worker = w.worker
        worker.proc = Mock()
        options = {a.data(): a for a in w.retention_group.actions()}
        options[5].trigger()
        self.assertEqual(worker.idle.interval(), 300000)
        self.assertTrue(worker.idle.isActive())
        options["always"].trigger()
        self.assertFalse(worker.idle.isActive())
        self.assertEqual(w.settings["model_idle"], "always")
        worker.busy = True
        options[0].trigger()
        self.assertFalse(worker.idle.isActive())
        worker.busy = False
        worker.configure(0)
        self.app.processEvents()
        self.assertIsNone(worker.proc)
