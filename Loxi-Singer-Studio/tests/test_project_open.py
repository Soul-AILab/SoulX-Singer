"""Desktop integration for local project documents."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from studio import linux_desktop


class ProjectOpenTests(unittest.TestCase):
    def test_file_open_on_launch_and_while_editing(self):
        # Use a fresh application, independent of the suite's existing QApplication.
        with tempfile.TemporaryDirectory() as home:
            root = Path(__file__).resolve().parents[1]
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve())], cwd=root,
                env=dict(os.environ, PYTHONPATH=str(root), QT_QPA_PLATFORM="offscreen",
                         SOULX_STUDIO_HOME=home), timeout=30, check=True,
            )

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux desktop registration")
    def test_register_once_relocate_and_preserve_default(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, XDG_DATA_HOME=home),
            patch.object(linux_desktop, "_run", return_value=b"other.desktop") as run,
            patch.object(linux_desktop.shutil, "which", side_effect=lambda name: name == "xdg-mime"),
        ):
            root = Path(home)
            entry = root / "applications" / (linux_desktop.APP_ID + ".desktop")
            with patch.object(sys, "executable", str(root / "中文 100%" / "Loxi")):
                linux_desktop.register()
            self.assertIn('中文 100%%/Loxi" %f', entry.read_text())
            self.assertIn("*.sxstudio", (root / "mime/packages" /
                          (linux_desktop.APP_ID + ".xml")).read_text())
            self.assertEqual(run.call_count, 2)
            run.assert_called_with("xdg-mime", "query", "default", linux_desktop.MIME)
            # Simulate both databases having been refreshed.
            xml = root / "mime" / (linux_desktop.MIME + ".xml")
            xml.parent.mkdir()
            xml.touch()
            (entry.parent / "mimeinfo.cache").write_text(linux_desktop.APP_ID)
            run.reset_mock()
            linux_desktop.register()
            self.assertIn(str(Path(sys.executable).resolve()), entry.read_text())
            run.assert_called_once_with("xdg-mime", "query", "default", linux_desktop.MIME)
            run.reset_mock()
            linux_desktop.register()
            run.assert_not_called()


if __name__ == "__main__":
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QFileOpenEvent
    from PySide6.QtWidgets import QDialog, QMessageBox
    from PySide6.QtTest import QTest
    from app import StudioApplication, Workstation
    from studio.project import Project, Track

    app = StudioApplication(["Loxi"])
    home = Path(os.environ["SOULX_STUDIO_HOME"])
    first, second = home / "片段 01.SXSTUDIO", home / "片段 02.sxstudio"
    for path in (first, second):
        Project(path.stem, 96, 4, [Track("vocal", "录音")]).save(path)

    def send(path):
        app.sendEvent(app, QFileOpenEvent(QUrl.fromLocalFile(str(path))))
        app.processEvents()

    send(first)
    w = app.workbench = Workstation()
    w.show()
    app.open_pending()
    assert Path(w.file) == first
    w.project.title = "编辑中"
    send(first)
    assert w.project.title == "编辑中"
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel) as prompt:
        send(second)
        prompt.assert_called_once()
        assert Path(w.file) == first and w.project.title == "编辑中"
    modal = QDialog(w)
    modal.setModal(True)
    modal.show()
    send(second)
    assert Path(w.file) == first
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Discard):
        modal.reject()
        QTest.qWait(300)
    assert Path(w.file) == second
    w.close()
