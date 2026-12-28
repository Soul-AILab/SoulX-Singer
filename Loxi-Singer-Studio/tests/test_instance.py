"""Exercise the public launcher in a second process and keep the GUI event loop alive."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox


class SingleInstanceTests(unittest.TestCase):
    def test_open_in_existing_workbench(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve())],
                env=dict(os.environ, LOXI_STUDIO_HOME=tmp, QT_QPA_PLATFORM="offscreen",
                         PYTHONPATH=str(root)), cwd=root, check=True, timeout=70,
            )

    def test_switch_settings_and_save_export(self):
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, "scripts/check_desktop.py", "--simulate-mps", "--cycles", "4"],
            env=dict(os.environ, QT_QPA_PLATFORM="offscreen"), cwd=root,
            check=True, timeout=60,
        )


if __name__ == "__main__":
    from PySide6.QtCore import QThreadPool
    from app import StudioApplication, StudioInstance, Workstation
    from studio.models import home
    from studio.project import Project, Track

    app = StudioApplication(["Loxi"])
    owner = StudioInstance(app)
    assert owner.primary(None)
    primary = app.workbench = Workstation()
    primary.show()
    first, second = (home() / f"测试工程 {i}.sxstudio" for i in (1, 2))
    for p in (first, second):
        Project(p.stem, 96, 4, [Track("vocal", "录音")]).save(p)

    def launch(*args):
        with subprocess.Popen([sys.executable, "app.py", *args]) as client:
            deadline = time.monotonic() + 12
            while client.poll() is None and time.monotonic() < deadline:
                QTest.qWait(20)
            if client.poll() is None:
                client.kill()
                raise AssertionError("Secondary launcher did not exit")
            assert client.returncode == 0
        QTest.qWait(80)

    try:
        launch(first)
        assert Path(primary.file) == first
        primary.project.tracks[0].name = "新名字"
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel) as question:
            launch(first)
            launch()
            question.assert_not_called()
            launch(second)
            question.assert_called_once()
            assert Path(primary.file) == first and primary.project.tracks[0].name == "新名字"
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Save),
            patch.object(primary.worker, "stop") as stop,
        ):
            launch(second)
            stop.assert_not_called()
        assert Path(primary.file) == second
        assert Project.open(first).tracks[0].name == "新名字"
        assert app.workbench is primary
        preferences = home() / "settings.json"
        preferences.write_text('{"device":"cpu","custom":"original"}')
        primary.settings.update(device="mps", mps_fp16=True)
        primary.settings_save()
        primary.settings.update(editor_hidden=True)
        primary.settings_save()
        backup = home() / "settings.previous.json"
        assert json.loads(backup.read_text()) == {"device": "cpu", "custom": "original"}
        preferences.write_text("{")
        recovered = Workstation()
        assert recovered.settings["custom"] == "original"
        recovered.settings_save()
        assert json.loads(preferences.read_text())["device"] == "cpu"
        assert (home() / "settings.invalid.json").read_text() == "{"
        recovered.close()
        owner.close()
        replacement = StudioInstance(app)
        assert replacement.primary(None)
        replacement.close()
    finally:
        owner.close()
        primary.saved = primary.project.data()
        primary.close()
        # Finish startup hardware probes before the subprocess tears down Qt.
        assert QThreadPool.globalInstance().waitForDone(5000)
