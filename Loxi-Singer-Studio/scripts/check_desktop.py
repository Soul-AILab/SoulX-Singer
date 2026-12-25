"""Check a Studio build using a disposable profile, silent media and real Qt dialogs.

Run with the desktop interpreter, optionally passing --resources /path/to/Contents/Resources.
Only the file pickers are substituted. No model download or inference is performed.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


def check(root, folder, cycles, simulate):
    # Set both variables BEFORE importing any Studio module, including the language catalog.
    os.environ.update(LOXI_STUDIO_HOME=str(folder), SOULX_STUDIO_HOME=str(folder))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    import numpy as np
    import soundfile as sf
    from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool, Qt, QTimer
    from PySide6.QtGui import QAccessible
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog, QDialogButtonBox
    from app import StudioApplication, STYLE, Workstation
    from studio import models, runtime
    from studio.benchmark import BenchmarkDialog
    from studio.project import Clip, Project, Track

    assert models.home() == folder.resolve()
    assert Path(models.__file__).resolve().is_relative_to(root.resolve())
    prefs = folder / "settings.json"
    prefs.write_text(json.dumps(dict(device="mps", mps_fp16=False, welcomed=True,
                                      ui_language="en", marker="isolated")), encoding="utf8")
    app = StudioApplication(["Loxi QA"])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Workstation()
    app.workbench = window
    window.show()
    QThreadPool.globalInstance().waitForDone(10000)
    app.processEvents()
    if simulate:
        window.hardware = dict(backend="mps", chip="Simulated", memory=16, free=0)
    if window.hardware.get("backend") != "mps":
        raise RuntimeError("Run on Apple Silicon or specify --simulate-mps for GUI tests only")

    errors = []

    def interact(control):
        # Bubble callback failures out of the nested Qt event loop.
        dialog = app.activeModalWidget()
        try:
            control(dialog)
        except Exception as exc:
            errors.append(exc)
            if dialog:
                dialog.reject()

    def escape_benchmark(dialog):
        assert isinstance(dialog, BenchmarkDialog)
        table = QAccessible.queryAccessibleInterface(dialog.table)
        assert dialog.table.rowCount() > 0 and dialog.table.columnCount() == 6
        assert table.childCount() > 0 and table.child(table.childCount() - 1)
        QTest.keyClick(dialog, Qt.Key_Escape)

    assert cycles > 0
    with patch.object(window.worker, "stop", wraps=window.worker.stop) as stop:
        for i in range(cycles):
            mixed = i % 2 == 0

            def choose(dialog):
                assert isinstance(dialog, runtime.RuntimeDialog)
                if mixed:
                    QTimer.singleShot(40, lambda: interact(escape_benchmark))
                    QTest.mouseClick(dialog.bench, Qt.LeftButton)
                    assert app.activeModalWidget() is dialog
                    QTest.qWait(30)
                combo = dialog.profile
                target = combo.findData(dict(device="mps", mps_fp16=mixed))
                assert target >= 0
                combo.setFocus()
                if mixed:
                    combo.showPopup()
                    QTest.qWait(20)
                    view = combo.view()
                    index = combo.model().index(target, 0)
                    view.scrollTo(index)
                    pos = view.visualRect(index).center()
                    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=pos)
                else:
                    key = Qt.Key_Down if target > combo.currentIndex() else Qt.Key_Up
                    for _ in range(abs(target - combo.currentIndex())):
                        QTest.keyClick(combo, key)
                assert combo.currentIndex() == target
                buttons = dialog.findChild(QDialogButtonBox)
                QTest.mouseClick(buttons.button(QDialogButtonBox.Ok), Qt.LeftButton)

            QTimer.singleShot(25, lambda: interact(choose))
            with (
                patch.object(sys, "platform", "darwin") if simulate else nullcontext(),
                patch.object(runtime, "detect", return_value=window.hardware) if simulate else nullcontext(),
            ):
                window.settings_button.click()
            if errors:
                raise errors[0]
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
            saved = json.loads(prefs.read_text(encoding="utf8"))
            backup = json.loads((folder / "settings.previous.json").read_text(encoding="utf8"))
            assert saved["mps_fp16"] is mixed and backup["mps_fp16"] is not mixed
            assert saved["marker"] == backup["marker"] == "isolated"
        stop.assert_not_called()
    print("PASS benchmark table accessibility and Esc return", (cycles + 1) // 2, "cycles")
    print("PASS", cycles, "GUI precision switches and previous settings backup",
          "(simulated Apple hardware)" if simulate else "(Apple hardware)", flush=True)

    media, project, output = [folder / name for name in ("take.wav", "项目 01.sxstudio", "mix.wav")]
    sf.write(media, np.zeros(24000, np.float32), 24000)
    track = Track("vocal", "Test", [Clip.wave("Silence", media)])
    window.load_project(Project("QA", 120, 4, [track]), clean=True)
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(project), "")):
        assert window.save(as_new=True)
    window.new()
    assert window.open_project_file(project)
    assert Path(window.file) == project
    assert Path(window.project.tracks[0].clips[0].path).is_file()
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
        QTimer.singleShot(40, lambda: interact(lambda dialog: dialog.next.click()))
        window.export_audio()
    if errors:
        raise errors[0]
    info = sf.info(output)
    assert info.channels == 2 and info.duration >= 0.99
    assert not window.worker.proc
    window.close()
    QThreadPool.globalInstance().waitForDone(5000)
    print("PASS GUI save, reopen and WAV export", info.channels, info.frames, info.samplerate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--simulate-mps", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.resources, Path(temp), args.cycles, args.simulate_mps)
