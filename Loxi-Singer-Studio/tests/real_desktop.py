"""Exercise the GUI's real SVS worker and write a machine-readable run record."""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.score import PPQ, atomic_json
from studio.window import Window


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--python", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["SOULX_STUDIO_HOME"] = str(a.out.resolve())
    app = QApplication([])
    w = Window()
    w.show()
    w.settings.update(python=a.python, device=a.device, paths={"svs": a.model})
    # Keep the two groups farther apart than the one-minute render window.
    notes = w.score.notes[:8]
    notes = [
        replace(n, tick=n.tick + (w.score.ticks(61) if i >= 4 else 0))
        for i, n in enumerate(notes)
    ]
    w.change(notes=notes)
    results = []
    errors = []
    w.worker.finished.connect(results.append)
    w.worker.failed.connect(errors.append)
    report = []
    try:
        for index, scenario in enumerate(["cold", "edited", "repeat"]):
            if index == 1:
                w.roll.selection = {0}
                w.roll.transpose(1)
            start = time.monotonic()
            w.synthesize(quiet=True)
            while (
                len(results) <= index
                and not errors
                and w.worker.busy
                and time.monotonic() - start < 1000
            ):
                QTest.qWait(40)
            assert len(results) > index, (errors, w.statusBar().currentMessage())
            r = results[-1]
            assert w.listen.currentIndex() == 1 and w.render_rev == w.rev
            y, sr = sf.read(r["audio"])
            assert sr == 24000 and np.isfinite(y).all() and np.max(np.abs(y)) > 0.005
            assert abs(len(y) / sr - w.score.seconds(w.score.end)) < 0.002
            report.append(
                dict(
                    scenario=scenario,
                    wall_seconds=round(time.monotonic() - start, 3),
                    duration=len(y) / sr,
                    peak=float(np.max(np.abs(y))),
                    rms=float(np.sqrt(np.mean(y * y))),
                    **r,
                )
            )
            assert r["cache_hits"] == [0, 1, 2][index], r
            print(json.dumps(report[-1]), flush=True)
        w.play()
        for _ in range(150):
            QTest.qWait(10)
            time.sleep(0.005)
            if w.playing:
                break
        assert w.playing, w.statusBar().currentMessage()
        w.stop()
        atomic_json(a.out / "report.json", report)
    finally:
        w.saved = w.score.data()
        w.close()
        app.processEvents()


if __name__ == "__main__":
    main()
