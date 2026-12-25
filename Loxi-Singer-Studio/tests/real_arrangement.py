"""Exercise a desktop multitrack edit with installed weights and a separate profile."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.models import ENGINE
from studio.project import Project, mixdown
from studio.score import atomic_json
from studio.workstation import Workstation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--settings",
        type=Path,
        required=True,
        help="Studio settings.json with installed model paths",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["SOULX_STUDIO_HOME"] = str(root)
    app = QApplication([])
    window = Workstation()
    window.settings.update(json.loads(args.settings.read_text(encoding="utf8")))
    window.warn = lambda msg: print(msg, flush=True)
    window.show()
    steps = {}

    def wait(name):
        begin = time.monotonic()
        while window.worker.busy and time.monotonic() - begin < 1800:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        status = window.statusBar().currentMessage()
        if window.job or "已完成" not in status:
            raise RuntimeError(f"{name} · {status}")
        steps[name] = round(time.monotonic() - begin, 2)
        print(name, status, flush=True)

    try:
        window.new()
        window.set_cursor(1920)
        ref = str(ENGINE / "examples/zh_prompt.mp3")
        window.add_audio_path(ref, "audio")
        window.separate()
        wait("separate")
        vocal = window.target
        assert window.pair()[0].kind == "vocal"
        window.run_source("transcribe", ["pitch", "rosvot", "asr"], language="zh")
        wait("transcribe")
        assert window.pair()[1].notes
        window.change(notes=window.pair()[1].notes[:4])
        window.bounce()
        wait("svs")
        assert window.pair()[1].start == 1920
        window.pick(*vocal)
        window.run_source("svc", ["svc", "pitch", "whisper"], reference=ref, shift=0)
        wait("svc")
        assert window.pair()[0].kind == "vocal" and window.pair()[1].start == 1920
        path = root / "mix.sxstudio"
        window.project.save(path, window.renders)
        project = Project.open(path)
        signal = mixdown(project, {})
        assert np.isfinite(signal).all() and np.max(np.abs(signal)) > 0.005
        sf.write(root / "mix.wav", signal, 44100)
        atomic_json(
            root / "results.json",
            dict(steps=steps, tracks=len(project.tracks), frames=len(signal)),
        )
    finally:
        window.saved = window.project.data()
        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()
