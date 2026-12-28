"""Optional integration checks using an existing isolated vocal and local models.

Run from the source root with the desktop Python. These checks never install
models, overwrite audio or alter a user's preferences and plugin registry.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import models, presets


def check_svc(args, folder):
    from engine.stages import fast_yin_f0_50hz

    settings = models.home() / "settings.json"
    config = json.loads(settings.read_text(encoding="utf8")) if settings.is_file() else {}
    paths = config.get("paths", {})
    if args.models:
        paths = {k: args.models / k for k in models.LOCAL_MODELS["svc"]}
    weights = {k: models.model_files(k, paths) for k in models.LOCAL_MODELS["svc"]}
    if not models.meanflow("svc", paths):
        raise ValueError("This check requires the public SVC MeanFlow checkpoint.")
    python = args.python or models.inference_python(config)
    jobs = [
        dict(kind="svc", models=weights, output=str(folder / str(shift)), device=args.device,
             reference=str(args.reference.resolve()), source=str(args.source.resolve()),
             shift=shift, keep_current=True, accelerated=False)
        for shift in (0, 12)
    ]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [python, "-u", str(models.ENGINE / "worker.py")], cwd=models.ENGINE, env=env,
        input="".join(json.dumps(j) + "\n" for j in jobs), stdout=subprocess.PIPE,
        encoding="utf8", timeout=args.timeout, check=True,
    )
    pitches = []
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if "error" in event:
            raise RuntimeError(event["error"])
        if "result" in event:
            signal, sr = sf.read(event["result"]["audio"])
            if (sr != 24000 or abs(len(signal)/sr - sf.info(args.source).duration) > .001
                    or not np.isfinite(signal).all() or np.max(abs(signal)) < .001):
                raise RuntimeError("Invalid SVC duration, sample rate or waveform")
            pitches.append(fast_yin_f0_50hz(signal))
    normal, raised = pitches
    mask = (normal > 0) & (raised > 0)
    if mask.sum() < 25:
        raise RuntimeError("Need at least half a second of common voiced frames")
    shift = float(np.median(12 * np.log2(raised[mask] / normal[mask])))
    print(f"{args.device}: {shift:+.3f} semitones, {mask.sum()} voiced frames")
    if abs(shift - 12) > .45:
        raise RuntimeError("Octave shift outside tolerance")


def check_playback(args, folder):
    os.environ["LOXI_STUDIO_HOME"] = str(folder)
    if args.virtual:
        os.environ.update(SDL_AUDIODRIVER="dummy", QT_QPA_PLATFORM="offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from studio import fx
    from studio.project import Clip, Project, Track
    from studio.workstation import Workstation
    if args.virtual and os.name == "nt":
        # SDL in the bundled Windows runtime may have cached the environment.
        from studio.recording import capture_driver
        capture_driver().SDL_SetHint(b"SDL_AUDIODRIVER", b"dummy")

    def wait(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    app = QApplication.instance() or QApplication([])
    path = args.source.resolve()
    inserts = []
    if args.plugin:
        fx.scan([args.plugin.resolve()], Event())
        (plugin,) = fx.registry()
        inserts = [dict(id=plugin, name=args.plugin.stem, params={}, enabled=True) for _ in range(4)]
    tracks = [Track("vocal", "lead", [Clip.wave("voice", path)], effects=inserts),
              Track("audio", "backing", [Clip.wave("second", path)])]
    w = Workstation()
    try:
        w.load_project(Project("Playback", 120, 4, tracks), clean=True, confirm=False)
        w.show()
        w.loop.setChecked(True)
        w.play()
        start = time.monotonic()
        while not w.playing and time.monotonic() - start < 60:
            wait(50)
            if not w.preparing:
                break
        previous = w.song_tick
        start = last_move = time.monotonic()
        polls = wraps = active = empty = 0
        while time.monotonic() - start < args.seconds:
            wait(100)
            now = time.monotonic()
            if now - last_move > .25:
                print(f"{now-start:.3f}s, poll interval {now-last_move:.3f}s, tick {w.song_tick}, "
                      f"submitted {getattr(w.player, 'submitted', None)}", flush=True)
            if not w.playing or w.player.error or now - last_move > 1:
                raise RuntimeError(f"Playback stalled at {w.song_tick}: {w.statusBar().currentMessage()}")
            if previous != w.song_tick:
                last_move = now
                wraps += int(w.song_tick < previous)
                previous = w.song_tick
            polls += 1
            sound = w.player.channel.get_sound()
            if sound is None:
                empty += 1
                if empty <= 5:
                    print(f"{now-start:.3f}s, empty at {w.song_tick}, "
                          f"submitted {w.player.submitted}", flush=True)
            elif np.any(np.frombuffer(sound.get_raw(), dtype=np.int16)):
                active += 1
            if polls % 600 == 0:
                print(f"{now-start:.1f}s, {wraps} wraps, {empty} empty polls", flush=True)
        print(f"{polls} polls, {active} non-silent, {empty} missing, {wraps} wraps")
        if not active or empty or (args.seconds > 2 * w.play_end and not wraps):
            raise RuntimeError("Output or looping failed")
    finally:
        w.stop()
        w.saved = w.project.data()
        w.close()
        app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing local vocal recording")
    sub = parser.add_subparsers(dest="test", required=True)
    play = sub.add_parser("playback")
    play.add_argument("--seconds", type=int, default=1800)
    play.add_argument("--plugin", type=Path, help="Single VST3 effect to insert four times")
    play.add_argument("--virtual", action="store_true", help="Use Qt offscreen and SDL dummy output")
    svc = sub.add_parser("svc")
    svc.add_argument("--python", type=Path, help="Local inference Python")
    svc.add_argument("--models", type=Path, help="Root containing svc, whisper and pitch folders")
    svc.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cpu")
    svc.add_argument("--reference", type=Path, default=presets.DEFAULT)
    svc.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        (check_svc if args.test == "svc" else check_playback)(args, Path(tmp))
