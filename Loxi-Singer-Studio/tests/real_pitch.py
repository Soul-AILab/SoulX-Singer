"""Exercise drawn pitch through the Studio worker, its phrase cache and a reopened project."""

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
from studio import presets
from studio.pitch import PITCH_STEP, apply_stroke
from studio.project import Clip, Project, Track
from studio.score import Note, Score, atomic_json, segments
from studio.workstation import Workstation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["SOULX_STUDIO_HOME"] = str(out)
    app = QApplication([])
    w = Workstation()
    w.settings.update(json.loads(args.settings.read_text()))
    w.settings.update(device="cuda", resident_models=False)
    w.warn = lambda msg: print(msg, flush=True)
    w.live.setChecked(False)
    results, errors = [], []
    w.worker.finished.connect(results.append)
    w.worker.failed.connect(errors.append)

    def await_result():
        deadline = time.monotonic() + 1800
        while w.worker.busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert results and not errors, (errors, w.statusBar().currentMessage())
        return results[-1]

    def render():
        results.clear()
        w.synthesize()
        return await_result()

    try:
        wav = next(path for _, path in presets.voices() if path.name.startswith("ZH_"))
        score = Score(
            bpm=120,
            notes=[Note(0, 1920, 60, "啦")],
            reference=str(wav),
            annotation=str(wav.with_suffix(".json")),
        )
        w.load_project(Project.migrate(score), clean=True, confirm=False)
        score_result = render()
        w.change(
            pitch_mode="melody", pitch_curve=apply_stroke([], [(0, 60), (480, 60), (1440, 67), (1920, 67)])
        )
        melody = render()
        repeated = render()
        assert [r["cache_hits"] for r in (score_result, melody, repeated)] == [0, 0, 1]
        samples, sr = sf.read(melody["audio"])
        assert sr == 24000 and len(samples) == 48000 and np.isfinite(samples).all()
        assert np.array_equal(samples, sf.read(repeated["audio"])[0])
        f0 = np.array(melody["f0"])
        assert len(f0) == 100

        def voiced_median(section):
            voiced = section[section > 0]
            assert len(voiced) >= 8
            return float(np.median(voiced))

        early = voiced_median(f0[8:24])
        late = voiced_median(f0[77:93])
        rise = 12 * np.log2(late / early)
        assert 5 < rise < 9, (early, late, rise)
        w.file = out / "glide.sxstudio"
        assert w.save()
        w.load_project(Project.open(w.file), w.file, confirm=False)
        assert w.roll.ai_f0 == score_result["f0"] and w.render and not w.missing()
        w.play()
        deadline = time.monotonic() + 5
        while w.preparing and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert w.playing
        w.stop()

        # Follow a real vocal through transcription, sparse editing and controlled synthesis.
        source_clip = Clip.wave("滑音人声", melody["audio"], start=480)
        w.load_project(Project("转录", 120, 4, [Track("vocal", "原唱", [source_clip])]),
                       clean=True, confirm=False)
        results.clear()
        w.run_source("transcribe", ["pitch", "rosvot", "asr"], language="zh")
        original = await_result()["f0"]
        assert w.score.control == "score"
        w.pitch_mode.activated.emit(w.pitch_mode.findData("melody"))
        assert w.roll.ai_f0 == original and w.score.pitch_curve == [] and w.pair()[1].start == 480
        assert np.ptp([v for v in original if v > 0]) > 75
        before = segments(w.score)[0]["f0"].split()
        # A short glide may yield only a fraction of a second of notes.
        # Check the actual brush bounds, independent of the transcribed duration.
        first, end = w.score.notes[0].tick, w.score.notes[-1].end
        print("Transcribed glide", [(n.tick, n.end) for n in w.score.notes], flush=True)
        w.change(pitch_curve=apply_stroke([], [((first + end) // 2, 66), (end, 66)]))
        after = segments(w.score)[0]["f0"].split()
        frame_ticks = first + np.arange(len(before)) * w.score.bpm * 8 / 50
        painted = (frame_ticks > (first + end) / 2 + PITCH_STEP) & (frame_ticks < end)
        untouched = frame_ticks < (first + end) / 2 - PITCH_STEP
        assert painted.any() and untouched.any() and before != after
        assert np.array_equal(np.array(before)[untouched], np.array(after)[untouched])
        assert np.allclose(np.array(after, float)[painted], 440 * 2 ** (-3 / 12), atol=0.1)
        converted = render()
        assert any(converted["f0"]) and w.roll.ai_f0 == original
        # A fresh clip in F0 mode must perform a score pass, even with no user strokes.
        fresh = Score(bpm=120, notes=[Note(0, 1440, 64, "风")], pitch_mode="melody",
                      reference=str(wav), annotation=str(wav.with_suffix(".json")))
        w.load_project(Project.migrate(fresh), clean=True, confirm=False)
        render()
        assert len(results) == 2 and w.roll.ai_f0 == results[0]["f0"]
        report = dict(
            transcribed_frames=len(original),
            melody_bootstrap_passes=len(results),
            samplerate=sr,
            frames=len(f0),
            early_hz=early,
            late_hz=late,
            rise_semitones=round(rise, 2),
            cache_hits=repeated["cache_hits"],
            score_seconds=score_result["seconds"],
            melody_seconds=melody["seconds"],
            cached_seconds=repeated["seconds"],
        )
        atomic_json(out / "results.json", report)
        print(json.dumps(report), flush=True)
    finally:
        w.stop()
        w.saved = w.project.data()
        w.close()
        app.processEvents()


if __name__ == "__main__":
    main()
