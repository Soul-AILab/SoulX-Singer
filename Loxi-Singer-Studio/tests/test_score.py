import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from studio import audio
from studio.models import CATALOG, download, model_files
from studio.score import (
    Note,
    Score,
    demo,
    export_midi,
    from_metadata,
    import_midi,
    segments,
)


class ScoreTests(unittest.TestCase):
    def test_singing_languages_and_legacy_projects(self):
        score = Score(notes=[Note(0, 480, 60, "我")])
        legacy = score.data()
        del legacy["language"]
        self.assertEqual(segments(Score.decode(legacy))[0]["phoneme"], "zh_wo3")
        score.language = "yue"
        cantonese = segments(score)
        self.assertEqual(cantonese[0]["phoneme"], "yue_ngo5")
        self.assertEqual(from_metadata(cantonese).language, "yue")
        score.language = "en"
        self.assertEqual(segments(score)[0]["phoneme"], "zh_wo3")
        score.notes = [Note(0, 480, 60, "Love"), Note(480, 480, 60, "我", "zh_wo3")]
        self.assertEqual(segments(score)[0]["phoneme"], "en_L-AH1-V zh_wo3")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "song.sxstudio"
            score.save(path)
            self.assertEqual(Score.open(path), score)

    def test_auto_svs_releases_cuda_before_cpu_retry(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from engine.worker import Engine

        class OOM(RuntimeError):
            pass

        fake = SimpleNamespace(
            set_num_threads=Mock(), cuda=SimpleNamespace(OutOfMemoryError=OOM)
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, torch=fake),
            patch("engine.worker.device_for", return_value="cuda"),
        ):
            engine = Engine()
            engine.unload = Mock()
            engine.render = Mock(side_effect=[OOM(), {"audio": "ok"}, OOM()])
            job = dict(device="auto", kind="svs", output=tmp)
            self.assertEqual(engine.run(job)["fallback_device"], "cpu")
            self.assertEqual(
                [c.args[0]["device"] for c in engine.render.call_args_list],
                ["cuda", "cpu"],
            )
            engine.unload.assert_called_once()
            with self.assertRaises(OOM):
                engine.run(dict(job, device="cuda"))

    def test_singing_lead_in_and_trim(self):
        from engine.worker import HOP, LEAD_FRAMES, place_phrase, singing_target

        part = segments(Score(notes=[Note(120, 480, 65)]))[0]
        padded = singing_target(part)
        self.assertEqual(padded["phoneme"], "<SP> " + part["phoneme"])
        self.assertAlmostEqual(
            float(padded["duration"].split()[0]), LEAD_FRAMES * HOP / 24000
        )
        raw = np.r_[np.full(LEAD_FRAMES * HOP, 8.0), np.ones(850)]
        track = np.zeros(1200)
        place_phrase(track, raw, 20, 820)
        self.assertTrue(np.all(track[:21] == 0) and np.all(track[819:] == 0))
        np.testing.assert_array_equal(track[140:700], np.ones(560))
        self.assertLessEqual(track.max(), 1)
        np.testing.assert_array_equal(raw[-850:], np.ones(850))

    def test_durations_pitches_rests(self):
        s = Score(bpm=120, notes=[Note(480, 240, 60, "我"), Note(840, 480, 62, "你")])
        a = segments(s)[0]
        self.assertEqual(a["time"], [500, 1375])
        self.assertEqual(a["phoneme"], "zh_wo3 <SP> zh_ni3")
        self.assertEqual(a["note_type"], "2 1 2")
        self.assertEqual(list(map(float, a["duration"].split())), [0.25, 0.125, 0.5])
        restored = from_metadata([a], 120)
        self.assertEqual([n.tick for n in restored.notes], [480, 840])

    def test_phrase_silence(self):
        s = Score(bpm=120, notes=[Note(0, 480, 60), Note(1440, 480, 60)])
        self.assertEqual(segments(s)[0]["note_type"], "2 1 2")
        self.assertEqual([r["time"] for r in segments(s)], [[0, 2000]])

    def test_minute_window_and_long_sustain(self):
        exact = Score(bpm=120, notes=[Note(0, 480, 60), Note(57000, 600, 62)])
        self.assertEqual([r["time"] for r in segments(exact)], [[0, 60000]])
        long = Score(bpm=120, notes=[Note(0, 57601, 60)])
        parts = segments(long)
        self.assertEqual([p["note_type"] for p in parts], ["2", "3"])
        self.assertEqual([p["time"] for p in parts], [[0, 60000], [60000, 60001]])
        with_breath = Score(
            bpm=120,
            notes=[Note(0, 36000, 60), Note(38000, 18000, 62), Note(56000, 4000, 64)],
        )
        self.assertEqual(
            [p["time"][0] for p in segments(with_breath)],
            [0, round(with_breath.seconds(38000) * 1000)],
        )
        self.assertEqual(
            sum(len(p["note_pitch"].split()) for p in segments(with_breath)), 3
        )

    def test_invalid_projects(self):
        for s in [
            Score(bpm=float("nan")),
            Score(meter=0),
            Score(notes=[Note(0, 3, 128)]),
            Score(notes=[Note(480, 480, 60), Note(479, 3, 50)]),
            Score(notes=[Note(0, -1, 60)]),
        ]:
            with self.assertRaises(ValueError):
                s.validate()
        with self.assertRaises(ValueError):
            Score.decode({"version": 22})

    def test_phonemes(self):
        self.assertEqual(segments(Score(notes=[Note(0, 480, 60, "love")]))[0]["phoneme"], "en_L-AH1-V")
        n = Note(0, 480, 60, "love", "en_L-AH1-V", True)
        self.assertEqual(segments(Score(notes=[n]))[0]["note_type"], "3")

    def test_mixed_batch_lyrics_and_slurs(self):
        from studio.pitch import apply_lyrics_to_notes, tokenize_lyrics
        words = tokenize_lyrics("我love-你，I’m here!")
        self.assertEqual(words, ["我", "love", "-", "你", "I’m", "here"])
        notes = [Note(i * 240, 240, 60) for i in range(len(words))]
        score = Score(notes=apply_lyrics_to_notes(notes, words), language="yue")
        part = segments(score)[0]
        self.assertEqual(part["phoneme"].split()[:3], ["yue_ngo5", "en_L-AH1-V", "en_L-AH1-V"])
        self.assertEqual(part["note_type"], "2 2 3 2 2 2")
        self.assertEqual(part["language"], "Cantonese")

    def test_project_relative_files(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "歌声.sxstudio"
            s = replace(demo(), reference=str(Path(d) / "干声.wav"))
            s.save(file)
            self.assertEqual(json.loads(file.read_text())["reference"], "干声.wav")
            self.assertEqual(Score.open(file), s)

    def test_plain_midi_preserves_rests_and_chords_split_into_voices(self):
        import mido
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plain.mid"
            score = Score(bpm=120, notes=[Note(240, 200, 63, "云"), Note(580, 100, 65)])
            export_midi(score, path, with_lyrics=False)
            self.assertFalse(any(m.type == "lyrics" for m in mido.MidiFile(path)))
            imported = next(iter(import_midi(path).values()))
            self.assertEqual([n.tick for n in imported.notes], [240, 580])
            mid = mido.MidiFile(charset="utf-8")
            track = mid.add_track()
            for note, word in [(60, "雨"), (64, "夜")]:
                track.append(mido.MetaMessage("lyrics", text=word))
                track.append(mido.Message("note_on", note=note))
            track.append(mido.Message("note_off", note=60, time=240))
            track.append(mido.Message("note_off", note=64))
            mid.save(path)
            voices = list(import_midi(path).values())
            self.assertEqual([s.notes[0].lyric for s in voices], ["雨", "夜"])
            for s in voices:
                s.validate()

    def test_midi_roundtrip(self):
        s = demo()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "主唱.mid"
            export_midi(s, path)
            loaded = next(iter(import_midi(path).values()))
            self.assertEqual(loaded.notes, s.notes)
            self.assertAlmostEqual(loaded.bpm, s.bpm, places=3)

    def test_conductor_tempo_map(self):
        m = mido.MidiFile(type=1, ticks_per_beat=96)
        c = m.add_track()
        c.append(mido.MetaMessage("set_tempo", tempo=500000))
        c.append(mido.MetaMessage("set_tempo", tempo=1000000, time=96))
        n = m.add_track()
        n.append(mido.Message("note_on", note=65))
        n.append(mido.Message("note_on", note=65, velocity=0, time=192))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tempo.mid"
            m.save(p)
            s = next(iter(import_midi(p).values()))
            self.assertAlmostEqual(s.seconds(s.end), 1.5)

    def test_audio_silence_and_mix(self):
        s = Score(bpm=120, notes=[Note(480, 480, 69)])
        pcm = audio.soundtrack(s)
        self.assertEqual(pcm.shape, (44100, 2))
        self.assertFalse(np.any(pcm[:22050]))
        self.assertGreater(abs(pcm).max(), 0.1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "伴奏.wav"
            sf.write(p, np.ones(16000) * 0.2, 8000)
            s.backing = str(p)
            mixed = audio.soundtrack(s)
            self.assertEqual(len(mixed), 88200)
            self.assertAlmostEqual(mixed[-1, 0], 0.13, places=3)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        import hashlib

        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.source = root / "source"
        self.source.write_bytes(b"voice" * 100)
        self.dest = root / "installed"
        CATALOG["fixture"] = dict(
            title="fixture",
            files=[
                dict(
                    name="sub/model.pt",
                    url=self.source.as_uri(),
                    size=500,
                    sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(),
                )
            ],
        )

    def tearDown(self):
        del CATALOG["fixture"]
        self.temp.cleanup()

    def test_verified_install_and_locate(self):
        download("fixture", self.dest)
        p = self.dest / "sub/model.pt"
        for value in (p, self.dest, p.parent):
            self.assertEqual(model_files("fixture", {"fixture": str(value)}), [str(p)])
        self.source.unlink()
        download("fixture", self.dest)

    def test_cancel_retry_corruption(self):
        with self.assertRaises(InterruptedError):
            download("fixture", self.dest, stopped=lambda: True)
        self.assertFalse((self.dest / "sub/model.pt").exists())
        download("fixture", self.dest)
        p = self.dest / "sub/model.pt"
        p.write_bytes(b"x" * 500)
        download("fixture", self.dest)
        self.assertEqual(p.read_bytes(), self.source.read_bytes())
        self.source.write_bytes(b"z" * 500)
        p.write_bytes(b"broken")
        with self.assertRaises((ValueError, OSError)):
            download("fixture", self.dest)
        self.assertEqual(p.read_bytes(), b"broken")
