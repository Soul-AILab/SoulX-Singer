import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from studio import audio, presets
from annotation_checks import check_part
from studio.media import catalog, load_song, MIDI
from studio.project import Clip, Project, Track, mixdown
from studio.runtime import plan
from studio.score import segments


class Studio040(unittest.TestCase):
    @patch("studio.profiles.meanflow", new=lambda *_: False)
    def test_auto_plan(self):
        for free in (6143, 6144):
            self.assertIn("FP32", plan(dict(backend="cuda", free=free), {}))
        for ram in (8, 16, 32):
            self.assertIn("FP32", plan(dict(backend="mps", memory=ram), {}))
            self.assertEqual(plan(dict(backend="cpu", memory=ram), {}), "CPU · FP32")
        self.assertIn("FP32", plan(dict(backend="cuda", free=8192), dict(device="cuda", accelerated=True)))

    def test_voices_and_legacy_links(self):
        self.assertEqual(len(presets.LABELS), 100)
        for take in (0, 1):
            for label, path in presets.voices(take):
                with self.subTest(label=label, take=take):
                    info = sf.info(path)
                    self.assertEqual((info.format, info.samplerate), ("FLAC", 44100))
                    ann = json.loads(
                        path.with_suffix(".json").read_text(encoding="utf8")
                    )[0]
                    check_part(ann)
                    self.assertLessEqual(
                        abs(len(ann["f0"].split()) - 50 * info.duration), 2
                    )
                    self.assertEqual(
                        presets.resolve("preset://" + path.stem + ".wav"), str(path)
                    )

    def test_library(self):
        self.assertEqual(
            Counter(row["language"] for row in catalog()),
            {"zh": 10, "yue": 10, "en": 10},
        )
        melodies = set()
        for row in catalog():
            s = load_song(row)
            melodies.add(tuple((n.pitch, n.tick, n.length) for n in s.notes))
            abc = (MIDI / (row["id"] + ".abc")).read_text(encoding="utf8")
            self.assertIn("T:" + s.title, abc)
            self.assertIn(f"M:{s.meter}/4", abc)
            self.assertEqual(
                "".join(n.lyric for n in s.notes),
                "".join(row["lyrics"]).replace(" ", ""),
            )
            for part in segments(s):
                check_part(part)
        self.assertEqual(len(melodies), 30)

    def test_mix_preserves_16khz_and_time(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "stem.wav"
            tone = 0.5 * np.sin(2 * np.pi * 16000 * np.arange(48000) / 48000)
            sf.write(p, tone, 48000)
            project = Project(
                "mix", 120, 4, [Track("audio", "stem", [Clip.wave("stem", p, 960)])]
            )
            y = mixdown(project, {})
            self.assertEqual(y.shape, (88200, 2))
            self.assertGreater(np.std(y[44100:, 0]), 0.34)
            self.assertEqual(np.max(abs(y[:44100])), 0)
            alt = mixdown(project, {}, rate=24000)
            self.assertEqual(len(alt), 48000)
            self.assertLess(np.std(alt[24100:-100, 0]), 0.002)
            self.assertEqual(audio.read_audio(p).shape, (44100, 2))
