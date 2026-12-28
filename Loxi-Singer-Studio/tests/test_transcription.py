import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.transcription import aligned_notes, chinese_words, windows, word_grid
from studio import models, presets


class TranscriptionTests(unittest.TestCase):
    def test_nested_weights_never_flatten_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            for spec in models.CATALOG["rosvot"]["files"]:
                path = root / spec["name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as f:
                    f.truncate(spec["size"])
                paths.append(str(path.resolve()))
            for location in [root, root / "rosvot"]:
                self.assertEqual(
                    models.model_files("rosvot", {"rosvot": location}), paths
                )
            Path(paths[-1]).unlink()
            with self.assertRaisesRegex(ValueError, "rmvpe/model.pt"):
                models.model_files("rosvot", {"rosvot": root})

    def test_mixed_transcript_preserves_timestamps_and_word_boundaries(self):
        from studio.voices import prompt_annotation
        stamps = [[i * 200, (i + 1) * 200] for i in range(6)]
        words = chinese_words(dict(text="中文 is good 英文", timestamp=stamps))
        self.assertEqual([word for _, _, word in words], ["中", "文", "is", "good", "英", "文"])
        self.assertEqual(words[2], (0.4, 0.6, "is"))
        result = dict(notes=[(a, b, 60, word) for a, b, word in words], f0=[260] * 60)
        part = prompt_annotation(result, "zh", 1.2)[0]
        self.assertEqual(part["phoneme"].split()[2:4], ["en_IH1-Z", "en_G-UH1-D"])
        self.assertEqual(part["time"], [0, 1200])
        self.assertEqual(len(part["f0"].split()), 60)

    def test_grid_and_three_notes_on_one_word(self):
        curve = np.full(50, 220.0)
        curve[28:36] = 0
        words = chinese_words(dict(text="大海", timestamp=[[0, 400], [720, 1000]]))
        boundaries, labels = word_grid(words, 1, curve)
        np.testing.assert_allclose(boundaries, [0.56, 0.72])
        self.assertEqual(labels, ["大", None, "海"])
        notes, slurs = aligned_notes(
            [
                (0, 0.1, 60, 0),
                (0.1, 0.2, 60, 0),
                (0.2, 0.32, 62, 0),
                (0.32, 0.56, 65, 0),
                (0.56, 0.72, 0, 1),
                (0.72, 1, 65, 2),
            ],
            boundaries,
            labels,
            curve,
            "啦",
        )
        self.assertEqual(slurs, [False, True, True, False])
        self.assertEqual([n[-1] for n in notes], ["大", "大", "大", "海"])
        self.assertAlmostEqual(notes[0][1], 0.2)
        self.assertEqual(notes[-1][0], 0.72)

    def test_short_voiced_pickup_belongs_to_next_word(self):
        # English 01, take A. The ASR start is later than the attack of "me".
        curve = np.zeros(160)
        curve[120:134] = 420
        curve[139:144] = [269.7, 274, 292.9, 307.9, 405.1]
        curve[144:] = 420
        grid, labels = word_grid([(2.4, 2.64, "keep"), (2.88, 3.2, "me")], 3.2, curve)
        prediction = [
            (2.4, 2.68266667, 68, 1),
            (2.68266667, 2.88, 61, 2),
            (2.88, 3.2, 68, 3),
        ]
        notes, slurs = aligned_notes(prediction, grid, labels, curve, "la")
        self.assertEqual(notes, [[2.4, 2.68, 68, "keep"], [2.76, 3.2, 68, "me"]])
        self.assertEqual(slurs, [False, False])

    def test_preserve_real_lyrics_and_unmatched_notes(self):
        predicted = [(0, 0.12, 60, 0), (0.12, 0.5, 60, 1)]
        for lyric, hz in (("la", 262), (None, 330)):
            notes, slurs = aligned_notes(
                predicted, [0.12], [lyric, "me"], np.full(25, hz), "la"
            )
            self.assertEqual([n[3] for n in notes], ["la", "me"])
            self.assertEqual(slurs, [False, False])
        for start, end in ((0.18, 0.12), (0.2, 0.2)):
            notes, _ = aligned_notes(
                [(0, end, 60, 0), (start, 0.5, 60, 1)], [start],
                [None, "me"], np.full(25, 262), "la"
            )
            self.assertEqual(len(notes), 2)

    def test_unrecognized_words_preserve_notes_without_inventing_slurs(self):
        self.assertEqual(word_grid([], 1, []), ([], []))
        curve = np.r_[np.zeros(20), np.full(30, 220.0)]
        notes, ties = aligned_notes(
            [(0, 0.4, 56, 0), (0.4, 0.6, 62, 0), (0.6, 1, 65, 0)], [], [], curve, "啦"
        )
        self.assertEqual(ties, [False, False])
        self.assertEqual([n[2] for n in notes], [62, 65])

    def test_long_source_has_no_gaps_and_cuts_at_breath(self):
        curve = np.full(3000, 220.0)
        curve[450:550] = 0
        total = 60 * 24000 - 111
        spans = list(windows(curve, total))
        self.assertEqual(spans[0], (0, 240000))
        self.assertEqual(spans[-1][1], total)
        self.assertTrue(all(0 < b - a <= 18 * 24000 for a, b in spans))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(spans, spans[1:])))
