import unittest
from unittest.mock import MagicMock

import torch

from soulxsinger.models.soulxsinger import SoulXSinger


class ScoreTransposeTest(unittest.TestCase):
    def test_shift_only_target_score(self):
        def score(pitch):
            return {
                "phoneme": torch.tensor([[0, 1, 2]]),
                "mel2note": torch.tensor([[1, 2]]),
                "note_type": torch.tensor([[1, 2, 1]]),
                "note_pitch": torch.tensor([[0, pitch, 0]]),
            }

        meta = {"prompt": score(60), "target": score(64)}
        meta["prompt"]["waveform"] = torch.zeros(1, 960)
        # Inspect what reaches the pitch embedding without loading model weights.
        model = MagicMock()
        model.f0_to_coarse = SoulXSinger.f0_to_coarse
        cases = [
            ({}, 64),
            ({"pitch_shift": 2}, 66),
            ({"auto_shift": True}, 60),
            ({"auto_shift": True, "pitch_shift": -1}, 63),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                SoulXSinger.infer(model, meta, control="score", **kwargs)
                pitches = model.note_pitch_encoder.call_args.args[0]
                self.assertEqual(pitches.tolist(), [[0, 60, 0, 0, expected, 0]])
                self.assertEqual(meta["target"]["note_pitch"].tolist(), [[0, 64, 0]])
