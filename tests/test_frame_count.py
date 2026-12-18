import unittest

from soulxsinger.utils.data_processor import DataProcessor


class FrameCountTest(unittest.TestCase):
    def setUp(self):
        self.processor = DataProcessor(hop_size=480, sample_rate=24000, device="cpu")

    def process(self, durations, f0_frames=None):
        count = len(durations.split())
        meta = {
            "duration": durations,
            "phoneme": " ".join(["en_AA1"] * count),
            "note_type": " ".join(["2"] * count),
            "note_pitch": " ".join(["60"] * count),
        }
        if f0_frames is not None:
            meta["f0"] = " ".join(["220"] * f0_frames)
        return self.processor.process(meta)

    def test_complete_frames(self):
        for durations, expected in [("0.58", 29), ("0.30 0.36", 33), ("0.66", 33)]:
            with self.subTest(durations=durations):
                self.assertEqual(self.process(durations)["mel2note"].shape[1], expected)

    def test_partial_frame_still_truncated(self):
        self.assertEqual(self.process("0.57999")["mel2note"].shape[1], 28)

    def test_melody_length_respects_both_inputs(self):
        for frames, expected in [(28, 28), (29, 29), (30, 29)]:
            with self.subTest(frames=frames):
                item = self.process("0.58", frames)
                self.assertEqual(item["mel2note"].shape[1], expected)
                self.assertEqual(item["f0"].shape[1], expected)
