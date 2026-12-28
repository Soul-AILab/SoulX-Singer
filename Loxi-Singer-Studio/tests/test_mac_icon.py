"""Finder and Dock share a square family with clear space around the mark."""

from pathlib import Path
import struct
import unittest

from PySide6.QtGui import QImage


class MacIcon(unittest.TestCase):
    def test_retina_and_standard_icon_layout(self):
        data = (Path(__file__).resolve().parents[1] / "studio/assets/loxi.icns").read_bytes()
        self.assertEqual(struct.unpack_from(">4sI", data), (b"icns", len(data)))
        sizes = dict(icp4=16, icp5=32, icp6=64, ic07=128, ic08=256, ic09=512,
                     ic10=1024, ic11=32, ic12=64, ic13=256, ic14=512)
        pos = 8
        while pos < len(data):
            tag, length = struct.unpack_from(">4sI", data, pos)
            self.assertGreater(length, 8)
            side = sizes.pop(tag.decode())
            icon = QImage.fromData(data[pos + 8:pos + length], "PNG")
            self.assertEqual((icon.width(), icon.height()), (side, side))
            # Measure the tile across its centre, away from rounded corners.
            for vertical in (False, True):
                pixels = [icon.pixelColor(side // 2, i) if vertical else icon.pixelColor(i, side // 2)
                          for i in range(side)]
                solid = [i for i, p in enumerate(pixels) if p.alpha() >= 128]
                for margin in (solid[0], side - 1 - solid[-1]):
                    self.assertAlmostEqual(margin, side * .085, delta=max(1, side * .018))
            pos += length
        self.assertEqual(pos, len(data))
        self.assertFalse(sizes)
