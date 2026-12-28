import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.mac_hfs import inspect_image


@unittest.skipUnless(shutil.which("xorriso") and os.name == "posix", "requires xorriso")
class MacImage(unittest.TestCase):
    def test_hfs_metadata_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "test.iso"
            source = Path(folder) / "bundle"
            source.mkdir()
            for i in range(40):
                (source / f"file{i}").write_bytes(b"????????" + bytes(24))
            (source / "link").symlink_to("file0")
            subprocess.run(["xorriso", "-as", "mkisofs", "-R", "-J", "-hfsplus",
                            "-o", image, source], check=True, capture_output=True)
            before = image.read_bytes()
            files, links, cleared = inspect_image(image, fix=True)
            self.assertEqual((files, links), (40, 1))
            after = image.read_bytes()
            self.assertEqual(len(before), len(after))
            self.assertEqual(sum(a != b for a, b in zip(before, after)), cleared * 8)
            self.assertEqual(inspect_image(image), (40, 1, 0))
            self.assertEqual(inspect_image(image, fix=True), (40, 1, 0))
            self.assertEqual(after, image.read_bytes())
            image.write_bytes(before[:1024])
            with self.assertRaises((ValueError, OSError)):
                inspect_image(image, fix=True)
            self.assertEqual(image.read_bytes(), before[:1024])
