import tempfile
import unittest
from pathlib import Path

from scripts.local_release import checksum, installers, publish, verify


class LocalReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "releases"
        self.new = self.make("0.4.11", Path(temp.name) / "stage")
        self.previous = self.make("0.4.10")
        self.older = self.make("0.4.9")

    def make(self, version, folder=None):
        folder = folder or self.root / version
        folder.mkdir(parents=True, exist_ok=True)
        for f in installers(folder, version):
            f.write_bytes(f.name.encode())
        (folder / "SHA256SUMS").write_text(checksum(folder, version))
        return folder

    def test_only_verified_builds_retired(self):
        extra = self.older / "review.png"
        extra.write_bytes(b"keep")
        self.make("0.1.0", self.root)
        self.make("0.3.0")
        self.make("3.0.0")
        with self.assertRaises(ValueError):
            publish(self.new, "0.4.11", self.root, apply=True)
        publish(self.new, "0.4.11", self.root, retire_typo=True)
        verify(self.older, "0.4.9")
        publish(self.new, "0.4.11", self.root, apply=True, retire_typo=True)
        self.assertEqual(list(self.older.iterdir()), [extra])
        self.assertFalse((self.root / "SHA256SUMS").exists())
        self.assertFalse((self.root / "3.0.0").exists())
        verify(self.previous, "0.4.10")
        verify(self.root / "0.4.11", "0.4.11")
        with self.assertRaises(ValueError):
            publish(self.new, "0.4.11", self.root, apply=True)

    def test_corrupt_rollback_or_missing_installer_aborts(self):
        installers(self.previous, "0.4.10")[0].write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            publish(self.new, "0.4.11", self.root, apply=True)
        self.make("0.4.10")
        installers(self.new, "0.4.11")[1].unlink()
        with self.assertRaises(ValueError):
            publish(self.new, "0.4.11", self.root, apply=True)
        self.assertFalse((self.root / "0.4.11").exists())
        verify(self.older, "0.4.9")
