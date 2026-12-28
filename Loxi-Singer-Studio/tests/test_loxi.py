"""Brand changes must preserve projects, profiles and archived releases."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QThreadPool
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from scripts import local_release
from studio import models, theme
from studio.workstation import Workstation


class LoxiUpgrade(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LOXI_STUDIO_HOME", None)

    def test_profile_location(self):
        os.environ.pop("SOULX_STUDIO_HOME")
        with patch.object(Path, "home", return_value=self.root), patch.object(
            models.sys, "platform", "darwin"
        ):
            support = self.root / "Library/Application Support"
            self.assertEqual(models.home(), support / "Loxi Singer Studio")
            legacy = support / "SoulX Singer Studio"
            legacy.mkdir(parents=True)
            self.assertEqual(models.home(), legacy)
            for name in ("SOULX_STUDIO_HOME", "LOXI_STUDIO_HOME"):
                custom = self.root / name
                os.environ[name] = str(custom)
                self.assertEqual(models.home(), custom.resolve())

    def test_legacy_checksums_and_new_filenames(self):
        rows = []
        for suffix in local_release.PLATFORMS:
            file = self.root / f"SoulX-Singer-Studio-0.5.8-{suffix}"
            file.write_bytes(suffix.encode())
            rows.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}\n")
        (self.root / "SHA256SUMS").write_text("".join(rows), encoding="ascii")
        local_release.verify(self.root, "0.5.8")
        fresh = self.root / "new"
        for file in local_release.installers(fresh, "1.0.0"):
            self.assertTrue(file.name.startswith("Loxi-Singer-Studio-"))

    def test_assets(self):
        assets = Path(theme.__file__).parent / "assets"
        self.assertGreaterEqual(QImage(str(assets / "loxi.png")).width(), 1024)
        for suffix, header in (("ico", b"\x00\x00\x01\x00"), ("icns", b"icns")):
            with (assets / f"loxi.{suffix}").open("rb") as icon:
                self.assertEqual(icon.read(4), header)
        for arrow in ("up", "down"):
            self.assertFalse(QImage(f"loxi:chevron-{arrow}.png").isNull())

    def test_live_appearance_and_restart(self):
        app = QApplication.instance() or QApplication([])

        def close(window):
            self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
            window.saved = window.project.data()
            window.close()
            window.deleteLater()
            app.processEvents()

        w = Workstation()
        try:
            w.show()
            app.processEvents()
            self.assertFalse(theme.light())
            w.seek(940)
            w.roll.selection = {1, 3}
            project, roll = w.project, w.roll
            before = project.data()
            sizes = w.editor_split.sizes()

            def brightness():
                image = roll.viewport().grab().toImage()
                return image.pixelColor(image.width() - 12, 13).lightness()

            dark = brightness()
            w.appearance_group.actions()[1].trigger()
            app.processEvents()
            self.assertTrue(theme.light())
            self.assertGreater(brightness(), dark + 100)
            self.assertIs(w.project, project)
            self.assertIs(w.roll, roll)
            self.assertEqual(project.data(), before)
            self.assertEqual(w.editor_split.sizes(), sizes)
            self.assertEqual(roll.selection, {1, 3})
            self.assertEqual(roll.cursor_tick, 940)
        finally:
            close(w)

        w = Workstation()
        try:
            self.assertTrue(theme.light())
            self.assertEqual(w.appearance_group.checkedAction().data(), "light")
            w.appearance_group.actions()[0].trigger()
            self.assertFalse(theme.light())
        finally:
            close(w)
