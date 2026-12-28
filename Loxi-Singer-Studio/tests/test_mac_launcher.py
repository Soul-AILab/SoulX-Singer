"""The Mac app menu and language restart must use the same bundle executable."""
import json
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import build_portable, mac_sign, review_launchers
from studio import i18n


class MacLauncherTests(unittest.TestCase):
    def test_mac_qt_lock_and_resource_links(self):
        root = Path(__file__).resolve().parents[1]
        wheels = json.loads((root / "scripts/portable.lock.json").read_text())["mac"]
        versions = {item["name"].lower().split("-")[0]: item["name"].split("-")[1]
                    for item in wheels if item["name"].endswith(".whl")}
        self.assertEqual(versions["pyside6_essentials"], "6.9.3")
        self.assertEqual(versions["shiboken6"], versions["pyside6_essentials"])
        if sys.platform == "win32":
            return  # Creating symlinks requires developer mode on Windows.
        with tempfile.TemporaryDirectory() as folder:
            resources = Path(folder)
            qt = resources / "python/lib/python3.10/site-packages/PySide6/Qt/lib"
            framework = qt / "QtCore.framework"
            version = framework / "Versions/A"
            for parent in (framework, version):
                (parent / "Resources").mkdir(parents=True)
                (parent / "Resources/Info.plist").write_bytes(b"data")
            (version / "QtCore").touch()
            for _ in range(2):
                mac_sign.prepare_frameworks(resources)
            self.assertTrue((framework / "Resources").is_symlink())
            self.assertEqual((framework / "QtCore").resolve(), version / "QtCore")
            self.assertEqual((framework / "Resources/Info.plist").read_bytes(), b"data")

    def test_sign_after_bundle_is_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            app = Path(temp).resolve() / "Studio.app"
            seal = app / "Contents/_CodeSignature/CodeResources"
            seal.parent.mkdir(parents=True)
            with patch.object(sys, "platform", "darwin"), patch.object(mac_sign.subprocess, "run") as run:
                with self.assertRaises(RuntimeError):
                    mac_sign.sign(app)
                seal.write_text("test")
                mac_sign.sign(app)
                self.assertIn("--sign", run.call_args_list[-2].args[0])
                self.assertIn("--strict", run.call_args.args[0])
                self.assertIn("--deep", run.call_args.args[0])
                self.assertTrue(run.call_args.kwargs["check"])

    def test_menu_identity_and_language_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            app = root / "Loxi Singer Studio.app/Contents"
            app.mkdir(parents=True)
            with patch.object(build_portable.subprocess, "run") as compile:
                build_portable.install_mac_launcher(app)
            meta = plistlib.loads((app / "Info.plist").read_bytes())
            for key in ("CFBundleExecutable", "CFBundleDisplayName", "CFBundleName"):
                self.assertEqual(meta[key], "Loxi Singer Studio")
            doc, = meta["CFBundleDocumentTypes"]
            uti, = meta["UTExportedTypeDeclarations"]
            self.assertEqual(doc["LSItemContentTypes"], [uti["UTTypeIdentifier"]])
            self.assertEqual(doc["CFBundleTypeRole"], "Editor")
            self.assertEqual(uti["UTTypeTagSpecification"]["public.filename-extension"], ["sxstudio"])
            exe = app / "MacOS" / meta["CFBundleExecutable"]
            command = compile.call_args.args[0]
            self.assertEqual(command[command.index("-o") + 1], str(exe))
            self.assertIn("-lpython3.10", command)
            exe.touch()
            review_launchers.create("mac", root)
            self.assertIn(str(exe.relative_to(root)), (root / "Preview-A.command").read_text())

            project = root / "主唱 take 2.sxstudio"
            project.touch()
            with (
                patch.object(i18n, "__file__", str(app / "Resources/studio/i18n.py")),
                patch("PySide6.QtCore.QProcess") as process,
                patch.object(sys, "platform", "darwin"),
                patch.object(sys, "frozen", False, create=True),
            ):
                i18n.start_replacement(SimpleNamespace(file=project))
                process.return_value.setProgram.assert_called_once_with(str(exe))
                process.return_value.setArguments.assert_called_once_with([str(project)])
