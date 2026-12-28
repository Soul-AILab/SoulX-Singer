import hashlib
import io
import json
import sys
import os
import tempfile
import time
from threading import Event
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from studio import models
from studio.library import Installer, Library
from studio.workstation import Workstation


class FeatureInstalls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patches = [
            patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name, SOULX_STUDIO_HOME=tmp.name),
            patch.dict(models.CATALOG, self.fixtures()),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.app = QApplication.instance() or QApplication([])
        self.settings = {"paths": {}}
        self.save = Mock()
        self.lib = Library(self.settings, self.save, None)
        self.addCleanup(self.lib.close)

    def fixtures(self):
        # Exercise the download and SHA-256 checks with local files, not network mocks.
        catalog = {}
        for key, entry in models.CATALOG.items():
            files = []
            for spec in entry["files"]:
                data = (key + spec["name"]).encode()
                src = self.root / "source" / key / spec["name"]
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_bytes(data)
                files.append(
                    dict(
                        name=spec["name"],
                        url=src.as_uri(),
                        size=len(data),
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
            catalog[key] = dict(title=entry["title"], files=files)
        return catalog

    def install(self, kind):
        self.lib.install_buttons[kind].click()
        self.wait()

    def wait(self):
        end = time.monotonic() + 5
        while self.lib.tasks and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertFalse(self.lib.tasks)

    def test_shared_pitch_and_automatic_dependencies(self):
        self.assertEqual(
            set(self.lib.install_buttons), {"svs", "transcribe", "svc", "separate"}
        )
        self.install("svs")
        self.assertFalse((self.root / "models/asr").exists())
        self.install("transcribe")
        self.assertEqual(self.lib.install_buttons["svc"].text(), "补齐")
        self.assertEqual(models.missing_components("svc", {}), ["svc", "whisper"])
        with patch.object(models, "open_download", wraps=models.open_download) as fetch:
            self.install("svc")
            self.assertEqual(
                fetch.call_count, 1 + len(models.CATALOG["whisper"]["files"])
            )
        self.lib.settings["download_dereverb"] = True
        self.lib.settings["paths"]["dereverb"] = "/legacy/model"
        self.assertEqual(self.lib.selected("separate"), ["separate"])
        self.install("separate")
        self.assertNotIn("dereverb", models.CATALOG)
        self.assertFalse((self.root / "models/dereverb").exists())
        for key in models.CATALOG:
            self.assertTrue(models.model_files(key, {}))
        for button in self.lib.install_buttons.values():
            self.assertFalse(button.isEnabled())

    def test_select_languages_without_reinstalling_or_removing_shared_models(self):
        self.assertEqual(
            self.lib.selected("transcribe"), ["pitch", "rosvot", "asr", "parakeet"]
        )
        self.lib.languages["parakeet"].click()
        self.install("transcribe")
        self.assertFalse(self.lib.missing("transcribe"))
        self.assertEqual(models.missing_components("english", {}), ["parakeet"])
        self.lib.languages["parakeet"].click()
        self.assertEqual(self.lib.install_buttons["transcribe"].text(), "补齐")
        self.assertEqual(self.lib.missing("transcribe"), ["parakeet"])
        self.lib.languages["asr"].click()
        with patch.object(models, "open_download", wraps=models.open_download) as fetch:
            self.install("transcribe")
            self.assertEqual(fetch.call_count, 1)
        self.assertTrue(models.model_files("asr", {}))
        self.assertEqual(self.settings["lyric_downloads"], ["parakeet"])
        self.lib.languages["parakeet"].click()
        self.assertEqual(self.lib.selected("transcribe"), ["pitch", "rosvot", "parakeet"])

    def test_custom_location_and_stale_override(self):
        external = self.root / "source/pitch/rmvpe/rmvpe.pt"
        self.settings["paths"].update(pitch=str(external), whisper="/obsolete/weights")
        self.lib.refresh()
        self.install("svc")
        self.assertEqual(self.settings["paths"], {"pitch": str(external)})
        self.assertFalse((self.root / "models/pitch").exists())
        self.assertEqual(
            models.missing_components("transcribe", self.settings["paths"]),
            ["rosvot", "asr"],
        )
        self.assertTrue(self.save.called)

    def test_interrupted_multi_file_install_and_repair(self):
        real = models.open_download

        def fail_second_asr(url, timeout):
            if "tokens.json" in url:
                raise OSError("offline")
            return real(url, timeout)

        with patch.object(models, "open_download", side_effect=fail_second_asr):
            self.install("transcribe")
        self.assertIn("offline", self.lib.log.toPlainText())
        self.assertEqual(models.missing_components("transcribe", {}), ["asr"])
        self.assertEqual(
            models.download_bytes(["asr"]),
            sum(f["size"] for f in models.CATALOG["asr"]["files"][1:]),
        )
        self.install("transcribe")
        self.assertFalse(models.missing_components("transcribe", {}))
        path = Path(models.model_files("asr", {})[0])
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        self.lib.repair["transcribe"].trigger()
        self.wait()
        self.assertEqual(path.read_bytes(), original)

    def test_cancel_after_first_dependency_and_resume(self):
        entered = Event()
        unblock = Event()
        real = models.open_download

        def pause_asr(url, timeout):
            if "speech_seaco" in url and "model.pt" in url:
                entered.set()
                unblock.wait(3)
            return real(url, timeout)

        with patch.object(models, "open_download", side_effect=pause_asr):
            self.lib.install_buttons["transcribe"].click()
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(self.lib.install_buttons["svc"].isEnabled())
                self.lib.install_buttons["transcribe"].click()
            finally:
                unblock.set()
                self.wait()
        self.assertIn("已取消", self.lib.log.toPlainText())
        self.assertEqual(models.missing_components("transcribe", {}), ["asr"])
        self.install("transcribe")
        self.assertFalse(models.missing_components("transcribe", {}))

    def test_missing_model_guidance(self):
        w = Workstation()
        try:
            with self.assertRaisesRegex(ValueError, "自动标注.*歌声转录"):
                w.launch("transcribe", ["pitch", "rosvot", "asr"], for_reference=True)
            with self.assertRaisesRegex(ValueError, "换声"):
                w.launch("svc", ["svc", "pitch", "whisper"])
        finally:
            w.saved = w.project.data()
            w.close()

    def test_parallel_background_downloads_share_one_pitch_file(self):
        entered = Event()
        resume = Event()
        pitch_urls = []
        real = models.open_download

        def pause_pitch(url, timeout):
            if "/pitch/" in url:
                pitch_urls.append(url)
                entered.set()
                resume.wait(5)
            return real(url, timeout)

        self.lib.show()
        with patch.object(models, "open_download", side_effect=pause_pitch):
            self.lib.start("transcribe")
            try:
                self.assertTrue(entered.wait(3))
                self.lib.start("svc")
                self.lib.start("svs")
                self.lib.close()
                self.assertFalse(self.lib.isVisible())
                end = time.monotonic() + 4
                while "svs" in self.lib.tasks and time.monotonic() < end:
                    self.app.processEvents()
                    time.sleep(0.002)
                self.assertEqual(set(self.lib.tasks), {"transcribe", "svc"})
                self.assertFalse(self.lib.missing("svs"))
            finally:
                resume.set()
                self.wait()
        self.assertEqual(len(pitch_urls), 1)
        self.assertFalse(self.lib.missing("transcribe"))
        self.assertFalse(self.lib.missing("svc"))

    def check_svc(self, data, revision="a" * 40):
        repo = "Soul-AILab/SoulX-Singer"
        lfs = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        entry = dict(rfilename="model-svc-mf.pt", lfs=lfs, size=len(data))
        response = dict(id=repo, sha=revision, siblings=[entry])
        with patch.object(models, "open_download", return_value=io.BytesIO(json.dumps(response).encode())) as get:
            self.lib.check_svc.trigger()
            self.wait()
        self.assertEqual(get.call_count, 1)
        self.assertTrue(get.call_args.args[0].startswith("https://huggingface.co/api/"))

    def test_manual_svc_update_same_size_pinned_download_repair_and_rollback(self):
        self.settings["python"] = sys.executable
        self.install("svc")
        old = Path(models.model_files("svc", {})[0])
        original = old.read_bytes()
        with patch.object(models, "open_download") as network:
            self.lib.refresh()
            network.assert_not_called()
        self.check_svc(original)
        self.assertFalse(self.lib.install_buttons["svc"].isEnabled())
        self.assertIn("已是最新版本", self.lib.log.toPlainText())
        changed = b"x" * len(original)
        self.check_svc(changed)
        self.assertEqual(self.lib.install_buttons["svc"].text(), "更新模型")
        self.assertEqual(models.model_files("svc", {}), [str(old)])
        hosts = []

        def mirror_lag(url, timeout):
            hosts.append(url)
            return io.BytesIO(original if "hf-mirror" in url else changed)

        self.lib.source.setCurrentIndex(self.lib.source.findData("auto"))
        with patch.object(models, "open_download", mirror_lag), patch.object(
                Installer, "run_command", return_value=True) as verify:
            self.install("svc")
        self.assertEqual(len(hosts), 2)
        self.assertTrue(all(url.endswith("/resolve/" + "a" * 40 + "/model-svc-mf.pt") for url in hosts))
        new = Path(models.model_files("svc", {})[0])
        self.assertEqual(new.read_bytes(), changed)
        self.assertEqual(verify.call_args.args[0][-1], str(new))
        self.assertEqual(old.read_bytes(), original)
        self.assertTrue(self.lib.restore_svc.isVisible())
        self.check_svc(changed, "b" * 40)
        self.assertFalse(self.lib.install_buttons["svc"].isEnabled())
        new.write_bytes(original)
        hosts.clear()
        with patch.object(models, "open_download", mirror_lag):
            self.lib.repair["svc"].trigger()
            self.wait()
        self.assertIn("/resolve/" + "a" * 40, hosts[-1])
        self.assertEqual(new.read_bytes(), changed)
        with patch.object(models, "open_download") as network:
            self.lib.restore_svc.trigger()
            self.wait()
            network.assert_not_called()
        self.assertEqual(models.model_files("svc", {}), [str(old)])
        self.assertFalse(self.lib.restore_svc.isVisible())

    def test_svc_failed_and_cancelled_updates_leave_current_checkpoint_intact(self):
        self.settings["python"] = sys.executable
        self.install("svc")
        old = Path(models.model_files("svc", {})[0])
        changed = b"new and different size"
        self.check_svc(changed)
        for reply, compatible in ((b"y" * len(changed), True), (changed, False)):
            with patch.object(models, "open_download", side_effect=lambda *a, **kw: io.BytesIO(reply)), \
                    patch.object(Installer, "run_command", return_value=compatible) as verify:
                self.install("svc")
                self.assertEqual(verify.called, reply == changed)
            self.assertEqual(models.model_files("svc", {}), [str(old)])
        self.assertIn("无法验证换声模型兼容性", self.lib.log.toPlainText())

        def cancel(task, *args):
            task.cancel()
            return True

        with patch.object(Installer, "run_command", cancel):
            self.install("svc")
        self.assertEqual(models.model_files("svc", {}), [str(old)])
        with patch.object(Installer, "run_command", return_value=True), \
                patch("studio.library.atomic_json", side_effect=OSError("disk full")):
            self.install("svc")
        self.assertEqual(models.model_files("svc", {}), [str(old)])
        with patch.object(Installer, "run_command", return_value=True):
            self.install("svc")
        self.assertEqual(Path(models.model_files("svc", {})[0]).read_bytes(), changed)
        self.assertEqual(models.download_bytes(["svc"]), 0)
        self.assertTrue(models.meanflow("svc", {}))
        self.assertFalse(self.lib.missing("svc"))

    def test_svc_bad_metadata_and_custom_path(self):
        self.install("svc")
        old = models.model_files("svc", {})[0]
        self.check_svc(b"new", "../../main")
        self.assertIn("无法检查换声模型更新", self.lib.log.toPlainText())
        self.assertFalse(self.lib.install_buttons["svc"].isEnabled())
        self.check_svc(b"new")
        self.settings["paths"]["svc"] = old
        self.lib.refresh()
        self.assertFalse(self.lib.check_svc.isEnabled())
        self.assertFalse(self.lib.install_buttons["svc"].isEnabled())
        self.assertEqual(models.model_files("svc", self.settings["paths"]), [old])

    def test_svc_check_before_first_install_does_not_fetch_both_versions(self):
        self.settings["python"] = sys.executable
        payload = b"latest"
        self.check_svc(payload)
        self.assertEqual(self.lib.install_buttons["svc"].text(), "下载")
        real = models.open_download

        def fetch(url, timeout):
            if url.startswith("https://"):
                return io.BytesIO(payload)
            return real(url, timeout)

        with patch.object(models, "open_download", side_effect=fetch), \
                patch.object(Installer, "run_command", return_value=True):
            self.install("svc")
        self.assertFalse(self.lib.missing("svc"))
        self.assertFalse((self.root / "models/svc/model-svc-mf.pt").exists())
        self.assertEqual(Path(models.model_files("svc", {})[0]).read_bytes(), payload)
        self.lib.restore_svc.trigger()
        self.wait()
        self.assertEqual(Path(models.model_files("svc", {})[0]).name, "model-svc-mf.pt")

    def test_svc_previous_build_with_identical_filename_and_size(self):
        self.install("svc")
        self.settings["python"] = sys.executable
        original = Path(models.model_files("svc", {})[0])
        latest = original.read_bytes()
        legacy = b"z" * len(latest)
        original.write_bytes(legacy)
        self.check_svc(latest)
        self.assertEqual(self.lib.install_buttons["svc"].text(), "更新模型")
        with patch.object(models, "open_download", return_value=io.BytesIO(latest)), \
                patch.object(Installer, "run_command", return_value=True):
            self.install("svc")
        self.assertEqual(original.read_bytes(), legacy)
        self.assertEqual(Path(models.model_files("svc", {})[0]).read_bytes(), latest)
        self.check_svc(latest)
        self.assertFalse(self.lib.install_buttons["svc"].isEnabled())

    def change_folder(self, dest, *, move=True):
        dest.mkdir(exist_ok=True)
        with (patch("studio.library.QFileDialog.getExistingDirectory", return_value=str(dest)),
              patch("studio.library.QMessageBox") as question):
            dialog = question.return_value
            buttons = [object(), object(), object()]
            dialog.addButton.side_effect = buttons
            dialog.clickedButton.return_value = buttons[0 if move else 1]
            self.lib.location.button.click()
            if "move" in self.lib.tasks:
                self.assertFalse(self.lib.install_buttons["svc"].isEnabled())
            self.wait()
            return question.warning.called

    def test_relocate_managed_files_and_download_to_new_directory(self):
        self.install("svc")
        source = self.root / "models"
        other = source / "svc/notes.txt"
        other.write_text("keep")
        old = Path(models.model_files("svc", {})[0])
        custom = Path(models.model_files("pitch", {})[0])
        self.settings["paths"]["pitch"] = str(custom)
        dest = self.root / "另一个盘"
        self.assertFalse(self.change_folder(dest))
        self.assertFalse(old.exists())
        self.assertTrue(custom.exists())
        self.assertTrue(other.exists())
        self.assertEqual(models.missing_components("svc", self.settings["paths"]), [])
        self.install("svs")
        self.assertTrue(Path(models.model_files("svs", self.settings["paths"])[0]).is_relative_to(dest))
        self.assertFalse((source / "svs").exists())
        self.assertFalse(self.change_folder(source, move=False))
        self.assertTrue(self.lib.missing("svs"))
        self.assertTrue((dest / "svs").exists())

    def test_relocation_errors_never_discard_originals(self):
        self.install("svs")
        old = Path(models.model_files("svs", {})[0])
        dest = self.root / "another"
        target = dest / "svs" / old.name
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing")
        self.assertTrue(self.change_folder(dest))
        self.assertEqual(target.read_bytes(), b"existing")
        target.unlink()
        with patch.object(models, "file_digest", return_value="corrupt"):
            self.assertTrue(self.change_folder(dest))
        self.save.side_effect = OSError("settings locked")
        self.assertTrue(self.change_folder(dest))
        self.assertTrue(old.exists())
        self.assertFalse(target.exists())
        self.assertEqual(self.settings["paths"], {})

    def test_new_folder_and_cancel_during_move(self):
        dest = self.root / "new"
        self.assertFalse(self.change_folder(dest))
        self.install("svs")
        src = Path(models.model_files("svs", self.settings["paths"])[0])
        self.assertTrue(src.is_relative_to(dest))
        with patch("studio.model_storage.MoveModels.copy_files", lambda task: task.cancel()):
            self.assertFalse(self.change_folder(self.root / "other"))
        self.assertTrue(src.exists())
        self.assertEqual(models.model_root(self.settings["paths"]), dest)
