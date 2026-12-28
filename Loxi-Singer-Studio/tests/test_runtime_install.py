import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from studio import models, setup, torch_download
from studio.library import Installer, Library


class RuntimeInstall(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_windows_installer_copies_without_changing_parent(self):
        with patch.object(sys, "platform", "win32"), patch.dict(os.environ, UV_LINK_MODE="hardlink"):
            self.assertEqual(setup.installer_env()["UV_LINK_MODE"], "copy")
            self.assertEqual(os.environ["UV_LINK_MODE"], "hardlink")

    def test_driver_plan(self):
        for platform, minimum, legacy, modern in [
            ("win32", "452.39", "570.64", "570.65"),
            ("linux", "450.80.02", "570.25.9", "570.26"),
        ]:
            with patch.object(sys, "platform", platform):
                for old in (None, "N/A", "450.10", ""):
                    self.assertEqual(setup.cuda_flavor(old), "cpu")
                for version in (minimum, legacy, "516.59"):
                    self.assertEqual(setup.cuda_flavor(version), "cu118")
                self.assertEqual(setup.cuda_flavor(modern), "cu128")
                for flavor, version in (("cu118", "2.7.1"), ("cu128", "2.8.0"), ("cpu", "2.8.0")):
                    _, torch, _, verify = setup.install_commands(flavor)
                    self.assertIn(f"torch=={version}+{flavor}", torch)
                    self.assertIn(f"torchaudio=={version}+{flavor}", torch)
                    self.assertEqual("torch.cuda.is_available()" in verify[-1], flavor != "cpu")
                self.assertNotIn("11.8", setup.install_commands("cu118", external=True)[-1][-1])

    def test_offline_python_and_automatic_mirror_fallback(self):
        exe = self.root / "python.exe"
        exe.touch()
        with patch.object(sys, "executable", str(self.root / "pythonw.exe")), patch.object(
            sys, "version_info", (3, 10, 11)
        ):
            venv = setup.install_commands()[0]
        self.assertIn(str(exe), venv)
        self.assertNotIn("--managed-python", venv)
        self.assertEqual(list(setup.channels(venv, True)), [(venv, {})])
        with patch.object(sys, "frozen", True, create=True):
            cmd = setup.install_commands()[0]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(list(setup.channels(cmd, True))[0][1]["UV_PYTHON_INSTALL_MIRROR"], setup.PYTHON_MIRROR)
            self.assertEqual(list(setup.channels(cmd, False)), [(cmd, {})])
            self.assertGreater(int(setup.installer_env()["UV_HTTP_TIMEOUT"]), 30)
        cmd = setup.install_commands()[2]
        self.assertEqual([a[-1] for a, _ in setup.channels(cmd, True)], [setup.MIRROR, setup.PYPI])
        self.assertEqual([a[-1] for a, _ in setup.channels(cmd, False)], [setup.PYPI])

    def test_ui_recommend_preserves_manual_and_log(self):
        app = QApplication.instance() or QApplication([])
        (self.root / ".runtime-installing").touch()
        (self.root / "runtime-install.log").write_text("line1\ntimeout")
        with patch.object(sys, "platform", "win32"):
            panel = Library({"paths": {}}, lambda: None, None)
            self.assertIn("timeout", panel.log.toPlainText())
            panel.recommend({"backend": "cuda", "driver": "516.59"})
            self.assertEqual(panel.backend.currentData(), "cu118")
            panel.recommend({"backend": "cuda", "driver": "576.02"})
            self.assertEqual(panel.backend.currentData(), "cu128")
            panel.backend_chosen(0)
            panel.recommend({"backend": "cuda", "driver": "516.59"})
            self.assertEqual(panel.backend.currentData(), "cpu")
            panel.channel.setCurrentIndex(1)
            self.assertEqual(panel.settings["runtime_source"], "official")
            panel.close()
            app.processEvents()

    def test_verify_failure_keeps_marker_and_scrubs_logs(self):
        installer = Installer("runtime", "cu118")
        def command(cmd, env, report):
            report("https://user:secret@site.test/package?token=secret")
            return cmd[1] != "-c" and setup.MIRROR not in cmd
        with patch.object(installer, "run_command", command), patch.object(
            sys, "platform", "linux"
        ):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                installer.prepare()
        log = (self.root / "runtime-install.log").read_text()
        self.assertTrue(models.incomplete_runtime(models.managed_python()))
        self.assertNotIn("secret", log)
        self.assertIn(setup.PYPI, log)
        self.assertIn("NVIDIA", log)

    def test_resume_torch_mirror_error_and_cache_reuse(self):
        first, tail = b"a" * (8 * 1024 * 1024), b"tail"
        digest = hashlib.sha256(first + tail).hexdigest()
        folder = self.root / "wheel-cache" / (".parts-" + digest)
        folder.mkdir(parents=True)
        (folder / "0").write_bytes(first)
        n = len(first + tail)
        spec = {"torch": (n, digest)}
        requests = []
        def fake(req, timeout):
            requests.append(req.full_url)
            self.assertEqual(req.headers["Range"], f"bytes={len(first)}-{n-1}")
            if len(requests) == 1:
                raise OSError("timeout")
            stream = io.BytesIO(tail)
            stream.headers = {"Content-Range": f"bytes {len(first)}-{n-1}/{n}"}
            return stream
        with patch.dict(torch_download.WHEELS, cu118=spec), patch.object(models, "open_download", fake):
            for _ in range(2):
                files = torch_download.download_wheels("cu118", True, lambda *_: None, lambda: None, lambda _: None)
        self.assertEqual(files[0].read_bytes(), first + tail)
        self.assertEqual(len(requests), 2)
        self.assertNotEqual(requests[0].split("/")[2], requests[1].split("/")[2])
        self.assertFalse(folder.exists())

    def test_tampered_wheel_cannot_be_installed(self):
        def fake(req, timeout):
            stream = io.BytesIO(b"bad")
            stream.headers = {"Content-Range": "bytes 0-2/3"}
            return stream
        spec = {"torch": (3, hashlib.sha256(b"abc").hexdigest())}
        with patch.dict(torch_download.WHEELS, cpu=spec), patch.object(models, "open_download", fake):
            with self.assertRaises(models.IntegrityError):
                torch_download.download_wheels("cpu", True, lambda *_: None, lambda: None, lambda _: None)
        self.assertFalse(list((self.root / "wheel-cache").glob("*.whl")))


class WindowsRetry(unittest.TestCase):
    def setUp(self):
        self.job = Installer("runtime")
        self.cmd = ["uv.exe", "pip", "install", "--python", "D:/runtime/python.exe", "-r", "requirements.txt"]
        self.log = []
        self.calls = []
        self.repairs = set()

    def run_stage(self, outcomes):
        def run(args, env, report):
            self.calls.append(args)
            lines = outcomes.pop(0)
            for line in lines:
                report(line)
            return not lines
        with patch.object(sys, "platform", "win32"), patch.object(self.job, "run_command", run):
            return self.job.run_stage(self.cmd, {"UV_CACHE_DIR": "D:/cache"}, self.log.append, self.repairs)

    def test_access_denied_repairs_incomplete_wheel(self):
        error = ["error: Failed to install: diffusers-0.36.0-py3-none-any.whl (diffusers==0.36.0)",
                 "  Caused by: 拒绝访问。 (os error -2147024891)"]
        with patch.object(self.job.stopped, "wait") as wait:
            self.assertTrue(self.run_stage([error, []]))
        wait.assert_called_once_with(1)
        self.assertEqual(self.calls, [self.cmd, self.cmd + ["--reinstall-package", "diffusers"]])
        self.assertIn("uv cache: D:/cache", self.log)

    def test_contention_is_bounded_and_cancellable(self):
        error = ["File in use (os error 32)"]
        with patch.object(self.job.stopped, "wait") as wait:
            with self.assertRaises(RuntimeError):
                self.run_stage([error] * 3)
            self.assertEqual([c.args for c in wait.call_args_list], [(1,), (3,)])
            wait.side_effect = lambda _: self.job.cancel()
            with self.assertRaises(InterruptedError):
                self.run_stage([error])
        self.assertEqual(len(self.calls), 4)

    def test_network_and_disk_full_do_not_trigger_file_retries(self):
        for msg in ["timed out", "Disk full (os error 112)", "server (os error 503)"]:
            self.assertFalse(self.run_stage([[msg]]))
        self.assertEqual(len(self.calls), 3)

    def test_repair_survives_index_fallback(self):
        with patch.object(self.job.stopped, "wait"):
            self.assertFalse(self.run_stage([["Failed to install: foo_bar-1-py3-none-any.whl", "[WinError 5]"],
                                             ["network unavailable"]]))
            self.assertTrue(self.run_stage([[]]))
        self.assertEqual(self.calls[-1][-2:], ["--reinstall-package", "foo_bar"])
