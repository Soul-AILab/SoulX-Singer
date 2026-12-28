"""Installer and device-selection tests use stubs, never a synthetic GPU result in production."""
import contextlib
import io
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from engine.worker import Engine
from studio import amd_wheels, models, profiles, runtime, setup, torch_download, windows_amd as amd
from studio.library import Installer, Library
from studio.welcome import Welcome


class WindowsAMD(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=folder.name)
        env.start()
        self.addCleanup(env.stop)

    def test_product_match_is_conservative(self):
        gpu = "AMD Radeon RX 9060 XT"
        self.assertEqual(amd.candidate(["AMD Radeon(TM) Graphics", gpu], ""), gpu)
        for label in ("RX 7900 XT", "RX 7700 XT", "RX 9070 GRE", "RX 7600", "RX 7800 XT"):
            self.assertTrue(amd.candidate(["AMD Radeon " + label], ""))
        for label in ("RX 6600", "RX 7900 XTX Mobile", "RX 7600 XT", "PRO W6800"):
            self.assertFalse(amd.candidate(["AMD Radeon " + label], ""))
        apu = "AMD Radeon(TM) 8060S Graphics"
        self.assertEqual(amd.candidate([apu], "AMD Ryzen AI Max+ 395 w/ Radeon"), apu)
        self.assertFalse(amd.candidate([], "AMD Ryzen AI Max+ 395"))
        self.assertFalse(amd.candidate([apu], "AMD Ryzen 7"))
        with patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"):
            with patch.object(sys, "getwindowsversion", return_value=SimpleNamespace(build=19045), create=True):
                self.assertFalse(amd.compatible_os())
                with self.assertRaises(ValueError):
                    setup.install_commands(amd.FLAVOR)
            with patch.object(sys, "getwindowsversion", return_value=SimpleNamespace(build=22631), create=True):
                self.assertTrue(amd.compatible_os())

    def test_ryzen_identification_and_multi_adapter(self):
        apu = "AMD Radeon(TM) 840M Graphics"
        self.assertEqual(amd.devices([apu], "AMD Ryzen AI 5 340"), {"gfx1152": apu})
        self.assertEqual(amd.devices([apu], "AMD Ryzen AI 5 PRO 435"), {"gfx1153": apu})
        self.assertFalse(amd.devices([apu], "AMD Ryzen AI 9 HX 370"))
        card = "AMD Radeon RX 7800 XT"
        self.assertEqual(list(amd.devices([apu, card, card], "AMD Ryzen AI 7 345")),
                         ["gfx1101", "gfx1152"])
        self.assertTrue(amd.devices(["AMD Radeon 780M"], "AMD Ryzen 7 260 w/ Radeon 780M"))
        self.assertFalse(amd.devices(["AMD Radeon 780M"], "AMD Ryzen 7 7840U"))

    def test_architecture_downloads_and_hybrid_deduplication(self):
        self.assertEqual(sum(map(len, amd.RADEON.values())), 24)
        self.assertEqual(len(amd.TARGETS), 10)
        all_files = set()
        for target in amd.TARGETS:
            files = amd_wheels.select((target,))
            self.assertEqual(len(files), 11)
            self.assertEqual(sum("_device_" + target + "-" in n for n in files), 3)
            self.assertIn("torch[device-" + target + "]==2.14.0+rocm10.1.0",
                          amd_wheels.requirements((target,)))
            self.assertLess(sum(size for size, _ in files.values()), 1_620_000_000)
            all_files.update(files)
        self.assertEqual(all_files, set(amd_wheels.FILES))
        self.assertEqual(len(amd_wheels.select(["gfx1101", "gfx1103"])), 14)
        self.assertEqual(len(amd_wheels.select(["gfx1101", "gfx1151"])), 15)
        for targets in [(), ["gfx9999"]]:
            with self.assertRaises(ValueError):
                amd_wheels.select(targets)
        with patch.object(amd, "adapters", return_value=[]), patch.object(amd, "processor", return_value=""), \
                patch.object(Installer, "run_command") as run:
            with self.assertRaises(RuntimeError):
                Installer("runtime", amd.FLAVOR).prepare()
            run.assert_not_called()

    def test_installer_is_isolated_and_uses_only_amd_artifacts(self):
        with patch.object(sys, "platform", "win32"), patch.object(amd, "compatible_os", return_value=True):
            venv, _, deps, verify = setup.install_commands(amd.FLAVOR)
            self.assertIn("3.12", venv)
            self.assertIn("--managed-python", venv)
            self.assertIn("UV_PYTHON_INSTALL_MIRROR", list(setup.channels(venv, True))[0][1])
            self.assertEqual(Path(verify[0]), models.managed_python(amd.FLAVOR))
            self.assertNotEqual(Path(verify[0]), models.managed_python())
            self.assertIn("torch==2.14.0+rocm10.1.0", deps)
            compile(verify[-1], "check", "exec")
            self.assertIn("torch.fft.rfft", verify[-1])
            self.assertIn("x @ x", verify[-1])
            self.assertIn("Expected PyTorch with ROCm", verify[-1])
            files = amd_wheels.FILES
            self.assertEqual(len(files), 40)
            for name, (size, digest) in files.items():
                self.assertGreater(size, 0)
                self.assertRegex(digest, "^[a-f0-9]{64}$")
                urls = torch_download.sources(amd.FLAVOR, name, True)
                self.assertEqual(len(urls), 1)
                self.assertTrue(urls[0].startswith("https://stable.repo.amd.com/rocm/whl-next/"))
                self.assertNotIn("cp310", name)

    def test_welcome_and_library_share_recommendation(self):
        with patch.object(sys, "platform", "win32"), patch.object(amd, "compatible_os", return_value=True):
            window = QWidget()
            window.settings = {"paths": {}}
            window.worker = SimpleNamespace(busy=False)
            lib = Library(window.settings, lambda: None, window)
            window.model_library = lambda: lib
            welcome = Welcome(window)
            lib.recommend({"backend": "cpu", "amd_adapter": "AMD Radeon RX 6600"})
            self.assertEqual(welcome.backend.currentData(), "cpu")
            self.assertIn("6600", welcome.amd_hint.text())
            card = "AMD Radeon RX 9070"
            hw = {"backend": "cpu", "amd_candidate": card, "amd_adapter": card}
            hw["amd_targets"] = ("gfx1201",)
            lib.recommend(dict(hw, amd_needs_update=True))
            self.assertEqual(welcome.backend.currentData(), "cpu")
            self.assertIn("25H2", welcome.amd_hint.text())
            lib.recommend(hw)
            self.assertEqual(welcome.backend.currentData(), amd.FLAVOR)
            self.assertIn("10.1.0", welcome.backend.currentText())
            self.assertIn("1.55 GB", welcome.amd_hint.text())
            self.assertIn(card, welcome.amd_hint.text())
            lib.recommend(dict(hw, backend="cuda", driver="576.02"))
            self.assertEqual(lib.backend.currentData(), "cu128")
            lib.recommend(dict(hw, backend="cuda", rocm=True))
            self.assertEqual(lib.backend.currentData(), amd.FLAVOR)
            lib.backend_chosen(0)
            lib.recommend(hw)
            self.assertEqual(welcome.backend.currentData(), "cpu")
            self.assertTrue(welcome.amd_hint.isHidden())
            welcome.close()
            window.close()

    def test_failed_hip_probe_keeps_old_runtime_and_success_activates_fp16(self):
        old = models.managed_python()
        amd_exe = models.managed_python(amd.FLAVOR)
        for path in (old, amd_exe):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        settings = {"python": str(old), "paths": {}, "device": "cpu"}
        def save():
            (self.root / "settings.json").write_text(json.dumps(settings), encoding="utf8")
        save()
        output = []
        calls = []
        def run(task, cmd, env, report):
            calls.append(cmd)
            if cmd[1] == "-c" and output:
                report("LOXI_HIP " + json.dumps(output))
            return True
        def wait(lib):
            for _ in range(600):
                if not lib.tasks:
                    return
                QTest.qWait(10)
            self.fail("installer did not finish")
        files = [self.root / key for key in amd_wheels.select(("gfx1201",))]
        with patch.object(sys, "platform", "win32"), patch.object(amd, "compatible_os", return_value=True), \
                patch("studio.library.download_wheels", return_value=files), patch.object(Installer, "run_command", run):
            panel = Library(settings, save, None)
            panel.recommend(dict(backend="cpu", amd_candidate="AMD Radeon RX 9070", amd_targets=("gfx1201",)))
            panel.backend_chosen(panel.backend.findData(amd.FLAVOR))
            panel.start("runtime")
            wait(panel)
            self.assertTrue(panel.runtime_error)
            self.assertEqual(models.inference_python(settings), str(old))
            self.assertFalse(models.incomplete_runtime(old))
            self.assertTrue(models.incomplete_runtime(amd_exe))
            self.assertIsNone(runtime.verified_rocm())
            for cmd in calls[1:3]:
                self.assertTrue(all(str(path) in cmd for path in files))
                self.assertIn("torch[device-gfx1201]==2.14.0+rocm10.1.0", cmd)
                self.assertNotIn("https://download.pytorch.org/whl/cu128", cmd)
            output.extend(["AMD Radeon RX 9070", "7.16.26385", 8 << 30, 16 << 30])
            panel.start("runtime")
            wait(panel)
            self.assertFalse(panel.runtime_error)
            self.assertEqual(settings["device"], "auto")
            self.assertEqual(models.inference_python(settings), str(amd_exe))
            self.assertFalse(models.incomplete_runtime(amd_exe))
            self.assertEqual(runtime.verified_rocm(), (output[0], "HIP 7.16.26385", 8192, 16384))
            opts = profiles.svs_options(dict(backend="cuda", rocm=True, free=8192), settings)
            self.assertEqual(opts, {"device": "auto", "mps_fp16": False})
            settings["python"] = str(old)
            save()
            self.assertIsNone(runtime.verified_rocm())
            panel.close()

    def test_upgrade_from_721_preserves_previous_interpreter_and_marker(self):
        old = self.root / "runtime-rocm-7.2.1/Scripts/python.exe"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")
        previous = dict(python=str(old), paths={}, rocm_python=str(old),
                        rocm=["Radeon", "7.2.1", 4096, 8192], benchmark={"old": True})
        new = models.managed_python(amd.FLAVOR)
        self.assertIn("runtime-rocm-10.1.0", new.parts)
        self.assertNotEqual(models.runtime_marker(old), models.runtime_marker(new))
        with patch.object(sys, "platform", "win32"), patch.object(amd, "compatible_os", return_value=True), \
                patch("studio.library.download_wheels", return_value=[]), \
                patch.object(Installer, "run_command", return_value=True):
            panel = Library(previous, lambda: None, None)
            panel.recommend(dict(backend="cuda", rocm=True, amd_candidate="RX 7800 XT", amd_targets=("gfx1101",)))
            self.assertTrue(panel.legacy_amd())
            panel.start("runtime")
            self.assertTrue(panel.tasks["runtime"].wait(5000))
            self.app.processEvents()
            self.assertTrue(panel.runtime_error)
            self.assertEqual(models.inference_python(previous), str(old))
            self.assertFalse(models.incomplete_runtime(old))
            self.assertTrue(models.incomplete_runtime(new))
            self.assertEqual(old.read_bytes(), b"old")
            panel.close()

    def test_windows_probe_checks_rocm_separately_from_hip(self):
        # The official torch wheel reports HIP 7.16.26385 and ROCm 10.1.0.
        with patch.object(amd, "compatible_os", return_value=True), patch.object(sys, "platform", "win32"):
            probe = setup.install_commands(amd.FLAVOR, targets=("gfx1101",))[-1][-1]
            for case in ("torch", "audio", "vision", "rocm", "hip", "card", "fp16", "fft", "pass"):
                torch = Mock()
                torch.__version__ = "2.14.0" if case == "torch" else amd_wheels.TORCH
                torch.version.rocm = "7.2.1" if case == "rocm" else "10.1.0"
                torch.version.hip = None if case == "hip" else "7.16.26385"
                torch.cuda.is_available.return_value = case != "card"
                torch.cuda.get_device_name.return_value = "RX 7800 XT"
                torch.cuda.mem_get_info.return_value = (4096, 8192)
                torch.isfinite.return_value.all.return_value.item.return_value = case != "fft"
                tensor = torch.ones.return_value = MagicMock()
                (tensor @ tensor)[0, 0].item.return_value = 0 if case == "fp16" else 8
                packages = {"torchvision": amd_wheels.VISION, "torchaudio": amd_wheels.AUDIO}
                if case in ("audio", "vision"):
                    packages["torch" + case] = "wrong"
                modules = {m: Mock() for m in "torchaudio transformers soundfile funasr psutil torchvision diffusers librosa cli".split()}
                out = io.StringIO()
                with self.subTest(case=case), patch.dict(sys.modules, torch=torch, **modules), \
                        patch.object(sys, "path", sys.path.copy()), contextlib.redirect_stdout(out), \
                        patch.object(metadata, "version", side_effect=packages.__getitem__):
                    if case == "pass":
                        exec(probe, {})
                        self.assertIn('LOXI_HIP ["RX 7800 XT", "7.16.26385", 4096, 8192]', out.getvalue())
                    else:
                        with self.assertRaises(RuntimeError):
                            exec(probe, {})
                        self.assertNotIn("LOXI_HIP", out.getvalue())

    def test_hip_worker_disables_nvidia_only_options_even_before_probe(self):
        torch = SimpleNamespace(set_num_threads=Mock(), version=SimpleNamespace(hip="7.16.26385"))
        engine = Engine()
        engine.render = Mock(return_value={})
        with patch.dict(sys.modules, torch=torch):
            engine.run(dict(device="cuda", kind="svs", output=str(self.root),
                            accelerated=True, weight_int8=True, retry_weight_int8=True))
        job = engine.render.call_args.args[0]
        self.assertEqual(job["device"], "cuda")
        self.assertFalse(job["accelerated"] or job["weight_int8"] or job["retry_weight_int8"])
