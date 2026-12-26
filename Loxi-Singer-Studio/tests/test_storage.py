import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from studio import jobs, models
from studio.library import Installer
from studio.inference_env import inference_env
from studio.score import atomic_json


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.bad = self.root / "not-a-directory"
        self.bad.touch()
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=str(self.root), NUMBA_CACHE_DIR=str(self.bad))
        env.start()
        self.addCleanup(env.stop)

    def test_cache_isolation_does_not_change_parent_or_use_valid_overrides(self):
        custom = self.root / "custom"
        custom.mkdir()
        keys = ("NUMBA_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME",
                "CUDA_CACHE_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "MIOPEN_USER_DB_PATH",
                "TMP", "TEMP", "TMPDIR", "JOBLIB_TEMP_FOLDER", "UV_CACHE_DIR")
        removed = ("LIBROSA_CACHE_DIR", "LIBROSA_CACHE_LEVEL", "HF_XET_CACHE", "HF_ASSETS_CACHE",
                   "PYTORCH_PRETRAINED_BERT_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                   "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE", "PYTHONPYCACHEPREFIX", "PYTHONPATH")
        base = dict.fromkeys(keys + removed, str(custom))
        base["HTTPS_PROXY"] = "http://localhost:1234"
        with patch.dict(os.environ, base):
            child = inference_env()
            self.assertEqual(child["HTTPS_PROXY"], base["HTTPS_PROXY"])
            self.assertEqual(child["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertTrue(all(k not in child for k in removed))
            for key in keys:
                folder = Path(child[key])
                self.assertTrue(folder.is_dir() and folder.is_relative_to(self.root))
                self.assertNotEqual(folder, custom)
            self.assertTrue(all(os.environ[k] == v for k, v in base.items()))
            self.assertFalse(list(custom.iterdir()))

    def test_bad_hub_or_unwritable_profile(self):
        hub = self.root / "cache/hf/hub"
        hub.mkdir(parents=True)
        (hub / "version.txt").mkdir()
        child = inference_env()
        self.assertEqual(Path(child["HF_HUB_CACHE"]), self.root / "fallback/cache/hf/hub")
        self.assertEqual(Path(child["NUMBA_CACHE_DIR"]), self.root / "fallback/numba-cache")
        with patch.object(models, "writable_folder", side_effect=PermissionError()) as probe:
            worker = jobs.Worker()
            with self.assertRaisesRegex(OSError, "缓存目录不可写"):
                worker.submit(sys.executable, {"kind": "svs"})
            self.assertEqual(probe.call_count, 2)
            self.assertIsNone(worker.proc)
            self.assertFalse(worker.busy)

    def test_model_location_independent_of_cache(self):
        custom = self.root / "external"
        inference_env()
        self.assertEqual(models.model_root(), self.root / "models")
        self.assertEqual(models.model_root({"_root": str(custom)}), custom)
        self.assertFalse(custom.exists())

    def test_worker_injects_cache_and_reports_stalled_phase(self):
        worker = jobs.Worker()
        self.addCleanup(worker.stop)
        progress, results, errors = [], [], []
        worker.progress.connect(progress.append)
        worker.finished.connect(results.append)
        worker.failed.connect(errors.append)
        (self.root / "worker.py").write_text(
            'import json,os,sys,time\n'
            'sys.stdin.readline()\n'
            'print(json.dumps(dict(stage="start",loading="dependencies")))\n'
            'time.sleep(0.12)\n'
            'print(json.dumps(dict(seconds=1,result=dict(folder=os.environ["NUMBA_CACHE_DIR"]))))\n')
        worker.loading.setInterval(30)
        with patch.object(jobs, "ENGINE", self.root):
            worker.submit(sys.executable, {"kind": "svs"})
            for _ in range(500):
                if errors or results:
                    break
                QTest.qWait(10)
        self.assertFalse(errors)
        self.assertEqual(results[0]["folder"], str(self.root / "numba-cache"))
        self.assertFalse(worker.loading.isActive())
        self.assertTrue(any("60" in line for line in progress))
        self.assertIn("phase=dependencies", (self.root / "diagnostics.log").read_text())

    def test_runtime_validation_uses_same_cache(self):
        installer = Installer("runtime", python=sys.executable)
        with patch.object(installer, "run_command", return_value=True) as run:
            installer.install_stages([[sys.executable, "-c", "pass"]], ["test"], print)
            env = run.call_args.args[1]
            expected = inference_env()
            for key in ("NUMBA_CACHE_DIR", "HF_HUB_CACHE", "TORCH_HOME", "TMPDIR", "UV_CACHE_DIR"):
                self.assertEqual(env[key], expected[key])

    def test_no_retry_or_overwrite_on_permission_error(self):
        path = self.root / "current.sxstudio"
        path.write_bytes(b"original")
        with patch("studio.files.os.open", side_effect=PermissionError()) as create:
            with self.assertRaises(PermissionError):
                atomic_json(path, {"value": True})
            create.assert_called_once()
        self.assertEqual(path.read_bytes(), b"original")
