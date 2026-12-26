import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from studio import profiles, runtime
from studio.benchmark import BenchmarkDialog
from studio.workstation import Workstation


GPU = dict(
    backend="cuda", chip="GPU", memory=16, available=10500, free=7500, total=8000
)
MAC = dict(backend="mps", chip="M3", memory=16, available=10500, free=0, total=0)


def sample(warm=1, gpu=2080):
    return dict(
        warm=warm,
        load=2,
        cold=4,
        runs=[warm + 0.1, warm, warm - 0.1],
        rss=6500,
        gpu=gpu,
        recommended=0,
    )


class Policy(unittest.TestCase):
    @patch("studio.profiles.meanflow", new=lambda *_: False)
    def test_nvidia_memory_bands_and_unavailable(self):
        for free, key in [
            (9000, "full"),
            (5120, "full"),
            (4096, "cpu"),
            (2900, "cpu"),
            (2400, "cpu"),
        ]:
            p, _ = profiles.resolve(dict(GPU, free=free), {})
            self.assertEqual(p.key, key)
        self.assertEqual(
            profiles.svs_options(dict(GPU, free=1600), {})["device"], "cpu"
        )
        self.assertEqual(
            profiles.resolve(dict(MAC, available=None), {})[0].key, "single"
        )
        self.assertEqual(
            profiles.resolve(dict(MAC, available=7250), {})[0].key, "single"
        )

    def test_estimate_filters_errors_and_reserves_headroom(self):
        rows = dict(
            fast=sample(0.33),
            w8fast=sample(0.4, 1650),
            w8=sample(float("nan")),
            standard=sample(0.6),
        )
        self.assertEqual(profiles.recommend(GPU, rows).key, "standard")
        self.assertIsNone(profiles.recommend(dict(GPU, free=3000), rows))
        self.assertIsNone(profiles.recommend(dict(GPU, free=2400), rows))
        self.assertIsNone(profiles.recommend(dict(GPU, available=4000), rows))
        self.assertIsNone(profiles.recommend(GPU, {"fast": {"warm": 0.1}}))
        rows["w8fast"] = sample(0.35, 1650)
        self.assertEqual(profiles.recommend(GPU, rows).key, "standard")
        self.assertFalse(profiles.valid(dict(sample(), runs=[])))
        self.assertIsNone(
            profiles.recommend(MAC, dict(mixed=dict(sample(), recommended=2000)))
        )

    def test_mac_fp16_requires_manual_selection_even_after_measurement(self):
        settings = dict(device="auto")
        settings["benchmark"] = dict(
            identity=profiles.identity(MAC, settings),
            rows=dict(batch=sample(1), single=sample(3), mixed=sample(2)),
        )
        self.assertEqual(profiles.resolve(MAC, settings)[1], "实测")
        opts = profiles.svs_options(MAC, settings)
        self.assertFalse(opts["mps_fp16"])
        settings.update(device="mps", mps_fp16=True)
        self.assertTrue(profiles.svs_options(MAC, settings)["mps_fp16"])
        with patch.object(profiles, "meanflow", return_value=False):
            self.assertFalse(profiles.svs_options(MAC, settings)["mps_fp16"])

    def test_apple_precision_sent_only_for_each_eligible_singer(self):
        from types import SimpleNamespace
        from studio.window import Window

        settings = dict(device="mps", mps_fp16=True, paths={})
        window = SimpleNamespace(settings=settings, hardware=MAC, worker=Mock(retention=0))
        with patch("studio.window.model_files", return_value=["model"]), \
                patch("studio.window.inference_python", return_value="python"), \
                patch("studio.profiles.meanflow", side_effect=lambda k, p: k in eligible), \
                patch("studio.runtime.meanflow", side_effect=lambda k, p: k in eligible):
            for eligible in ({"svs", "svc"}, {"svc"}, {"svs"}, set()):
                self.assertEqual(profiles.manual(settings).key == "mixed", bool(eligible))
                for kind in ("svs", "svc", "transcribe", "separate"):
                    job = Window.submit_job(window, kind, [kind], output="unused")
                    self.assertEqual(job.get("mps_fp16", False), kind in eligible)
            eligible = {"svs", "svc"}
            for device in ("auto", "cpu", "cuda"):
                settings["device"] = device
                for kind in eligible:
                    job = Window.submit_job(window, kind, [kind], output="unused")
                    self.assertFalse(job.get("mps_fp16"))

    def test_apple_svc_worker_checks_actual_checkpoint(self):
        from types import SimpleNamespace
        from engine.worker import Engine

        engine = Engine()
        engine.config = Mock()
        stages = Mock()
        stages.pitch_analysis.return_value = ["prompt", "target"]
        cli = Mock()
        with patch.dict(sys.modules, {"stages": stages, "cli.inference_svc": cli}):
            for mf in (True, False):
                engine.component = Mock(return_value=SimpleNamespace(use_fp16=False, meanflow=mf))
                job = dict(device="mps", mps_fp16=True, reference="ref", source="src", shift=12)
                result = engine.convert(job, Path("unused"), False)
                args = cli.process.call_args.args[0]
                self.assertEqual((args.mps_fp16, args.use_fp16, args.pitch_shift), (mf, False, 12))
                self.assertEqual(result["mps_fp16"], mf)

    def test_mps_svc_retry_is_independent_and_keeps_shift(self):
        from engine.worker import Engine

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=Mock()):
            engine = Engine()
            engine.unload = Mock()
            engine.convert = Mock(side_effect=[RuntimeError("unsupported op"), {}, {}, {}])
            engine.render = Mock(return_value={})
            job = dict(kind="svc", device="mps", mps_fp16=True, output=tmp, shift=12)
            engine.run(job)
            engine.run(job)
            engine.run(dict(job, kind="svs"))
            engine.run(dict(job, meanflow=False))
            calls = [c.args[0] for c in engine.convert.call_args_list]
            self.assertEqual([j["mps_fp16"] for j in calls], [True, False, False, False])
            self.assertEqual([j["precision_fallback"] for j in calls], [False, True, True, False])
            self.assertTrue(all(j["device"] == "mps" and j["shift"] == 12 for j in calls))
            self.assertTrue(engine.render.call_args.args[0]["mps_fp16"])

    def test_migrate_legacy_modes_and_measurements(self):
        for device, key in [("cuda", "standard"), ("cpu", "cpu"), ("auto", "standard")]:
            settings = dict(device=device, cpu_int8=True, accelerated=True, weight_int8=True,
                            benchmark={"identity": [3], "rows": {"cpu8": sample(.25)}},
                            paths={}, language="en")
            self.assertEqual(profiles.resolve(GPU, settings)[0].key, key)
            profiles.migrate(settings)
            self.assertEqual(settings, dict(device=device, paths={}, language="en"))
            self.assertEqual(profiles.resolve(GPU, settings)[0].key, key)

    def test_auto_oom_retries_cpu_without_quantization(self):
        from types import SimpleNamespace
        from engine.worker import Engine

        class OOM(RuntimeError):
            pass

        torch = SimpleNamespace(
            set_num_threads=Mock(), cuda=SimpleNamespace(OutOfMemoryError=OOM)
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, torch=torch),
            patch("engine.worker.device_for", return_value="cuda"),
        ):
            e = Engine()
            e.unload = Mock()
            e.render = Mock(side_effect=[OOM(), dict(audio="ok")])
            opts = dict(profiles.svs_options(GPU, {}), retry_weight_int8=True, weight_int8=True, accelerated=True)
            self.assertEqual(
                e.run(dict(opts, kind="svs", output=tmp))["fallback_device"], "cpu"
            )
            self.assertEqual(
                [
                    (c.args[0]["device"], c.args[0]["weight_int8"])
                    for c in e.render.call_args_list
                ],
                [("cuda", False), ("cpu", False)],
            )
            self.assertEqual(e.unload.call_count, 1)

    @patch("studio.profiles.meanflow", new=lambda *_: False)
    def test_previous_measurement_overrides_optimistic_memory_estimate(self):
        settings = {"benchmark": dict(
            identity=profiles.identity(GPU, {}), rows={"full": sample(0.25, 3500)}
        )}
        busy = dict(GPU, free=4100)
        self.assertEqual(profiles.resolve(busy, settings)[0].key, "cpu")
        self.assertIn("余量不足", runtime.estimate(busy, settings))
        self.assertEqual(profiles.resolve(GPU, settings)[0].key, "full")

    def test_svc_oom_retries_only_auto_and_keeps_shift(self):
        from types import SimpleNamespace
        from engine.worker import Engine

        class OOM(RuntimeError):
            pass

        torch = SimpleNamespace(set_num_threads=Mock(), cuda=SimpleNamespace(OutOfMemoryError=OOM))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=torch), \
                patch("engine.worker.device_for", return_value="cuda"):
            job = dict(kind="svc", output=tmp, device="auto", shift=12, keep_current=True, models={})
            e = Engine()
            e.unload = Mock()
            e.convert = Mock(side_effect=[OOM(), dict(audio="ok"), OOM()])
            self.assertEqual(e.run(job)["fallback_device"], "cpu")
            self.assertEqual([(c.args[0]["device"], c.args[0]["shift"]) for c in e.convert.call_args_list],
                             [("cuda", 12), ("cpu", 12)])
            with self.assertRaises(OOM):
                e.run(dict(job, device="cuda"))

    def test_profile_roundtrip(self):
        for mf in (False, True):
            with patch.object(profiles, "meanflow", return_value=mf):
                for p in profiles.OPTIONS:
                    if profiles.supported(p, GPU, {}):
                        self.assertEqual(profiles.manual(p.settings()), p)
                        self.assertEqual(set(p.job()), {"device", "mps_fp16"})

    def test_probe_visibility(self):
        with (
            patch.object(runtime.sys, "platform", "linux"),
            patch.object(runtime.os, "sysconf", return_value=4096, create=True),
            patch.object(
                runtime,
                "query",
                return_value="A, 120, 1000, 10, GPU-12\nB, 450, 2000, 10, GPU-34",
            ),
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"),
        ):
            hw = runtime.detect()
            self.assertEqual((hw["chip"], hw["free"], hw["total"]), ("B", 450, 2000))
        with (
            patch.object(runtime.sys, "platform", "darwin"),
            patch.object(
                runtime,
                "query",
                return_value="Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 65536.\nPages inactive: 131072.",
            ),
        ):
            self.assertEqual(runtime.available_mib(), 3072)


class DialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in [
            patch.dict(os.environ, SOULX_STUDIO_HOME=self.tmp.name),
            patch.object(runtime, "detect", return_value=GPU),
            patch.object(profiles, "meanflow", return_value=False),
            patch.object(runtime, "meanflow", return_value=False),
        ]:
            p.start()
            self.addCleanup(p.stop)
        self.w = w = Workstation()
        w.show()
        w.live.setChecked(False)
        self.wait(lambda: bool(w.hardware))
        self.b = b = BenchmarkDialog(w)
        b.show()
        self.wait(lambda: b.run_btn.isEnabled())

    def tearDown(self):
        self.b.reject()
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def wait(self, condition):
        limit = time.monotonic() + 5
        while not condition():
            self.app.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), limit)

    def test_missing_models(self):
        b = self.b
        b.toggle()
        self.assertFalse(b.running)
        self.assertIn("模型库", b.summary.text())
        self.assertFalse(b.apply_btn.isEnabled())

    def test_worker_failure_excluded_persist_real_choice_and_route(self):
        b = self.b
        b.cpu.setChecked(True)
        w = self.w
        before = w.project.data()
        calls = []

        def submit(p, j):
            calls.append(j)
            if len(calls) == 1:
                QTimer.singleShot(1, lambda: b.worker.failed.emit("OOM"))
            else:
                result = sample(0.4, 0)
                QTimer.singleShot(1, lambda: b.worker.finished.emit(result))

        with (
            patch(
                "studio.benchmark.fixture",
                return_value=(sys.executable, dict(kind="benchmark")),
            ),
            patch.object(b.worker, "submit", side_effect=submit),
        ):
            b.run_btn.click()
            self.wait(lambda: not b.running)
        self.assertEqual([j["device"] for j in calls], ["cuda", "cpu"])
        self.assertEqual(b.winner.key, "cpu")
        self.assertIn("OOM", b.table.item(0, 5).toolTip())
        self.assertFalse(Path(calls[-1]["output"]).exists())
        b.apply_btn.click()
        self.assertEqual(w.project.data(), before)
        settings = (Path(self.tmp.name) / "settings.json").read_text()
        self.assertNotIn("private", settings)
        self.assertEqual(list(json.loads(settings)["benchmark"]["rows"]), ["cpu"])
        self.assertIn("实测", w.strategy.toolTip())
        with (
            patch("studio.window.model_files", return_value=["test"]),
            patch.object(w.worker, "submit") as local,
        ):
            w.launch("svs", ["svs"])
            j = local.call_args.args[1]
            self.assertEqual(j["device"], "cpu")
            self.assertFalse(j.get("weight_int8") or j.get("accelerated"))
            w.cancel()
            w.launch("svc", ["svc", "whisper"])
            self.assertFalse(local.call_args.args[1].get("weight_int8"))
            w.cancel()

    def test_stop_preserves_settings_and_does_not_submit_next(self):
        b = self.b
        before = self.w.settings.copy()
        with (
            patch(
                "studio.benchmark.fixture",
                return_value=(sys.executable, dict(kind="benchmark")),
            ),
            patch.object(b.worker, "submit") as submit,
        ):
            b.toggle()
            self.wait(lambda: submit.called)
            b.toggle()
            b.worker.finished.emit(sample())
            QTest.qWait(30)
            submit.assert_called_once()
        self.assertEqual(before, self.w.settings)
        self.assertFalse(b.apply_btn.isEnabled())
        self.assertIsNone(b.tmp)

    def test_real_qprocess_and_cpu_toggle(self):
        if os.name == "nt":
            self.skipTest("uses a POSIX fixture interpreter")
        # Exercise Worker.read/stop with a short-lived external process.
        b = self.b
        b.cpu.click()
        self.assertEqual(b.table.rowCount(), 2)
        script = Path(self.tmp.name) / "runner"
        script.write_text(
            "#!/bin/sh\nread job\necho '"
            + json.dumps(dict(result=sample(), seconds=5))
            + "'\n"
        )
        script.chmod(0o700)
        with patch(
            "studio.benchmark.fixture",
            return_value=(str(script), dict(kind="benchmark")),
        ):
            b.toggle()
            self.wait(lambda: not b.running)
        self.assertEqual(len(b.rows), 2)
        self.assertIsNone(b.worker.proc)
