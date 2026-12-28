import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from engine.worker import Engine


class ResidencyTests(unittest.TestCase):
    def test_all_job_types_reuse_preloaded_components(self):
        def module():
            return Mock(
                parameters=lambda: iter(
                    [SimpleNamespace(device=SimpleNamespace(type="cuda"))]
                )
            )

        svs, svc = module(), module()
        svc.whisper_encoder = SimpleNamespace(model=module())
        pitch = SimpleNamespace(model=SimpleNamespace(model=module()))
        asr = SimpleNamespace(model=module())
        sep = (Mock(), module())
        stages = Mock()
        stages.load_pitch.return_value = pitch
        stages.load_asr.return_value = asr
        stages.load_rosvot.return_value = rosvot = module()
        stages.load_english.return_value = english = module()
        stages.load_separator.return_value = sep
        stages.pitch_analysis.return_value = ["a", "b"]
        svc_cli = Mock()
        torch = Mock()
        torch.cuda.memory_allocated.return_value = 1234
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                sys.modules,
                {"torch": torch, "stages": stages, "cli.inference_svc": svc_cli},
            ),
        ):
            weights = Path(tmp) / "weight"
            weights.touch()
            j = dict(
                output=tmp,
                device="cuda",
                resident_models=True,
                models={
                    k: [str(weights)]
                    for k in (
                        "svs",
                        "svc",
                        "whisper",
                        "asr",
                        "pitch",
                        "separate",
                        "rosvot",
                        "parakeet",
                    )
                },
            )
            e = Engine()
            e.config = Mock()
            e.build_singer = Mock(side_effect=[svs, svc])
            e.render = lambda job, out: e.component(job, "svs")
            status = e.run(dict(j, kind="preload"))
            self.assertEqual(set(status["resident_models"]), set(j["models"]))
            for _ in range(2):
                e.run(dict(j, kind="separate"))
                self.assertIs(stages.separate.call_args.args[2], sep)
                e.run(dict(j, kind="transcribe"))
                self.assertEqual(
                    stages.transcribe.call_args.args[-3:], (pitch, asr, rosvot)
                )
                e.run(dict(j, kind="transcribe", language="en"))
                self.assertEqual(
                    stages.transcribe.call_args.args[-3:], (pitch, english, rosvot)
                )
                e.run(dict(j, kind="svc", source="input", reference="ref", steps=18, cfg=0))
                args = svc_cli.process.call_args.args[0]
                self.assertEqual((args.n_steps, args.cfg), (18, 0))
                self.assertIs(stages.pitch_analysis.call_args.args[-1], pitch)
                self.assertIs(svc_cli.process.call_args.args[-1], svc)
                self.assertIs(e.run(dict(j, kind="svs")), svs)
            self.assertEqual(e.build_singer.call_count, 2)
            for loader in (
                stages.load_separator,
                stages.load_asr,
                stages.load_pitch,
                stages.load_rosvot,
                stages.load_english,
            ):
                loader.assert_called_once()

    def test_singer_builder_has_no_cache_dit_or_int8_options(self):
        cli = Mock()
        modules = {
            "cli": cli,
            "soulxsinger.utils.file_utils": Mock(),
        }
        with patch.dict(sys.modules, modules):
            for device in ("cuda", "mps", "cpu"):
                for kind in ("svs", "svc"):
                    engine = Engine()
                    job = dict(device=device, models={kind: ["weights"], "whisper": ["whisper"]})
                    with patch.dict("os.environ"):
                        engine.build_singer(dict(job, int8=True, accelerated=True, weight_int8=True), kind)
                    module = cli.inference if kind == "svs" else cli.inference_svc
                    self.assertTrue(callable(module.build_model.call_args.kwargs["progress"]))
                    module.build_model.assert_called_with(
                        "weights", engine.config, device, device == "cuda",
                        progress=ANY,
                    )

    def test_legacy_mps_batch_setting_always_uses_standard_path(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, torch=Mock()),
        ):
            engine = Engine()
            engine.unload = Mock()
            engine.render = Mock(return_value={})
            job = dict(kind="svs", output=tmp, device="mps", accelerated=True)
            engine.run(job)
            engine.run(job)
            calls = [c.args[0] for c in engine.render.call_args_list]
            self.assertEqual([c["accelerated"] for c in calls], [False, False])
            self.assertTrue(all(c["device"] == "mps" for c in calls))

    def test_warm_policy_keeps_only_current_group(self):
        stages = Mock()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, torch=Mock(), stages=stages
        ):
            weights = Path(tmp) / "weights"
            weights.touch()
            e = Engine()
            j = dict(output=tmp, device="cpu", keep_current=True)
            for _ in range(2):
                e.run(dict(j, kind="separate", models={"separate": [str(weights)]}))
            stages.load_separator.assert_called_once()
            e.run(dict(j, kind="transcribe", models={"pitch": [str(weights)], "rosvot": [str(weights)], "asr": [str(weights)]}))
            self.assertEqual(set(e.models), {"pitch", "rosvot", "asr"})

    def test_profile_controls_idle_timeout(self):
        from PySide6.QtCore import QProcess
        from PySide6.QtWidgets import QApplication
        from studio.jobs import Worker

        app = QApplication.instance() or QApplication([])
        for resident in (True, False):
            worker = Worker()
            worker.proc = Mock(spec=QProcess)
            worker.proc.canReadLine.side_effect = [True, False]
            worker.proc.readLine.return_value = b'{"result":{},"seconds":1}\n'
            worker.python = sys.executable
            worker.submit(sys.executable, dict(resident_models=resident))
            worker.read()
            self.assertEqual(worker.idle.isActive(), not resident)
            worker.stop()
        app.processEvents()
