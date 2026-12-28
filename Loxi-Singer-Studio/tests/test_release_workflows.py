"""Local release regressions. Sparse model files only stand in for catalog lookups."""
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication
import soundfile as sf

from engine.flow_options import model_options
from studio import audio, benchmark, export, models, profiles, runtime, setup
from studio.project import Clip, Project, Track, render_key
from studio.workstation import Workstation


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def weights(self, key, old=False):
        if old:
            name, size = models.ORIGINAL[key]
        else:
            spec = models.CATALOG[key]["files"][0]
            name, size = spec["name"], spec["size"]
        path = self.root / "models" / key / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.truncate(size)
        return str(path)

    def test_catalog_upgrade_and_explicit_cfm(self):
        for key, name in (("svs", "model-mf.pt"), ("svc", "model-svc-mf.pt")):
            self.assertTrue(models.meanflow(key, {}))
            self.assertTrue(models.CATALOG[key]["files"][0]["url"].endswith("/" + name))
            old = self.weights(key, old=True)
            self.assertEqual(models.model_files(key, {}), [old])
            self.assertEqual(runtime.singer_options({}, key), dict(steps=32, cfg=3))
            new = self.weights(key)
            self.assertEqual(models.model_files(key, {}), [new])
            self.assertEqual(models.model_files(key, {key: old}), [old])
            self.assertEqual(runtime.singer_options({}, key), dict(steps=4, cfg=0))
            self.assertTrue(Path(old).exists())
        self.assertEqual(model_options({}, SimpleNamespace(meanflow=True)), dict(steps=4, cfg=0))
        self.assertEqual(model_options({}, SimpleNamespace(meanflow=False)), dict(steps=32, cfg=3))
        with self.assertRaises(ValueError):
            model_options(dict(cfg=2), SimpleNamespace(meanflow=True))

    def test_model_names_and_cfg_scale_in_both_languages(self):
        from studio import i18n
        from studio._english import MESSAGES
        from studio.library import Library
        app = QApplication.instance() or QApplication([])
        for lang, messages in [("zh", {}), ("en", MESSAGES)]:
            with self.subTest(lang=lang), patch.object(i18n, "MESSAGES", messages):
                settings = {"paths": {}, "svs_flow": dict(steps=16, cfg=3.5)}
                lib = Library(settings, lambda: None, None)
                for kind in ("svs", "svc"):
                    self.assertEqual(lib.titles[kind].text(), runtime.OPS[kind])
                    self.assertNotIn("MeanFlow", lib.manage[kind].toolTip())
                lib.close()
                controls = runtime.FlowControls(settings)
                grid = controls.layout()
                self.assertEqual(grid.itemAtPosition(0, 2).widget().text(), "CFG Scale")
                for row in range(1, 4):
                    fixed = grid.itemAtPosition(row, 2).widget()
                    self.assertFalse(fixed.isEnabled())
                    self.assertEqual(fixed.text(), "Built in" if lang == "en" else "模型内置")
                self.assertNotIn("svs_flow", controls.values())
                with patch("studio.runtime.meanflow", side_effect=lambda k, _: k == "svc"):
                    mixed = runtime.FlowControls(settings)
                self.assertEqual(mixed.layout().itemAtPosition(0, 2).widget().text(), "CFG Scale")
                self.assertTrue(mixed.rows["svs"][1].isEnabled())
                self.assertEqual(mixed.rows["svs"][1].value(), 3.5)
                self.assertFalse(mixed.layout().itemAtPosition(2, 2).widget().isEnabled())
                app.processEvents()

    def test_default_precision_and_benchmark(self):
        hw = dict(backend="cuda", free=8192)
        self.assertEqual(profiles.resolve(hw, {})[0].label, "CUDA · FP16 标准")
        self.assertFalse(profiles.svs_options(hw, {}).get("accelerated"))
        self.assertEqual(profiles.svs_options(dict(hw, free=3000), {})["device"], "cpu")
        self.assertEqual(profiles.resolve(dict(backend="mps"), {})[0].key, "single")
        self.assertFalse(any(p.device == "mps" and "INT8" in p.label for p in profiles.OPTIONS))
        self.weights("svs")
        settings = dict(python=sys.executable, paths={})
        job = benchmark.fixture(settings)[1]
        self.assertEqual((job["steps"], job["cfg"]), (4, 0))
        modes = benchmark.choices(hw, True, settings)
        self.assertEqual([p.key for p in modes], ["standard", "cpu"])

    def test_hip_requires_explicit_selection_and_validation(self):
        with patch.object(sys, "platform", "win32"):
            with self.assertRaises(ValueError):
                setup.install_commands("rocm6.4")
        with patch.object(sys, "platform", "linux"):
            commands = setup.install_commands("rocm6.4")
            self.assertIn("torch==2.8.0+rocm6.4", commands[1])
            self.assertEqual(list(setup.channels(commands[1], True)), [(commands[1], {})])
            verify = commands[-1][-1]
            compile(verify, "verify", "exec")
            self.assertIn("x @ x", verify)
            with patch("studio.runtime.os.access", return_value=True):
                self.assertIsNone(runtime.verified_rocm())
                settings = dict(python=sys.executable, rocm=["Radeon", "6.4", 6 << 30, 8 << 30])
                (self.root / "settings.json").write_text(json.dumps(settings))
                with patch.object(Path, "glob", return_value=[]):
                    self.assertEqual(runtime.verified_rocm(), ("Radeon", "HIP 6.4", 6144, 8192))
        hw = dict(backend="cuda", rocm=True, free=6144)
        self.assertEqual([p.key for p in benchmark.choices(hw, False)], ["standard"])
        self.assertEqual(runtime.plan(hw, {}), "AMD ROCm · FP16 标准")
        self.assertFalse(profiles.svs_options(hw, {}).get("retry_weight_int8"))
        self.assertEqual(profiles.resolve(dict(hw, free=3000), {})[0].device, "cpu")

    def test_windows_media_save_reopen_and_headroom(self):
        path = self.root / "dry.wav"
        sf.write(path, np.full(12000, -0.62), 44100, subtype="FLOAT")
        p = Project("test", 120, 4, [
            Track("vocal", "one", [Clip.wave("voice", path)]),
            Track("audio", "two", [Clip.wave("audio", path)]),
        ])
        project = self.root / "名字.sxstudio"
        p.save(project)
        data = json.loads(project.read_bytes())
        for t in data["tracks"]:
            clip = t["clips"][0]
            self.assertIn(".media/", clip["path"])
            clip["path"] = clip["path"].replace("/", "\\")
        project.write_text(json.dumps(data), encoding="utf8")
        reopened = Project.open(project)
        self.assertTrue(all(Path(c.path).is_file() for t, c in reopened.audible()))
        for subtype, expected in [("PCM_24", -0.999), ("FLOAT", -1.24)]:
            out = self.root / (subtype + ".wav")
            opt = export.Options("mix", dry=True, subtype=subtype)
            export.write_audio(reopened, {}, opt, out, Event())
            np.testing.assert_allclose(sf.read(out)[0], expected, atol=2e-7)
        reopened.tracks[0].gain = 2
        output = self.root / "tracks"
        export.write_audio(reopened, {}, export.Options("stems"), output, Event())
        one, two = (sf.read(x)[0] for x in sorted(output.glob("*.wav")))
        np.testing.assert_allclose(one, -0.999, atol=2e-7)
        np.testing.assert_allclose(one, 2 * two, atol=3e-7)

    def test_multiple_wraps_and_monotonic_clock(self):
        p = audio.Player()
        samples = np.arange(4800, dtype=np.float32).reshape(-1, 2)
        mix = audio.PlaybackMix([(0, samples, "a")], len(samples), {"a": 1.}, False)
        for left, right in [(0, len(samples)), (600, 603), (510, 1997), (99, 100)]:
            p.loop_region = (left, right)
            for size in (1024, 2048):
                p.stream_frames = size
                self.check_wrap(p, mix, samples, left, right)
        p.loop_region = None
        self.assertEqual(len(p.stream_block(mix, len(samples)-1, {})), 1)

    def check_wrap(self, p, mix, samples, left, right):
        for pos in (right - 1, right, 30 * 60 * 44100 + 1):
            block = p.stream_block(mix, pos, {})
            indices = left + (np.arange(pos, pos + p.stream_frames) - left) % (right - left)
            np.testing.assert_array_equal(block, samples[indices])
            self.assertEqual(p.source_frame(pos), indices[0])

    def test_transcription_has_two_language_paths_and_cancel(self):
        from PySide6.QtWidgets import QDialog, QComboBox, QPlainTextEdit

        app = QApplication.instance() or QApplication([])
        w = Workstation()
        choices = []

        def choose(dialog):
            combo = dialog.findChild(QComboBox)
            self.assertIsNone(dialog.findChild(QPlainTextEdit))
            self.assertEqual([combo.itemText(i) for i in range(combo.count())],
                             ["音符、中文歌词与原唱F0曲线", "音符、英文歌词与原唱F0曲线"])
            combo.setCurrentIndex(len(choices) % 2)
            choices.append(combo.currentData())
            return QDialog.Accepted if len(choices) <= 2 else QDialog.Rejected

        try:
            with patch.object(QDialog, "exec", choose), patch.object(w, "run_source") as run:
                for lang, model in (("zh", "asr"), ("en", "parakeet")):
                    w.transcription()
                    run.assert_called_with("transcribe", ("pitch", "rosvot", model),
                                           language=lang)
                w.transcription()
                self.assertEqual(run.call_count, 2)
        finally:
            QThreadPool.globalInstance().waitForDone(5000)
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            app.processEvents()

    def test_edit_and_render_routes_are_independent(self):
        app = QApplication.instance() or QApplication([])
        w = Workstation()
        try:
            w.live.setChecked(False)
            d = runtime.RuntimeDialog(w)
            self.assertEqual(set(d.flow.distilled), {"svs", "render", "svc"})
            self.assertFalse(d.flow.rows)
            for key, n in (("svs", 2), ("render", 8), ("svc", 1)):
                combo = d.flow.distilled[key]
                self.assertEqual(combo.currentData(), 4)
                combo.setCurrentIndex(combo.findData(n))
            d.apply()
            t, c = w.pair()
            key = render_key(w.project.score(t, c))
            with patch.object(w, "launch") as launch:
                w.synthesize()
                self.assertEqual(launch.call_args.kwargs["steps"], 2)
                w.renders[key] = str(self.root / "take.wav")
                Path(w.renders[key]).touch()
                w.render_recipes[key] = "mf:2:0"
                w.bounce()
                self.assertEqual(launch.call_args.kwargs["steps"], 8)
                self.assertNotIn(key, w.final_renders())
                w.exporting = True
                w.submit_svs(t, c)
                self.assertEqual(launch.call_args.kwargs["steps"], 8)
                w.exporting = False
                self.assertEqual(runtime.singer_options(w.settings, "svc")["steps"], 1)
                project = self.root / "test.sxstudio"
                w.project.save(project, w.renders, {}, w.render_recipes)
                self.assertEqual(Project.open(project).tracks[0].clips[0].render_recipe, "mf:2:0")
                w.render_recipes[key] = "mf:8:0"
                self.assertIn(key, w.final_renders())
        finally:
            QThreadPool.globalInstance().waitForDone(5000)
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            app.processEvents()

    def test_hf_mirror_urls_and_preserved_user_preference(self):
        from studio.library import Library
        from studio.welcome import Welcome
        for spec in models.CATALOG.values():
            for info in spec["files"]:
                ms, mirror, original = models.model_urls(info, "auto")
                self.assertEqual(models.model_urls(info, "mirror"), [mirror])
                self.assertTrue(mirror.startswith("https://hf-mirror.com/"))
                self.assertEqual(mirror.split("/", 3)[3], original.split("/", 3)[3])
                self.assertEqual(models.model_urls(info, "huggingface"), [info["url"]])
                self.assertEqual(models.model_urls(info, "modelscope"), [ms])
                self.assertTrue(ms.startswith("https://www.modelscope.cn/models/"))
        app = QApplication.instance() or QApplication([])
        for stored, expected in ((None, "auto"), ("hf-mirror", "auto"), ("modelscope", "modelscope"),
                                 ("huggingface", "huggingface"), ("mirror", "mirror")):
            settings = dict(paths={}, model_source=stored)
            lib = Library(settings, lambda: None, None)
            self.assertEqual(lib.source.currentData(), expected)
            self.assertEqual([lib.source.itemText(i) for i in range(lib.source.count())],
                             ["AUTO", "ModelScope", "HF-Mirror", "HuggingFace"])
            lib.close()
        w = Workstation()
        try:
            welcome = Welcome(w)
            lib = w.model_library()
            self.assertEqual(welcome.source.currentData(), lib.source.currentData())
            welcome.source.activated.emit(welcome.source.findData("huggingface"))
            self.assertEqual(w.settings["model_source"], "huggingface")
            self.assertEqual(lib.source.currentData(), "huggingface")
            welcome.close()
        finally:
            QThreadPool.globalInstance().waitForDone(5000)
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            app.processEvents()

    def test_redirect_308_preserves_byte_ranges_and_cannot_downgrade_tls(self):
        import urllib.request
        handler = models.DownloadRedirect()
        req = urllib.request.Request("https://hf-mirror.com/m", headers={"Range": "bytes=20-39"})
        redirected = handler.redirect_request(req, None, 308, "", {}, "https://huggingface.co/m")
        self.assertEqual(redirected.get_header("Range"), "bytes=20-39")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 308, "", {}, "http://example.org/m")
