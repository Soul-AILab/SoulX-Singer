import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from engine.flow_options import flow_options
from studio.runtime import RuntimeDialog
from studio.workstation import Workstation


class FlowOptionsTests(unittest.TestCase):
    def test_defaults_bounds_and_invalid_values(self):
        self.assertEqual(flow_options(), {"steps": 32, "cfg": 3.0})
        for values in (dict(steps=1, cfg=0), dict(steps=128, cfg=10)):
            self.assertEqual(flow_options(values, strict=True), values)
        for invalid in (0, 129, 1.5, "24", True):
            values = dict(steps=invalid, cfg=2.25)
            self.assertEqual(flow_options(values), dict(steps=32, cfg=2.25))
            with self.assertRaises(ValueError):
                flow_options(values, strict=True)
        for invalid in (-1, 10.1, float("nan"), False, None):
            values = dict(steps=16, cfg=invalid)
            self.assertEqual(flow_options(values), dict(steps=16, cfg=3.0))
            with self.assertRaises(ValueError):
                flow_options(values, strict=True)


class FlowSettingsTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "settings.json"
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        # Model-specific CFG settings remain editable for existing CFM installs.
        from studio.models import ORIGINAL
        for kind, (name, size) in ORIGINAL.items():
            path = Path(tmp.name) / "models" / kind / name
            path.parent.mkdir(parents=True)
            with path.open("wb") as stream:
                stream.truncate(size)
        self.w = Workstation()

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.w.saved = self.w.project.data()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def test_persist_independently_reset_and_cancel(self):
        d = RuntimeDialog(self.w)
        d.show()
        self.assertFalse(d.flow.isVisible())
        d.advanced.click()
        self.assertTrue(d.flow.isVisible())
        d.flow.rows["svs"][0].setValue(16)
        d.flow.rows["svs"][1].setValue(0)
        d.flow.rows["svc"][1].setValue(2.25)
        with patch.object(self.w.worker, "stop") as stop:
            d.apply()
            stop.assert_not_called()
        saved = json.loads(self.path.read_text(encoding="utf8"))
        self.assertEqual(saved["svs_flow"], dict(steps=16, cfg=0))
        self.assertEqual(saved["svc_flow"], dict(steps=32, cfg=2.25))
        again = RuntimeDialog(self.w)
        again.flow.layout().itemAtPosition(1, 3).widget().click()
        self.assertEqual(again.flow.values()["svs_flow"], flow_options())
        self.assertEqual(again.flow.values()["svc_flow"], saved["svc_flow"])
        again.reject()
        self.assertEqual(self.w.settings["svs_flow"], saved["svs_flow"])

    def test_job_snapshot_and_scope(self):
        w = self.w
        w.settings.update(svs_flow=dict(steps=24, cfg=2.3), svc_flow=dict(steps=8, cfg=0))
        with patch("studio.window.model_files", return_value=["model"]), patch.object(w.worker, "submit"):
            w.synthesize()
            job = w.job[2]
            self.assertEqual(job["kind"], "svs")
            w.worker.busy = True
            try:
                d = RuntimeDialog(w)
                d.flow.rows["svs"][0].setValue(18)
                with patch.object(w.worker, "stop") as stop:
                    d.apply()
                    stop.assert_not_called()
            finally:
                w.worker.busy = False
            self.assertEqual((job["steps"], job["cfg"]), (24, 2.3))
            self.assertEqual(w.submit_job("svs", ["svs"])["steps"], 18)
            svc = w.submit_job("svc", ["svc"])
            self.assertEqual((svc["steps"], svc["cfg"]), (8, 0))
            for kind in ("transcribe", "separate"):
                other = w.submit_job(kind, [kind])
                self.assertNotIn("steps", other)
                self.assertNotIn("cfg", other)
