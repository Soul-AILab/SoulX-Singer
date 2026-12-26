"""The public desktop always dispatches to its local model worker."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication, QLineEdit

from studio import runtime
from studio.workstation import Workstation


class LocalInference(unittest.TestCase):
    def test_legacy_settings_cannot_route_tasks(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOXI_STUDIO_HOME=tmp):
            settings = Path(tmp) / "settings.json"
            settings.write_text(json.dumps({
                "api_profile": "old-profile",
                "api_services": ["https://example.invalid"],
                "remember_api": True,
            }))
            window = Workstation()
            try:
                dialog = runtime.RuntimeDialog(window)
                # Only the per-model numeric controls may have editable text.
                numeric = {spin.lineEdit() for pair in dialog.flow.rows.values() for spin in pair}
                self.assertEqual(set(dialog.findChildren(QLineEdit)), numeric)
                dialog.apply()
                self.assertEqual(json.loads(settings.read_text())["api_profile"], "old-profile")
                self.assertFalse(hasattr(window.worker, "submit_api"))
                with patch("studio.window.model_files", return_value=["weights"]), patch.object(
                    window.worker, "submit"
                ) as submit:
                    for task in ("svs", "svc", "separate", "transcribe"):
                        job = window.submit_job(task, [task])
                        self.assertEqual(submit.call_args.args[1], job)
                        self.assertEqual(job["models"][task], ["weights"])
                        self.assertNotIn("example.invalid", str(job))
                        self.assertNotIn("old-profile", str(job))
                    self.assertEqual(submit.call_count, 4)
            finally:
                QThreadPool.globalInstance().waitForDone(5000)
                window.saved = window.project.data()
                window.close()
                window.deleteLater()
                app.processEvents()
