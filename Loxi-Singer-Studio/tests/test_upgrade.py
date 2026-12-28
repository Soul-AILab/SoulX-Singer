import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from studio import diagnostics, jobs, previews, updates
from studio.project import Project, render_key
from studio.workstation import Workstation


class Maintenance(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def editor(self):
        window = Workstation()
        window.live.setChecked(False)
        def close():
            window.saved = window.project.data()
            window.close()
            self.app.processEvents()
        self.addCleanup(close)
        return window

    def test_worker_log_caps_without_breaking_result(self):
        (self.root / "worker.py").write_text(
            "import sys, json\n"
            "for line in sys.stdin:\n"
            "    print('x'*50000+'END',file=sys.stderr,flush=True)\n"
            "    print(json.dumps(dict(result={},seconds=1)),flush=True)\n"
        )
        worker = jobs.Worker()
        self.addCleanup(worker.stop)
        done = []
        worker.finished.connect(done.append)
        with patch.object(jobs, "ENGINE", self.root), patch.object(diagnostics, "RAW_LIMIT", 1024):
            for i in range(2):
                worker.submit(sys.executable, {"kind": "svs"})
                for _ in range(300):
                    if len(done) > i:
                        break
                    QTest.qWait(10)
                self.assertEqual(len(done), i + 1)
                output = (self.root / "engine.log").read_bytes()
                self.assertLessEqual(len(output), 1024)
                self.assertTrue(output.rstrip().endswith(b"END"))
            path = self.root / "runtime-install.log"
            for _ in range(200):
                diagnostics.raw_log(path, b"test line\n")
            self.assertLessEqual(path.stat().st_size, 1024)
            self.assertTrue(path.read_bytes().endswith(b"test line\n"))

    def take(self, cache, size=10):
        folder = Path(cache.output())
        folder.mkdir()
        audio = folder / "vocal.wav"
        with audio.open("wb") as f:
            f.truncate(size)
        return audio

    def test_trim_skips_current_score_reclaims_failed_and_old_audio(self):
        w = self.editor()
        key = render_key(w.score)
        current = self.take(w.previews, 50)
        w.renders[key] = str(current)
        other = self.take(w.previews)
        for mapping in (w.renders, w.render_recipes, w.render_f0):
            mapping["old"] = str(other)
        unused = self.take(w.previews)
        with patch.object(previews, "MAX_BYTES", 12):
            w.previews.trim(w)
        self.assertTrue(current.exists())
        self.assertFalse(other.exists() or unused.exists())
        for mapping in (w.renders, w.render_recipes, w.render_f0):
            self.assertNotIn("old", mapping)
        for number in range(7):
            w.renders[str(number)] = str(self.take(w.previews))
        with patch.object(previews, "MAX_TAKES", 3):
            w.previews.trim(w)
        self.assertEqual(len(w.renders), 3)
        self.assertTrue(current.exists())

    def test_reap_skips_concurrent_editor_and_user_data(self):
        first = previews.Previews()
        self.addCleanup(first.close)
        active = self.take(first)
        other = previews.Previews()
        other.reap()
        self.assertTrue(active.exists())
        legacy = self.root / "renders" / ("a" * 32) / "vocal.wav"
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        unknown = active.with_name("my file")
        unknown.touch()
        first.owner.unlock()
        first.owner = None
        other.reap()
        self.assertFalse(active.exists())
        self.assertTrue(unknown.exists() and legacy.exists())

    def test_bounce_recovery_and_project_media_outlive_preview(self):
        w = self.editor()
        key = render_key(w.score)
        audio = self.take(w.previews)
        w.renders[key] = str(audio)
        with patch("studio.project.sf.info") as info:
            info.return_value.duration = 1
            info.return_value.samplerate = 24000
            info.return_value.channels = 1
            info.return_value.frames = 24000
            w.bounce()
            take = Path(w.pair()[1].path)
            self.assertNotEqual(take, audio)
            path = self.root / "saved.sxstudio"
            w.project.save(path, w.renders)
            w.recover_write()
            w.previews.close()
            self.assertFalse(audio.exists())
            self.assertTrue(take.exists())
            project = Project.open(path)
            self.assertTrue(Path(project.tracks[0].clips[0].render_path).is_file())
            self.assertTrue(Path(project.tracks[1].clips[0].path).is_file())
            recovered = json.loads((self.root / "recovery.json").read_text())["tracks"][1]["clips"][0]["path"]
            self.assertEqual(recovered, project.tracks[1].clips[0].path)
            self.assertEqual(Path(recovered).read_bytes(), take.read_bytes())

    @staticmethod
    def response(rows, more=False):
        response = io.BytesIO(json.dumps(rows).encode())
        response.headers = {"Link": '<ignored>; rel="next"'} if more else {}
        return response

    def test_paginated_stable_studio_tags_only(self):
        first = self.response([dict(tag_name="v99.0.1"), dict(tag_name="studio-v1.9.0"),
                               dict(tag_name="studio-v2.0.0", prerelease=True)], True)
        second = self.response([dict(tag_name="studio-v1.10.0"), dict(tag_name="studio-v2.0.0-rc1"),
                                dict(tag_name="studio-v3.0.0", draft=True)])
        with patch.object(updates.models, "open_download", side_effect=[first, second]) as get:
            self.assertEqual(updates.latest_release(), ((1, 10, 0), "studio-v1.10.0"))
            self.assertTrue(get.call_args.args[0].full_url.endswith("page=2"))
        with patch.object(updates.models, "open_download", return_value=self.response([])):
            self.assertIsNone(updates.latest_release())

    def test_rate_limit_and_invalid_responses_are_not_current(self):
        limited = updates.HTTPError("https://api.github.com/", 403, "Forbidden",
                                    {"X-RateLimit-Remaining": "0"}, None)
        with patch.object(updates.models, "open_download", side_effect=limited):
            self.assertEqual(updates.latest_release(), "rate-limited")
        with patch.object(updates.models, "open_download", return_value=self.response({"message":"error"})):
            with self.assertRaises(ValueError):
                updates.latest_release()

    def test_check_requires_click_and_recovers_from_network_error(self):
        window = QMainWindow()
        self.addCleanup(window.close)
        window.show()
        with patch.object(updates, "latest_release", side_effect=[OSError("offline"),
                ((1, 10, 0), "studio-v1.10.0")]) as get, patch.object(updates.QDesktopServices, "openUrl", return_value=True) as visit:
            notice = updates.ReleaseNotice(window, window.menuBar().addMenu("Settings"))
            self.app.processEvents()
            get.assert_not_called()
            for i in range(2):
                notice.check.trigger()
                notice.start()
                for _ in range(300):
                    if notice.check.isEnabled():
                        break
                    QTest.qWait(10)
                self.assertEqual(get.call_count, i + 1)
                box = next(b for b in window.findChildren(QMessageBox) if b.isVisible())
                visit.assert_not_called()
                if not i:
                    self.assertIn("网络", box.text())
                    box.close()
                else:
                    self.assertIn("1.10.0", box.text())
                    next(b for b in box.buttons() if b.text()=="查看发布页").click()
                    self.assertEqual(visit.call_args.args[0].toString(), updates.RELEASES+"/tag/studio-v1.10.0")
                self.app.processEvents()
