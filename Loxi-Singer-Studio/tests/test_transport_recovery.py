"""Regressions for a non-draining SDL device and in-flight synthesis settings."""

import os
import tempfile
from threading import Event
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from studio import audio, runtime
from studio.live_fx import Monitor, BLOCK, OutputQueue
from studio.workstation import Workstation


class Recovery(unittest.TestCase):
    def test_resume_replaces_stale_queue_once_even_when_loop_wraps(self):
        p = audio.Player()
        self.addCleanup(p.stop)
        pg = Mock()
        ch = pg.mixer.Channel.return_value
        ch.get_queue.return_value = object()
        ch.get_busy.return_value = False
        ch.play.side_effect = lambda sound: setattr(ch.get_queue, "return_value", None)
        ch.queue.side_effect = lambda sound: p.cancel.set()
        p.loop_region = (100, 108)
        p.stream_frames = 16
        p.start_stream(pg, audio.PlaybackMix([], 108, {}, False), 100)
        p.producer.join(2)
        self.assertFalse(p.producer.is_alive())
        self.assertIsNone(p.error)
        ch.play.assert_called_once()
        ch.queue.assert_called_once()
        self.assertEqual(p.submitted, (116, 132))

    def test_pending_first_block_does_not_rewind_the_clock(self):
        p = audio.Player()
        p.producer = Mock()
        p.channel = Mock()
        p.submitted = (audio.RATE, audio.RATE)
        self.assertEqual(p.playback_time(1.01), 1)
        p.channel.get_queue.assert_not_called()

    def test_fx_first_wet_block_replaces_stopped_channel_queue(self):
        ch = Mock()
        ch.get_queue.return_value = object()
        played = Event()
        def play(sound):
            ch.get_queue.return_value = None
            played.set()
        ch.play.side_effect = play
        queued = Event()
        ch.queue.side_effect = lambda sound: queued.set()
        output = OutputQueue(ch)
        self.addCleanup(output.close)
        output.blocks.extend([(0, "first"), (0, "loop")])
        self.assertTrue(played.wait(2))
        self.assertTrue(queued.wait(2))
        ch.play.assert_called_once_with("first")
        ch.queue.assert_called_once_with("loop")
        self.assertIsNone(output.error)

    def test_sound_lifetime_is_bounded_and_independent_per_channel(self):
        class Sound:
            pass

        player = audio.Player()
        refs = []
        for _ in range(10):
            player.preview_buffers.submit(lambda sound: refs.append(weakref.ref(sound)), Sound())
        for _ in range(4):
            player.playback_buffers.submit(lambda sound: None, Sound())
        self.assertTrue(all(ref() is None for ref in refs[:-3]))
        self.assertTrue(all(ref() is not None for ref in refs[-3:]))
        player.preview = Mock()
        player.preview.stop.side_effect = lambda: self.assertIsNotNone(refs[-1]())
        player.stop_reference()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_stalled_queue_restarts_current_block_and_limits_retries(self):
        p = audio.Player()
        p.mix = mix = object()
        p.producer = Mock()
        p.producer.is_alive.return_value = True
        p.channel = Mock()
        p.submitted = (441000, 441000 + p.stream_frames)
        p.reopen_output = Mock()
        p.start_stream = Mock()
        with patch("studio.audio.time.monotonic", side_effect=[0, 0.8, 1.2, 1.3, 2.5]):
            p.playback_time(10)
            p.playback_time(10.8)
            p.reopen_output.assert_not_called()
            self.assertEqual(p.playback_time(11.2), (441000 - p.stream_frames) / audio.RATE)
            p.start_stream.assert_called_once_with(p.reopen_output.return_value, mix, 441000 - p.stream_frames)
            p.playback_time(11.3)
            with self.assertRaisesRegex(RuntimeError, "音频设备"):
                p.playback_time(12.5)
        p.reopen_output.assert_called_once()

    def test_advancing_silent_blocks_do_not_trigger_reopen(self):
        watch = audio.OutputWatch()
        with patch("studio.audio.time.monotonic", side_effect=[0, 3, 5, 7, 11]):
            for i in range(5):
                self.assertFalse(watch.stalled((i, True)))


class WorkstationControls(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, LOXI_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.w = Workstation()
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.w.saved = self.w.project.data()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def test_busy_settings_leave_job_and_playback_intact(self):
        w = self.w
        w.job = job = ("svs", w.rev, {"device": "cpu"})
        w.pending = pending = (*w.target, "render-key", True)
        w.worker.busy = w.waiting_for_vocal = True
        w.job_progress("3/8")
        with patch.object(runtime.RuntimeDialog, "exec", return_value=0) as opened:
            w.settings_button.click()
            opened.assert_called_once()
        dialog = runtime.RuntimeDialog(w)
        self.assertFalse(dialog.bench.isEnabled())
        self.assertTrue(dialog.profile.isEnabled())
        dialog.profile.setCurrentIndex(dialog.profile.findData(runtime.profiles.BY_KEY["cpu"].settings()))
        with patch.object(w.worker, "stop") as stop:
            dialog.apply()
            stop.assert_not_called()
        self.assertEqual(w.settings["device"], "cpu")
        self.assertIs(w.job, job)
        self.assertIs(w.pending, pending)
        self.assertTrue(w.waiting_for_vocal)
        self.assertEqual(w.statusBar().currentMessage(), "3/8")
        w.worker.busy = w.waiting_for_vocal = False
        w.pending = w.job = None
        dialog.refresh_busy()
        self.assertTrue(dialog.bench.isEnabled())

    def test_separation_starts_directly_with_one_model(self):
        with patch.object(self.w, "run_source") as run:
            self.w.separate()
        run.assert_called_once_with("separate", ("separate",))

    def test_device_reopen_failure_releases_transport(self):
        w = self.w
        w.playing = True
        w.started = 0
        w.timer.start()
        with patch.object(w.player, "playback_time", side_effect=OSError("offline")):
            w.advance()
        self.assertFalse(w.playing)
        self.assertFalse(w.timer.isActive())
        self.assertIn("offline", w.statusBar().currentMessage())

    def test_fx_stuck_queue_recovers_at_last_audible_position(self):
        host = Mock()
        host.pending = False
        player = Mock()
        monitor = Monitor(self.w, host, [])
        y = np.ones((BLOCK * 6, 2), dtype=np.float32)
        monitor.prepare((y, y, 1.0))
        monitor.start(BLOCK, player)
        self.addCleanup(monitor.pause)
        monitor.timer.stop()
        monitor.next = 3 * BLOCK
        monitor.queued = 2 * BLOCK
        monitor.watch.since -= 2
        monitor.feed()
        player.reopen_output.assert_called_once()
        self.assertEqual(monitor.next, BLOCK)
        self.assertTrue(monitor.timer.isActive())
        self.assertIsNone(monitor.queued)
