"""Interactive insert reuse, cold preparation and hidden master lifetime."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import QEventLoop, QThreadPool, QTimer
from PySide6.QtWidgets import QApplication

from studio import audio, fx
from studio.live_fx import BLOCK, LiveRack, Monitor, stems
from studio.preview_fx import InsertCache, Preview
from studio.project import MASTER, Clip, Project, Track, mixdown
from studio.workstation import Workstation


def insert():
    return dict(id="fx", name="Fixture", enabled=True, params={})


class TrackCache(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fake.vst3"
        self.path.write_bytes(b"fixture")
        registry = patch.object(fx, "registry", return_value={
            "fx": dict(name="Fixture", path=str(self.path), defaults={})
        })
        registry.start()
        self.addCleanup(registry.stop)
        self.inputs = {"a": np.full((32, 2), .2, np.float32),
                       "b": np.full((32, 2), .1, np.float32)}
        read = patch.object(audio, "read_audio", side_effect=lambda path, rate: self.inputs[path])
        read.start()
        self.addCleanup(read.stop)
        invoke = patch.object(fx, "invoke", side_effect=lambda req, bus, **kw: bus * .5)
        self.invoke = invoke.start()
        self.addCleanup(invoke.stop)
        self.a, self.b = [
            Track("audio", name, [Clip(name, 0, path=name, seconds=1)], effects=[insert()])
            for name in ("a", "b")
        ]
        self.project = Project("Mix", 120, 4, [self.a, self.b])
        self.cache = InsertCache()

    def preview(self, rate=audio.RATE):
        return mixdown(self.project, {}, rate=rate, interactive=True,
                       preview=Preview(self.cache, Mock()))

    def test_prefader_reuse_across_edits_and_live_racks(self):
        bus = self.preview()
        np.testing.assert_allclose(bus.block(0, 1), .15)
        self.a.gain = .5
        self.a.pan = 1
        self.b.mute = True
        np.testing.assert_allclose(self.preview().block(0, 1), [[0, .05]])
        self.b.mute = False
        self.b.solo = True
        np.testing.assert_allclose(self.preview().block(0, 1), .05)
        self.b.solo = False
        for tid in (MASTER, self.a.id, self.b.id):
            stems(self.project, tid, {}, None, True, False, {}, interactive=True,
                  preview=Preview(self.cache, Mock()))
        self.a.clips[0].start = 480
        np.testing.assert_allclose(self.preview().block(audio.RATE // 2, 1), [[0, .05]])
        self.assertEqual(self.invoke.call_count, 2)

    def test_only_changed_track_misses(self):
        self.preview()
        self.a.effects[0]["params"]["mix"] = .3
        self.preview()
        self.a.effects[0]["state"] = "YWJj"
        self.preview()
        self.a.effects.append(insert())
        self.preview()
        self.a.effects.reverse()
        self.preview()
        self.inputs["a"][0] = .5
        self.preview()
        self.a.clips.append(Clip("overlap", 0, path="a", seconds=1))
        np.testing.assert_allclose(self.preview().block(0, 1), .55)
        self.a.clips[-1].start = 2
        self.preview()
        self.assertEqual(self.invoke.call_count, 9)
        self.preview(rate=48000)
        self.assertEqual(self.invoke.call_count, 11)
        self.path.write_bytes(b"replaced plug-in")
        self.preview(rate=48000)
        self.assertEqual(self.invoke.call_count, 13)
        self.assertFalse(self.preview(rate=48000).parts[0][1].flags.writeable)

    def test_offline_mix_always_processes_again(self):
        expected = self.preview()
        for _ in range(2):
            result = mixdown(self.project, {}, preview=Preview(self.cache, Mock()))
            np.testing.assert_array_equal(result, np.asarray(expected))
        self.assertEqual(self.invoke.call_count, 6)

    def test_budget_eviction_and_oversize(self):
        size = (32 + audio.RATE * 2) * 8
        self.cache = InsertCache(size)
        self.preview()
        self.assertEqual(self.cache.used, size)
        self.assertEqual(len(self.cache.entries), 1)
        self.preview(rate=48000)
        self.assertEqual(self.cache.used, 0)
        self.assertFalse(self.cache.entries)

    def test_cancel_or_failure_never_publishes_partial_audio(self):
        self.b.mute = True
        preview = Preview(self.cache, Mock())

        def cancel_mid_render(req, bus, cancel):
            cancel.set()
            return bus

        self.invoke.side_effect = cancel_mid_render
        with self.assertRaises(fx.Cancelled):
            mixdown(self.project, {}, interactive=True, preview=preview)
        self.assertFalse(self.cache.entries)
        self.invoke.side_effect = ValueError("host failure")
        with self.assertRaisesRegex(ValueError, "host failure"):
            self.preview()
        self.assertFalse(self.cache.entries)

    @unittest.skipIf((os.cpu_count() or 1) < 2, "requires two workers")
    def test_cold_processing_is_concurrent_but_mix_order_is_stable(self):
        barrier = Barrier(2, timeout=5)
        progress = Mock()

        def render(track):
            barrier.wait()
            return track.id

        self.assertEqual(Preview(self.cache, progress).render(render, [self.a, self.b]),
                         [self.a.id, self.b.id])
        self.assertEqual([call.args for call in progress.call_args_list], [(0, 2), (1, 2), (2, 2)])


class Transport(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        path = Path(tmp.name) / "silence.wav"
        sf.write(path, np.zeros((audio.RATE, 2), np.float32), audio.RATE)
        self.track = Track("audio", "track", [Clip.wave("clip", path)], effects=[insert()])
        self.w = Workstation()
        self.w.load_project(Project("Playback", 120, 4, [self.track]), clean=True, confirm=False)
        self.addCleanup(self.w.close)
        self.addCleanup(self.w.stop)
        for p in (patch.object(fx, "available", return_value=True),
                  patch.object(fx, "registry", return_value={
                      "fx": dict(name="Fixture", path=str(path), defaults={})
                  })):
            p.start()
            self.addCleanup(p.stop)

    def wait_for(self, condition):
        end = time.monotonic() + 5
        while not condition() and time.monotonic() < end:
            loop = QEventLoop()
            QTimer.singleShot(5, loop.quit)
            loop.exec()
        self.assertTrue(condition(), self.w.statusBar().currentMessage())

    def test_open_warms_without_playback_and_reuses_new_fader(self):
        w = self.w
        with patch.object(fx, "invoke", side_effect=lambda req, bus, **kw: bus) as invoke, \
                patch.object(w.player, "play", return_value=True) as play:
            w.load_project(w.project, "fixture.sxstudio", confirm=False)
            w.seek(137)
            self.wait_for(lambda: w.signal_cache is not None)
            play.assert_not_called()
            self.assertFalse(w.playing or w.preparing or w.warming)
            w.set_track(self.track.id, "gain", .25)
            w.play()
            play.assert_called_once()
            self.assertEqual(play.call_args.args[0].gains[self.track.id], .25)
            self.assertAlmostEqual(play.call_args.args[1], w.score.seconds(137))
            self.assertEqual(invoke.call_count, 1)
            w.saved = w.project.data()

    def test_promote_or_cancel_inflight_warmup(self):
        w = self.w
        entered, release = Event(), Event()

        def render(req, bus, cancel):
            entered.set()
            release.wait(3)
            return bus

        with patch.object(fx, "invoke", side_effect=render) as invoke, \
                patch.object(w.player, "play", return_value=True) as play:
            for cancel in (True, False):
                entered.clear()
                release.clear()
                w.load_project(w.project, "fixture.sxstudio", confirm=False)
                self.wait_for(entered.is_set)
                self.assertTrue(w.warming)
                if cancel:
                    w.load_project(w.project, clean=True, confirm=False)
                    release.set()
                    self.assertTrue(QThreadPool.globalInstance().waitForDone(4000))
                    self.app.processEvents()
                    self.assertIsNone(w.signal_cache)
                    play.assert_not_called()
                else:
                    w.play()
                    w.seek(160)
                    self.assertTrue(w.preparing)
                    release.set()
                    self.wait_for(lambda: w.playing)
                    play.assert_called_once()
                    self.assertAlmostEqual(play.call_args.args[1], w.score.seconds(160))
            self.assertEqual(invoke.call_count, 2)

    def test_hidden_master_reuse_retirement_and_project_change(self):
        w = self.w
        w.project.master_effects = [insert()]
        w.saved = w.project.data()

        def ensure(host, *args):
            host.proc = Mock()

        with patch.object(fx, "invoke", side_effect=lambda req, bus, **kw: bus) as invoke, \
                patch.object(LiveRack, "ensure", ensure), patch.object(Monitor, "start"):
            w.play()
            self.wait_for(lambda: w.playing)
            panel = w.fx_panel
            self.assertFalse(panel.isVisible())
            original = panel.buffers
            w.play()
            self.assertTrue(panel.idle_timer.isActive())
            self.assertEqual(panel.idle_timer.interval(), 30000)
            w.seek(200)
            w.play()
            self.assertIs(panel.buffers, original)
            self.assertFalse(panel.idle_timer.isActive())
            w.play()
            panel.idle_timer.start(5)
            self.wait_for(lambda: w.fx_panel is None)
            w.play()
            self.wait_for(lambda: w.playing)
            self.assertIsNot(w.fx_panel, panel)
            self.assertEqual(invoke.call_count, 1)
            self.assertTrue(w.insert_cache.used)
            w.load_project(Project("Next", 120, 4, [Track("audio", "B")]), clean=True, confirm=False)
            self.assertIsNone(w.fx_panel)
            self.assertEqual(w.insert_cache.used, 0)

    def test_seek_during_prepare_and_cancel_do_not_restart_worker(self):
        w = self.w
        entered, stopped = Event(), Event()

        def await_stop(req, bus, cancel):
            entered.set()
            if cancel.wait(4):
                stopped.set()
            raise fx.Cancelled()

        with patch.object(fx, "invoke", side_effect=await_stop) as invoke:
            w.play()
            self.wait_for(entered.is_set)
            token = w.play_token
            for tick in (100, 200, 300):
                w.seek(tick)
            self.assertTrue(w.preparing)
            self.assertEqual(w.song_tick, 300)
            self.assertEqual(w.play_token, token)
            w.play()
            self.wait_for(stopped.is_set)
            self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
            self.app.processEvents()
            self.assertEqual(invoke.call_count, 1)
            self.assertFalse(w.playing or w.preparing)
            self.assertEqual(w.insert_cache.used, 0)

    def test_master_jitter_does_not_send_dry_or_accept_pre_seek_reply(self):
        host = LiveRack(self.w)
        monitor = Monitor(self.w, host, [])
        self.addCleanup(monitor.pause)
        dry = audio.PlaybackMix([], BLOCK * 5, {}, False)
        monitor.prepare((dry, audio.PlaybackMix([], 0, {}, False), 1.0))
        player = Mock()
        ch = player.init.return_value.mixer.Channel.return_value
        ch.get_queue.return_value = None
        ch.get_busy.return_value = False
        monitor.start(0, player)
        monitor.timer.stop()
        host.pending = False
        wet = np.zeros((BLOCK, 2), np.float32)
        host.received.emit(dict(seq=monitor.seq, audio=wet))
        self.assertEqual(ch.queue.call_count, 1)
        with patch("studio.live_fx.time.monotonic", return_value=host.sent_at + .046):
            monitor.feed()
        self.assertEqual(ch.queue.call_count, 1)
        self.assertFalse(monitor.late)
        old = monitor.seq
        monitor.start(BLOCK * 2, player)
        monitor.timer.stop()
        host.pending = False
        host.received.emit(dict(seq=old, audio=wet))
        self.assertEqual(ch.queue.call_count, 1)
        monitor.feed()
        host.pending = False
        host.received.emit(dict(seq=monitor.seq, audio=wet))
        self.assertEqual(ch.queue.call_count, 2)
        self.assertEqual(monitor.queued, BLOCK * 2)

    def test_vocal_edit_preloads_host_keeps_backing_and_master(self):
        from studio.project import render_key
        from studio.score import Note
        w = self.w
        clip = Clip("lead", notes=[Note(0, 480, 60)])
        lead = Track("midi", "lead", [clip], effects=[insert()], gain=.5, pan=1)
        w.load_project(Project("Song", 120, 4, [lead, self.track], master_effects=[insert()]),
                       clean=True, confirm=False)
        path = self.track.clips[0].path
        key = render_key(w.project.score(lead, clip))
        starts = []

        def ensure(host, chain, post):
            if not host.proc:
                starts.append((chain, post))
                host.proc = Mock()
                host.post_indices = [1]

        with patch.object(LiveRack, "ensure", ensure), patch.object(Monitor, "start") as start, \
                patch.object(fx, "invoke", side_effect=lambda req, bus, **kw: bus) as invoke:
            # An idle master may already exist when the user edits a vocal.
            w.transport_rack()
            self.assertEqual(w.fx_panel.tid, MASTER)
            w.wait_for_vocal()
            w.preload_edit_rack(lead)
            self.assertTrue(w.waiting_for_vocal)
            self.assertEqual(starts, [(lead.effects, w.project.master_effects)])
            panel = w.fx_panel
            self.assertFalse(panel.isVisible())
            self.assertEqual(panel.tid, lead.id)
            for i in range(2):
                w.pending = lead.id, clip.id, key, False
                w.job = ("svs", w.rev, {})
                w.accept_result(dict(audio=path))
                if i:
                    self.wait_for(lambda: panel.buffers is not None)
                    self.assertFalse(w.playing)
                    start.assert_called_once()
                    w.play()
                self.wait_for(lambda: w.playing)
                self.assertIs(panel, w.fx_panel)
                self.assertTrue(panel.monitor.automatic)
                self.assertIn(self.track.id, panel.monitor.backing.gains)
                np.testing.assert_allclose(panel.monitor.gain, [0, .5])
                self.assertEqual(len(starts), 1)
                self.assertEqual(invoke.call_count, 1)
                w.play()
                self.assertTrue(panel.idle_timer.isActive())
            self.assertEqual(start.call_count, 2)

    def test_edit_route_respects_user_panel_mute_and_project_switch(self):
        from copy import deepcopy
        w = self.w
        second = Track("audio", "second", [Clip.wave("audio", self.track.clips[0].path)],
                       effects=[insert()])
        w.load_project(Project("Song", 120, 4, [self.track, second]), clean=True, confirm=False)
        self.addCleanup(lambda: setattr(w, "saved", w.project.data()))
        p = deepcopy(w.project)
        p.tracks[0].clips[0].start = 480
        w.commit(p)
        w.transport_rack()
        self.assertEqual(w.live_track(), self.track.id)
        w.pick(second.id, second.clips[0].id)
        self.assertEqual(w.live_track(), self.track.id)
        w.set_track(self.track.id, "mute", True)
        w.transport_rack()
        self.assertIsNone(w.fx_panel)
        w.open_fx(MASTER)
        explicit = w.fx_panel
        w.preload_edit_rack(second)
        self.assertIs(explicit, w.fx_panel)
        explicit.close()
        w.transport_rack()
        self.assertEqual(w.live_track(), second.id)
        w.load_project(Project("Next", 120, 4, [Track("audio", "B")]), clean=True, confirm=False)
        self.assertIsNone(w.fx_panel)
        self.assertIsNone(w.edit_fx_tid)

    def test_automatic_rack_failure_retries_offline_without_dry_playback(self):
        w = self.w
        w.edit_fx_tid = self.track.id
        with patch.object(LiveRack, "ensure"), patch.object(Monitor, "start"), \
                patch.object(fx, "invoke", side_effect=lambda req, bus, **kw: bus + .25) as invoke, \
                patch.object(w.player, "play", return_value=True) as play:
            w.play()
            self.wait_for(lambda: w.playing)
            play.assert_not_called()
            w.fx_panel.host.fail("latency compensation")
            self.wait_for(lambda: w.playing)
            self.assertIsNone(w.fx_panel)
            self.assertEqual(invoke.call_count, 1)
            np.testing.assert_allclose(play.call_args.args[0].block(0, 1), .25)
            w.stop()
            w.preload_edit_rack(self.track)
            self.assertIsNone(w.fx_panel)

    def test_seek_primes_only_recent_track_history_once(self):
        import base64
        w = self.w
        data = np.full((audio.RATE * 4, 2), .25, np.float32)
        with patch.object(audio, "read_audio", return_value=data):
            buffers = stems(w.project, self.track.id, {}, None, True, False, {}, interactive=True)
        host = LiveRack(w)
        monitor = Monitor(w, host, self.track.effects)
        self.addCleanup(monitor.pause)
        monitor.prepare(buffers)
        player = Mock()
        ch = player.init.return_value.mixer.Channel.return_value
        ch.get_queue.return_value = None
        with patch.object(host, "request") as request:
            monitor.start(3 * audio.RATE, player)
            history = np.frombuffer(base64.b64decode(request.call_args.kwargs["prime"]), "<f4")
            self.assertEqual(len(history), 4 * audio.RATE)
            np.testing.assert_allclose(history, .25)
            monitor.feed()
            self.assertNotIn("prime", request.call_args.kwargs)
            monitor.start(0, player)
            self.assertNotIn("prime", request.call_args.kwargs)
