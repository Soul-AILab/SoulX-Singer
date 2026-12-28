import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer, Qt, QPointF
from PySide6.QtWidgets import QApplication, QSlider
import soundfile as sf

from studio import audio, fx
from studio.live_fx import BLOCK, block_at, stems
from studio.project import Clip, Project, Track
from studio.workstation import Workstation


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class LiveEffects(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=root.name)
        env.start()
        self.addCleanup(env.stop)
        path = Path(root.name) / "dry.wav"
        sf.write(path, np.full((audio.RATE, 2), 0.25), audio.RATE)
        self.track = Track("vocal", "lead", [Clip.wave("voice", path)], gain=0.5)
        other = Track("audio", "band", [Clip.wave("band", path)])
        self.project = Project("Live", 120, 4, [self.track, other])

    def rack(self):
        w = Workstation()
        w.load_project(self.project, clean=True, confirm=False)
        w.show()
        w.effects()
        rack = w.fx_panel
        self.addCleanup(w.close)
        self.addCleanup(lambda: setattr(w, "saved", w.project.data()))
        self.addCleanup(w.stop)
        return rack

    def test_stems_pre_fader_and_mute(self):
        self.track.mute = True
        self.track.effects = [
            dict(id="missing", name="missing", params={}, enabled=True)
        ]
        dry, backing, gain = stems(
            self.project, self.track.id, {}, True, True, False, {}
        )
        np.testing.assert_allclose(dry, 0.25)
        np.testing.assert_allclose(backing, 0.25)
        self.assertEqual(gain, 0.5)
        self.assertTrue(self.track.mute)
        self.assertTrue(self.track.effects)
        self.track.solo = True
        _, backing, _ = stems(self.project, self.track.id, {}, True, True, False, {})
        self.assertEqual(len(backing), 0)

    def test_wrap_short_loop_and_end_padding(self):
        data = np.repeat(np.arange(9)[:, None], 2, axis=1)
        out = block_at(data, 5, (3, 6))
        self.assertEqual(out.shape, (BLOCK, 2))
        np.testing.assert_array_equal(out[:, 0], np.resize([5, 3, 4], BLOCK))
        np.testing.assert_array_equal(block_at(data, 8, (7, 10))[:4, 0], [8, 0, 7, 8])
        np.testing.assert_array_equal(block_at(data, 8)[:4, 0], [8, 0, 0, 0])

    def test_modeless_apply_close_and_undo(self):
        plugins = {"a": dict(name="A", path="a", defaults={"gain": 0.5})}
        with patch.object(fx, "registry", return_value=plugins):
            rack = self.rack()
            w = rack.window_main
            self.assertFalse(rack.isModal())
            rack.add()
            self.assertEqual(len(w.pair()[0].effects), 1)
            slider = rack.scroll.findChild(QSlider)
            slider.setValue(600)
            slider.setValue(800)
            self.assertEqual(w.pair()[0].effects[0]["params"]["gain"], 0.8)
            w.undo(False)
            self.assertEqual(rack.chain[0]["params"], {})
            with (
                patch.object(rack.host, "ensure"),
                patch.object(rack.host, "send") as send,
            ):
                rack.native()
                w.pick(w.project.tracks[1].id, None)
                self.assertTrue(rack.isVisible())
                QTimer.singleShot(
                    10,
                    lambda: rack.message(
                        dict(closed=0, params={"gain": 0.1}, state="YWJj")
                    ),
                )
                self.assertTrue(w.flush_fx())
                send.assert_called_with(close=True)
            rack.close()
            self.assertIsNone(w.fx_panel)
            restored = Project.decode(w.project.data())
            self.assertEqual(restored.tracks[0].effects[0]["state"], "YWJj")
            self.assertFalse(restored.tracks[1].effects)

    def test_drop_releases_pointer_for_next_click(self):
        plugins = {"a": dict(name="A", path="a", defaults={})}
        with patch.object(fx, "registry", return_value=plugins):
            rack = self.rack()
            view = rack.list
            event = Mock()
            event.source.return_value = rack.library
            event.position.return_value = QPointF(10, 10)
            view.setState(view.State.DraggingState)
            view.dropEvent(event)
            event.accept.assert_called_once()
            self.assertEqual(view.state(), view.State.NoState)
            self.assertEqual(rack.window_main.pair()[0].effects[0]["id"], "a")

    def test_track_strip_actions(self):
        plugins = {k: dict(name=k, path=k, defaults={}) for k in ("a", "b")}
        with patch.object(fx, "registry", return_value=plugins):
            rack = self.rack()
            w = rack.window_main
            row = w._track_rows[0]
            row["disclosure"].click()
            view = row["strip"].list
            self.assertTrue(view.isVisible())
            self.assertGreater(row["lane"].height(), w.track_height)
            view.insertRequested.emit("a", 0)
            view.insertRequested.emit("b", 0)
            view.moveRequested.emit(1, 0)
            self.assertEqual([item["id"] for item in rack.chain], ["a", "b"])
            view.item(0).setCheckState(Qt.Unchecked)
            self.assertFalse(w.pair()[0].effects[0]["enabled"])
            self.assertEqual(rack.list.item(0).checkState(), Qt.Unchecked)
            view.removeRequested.emit(1)
            self.assertEqual(len(w.pair()[0].effects), 1)
            w.resize_tracks(1.4)
            self.assertEqual(row["head"].height(), row["lane"].height())
            row["disclosure"].click()
            self.assertEqual(row["lane"].height(), round(w.track_height))

    def test_cancel_install_and_scan(self):
        rack = self.rack()
        import sys

        def slow(cancel, progress):
            progress("测试组件")
            fx.run([sys.executable, "-c", "import time;time.sleep(8)"], 12, cancel)

        with patch.object(fx, "install", slow):
            rack.install.click()
            wait(100)
            self.assertTrue(rack.bar.isVisible())
            self.assertIn("测试组件", rack.status.text())
            rack.stop.click()
            wait(350)
            self.assertFalse(rack.busy)
            self.assertIn("取消", rack.status.text())
        with patch.object(
            fx,
            "scan",
            lambda roots, cancel, progress, force: slow(
                cancel, lambda txt: progress(2, 5, 2, 1, txt)
            ),
        ):
            rack.start([Path("test")])
            wait(80)
            self.assertIn("2/5", rack.status.text())
            self.assertEqual(rack.bar.value(), 2)
            rack.close()
            self.assertIsNone(rack.window_main.fx_panel)
            wait(400)
            self.assertTrue(rack.cancel.is_set())

    def test_cache_modified_files_and_force(self):
        path = Path(os.environ["SOULX_STUDIO_HOME"]) / "test.vst3"
        path.write_bytes(b"abc")
        events = []
        with patch.object(
            fx, "invoke", return_value=[dict(name="a", defaults={})]
        ) as probe:
            for _ in range(2):
                fx.scan([path], Event(), lambda *args: events.append(args))
            self.assertEqual(events[-1][:4], (1, 1, 1, 1))
            self.assertEqual(probe.call_count, 1)
            path.write_bytes(b"changed")
            fx.scan([path], Event())
            fx.scan([path], Event(), force=True)
            self.assertEqual(probe.call_count, 3)
            self.assertEqual(len(fx.registry()), 1)

    def test_late_insert_keeps_backing_discards_stale_and_recovers_in_loop(self):
        rack = self.rack()
        monitor = rack.monitor
        host = rack.host
        player = Mock()
        pg = player.init.return_value
        pg.sndarray.make_sound.side_effect = lambda data: data
        ch = pg.mixer.Channel.return_value
        ch.get_queue.return_value = None
        ch.get_busy.return_value = True
        dry = np.full((BLOCK * 3, 2), 0.25, dtype=np.float32)
        wet = dry * 2
        monitor.prepare((dry, dry * 0.5, 0.5))
        monitor.loop = (0, BLOCK * 3)
        changes = []
        monitor.late_changed.connect(changes.append)
        monitor.start(0, player)
        monitor.timer.stop()

        def deliver(seq):
            host.pending = False
            host.received.emit(dict(seq=seq, audio=wet[:BLOCK]))
            monitor.feed()

        def verify(level):
            pcm = ch.queue.call_args.args[0]
            np.testing.assert_allclose(pcm[64:] / 32767, level, atol=0.00004)

        seq = monitor.seq
        deliver(seq)
        verify(0.375)
        host.sent_at -= 1
        monitor.feed()
        verify(0.25)
        self.assertEqual(monitor.next, BLOCK * 2)
        monitor.feed()
        verify(0.25)
        self.assertEqual(monitor.next, 0)
        deliver(seq)
        self.assertEqual(ch.queue.call_count, 3)
        self.assertTrue(host.pending)
        deliver(monitor.seq)
        verify(0.375)
        self.assertEqual(changes, [True, False])
        monitor.pause()

    def test_host_failure_preserves_mix_until_restart(self):
        rack = self.rack()
        w = rack.window_main
        rack.chain.append(dict(id="test", name="FX", params={}, enabled=True))
        before = w.project.data()
        with patch.object(rack.host, "ensure") as ensure:
            rack.monitor.prepare(stems(self.project, self.track.id, {}, True, True, False, {}))
            rack.resume()
            rack.host.fail("test failure")
            wait(140)
            self.assertTrue(w.playing)
            self.assertTrue(rack.monitor.offline)
            self.assertGreater(w.song_tick, 0)
            self.assertIn("test failure", w.statusBar().currentMessage())
            self.assertFalse(rack.host.pending)
            self.assertEqual(w.project.data(), before)
            w.stop()
            rack.resume()
            self.assertFalse(rack.monitor.offline)
            self.assertTrue(rack.host.pending)
            self.assertEqual(ensure.call_count, 2)

    @unittest.skipUnless(os.getenv("SOULX_TEST_VST3"), "supply a trusted VST3 effect")
    def test_stream_seek_and_bypass(self):
        _, count, errors = fx.scan([Path(os.environ["SOULX_TEST_VST3"])], Event())
        self.assertTrue(count, errors)
        rack = self.rack()
        rack.add()
        packets = []
        rack.host.received.connect(
            lambda msg: packets.append(msg) if "audio" in msg else None
        )
        w = rack.window_main
        w.play()
        for _ in range(100):
            wait(50)
            if len(packets) > 4:
                break
        self.assertGreater(len(packets), 4, rack.status.text())
        self.assertTrue(w.playing)
        rack.list.item(0).setCheckState(Qt.Unchecked)
        w.loop.setChecked(True)
        w.seek(480)
        seq = rack.monitor.seq
        wait(180)
        self.assertGreater(w.song_tick, 480)
        self.assertEqual(packets[-1]["seq"], seq)
        np.testing.assert_allclose(packets[-1]["audio"], 0.25)
        w.stop()
        rack.monitor.receive(packets[-1])
        self.assertIsNone(rack.monitor.channel)
        rack.close()
        self.assertIsNone(rack.host.proc)

    def test_audio_double_click_menu_pause_and_footer(self):
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QMenu

        w = self.rack().window_main
        w.fx_panel.close()
        w.set_editor_visible(False)
        lane = w.lanes[-1]
        self.app.processEvents()
        c = lane.track.clips[0]
        pt = lane.bounds(c).center().toPoint()
        actions = []

        def inspect():
            popup = self.app.activePopupWidget()
            if isinstance(popup, QMenu):
                actions.extend(a.text() for a in popup.actions())
                popup.close()

        QTimer.singleShot(30, inspect)
        lane._show_context_menu(lane.mapToGlobal(pt), c, 0)
        self.assertTrue(actions)
        self.assertNotIn("轨道设置…", actions)
        QTest.mouseDClick(lane, Qt.LeftButton, pos=pt)
        self.app.processEvents()
        self.assertTrue(w.pages.isVisible())
        self.assertEqual(w.target, (lane.track.id, c.id))
        self.assertTrue(w.footer_link.isVisible())
        bar = w.statusBar()
        self.assertLess(abs(w.footer_link.geometry().center().x() - bar.width()/2), 3)
        with patch("studio.meter.QDesktopServices.openUrl") as open_link:
            w.footer_link.linkActivated.emit("other")
            self.assertEqual(open_link.call_args.args[0].toString(), "https://www.loxinity.com/")
        w.status("X" * 400)
        self.assertTrue(w.footer_link.isHidden())
        w.play()
        for _ in range(100):
            wait(20)
            if max(w.meter_display.peak) > -60:
                break
        self.assertTrue(w.playing)
        self.assertTrue(w.footer_link.isVisible())
        self.assertGreater(min(w.meter_display.peak), -60)
        w.play()
        self.assertFalse(w.playing)
        self.assertEqual(bar.currentMessage(), "已暂停")

    def test_master_persistence_and_headroom(self):
        from studio.project import MASTER, mixdown
        from studio.export import select, Options

        p = self.project
        track = p.tracks[0]
        track.gain = 2
        track.effects = [dict(id="t", name="track", enabled=True, params={})]
        p.master_effects = [dict(id="m", name="master", enabled=True, params={})]
        p.validate()
        path = Path(track.clips[0].path).with_suffix(".sxstudio")
        p.save(path)
        self.assertEqual(Project.open(path).master_effects, p.master_effects)
        target = (track.id, track.clips[0].id)
        self.assertEqual(select(p, target, Options("mix")).master_effects, p.master_effects)
        for o in (Options("mix", dry=True), Options("track"), Options("clip"), Options("stems")):
            self.assertFalse(select(p, target, o).master_effects)
        calls = []

        def process(chain, bus, rate):
            calls.append((chain[0]["id"], bus[0, 0]))
            return bus * (2 if chain[0]["id"] == "t" else .5)

        with patch.object(fx, "process", process):
            y = mixdown(p, {})
            self.assertEqual(calls, [("t", .25), ("m", 1.25)])
            self.assertEqual(y[0, 0], .625)
            self.assertEqual(len(y), 5 * audio.RATE)
            dry, backing, _ = stems(p, MASTER, {}, True, True, False, {}, interactive=True)
            self.assertIsInstance(dry, audio.PlaybackMix)
            self.assertEqual(dry[0, 0], 1.25)
            self.assertEqual(len(backing), 0)
            self.assertEqual(len(calls), 3)
        p.master_effects = [{}]
        with self.assertRaises(ValueError):
            p.validate()

    def test_master_switch_and_undo(self):
        from studio.project import MASTER

        with patch.object(fx, "registry", return_value={"a": dict(name="A", path="a", defaults={})}):
            panel = self.rack()
            w = panel.window_main
            panel.bus_button.click()
            master = w.fx_panel
            self.assertEqual(master.tid, MASTER)
            master.add()
            self.assertEqual(len(w.project.master_effects), 1)
            self.assertFalse(w.pair()[0].effects)
            w.undo(False)
            self.assertFalse(w.project.master_effects)
            self.assertFalse(master.chain)
            master.bus_button.click()
            self.assertEqual(w.fx_panel.tid, w.target[0])
            w.meter_display.click()
            self.assertEqual(w.fx_panel.tid, MASTER)

    @unittest.skipUnless(os.getenv("SOULX_TEST_VST3"), "supply a trusted VST3 effect")
    def test_two_racks_and_closed_master_playback(self):
        from studio.project import MASTER

        _, count, errors = fx.scan([Path(os.environ["SOULX_TEST_VST3"])], Event())
        self.assertTrue(count, errors)
        track = self.rack()
        w = track.window_main
        track.add()
        track.bus_button.click()
        w.fx_panel.add()
        w.fx_panel.bus_button.click()
        w.play()
        for combined in (True, False):
            panel = w.fx_panel
            packets = []
            panel.host.received.connect(lambda msg: packets.append(msg) if "audio" in msg else None)
            for _ in range(100):
                wait(50)
                if len(packets) > 4:
                    break
            self.assertGreater(len(packets), 4, panel.status.text())
            self.assertEqual(panel.monitor.combined, combined)
            self.assertTrue(w.playing)
            self.assertFalse(panel.monitor.offline)
            if combined:
                self.assertEqual(panel.host.post_indices, [1])
                panel.close()
                self.assertEqual(w.fx_panel.tid, MASTER)
                self.assertFalse(w.fx_panel.isVisible())
            else:
                w.preview_fader(self.track.id, "gain", 0.4)
                self.assertEqual(panel.monitor.dry.gains[self.track.id], 0.4)
