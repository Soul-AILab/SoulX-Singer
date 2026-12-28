"""Transport, direct manipulation and live output regression tests."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pygame
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import soundfile as sf

from studio import audio, fx
from studio.live_fx import BLOCK, block_at, stems
from studio.project import Clip, Project, Track, mixdown
from studio.track_edit import HeightGrip
from studio.workstation import Workstation


class DirectControls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.app = QApplication.instance() or QApplication([])
        self.w = w = Workstation()
        source = Path(tmp.name) / "constant.wav"
        sf.write(source, np.full((audio.RATE * 4, 2), 0.25), audio.RATE)
        a = Track("audio", "a", [Clip.wave("a", source)])
        b = Track("audio", "b", [Clip.wave("b", source)], gain=0.5)
        w.load_project(Project("test", 120, 4, [a, b]), clean=True, confirm=False)
        w.show()
        w.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        w = self.w
        if w.take:
            w.abort_record("test")
        w.stop()
        w.saved = w.project.data()
        w.close()
        self.app.processEvents()

    def test_space_finishes_audio_and_midi_in_place(self):
        w = self.w
        w.record(w.target[0])
        QTest.qWait(180)
        self.assertIsNotNone(w.take)
        self.assertIn("停止", w.play_btn.text())
        rec = w._track_rows[0]["rec"]
        rec.setFocus()
        QTest.keyClick(rec, Qt.Key_Space)
        self.assertIsNone(w.take)
        self.assertIn("播放", w.play_btn.text())
        self.assertEqual(len(w.project.tracks[0].clips), 2)
        self.assertFalse(w.playing)
        w.add_track("midi")
        w.record(w.target[0])
        QTest.keyPress(w, Qt.Key_A)
        QTest.qWait(90)
        QTest.keyClick(w, Qt.Key_Space)
        QTest.keyRelease(w, Qt.Key_A)
        self.assertIsNone(w.take)
        self.assertEqual(w.pair()[1].notes[0].pitch, 60)
        self.assertFalse(w.playing)

    def test_independent_boundary_with_inserts_and_reset(self):
        w = self.w
        a, b = w._track_rows
        base = a["head"].height()
        for row, top in ((a, False), (b, True)):
            head = row["head"]
            grip = head.childAt(head.width() // 2, 2 if top else head.height() - 2)
            self.assertIsInstance(grip, HeightGrip)
            pos = grip.rect().center()
            QTest.mousePress(grip, Qt.LeftButton, pos=pos)
            QTest.mouseMove(grip, pos + QPoint(0, 30))
            QTest.mouseRelease(grip, Qt.LeftButton)
            self.app.processEvents()
            base += 30
            self.assertEqual(a["head"].height(), base)
            self.assertEqual(a["lane"].height(), base)
            self.assertEqual(b["head"].height(), w.default_height)
        w.toggle_fx_strip(a["id"])
        self.assertEqual(a["lane"].height(), base + a["strip"].height())
        w.toggle_fx_strip(a["id"])
        QTest.mouseDClick(grip, Qt.LeftButton)
        self.assertEqual(a["head"].height(), w.default_height)
        w.resize_row(b["id"], 180)
        w.resize_tracks(1.1)
        self.assertEqual(b["lane"].height(), 198)
        w.restore_track_heights()
        self.assertEqual(b["lane"].height(), w.default_height)
        self.assertFalse(w.history)

    def test_numeric_entry_commit_cancel_and_range(self):
        w = self.w
        field = w._track_rows[0]["mixer"].readout
        for text, key, expected in (
            ("135", Qt.Key_Return, 135),
            ("65", Qt.Key_Escape, 135),
            ("0", Qt.Key_Enter, 0),
            ("200", Qt.Key_Return, 200),
        ):
            QTest.mouseDClick(field, Qt.LeftButton)
            QTest.keyClicks(field, text)
            QTest.keyClick(field, key)
            self.assertEqual(field.text(), f"{expected}%")
            self.assertEqual(w.pair()[0].gain, expected / 100)
        QTest.mouseDClick(field, Qt.LeftButton)
        QTest.keyClicks(field, "201")
        QTest.keyClick(field, Qt.Key_Return)
        self.assertEqual(w.pair()[0].gain, 2)
        QTest.keyClick(field, Qt.Key_Escape)
        self.assertEqual(len(w.history), 3)
        w.undo(False)
        self.assertEqual(field.text(), "0%")

    def test_transport_follows_audio_when_device_clock_drifts(self):
        player = audio.Player()
        player.channel = Mock()
        player.producer = Mock()
        player.producer.is_alive.return_value = True
        player.submitted = (audio.RATE * 5, audio.RATE * 5 + 300)
        # The penultimate block is still playing. Do not jump to the end.
        self.assertLess(player.playback_time(6), 5)
        self.assertAlmostEqual(player.playback_time(4), 5 - player.stream_frames / audio.RATE)
        player.producer.is_alive.return_value = False
        player.channel.get_queue.return_value = None
        player.channel.get_busy.return_value = True
        end = player.submitted[1] / audio.RATE
        self.assertLess(player.playback_time(6), end)
        self.assertEqual(player.playback_time(4), 5)
        player.channel.get_busy.return_value = False
        self.assertEqual(player.playback_time(4), end)
        player.producer = None
        self.assertEqual(player.playback_time(4), 4)

    def test_sdl_samples_change_before_mouse_release_without_seek(self):
        w = self.w

        def expect_level(expected):
            # Allow both the mix worker and the SDL queue producer to run.
            # QTest.qWait can hold the GIL between successive event dispatches.
            actual = None
            for _ in range(100):
                loop = QEventLoop()
                QTimer.singleShot(10, loop.quit)
                loop.exec()
                self.assertIsNone(w.player.error)
                if not w.playing:
                    continue
                sound = w.player.channel.get_sound()
                if sound is not None:
                    actual = pygame.sndarray.array(sound)[-1] / 32767
                    if np.allclose(actual, expected, atol=0.001):
                        return
            self.fail(
                f"Expected {expected}, got {actual} · {w.statusBar().currentMessage()}"
            )

        w.play()
        expect_level([0.375, 0.375])
        start = w.started
        token = w.play_token
        vol = w._track_rows[0]["vol"]
        point = vol.rect().center()
        QTest.mousePress(vol, Qt.LeftButton, pos=point)
        QTest.mouseMove(vol, QPoint(0, point.y()))
        self.assertTrue(vol.isSliderDown())
        expect_level([0.125, 0.125])
        self.assertFalse(w.history)
        QTest.mouseRelease(vol, Qt.LeftButton, pos=QPoint(0, point.y()))
        self.assertEqual(len(w.history), 1)
        w._track_rows[1]["pan"].setValue(100)
        expect_level([0, 0.125])
        self.assertEqual((start, token), (w.started, w.play_token))
        self.assertTrue(w.playing)
        w.stop()
        self.assertIsNone(w.player.producer)
        np.testing.assert_allclose(np.asarray(w.signal_cache), mixdown(w.project, {}))

    def test_live_backing_wrap_click_and_post_insert_volume(self):
        w = self.w
        a, b = w.project.tracks
        args = (w.project, a.id, {}, True, True, True, {})
        buffers = stems(*args, interactive=True)
        _, backing, _ = stems(*args)
        loop = (112, 264)
        np.testing.assert_allclose(
            block_at(buffers[1], 220, loop), block_at(backing, 220, loop)
        )
        w.effects()
        panel = w.fx_panel
        panel.buffers = buffers
        panel.monitor.prepare(buffers)
        w.preview_fader(a.id, "pan", -1)
        w.preview_fader(b.id, "gain", 0)
        np.testing.assert_allclose(panel.monitor.gain, [1, 0])
        self.assertEqual(panel.monitor.backing.gains[b.id], 0)
        np.testing.assert_allclose(
            panel.monitor.backing[:BLOCK], backing[:BLOCK] - 0.125, atol=1e-6
        )

    def test_long_loop_reads_only_one_block(self):
        end = audio.RATE * 300
        bus = audio.PlaybackMix([], end, {}, False)
        with patch.object(bus, "block", wraps=bus.block) as read:
            block_at(bus, end - 30, (0, end))
            self.assertEqual(
                [c.args[:2] for c in read.call_args_list],
                [(end - 30, 30), (0, BLOCK - 30)],
            )

    def test_strip_only_opens_native_editor_and_releases_hidden_rack(self):
        w = self.w
        tid = w.target[0]
        with (
            patch.object(
                fx,
                "registry",
                return_value={"a": dict(name="A", path="a", defaults={})},
            ),
            patch("studio.live_fx.LiveRack.ensure"),
            patch("studio.live_fx.LiveRack.send") as send,
        ):
            w.edit_insert(tid, "insert", 0, "a")
            w.toggle_fx_strip(tid)
            strip = w._track_rows[0]["strip"].list
            strip.itemDoubleClicked.emit(strip.item(0))
            rack = w.fx_panel
            send.assert_called_with(open=0)
            self.assertFalse(rack.isVisible())
            rack.message(dict(closed=0, params={}, state="YWJj"))
            self.app.processEvents()
            self.assertIsNone(w.fx_panel)
            self.assertEqual(w.pair()[0].effects[0]["state"], "YWJj")
            w.open_fx(tid, 0)
            w.open_fx(tid)
            self.assertTrue(w.fx_panel.isVisible())
            w.fx_panel.message(dict(closed=0, params={}, state="YWJj"))
            self.app.processEvents()
            self.assertTrue(w.fx_panel.isVisible())

    def switch_language(self, code="en", restart=True):
        action = next(a for a in self.w.language_menu.actions() if a.data() == code)
        seen = []

        def respond():
            dialog = self.app.activeModalWidget()
            now = next(b for b in dialog.buttons() if b.text() == "立即重启")
            seen.append(now.isEnabled())
            if restart and now.isEnabled():
                now.click()
            else:
                QTest.keyClick(dialog, Qt.Key_Escape)

        QTimer.singleShot(0, respond)
        action.trigger()
        return seen

    def test_language_restart_later_and_busy(self):
        w = self.w
        with patch("studio.i18n.start_replacement") as launch:
            self.assertEqual(self.switch_language(restart=False), [True])
            self.assertTrue(w.isVisible())
            self.assertEqual(w.settings["ui_language"], "en")
            w.record(w.target[0])
            self.assertEqual(self.switch_language(), [False])
            self.assertIsNotNone(w.take)
            w.abort_record("test")
            launch.assert_not_called()

    def test_language_restart_cancel_then_save(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        w = self.w
        w.add_track("midi")
        path = str(Path(os.environ["SOULX_STUDIO_HOME"]) / "语言 test.sxstudio")
        with (
            patch("studio.i18n.start_replacement") as launch,
            patch.object(
                QMessageBox,
                "question",
                side_effect=[QMessageBox.Cancel, QMessageBox.Save],
            ),
            patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")),
        ):
            self.switch_language()
            launch.assert_not_called()
            self.assertTrue(w.isVisible())
            self.assertFalse(w.restart_on_close)
            self.switch_language()
            launch.assert_called_once_with(w)
            self.assertEqual(w.file, path)
            self.assertEqual(len(Project.open(path).tracks), 3)
            self.assertFalse(w.isVisible())

    def test_language_restart_failure_and_tracking_current_project(self):
        w = self.w
        file = Path(os.environ["SOULX_STUDIO_HOME"]) / "current project.sxstudio"
        w.file = str(file)
        self.assertTrue(w.save())
        with (
            patch("PySide6.QtCore.QProcess") as proc,
            patch.object(w, "warn") as warn,
        ):
            proc.return_value.startDetached.return_value = False
            self.switch_language()
            warn.assert_called_once()
            self.assertTrue(w.isVisible())
        with patch("PySide6.QtCore.QProcess") as process:
            process.return_value.startDetached.return_value = True
            self.switch_language()
            args = process.return_value.setArguments.call_args.args[0]
            self.assertEqual(args[-1], str(file))
            self.assertNotIn("--design", args)
            self.assertFalse(w.isVisible())

    def test_language_save_failure_reverts_and_matching_language_skips_restart(self):
        w = self.w
        group = w.language_group
        with patch("studio.i18n.prompt_restart") as ask:
            group.checkedAction().trigger()
            with (
                patch.object(w, "settings_save", side_effect=OSError("full")),
                patch.object(w, "warn") as warn,
            ):
                next(a for a in group.actions() if a.data() == "en").trigger()
                warn.assert_called_once()
            self.assertEqual(w.settings["ui_language"], "zh")
            self.assertEqual(group.checkedAction().data(), "zh")
            ask.assert_not_called()

    def test_delete_after_record_only_removes_the_new_clip(self):
        w = self.w
        w.add_track("vocal")
        row = w._track_rows[-1]
        QTest.mouseClick(row["name"], Qt.LeftButton)
        QTest.keyClick(row["name"], Qt.Key_Asterisk)
        QTest.qWait(160)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Space)
        take = w.target
        self.assertIsNotNone(take[1])
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Backspace)
        self.assertEqual([t.id for t in w.project.tracks][-1], row["id"])
        self.assertEqual(w.target, (take[0], None))
        w.undo(False)
        self.assertEqual(w.target, take)
        self.assertTrue(Path(w.pair()[1].path).exists())

    def test_delete_after_button_stop_preserves_existing_clips_and_mix(self):
        w = self.w
        row = w._track_rows[0]
        row["vol"].setValue(73)
        original = w.project.data()
        QTest.mouseClick(row["name"], Qt.LeftButton)
        QTest.mouseClick(row["rec"], Qt.LeftButton)
        QTest.qWait(160)
        QTest.mouseClick(row["rec"], Qt.LeftButton)
        self.assertEqual(len(w.pair()[0].clips), 2)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Delete)
        self.assertEqual(w.project.data(), original)

    def test_delete_after_midi_take_keeps_track(self):
        w = self.w
        w.add_track("midi")
        row = w._track_rows[-1]
        QTest.mouseClick(row["name"], Qt.LeftButton)
        w.record(row["id"])
        QTest.keyPress(w, Qt.Key_A)
        QTest.qWait(90)
        QTest.keyRelease(w, Qt.Key_A)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Asterisk)
        self.assertTrue(w.pair()[1].notes)
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Delete)
        self.assertEqual(w.target, (row["id"], None))
        self.assertEqual(len(w.project.tracks), 3)

    def test_track_name_double_click(self):
        from PySide6.QtWidgets import QLineEdit

        w = self.w
        row = w._track_rows[1]

        def edit(text, key):
            QTest.mouseDClick(row["name"], Qt.LeftButton)
            field = self.app.focusWidget()
            self.assertIsInstance(field, QLineEdit)
            self.assertEqual(field.selectedText(), w.project.tracks[1].name)
            QTest.keyClick(field, Qt.Key_Backspace)
            field.insert(text)
            QTest.keyClick(field, key)
            self.app.processEvents()
            self.assertIsNone(w.header_drag)

        edit("  和声  ", Qt.Key_Return)
        self.assertEqual(w.target[0], row["id"])
        self.assertEqual(row["name"].text(), "和声")
        edit("取消", Qt.Key_Escape)
        edit("  ", Qt.Key_Enter)
        self.assertEqual(w.project.tracks[1].name, "和声")
        self.assertEqual(len(w.history), 1)
        w.undo(False)
        self.assertEqual(w.project.tracks[1].name, "b")

    def test_track_name_leaving_editor_during_playback(self):
        from studio.track_edit import TrackNameEdit

        w = self.w
        w.play()
        for _ in range(80):
            if w.playing:
                break
            loop = QEventLoop()
            QTimer.singleShot(15, loop.quit)
            loop.exec()
        self.assertTrue(w.playing)
        token = w.play_token
        name = w._track_rows[0]["name"]
        for value in (None, "New vocal"):
            QTest.mouseDClick(name, Qt.LeftButton)
            field = self.app.focusWidget()
            self.assertIsInstance(field, TrackNameEdit)
            if value:
                field.setText(value)
            w.lanes[1].setFocus()
            self.assertFalse(field.isVisible())
        self.assertEqual(name.text(), "New vocal")
        self.assertTrue(w.playing)
        self.assertEqual(w.play_token, token)
