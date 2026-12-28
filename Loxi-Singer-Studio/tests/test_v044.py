import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QNativeGestureEvent, QPointingDevice, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio import updates
from studio.project import Clip, Project, Track
from studio.workstation import Workstation


class DesktopChanges(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=self.temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.app = QApplication.instance() or QApplication([])
        self.w = Workstation()
        self.w.resize(1400, 900)
        self.w.show()
        self.w.activateWindow()
        self.app.processEvents()

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def test_track_header_gaps_and_mixer_select_without_swallowing_clicks(self):
        w = self.w
        song = Project("测试", 120, 4, [
            Track("audio", "底鼓"),
            Track("midi", "高音", [Clip("甲", 0, tail_ticks=480), Clip("乙", 960, tail_ticks=480)]),
            Track("vocal", "主唱"),
        ])
        w.load_project(song, clean=True, confirm=False)
        self.app.processEvents()
        a, b, c = w._track_rows
        w.song_tick = 1000
        QTest.mouseClick(b["head"], Qt.LeftButton, pos=QPoint(40, 2))
        self.assertEqual(w.pair()[1].name, "乙")
        self.assertTrue(b["selected"])
        self.assertFalse(a["lane"].track_selected)
        self.assertIn("当前轨 02", w.selection_label.text())
        QTest.mouseClick(c["mute"], Qt.LeftButton)
        self.assertTrue(w.pair()[0].mute)
        self.assertTrue(c["lane"].track_selected)
        self.assertFalse(b["selected"])
        QTest.mouseClick(a["solo"], Qt.LeftButton)
        self.assertTrue(w.pair()[0].solo)
        self.assertTrue(a["selected"])
        QTest.mouseClick(b["vol"], Qt.LeftButton, pos=QPoint(5, b["vol"].height() // 2))
        self.assertTrue(b["selected"])
        self.assertLess(w.pair()[0].gain, 1)
        QTest.mouseClick(c["name"], Qt.LeftButton)
        self.assertEqual(w.target, (c["id"], None))
        self.assertEqual(w.song_tick, 1000)

    def test_ruler_stays_aligned_when_new_track_scrolls_into_view(self):
        w = self.w
        for _ in range(5):
            w.add_track("audio")
        self.app.processEvents()
        self.app.processEvents()
        ruler = w.lanes[0]
        last = w.lanes[-1]
        self.assertGreater(w.track_area.verticalScrollBar().value(), 0)
        self.assertEqual(ruler.width(), last.width())
        self.assertEqual(ruler.mapTo(w, QPoint()).x(), last.mapTo(w, QPoint()).x())
        old = ruler.mapTo(w, QPoint())
        w.track_area.verticalScrollBar().setValue(0)
        self.assertEqual(ruler.mapTo(w, QPoint()), old)

    def test_native_pinch_zoom_and_two_axis_pixel_scroll(self):
        roll = self.w.roll
        pt = QPointF(385, 100)
        h, v = roll.horizontalScrollBar(), roll.verticalScrollBar()
        h.setValue(200)
        anchor = roll.tick_float(pt.x())
        initial = roll.zoom
        gesture = QNativeGestureEvent(
            Qt.ZoomNativeGesture, QPointingDevice.primaryPointingDevice(), 2,
            pt, pt, pt, 0.125, QPointF(),
        )
        self.app.sendEvent(roll.viewport(), gesture)
        self.assertAlmostEqual(roll.zoom, initial * 1.125)
        self.assertAlmostEqual(roll.x(anchor), pt.x(), delta=0.5)

        def scroll(dx, dy, mods=Qt.NoModifier):
            event = QWheelEvent(pt, pt, QPoint(dx, dy), QPoint(), Qt.NoButton,
                                mods, Qt.ScrollUpdate, False)
            self.app.sendEvent(roll.viewport(), event)

        x, y = h.value(), v.value()
        scroll(-11, 16)
        self.assertEqual((h.value(), v.value()), (x + 11, y - 16))
        pitch, height = roll.midi_at(pt.y()), roll.row
        scroll(0, 60, Qt.AltModifier)
        self.assertGreater(roll.row, height)
        self.assertAlmostEqual(roll.y_midi(pitch), pt.y(), delta=0.51)
        before = roll.zoom
        scroll(0, 0, Qt.ControlModifier)
        self.assertEqual(roll.zoom, before)
        scroll(0, 3, Qt.MetaModifier)
        self.assertTrue(before < roll.zoom < before * 1.02)

    def test_height_pinch_over_keys_and_locked_axis(self):
        w = self.w
        roll = w.roll
        device = QPointingDevice.primaryPointingDevice()

        def gesture(widget, kind, x, value=0.0):
            point = QPointF(x, 90)
            event = QNativeGestureEvent(
                kind, device, 2, point, point, widget.mapToGlobal(point), value, QPointF()
            )
            self.app.sendEvent(widget, event)

        width, height = roll.zoom, roll.row
        pitch = roll.midi_at(90)
        gesture(roll.viewport(), Qt.BeginNativeGesture, 15)
        gesture(roll.viewport(), Qt.ZoomNativeGesture, 120, 0.4)
        gesture(roll.viewport(), Qt.EndNativeGesture, 120)
        self.assertGreater(roll.row, height)
        self.assertAlmostEqual(roll.y_midi(pitch), 90, delta=0.51)
        self.assertEqual(roll.zoom, width)
        height = roll.row
        gesture(roll.viewport(), Qt.ZoomNativeGesture, 120, 0.2)
        self.assertEqual(roll.row, height)
        self.assertGreater(roll.zoom, width)
        width = roll.zoom
        w.roll_axis.click()
        gesture(roll.viewport(), Qt.ZoomNativeGesture, 350, -0.4)
        self.assertLess(roll.row, height)
        self.assertEqual(roll.zoom, width)
        height = roll.row
        w.zoom(1.25)
        self.assertGreater(roll.row, height)
        height = roll.row
        roll.center_pitch()
        self.assertEqual(roll.row, height)
        w.arr_axis.click()
        old = w.track_height
        gesture(w.lanes[1], Qt.ZoomNativeGesture, 180, 0.3)
        self.assertGreater(w.track_height, old)
        self.assertEqual(w.arr_px_per_tick, 0)
        self.assertEqual(roll.row, height)
        self.assertFalse(w.history)

    def test_small_vertical_gestures_can_shrink_default_height(self):
        roll = self.w.roll
        roll.row = 16
        roll.update_ranges()
        center = QPointF(20, 100)
        for _ in range(10):
            event = QNativeGestureEvent(
                Qt.ZoomNativeGesture, QPointingDevice.primaryPointingDevice(), 2,
                center, center, center, -0.01, QPointF(),
            )
            self.app.sendEvent(roll.viewport(), event)
        self.assertLess(roll.row, 16)
        roll.zoom_at(center, 0.01, vertical=True)
        self.assertEqual(roll.row, 12)

    def test_release_and_project_links(self):
        notice = self.w.release_notice
        with patch.object(updates.QDesktopServices, "openUrl", return_value=True) as visit:
            notice.browse.trigger()
            self.assertEqual(visit.call_args.args[0].toString(), updates.GITHUB + "/releases")
            notice.star.trigger()
            self.assertEqual(visit.call_args.args[0].toString(), updates.GITHUB)

    def test_zoom_keys_global_coordinates_and_stale_begin(self):
        roll = self.w.roll
        view = roll.viewport()
        initial = roll.zoom
        old_height = roll.row
        for kind, x in ((Qt.BeginNativeGesture, 200), (Qt.ZoomNativeGesture, 20),
                        (Qt.ZoomNativeGesture, 150), (Qt.EndNativeGesture, 150)):
            local = QPointF(240, 75)
            event = QNativeGestureEvent(
                kind, QPointingDevice.primaryPointingDevice(), 2,
                local, local, view.mapToGlobal(QPointF(x, 75)), 0.15, QPointF()
            )
            self.app.sendEvent(view, event)
        self.assertGreater(roll.row, old_height)
        self.assertEqual(roll.zoom, initial)

    def test_overview_edges_zoom_without_seeking(self):
        w = self.w
        roll, nav = w.roll, w.overview
        nav.set_range(1000, 6400)
        roll.selection = {2}
        tick = w.song_tick
        for side, delta in [(0, 40), (1, -46), (0, -20), (1, 30)]:
            a = nav.bounds()
            span = nav.viewport_ticks()[0]
            pos = QPoint(round(8 + a[side] * (nav.width()-16) / span), 20)
            end = pos + QPoint(delta, 0)
            QTest.mousePress(nav, Qt.LeftButton, pos=pos)
            QTest.mouseMove(nav, end)
            QTest.mouseRelease(nav, Qt.LeftButton, pos=end)
            b = nav.bounds()
            self.assertAlmostEqual(a[1-side], b[1-side], delta=5)
            self.assertAlmostEqual(b[side]-a[side], delta*span/(nav.width()-16), delta=6)
        QTest.mouseDClick(nav, Qt.LeftButton, pos=QPoint(40, 12))
        self.assertEqual(nav.bounds(), (0, span))
        self.assertEqual(w.song_tick, tick)
        self.assertEqual(roll.selection, {2})
        self.assertFalse(w.history)

    def test_fullscreen_restores_layout_and_selection(self):
        w = self.w
        w.roll.selection = {3}
        w.editor_split.setSizes([300, 460])
        self.app.processEvents()
        sizes = w.editor_split.sizes()
        QTest.keyClick(w, Qt.Key_F11)
        self.app.processEvents()
        self.assertTrue(w.isFullScreen())
        self.assertTrue(all(widget.isHidden() for widget in w.editor_chrome))
        self.assertTrue(w.play_btn.isVisible())
        QTest.keyClick(w.roll, Qt.Key_Escape)
        self.app.processEvents()
        self.assertFalse(w.isFullScreen())
        self.assertEqual(w.roll.selection, {3})
        self.assertEqual(sizes, w.editor_split.sizes())
        self.assertTrue(all(widget.isVisible() for widget in w.editor_chrome))
        self.assertFalse(w.history)
