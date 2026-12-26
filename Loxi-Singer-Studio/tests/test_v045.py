import os
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QMenu, QSplitter
from PySide6.QtCore import Qt, QPoint, QPointF, QTimer
from PySide6.QtGui import (
    QWheelEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QContextMenuEvent,
)
from PySide6.QtTest import QTest

from studio.project import Clip, Track, Project
from studio.score import Note
from studio.workstation import Workstation
from studio.arranger import Lane


class MultiTrackTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=home.name)
        env.start()
        self.addCleanup(env.stop)
        self.w = w = Workstation()
        w.resize(1460, 1050)
        w.show()
        w.activateWindow()
        w.findChild(QSplitter).setSizes([440, 420])
        tracks = [
            Track("midi", name, [Clip(name, i * 480 + 240, [Note(0, 1440, 64)])])
            for i, name in enumerate("ABCD")
        ]
        w.load_project(Project("test", 120, 4, tracks), clean=True, confirm=False)
        self.app.processEvents()
        self.names = [r["name"] for r in w._track_rows]

    def tearDown(self):
        self.w.saved = self.w.project.data()
        self.w.close()
        self.app.processEvents()

    def test_separate_pitch_strokes_do_not_join(self):
        c = Clip(
            "断开笔触", notes=[Note(0, 480, 60), Note(480, 480, 68), Note(960, 480, 63)]
        )
        t = Track("midi", "MIDI", [c])
        lane = Lane(Project("test", 120, 4, [t]), t, c.id, 1920, 0)
        lane.resize(960, 80)
        c.pitch_curve = [[i, 65] for i in range(4, 8)]
        original = lane.grab().toImage()
        c.pitch_curve.extend([[i, 65] for i in range(54, 58)])
        edited = lane.grab().toImage()
        self.assertEqual(original.copy(95, 24, 420, 46), edited.copy(95, 24, 420, 46))
        self.assertNotEqual(
            original.copy(535, 24, 45, 46), edited.copy(535, 24, 45, 46)
        )
        lane.close()

    def order(self):
        return "".join(t.name for t in self.w.project.tracks)

    def test_track_range_and_keyboard(self):
        w = self.w
        QTest.mouseClick(self.names[2], Qt.LeftButton, Qt.ShiftModifier)
        self.assertEqual(len(w.track_ids), 3)
        QTest.mouseClick(self.names[1], Qt.LeftButton, Qt.ControlModifier)
        self.assertEqual(w.track_ids, {w.project.tracks[i].id for i in (0, 2)})
        QTest.keyClick(self.app.focusWidget(), Qt.Key_Down, Qt.AltModifier)
        self.assertEqual(self.order(), "BADC")
        w.undo(False)
        self.assertEqual(self.order(), "ABCD")
        w.undo(True)
        self.assertEqual(self.order(), "BADC")

    def test_header_drag_drop_reorders_group(self):
        w = self.w
        QTest.mouseClick(self.names[1], Qt.LeftButton, Qt.MetaModifier)
        self.assertEqual(len(w.track_ids), 2)
        source = self.names[0]
        target = self.names[3]
        pos = source.mapFromGlobal(target.mapToGlobal(QPoint(10, target.height() - 2)))
        QTest.mousePress(source, Qt.LeftButton)
        QTest.mouseMove(source, pos)
        self.assertIsNotNone(w.drop_line)
        QTest.mouseRelease(source, Qt.LeftButton, pos=pos)
        self.assertEqual(self.order(), "CDAB")
        self.assertEqual(len(w.history), 1)
        w.undo(False)
        self.assertEqual(self.order(), "ABCD")

    def test_clip_group_drag(self):
        w = self.w
        a, b, c, d = w.lanes[1:]

        def point(lane):
            return lane.bounds(lane.track.clips[0]).center().toPoint()

        QTest.mouseClick(b, Qt.LeftButton, Qt.ControlModifier, pos=point(b))
        self.assertEqual(len(w.clip_ids), 2)
        start = point(a)
        end = start + QPoint(round(480 * a.scale()), 0)
        QTest.mousePress(a, Qt.LeftButton, pos=start)
        QTest.mouseMove(a, end)
        self.assertTrue(b.group_preview)
        QTest.mouseRelease(a, Qt.LeftButton, pos=end)

        def starts():
            return [t.clips[0].start for t in w.project.tracks]

        self.assertFalse(b.group_preview)
        self.assertEqual(starts(), [720, 1200, 1200, 1680])
        self.assertEqual(len(w.clip_ids), 2)
        w.move_clip(b.track.id, b.track.clips[0].id, 0)
        self.assertEqual(starts(), [0, 480, 1200, 1680])
        w.undo(False)
        self.assertEqual(starts(), [720, 1200, 1200, 1680])
        w.undo(False)
        self.assertEqual(starts(), [240, 720, 1200, 1680])

    def test_header_switches_apply_to_selection_as_one_edit(self):
        w = self.w
        QTest.mouseClick(self.names[2], Qt.LeftButton, Qt.ShiftModifier)
        chosen = w.track_ids.copy()
        for key in ("mute", "solo"):
            btn = w._track_rows[0][key]
            QTest.mouseClick(btn, Qt.LeftButton)
            self.assertEqual(w.track_ids, chosen)
            self.assertEqual([getattr(t, key) for t in w.project.tracks], [True]*3 + [False])
            w.undo(False)
            self.assertFalse(any(getattr(t, key) for t in w.project.tracks))
            w.undo(True)
            QTest.mouseClick(btn, Qt.LeftButton)
            self.assertFalse(any(getattr(t, key) for t in w.project.tracks))
        QTest.mouseClick(w._track_rows[3]["mute"], Qt.LeftButton)
        self.assertFalse(w.track_ids)
        self.assertEqual([t.mute for t in w.project.tracks], [False]*3 + [True])

    def test_marquee_both_directions_and_shortcuts(self):
        w = self.w
        a, b, c, d = w.lanes[1:]
        ids = [t.clips[0].id for t in w.project.tracks]
        w.seek(137)
        left = QPoint(5, 12)
        right = QPoint(round(a.x_of(3000)), c.height()-10)
        for source, start, dest, end in [(b, left, c, right), (c, right, b, left)]:
            pos = source.mapFromGlobal(dest.mapToGlobal(end))
            QTest.mousePress(source, Qt.LeftButton, pos=start)
            QTest.mouseMove(source, pos)
            self.assertTrue(w.marquee.band.isVisible())
            QTest.mouseRelease(source, Qt.LeftButton, pos=pos)
            self.assertEqual(w.clip_ids, set(ids[1:3]))
            self.assertEqual(w.song_tick, 137)
        w.mute_clip()
        self.assertEqual([t.clips[0].muted for t in w.project.tracks], [False, True, True, False])
        w.undo(False)
        QTest.mouseClick(a, Qt.LeftButton, pos=left)
        self.assertFalse(w.clip_ids)
        self.assertEqual(w.song_tick, a.tick_of(left.x()))
        QTest.keyClick(a, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(w.clip_ids, set(ids))
        QTest.keyClick(a, Qt.Key_Delete)
        self.assertFalse(any(t.clips for t in w.project.tracks))
        w.undo(False)
        self.assertEqual(len(w.project.tracks), 4)
        self.assertTrue(all(t.clips for t in w.project.tracks))
        self.names[0].setFocus()
        QTest.keyClick(self.names[0], Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(len(w.track_ids), 4)
        w.roll.setFocus()
        QTest.keyClick(w.roll, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(w.roll.selection, {0})

    def test_mixed_destinations_reject_whole_move(self):
        w = self.w
        w.add_track("audio")
        b, c, d = w.project.tracks[1:4]
        w.pick(b.id, b.clips[0].id)
        w.select_tracks(d.id, Qt.ControlModifier)
        before = w.project.data()
        w.move_clip(b.id, b.clips[0].id, 0, c.id)
        self.assertEqual(before, w.project.data())
        w.move_clip(b.id, b.clips[0].id, 0)
        self.assertEqual(w.project.tracks[3].clips[0].start, 960)

    def test_height_and_anchor(self):
        w = self.w
        lane = w.lanes[1]
        pt = QPointF(250, 15)

        def wheel(mods):
            event = QWheelEvent(
                pt,
                lane.mapToGlobal(pt),
                QPoint(0, 60),
                QPoint(),
                Qt.NoButton,
                mods,
                Qt.ScrollUpdate,
                False,
            )
            self.app.sendEvent(lane, event)
            self.app.processEvents()

        before = lane.height()
        wheel(Qt.AltModifier)
        self.assertGreater(lane.height(), before)
        self.assertEqual(lane.height(), w._track_rows[0]["head"].height())
        self.assertEqual(lane.height(), w.lanes[-1].height())
        tick = lane.tick_of(pt.x())
        wheel(Qt.ControlModifier)
        self.assertAlmostEqual(lane.x_of(tick), pt.x(), delta=1)
        name = self.names[0]
        before = lane.height()
        self.app.sendEvent(
            name,
            QNativeGestureEvent(
                Qt.ZoomNativeGesture,
                QPointingDevice.primaryPointingDevice(),
                2,
                pt,
                pt,
                name.mapToGlobal(pt),
                0.2,
                QPointF(),
            ),
        )
        self.assertGreater(lane.height(), before)
        self.assertFalse(w.history)

    def test_empty_space_context_menu(self):
        w = self.w
        widget = w.track_area.widget()
        pt = QPoint(20, widget.height() - 4)
        self.assertIsNone(widget.childAt(pt))

        def choose():
            menu = self.app.activePopupWidget()
            if isinstance(menu, QMenu):
                menu.actions()[1].trigger()
                menu.close()

        QTimer.singleShot(40, choose)
        self.app.sendEvent(
            widget,
            QContextMenuEvent(QContextMenuEvent.Mouse, pt, widget.mapToGlobal(pt)),
        )
        self.assertEqual(w.pair()[0].kind, "vocal")
