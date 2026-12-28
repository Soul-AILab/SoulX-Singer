"""Transient multitrack selection, header dragging and arrangement gestures."""

from copy import deepcopy

from . import theme
from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFrame, QLineEdit, QMenu, QRubberBand

from .project import KINDS
from .i18n import tr


MULTI = Qt.ControlModifier | Qt.MetaModifier
GROUP = MULTI | Qt.ShiftModifier


def extend_selection(order, previous, current, clicked, anchor, modifiers):
    chosen = previous or {current}
    if modifiers & Qt.ShiftModifier:
        anchor = anchor if anchor in order else current
        a, b = sorted((order.index(anchor), order.index(clicked)))
        selected = set(order[a : b + 1])
        if modifiers & MULTI:
            selected |= chosen
    else:
        selected = chosen ^ {clicked} or {clicked}
        anchor = clicked
    focus = (
        clicked
        if clicked in selected
        else (
            current if current in selected else next(i for i in order if i in selected)
        )
    )
    return selected, focus, anchor


def plan_move(project, ids, source, cid, start, destination):
    """A rigid translation. Validate all destinations before touching the project."""
    rows = project.tracks
    order = [t.id for t in rows]
    offset = order.index(destination) - order.index(source)
    items = [(i, c) for i, t in enumerate(rows) for c in t.clips if c.id in ids]
    delta = max(
        start - project.find(source, cid)[1].start, -min(c.start for _, c in items)
    )
    result = []
    for i, c in items:
        j = i + offset
        if not 0 <= j < len(rows):
            raise ValueError(tr("部分片段超出轨道范围，已取消整组移动"))
        if (rows[i].kind == "midi") != (rows[j].kind == "midi"):
            raise ValueError(tr("MIDI 只能移到 MIDI 轨，音频轨和人声轨可以互换"))
        result.append((i, j, c, c.start + delta))
    return result


class TrackNameEdit(QLineEdit):
    """Edit a track name in place, keeping the button as the drag handle."""

    def __init__(self, button, window, tid):
        super().__init__(button)
        self.owner = window
        self.tid = tid
        self.setAccessibleName(tr("轨道名"))
        theme.style(self, "padding:0 5px; min-height:0; border:1px solid $accent;")
        self.setGeometry(button.rect())
        self.setText(window.project.find(tid)[0].name)
        self.selectAll()
        self.show()
        self.setFocus(Qt.MouseFocusReason)
        self.editingFinished.connect(self.finish)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.finish(cancel=True)
            return
        super().keyPressEvent(event)

    def finish(self, cancel=False):
        if self.isHidden():
            return
        self.hide()
        self.deleteLater()
        name = self.text().strip()
        if (
            not cancel
            and name
            and any(r["name"] is self.parentWidget() for r in self.owner._track_rows)
        ):
            self.owner.set_track(self.tid, "name", name)


class HeightGrip(QFrame):
    """The two sides of a shared boundary resize the row above it."""

    def __init__(self, head, window, tid, top, direction=1):
        super().__init__(head)
        self.window_main = window
        self.tid = tid
        self.top = top
        self.direction = direction
        self.origin = None
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip(tr("拖动调整轨高 · 双击恢复"))
        theme.style(self, """
            QFrame {background:transparent; border:0;}
            QFrame:hover {background:$accent; border-radius:2px;}
        """)
        head.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.setGeometry(
                6, 0 if self.top else obj.height() - 5, obj.width() - 12, 5
            )
            self.raise_()
        return False

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.origin = (
                event.globalPosition().y(),
                self.window_main.row_height(self.tid),
            )
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.origin is not None and event.buttons() & Qt.LeftButton:
            y, height = self.origin
            self.window_main.resize_row(
                self.tid, height + self.direction * (event.globalPosition().y() - y)
            )
            event.accept()

    def mouseReleaseEvent(self, event):
        self.origin = None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.origin = None
            self.window_main.resize_row(self.tid, self.window_main.track_height)
            event.accept()


class ClipMarquee:
    """Drag from empty space in arrangement coordinates, even across scrolled rows."""

    def __init__(self, window, source, event):
        self.window = window
        self.source = source
        self.content = window.track_area.widget()
        self.start = self.content.mapFromGlobal(event.globalPosition().toPoint())
        self.origin = self.start + QPoint(window.arr_scroll_x, 0)
        self.additive = bool(event.modifiers() & GROUP)
        self.band = None
        self.hits = set()
        self.source.setFocus(Qt.MouseFocusReason)

    def move(self, pos):
        self.pos = pos
        if self.band is None:
            if (self.content.mapFromGlobal(pos) - self.start).manhattanLength() < QApplication.startDragDistance():
                return
            self.band = QRubberBand(QRubberBand.Rectangle, self.content)
            self.band.setAttribute(Qt.WA_TransparentForMouseEvents)
            self.band.show()
            self.timer = QTimer(self.band, interval=35)
            self.timer.timeout.connect(self.scroll)
            self.timer.start()
        self.draw()

    def scroll(self):
        w = self.window
        viewport = w.track_area.viewport()
        pos = viewport.mapFromGlobal(self.pos)
        bar = w.track_area.verticalScrollBar()
        before = bar.value(), w.arr_scroll_x
        if pos.y() < 16 or pos.y() > viewport.height() - 16:
            bar.setValue(bar.value() + (-16 if pos.y() < 16 else 16))
        if pos.x() < w.lanes[1].x() + 12 or pos.x() > viewport.width() - 16:
            w._scroll_arrangement_by(-16 if pos.x() < w.lanes[1].x() + 12 else 16)
        if before != (bar.value(), w.arr_scroll_x):
            self.draw()

    def draw(self):
        w = self.window
        rect = QRect(self.origin - QPoint(w.arr_scroll_x, 0),
                     self.content.mapFromGlobal(self.pos)).normalized()
        bounds = self.content.rect()
        bounds.setLeft(w.lanes[1].x())
        self.band.setGeometry(rect.intersected(bounds))
        hits = set(w.group_clips() or {w.target[1]}) if self.additive else set()
        hits.discard(None)
        for lane in w.lanes[1:]:
            local = rect.translated(-lane.pos())
            if local.bottom() >= 0 and local.top() < lane.height():
                hits.update(c.id for c in lane.track.clips if lane.bounds(c).intersects(local))
        if self.hits != hits:
            self.hits = hits
            for lane in w.lanes[1:]:
                lane.group_clips = hits
                lane.update()

    def finish(self, cancel=False):
        w = self.window
        w.marquee = None
        if self.band is not None:
            self.timer.stop()
            self.band.hide()
            self.band.deleteLater()
            if not cancel and self.hits:
                return w.choose_clips(self.hits)
            if not cancel and not self.additive:
                w.clear_group()
                w.pick(w.target[0], "")
            w.draw_tracks()
        elif not cancel and not self.additive and self.source in w.lanes:
            w.pick(self.source.track.id, "")
            w.seek(self.source.tick_of(self.start.x() - self.source.x()))


class TrackEditing:
    marquee = None
    default_height = 74.0

    def init_track_editing(self):
        self.clear_group()
        self.header_drag = None
        self.drop_line = None
        self.track_heights = {}
        self.track_height = self.default_height

    def choose_clips(self, ids):
        # Keep the active clip if it is in the box. Otherwise use the first
        # selected clip, without scrolling back to it after a long drag.
        pairs = [(t.id, c.id) for t in self.project.tracks for c in t.clips if c.id in ids]
        if not pairs:
            return
        target = self.target if self.target in pairs else pairs[0]
        self.clear_group()
        if len(pairs) > 1:
            self.clip_ids = set(ids)
        self.anchor = target[1]
        self._visible_track = target[0]
        self.pick(*target, preserve=True)
        self.refresh_group()

    def marquee_event(self, obj, event):
        kind = event.type()
        if self.marquee:
            if kind == QEvent.KeyPress and event.key() == Qt.Key_Escape:
                self.marquee.finish(cancel=True)
                return True
            if kind == QEvent.MouseButtonPress:
                self.marquee.finish(cancel=True)
            elif obj is self.marquee.source:
                if kind == QEvent.MouseMove and event.buttons() & Qt.LeftButton:
                    self.marquee.move(event.globalPosition().toPoint())
                    return True
                if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                    self.marquee.move(event.globalPosition().toPoint())
                    self.marquee.finish()
                    return True
        if kind != QEvent.MouseButtonPress or event.button() != Qt.LeftButton or self.take:
            return False
        if obj in self.lanes[1:]:
            if any(obj.bounds(c).contains(event.position()) for c in obj.track.clips):
                return False
        elif (obj is not self.track_area.widget() or len(self.lanes) < 2
              or event.position().x() < self.lanes[1].x() or obj.childAt(event.pos())):
            return False
        self.marquee = ClipMarquee(self, obj, event)
        return True

    def clear_group(self):
        self.track_ids = set()
        self.clip_ids = set()
        self.anchor = None

    def group_clips(self):
        if self.track_ids:
            return {
                c.id
                for t in self.project.tracks
                if t.id in self.track_ids
                for c in t.clips
            }
        return self.clip_ids

    def select_tracks(self, tid, mods):
        order = [t.id for t in self.project.tracks]
        chosen, focus, anchor = extend_selection(
            order, self.track_ids, self.target[0], tid, self.anchor, mods
        )
        self.track_ids = chosen if len(chosen) > 1 else set()
        self.clip_ids = set()
        self.anchor = anchor
        self._select_track_head(focus, preserve=True)
        self.refresh_group()

    def select_clips(self, tid, cid, mods):
        by_clip = {
            c.id: t.id
            for t in self.project.tracks
            for c in sorted(t.clips, key=lambda item: item.start)
        }
        current = self.target[1]
        if current not in by_clip:
            self.pick(tid, cid)
            return
        chosen, focus, anchor = extend_selection(
            list(by_clip), self.clip_ids, current, cid, self.anchor, mods
        )
        self.track_ids = set()
        self.clip_ids = chosen if len(chosen) > 1 else set()
        self.anchor = anchor
        self.pick(by_clip[focus], focus, preserve=True)
        self.refresh_group()

    def refresh_group(self):
        self.update_ui()
        self.draw_tracks()

    def header_event(self, obj, event):
        kind = event.type()
        tid = obj.property("trackHeader")
        handle = obj.property("trackHandle")
        if (
            kind == QEvent.MouseButtonDblClick
            and obj.property("trackId")
            and event.button() == Qt.LeftButton
            and not event.modifiers() & GROUP
        ):
            self.end_header_drag()
            if self.take:
                self.status(tr("请先结束录音，再编辑工程"))
            else:
                self._select_track_head(tid)
                TrackNameEdit(obj, self, tid)
            return True
        if kind == QEvent.KeyPress and handle:
            if event.key() == Qt.Key_Escape:
                self.end_header_drag()
                self.clear_group()
                self.refresh_group()
                return True
            if event.modifiers() & Qt.AltModifier and event.key() in (
                Qt.Key_Up,
                Qt.Key_Down,
            ):
                self.move_track(-1 if event.key() == Qt.Key_Up else 1)
                return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton and tid:
            if not handle:
                # Selecting a mixer control must not swallow its native press.
                if tid in self.track_ids and obj.property("groupSwitch"):
                    return False
                self._select_track_head(tid, focus=False)
                return False
            if event.modifiers() & GROUP:
                self.select_tracks(tid, event.modifiers())
                return True
            self._select_track_head(tid, preserve=tid in self.track_ids)
            self.header_drag = (tid, event.globalPosition().toPoint())
            return True
        if not self.header_drag or not handle:
            return False
        if kind == QEvent.MouseMove and event.buttons() & Qt.LeftButton:
            at = event.globalPosition().toPoint()
            if (
                at - self.header_drag[1]
            ).manhattanLength() >= QApplication.startDragDistance():
                self.show_drop(at)
            return True
        if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            dragged = self.drop_line is not None
            at = event.globalPosition().toPoint()
            slot = self.drop_slot(at) if dragged else None
            self.end_header_drag()
            if slot is not None:
                self.reorder(slot)
            elif not dragged:
                self._select_track_head(tid)
            return True
        return False

    def drop_slot(self, at):
        area = self.track_area
        if not area.viewport().rect().contains(area.viewport().mapFromGlobal(at)):
            return None
        y = area.widget().mapFromGlobal(at).y()
        # The name is the drag handle. Its midpoint must stay the drop
        # threshold even when the mixer and expanded inserts extend below it.
        return sum(
            y > row["head"].y() + row["name"].geometry().center().y()
            for row in self._track_rows
        )

    def show_drop(self, at):
        area = self.track_area
        content = area.widget()
        if self.drop_line is None:
            self.drop_line = QFrame(content)
            self.drop_line.setAttribute(Qt.WA_TransparentForMouseEvents)
            theme.style(self.drop_line, "background:$cursor;border:0;")
        y = area.viewport().mapFromGlobal(at).y()
        bar = area.verticalScrollBar()
        if y < 16 or y > area.viewport().height() - 16:
            bar.setValue(bar.value() + (-12 if y < 16 else 12))
        slot = self.drop_slot(at)
        if slot is None:
            self.drop_line.hide()
            return
        top = self._track_rows[slot - 1]["head"].geometry().bottom() if slot else 0
        self.drop_line.setGeometry(
            4, min(top, content.height() - 3), content.width() - 8, 3
        )
        self.drop_line.show()

    def end_header_drag(self):
        if self.drop_line is not None:
            self.drop_line.hide()
            self.drop_line.deleteLater()
            self.drop_line = None
        self.header_drag = None

    def reorder(self, slot):
        ids = self.track_ids or {self.target[0]}
        p = deepcopy(self.project)
        chosen = [t for t in p.tracks if t.id in ids]
        position = sum(t.id not in ids for t in p.tracks[:slot])
        remaining = [t for t in p.tracks if t.id not in ids]
        p.tracks = remaining[:position] + chosen + remaining[position:]
        self.commit_order(p)

    def move_track(self, delta):
        ids = self.track_ids or {self.target[0]}
        p = deepcopy(self.project)
        rows = p.tracks
        order = range(1, len(rows)) if delta < 0 else range(len(rows) - 2, -1, -1)
        for i in order:
            if rows[i].id in ids and rows[i + delta].id not in ids:
                rows[i], rows[i + delta] = rows[i + delta], rows[i]
        self.commit_order(p)

    def commit_order(self, p):
        if self.commit(p, keep_playing=True):
            next(
                r["name"] for r in self._track_rows if r["id"] == self.target[0]
            ).setFocus()

    def clear_previews(self):
        for lane in self.lanes[1:]:
            if lane.group_preview:
                lane.group_preview = []
                lane.update()

    def preview_move(self, tid, cid, start, destination):
        try:
            moves = plan_move(
                self.project, self.group_clips(), tid, cid, start, destination
            )
        except ValueError:
            return
        for _, j, c, tick in moves:
            lane = self.lanes[j + 1]
            lane.group_preview.append((tick, self.project.span(c), c.name))
            lane.update()

    def move_clip(self, tid, cid, start, destination=None):
        destination = destination or tid
        group = self.group_clips()
        if cid not in group:
            self.clear_group()
            group = {cid}
        p = deepcopy(self.project)
        try:
            moves = plan_move(p, group, tid, cid, start, destination)
        except ValueError as exc:
            return self.status(str(exc))
        for i, j, clip, tick in moves:
            if i != j:
                p.tracks[i].clips.remove(clip)
                p.tracks[j].clips.append(clip)
            clip.start = tick
        # A horizontal move should not switch the clip being edited just because
        # the user grabbed a different member of the selection.
        target = (destination, cid)
        if tid == destination and (self.track_ids or self.clip_ids):
            target = self.target
        if self.commit(p, target) and destination != tid and len(group) > 1:
            self.clear_group()
            self.clip_ids = group
            self.refresh_group()

    def blank_menu(self, content, pos):
        if content.childAt(pos) is not None:
            return
        menu = QMenu(self)
        for kind, name in KINDS.items():
            menu.addAction(
                tr("添加") + name + tr("轨"), lambda k=kind: self.add_track(k)
            )
        menu.addSeparator()
        menu.addAction(tr("恢复默认轨高"), self.restore_track_heights)
        menu.exec(content.mapToGlobal(pos))

    def row_height(self, tid):
        return round(self.track_heights.get(tid, self.track_height))

    def apply_row_height(self, row):
        extra = row["strip"].height() if row["id"] in self.fx_expanded else 0
        total = self.row_height(row["id"]) + extra
        row["head"].setFixedHeight(total)
        row["lane"].setFixedHeight(total)

    def resize_row(self, tid, height):
        height = min(320, max(62, round(height)))
        if height == round(self.track_height):
            self.track_heights.pop(tid, None)
        else:
            self.track_heights[tid] = height
        row = next(r for r in self._track_rows if r["id"] == tid)
        self.apply_row_height(row)
        self.track_area.widget().layout().activate()

    def restore_track_heights(self):
        self.track_heights.clear()
        self.track_height = self.default_height
        for row in self._track_rows:
            self.apply_row_height(row)
        self.track_area.widget().layout().activate()

    def resize_tracks(self, factor, at=None):
        old = round(self.track_height)
        self.track_height = min(168, max(62, self.track_height * factor))
        height = round(self.track_height)
        for tid, size in self.track_heights.items():
            self.track_heights[tid] = min(320, max(62, size * factor))
        if old == height and not self.track_heights:
            return
        area = self.track_area
        bar = area.verticalScrollBar()
        y = (
            area.viewport().mapFromGlobal(at).y()
            if at
            else area.viewport().height() // 2
        )
        y = max(0, min(y, area.viewport().height()))
        rows = self._track_rows
        anchor = next(
            (
                r["head"]
                for r in rows
                if r["head"].geometry().bottom() >= bar.value() + y
            ),
            None,
        )
        if anchor:
            fraction = (bar.value() + y - anchor.y()) / anchor.height()
        for row in rows:
            self.apply_row_height(row)
        area.widget().layout().activate()
        if anchor:
            bar.setValue(round(anchor.y() + fraction * anchor.height() - y))

    def arrangement_gesture(self, obj, event):
        if not obj.property("arrangement"):
            return False
        mods = event.modifiers()
        at = event.globalPosition().toPoint()
        header = bool(obj.property("trackHeader")) or obj is self.ruler_caption
        vertical = bool(mods & Qt.AltModifier) or self.arr_axis.isChecked() or header
        if event.type() == QEvent.NativeGesture:
            if event.gestureType() != Qt.ZoomNativeGesture:
                return event.gestureType() in (
                    Qt.BeginNativeGesture,
                    Qt.EndNativeGesture,
                )
            vertical = vertical or bool(
                QApplication.keyboardModifiers() & Qt.AltModifier
            )
            factor = 1 + event.value()
        else:
            if not (mods & (Qt.AltModifier | MULTI)):
                return False
            px = event.pixelDelta()
            delta = px if not px.isNull() else event.angleDelta()
            steps = (delta.y() or delta.x()) / (60 if not px.isNull() else 120)
            factor = 1.2 ** max(-6, min(6, steps))
        if vertical:
            self.resize_tracks(factor, at)
        else:
            self.zoom_arrangement(factor, self.lanes[0].mapFromGlobal(at).x())
        return True
