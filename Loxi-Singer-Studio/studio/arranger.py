from collections import OrderedDict
from functools import lru_cache
import time
from pathlib import Path
from weakref import WeakSet

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QPointF, QRectF, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QWidget

from .audio import peak_bins
from .theme import FONT, MONO
from . import theme
from .pitch import PITCH_STEP
from .project import KINDS
from .i18n import tr


def _wave_key(path):
    p = Path(path)
    try:
        st = p.stat()
        return (str(p), st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)
    except OSError:
        return None


def _decode_peaks(key):
    path = key[0]
    try:
        with sf.SoundFile(path) as f:
            block = max(1, f.samplerate // 100)
            chunks = [peak_bins(x, block) for x in f.blocks(blocksize=block * 512, dtype="float32")]
        if chunks:
            return np.concatenate(chunks)
    except (OSError, RuntimeError):
        pass
    return np.empty(0, dtype=np.float32)


def waveform(path):
    """Synchronous compatibility entry point for short reference previews."""
    key = _wave_key(path)
    return _decode_peaks(key) if key else ()


class _PeakJobs(QObject):
    """Only decode in the pool. Widget access and completion stay on the Qt thread."""
    completed = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.pending = {}
        self.ready = OrderedDict()
        self.bytes = 0
        self.retry_after = {}
        self.recent = OrderedDict()
        self.completed.connect(self.finish, Qt.QueuedConnection)

    def request(self, path, widget):
        # Coalesce filesystem checks across paints and repeated clips.
        now = time.monotonic()
        expires, key = self.recent.get(path, (0, None))
        if now >= expires:
            key = _wave_key(path)
            self.recent[path] = (now + .4, key)
            self.recent.move_to_end(path)
            if len(self.recent) > 512:
                self.recent.popitem(last=False)
        if not key:
            return ()
        if key in self.ready:
            self.ready.move_to_end(key)
            return self.ready[key]
        if time.monotonic() < self.retry_after.get(key, 0):
            return ()
        if key in self.pending:
            self.pending[key].add(widget)
        else:
            self.pending[key] = WeakSet([widget])
            self.pool.start(lambda: self.decode(key))
        return ()

    def decode(self, key):
        try:
            result = _decode_peaks(key)
        except Exception:
            result = ()
        self.completed.emit(key, result)

    @Slot(object, object)
    def finish(self, key, result):
        watchers = self.pending.pop(key, ())
        if not len(result):
            if len(self.retry_after) >= 128:
                self.retry_after.clear()
            self.retry_after[key] = time.monotonic() + 3
            return
        self.bytes += result.nbytes
        self.ready[key] = result
        while len(self.ready) > 1 and (self.bytes > 32 * 1024**2 or len(self.ready) > 256):
            self.bytes -= self.ready.popitem(last=False)[1].nbytes
        for widget in list(watchers):
            try:
                widget.peaks_ready(key)
            except RuntimeError:
                pass  # Native widget was destroyed while a decode was in flight.


_jobs = None


def _request_peaks(path, widget):
    global _jobs
    if _jobs is None:
        _jobs = _PeakJobs()
    return _jobs.request(path, widget)


def wave_bars(peaks, width):
    """Keep brief transients at every zoom level and use one fixed display scale."""
    count = min(len(peaks), max(1, int(width / 2)))
    if not count:
        return np.empty(0, dtype=np.float32)
    if count < len(peaks):
        starts = np.arange(count) * len(peaks) // count
        peaks = np.maximum.reduceat(peaks, starts)
    return np.minimum(peaks, 1.) ** .6


def draw_wave(painter, peaks, rect, color):
    bars = wave_bars(peaks, rect.width())
    if not len(bars):
        return
    step = rect.width() / len(bars)
    pen = min(3., max(1., step * .68))
    painter.setPen(QPen(color, pen, Qt.SolidLine, Qt.RoundCap))
    mid = rect.center().y()
    first = max(0, int(-rect.left() / step) - 1)
    last = min(len(bars), int((painter.device().width() - rect.left()) / step) + 2)
    for i in range(first, last):
        x = rect.left() + (i + .5) * step
        h = max(.55, float(bars[i]) * rect.height() * .42)
        painter.drawLine(QPointF(x, mid - h), QPointF(x, mid + h))


def audio_meta(path):
    key = _wave_key(path)
    return _audio_meta(key) if key else (0., 0, 0)


@lru_cache(maxsize=128)
def _audio_meta(key):
    path = key[0]
    try:
        info = sf.info(path)
        return info.duration, info.samplerate, info.channels
    except (OSError, RuntimeError):
        return 0.0, 0, 0


class Lane(QWidget):
    def peaks_ready(self, key):
        self.update()

    selected = Signal(str, str)
    multiSelected = Signal(str, str, object)
    previewMove = Signal(str, str, int, str)
    previewEnded = Signal()
    addTrackRequested = Signal(str)
    moved = Signal(str, str, int, str)
    located = Signal(int)
    loopEdited = Signal(int, int)
    createClipRequested = Signal(str, int)
    contextAction = Signal(str, str, str, int)
    zoomRequested = Signal(float)
    scrollRequested = Signal(int)

    def __init__(
        self,
        project,
        track,
        active,
        extent,
        cursor,
        *,
        rendered_ids=frozenset(),
        rendering_id="",
        px_per_tick=0.0,
        scroll_x=0,
    ):
        super().__init__()
        self.project = project
        self.track = track
        self.active = active
        self.extent = max(1920, extent)
        self.cursor = cursor
        self.rendered_ids = rendered_ids
        self.rendering_id = rendering_id
        self.px_per_tick = px_per_tick
        self.scroll_x = scroll_x
        self.recording = None
        self.track_selected = False
        self.group_clips = frozenset()
        self.selected_clips = frozenset()
        self.group_preview = []
        self.drag = None
        self.preview_lane = None
        self.preview = None
        self.setFocusPolicy(Qt.ClickFocus)
        self.ruler_scrub = False
        self.loop_drag_start = None
        self.setMinimumHeight(52 if track else 26)
        self.setMouseTracking(True)
        self.setToolTip(
            tr("空白处拖动框选 · Ctrl / ⌘ 多选 · Shift 连选 · 拖动移动 · Alt 自由移动 · Alt + 滚轮调整轨高 · Esc 取消")
            if track
            else tr("单击或拖动定位播放头；按住 Shift 拖动设置循环区间，双击循环条清除区间")
        )

    def set_state(
        self,
        project,
        track,
        active,
        extent,
        cursor,
        rendered_ids,
        rendering_id,
        px_per_tick,
        scroll_x,
    ):
        self.project = project
        self.track = track
        self.active = active
        self.extent = max(1920, extent)
        self.cursor = cursor
        self.rendered_ids = rendered_ids
        self.rendering_id = rendering_id
        self.px_per_tick = px_per_tick
        self.scroll_x = scroll_x
        self.update()

    def move_playhead(self, tick):
        old, new = round(self.x_of(self.cursor)), round(self.x_of(tick))
        self.cursor = tick
        if old != new:
            for x in (old, new):
                if -6 <= x <= self.width() + 6:
                    self.update(x - 7, 0, 15, self.height())

    def scale(self):
        fit = max(1, self.width()) / max(1, self.extent)
        return max(fit, self.px_per_tick) if self.px_per_tick > 0 else fit

    def x_of(self, tick):
        return tick * self.scale() - self.scroll_x

    def tick_of(self, x):
        return max(0, round((x + self.scroll_x) / self.scale()))

    def bounds(self, clip):
        start = clip.start
        if self.drag and self.preview_lane is self and self.drag[0].id == clip.id and clip.id not in self.group_clips:
            start = self.drag[2]
        return QRectF(
            self.x_of(start),
            3,
            max(18, self.project.span(clip) * self.scale()),
            self.height() - 6,
        )

    def paintEvent(self, event):
        tones = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(tones["surface"] if self.track else tones["panel"]))
        p.setPen(QColor(tones["grid"]))
        p.drawLine(0, h - 1, w, h - 1)

        bar = 480 * self.project.meter
        step = bar
        while step * self.scale() < 48:
            step *= 2
        beat_visible = (480 * self.scale()) >= 14
        first_bar = max(0, (self.tick_of(0) // step) * step)
        last_tick = min(self.extent + step, self.tick_of(w) + step)

        for tick in range(first_bar, last_tick + 1, step):
            x = round(self.x_of(tick))
            if -2 <= x <= w + 2:
                p.setPen(QColor(tones["border"]))
                p.drawLine(x, 0, x, h)
                if not self.track:
                    p.setFont(QFont(MONO, 9, QFont.Bold))
                    p.setPen(QColor(tones["dim"]))
                    p.drawText(x + 5, 16, f"{tick // bar + 1:02}")
            if beat_visible and step == bar:
                for b in range(1, self.project.meter):
                    bx = round(self.x_of(tick + b * 480))
                    if 0 <= bx <= w:
                        p.setPen(QColor(tones["grid"]))
                        p.drawLine(bx, h - 6 if not self.track else 0, bx, h)

        # Loop region highlight
        loop_a = getattr(self.project, "loop_start", 0)
        loop_b = getattr(self.project, "loop_end", 0)
        if loop_b > loop_a:
            lx0 = max(0.0, self.x_of(loop_a))
            lx1 = min(float(w), self.x_of(loop_b))
            if lx1 > lx0:
                tint = QColor(tones["loop"])
                tint.setAlpha(48 if not self.track else 16)
                p.fillRect(QRectF(lx0, 0, lx1 - lx0, h), tint)
                if not self.track:
                    p.setPen(QPen(QColor(tones["loop"]), 2))
                    p.drawLine(QPointF(lx0, 1), QPointF(lx1, 1))

        if self.track:
            silent = self.track.mute or (not self.track.solo and any(t.solo for t in self.project.tracks))
            track_ink, bg, head_bg = theme.TRACKS[theme.light()][self.track.kind][:3]
            for c in self.track.clips:
                r = self.bounds(c)
                if not event.region().intersects(r.toAlignedRect()):
                    continue
                is_active = self.active == c.id or c.id in self.group_clips
                p.save()
                muted = silent or c.muted
                grey = muted and theme.light()
                ink = "#9395a5" if grey else track_ink
                if muted and not grey:
                    p.setOpacity(0.45)
                p.setBrush(QColor("#eff0f4" if grey else head_bg if is_active else bg))
                if theme.light():
                    edge = tones["accent"] if is_active else ink
                    p.setPen(QPen(QColor(edge), 1.6 if is_active else 0.9,
                                  Qt.DashLine if grey else Qt.SolidLine))
                else:
                    p.setPen(QPen(QColor(tones["text"] if is_active else ink), 1.8 if is_active else 1.0))
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)

                p.setClipRect(r.adjusted(1, 1, -1, -1))
                if not theme.light():
                    p.fillRect(QRectF(r.left()+3, r.top()+2, max(0,r.width()-6), 15), QColor(bg))
                p.setFont(QFont(FONT, 8))
                p.setPen(QColor(tones["text"] if is_active else tones["dim"] if theme.light() else ink))
                label_txt = (tr("静音 · ") if muted else "") + c.name
                p.drawText(
                    r.adjusted(6, 1, -48, 0),
                    Qt.AlignTop | Qt.AlignLeft,
                    label_txt,
                )

                # Status pill on MIDI clips
                if self.track.kind == "midi" and r.width() > 64:
                    if self.rendering_id == c.id:
                        badge, bcol = tr("⟳ 合成中"), tones["cursor"]
                    elif c.id in self.rendered_ids:
                        badge, bcol = (tr("F0·已合成") if c.pitch_curve else tr("✓ 已合成")), tones["success"]
                    elif c.notes:
                        badge, bcol = ("F0" if c.pitch_curve else tr("待合成")), tones["activeText"]
                    else:
                        badge, bcol = "", ink
                    if badge:
                        p.setFont(QFont(FONT, 7))
                        p.setPen(QColor(bcol))
                        p.drawText(
                            r.adjusted(4, 1, -5, 0),
                            Qt.AlignTop | Qt.AlignRight,
                            badge,
                        )

                body_top = r.top() + 16
                body_h = max(4.0, r.bottom() - body_top - 2)
                if c.path:
                    wave_col = QColor(ink)
                    wave_col.setAlpha(245 if theme.light() and not muted else 205)
                    draw_wave(p, _request_peaks(c.path, self), r.adjusted(0, 16, 0, -2), wave_col)
                elif c.notes:
                    low = min(n.pitch for n in c.notes)
                    high = max(n.pitch for n in c.notes)
                    span_p = max(1, high - low)
                    p.setPen(QPen(QColor(ink), 2.0, Qt.SolidLine, Qt.RoundCap))
                    for n in c.notes:
                        ny = r.bottom() - 4 - (body_h - 4) * (n.pitch - low) / span_p
                        nx0 = r.left() + n.tick * self.scale()
                        nx1 = max(nx0 + 2.0, r.left() + n.end * self.scale() - 0.5)
                        p.drawLine(QPointF(nx0, ny), QPointF(nx1, ny))
                    if c.pitch_curve and len(c.pitch_curve) > 1:
                        f0_path = QPainterPath()
                        # A missing sample is a gap between separate user strokes.
                        previous = None
                        for step_i, m_val in c.pitch_curve:
                            fx = r.left() + (step_i * PITCH_STEP) * self.scale()
                            fy = r.bottom() - 4 - (body_h - 4) * max(0.0, min(1.0, (m_val - low) / span_p))
                            if previous is None or step_i != previous + 1:
                                f0_path.moveTo(fx, fy)
                            else:
                                f0_path.lineTo(fx, fy)
                            previous = step_i
                        p.setBrush(Qt.NoBrush)
                        p.setPen(QPen(QColor(tones["activeText"]), 1.0))
                        p.drawPath(f0_path)
                p.restore()

        if self.recording and self.recording["started"]:
            self.paint_take(p, w, h)

        cx = self.x_of(self.cursor)
        if 0 <= cx <= w:
            p.setPen(QPen(QColor(tones["cursor"]), 1.6))
            p.drawLine(QPointF(cx, 0), QPointF(cx, h))
            if not self.track:
                p.setBrush(QColor(tones["cursor"]))
                p.setPen(Qt.NoPen)
                p.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(cx - 5, 0),
                            QPointF(cx + 5, 0),
                            QPointF(cx + 5, 8),
                            QPointF(cx, 13),
                            QPointF(cx - 5, 8),
                        ]
                    )
                )
        for start, span, name in (self.group_preview or ([self.preview] if self.preview else [])):
            rect = QRectF(self.x_of(start), 3, max(18, span * self.scale()), h - 6)
            p.setBrush(QColor(255, 211, 100, 64))
            p.setPen(QPen(QColor(tones["activeText"]), 2, Qt.DashLine))
            p.drawRoundedRect(rect, 4, 4)
            p.drawText(rect.adjusted(6, 0, -3, 0), Qt.AlignVCenter, name)
        p.end()

    def clear_preview(self):
        if self.group_clips:
            self.previewEnded.emit()
        if self.preview_lane is not None:
            self.preview_lane.preview = None
            self.preview_lane.update()
            self.preview_lane = None
        self.unsetCursor()

    def destination(self, pos):
        point = self.mapToParent(pos)
        lane = self.parentWidget().childAt(point)
        if isinstance(lane, Lane) and lane.track:
            if (lane.track.kind == "midi") == (self.track.kind == "midi"):
                return lane
        return None

    def drag_start(self, event):
        clip, origin_x, _ = self.drag
        dx = event.position().x() - origin_x
        if abs(dx) <= 4:
            return clip.start
        raw = clip.start + dx / self.scale()
        free = event.modifiers() & Qt.AltModifier
        return max(0, round(raw) if free else round(raw / 120) * 120)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.drag:
            self.drag = None
            self.clear_preview()
            self.update()
            return
        super().keyPressEvent(event)

    def paint_take(self, painter, width, height):
        tones = theme.colors()
        start = self.x_of(self.recording["start"])
        left, right = max(0, round(start)), min(width, round(self.x_of(self.cursor)))
        if left >= width or right < 0:
            return
        painter.fillRect(QRectF(left, 2, max(2, right-left), height-4), QColor(tones["record"]))
        performance = self.recording.get("performance")
        if performance:
            painter.setPen(QPen(QColor(tones["error"]), 3))
            def line(pitch, begin, end):
                y = height * (1 - min(1, max(0, (pitch-36)/48))) * .75 + height * .15
                painter.drawLine(QPointF(start + begin*self.scale(), y), QPointF(end, y))
            for note in performance.notes:
                line(note.pitch, note.tick, start + note.end*self.scale())
            if performance.held:
                line(*performance.held, right)
            return
        envelope = self.recording["envelope"]
        ticks = round(envelope.seconds * 8 * self.project.bpm)
        rect = QRectF(start, 3, max(18., ticks * self.scale()), height - 6)
        draw_wave(painter, envelope.snapshot(), rect.adjusted(0, 16, 0, -2), QColor(tones["error"]))
        if right - left > 52:
            painter.fillRect(QRectF(right - 47, 3, 46, 15), QColor(tones["record"]))
            painter.setPen(QColor(tones["error"]))
            painter.drawText(right-44, 15, "● REC")

    def contextMenuEvent(self, event):
        # Handle the platform context event once and consume it before the
        # empty arrangement surface can open a second menu.
        event.accept()
        if not self.track:
            return
        pos = event.pos()
        clip = next((c for c in reversed(self.track.clips) if self.bounds(c).contains(pos)), None)
        self.setFocus()
        if clip and clip.id not in self.selected_clips:
            self.selected.emit(self.track.id, clip.id)
        self._show_context_menu(event.globalPos(), clip, self.tick_of(pos.x()))

    def mousePressEvent(self, event):
        x = event.position().x()
        tick = self.tick_of(x)
        if not self.track:
            if event.button() == Qt.LeftButton:
                if event.modifiers() & Qt.ShiftModifier:
                    self.loop_drag_start = tick
                else:
                    self.ruler_scrub = True
                    self.located.emit(tick)
            elif event.button() == Qt.RightButton:
                self.loop_drag_start = tick
            return

        hit_clip = next(
            (c for c in reversed(self.track.clips) if self.bounds(c).contains(event.position())),
            None,
        )
        if event.button() == Qt.LeftButton:
            self.setFocus()
            if hit_clip:
                if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier):
                    self.multiSelected.emit(self.track.id, hit_clip.id, event.modifiers())
                    return
                self.drag = (hit_clip, x, hit_clip.start)
                return
            self.selected.emit(self.track.id, "")
            self.located.emit(tick)

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if not self.track:
            self.loopEdited.emit(0, 0)
            return
        hit_clip = next(
            (c for c in reversed(self.track.clips) if self.bounds(c).contains(event.position())),
            None,
        )
        if hit_clip:
            self.drag = None
            self.contextAction.emit("edit_clip", self.track.id, hit_clip.id, 0)
        elif self.track.kind == "midi":
            bar = 480 * self.project.meter
            snapped = (self.tick_of(event.position().x()) // bar) * bar
            self.createClipRequested.emit(self.track.id, max(0, snapped))

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if not self.track:
            if self.loop_drag_start is not None:
                cur = self.tick_of(x)
                lo, hi = min(self.loop_drag_start, cur), max(self.loop_drag_start, cur)
                if hi - lo >= 240:
                    self.loopEdited.emit(round(lo / 120) * 120, round(hi / 120) * 120)
            elif self.ruler_scrub and (event.buttons() & Qt.LeftButton):
                self.located.emit(self.tick_of(x))
            return
        if self.drag:
            clip, origin_x, _ = self.drag
            start = self.drag_start(event)
            self.drag = (clip, origin_x, start)
            self.clear_preview()
            lane = self.destination(event.position().toPoint())
            self.preview_lane = lane
            if lane and clip.id in self.group_clips:
                self.previewMove.emit(self.track.id, clip.id, start, lane.track.id)
            elif lane and lane is not self:
                lane.preview = (start, self.project.span(clip), clip.name)
                lane.update()
            self.setCursor(Qt.ClosedHandCursor if lane else Qt.ForbiddenCursor)
            self.update()

    def mouseReleaseEvent(self, event):
        self.ruler_scrub = False
        self.loop_drag_start = None
        if self.drag and event.button() == Qt.LeftButton:
            clip = self.drag[0]
            start = self.drag_start(event)
            lane = self.destination(event.position().toPoint())
            self.drag = None
            self.clear_preview()
            self.update()
            if lane is None:
                return
            lane.setFocus()
            if lane is self and start == clip.start:
                self.selected.emit(self.track.id, clip.id)
            else:
                self.moved.emit(self.track.id, clip.id, start, lane.track.id)

    def wheelEvent(self, event):
        motion = event.pixelDelta() if not event.pixelDelta().isNull() else event.angleDelta()
        delta = motion.y() or motion.x()
        if not delta:
            event.accept()
            return
        if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            self.zoomRequested.emit(1.2 if delta > 0 else (1.0 / 1.2))
            event.accept()
            return
        if event.modifiers() & Qt.ShiftModifier or abs(motion.x()) > abs(motion.y()):
            self.scrollRequested.emit(-(motion.x() or motion.y()))
            event.accept()
            return
        super().wheelEvent(event)

    def _show_context_menu(self, global_pos, clip, tick):
        menu = QMenu(self)
        cid = clip.id if clip else ""
        if clip:
            grouped = clip.id in self.selected_clips
            mute = tr("恢复片段声音") if clip.muted else tr("静音此片段")
            if grouped:
                mute = tr("恢复所选片段声音") if clip.muted else tr("静音所选片段")
            menu.addAction(
                mute,
                lambda: self.contextAction.emit("mute_clip", self.track.id, cid, tick),
            )
            if self.track.kind == "midi":
                menu.addAction(
                    tr("在点击处切分片段"),
                    lambda: self.contextAction.emit("split_clip", self.track.id, cid, tick),
                )
            menu.addAction(
                tr("复制选中片段") if grouped else tr("重复片段"),
                lambda: self.contextAction.emit("duplicate_clip", self.track.id, cid, tick),
            )
            menu.addAction(
                tr("设为循环区间"),
                lambda: self.contextAction.emit("loop_clip", self.track.id, cid, tick),
            )
            menu.addSeparator()
            if self.track.kind == "midi":
                menu.addAction(
                    tr("渲染片段为人声轨"),
                    lambda: self.contextAction.emit("bounce", self.track.id, cid, tick),
                )
            elif self.track.kind == "audio":
                menu.addAction(
                    tr("分离人声与伴奏"),
                    lambda: self.contextAction.emit("separate", self.track.id, cid, tick),
                )
            elif self.track.kind == "vocal":
                menu.addAction(
                    tr("添加至音色库…"),
                    lambda: self.contextAction.emit("add_voice", self.track.id, cid, tick),
                )
                menu.addAction(
                    tr("转录为 MIDI 与歌词…"),
                    lambda: self.contextAction.emit("transcribe", self.track.id, cid, tick),
                )
                menu.addAction(
                    tr("SVC 转换音色…"),
                    lambda: self.contextAction.emit("svc", self.track.id, cid, tick),
                )
            menu.addSeparator()
            menu.addAction(
                tr("删除选中片段") if grouped else tr("删除此片段"),
                lambda: self.contextAction.emit("delete_clip", self.track.id, cid, tick),
            )
        else:
            if self.track.kind == "midi":
                menu.addAction(
                    tr("在此新建 MIDI 片段"),
                    lambda: self.createClipRequested.emit(self.track.id, (tick // 480) * 480),
                )
            else:
                menu.addAction(
                    tr("向本轨导入音频…"),
                    lambda: self.contextAction.emit("append_audio", self.track.id, "", tick),
                )
            add = menu.addMenu(tr("添加轨道"))
            for kind, name in KINDS.items():
                add.addAction(name, lambda k=kind: self.addTrackRequested.emit(k))
        menu.exec(global_pos)
        menu.deleteLater()


class AudioClipCanvas(QWidget):
    """Interactive time-aligned waveform editor for Vocal and Audio clips."""

    seekRequested = Signal(int)

    def __init__(self, colors):
        super().__init__()
        self.c = colors
        self.peaks = []
        self.live_take = None
        self.clip_start = 0
        self.clip_ticks = 1920
        self.cursor_tick = 0
        self.meter = 4
        self.scrubbing = False
        self.hover_tick = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumHeight(170)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("悬停查看小节与拍点，松开鼠标定位播放头"))

    def set_clip_state(self, path, clip_start, clip_ticks, cursor_tick, meter):
        self.live_take = None
        self._wave_path = path
        self.peaks = _request_peaks(path, self) if path else []
        self.hover_tick = None
        self.clip_start = clip_start
        self.clip_ticks = max(1, clip_ticks)
        self.cursor_tick = cursor_tick
        self.meter = max(2, meter)
        self.update()

    def peaks_ready(self, key):
        path = getattr(self, "_wave_path", None)
        if path and self.live_take is None and str(Path(path)) == key[0]:
            self.peaks = _request_peaks(path, self)
            self.update()

    def live(self, take, bpm):
        self.live_take = take
        self.hover_tick = None
        self.peaks = take["envelope"].snapshot()
        self.clip_start = take["start"]
        self.clip_ticks = max(1, round(take["envelope"].seconds * bpm * 8))
        self.cursor_tick = self.clip_start + self.clip_ticks
        self.scrubbing = False
        self.update()

    def _tick_at(self, x):
        pad = 12.0
        usable = max(1.0, self.width() - 2 * pad)
        ratio = max(0.0, min(1.0, (x - pad) / usable))
        return round(self.clip_start + ratio * self.clip_ticks)

    def _x_of(self, tick):
        pad = 12.0
        usable = max(1.0, self.width() - 2 * pad)
        return pad + ((tick - self.clip_start) / max(1, self.clip_ticks)) * usable

    def paintEvent(self, e):
        tones = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        c = self.c
        ruler_h = 24
        p.fillRect(self.rect(), QColor(c["field"]))
        p.fillRect(QRectF(0, 0, w, ruler_h), QColor(c["panel"]))
        p.setPen(QColor(c["rule"]))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.drawLine(0, ruler_h, w, ruler_h)

        bar_ticks = 480 * self.meter
        step = bar_ticks
        while (step / max(1, self.clip_ticks)) * max(1, w - 24) < 54:
            step *= 2
        first = (self.clip_start // step) * step
        p.setFont(QFont(MONO, 9))
        for t in range(first, self.clip_start + self.clip_ticks + step, step):
            if t < self.clip_start:
                continue
            x = self._x_of(t)
            if 10 <= x <= w - 10:
                p.setPen(QColor(c["grid"]))
                p.drawLine(QPointF(x, ruler_h), QPointF(x, h))
                p.setPen(QColor(c["muted"]))
                p.drawText(QRectF(x + 4, 2, 52, ruler_h - 4), Qt.AlignVCenter, f"{t // bar_ticks + 1:02}")

        mid_y = ruler_h + (h - ruler_h) * 0.5
        p.setPen(QColor(c["grid"]))
        p.drawLine(QPointF(12, mid_y), QPointF(w - 12, mid_y))

        if not self.live_take and getattr(self, "_wave_path", None):
            self.peaks = _request_peaks(self._wave_path, self)
        if len(self.peaks) or self.live_take:
            color = QColor(tones["error"] if self.live_take else tones["accent"])
            draw_wave(p, self.peaks, QRectF(12, ruler_h, max(1, w - 24), h - ruler_h), color)
        else:
            p.setPen(QColor(c["muted"]))
            p.setFont(QFont(FONT, 11))
            p.drawText(
                QRectF(0, ruler_h, w, h - ruler_h),
                Qt.AlignCenter,
                tr("此轨暂无音频片段 · 点击轨头「● 录音」或下方「向本轨导入音频」开始制作"),
            )

        if self.hover_tick is not None and len(self.peaks) and not self.live_take:
            x = self._x_of(self.hover_tick)
            beat, remainder = divmod(self.hover_tick, 480)
            stamp = f"{beat // self.meter + 1:03} · {beat % self.meter + 1} · {remainder:03}"
            p.setPen(QPen(QColor(c["muted"]), 1, Qt.DashLine))
            p.drawLine(QPointF(x, ruler_h), QPointF(x, h))
            label = QRectF(min(max(0, x - 58), w - 116), 1, 116, ruler_h - 2)
            p.fillRect(label, QColor(c["panel"]))
            p.setPen(QColor(c["cursor"]))
            p.drawText(label, Qt.AlignCenter, stamp)
        if self.clip_start <= self.cursor_tick <= self.clip_start + self.clip_ticks:
            cx = self._x_of(self.cursor_tick)
            p.setPen(QPen(QColor(c["cursor"]), 1.8))
            p.drawLine(QPointF(cx, 0), QPointF(cx, h))
        p.end()

    def leaveEvent(self, event):
        self.hover_tick = None
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and len(self.peaks) and not self.live_take:
            self.scrubbing = True
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if len(self.peaks) and not self.live_take:
            self.hover_tick = self._tick_at(e.position().x())
            self.update()

    def mouseReleaseEvent(self, e):
        if self.scrubbing and e.button() == Qt.LeftButton:
            self.scrubbing = False
            self.seekRequested.emit(self._tick_at(e.position().x()))
