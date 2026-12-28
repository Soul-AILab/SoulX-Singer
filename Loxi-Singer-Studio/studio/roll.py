from dataclasses import replace

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QLineEdit, QMenu, QWidget

from .pitch import (
    PITCH_STEP,
    CONTINUATIONS,
    apply_lyrics_to_notes,
    draw_pitch,
    apply_vibrato,
    measured_midi,
    offset_pitch,
    composite_midi_curve,
    curve_dict,
    erase_range,
    resolve_monophonic,
    shift_curve_for_notes,
    shift_measured,
    split_note_at,
)
from .score import Note, PPQ
from .i18n import tr


def pitch_name(p):
    return ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][
        int(p) % 12
    ] + str(int(p) // 12 - 1)


def cents_label(midi_float):
    nearest = round(midi_float)
    cents = round((midi_float - nearest) * 100)
    sign = "+" if cents >= 0 else ""
    return f"{pitch_name(max(1, min(127, nearest)))} {sign}{cents}¢"


class InlineLyricEdit(QLineEdit):
    stepRequested = Signal(int)
    committed = Signal()
    cancelled = Signal()

    def event(self, e):
        if e.type() == QEvent.KeyPress and e.key() in (Qt.Key_Tab, Qt.Key_Backtab):
            e.accept()
            self.stepRequested.emit(-1 if (e.key() == Qt.Key_Backtab or e.modifiers() & Qt.ShiftModifier) else 1)
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()
            self.committed.emit()
            return
        if e.key() == Qt.Key_Escape:
            e.accept()
            self.cancelled.emit()
            return
        super().keyPressEvent(e)


class Roll(QAbstractScrollArea):
    edited = Signal(list)
    pitchEdited = Signal(list)
    scoreEdited = Signal(list, list)
    notesMoved = Signal(list, list, object)
    selected = Signal()
    seek = Signal(int)
    audition = Signal(int)
    editLyric = Signal(int)
    batchLyricsRequested = Signal()
    toolChanged = Signal(str)
    hint = Signal(str)

    keywidth = 56
    ruler = 34
    row = 24

    def __init__(self, score):
        super().__init__()
        self.score = score
        self.ai_f0 = []
        self.ai_from_source = False
        self.issue_indices = set()
        self.match_indices = set()
        self.selection = set()
        self.clipboard = []
        self.snap = 120
        self.zoom = 82
        self.height_mode = False
        self._row_zoom = None
        self._pinch_vertical = None
        self.cursor_tick = 0
        self._tool = "select"
        self.pen_inserted = False
        self.drag = None
        self.marquee = None
        self.marquee_base = set()
        self.ruler_scrub = False
        self.pan_origin = None
        self.pitch_stroke = []
        self.tune_drag = None
        self.tune_cents = 0
        self.erase_span = None
        self.preview = {}
        self.active_audition_pitch = None
        self.loop_range = (0, 0)
        self.show_pitch_curve = True

        self.setFocusPolicy(Qt.StrongFocus)
        self.viewport().setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.horizontalScrollBar().valueChanged.connect(self._on_scroll)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll)

        self.inline_edit = InlineLyricEdit(self.viewport())
        self.inline_edit.hide()
        self.inline_index = None
        self.inline_edit.committed.connect(self.commit_inline_lyric)
        self.inline_edit.cancelled.connect(self.cancel_inline_lyric)
        self.inline_edit.editingFinished.connect(self._finish_inline_if_visible)
        self.inline_edit.stepRequested.connect(self.step_inline_lyric)

        self.update_ranges()

    @property
    def pen(self):
        return self._tool == "note"

    @pen.setter
    def pen(self, enabled):
        new_tool = "note" if enabled else ("select" if self._tool == "note" else self._tool)
        self.set_tool(new_tool, emit_signal=False)

    @property
    def tool(self):
        return self._tool

    def set_tool(self, mode, emit_signal=True):
        if mode not in ("select", "note", "split", "pitch", "tune", "erase"):
            return
        if self._tool == mode:
            return
        self.commit_inline_lyric()
        self.cancel_pitch_edit()
        self._tool = mode
        self._update_cursor_shape()
        self.viewport().update()
        if emit_signal:
            self.toolChanged.emit(mode)

    def _update_cursor_shape(self, pos=None):
        if self._tool in ("note", "pitch"):
            self.viewport().setCursor(Qt.CrossCursor)
        elif self._tool == "tune":
            self.viewport().setCursor(Qt.SizeVerCursor)
        elif self._tool == "erase":
            self.viewport().setCursor(Qt.PointingHandCursor)
        elif self._tool == "split":
            self.viewport().setCursor(Qt.SplitHCursor)
        else:
            if pos is not None:
                i = self.hit(pos)
                if i is not None:
                    r = self.rect(self.score.notes[i])
                    if r.right() - pos.x() < 7 or (r.width() > 18 and pos.x() - r.left() < 6):
                        self.viewport().setCursor(Qt.SizeHorCursor)
                        return
            self.viewport().setCursor(Qt.ArrowCursor)

    def _on_scroll(self):
        if self.inline_edit.isVisible() and self.inline_index is not None:
            self._position_inline_editor()
        self.viewport().update()

    def update_ranges(self):
        w, h = self.viewport().width(), self.viewport().height()
        self.horizontalScrollBar().setRange(
            0,
            max(
                0,
                round(max(self.score.end, PPQ * 16) * self.zoom / PPQ) + w // 2,
                w - self.keywidth,
            ),
        )
        self.horizontalScrollBar().setPageStep(max(1, w - self.keywidth))
        self.verticalScrollBar().setRange(0, max(0, 127 * self.row - h + self.ruler))
        self.verticalScrollBar().setPageStep(max(1, h - self.ruler))
        self.viewport().update()

    def center_pitch(self):
        avg = (
            sum(n.pitch for n in self.score.notes) / len(self.score.notes)
            if self.score.notes
            else 64
        )
        self.verticalScrollBar().setValue(
            round((127 - avg) * self.row - (self.viewport().height() - self.ruler) / 2)
        )

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update_ranges()

    def x(self, t):
        return self.keywidth + t * self.zoom / PPQ - self.horizontalScrollBar().value()

    def y(self, p):
        return self.ruler + (127 - p) * self.row - self.verticalScrollBar().value()

    def y_midi(self, midi_float):
        return self.ruler + (127.5 - midi_float) * self.row - self.verticalScrollBar().value()

    def midi_at(self, py):
        return max(
            1.0,
            min(
                127.0,
                127.5 - (py - self.ruler + self.verticalScrollBar().value()) / self.row,
            ),
        )

    def tick_float(self, px):
        return max(
            0.0,
            (px - self.keywidth + self.horizontalScrollBar().value()) * PPQ / self.zoom,
        )

    def tick(self, px):
        return round(self.tick_float(px))

    def pitch(self, py):
        return max(
            1,
            min(
                127,
                127 - int((py - self.ruler + self.verticalScrollBar().value()) // self.row),
            ),
        )

    def quantize(self, t, free=False):
        if free or self.snap <= 1:
            return max(0, round(t))
        return max(0, round(t / self.snap) * self.snap)

    def rect(self, n):
        return QRectF(
            self.x(n.tick) + 1,
            self.y(n.pitch) + 2,
            max(2, n.length * self.zoom / PPQ - 1),
            self.row - 4,
        )

    def _emit_notes_and_curve(self, notes, curve=None):
        if curve is None:
            self.edited.emit(notes)
        else:
            self.scoreEdited.emit(notes, curve)

    # ---------- Inline Lyric Editing ----------
    def open_inline_lyric(self, index):
        if not (0 <= index < len(self.score.notes)):
            return
        self.selection = {index}
        self.selected.emit()
        self.inline_index = index
        n = self.score.notes[index]
        self.inline_edit.setText("-" if n.slur else n.lyric)
        self._position_inline_editor()
        self.inline_edit.show()
        self.inline_edit.raise_()
        self.inline_edit.setFocus()
        self.inline_edit.selectAll()

    def _position_inline_editor(self):
        if self.inline_index is None or not (0 <= self.inline_index < len(self.score.notes)):
            self.inline_edit.hide()
            return
        r = self.rect(self.score.notes[self.inline_index])
        w = max(56, min(160, round(r.width()) + 16))
        h = max(22, round(r.height()) + 4)
        x = max(self.keywidth + 2, round(r.left()))
        y = max(self.ruler + 1, round(r.center().y() - h / 2))
        self.inline_edit.setGeometry(x, y, w, h)

    def cancel_inline_lyric(self):
        self.inline_index = None
        self.inline_edit.hide()
        self.setFocus()

    def _finish_inline_if_visible(self):
        if self.inline_edit.isVisible():
            self.commit_inline_lyric()

    def commit_inline_lyric(self):
        if self.inline_index is None or not self.inline_edit.isVisible():
            self.inline_index = None
            self.inline_edit.hide()
            return
        idx = self.inline_index
        self.inline_index = None
        raw = self.inline_edit.text().strip()
        self.inline_edit.hide()
        if 0 <= idx < len(self.score.notes) and raw:
            notes = list(self.score.notes)
            if raw in CONTINUATIONS and notes[idx].tick == min(n.tick for n in notes):
                self.hint.emit(tr("片段首音需要歌词，无法设为转音"))
                return
            self.edited.emit(apply_lyrics_to_notes(notes, [raw], start_index=idx))
            self.selection = {idx}
            self.selected.emit()

    def step_inline_lyric(self, delta):
        idx = self.inline_index
        self.commit_inline_lyric()
        if idx is None or not self.score.notes:
            return
        nxt = max(0, min(len(self.score.notes) - 1, idx + delta))
        n = self.score.notes[nxt]
        # Auto-scroll horizontally & vertically to keep target note visible
        nx = self.x(n.tick)
        if nx < self.keywidth + 20 or nx > self.viewport().width() - 80:
            self.horizontalScrollBar().setValue(
                max(0, round(n.tick * self.zoom / PPQ - (self.viewport().width() - self.keywidth) * 0.35))
            )
        ny = self.y(n.pitch)
        if ny < self.ruler + 10 or ny > self.viewport().height() - self.row * 2:
            self.verticalScrollBar().setValue(
                max(0, round((127 - n.pitch) * self.row - (self.viewport().height() - self.ruler) * 0.5))
            )
        self.open_inline_lyric(nxt)

    # ---------- Pitch Curve Drawing Helpers ----------
    def move_curves(self, indices, dt, dp):
        score = self.score
        curve = shift_curve_for_notes(score.pitch_curve, score.notes, indices, dt, dp)
        if self.ai_from_source:
            raw = shift_measured(score.source_f0, score.source_bpm, score.notes, indices, dt, dp)
            frames = replace(score, source_f0=raw).original_f0()
        else:
            frames = shift_measured(self.ai_f0, score.bpm, score.notes, indices, dt, dp)
        return curve, frames

    def commit_move(self, notes, indices, dt, dp):
        if dt or dp:
            curve = shift_curve_for_notes(self.score.pitch_curve, self.score.notes, indices, dt, dp)
            self.notesMoved.emit(notes, curve, (set(indices), dt, dp))

    def cancel_pitch_edit(self):
        self.tune_drag = None
        self.tune_cents = 0
        self.pitch_stroke = []
        self.erase_span = None
        self.viewport().update()

    def extend_stroke(self, pos):
        t = self.tick_float(pos.x())
        if self.erase_span is not None:
            lo, hi = self.erase_span
            self.erase_span = min(lo, t), max(hi, t)
        elif self.pitch_stroke:
            self.pitch_stroke.append((t, self.midi_at(pos.y())))

    def update_tune(self, event):
        # Integrate movement so pressing or releasing Option mid-drag does not
        # rescale the entire gesture, including the final mouse-up event.
        last_y, indices, previous = self.tune_drag
        scale = 1 if event.modifiers() & Qt.AltModifier else 100 / self.row
        y = event.position().y()
        cents = max(-100., min(100., previous + (last_y - y) * scale))
        self.tune_drag = y, indices, cents
        self.tune_cents = round(cents)
        self.viewport().update()

    def preview_curves(self):
        if self.tune_drag is not None:
            return offset_pitch(self.score, self.tune_drag[1], self.tune_cents, self.ai_f0), self.ai_f0
        if self.erase_span is not None:
            lo, hi = self.erase_span
            return erase_range(self.score.pitch_curve, lo - PITCH_STEP, hi + PITCH_STEP), self.ai_f0
        if self.pitch_stroke:
            return draw_pitch(self.score, self.score.pitch_curve, self.pitch_stroke, self.ai_f0), self.ai_f0
        if self.preview and self.drag and self.drag[1] == "move":
            i = next(iter(self.preview))
            old, new = self.score.notes[i], self.preview[i]
            return self.move_curves(self.preview, new.tick - old.tick, new.pitch - old.pitch)
        return self.score.pitch_curve, self.ai_f0

    def paint_pitch_curves(self, p, w, h, ai_color="#828579", user_color="#ffffff", halo_color="#27291f"):
        if not self.show_pitch_curve or not self.score.notes:
            return
        t_left = max(0.0, self.tick_float(self.keywidth) - PITCH_STEP * 2)
        t_right = min(float(self.score.end + PITCH_STEP * 2), self.tick_float(w) + PITCH_STEP * 2)
        if t_right <= t_left:
            return
        px_span = max(1, w - self.keywidth)
        n_samples = min(900, max(120, px_span // 2))
        ticks = np.linspace(t_left, t_right, n_samples)

        # 1. Base / AI Pitch curve
        preview_curve, frames = self.preview_curves()
        base = measured_midi(ticks, self.score.bpm, frames)
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        ai_pen = QPen(QColor(ai_color), 1.6 if self._tool in ("pitch", "tune", "erase") else 1.2)
        p.setPen(ai_pen)
        p.setBrush(Qt.NoBrush)
        self._stroke_voiced_path(p, ticks, base, base > 0)

        # 2. Composite User Pitch curve where user overrides exist
        if preview_curve:
            temp_score = replace(self.score, pitch_curve=preview_curve)
            comp = composite_midi_curve(temp_score, ticks, ai_f0=frames)
            table = curve_dict(preview_curve)
            steps = np.round(ticks / PITCH_STEP).astype(int)
            user_mask = np.array(
                [s in table for s in steps],
                dtype=bool,
            )
            if np.any(user_mask):
                halo = QColor(halo_color)
                halo.setAlpha(120)
                p.setPen(QPen(halo, 4.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                self._stroke_voiced_path(p, ticks, comp, user_mask)
                p.setPen(QPen(QColor(user_color), 2.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                self._stroke_voiced_path(p, ticks, comp, user_mask)
        p.restore()

    def _stroke_voiced_path(self, painter, ticks, midi_vals, mask):
        path = QPainterPath()
        started = False
        for t, m, ok in zip(ticks, midi_vals, mask):
            if not ok or m <= 0.0:
                started = False
                continue
            pt = QPointF(self.x(t), self.y_midi(m))
            if not started:
                path.moveTo(pt)
                started = True
            else:
                path.lineTo(pt)
        painter.drawPath(path)

    def paint_overlays(self, p, w, h, accent="#ffc656"):
        """Draw marquee box, split guide line, loop bracket, and live pitch HUD."""
        # Loop bracket on ruler
        loop_a, loop_b = self.loop_range
        if loop_b > loop_a:
            lx0 = max(self.keywidth, round(self.x(loop_a)))
            lx1 = min(w, round(self.x(loop_b)))
            if lx1 > lx0:
                band = QColor(accent)
                band.setAlpha(48)
                p.fillRect(QRectF(lx0, 0, lx1 - lx0, self.ruler), band)
                p.setPen(QPen(QColor(accent), 2))
                p.drawLine(lx0, 1, lx1, 1)

        # Marquee selection rectangle
        if self.marquee is not None:
            p.save()
            fill = QColor(accent)
            fill.setAlpha(38)
            p.fillRect(self.marquee, fill)
            p.setPen(QPen(QColor(accent), 1.2, Qt.DashLine))
            p.drawRect(self.marquee)
            p.restore()

        hover = getattr(self, "hover", None)
        if hover and hover.x() >= self.keywidth and hover.y() >= self.ruler:
            if self._tool == "split":
                idx = self.hit(hover)
                if idx is not None:
                    n = self.score.notes[idx]
                    cut = self.quantize(self.tick_float(hover.x()))
                    if not (n.tick < cut < n.end):
                        cut = self.tick(hover.x())
                    if n.tick < cut < n.end:
                        sx = round(self.x(cut))
                        r = self.rect(n)
                        p.save()
                        p.setPen(QPen(QColor("#ff6f59"), 2, Qt.DashLine))
                        p.drawLine(sx, round(r.top() - 3), sx, round(r.bottom() + 3))
                        p.restore()
            elif self._tool in ("pitch", "tune", "erase"):
                if self._tool == "tune":
                    if self.tune_drag is None:
                        return
                    tag = f"{self.tune_cents:+d} ¢"
                else:
                    erase = self._tool == "erase" or self.erase_span is not None
                    tag = (tr("擦除音高 · ") if erase else "") + cents_label(self.midi_at(hover.y()))
                p.save()
                p.setFont(QFont("Liberation Mono", 9))
                width = p.fontMetrics().horizontalAdvance(tag) + 14
                box_r = QRectF(min(w - width - 8, hover.x() + 12), max(self.ruler + 4, hover.y() - 29), width, 21)
                bg = QColor("#151816")
                bg.setAlpha(215)
                p.setBrush(bg)
                p.setPen(QColor(accent))
                p.drawRoundedRect(box_r, 4, 4)
                p.setPen(QColor("#ffffff"))
                p.drawText(box_r, Qt.AlignCenter, tag)
                p.restore()

    def paintEvent(self, e):
        p = QPainter(self.viewport())
        w, h = self.viewport().width(), self.viewport().height()
        p.fillRect(self.viewport().rect(), QColor("#192126"))
        p.setFont(QFont("Sans Serif", 9))
        for pitch in range(self.pitch(h), self.pitch(self.ruler) + 1):
            y = self.y(pitch)
            black = pitch % 12 in (1, 3, 6, 8, 10)
            p.fillRect(
                QRectF(0, y, w, self.row), QColor("#192126" if black else "#202a30")
            )
            p.fillRect(
                QRectF(0, y, self.keywidth, self.row - 1),
                QColor("#253036" if black else "#a5b4b8"),
            )
            if pitch % 12 in (0, 5):
                p.setPen(QColor("#24313a"))
                p.drawText(
                    QRectF(4, y, self.keywidth - 12, self.row),
                    Qt.AlignRight | Qt.AlignVCenter,
                    pitch_name(pitch),
                )
            if pitch % 12 == 0:
                p.setPen(QColor("#405058"))
                p.drawLine(
                    QPointF(self.keywidth, y + self.row - 1),
                    QPointF(w, y + self.row - 1),
                )
        p.fillRect(0, 0, w, self.ruler, QColor("#263137"))
        step = max(self.snap, PPQ // 8)
        first = (self.tick(self.keywidth) // step) * step
        for t in range(first, self.tick(w) + step, step):
            x = round(self.x(t))
            if x < self.keywidth:
                continue
            bar = t % (PPQ * self.score.meter) == 0
            beat = t % PPQ == 0
            p.setPen(QColor("#52636a" if bar else "#38464d" if beat else "#2a353a"))
            p.drawLine(x, 0 if bar else self.ruler - 5 if beat else self.ruler, x, h)
            if bar:
                p.setPen(QColor("#cfdbdd"))
                p.drawText(x + 6, 21, str(t // (PPQ * self.score.meter) + 1))
        p.save()
        p.setClipRect(
            self.keywidth, self.ruler, max(0, w - self.keywidth), max(0, h - self.ruler)
        )
        p.setRenderHint(QPainter.Antialiasing)
        pitch_mode = self._tool in ("pitch", "tune", "erase")
        for i, n in enumerate(self.score.notes):
            n = self.preview.get(i, n)
            r = self.rect(n)
            if (
                r.right() < self.keywidth
                or r.left() > w
                or r.top() > h
                or r.bottom() < self.ruler
            ):
                continue
            chosen = i in self.selection
            fill = QColor("#acf0cb" if chosen else "#6fc6aa")
            if pitch_mode:
                fill.setAlpha(115 if chosen else 78)
            p.setPen(
                QPen(
                    QColor("#effff7") if chosen else QColor("#64bfa6"),
                    1.5 if chosen else 0.8,
                )
            )
            p.setBrush(fill)
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor("#102e29" if not pitch_mode else "#dff7ee"))
            p.save()
            p.setClipRect(r, Qt.IntersectClip)
            if r.width() > 16:
                p.drawText(
                    r.adjusted(5, 0, -2, 0),
                    Qt.AlignVCenter,
                    "—" if n.slur else n.lyric,
                )
            p.restore()
        self.paint_pitch_curves(p, w, h)
        p.restore()
        self.paint_overlays(p, w, h, "#ffbd67")
        x = self.x(self.cursor_tick)
        if x >= self.keywidth:
            p.setPen(QPen(QColor("#ffbd67"), 2))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            p.setBrush(QColor("#ffbd67"))
            p.drawPolygon([QPointF(x - 5, 1), QPointF(x + 5, 1), QPointF(x, 9)])
        p.end()

    def hit(self, pos):
        return next(
            (i for i, n in enumerate(self.score.notes) if self.rect(n).contains(pos)),
            None,
        )

    # ---------- Mouse Interaction ----------
    def mousePressEvent(self, e):
        self.pen_inserted = False
        self.commit_inline_lyric()
        self.setFocus()
        pos = e.position()

        # Middle-button pan
        if e.button() == Qt.MiddleButton:
            self.pan_origin = (
                pos,
                self.horizontalScrollBar().value(),
                self.verticalScrollBar().value(),
            )
            self.viewport().setCursor(Qt.ClosedHandCursor)
            return

        # Ruler click / drag-scrub
        if pos.y() < self.ruler:
            if e.button() == Qt.LeftButton and pos.x() >= self.keywidth:
                self.ruler_scrub = True
                free = bool(e.modifiers() & Qt.AltModifier)
                t = self.tick(pos.x()) if free else self.tick(pos.x())
                self.seek.emit(max(0, t))
            return

        # Piano keyboard audition
        if pos.x() < self.keywidth:
            p = self.pitch(pos.y())
            self.active_audition_pitch = p
            self.audition.emit(p)
            self.viewport().update()
            return

        if self._tool == "tune":
            if e.button() != Qt.LeftButton:
                return
            i = self.hit(pos)
            if i is None:
                self.selection.clear()
            elif e.modifiers() & Qt.ShiftModifier:
                self.selection.symmetric_difference_update({i})
            elif i not in self.selection:
                self.selection = {i}
            self.selected.emit()
            if i in self.selection:
                if self.ai_f0:
                    self.tune_drag = (pos.y(), self.selection.copy(), 0.)
                else:
                    self.hint.emit(tr("请先合成歌声或使用原唱 F0，再拖动微调。"))
            self.viewport().update()
            return

        # Preview the entire gesture before committing a single undoable edit.
        if self._tool in ("pitch", "erase"):
            t = self.tick_float(pos.x())
            if self._tool == "erase" or e.button() == Qt.RightButton:
                self.erase_span = (t, t)
            elif e.button() == Qt.LeftButton:
                self.pitch_stroke = [(t, self.midi_at(pos.y()))]
            self.viewport().update()
            return

        # Split tool
        if self._tool == "split" and e.button() == Qt.LeftButton:
            i = self.hit(pos)
            if i is not None:
                n = self.score.notes[i]
                free = bool(e.modifiers() & Qt.AltModifier)
                cut = self.tick(pos.x()) if free else self.quantize(self.tick_float(pos.x()))
                if not (n.tick < cut < n.end):
                    cut = self.tick(pos.x())
                notes, sel = split_note_at(self.score.notes, i, cut)
                if notes != self.score.notes:
                    self.edited.emit(notes)
                    self.selection = sel
                    self.selected.emit()
            return

        i = self.hit(pos)
        if i is None:
            if e.button() == Qt.RightButton:
                self._open_context_menu(e.globalPosition().toPoint(), None, pos)
                return
            if self.pen and e.button() == Qt.LeftButton:
                self.selection.clear()
                self.selected.emit()
                self.pen_inserted = self.insert(pos, begin_drag=True)
            elif e.button() == Qt.LeftButton:
                if not (e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier)):
                    self.selection.clear()
                    self.selected.emit()
                self.marquee_base = set(self.selection)
                self.marquee = QRectF(pos, pos)
        else:
            if e.button() == Qt.RightButton:
                if i not in self.selection:
                    self.selection = {i}
                    self.selected.emit()
                if e.modifiers() & Qt.AltModifier:
                    self.remove()
                else:
                    self._open_context_menu(e.globalPosition().toPoint(), i, pos)
                self.viewport().update()
                return
            if e.modifiers() & Qt.ShiftModifier and self.selection:
                anchor = min(self.selection)
                lo, hi = min(anchor, i), max(anchor, i)
                self.selection = set(range(lo, hi + 1))
            elif e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
                self.selection.symmetric_difference_update({i})
            elif i not in self.selection:
                self.selection = {i}
            self.selected.emit()
            if i in self.selection and e.button() == Qt.LeftButton:
                r = self.rect(self.score.notes[i])
                mode = (
                    "resize_right"
                    if r.right() - pos.x() < 7
                    else "resize_left"
                    if (r.width() > 18 and pos.x() - r.left() < 6)
                    else "move"
                )
                self.drag = (pos, mode, self.score.notes[i].pitch)
                self.audition.emit(self.score.notes[i].pitch)
        self.viewport().update()

    def insert(self, pos, begin_drag=False):
        tick = self.tick(pos.x())
        if any(n.tick <= tick < n.end for n in self.score.notes):
            self.hint.emit(tr("这一拍已有主唱音符。要改音高，请上下拖动原音符。"))
            return False
        left = max((n.end for n in self.score.notes if n.end <= tick), default=0)
        right = min((n.tick for n in self.score.notes if n.tick > tick), default=None)
        t = max(left, self.quantize(tick))
        if right is not None and t >= right:
            t = max(left, (tick // self.snap) * self.snap)
        length = max(self.snap, PPQ // 2)
        if right is not None:
            length = min(length, right - t)
        if length < 1:
            return False
        default_word = "la" if getattr(self.score, "language", "zh") == "en" else "啦"
        new = Note(t, length, self.pitch(pos.y()), default_word)
        self.edited.emit(self.score.notes + [new])
        if new in self.score.notes:
            idx = self.score.notes.index(new)
            self.selection = {idx}
            self.selected.emit()
            self.audition.emit(new.pitch)
            if begin_drag:
                self.drag = (pos, "draw_len", new.pitch)
            return True
        return False

    def mouseDoubleClickEvent(self, e):
        if (
            e.button() != Qt.LeftButton
            or e.position().x() < self.keywidth
            or e.position().y() < self.ruler
        ):
            return
        if self._tool in ("pitch", "tune", "erase", "split"):
            return
        if self.pen and self.pen_inserted:
            self.pen_inserted = False
            self.drag = None
            return
        self.marquee = None
        i = self.hit(e.position())
        if i is not None:
            self.drag = None
            self.editLyric.emit(i)
        else:
            self.insert(e.position())

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.pan_origin is not None:
            origin, sx, sy = self.pan_origin
            self.horizontalScrollBar().setValue(round(sx - (pos.x() - origin.x())))
            self.verticalScrollBar().setValue(round(sy - (pos.y() - origin.y())))
            return

        if self.ruler_scrub:
            self.seek.emit(max(0, self.tick(pos.x())))
            return

        if self.active_audition_pitch is not None:
            p = self.pitch(pos.y())
            if p != self.active_audition_pitch:
                self.active_audition_pitch = p
                self.audition.emit(p)
                self.viewport().update()
            return

        if self._tool == "tune":
            if self.tune_drag is not None:
                self.update_tune(e)
            return
        if self._tool in ("pitch", "erase"):
            self.extend_stroke(pos)
            self.viewport().update()
            return

        if self.marquee is not None:
            self.marquee = QRectF(self.marquee.topLeft(), pos).normalized()
            hit_set = {
                idx
                for idx, n in enumerate(self.score.notes)
                if self.marquee.intersects(self.rect(n))
            }
            new_sel = self.marquee_base | hit_set
            if new_sel != self.selection:
                self.selection = new_sel
                self.selected.emit()
            self.viewport().update()
            return

        if not self.drag:
            self._update_cursor_shape(pos)
            return

        origin, mode, last_pitch = self.drag
        free = bool(e.modifiers() & Qt.AltModifier)
        raw_dt = self.tick_float(pos.x()) - self.tick_float(origin.x())
        dt = round(raw_dt) if free else round(raw_dt / self.snap) * self.snap
        dp = self.pitch(pos.y()) - self.pitch(origin.y())

        if mode == "move" and self.selection:
            dt, dp = self.limit_move(self.selection, dt, dp)
            lead_idx = min(self.selection)
            cur_pitch = max(1, min(127, self.score.notes[lead_idx].pitch + dp))
            if cur_pitch != last_pitch:
                self.drag = (origin, mode, cur_pitch)
                self.audition.emit(cur_pitch)

        for i in self.selection:
            n = self.score.notes[i]
            if mode == "resize_right":
                min_len = 15 if free else self.snap
                self.preview[i] = replace(n, length=max(min_len, n.length + dt))
            elif mode == "resize_left":
                min_len = 15 if free else self.snap
                new_tick = max(0, min(n.end - min_len, n.tick + dt))
                self.preview[i] = replace(n, tick=new_tick, length=n.end - new_tick)
            elif mode == "draw_len":
                end_t = self.tick(pos.x()) if free else self.quantize(self.tick_float(pos.x()) + self.snap * 0.5)
                new_len = max(self.snap, end_t - n.tick)
                if new_len != n.length:
                    self.preview[i] = replace(n, length=new_len)
            else:
                self.preview[i] = replace(
                    n,
                    tick=max(0, n.tick + dt),
                    pitch=max(1, min(127, n.pitch + dp)),
                )
        self.viewport().update()

    def mouseReleaseEvent(self, e):
        if self.pan_origin is not None:
            self.pan_origin = None
            self._update_cursor_shape(e.position())
            return
        self.ruler_scrub = False
        if self.active_audition_pitch is not None:
            self.active_audition_pitch = None
            self.viewport().update()
        if self.tune_drag is not None or self.pitch_stroke or self.erase_span is not None:
            if self.tune_drag is not None:
                if e.button() != Qt.LeftButton:
                    return
                self.update_tune(e)
            else:
                # Qt may coalesce move events during a fast stroke.
                self.extend_stroke(e.position())
            new_curve, _ = self.preview_curves()
            self.cancel_pitch_edit()
            if new_curve != self.score.pitch_curve:
                self.pitchEdited.emit(new_curve)
            return
        if self.marquee is not None:
            self.marquee = None
            self.marquee_base = set()
            self.viewport().update()
            return
        if self.preview:
            origin, mode, _ = self.drag
            moved_notes = [self.preview.get(i, n) for i, n in enumerate(self.score.notes)]
            resolved = resolve_monophonic(moved_notes, priority_indices=self.selection)
            target_items = {self.preview[i] for i in self.selection if i in self.preview}
            if mode == "move" and self.selection:
                lead = min(self.selection)
                dt = self.preview[lead].tick - self.score.notes[lead].tick
                dp = self.preview[lead].pitch - self.score.notes[lead].pitch
                self.commit_move(resolved, self.selection, dt, dp)
            else:
                self.edited.emit(resolved)
            new_sel = {
                idx
                for idx, item in enumerate(self.score.notes)
                if any(item.tick == t.tick and item.pitch == t.pitch for t in target_items)
            }
            if new_sel:
                self.selection = new_sel
                self.selected.emit()
        self.drag = None
        self.preview = {}
        self.viewport().update()

    # ---------- Context Menu & Editing Commands ----------
    def _open_context_menu(self, global_pos, hit_index, local_pos):
        menu = QMenu(self)
        if hit_index is not None:
            menu.addAction(tr("编辑歌词 (双击)"), lambda: self.editLyric.emit(hit_index))
            n = self.score.notes[hit_index]
            menu.addAction(
                tr("取消转音") if n.slur else tr("设为转音（延续前一字）"),
                self.toggle_slur_selection,
            )
            menu.addAction(
                tr("在此处切分音符 (X)"),
                lambda: self._split_at_pos(hit_index, local_pos),
            )
            menu.addSeparator()
            vib_menu = menu.addMenu(tr("添加自然颤音"))
            vib_menu.addAction(tr("轻柔颤音"), lambda: self.add_vibrato(45.0, 5.2))
            vib_menu.addAction(tr("标准颤音"), lambda: self.add_vibrato(70.0, 5.6))
            vib_menu.addAction(tr("浓郁颤音"), lambda: self.add_vibrato(110.0, 6.2))
            menu.addAction(tr("重置选中音高线"), self.reset_pitch_selection)
            menu.addSeparator()
            menu.addAction(tr("批量填词… (Ctrl+L)"), self.batchLyricsRequested.emit)
            menu.addAction(tr("复制 (Ctrl+C)"), self.copy_selection)
            menu.addAction(tr("重复一份 (Ctrl+D)"), self.duplicate_selection)
            menu.addAction(tr("删除音符 (Delete)"), self.remove)
        else:
            menu.addAction(tr("在此添加音符"), lambda: self.insert(local_pos))
            if self.clipboard:
                menu.addAction(tr("粘贴音符 (Ctrl+V)"), self.paste_at_cursor)
            menu.addAction(tr("批量填词… (Ctrl+L)"), self.batchLyricsRequested.emit)
            if self.score.pitch_curve:
                menu.addSeparator()
                menu.addAction(tr("清空整段手绘音高线"), lambda: self.pitchEdited.emit([]))
        menu.exec(global_pos)

    def _split_at_pos(self, index, pos):
        cut = self.quantize(self.tick_float(pos.x()))
        n = self.score.notes[index]
        if not (n.tick < cut < n.end):
            cut = self.tick(pos.x())
        notes, sel = split_note_at(self.score.notes, index, cut)
        if notes != self.score.notes:
            self.edited.emit(notes)
            self.selection = sel
            self.selected.emit()

    def split_selected(self):
        targets = sorted(self.selection)
        if not targets:
            # Try note under playhead
            idx = next(
                (i for i, n in enumerate(self.score.notes) if n.tick < self.cursor_tick < n.end),
                None,
            )
            if idx is not None:
                notes, sel = split_note_at(self.score.notes, idx, self.cursor_tick)
                self.edited.emit(notes)
                self.selection = sel
                self.selected.emit()
            return
        idx = targets[0]
        n = self.score.notes[idx]
        cut = self.cursor_tick if n.tick < self.cursor_tick < n.end else (n.tick + n.length // 2)
        notes, sel = split_note_at(self.score.notes, idx, cut)
        if notes != self.score.notes:
            self.edited.emit(notes)
            self.selection = sel
            self.selected.emit()

    def toggle_slur_selection(self):
        if not self.selection:
            return
        first = min(range(len(self.score.notes)), key=lambda i: self.score.notes[i].tick)
        targets = self.selection - {first}
        if not targets:
            self.hint.emit(tr("片段首音需要歌词，无法设为转音"))
            return
        target = not all(self.score.notes[i].slur for i in targets)
        notes = [
            replace(n, slur=target) if i in targets else n
            for i, n in enumerate(self.score.notes)
        ]
        self.edited.emit(notes)

    def add_vibrato(self, depth_cents=68.0, rate_hz=5.6):
        if not self.score.notes:
            return
        new_curve = apply_vibrato(
            self.score.pitch_curve,
            self.score.notes,
            self.selection,
            self.score.bpm,
            depth_cents=depth_cents,
            rate_hz=rate_hz,
            ai_f0=self.ai_f0,
        )
        if new_curve != self.score.pitch_curve:
            self.pitchEdited.emit(new_curve)
            self.hint.emit(tr("已生成自然颤音曲线（旋律控制合成生效）"))

    def reset_pitch_selection(self):
        if not self.score.pitch_curve:
            return
        if not self.selection:
            self.pitchEdited.emit([])
            self.hint.emit(tr("已重置全部手绘音高曲线"))
            return
        curve = self.score.pitch_curve
        for i in sorted(self.selection):
            if 0 <= i < len(self.score.notes):
                n = self.score.notes[i]
                curve = erase_range(curve, n.tick - PITCH_STEP, n.end + PITCH_STEP)
        if curve != self.score.pitch_curve:
            self.pitchEdited.emit(curve)
            self.hint.emit(tr("已重置选中音符的音高曲线"))

    def copy_selection(self):
        if not self.selection:
            return False
        ordered = [self.score.notes[i] for i in sorted(self.selection) if 0 <= i < len(self.score.notes)]
        if not ordered:
            return False
        origin = ordered[0].tick
        self.clipboard = [replace(n, tick=n.tick - origin) for n in ordered]
        self.hint.emit(tr("已复制 {} 个音符").format(len(self.clipboard)))
        return True

    def cut_selection(self):
        if self.copy_selection():
            self.remove()

    def paste_at_cursor(self):
        if not self.clipboard:
            return
        base_tick = max(0, self.quantize(self.cursor_tick))
        pasted = [replace(n, tick=base_tick + n.tick) for n in self.clipboard]
        combined = list(self.score.notes) + pasted
        priority = set(range(len(self.score.notes), len(combined)))
        resolved = resolve_monophonic(combined, priority_indices=priority)
        self.edited.emit(resolved)
        pasted_keys = {(n.tick, n.pitch) for n in pasted}
        self.selection = {i for i, n in enumerate(self.score.notes) if (n.tick, n.pitch) in pasted_keys}
        self.selected.emit()

    def duplicate_selection(self):
        if not self.selection:
            return
        ordered = [self.score.notes[i] for i in sorted(self.selection) if 0 <= i < len(self.score.notes)]
        if not ordered:
            return
        span = ordered[-1].end - ordered[0].tick
        offset = max(self.snap, self.quantize(span))
        duped = [replace(n, tick=n.tick + offset) for n in ordered]
        combined = list(self.score.notes) + duped
        priority = set(range(len(self.score.notes), len(combined)))
        resolved = resolve_monophonic(combined, priority_indices=priority)
        self.edited.emit(resolved)
        duped_keys = {(n.tick, n.pitch) for n in duped}
        self.selection = {i for i, n in enumerate(self.score.notes) if (n.tick, n.pitch) in duped_keys}
        self.selected.emit()

    def limit_move(self, indices, dt, dp):
        # Keep relative intervals and timing intact at the keyboard/timeline limits.
        notes = [self.score.notes[i] for i in indices]
        return (max(-min(n.tick for n in notes), dt),
                min(127 - max(n.pitch for n in notes), max(1 - min(n.pitch for n in notes), dp)))

    def nudge_time(self, delta_ticks):
        if not self.selection:
            return
        delta_ticks, _ = self.limit_move(self.selection, delta_ticks, 0)
        moved = [
            replace(n, tick=n.tick + delta_ticks) if i in self.selection else n
            for i, n in enumerate(self.score.notes)
        ]
        resolved = resolve_monophonic(moved, priority_indices=self.selection)
        self.commit_move(resolved, self.selection, delta_ticks, 0)

    def remove(self):
        if self._tool in ("pitch", "tune", "erase") and self.selection:
            self.reset_pitch_selection()
            return
        if self.selection:
            curve = self.score.pitch_curve
            for i in sorted(self.selection):
                if 0 <= i < len(self.score.notes):
                    n = self.score.notes[i]
                    curve = erase_range(curve, n.tick, n.end)
            notes = [
                n for i, n in enumerate(self.score.notes) if i not in self.selection
            ]
            self.selection.clear()
            if curve != self.score.pitch_curve:
                self._emit_notes_and_curve(notes, curve)
            else:
                self.edited.emit(notes)
            self.selected.emit()

    def transpose(self, semitones):
        if not self.score.notes:
            return
        indices = self.selection or set(range(len(self.score.notes)))
        _, semitones = self.limit_move(indices, 0, semitones)
        notes = [
            replace(n, pitch=n.pitch + semitones) if i in indices else n
            for i, n in enumerate(self.score.notes)
        ]
        self.commit_move(notes, indices, 0, semitones)
        if len(indices) == 1:
            idx = next(iter(indices))
            if 0 <= idx < len(self.score.notes):
                self.audition.emit(self.score.notes[idx].pitch)

    def keyPressEvent(self, e):
        if self.inline_edit.isVisible():
            super().keyPressEvent(e)
            return
        mods = e.modifiers()
        cmd = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
        key = e.key()
        if key == Qt.Key_Escape and (self.tune_drag is not None or self.pitch_stroke or self.erase_span is not None):
            self.cancel_pitch_edit()
            return
        if cmd:
            if key == Qt.Key_C:
                self.copy_selection()
                return
            if key == Qt.Key_X:
                self.cut_selection()
                return
            if key == Qt.Key_V:
                self.paste_at_cursor()
                return
            if key == Qt.Key_D:
                self.duplicate_selection()
                return
            if key == Qt.Key_L:
                self.batchLyricsRequested.emit()
                return
            if key == Qt.Key_E:
                self.split_selected()
                return
        if not cmd and not (mods & Qt.AltModifier):
            if key == Qt.Key_V:
                self.set_tool("select")
                return
            if key == Qt.Key_B:
                self.set_tool("note")
                return
            if key == Qt.Key_X:
                self.set_tool("split")
                return
            if key in (Qt.Key_P, Qt.Key_1):
                self.set_tool("pitch")
                return
            if key in (Qt.Key_T, Qt.Key_2):
                self.set_tool("tune")
                return
            if key in (Qt.Key_E, Qt.Key_3):
                self.set_tool("erase")
                return
            if key == Qt.Key_4:
                self.add_vibrato()
                return
            if key in (Qt.Key_Delete, Qt.Key_Backspace):
                self.remove()
                return
            if key == Qt.Key_Up:
                self.transpose(12 if mods & Qt.ShiftModifier else 1)
                return
            if key == Qt.Key_Down:
                self.transpose(-12 if mods & Qt.ShiftModifier else -1)
                return
            if key == Qt.Key_Left and self.selection:
                self.nudge_time(-self.snap)
                return
            if key == Qt.Key_Right and self.selection:
                self.nudge_time(self.snap)
                return
            if key in (Qt.Key_Return, Qt.Key_Enter) and len(self.selection) == 1:
                self.editLyric.emit(next(iter(self.selection)))
                return
        super().keyPressEvent(e)

    def time_zoom(self, desired):
        # Allow a long clip to fit and a short clip to be magnified past one screen.
        fit = max(1, self.viewport().width() - self.keywidth) * PPQ / max(self.score.end, 4 * PPQ)
        return max(min(20, fit), min(max(480, fit * 2), desired))

    def zoom_at(self, pos, factor, vertical=False):
        if vertical:
            # Keep partial steps from a precision trackpad, but paint integer rows.
            exact = self._row_zoom or self.row
            if round(exact) != self.row:
                exact = self.row
            self._row_zoom = max(12, min(56, exact * factor))
            if round(self._row_zoom) == self.row:
                return
            y = max(0, pos.y() - self.ruler)
            bar = self.verticalScrollBar()
            anchor = (bar.value() + y) / self.row
            self.row = round(self._row_zoom)
            self.update_ranges()
            bar.setValue(round(anchor * self.row - y))
        else:
            x = max(0, pos.x() - self.keywidth)
            bar = self.horizontalScrollBar()
            anchor = (bar.value() + x) / self.zoom
            self.zoom = self.time_zoom(self.zoom * factor)
            self.update_ranges()
            bar.setValue(round(anchor * self.zoom - x))
        self._on_scroll()

    def _vertical_zoom(self, pos, modifiers):
        return self.height_mode or pos.x() < self.keywidth or bool(modifiers & Qt.AltModifier)

    def gesture_position(self, event):
        viewport = self.viewport()
        # A native event forwarded by the window can still carry window-local
        # coordinates. Cocoa trackpad magnification follows the mouse pointer.
        if QGuiApplication.platformName() == "cocoa" and event.spontaneous():
            pos = viewport.mapFromGlobal(QCursor.pos())
            if viewport.rect().contains(pos):
                return QPointF(pos)
        pos = viewport.mapFromGlobal(event.globalPosition())
        if viewport.rect().contains(pos.toPoint()):
            return pos
        return event.position()

    def viewportEvent(self, event):
        if event.type() == QEvent.NativeGesture:
            gesture = event.gestureType()
            if gesture == Qt.EndNativeGesture:
                self._pinch_vertical = None
            elif gesture in (Qt.BeginNativeGesture, Qt.ZoomNativeGesture):
                mods = event.modifiers() | QGuiApplication.keyboardModifiers()
                pos = self.gesture_position(event)
                vertical = self._vertical_zoom(pos, mods)
                if gesture == Qt.BeginNativeGesture:
                    # Begin can precede the actual pinch and have a stale position.
                    self._pinch_vertical = vertical
                    self._first_zoom = True
                else:
                    if self._pinch_vertical is not None:
                        if self._first_zoom:
                            self._pinch_vertical |= vertical
                            self._first_zoom = False
                        vertical = self._pinch_vertical or bool(mods & Qt.AltModifier)
                    self.zoom_at(pos, 1 + event.value(), vertical)
            else:
                return super().viewportEvent(event)
            event.accept()
            return True
        return super().viewportEvent(event)

    def wheelEvent(self, e):
        mods = e.modifiers()
        px = e.pixelDelta()
        angle = e.angleDelta()
        delta = px if not px.isNull() else angle
        if delta.isNull():
            e.accept()
            return
        if mods & (Qt.ControlModifier | Qt.MetaModifier | Qt.AltModifier):
            steps = (delta.y() or delta.x()) / (60 if not px.isNull() else 120)
            self.zoom_at(e.position(), 1.15 ** max(-6, min(6, steps)),
                         self._vertical_zoom(e.position(), mods))
        elif mods & Qt.ShiftModifier:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - (delta.x() or delta.y()))
        elif not px.isNull() or delta.x():
            for bar, step in ((self.horizontalScrollBar(), delta.x()),
                              (self.verticalScrollBar(), delta.y())):
                if step:
                    bar.setValue(bar.value() - step)
        else:
            return super().wheelEvent(e)
        e.accept()


class Overview(QWidget):
    panned = Signal()

    def __init__(self, roll):
        super().__init__()
        self.roll = roll
        self.setFixedHeight(36)
        self.drag_offset = None
        self.setCursor(Qt.OpenHandCursor)
        self.drag_edge = None
        self.setMouseTracking(True)
        self.setToolTip(tr("拖动左右边缘缩放时间，拖动中间平移。点击框外居中，双击显示全段。"))
        roll.horizontalScrollBar().valueChanged.connect(self.update)
        roll.horizontalScrollBar().rangeChanged.connect(lambda *_: self.update())

    def viewport_ticks(self):
        span = max(self.roll.score.end, PPQ * 4)
        left = self.roll.tick(self.roll.keywidth)
        width = self.roll.tick(self.roll.viewport().width()) - left
        return span, left, min(span, max(1, width))

    def position_tick(self, event):
        span, _, _ = self.viewport_ticks()
        return (event.position().x() - 8) * span / max(1, self.width() - 16)

    def pan(self, tick):
        span, _, width = self.viewport_ticks()
        tick = max(0, min(tick, span - width))
        self.panned.emit()
        self.roll.horizontalScrollBar().setValue(round(tick * self.roll.zoom / PPQ))

    def paintEvent(self, e):
        p = QPainter(self)
        s = self.roll.score
        p.fillRect(self.rect(), QColor("#1e292d"))
        scale = (self.width() - 16) / max(s.end, PPQ * 4)
        if s.notes:
            lo = min(n.pitch for n in s.notes)
            hi = max(n.pitch for n in s.notes)
            for n in s.notes:
                y = self.height() - 8 - (self.height() - 16) * (n.pitch - lo) / max(1, hi - lo)
                p.fillRect(
                    QRectF(8 + n.tick * scale, y, max(2, n.length * scale - 1), 3),
                    QColor("#69b69e"),
                )
        x = round(8 + self.roll.cursor_tick * scale)
        p.setPen(QColor("#ffbd67"))
        p.drawLine(x, 0, x, self.height())

    def bounds(self):
        span, left, width = self.viewport_ticks()
        return min(span, left), min(span, left + width)

    def edge_at(self, event):
        left, right = self.bounds()
        scale = max(1, self.width() - 16) / self.viewport_ticks()[0]
        x = event.position().x() - 8
        a, b = left * scale, right * scale
        # Leave the middle available for panning even for very narrow views.
        if a + min(7, (b - a) / 3) < x < b - min(7, (b - a) / 3):
            return None
        if min(abs(x - a), abs(x - b)) <= 7:
            return "left" if abs(x - a) < abs(x - b) else "right"
        return None

    def set_range(self, left, right, anchor_right=False):
        roll = self.roll
        pixels = max(1, roll.viewport().width() - roll.keywidth)
        roll.zoom = roll.time_zoom(pixels * PPQ / max(1, right - left))
        roll.update_ranges()
        if anchor_right:
            left = right - pixels * PPQ / roll.zoom
        self.panned.emit()
        roll.horizontalScrollBar().setValue(round(left * roll.zoom / PPQ))
        roll._on_scroll()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_offset = self.drag_edge = None
            self.set_range(0, self.viewport_ticks()[0])

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        span, left, width = self.viewport_ticks()
        tick = self.position_tick(e)
        self.drag_edge = self.edge_at(e)
        if self.drag_edge:
            a, b = self.bounds()
            self.fixed_tick, edge = (b, a) if self.drag_edge == "left" else (a, b)
            self.drag_offset = tick - edge
            self.setCursor(Qt.SizeHorCursor)
            return
        if not left <= tick <= min(span, left + width):
            self.pan(tick - width / 2)
            left = self.roll.tick(self.roll.keywidth)
        self.drag_offset = tick - left
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.drag_offset is None or not e.buttons() & Qt.LeftButton:
            self.setCursor(Qt.SizeHorCursor if self.edge_at(e) else Qt.OpenHandCursor)
            return
        tick = self.position_tick(e) - self.drag_offset
        if self.drag_edge == "left":
            self.set_range(max(0, tick), self.fixed_tick, anchor_right=True)
        elif self.drag_edge == "right":
            self.set_range(self.fixed_tick, min(self.viewport_ticks()[0], tick))
        else:
            self.pan(tick)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag_offset = self.drag_edge = None
            self.setCursor(Qt.SizeHorCursor if self.edge_at(e) else Qt.OpenHandCursor)
