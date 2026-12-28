"""Notation surfaces for the four design-review candidates."""

import math
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget
from .theme import COLORS, FONT, LIGHT
from .roll import Roll, Overview, pitch_name
from .score import PPQ

# surface, panel, field, alternate row, subtle rule, strong rule, type, secondary,
# note, note text, selected, selected text, locator, masthead, masthead type.
PALETTES = [
    (
        "#f4efe4",
        "#e9e3d6",
        "#f9f5ee",
        "#f1eadf",
        "#dcd5c8",
        "#aaa391",
        "#29291f",
        "#68685e",
        "#a83d2f",
        "#fff3df",
        "#29291f",
        "#fff7ed",
        "#bc493a",
        "#f4efe4",
        "#2b2a20",
    ),
    COLORS,
    (
        "#f8f5f4",
        "#ede8ee",
        "#fcfafa",
        "#f4f0f4",
        "#ddd9e3",
        "#aaa4b9",
        "#202346",
        "#59566d",
        "#384bb1",
        "#ffffff",
        "#f1acc2",
        "#232d67",
        "#c14068",
        "#253da1",
        "#fff1f5",
    ),
    (
        "#d7dad0",
        "#c5cbbf",
        "#e7e9df",
        "#dadfd3",
        "#bdc6b7",
        "#889986",
        "#243c31",
        "#53695a",
        "#326b50",
        "#fff9e8",
        "#f3f3df",
        "#233c2e",
        "#a3442e",
        "#264735",
        "#f0efdd",
    ),
    (
        "#322837",
        "#423345",
        "#332934",
        "#3b303c",
        "#504050",
        "#79627a",
        "#f8eadd",
        "#cdbbbe",
        "#df9f72",
        "#342335",
        "#ffd7b1",
        "#312336",
        "#f5bc89",
        "#3a2938",
        "#f7dfcf",
    ),
    (
        "#101d2c",
        "#192a3b",
        "#142237",
        "#192a40",
        "#29394d",
        "#465b72",
        "#ecf1ef",
        "#a4b6c7",
        "#98cbce",
        "#132631",
        "#fbdfae",
        "#272d35",
        "#f4a773",
        "#132236",
        "#cfedf0",
    ),
]
KEYS = "bg panel field alt grid rule ink muted note noteink selected selectedink cursor head headink".split()
FONTS = [
    ("DejaVu Sans", "Noto Sans CJK SC"),
    ("Noto Serif CJK SC", "Noto Sans CJK SC"),
    ("Liberation Sans Narrow", "Noto Sans CJK SC"),
    ("Liberation Mono", "Noto Sans CJK SC"),
    ("DejaVu Sans", "Noto Sans CJK SC"),
    ("Bitstream Charter", "Noto Sans CJK SC"),
]


def palette(code):
    return dict(zip(KEYS, PALETTES[code]))


def font(family, size, bold=False):
    f = QFont(FONT if "CJK" in family else family)
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def rect(p, x, y, w, h, c):
    p.fillRect(QRectF(x, y, w, h), QColor(c))


def line(p, x, y, x2, y2, c, width=1):
    p.setPen(QPen(QColor(c), width))
    p.drawLine(QPointF(x, y), QPointF(x2, y2))


def label(
    p, x, y, w, h, t, c, face, px, alignment=Qt.AlignLeft | Qt.AlignVCenter, bold=False
):
    p.setFont(font(face, px, bold))
    p.setPen(QColor(c))
    p.drawText(QRectF(x, y, w, h), alignment, t)


class DesignRoll(Roll):
    def __init__(self, score, choices):
        self.d = choices
        self.colors = palette(choices["palette"])
        self.hover = None
        self.row = [30, 30, 25, 25, 22, 22][choices["density"]]
        self.zoom = [82, 56, 82, 56, 82, 56][choices["density"]]
        self.ruler = 30
        self.keywidth = 60
        super().__init__(score)
        self.zoom = [82, 56, 82, 56, 82, 56][choices["density"]]
        self.style_lyrics()

    def style_lyrics(self):
        self.inline_edit.setStyleSheet(
            f"background:{self.colors['selected']};color:{self.colors['selectedink']};"
            f"border:2px solid {self.colors['cursor']};font-weight:700;padding:1px 4px;"
        )

    def center_pitch(self):
        notes = self.score.notes
        if not notes or self.d["density"] < 4 or self._row_zoom is not None:
            return super().center_pitch()
        low, high = min(n.pitch for n in notes), max(n.pitch for n in notes)
        height = self.viewport().height() - self.ruler
        self.row = min(22, max(16, (height - 8) // (high - low + 1)))
        self.update_ranges()
        self.verticalScrollBar().setValue(
            round((127.5 - (low + high) / 2) * self.row - height / 2)
        )

    def mouseMoveEvent(self, e):
        self.hover = e.position()
        super().mouseMoveEvent(e)
        self.viewport().update()

    def viewportEvent(self, e):
        from PySide6.QtCore import QEvent

        if e.type() == QEvent.Leave:
            self.hover = None
            self.viewport().update()
        return super().viewportEvent(e)

    def paintEvent(self, e):
        c = self.colors
        light = c["bg"] == LIGHT[0]
        p = QPainter(self.viewport())
        w, h = self.viewport().width(), self.viewport().height()
        rect(p, 0, 0, w, h, c["field"])
        hover_pitch = (
            self.pitch(self.hover.y())
            if self.hover and self.hover.y() >= self.ruler
            else None
        )
        sounding_pitch = self.active_audition_pitch
        if sounding_pitch is None:
            for n in self.score.notes:
                if n.tick <= self.cursor_tick < n.end:
                    sounding_pitch = n.pitch
                    break

        for pitch in range(self.pitch(h), self.pitch(self.ruler) + 1):
            y = self.y(pitch)
            dark = pitch % 12 in (1, 3, 6, 8, 10)
            row_bg = c["alt"] if dark else c["field"]
            rect(p, self.keywidth, y, w - self.keywidth, self.row, row_bg)
            line(p, self.keywidth, y + self.row, w, y + self.row, c["grid"], 0.6)
            # Crisp piano key geometry
            is_hi = pitch in (hover_pitch, sounding_pitch)
            key_bg = (
                c["cursor"]
                if pitch == sounding_pitch
                else "#bac3ce"
                if not dark and not is_hi
                else "#e1e6ea"
                if not dark
                else "#252b34"
                if not is_hi
                else "#343b45"
            )
            if light and pitch != sounding_pitch:
                key_bg = "#ecebfa" if is_hi else "#ffffff"
            if self.d["palette"] in (0, 2, 3):
                key_bg = c["cursor"] if pitch == sounding_pitch else (c["muted"] if dark else c["panel"])
            rect(p, 0, y, self.keywidth - 1, self.row, key_bg if not dark else (c["panel"] if self.d["palette"] in (0, 2, 3) else "#f4f3fb" if light else "#d2dae3"))
            line(p, 0, y + self.row, self.keywidth, y + self.row, c["rule"], 0.8)
            if dark:
                ebony = c["cursor"] if pitch == sounding_pitch else (c["muted"] if self.d["palette"] in (0, 2, 3) else "#403f59" if light else "#20252d")
                rect(p, 0, y + 1, self.keywidth * 0.60, self.row - 2, ebony)
            if pitch % 12 in (0, 5):
                is_c = pitch % 12 == 0
                if is_c:
                    line(p, self.keywidth, y + self.row, w, y + self.row, c["rule"], 1.1)
                key_ink = "#1d2631" if self.d["palette"] == 1 else c["ink"]
                label(
                    p,
                    2,
                    y,
                    self.keywidth - 7,
                    self.row,
                    pitch_name(pitch),
                    key_ink,
                    "Liberation Mono",
                    10 if is_c else 9,
                    Qt.AlignRight | Qt.AlignVCenter,
                    is_c,
                )
        line(p, self.keywidth - 1, 0, self.keywidth - 1, h, c["rule"], 1.2)
        rect(p, 0, 0, w, self.ruler, c["panel"])
        line(p, 0, self.ruler - 1, w, self.ruler - 1, c["rule"], 1)
        mode_badge = {
            "select": f"↕ {self.row}px",
            "note": "NOTE",
            "split": "SPLIT",
            "pitch": "F0",
            "tune": "±¢",
            "erase": "ERASE",
        }.get(self.tool, "KEY")
        label(
            p,
            2,
            0,
            self.keywidth - 6,
            self.ruler,
            mode_badge,
            c["cursor"] if self.tool in ("pitch", "tune", "erase", "split") else c["muted"],
            "Liberation Mono",
            10,
            Qt.AlignCenter,
            bold=self.tool != "select",
        )
        grid_step = max(self.snap, PPQ // 8)
        if self.zoom < 20:
            bars = 1
            while bars * self.score.meter * self.zoom < 36:
                bars *= 2
            grid_step = bars * self.score.meter * PPQ
        for tick in range(
            self.tick(self.keywidth) // grid_step * grid_step,
            self.tick(w) + grid_step,
            grid_step,
        ):
            x = round(self.x(tick))
            if x < self.keywidth:
                continue
            bar = tick % (PPQ * self.score.meter) == 0
            beat = tick % PPQ == 0
            if bar or beat:
                line(
                    p,
                    x,
                    0 if bar else self.ruler - 7,
                    x,
                    h,
                    c["rule"] if bar else c["grid"],
                    1.1 if bar else 0.8,
                )
            elif self.zoom >= 52:
                line(p, x, self.ruler, x, h, c["grid"], 0.45)
                line(p, x, self.ruler - 3, x, self.ruler, c["rule"])
            if bar:
                label(
                    p,
                    x + 5,
                    2,
                    46,
                    self.ruler - 4,
                    f"{tick // (PPQ * self.score.meter) + 1:02}",
                    c["ink"],
                    "Liberation Mono",
                    12,
                    bold=True,
                )
            elif beat:
                label(
                    p,
                    x + 4,
                    3,
                    24,
                    self.ruler - 5,
                    str(tick // PPQ % self.score.meter + 1),
                    c["muted"],
                    "Liberation Mono",
                    9,
                )
        p.save()
        p.setClipRect(
            self.keywidth, self.ruler, max(0, w - self.keywidth), max(0, h - self.ruler)
        )
        lang = self.d["language"]
        pitch_mode = self.tool in ("pitch", "tune", "erase")
        p.setRenderHint(QPainter.Antialiasing, True)

        p.setRenderHint(QPainter.Antialiasing)
        # Draw notes & slur arcs
        prev_rect = None
        for idx, orig_n in enumerate(self.score.notes):
            n = self.preview.get(idx, orig_n)
            r = self.rect(n)
            visible = r.intersects(
                QRectF(self.keywidth, self.ruler, w - self.keywidth, h - self.ruler)
            )
            if n.slur and prev_rect is not None and (visible or prev_rect.right() >= self.keywidth):
                arc = QPainterPath()
                p0 = QPointF(prev_rect.right() - 2, prev_rect.bottom() - 2)
                p1 = QPointF(r.left() + 2, r.bottom() - 2)
                mid_x = 0.5 * (p0.x() + p1.x())
                mid_y = max(p0.y(), p1.y()) + 6
                arc.moveTo(p0)
                arc.quadTo(QPointF(mid_x, mid_y), p1)
                p.setPen(QPen(QColor(c["cursor"]), 1.4))
                p.setBrush(Qt.NoBrush)
                p.drawPath(arc)
            prev_rect = r
            if not visible:
                continue
            on = idx in self.selection
            fill = QColor(c["selected"] if on else c["note"])
            ink = c["selectedink"] if on else c["noteink"]
            if pitch_mode:
                fill.setAlpha(95 if on else 58)
                ink = c["ink"]
            if lang == 5 and not pitch_mode:
                corner = min(6, r.width() / 3)
                p.setBrush(fill)
                p.setPen(Qt.NoPen)
                p.drawPolygon(
                    QPolygonF(
                        [
                            r.topLeft(),
                            r.topRight() - QPointF(corner, 0),
                            r.topRight() + QPointF(0, corner),
                            r.bottomRight(),
                            r.bottomLeft(),
                        ]
                    )
                )
                line(
                    p,
                    r.right() - corner,
                    r.top(),
                    r.right() - corner,
                    r.top() + corner,
                    ink,
                )
            elif lang == 1 and not pitch_mode:
                p.fillRect(r, fill)
                rect(p, r.left() + 2, r.top() + 3, 2, r.height() - 6, ink)
            elif lang == 3 and not pitch_mode:
                p.fillRect(r.adjusted(0, 1, 0, -1), fill)
                line(p, r.right() - 4, r.top() + 3, r.right() - 4, r.bottom() - 3, ink)
            else:
                p.setPen(QPen(QColor(c["cursor"] if on else c["rule"]), 1.3 if on else 0.9))
                p.setBrush(fill)
                p.drawRoundedRect(r, 4, 4)
            if on and not pitch_mode:
                p.setPen(QPen(QColor(c["cursor"]), 1.8))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-0.5, -0.5, 0.5, 0.5), 3, 3)
            p.save()
            p.setClipRect(r, Qt.IntersectClip)
            if r.width() >= 14:
                display_lyric = "—" if n.slur else n.lyric
                label(
                    p,
                    r.x() + 5,
                    r.y(),
                    r.width() - 6,
                    r.height(),
                    display_lyric,
                    ink,
                    "Noto Sans CJK SC",
                    min(12, self.row - 3),
                    bold=on,
                )
            if r.width() >= 68 and not pitch_mode:
                sub = n.phone.split("_", 1)[-1] if n.phone else pitch_name(n.pitch)
                label(
                    p,
                    r.x() + 8,
                    r.y(),
                    r.width() - 13,
                    r.height(),
                    sub,
                    ink,
                    "Liberation Mono",
                    9,
                    Qt.AlignRight | Qt.AlignVCenter,
                )
            p.restore()

        # Render AI Pitch + User Pitch curves right over the notes!
        if light:
            self.paint_pitch_curves(p, w, h, "#545177", "#663adc", "#ffffff")
        else:
            self.paint_pitch_curves(p, w, h)
        p.restore()

        if (
            self.hover
            and self.hover.x() >= self.keywidth
            and self.hover.y() >= self.ruler
        ):
            a, b = self.hover.x(), self.hover.y()
            v = self.d["feedback"]
            if v in (0, 5):
                line(p, self.keywidth, b, w, b, c["muted"], 0.6)
            if v == 0:
                line(p, a, self.ruler, a, h, c["muted"], 0.6)
            if v == 1:
                rect(
                    p,
                    self.keywidth - 6,
                    self.y(self.pitch(b)),
                    5,
                    self.row,
                    c["cursor"],
                )
            if v == 3:
                rect(
                    p,
                    self.x(self.quantize(self.tick(a))),
                    self.ruler - 5,
                    7,
                    4,
                    c["cursor"],
                )
            if v == 4:
                label(
                    p,
                    2,
                    self.y(self.pitch(b)),
                    self.keywidth - 6,
                    self.row,
                    pitch_name(self.pitch(b)),
                    c["cursor"],
                    "Liberation Mono",
                    10,
                    Qt.AlignRight | Qt.AlignVCenter,
                )
            if v == 2 and (i := self.hit(self.hover)) is not None:
                p.setBrush(Qt.NoBrush)
                p.setPen(QColor(c["cursor"]))
                p.drawRect(self.rect(self.score.notes[i]))

        if self.issue_indices or self.match_indices:
            p.save()
            p.setClipRect(self.keywidth, self.ruler, w - self.keywidth, h - self.ruler)
            for indices, color in ((self.match_indices, "#ffcc72"), (self.issue_indices, "#ff8078")):
                for i in indices:
                    if i < len(self.score.notes):
                        r = self.rect(self.score.notes[i])
                        p.fillRect(QRectF(r.left(), r.bottom(), max(4, r.width()), 2), QColor(color))
            p.restore()
        self.paint_overlays(p, w, h, "#8073ea" if light else c["cursor"])
        x = self.x(self.cursor_tick)
        if x >= self.keywidth:
            line(p, x, 0, x, h, c["cursor"], 1.6)
            p.setBrush(QColor(c["cursor"]))
            p.setPen(Qt.NoPen)
            p.drawPolygon(
                QPolygonF(
                    [
                        QPointF(x - 5, 0),
                        QPointF(x + 5, 0),
                        QPointF(x + 5, 8),
                        QPointF(x, 14),
                        QPointF(x - 5, 8),
                    ]
                )
            )
        p.end()


class Timeline(Overview):
    def __init__(self, roll):
        super().__init__(roll)
        self.setMinimumWidth(100)

    def paintEvent(self, e):
        p = QPainter(self)
        c = self.roll.colors
        s = self.roll.score
        w, h = self.width(), self.height()
        rect(p, 0, 0, w, h, c["alt"])
        span = max(s.end, PPQ * 4)
        scale = (w - 16) / span
        left, right = self.bounds()
        note_color = "#7b71cf" if c["bg"] == LIGHT[0] else c["note"]
        visible = QColor(note_color)
        visible.setAlpha(40)
        p.fillRect(QRectF(8 + left * scale, 0, (right - left) * scale, h), visible)
        for edge in (left, right):
            line(p, 8 + edge * scale, 0, 8 + edge * scale, h, c["rule"])
        line(p, 8 + left * scale, h - 2, 8 + right * scale, h - 2, c["rule"], 2)
        for t in range(0, span, PPQ * s.meter):
            x = 8 + t * scale
            line(p, x, 0, x, h, c["grid"])
        if s.notes:
            lo = min(n.pitch for n in s.notes)
            hi = max(n.pitch for n in s.notes)
            for n in s.notes:
                y = h - 9 - (h - 18) * (n.pitch - lo) / max(1, hi - lo)
                rect(
                    p, 8 + n.tick * scale, y, max(2, n.length * scale - 1), 3, note_color
                )
            for indices, color in ((self.roll.match_indices, "#ffcc72"), (self.roll.issue_indices, "#ff8078")):
                for i in indices:
                    if i < len(s.notes):
                        rect(p, 8 + s.notes[i].tick * scale, 0, 3, 7, color)
        for edge in (left, right):
            x = 8 + edge * scale
            rect(p, x - 3, h / 2 - 9, 6, 18, c["field"])
            rect(p, x - 1, h / 2 - 7, 2, 14, note_color)
        x = 8 + self.roll.cursor_tick * scale
        line(p, x, 0, x, h, c["cursor"], 2)


class Motif(QWidget):
    """Header mark or transport reels. Reel angle follows the timeline."""

    def __init__(self, ui, large=False):
        super().__init__()
        self.ui = ui
        self.large = large
        self.setFixedSize(158 if large else 53, 74 if large else 40)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        ui = self.ui
        c = ui.c
        col = c["headink"] if not self.large else c["ink"]
        lang = ui.d["language"]
        if lang == 2:
            scale = 1 if self.large else 0.35
            p.scale(scale, scale)
            if self.large:
                rect(p, 0, 0, 158, 74, c["alt"])
                for x in range(5, 153, 13):
                    rect(p, x, 3, 5, 2, c["rule"])
                    rect(p, x, 68, 5, 2, c["rule"])
            tick = getattr(getattr(ui, "roll", None), "cursor_tick", 0)
            for x in (40, 117):
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(col), 2))
                p.drawEllipse(QPointF(x, 36), 22, 22)
                p.drawEllipse(QPointF(x, 36), 7, 7)
                for k in range(3):
                    a = 2 * math.pi * (k / 3 + tick / (PPQ * 8))
                    p.setBrush(QColor(col))
                    p.drawEllipse(
                        QPointF(x + 13 * math.cos(a), 36 + 13 * math.sin(a)), 4, 4
                    )
            line(p, 40, 58, 117, 58, col)
        elif lang == 5:
            for j in range(5):
                line(p, 1, 11 + 4 * j, 50, 11 + 4 * j, col, 0.65)
            p.setBrush(QColor(col))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(11, 19, 10, 7))
            p.drawEllipse(QRectF(32, 13, 10, 7))
            line(p, 20, 22, 20, 5, col, 2)
            line(p, 41, 16, 41, 2, col, 2)
            line(p, 20, 5, 41, 2, col, 2)
        elif lang == 1:
            for i in range(4):
                x = 7 + i * 11
                line(p, x, 2, x, 36, col)
                rect(p, x - 4, 8 + (i * 7) % 17, 8, 5, col)
        else:
            for i in range(13):
                x = 3 + 4 * i
                line(p, x, 15, x, 27 - (0 if i % 3 == 0 else 5), col)
            line(p, 1, 30, 52, 30, col)
