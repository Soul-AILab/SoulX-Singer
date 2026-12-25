"""Interactive visual studies. Each mounts the same editor actions and worker."""

import json
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QFrame,
    QHBoxLayout,
    QVBoxLayout,
    QToolButton,
    QMenu,
    QComboBox,
    QTabWidget,
    QScrollArea,
    QSizePolicy,
)

from .presets import voices
from .window import Window, button
from .design_paint import DesignRoll, Timeline, Motif, FONTS, palette, rect, line
from .i18n import tr

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"A": tr("夜场谱架"), "B": tr("钴蓝调音台"), "C": tr("硫黄标尺"), "D": tr("灰绿磁带机")}


def scroll_panel(content, width):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setFixedWidth(width)
    area.setWidget(content)
    return area


def box(horizontal=False, name="", space=8, margin=0):
    w = QFrame()
    w.setObjectName(name)
    lay = QHBoxLayout(w) if horizontal else QVBoxLayout(w)
    lay.setContentsMargins(margin, margin, margin, margin)
    lay.setSpacing(space)
    return w, lay


def txt(value, name):
    w = QLabel(value)
    w.setObjectName(name)
    return w


class Separator(QWidget):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        self.setFixedHeight(9)

    def paintEvent(self, e):
        p = QPainter(self)
        w = self.width()
        c = self.ui.c
        if self.ui.d["material"] == 4:
            rect(p, 0, 0, w, 9, c["panel"])
            for x in range(5, w, 16):
                rect(p, x, 2, 6, 4, c["rule"])
        else:
            for y in (2, 4, 6):
                line(p, 0, y, w - 6 - y, y, c["grid"])


class DesignWindow(Window):
    def __init__(self, letter):
        self.letter = letter.upper()
        draw = json.loads((ROOT / "design/draw.json").read_text())
        index = draw["selected"]["ABCD".index(self.letter)]
        self.d = draw["candidates"][index - 1]["choices"]
        if hasattr(self,"arrangement_layout"):
            self.d.update(palette=1,language=0,type=0)
        self.c = palette(self.d["palette"])
        super().__init__()
        self.setWindowTitle(f"Loxi Singer Studio · {NAMES[self.letter]}")
        self.setStyleSheet(self.styles())
        self.resize(1460, 900)

    def popup_palette(self, base):
        palette = QPalette(base)
        c = self.c
        for role, color in {
            QPalette.Window: c["bg"],
            QPalette.WindowText: c["ink"],
            QPalette.Base: c["field"],
            QPalette.AlternateBase: c["alt"],
            QPalette.Text: c["ink"],
            QPalette.Button: c["field"],
            QPalette.ButtonText: c["ink"],
            QPalette.Highlight: c["note"],
            QPalette.HighlightedText: c["noteink"],
        }.items():
            palette.setColor(QPalette.All, role, QColor(color))
        palette.setColor(QPalette.Disabled, QPalette.Text, QColor(c["muted"]))
        palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(c["muted"]))
        return palette

    def styles(self):
        c = self.c
        title, body = FONTS[self.d["type"]]
        border = c["rule"]
        radius = 0 if self.d["language"] in (1, 3, 5) else 3
        return f"""
        QMainWindow,QDialog,QWidget {{background:{c["bg"]};color:{c["ink"]};font-family:'{body}';font-size:13px;}}
        QFrame {{background:transparent;}}
        QLabel,QCheckBox {{background:transparent;}}
        QFrame#mast {{background:{c["head"]};border-bottom:2px solid {c["rule"]};}}
        QFrame#mast QLabel {{color:{c["headink"]};}}
        QLabel#wordmark {{font-family:'{title}';font-size:{34 if self.d["language"] == 1 else 27}px;font-weight:700;}}
        QLabel#project {{font-family:'{title}','{body}'; font-size:22px;font-weight:600;padding:0 12px;border:0;}}
        QLabel#section {{font-family:'{title}','{body}';font-size:18px;font-weight:650;}}
        QLabel#fieldlabel,QLabel#noteinfo,QLabel#summary {{font-family:'{body}';color:{c["muted"]};font-size:12px;}}
        QLabel#summary {{background:transparent;padding:0;}}
        QLabel#pitch {{color:{c["ink"]};font-family:'{title}';font-size:{52 if self.d["layout"] != 0 else 36}px;font-weight:650;}}
        QLabel#clock {{background:{c["field"]};color:{c["ink"]};font:700 25px 'Liberation Mono';border:1px solid {border};padding:3px 8px;}}
        QLabel#time {{font:13px 'Liberation Mono';color:{c["muted"]};}}
        QFrame#panel,QFrame#strip {{background:{c["panel"]};}}
        QFrame#panel {{border:1px solid {c["grid"]};}}
        QFrame#strip {{border-top:1px solid {border};border-bottom:1px solid {border};}}
        QFrame#field {{background:{c["field"]};}}
        QFrame#editbar {{background:{c["alt"]};border-top:1px solid {c["rule"]};}}
        QPushButton,QToolButton,QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit {{
            background:{c["field"]};border:1px solid {border};border-radius:{radius}px;color:{c["ink"]};min-height:20px;padding:4px 8px;}}
        QPushButton:hover,QToolButton:hover,QLineEdit:focus {{background:{c["alt"]};border-color:{c["note"]};}}
        QPushButton#accent {{background:{c["note"]};color:{c["noteink"]};border:1px solid {c["note"]};font-weight:700;padding:6px 13px;}}
        QPushButton:disabled,QLineEdit:disabled {{color:{c["muted"]}; background:{c["alt"]};}}
        QComboBox {{combobox-popup: 0;}}
        QComboBox QAbstractItemView {{
            background-color:{c["field"]}; alternate-background-color:{c["alt"]};color:{c["ink"]};
            selection-background-color:{c["note"]};selection-color:{c["noteink"]};
            border:1px solid {border};outline:0;
        }}
        QComboBox QAbstractItemView::item {{background-color:{c["field"]};color:{c["ink"]};padding:3px 6px;}}
        QComboBox QAbstractItemView::item:selected,QComboBox QAbstractItemView::item:hover {{
            background-color:{c["note"]};color:{c["noteink"]};
        }}
        QToolButton::menu-indicator {{width:0;}}
        QCheckBox::indicator {{width:12px;height:12px;border:1px solid {border};background:{c["field"]};}}
        QCheckBox::indicator:checked {{background:{c["note"]};border:2px solid {c["ink"]};}}
        QMenuBar,QMenu,QStatusBar {{background:{c["bg"]};color:{c["ink"]};}}
        QMenu::item:selected,QMenuBar::item:selected {{background:{c["note"]};color:{c["noteink"]};}}
        QTabWidget::pane {{border:1px solid {border};}}
        QTabBar::tab {{padding:6px 9px;background:{c["panel"]};color:{c["muted"]};}}
        QTabBar::tab:selected {{background:{c["note"]};color:{c["noteink"]};}}
        QScrollBar {{background:{c["panel"]};width:11px;height:11px;}}
        QScrollBar::handle {{background:{c["rule"]};min-height:15px;min-width:15px;}}
        QToolTip {{background:{c["panel"]};color:{c["ink"]};}}
        """

    def layout_ui(self):
        # Keep controls and their connections. Only the containers and painted surfaces change.
        super().layout_ui()
        old = self.takeCentralWidget()
        root, outer = box(space=0)
        self.setCentralWidget(root)
        for name in (
            "title",
            "render_btn",
            "play_btn",
            "loop",
            "clock",
            "clock_time",
            "bpm",
            "meter",
            "live",
            "voice_name",
            "preview_btn",
            "wave",
            "ann_btn",
            "back_name",
            "mix",
            "draw",
            "singing_language",
            "snap",
            "count",
            "pitch_label",
            "noteinfo",
            "lyric",
            "slur",
            "phone",
            "apply_btn",
            "listen",
            "cancel_btn",
        ):
            getattr(self, name).setParent(root)
        old.deleteLater()
        self.roll = DesignRoll(self.score, self.d)
        self.connect_roll(self.roll)
        self.overview = Timeline(self.roll)
        self.overview.panned.connect(self.browse_score)
        self.clock_time.setObjectName("time")
        self.noteinfo.setObjectName("noteinfo")
        self.apply_btn.setText(tr("应用"))
        layout = self.d["layout"]
        header, h = box(True, "mast", 14, 13)
        if hasattr(self, "arrangement_layout"):
            self.mark = QLabel()
            self.mark.setPixmap(QPixmap(str(ROOT/"studio/assets/loxi.png")).scaled(
                38,38,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        else:
            self.mark = Motif(self)
        h.addWidget(self.mark)
        if layout == 4:
            h.addWidget(self.title)
            h.addStretch()
            h.addWidget(txt("Loxi Singer Studio", "wordmark"))
            h.addSpacing(24)
        elif layout == 0:
            h.addWidget(txt("Loxi", "wordmark"))
            h.addWidget(txt("SINGER STUDIO", "fieldlabel"))
            h.addStretch()
            h.addWidget(self.title)
            h.addSpacing(24)
        elif layout == 1:
            h.addWidget(txt("LOXI / SINGER STUDIO", "wordmark"))
            h.addStretch()
            h.addWidget(self.title)
            h.addSpacing(16)
        else:
            h.addWidget(txt("Loxi Singer Studio", "wordmark"))
            h.addSpacing(26)
            h.addWidget(self.title)
            h.addStretch()
        self.library_btn = button(tr("模型库"), self.library)
        h.addWidget(self.library_btn)
        h.addWidget(self.render_btn)
        outer.addWidget(header)
        self.deck = None
        transport = self.transport(vertical=layout == 1)
        inspector = self.properties(horizontal=layout == 0)
        source = self.sources(horizontal=layout == 4)
        tools = self.audio_tools()
        if not hasattr(self, "arrangement_layout"):
            player = self.output_controls()
        editor = self.editor()
        overview = self.navigator()
        if hasattr(self, "arrangement_layout"):
            self.listen.hide()
            self.mix.hide()
            self.arrangement_layout(outer, transport, inspector, source, tools, editor, overview)
        elif layout == 3:
            # Rehearsal stand: inspector stays at the left hand, navigator above notation.
            body, b = box(True, space=0)
            outer.addWidget(body, 1)
            side, side_l = box(name="panel", space=12, margin=16)
            side.setMinimumWidth(250)
            side_l.addWidget(inspector)
            side_l.addWidget(Separator(self))
            side_l.addWidget(source)
            side_l.addWidget(tools)
            side_l.addStretch()
            b.addWidget(scroll_panel(side, 272))
            right, stack = box(space=0)
            stack.addWidget(overview)
            stack.addWidget(editor, 1)
            stack.addWidget(player)
            b.addWidget(right, 1)
            outer.addWidget(transport)
        elif layout == 4:
            # Mixer: source and arrangement are adjacent channel strips across the top.
            lanes, bar = box(True, "strip", 16, 12)
            bar.addWidget(source, 1)
            bar.addWidget(overview, 2)
            outer.addWidget(lanes)
            outer.addWidget(transport)
            body, b = box(True, space=0)
            outer.addWidget(body, 1)
            side, l = box(name="panel", space=9, margin=12)
            side.setMinimumWidth(211)
            l.addWidget(inspector)
            l.addWidget(Separator(self))
            l.addWidget(tools)
            l.addStretch()
            b.addWidget(scroll_panel(side, 234))
            b.addWidget(editor, 1)
            outer.addWidget(player)
        elif layout == 0:
            outer.addWidget(transport)
            body, b = box(True, space=0)
            outer.addWidget(body, 1)
            side, l = box(name="panel", space=14, margin=16)
            side.setFixedWidth(259)
            l.addWidget(source)
            l.addWidget(Separator(self))
            l.addWidget(tools)
            l.addWidget(button(tr("导入 MIDI…"), self.midi_in))
            l.addStretch()
            b.addWidget(side)
            right, r = box(space=0)
            r.addWidget(overview)
            r.addWidget(editor, 1)
            r.addWidget(Separator(self))
            r.addWidget(inspector)
            r.addWidget(player)
            b.addWidget(right, 1)
        elif layout == 1:
            body, b = box(True, space=0)
            outer.addWidget(body, 1)
            transport.setFixedWidth(185)
            b.addWidget(transport)
            middle, m = box(space=0)
            m.addWidget(editor, 1)
            m.addWidget(overview)
            m.addWidget(player)
            b.addWidget(middle, 1)
            side, l = box(name="panel", space=12, margin=13)
            side.setMinimumWidth(222)
            l.addWidget(source)
            l.addWidget(Separator(self))
            l.addWidget(inspector)
            l.addWidget(tools)
            l.addStretch()
            b.addWidget(scroll_panel(side, 246))
        else:
            raise ValueError(tr("未入选的布局"))
        self.setStyleSheet(self.styles())

    def transport(self, vertical):
        w, l = box(not vertical, "strip", 9, 14)
        if vertical:
            l.addWidget(txt(tr("走带控制"), "section"))
            self.deck = Motif(self, True)
            l.addWidget(self.deck)
        l.addWidget(self.clock)
        l.addWidget(self.clock_time)
        if not vertical:
            l.addSpacing(18)
        l.addWidget(button(tr("归零"), lambda: self.seek(0)))
        l.addWidget(self.play_btn)
        l.addWidget(self.loop)
        if vertical:
            l.addWidget(Separator(self))
        else:
            l.addStretch()
        l.addWidget(self.bpm)
        l.addWidget(self.meter)
        if vertical:
            l.addStretch()
        l.addWidget(self.live)
        return w

    def properties(self, horizontal):
        w, l = box(
            horizontal, "field" if horizontal else "", 9, 12 if horizontal else 0
        )
        if horizontal:
            intro, col = box(space=0)
            col.addWidget(txt(tr("音符属性"), "fieldlabel"))
            col.addWidget(self.pitch_label)
            l.addWidget(intro)
            l.addWidget(self.noteinfo)
            l.addSpacing(12)
        else:
            l.addWidget(txt(tr("音符属性"), "section"))
            l.addWidget(self.pitch_label)
            l.addWidget(self.noteinfo)
        for title, control in [(tr("歌词"), self.lyric), (tr("发音"), self.phone)]:
            wrap, f = box(space=3)
            if control is self.phone:
                title_row, row = box(True, space=4)
                row.addWidget(txt(tr("发音（可选）"), "fieldlabel"))
                help_button = button(tr("填写示例"), self.phone_help)
                help_button.setFlat(True)
                row.addWidget(help_button)
                row.addStretch()
                f.addWidget(title_row)
            else:
                title_row, row = box(True, space=6)
                row.addWidget(txt(tr("歌词"), "fieldlabel"))
                row.addStretch()
                row.addWidget(self.slur)
                f.addWidget(title_row)
            f.addWidget(control)
            l.addWidget(wrap)
        buttons, b = box(True, space=4)
        for title, n in [(tr("− 半音"), -1), (tr("+ 半音"), 1)]:
            b.addWidget(button(title, lambda _, delta=n: self.roll.transpose(delta)))
        b.addWidget(self.apply_btn)
        l.addWidget(buttons)
        if horizontal:
            l.addStretch()
        return w

    def sources(self, horizontal):
        w, l = box(space=6)
        if horizontal:
            head, r = box(True, space=9)
            r.addWidget(txt(tr("参考音色"), "section"))
            r.addWidget(self.preview_btn)
            r.addWidget(self.voice_name)
            r.addStretch()
            l.addWidget(head)
            l.addWidget(self.wave)
            bottom, r = box(True, space=5)
            for widget in (
                button(tr("更换人声"), self.reference),
                self.ann_btn,
                button(tr("载入伴奏"), self.backing),
                self.back_name,
            ):
                r.addWidget(widget)
            l.addWidget(bottom)
            return w
        title, t = box(True, space=6)
        t.addWidget(txt(tr("参考音色"), "section"))
        t.addStretch()
        t.addWidget(self.preview_btn)
        l.addWidget(title)
        if self.letter == "C":
            self.presets = QComboBox()
            self.presets.addItem(tr("普通话 01 · A"), "")
            for label, wav in voices():
                self.presets.addItem(label, str(wav))
            self.presets.activated.connect(self.select_preset)
            l.addWidget(self.presets)
        l.addWidget(self.voice_name)
        l.addWidget(self.wave)
        row, r = box(True, space=4)
        r.addWidget(button(tr("更换人声"), self.reference))
        r.addWidget(self.ann_btn)
        l.addWidget(row)
        if not horizontal:
            l.addSpacing(7)
        back, b = box(True, space=5)
        b.addWidget(txt(tr("伴奏"), "fieldlabel"))
        b.addWidget(self.back_name, 1)
        b.addWidget(button(tr("载入"), self.backing))
        l.addWidget(back)
        return w

    def select_preset(self, index):
        wav = self.presets.itemData(index)
        if wav is not None:
            self.change(
                reference=wav,
                annotation=str(Path(wav).with_suffix(".json")) if wav else "",
            )

    def update_ui(self):
        super().update_ui()
        if hasattr(self, "presets"):
            combo = self.presets
            custom = combo.findData(None)
            if custom >= 0:
                combo.removeItem(custom)
            index = combo.findData(self.score.reference)
            if index < 0:
                combo.addItem(tr("自定义参考人声"), None)
                index = combo.count() - 1
            combo.setCurrentIndex(index)

    def audio_tools(self):
        mode = self.d["component"]
        w, l = box(space=5)
        actions = [
            (tr("人声转乐谱"), self.transcription),
            (tr("分离人声与伴奏"), self.separate),
            (tr("翻唱换声"), self.convert),
        ]
        if mode == 2:
            menu = QMenu(self)
            for title, cb in actions:
                menu.addAction(title, cb)
            b = QToolButton()
            b.setText(tr("音频工具    ▾"))
            b.setMenu(menu)
            b.setPopupMode(QToolButton.InstantPopup)
            l.addWidget(b)
        elif mode == 4:
            tabs = QTabWidget()
            for title, (action, cb) in zip((tr("转录"), tr("分离"), tr("翻唱")), actions):
                page, body = box(margin=6)
                body.addWidget(button(action, cb))
                tabs.addTab(page, title)
            l.addWidget(tabs)
        elif mode == 5:
            b = QToolButton()
            b.setText(tr("▸   音频工具"))
            b.setCheckable(True)
            body, items = box(space=4)
            for title, cb in actions:
                items.addWidget(button(title, cb))
            b.toggled.connect(body.setVisible)
            b.toggled.connect(
                lambda on: b.setText(("▾" if on else "▸") + tr("   音频工具"))
            )
            l.addWidget(b)
            l.addWidget(body)
            body.hide()
        else:
            l.addWidget(txt(tr("音频工具"), "fieldlabel"))
            for title, cb in actions:
                l.addWidget(button(title, cb))
        return w

    def editor(self):
        w, l = box(space=0)
        toolbar, t = box(True, "editbar", 9, 9)
        t.addWidget(txt(tr("钢琴卷帘"), "section"))
        t.addSpacing(7)
        t.addWidget(self.draw)
        draw_hint = txt(tr("双击空拍添加音符"), "fieldlabel")
        self.draw.toggled.connect(draw_hint.setHidden)
        t.addWidget(draw_hint)
        t.addStretch()
        t.addWidget(txt(tr("演唱语言"), "fieldlabel"))
        t.addWidget(self.singing_language)
        t.addWidget(txt(tr("吸附"), "fieldlabel"))
        t.addWidget(self.snap)
        t.addWidget(button("−", lambda: self.zoom(0.8)))
        t.addWidget(button("+", lambda: self.zoom(1.25)))
        l.addWidget(toolbar)
        l.addWidget(self.roll, 1)
        return w

    def navigator(self):
        w, l = box(name="panel", space=6, margin=10)
        self.overview.setFixedHeight(64 if self.d["layout"] == 4 else 46)
        self.count.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        l.addWidget(self.count)
        l.addWidget(self.overview)
        return w

    def output_controls(self):
        w, l = box(True, "strip", 8, 8)
        l.addWidget(txt(tr("监听"), "fieldlabel"))
        l.addWidget(self.listen)
        l.addWidget(self.mix)
        l.addStretch()
        l.addWidget(self.cancel_btn)
        l.addWidget(button(tr("导出 WAV"), self.export_audio))
        return w

    def set_cursor(self, *a, **kw):
        super().set_cursor(*a, **kw)
        if self.deck:
            self.deck.update()

    def review_position(self):
        if len(self.score.notes) > 4:
            self.roll.selection = {4}
            self.inspector()
            self.seek(self.score.notes[4].tick)
            self.roll.center_pitch()
