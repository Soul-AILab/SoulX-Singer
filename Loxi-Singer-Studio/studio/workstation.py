"""Production multitrack desktop. The piano roll edits one clip in local musical time."""

import json
import os
import time
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, Qt, QObject, QRunnable, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyleOptionButton,
    QStackedWidget,
    QToolButton,
    QWidget,
)

from PySide6.QtGui import QActionGroup, QColor, QPainter, QPen

from . import audio, fx, presets, runtime, theme, voices
from .media import Browser
from . import project_store
from .save_job import save_snapshot
from .voice_browser import AddVocal
from .export import ExportDialog, ExportProgress
from .fx_strip import Strip
from .faders import MixRow
from .fx_mixer import FXMixer
from .live_fx import stems
from .file_drop import FileImport
from .track_edit import HeightGrip, TrackEditing
from .note_finder import NoteFinder
from .updates import ReleaseNotice
from .previews import Previews
from .preview_fx import InsertCache, Preview
from .jobs import RETENTION
from .welcome import Welcome
from .arranger import AudioClipCanvas, Lane, audio_meta
from .design_window import DesignWindow, box, txt
from .design_paint import KEYS
from .midi_recording import MidiInput, MidiTake
from .models import LOCAL_MODELS, home
from .pitch import PITCH_STEP, normalize_curve, shift_measured
from .project import MASTER, Clip, KINDS, Project, Track, identity, mixdown, render_key, render_file
from .score import (
    Note,
    PPQ,
    Score,
    atomic_json,
    demo,
    segments,
)
from .window import button
from .i18n import tr


class OriginalPitchCheckBox(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isEnabled():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, option, self).adjusted(4, 4, -4, -4)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(theme.colors()["muted"]), 1.5))
        painter.drawLine(rect.topLeft(), rect.bottomRight())
        painter.drawLine(rect.topRight(), rect.bottomLeft())
        painter.end()


class StopRecording(QObject):
    """Space must stop even when a child widget would consume the shortcut."""

    def eventFilter(self, obj, event):
        if event.type() not in (QEvent.ShortcutOverride, QEvent.KeyPress):
            return False
        w = self.parent()
        if (event.key() != Qt.Key_Space or event.modifiers() != Qt.NoModifier
                or not w.take or not isinstance(obj, QWidget) or obj.window() is not w):
            return False
        event.accept()
        if event.type() == QEvent.KeyPress and not event.isAutoRepeat():
            w.end_record()
        return True


class PrepareMix(QRunnable):
    def __init__(self, window):
        super().__init__()
        self.live_track = window.live_track()
        self.signal = window.signals
        self.token = window.play_token
        self.preview = Preview(window.insert_cache, partial(self.signal.inserts.emit, self.token))
        window.mix_cancel = self.preview.cancel
        self.args = (
            window.project,
            dict(window.renders),
            None,  # per-track monitoring
            True,
            window.metronome_chk.isChecked(),
            dict(window.render_f0),
        )

    def run(self):
        try:
            if self.live_track:
                y = stems(self.args[0], self.live_track, *self.args[1:],
                          interactive=True, preview=self.preview)
            else:
                y = mixdown(*self.args, interactive=True, preview=self.preview)
            self.signal.ready.emit(self.token, y, "")
        except Exception as exc:
            self.signal.ready.emit(self.token, None, str(exc))


class Workstation(FXMixer, FileImport, TrackEditing, DesignWindow):
    hardware_changed = Signal(dict)

    def __init__(self):
        self.fx_expanded = set()
        self.init_track_editing()
        self.project = None
        self.song_tick = 0
        self.renders = {}
        self.render_recipes = {}
        self.render_f0 = {}
        self.take = None
        self.capture = None
        self.pending = None
        self.prompt_task = None
        self.exporting = False
        self.deferred_result = None
        self.previews = Previews()
        self.insert_cache = InsertCache()
        self.actual_device = ""
        self.lanes = []
        self._row_signature = None
        self._visible_track = None
        self._track_rows = []
        self.clipboard_clip = None
        self.arr_px_per_tick = 0.0
        self.arr_scroll_x = 0
        super().__init__("C")
        self.signals.inserts.connect(self.mix_progress)
        self.warm_timer = QTimer(self, interval=350, singleShot=True)
        self.warm_timer.timeout.connect(self.warm_playback)
        from .meter import FooterLink, MasterMeter
        self.footer_link = FooterLink(self.statusBar())
        self.meter_display = MasterMeter(self.player)
        self.meter_display.clicked.connect(lambda: self.open_fx(MASTER))
        self.statusBar().insertPermanentWidget(0, self.meter_display)
        self.previews.reap()
        self.stop_recording_key = StopRecording(self)
        self.loop.toggled.connect(self.loop_changed)
        self.init_import()
        self.install_retention_menu()
        self.settings_menu.addAction(tr("快速开始"), self.quick_start)
        self.appearance_menu = self.settings_menu.addMenu(tr("外观"))
        self.appearance_action = self.appearance_menu.menuAction()
        self.appearance_group = QActionGroup(self.appearance_menu)
        initial = "light" if self.settings.get("appearance") == "light" else "dark"
        for value, text in (("dark", tr("暗色")), ("light", tr("浅色"))):
            option = self.appearance_menu.addAction(text)
            option.setCheckable(True)
            option.setData(value)
            self.appearance_group.addAction(option)
            option.setChecked(value == initial)
        self.appearance_group.triggered.connect(lambda a: self.apply_appearance(a.data()))
        self.release_notice = ReleaseNotice(self, self.settings_menu)
        self.apply_appearance(initial, persist=False)
        # Reserve the toolbar height even if a contextual control is hidden.
        # macOS font fallback and native button padding can otherwise move the ruler.
        self.arr_toolbar.ensurePolished()
        controls = self.arr_toolbar.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
        self.arr_toolbar.layout().addStrut(max(widget.sizeHint().height() for widget in controls))
        self.selection_label.setFixedHeight(max(self.selection_label.fontMetrics().height() + 3,
                                                self.fx_button.sizeHint().height()))
        policy = self.task_slot.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.task_slot.setSizePolicy(policy)
        self.task_slot.setFixedWidth(max(self.cancel_btn.sizeHint().width(),
                                         self.render_btn.sizeHint().width()) + 6)
        self.roll.seek.disconnect(self.seek)
        self.roll.seek.connect(
            lambda tick: self.seek(
                tick + (self.pair()[1].start if self.pair()[1] else 0)
            )
        )
        self.lyric.installEventFilter(self)
        self.voice_choices = None
        self.load_project(Project.migrate(demo()), clean=True, confirm=False)
        self.setWindowTitle(f"Loxi Singer Studio {self.VERSION}")
        self.metronome_chk.setChecked(self.settings.get("metronome") is True)
        self.metronome_chk.toggled.connect(lambda value: self.save_preference("metronome", value))
        snap = self.settings.get("snap")
        if type(snap) is int and 0 <= snap < self.snap.count():
            self.snap.setCurrentIndex(snap)
        self.snap.currentIndexChanged.connect(lambda value: self.save_preference("snap", value))
        self.rec_timer = QTimer(self, interval=40)
        self.rec_timer.timeout.connect(self.record_tick)
        self.closing_after_install = False
        self.editor_sizes = None
        self.set_editor_visible(not self.settings.get("hide_editor"), persist=False)
        self.midi = MidiInput(self)
        try:
            self.midi.restore()
        except Exception as exc:
            self.status(str(exc))
        self.update_strategy()
        self.refresh_hardware()
        QTimer.singleShot(300, self.preload_models)

    def quick_start(self):
        dialog = Welcome(self)
        dialog.exec()
        dialog.deleteLater()
        self.save_preference("welcomed", True)

    def install_retention_menu(self):
        self.worker.configure(self.settings.get("model_idle", "auto"))
        menu = self.settings_menu.addMenu(tr("模型加载"))
        self.retention_group = QActionGroup(menu)
        menu.addAction(tr("推理结束后，保留最近使用的模型")).setEnabled(False)
        for value in RETENTION:
            label = {
                "auto": tr("自动"), 0: tr("立即卸载"), "always": tr("保持加载"),
            }.get(value, tr("空闲 {} 分钟后卸载").format(value))
            action = menu.addAction(label)
            action.setData(value)
            action.setCheckable(True)
            action.setChecked(self.worker.retention == value)
            self.retention_group.addAction(action)
        self.retention_group.triggered.connect(self.set_retention)
        menu.addSeparator()
        unload = menu.addAction(tr("现在释放模型内存"), self.unload_models)
        menu.aboutToShow.connect(
            lambda: unload.setEnabled(bool(self.worker.proc) and not self.worker.busy)
        )

    def set_retention(self, action):
        value = action.data()
        self.worker.configure(value)
        self.save_preference("model_idle", value)

    def unload_models(self):
        if not self.worker.busy:
            self.worker.stop()
            self.status(tr("模型已卸载"))

    def save_preference(self, key, value):
        self.settings[key] = value
        try:
            self.settings_save()
        except OSError:
            self.status(tr("无法保存设置，请检查用户目录的写入权限。"))

    def apply_appearance(self, name, persist=True):
        # Update live widgets in place. Rebuilding the editor would discard an
        # active take, selection, native plug-in windows and the scroll position.
        app = QApplication.instance()
        light = name == "light"
        app.setProperty("loxiLight", light)
        self.footer_link.recolor(light)
        self.c.update(zip(KEYS, theme.LIGHT if light else theme.COLORS))
        self.roll.colors = self.c
        self.roll.style_lyrics()
        self.setStyleSheet(self.styles() + self._workstation_styles() + theme.chrome())
        app.setPalette(self.popup_palette(app.palette()))
        theme.refresh(self)
        for row in self._track_rows:
            row.pop("selected", None)
            if row["mixer"].monitor:
                row["mixer"].monitor.refresh_icons()
        if self.project:
            self.draw_tracks()
        self.roll.viewport().update()
        self.overview.update()
        self.update()
        if persist:
            self.save_preference("appearance", name)

    def _workstation_styles(self):
        c = self.c
        return f"""
        QFrame#mast {{padding: 0px; border-bottom: 1px solid {c["rule"]};}}
        QLabel#wordmark {{font-size: 21px; font-weight: 750;}}
        QLabel#project {{font-size: 16px; font-weight: 600; padding: 0 10px;}}
        QLabel#section {{font-size: 14px; font-weight: 700;}}
        QLabel#pitch {{font-size: 20px; font-weight: 750; color: {c["cursor"]}; min-width: 42px;}}
        QLabel#clock {{font: 700 18px 'Liberation Mono'; padding: 2px 8px;}}
        QCheckBox#originalPitch:disabled {{color: {c["muted"]};}}
        QCheckBox#originalPitch::indicator:disabled {{background: {c["grid"]}; border-color: {c["rule"]};}}
        QPushButton#toolpill {{padding: 3px 5px; min-height: 18px; font-size: 12px;}}
        QPushButton#toolpill:checked {{background: {c["note"]}; color: {c["noteink"]}; border-color: {c["cursor"]}; font-weight: 700;}}
        QPushButton#rec_active {{background: #c94a38; color: #fff8f0; border-color: #ff8674; font-weight: 700;}}
        QSlider::groove:horizontal {{height: 4px; background: {c["grid"]}; border-radius: 2px;}}
        QSlider::sub-page:horizontal {{background: {c["note"]}; border-radius: 2px;}}
        QSlider::handle:horizontal {{width: 10px; margin: -4px 0; background: {c["ink"]}; border: 1px solid {c["rule"]}; border-radius: 5px;}}
        QSplitter::handle:vertical {{height: 5px; background: {c["panel"]}; border-top: 1px solid {c["grid"]}; border-bottom: 1px solid {c["grid"]};}}
        QSplitter::handle:vertical:hover {{background: {c["rule"]};}}
        """

    def eventFilter(self, obj, event):
        if obj is getattr(self, "editor_handle", None):
            self.editor_drag_event(event)
        if obj is self.cancel_btn and event.type() == QEvent.EnabledChange and self.project:
            self.sync_task_slot()
        if event.type() in (QEvent.Move, QEvent.Resize) and isinstance(obj, Lane):
            if len(self.lanes) > 1 and obj is self.lanes[1]:
                # The ruler stays above the scroll area, including when its scrollbar appears.
                self.ruler_caption.setGeometry(6, 0, max(0, obj.x() - 10), 26)
                self.lanes[0].setGeometry(obj.x(), 0, obj.width(), 26)
        if (self.project and event.type() in (QEvent.MouseButtonPress, QEvent.MouseMove,
                                               QEvent.MouseButtonRelease, QEvent.KeyPress)
                and self.marquee_event(obj, event)):
            return True
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape and isinstance(obj, Lane) and not obj.drag:
            self.clear_group()
            self.refresh_group()
            return True
        if event.type() in (QEvent.NativeGesture, QEvent.Wheel):
            if self.arrangement_gesture(obj, event):
                event.accept()
                return True
        if event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick,
                            QEvent.MouseMove, QEvent.MouseButtonRelease, QEvent.KeyPress):
            if self.header_event(obj, event):
                return True
        if obj is self.lyric and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Tab, Qt.Key_Backtab) and len(self.roll.selection) == 1:
                idx = next(iter(self.roll.selection))
                self.apply_note()
                delta = -1 if (event.key() == Qt.Key_Backtab or event.modifiers() & Qt.ShiftModifier) else 1
                if self.score.notes:
                    nxt = max(0, min(len(self.score.notes) - 1, idx + delta))
                    self.roll.selection = {nxt}
                    self.inspector()
                    self.lyric.setFocus()
                    self.lyric.selectAll()
                return True
        return super().eventFilter(obj, event)

    def preload_models(self):
        if (
            not self.exporting
            and self.settings.get("resident_models")
            and self.settings["device"] == "cuda"
            and not self.worker.busy
            and not self.worker.proc
        ):
            try:
                self.launch("preload", [])
            except Exception as exc:
                self.status(tr("常驻模型预热失败：") + str(exc))

    def arrangement_layout(
        self, outer, transport, inspector, source, tools, editor, overview
    ):
        # Compact masthead & transport margins for maximum editing vertical space
        outer.setContentsMargins(10, 0, 10, 3)
        outer.setSpacing(7)
        self.play_btn.setObjectName("play")
        mast = outer.itemAt(0).widget()
        if mast and mast.layout():
            mast.layout().setContentsMargins(3, 2, 3, 2)
            mast.layout().setSpacing(10)
        self.strategy = button(tr("检测设备…"), self.device, "strategy")
        mast.layout().insertWidget(mast.layout().count()-2, self.strategy)
        self.settings_button = button(tr("推理设置"), self.device)
        self.settings_button.setToolTip(tr("选择推理设备或运行性能评测"))
        mast.layout().insertWidget(mast.layout().count()-2, self.settings_button)
        mast.layout().insertWidget(mast.layout().count()-2,button(tr("MIDI 库"),self.midi_library))
        self.title.setTextFormat(Qt.PlainText)
        self.title.setMaximumWidth(340)
        self.title.setCursor(Qt.PointingHandCursor)
        self.title.setToolTip(tr("在工程菜单中重命名工程"))

        if transport.layout():
            t_lay = transport.layout()
            t_lay.setContentsMargins(12, 5, 12, 5)
            t_lay.setSpacing(7)
            # Insert bar step buttons, loop-clip shortcut, and metronome toggle
            prev_bar_btn = button(tr("◀ 小节"), lambda: self.step_bar(-1))
            next_bar_btn = button(tr("小节 ▶"), lambda: self.step_bar(1))
            prev_bar_btn.setToolTip(tr("跳到上一小节 ([)"))
            next_bar_btn.setToolTip(tr("跳到下一小节 (])"))
            loop_sel_btn = button(tr("循环片段"), self.loop_selected_clip)
            loop_sel_btn.setToolTip(tr("将当前选中片段设为循环播放区间；在时间尺按住 Shift 拖动也可自定义区间"))
            self.clear_loop_btn = button(tr("清除区间"), lambda: self.set_loop_range(0, 0))
            self.clear_loop_btn.hide()
            self.metronome_chk = QCheckBox(tr("节拍器"))
            self.metronome_chk.setToolTip(tr("播放与录音时混入小节强弱拍节拍器提示音"))
            self.metronome_chk.toggled.connect(self.invalidate_audio)
            loop_idx = t_lay.indexOf(self.loop)
            if loop_idx >= 0:
                t_lay.insertWidget(loop_idx, prev_bar_btn)
                t_lay.insertWidget(loop_idx + 1, next_bar_btn)
                t_lay.insertWidget(loop_idx + 3, loop_sel_btn)
                t_lay.insertWidget(loop_idx + 4, self.clear_loop_btn)
                t_lay.insertWidget(loop_idx + 5, self.metronome_chk)
        else:
            self.metronome_chk = QCheckBox(tr("节拍器"))
            self.clear_loop_btn = button(tr("清除区间"), lambda: self.set_loop_range(0, 0))

        outer.addWidget(transport)
        split = QSplitter(Qt.Vertical)
        outer.addWidget(split, 1)

        # ---------- Upper Arrangement Panel ----------
        upper, tracks_layout = box(name="tracks", space=2, margin=5)
        toolbar, bar = box(True, "editbar", 6, 5)
        self.arr_toolbar = toolbar
        bar.addWidget(txt(tr("轨道编排"), "section"))
        self.add_menu(
            bar,
            tr("＋ 轨道"),
            [(kind, lambda k=k: self.add_track(k)) for k, kind in KINDS.items()],
        )
        self.add_menu(
            bar,
            tr("导入"),
            [
                (tr("MIDI / 带词 MIDI…"), self.midi_in),
                (tr("音频（伴奏 / 混音）…"), lambda: self.import_audio("audio")),
                (tr("人声干声…"), lambda: self.import_audio("vocal")),
            ],
        )
        self.clip_menu = self.add_menu(
            bar,
            tr("片段"),
            [
                (tr("在播放头新建 MIDI 片段"), self.add_clip),
                (tr("在播放头切分片段"), self.split_clip_at_cursor),
                (tr("复制选中片段"), self.duplicate_clip),
                (tr("设为循环区间"), self.loop_selected_clip),
                (tr("静音 / 恢复片段"), self.mute_clip),
                (tr("移至播放头"), self.move_to_cursor),
                (tr("删除选中片段"), self.remove_clip),
            ],
        )
        self.track_menu = self.add_menu(
            bar,
            tr("轨道设置"),
            [
                (tr("重命名…"), self.rename_track),
                (tr("音量数值…"), self.volume),
                (tr("轨道效果…"), self.effects),
                (tr("上移所选轨道"), lambda: self.move_track(-1)),
                (tr("下移所选轨道"), lambda: self.move_track(1)),
                (tr("增大轨高"), lambda: self.resize_tracks(1.2)),
                (tr("减小轨高"), lambda: self.resize_tracks(1 / 1.2)),
                (tr("恢复默认轨高"), self.restore_track_heights),
                (tr("删除当前轨道"), self.remove_track),
            ],
        )
        bar.addSpacing(8)
        self.fx_button = button("FX", self.effects)
        self.fx_button.setToolTip(tr("当前轨道的 VST3 效果器与插件扫描"))
        bar.addWidget(self.fx_button)
        self.arr_axis = self.zoom_axis_button(tr("轨高"))
        bar.addWidget(self.arr_axis)
        arr_out_btn = button("−", lambda: self.zoom_lanes(1 / 1.25))
        arr_fit_btn = button(tr("全曲"), self.reset_arrangement_zoom)
        arr_in_btn = button("+", lambda: self.zoom_lanes(1.25))
        for b, tip in (
            (arr_out_btn, tr("缩小时间轴或轨高")),
            (arr_fit_btn, tr("自适应显示全曲长度")),
            (arr_in_btn, tr("放大时间轴或轨高")),
        ):
            b.setToolTip(tip)
            bar.addWidget(b)
        arr_out_btn.setFixedWidth(26)
        arr_in_btn.setFixedWidth(26)

        self.editor_toggle = button(tr("收起编辑区"), lambda: self.set_editor_visible(self.pages.isHidden()))
        self.editor_toggle.setToolTip(tr("显示或隐藏下方编辑区 (F4)"))
        bar.addWidget(self.editor_toggle)
        self.finder = NoteFinder(self)
        bar.addStretch()
        self.selection_label = txt("", "fieldlabel")
        self.selection_label.setTextFormat(Qt.PlainText)
        theme.style(self.selection_label, "color:$activeText;font-weight:600")
        bar.addWidget(self.selection_label)
        self.restore_clip_btn = button(tr("恢复片段声音"), self.mute_clip)
        bar.addWidget(self.restore_clip_btn)
        tracks_layout.addWidget(toolbar)

        self.ruler_strip = QFrame()
        self.ruler_strip.setFixedHeight(26)
        self.ruler_caption = txt(tr("  轨道 / 音色"), "fieldlabel")
        self.ruler_caption.setParent(self.ruler_strip)
        self.ruler_caption.setToolTip(tr("在轨名上捏合，或按 Alt / ⌥ + 滚轮调整轨高。右键空白处可添加轨道。"))
        tracks_layout.addWidget(self.ruler_strip)
        self.track_area = QScrollArea()
        self.track_area.setFrameShape(QFrame.NoFrame)
        self.track_area.setWidgetResizable(True)
        self.ruler_caption.setProperty("arrangement", True)
        self.ruler_caption.installEventFilter(self)
        self.track_area.viewport().setProperty("arrangement", True)
        self.track_area.viewport().installEventFilter(self)
        tracks_layout.addWidget(self.track_area, 1)

        arr_hbar_row, arr_hlay = box(True, "panel", 0, 0)
        arr_pad = QWidget()
        arr_pad.setFixedWidth(372)
        arr_hlay.addWidget(arr_pad)
        self.arr_scroll = QScrollBar(Qt.Horizontal)
        self.arr_scroll.valueChanged.connect(self._on_arr_scroll)
        arr_hlay.addWidget(self.arr_scroll, 1)
        self.arr_hbar_wrap = arr_hbar_row
        self.arr_hbar_wrap.hide()
        tracks_layout.addWidget(self.arr_hbar_wrap)
        split.addWidget(upper)

        # ---------- Lower Clip Editor Stack ----------
        self.pages = QStackedWidget()
        split.addWidget(self.pages)

        # Page 0: MIDI Piano Roll + Reference Timbre + F0 Curve Controls
        midi, body = box(True, space=8)
        source.setFixedWidth(206)
        if source.layout():
            source.layout().setSpacing(4)
        side, side_l = box(name="panel", space=6, margin=8)
        side_l.addWidget(source)
        self.voices_btn = button(tr("浏览音色库"),self.voice_library)
        side_l.addWidget(self.voices_btn)
        self.bounce_btn = button(tr("渲染片段为人声轨"), self.bounce)
        self.bounce_btn.setToolTip(tr("将当前 MIDI 片段合成为独立可混音的人声轨"))
        side_l.addWidget(self.bounce_btn)

        # Pitch / F0 status card in sidebar
        f0_box, f0_lay = box(name="field", space=4, margin=7)
        f0_lay.addWidget(txt(tr("F0 音高曲线"), "fieldlabel"))
        self.pitch_mode = QComboBox()
        self.pitch_mode.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for caption, mode in ((tr("MIDI 合成"), "score"), (tr("F0 合成"), "melody")):
            self.pitch_mode.addItem(caption, mode)
        self.pitch_mode.setToolTip(
            tr("按谱演唱选 MIDI 合成，跟随原唱或手绘曲线选 F0 合成。")
        )
        self.pitch_mode.activated.connect(lambda i: self.change(pitch_mode=self.pitch_mode.itemData(i)))
        self.f0_mode_label = txt("", "noteinfo")
        self.f0_mode_label.setWordWrap(True)
        f0_lay.addWidget(self.f0_mode_label)
        f0_btns, f0_row = box(True, space=4)
        self.side_draw_f0_btn = button(tr("画音高线"), lambda: self.roll.set_tool("pitch"))
        self.side_reset_f0_btn = button(tr("清除手绘"), lambda: self.roll.pitchEdited.emit([]))
        f0_row.addWidget(self.side_draw_f0_btn)
        f0_row.addWidget(self.side_reset_f0_btn)
        f0_lay.addWidget(f0_btns)
        self.restore_take = button(tr("还原原唱曲线"), self.restore_original_pitch)
        self.restore_take.setToolTip(tr("使用转录时的原唱音高，清除本段手绘。可撤销。"))
        f0_lay.addWidget(self.restore_take)
        side_l.addWidget(f0_box)
        side_l.addStretch()
        body.addWidget(side)

        # Compact Navigator (Timeline + Count on a single slim strip)
        overview.hide()
        nav_strip, nav_lay = box(True, "panel", 8, 4)
        self.overview.setParent(nav_strip)
        self.overview.setFixedHeight(38)
        self.count.setParent(nav_strip)
        nav_lay.addWidget(self.overview, 1)
        nav_lay.addWidget(self.count)
        nav_lay.addWidget(self.pitch_mode)
        self.editor_split = split
        self.editor_chrome = (upper, side, mast)
        self.mast_layout = mast.layout()
        self.editor_nav = nav_lay
        self.focus_state = None
        self.full_btn = button(tr("全屏"), self.toggle_editor)
        self.full_btn.setToolTip(tr("全屏编辑钢琴卷帘 (F11)，按 Esc 返回"))
        nav_lay.addWidget(self.full_btn)

        # Enhance Piano Roll Toolbar with Segmented Tool Pills + Expressive Actions
        self._upgrade_roll_toolbar(editor)

        # Compact Bottom Note Inspector
        if inspector.layout():
            inspector.layout().setContentsMargins(10, 4, 10, 4)
            inspector.layout().setSpacing(6)

        right, r = box(space=4)
        r.addWidget(nav_strip)
        r.addWidget(editor, 1)
        inspector.layout().addWidget(self.finder.issue_button)
        inspector.layout().addWidget(self.finder.open_button)
        r.addWidget(inspector)
        r.addWidget(self.finder)
        body.addWidget(right, 1)
        self.pages.addWidget(midi)

        # Page 1: Interactive Audio / Vocal Clip Waveform Editor
        aud, detail = box(name="panel", space=8, margin=12)
        aud_top, aud_top_l = box(True, space=10)
        self.audio_title = txt("", "section")
        self.audio_title.setTextFormat(Qt.PlainText)
        self.audio_title.setMaximumWidth(460)
        self.audio_specs = txt("", "fieldlabel")
        aud_top_l.addWidget(self.audio_title)
        aud_top_l.addWidget(self.audio_specs)
        aud_top_l.addStretch()
        detail.addWidget(aud_top)

        self.audio_canvas = AudioClipCanvas(self.c)
        self.audio_canvas.seekRequested.connect(self.seek)
        detail.addWidget(self.audio_canvas, 1)

        acts, row = box(True, space=8)
        self.sep_btn = button(tr("分离人声与伴奏"), self.separate, "accent")
        self.trans_btn = button(tr("转录为 MIDI 与歌词…"), self.transcription, "accent")
        self.add_voice_btn = button(tr("添加至音色库…"), self.add_voice)
        self.svc_btn = button(tr("SVC 转换音色…"), self.convert)
        self.audio_mute_btn = button(tr("静音 / 恢复片段"), self.mute_clip)
        for b in (self.sep_btn, self.trans_btn, self.svc_btn, self.add_voice_btn, self.audio_mute_btn):
            row.addWidget(b)
        row.addWidget(button(tr("向本轨导入音频…"), self.append_audio))
        row.addStretch()
        detail.addWidget(acts)
        self.pages.addWidget(aud)

        split.setSizes([235, 525])
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        self.editor_drag = None
        self.editor_handle = split.handle(1)
        self.editor_handle.setToolTip(tr("拖到底部松开可收起编辑区，按 F4 重新展开。"))
        self.editor_handle.installEventFilter(self)

        # Reuse the same space for synthesis and cancellation, including full screen.
        self.task_slot = QStackedWidget()
        self.task_slot.setSizePolicy(self.render_btn.sizePolicy())
        self.task_slot.addWidget(self.render_btn)
        self.task_slot.addWidget(self.cancel_btn)
        theme.style(self.cancel_btn, "background:$record;color:$error;font-weight:600;")
        self.cancel_btn.installEventFilter(self)
        mast.layout().addWidget(self.task_slot)
        tools.deleteLater()
        # Prompt selection lives in the MIDI track header, with file/annotation details in sidebar.
        self.presets.hide()
        self.back_name.parentWidget().hide()

    def sync_task_slot(self):
        active = self.cancel_btn.isEnabled()
        self.task_slot.setCurrentWidget(self.cancel_btn if active else self.render_btn)
        self.task_slot.setVisible(active or self.pair()[0].kind == "midi")

    def editor_drag_event(self, event):
        if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            # Let the handle follow the pointer past the stacked pages' size hint.
            self.editor_drag = (self.editor_split.sizes(), self.pages.minimumHeight())
            self.pages.setMinimumHeight(1)
        elif self.editor_drag is not None and event.type() in (
            QEvent.MouseButtonRelease, QEvent.Hide, QEvent.UngrabMouse
        ):
            if event.type() == QEvent.MouseButtonRelease and event.button() != Qt.LeftButton:
                return
            sizes, minimum = self.editor_drag
            self.editor_drag = None
            threshold = max(96, min(160, round(self.editor_split.height() * 0.18)))
            collapse = (event.type() == QEvent.MouseButtonRelease
                        and self.pages.height() <= threshold and self.pages.height() < sizes[1])
            self.pages.setMinimumHeight(minimum)
            if collapse:
                self.set_editor_visible(False, restore_sizes=sizes)

    def set_editor_visible(self, visible, persist=True, *, restore_sizes=None):
        if self.focus_state is not None:
            self.restore_editor()
        if not visible:
            self.roll.commit_inline_lyric()
            self.editor_sizes = restore_sizes or self.editor_split.sizes()
        self.pages.setVisible(visible)
        if visible and self.editor_sizes and all(self.editor_sizes):
            self.editor_split.setSizes(self.editor_sizes)
        self.editor_toggle.setText(tr("收起编辑区") if visible else tr("展开编辑区"))
        if persist:
            self.save_preference("hide_editor", not visible)

    def toggle_editor(self):
        if self.focus_state is None:
            if self.pages.currentIndex() != 0:
                self.status(tr("请先选择 MIDI 轨"))
                return
            if self.pages.isHidden():
                self.set_editor_visible(True)
            self.roll.commit_inline_lyric()
            self.focus_state = (self.windowState(), self.editor_split.sizes())
            for widget in self.editor_chrome:
                widget.hide()
            self.editor_nav.insertWidget(self.editor_nav.indexOf(self.full_btn), self.task_slot)
            self.sync_task_slot()
            self.full_btn.setText(tr("退出全屏"))
            self.showFullScreen()
        else:
            self.restore_editor()
        self.roll.setFocus()

    def restore_editor(self, *, native_exit=False):
        state, sizes = self.focus_state
        self.focus_state = None
        self.full_btn.setText(tr("全屏"))
        self.mast_layout.addWidget(self.task_slot)
        self.sync_task_slot()
        for widget in self.editor_chrome:
            widget.show()
        if not native_exit:
            self.setWindowState(state)
        self.editor_split.setSizes(sizes)
        QTimer.singleShot(0, self.reveal_edit)

    def reveal_edit(self):
        # Keep the selected note in sight after the smaller layout is restored.
        if self.pages.currentIndex() or len(self.roll.selection) != 1:
            return
        note = self.score.notes[next(iter(self.roll.selection))]
        roll = self.roll
        for bar, pos, lo, hi in (
            (roll.horizontalScrollBar(), roll.x(note.tick), roll.keywidth, roll.viewport().width()),
            (roll.verticalScrollBar(), roll.y_midi(note.pitch), roll.ruler, roll.viewport().height()),
        ):
            if not lo <= pos < hi:
                bar.setValue(round(bar.value() + pos - (lo + hi) / 2))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and self.fx_panel:
            self.fx_panel.restore_native()
        if (event.type() == QEvent.WindowStateChange and getattr(self, "focus_state", None)
                and event.oldState() & Qt.WindowFullScreen and not self.isFullScreen()):
            self.restore_editor(native_exit=True)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_8 and event.modifiers() == Qt.ShiftModifier:
            if not event.isAutoRepeat():
                self.toggle_record()
            event.accept()
            return
        if event.key() == Qt.Key_Escape and self.focus_state is not None:
            self.toggle_editor()
            return
        super().keyPressEvent(event)

    def midi_library(self):
        self.browse_assets(False)

    def voice_library(self):
        self.browse_assets(True)

    def add_voice(self):
        track, clip = self.pair()
        if track.kind != "vocal" or not clip or not clip.path:
            return
        self.browse_assets(True, clip)

    def browse_assets(self, voices, clip=None):
        if self.take:
            self.status(tr("请先停止录音"))
            return
        self.stop()
        self.stop_reference()
        self.auto_timer.stop()
        try:
            if clip:
                add = AddVocal(self, self.pair()[0], clip)
                accepted = add.exec()
                selected = add.result_path
                add.deleteLater()
                if not accepted:
                    return
            dialog = Browser(self, voices)
            if clip:
                dialog.reload(selected)
            dialog.exec()
            dialog.deleteLater()
        finally:
            if voices:
                self.voice_choices = None
                self.update_ui()
                self.draw_tracks()
            self.schedule_live()

    def zoom_axis_button(self, height):
        axis = QPushButton(tr("↔ 时间"))
        axis.setObjectName("toolpill")
        axis.setCheckable(True)
        axis.setFocusPolicy(Qt.NoFocus)
        axis.setCursor(Qt.PointingHandCursor)
        edge = tr("琴键") if height == tr("行高") else tr("轨道头")
        axis.setToolTip(
            tr("点此切换缩放方向，捏合和 − / + 按钮跟随选择。在左侧{}上捏合，或按住 ⌥ / Alt 捏合、滚动，可直接调{}。").format(edge, height)
        )
        axis.toggled.connect(lambda on: axis.setText(f"↕ {height}" if on else tr("↔ 时间")))
        return axis

    def zoom_lanes(self, factor):
        if self.arr_axis.isChecked():
            self.resize_tracks(factor)
        else:
            self.zoom_arrangement(factor)

    def _upgrade_roll_toolbar(self, editor):
        lay = editor.layout()
        if not lay or lay.count() < 1:
            return
        toolbar = lay.itemAt(0).widget()
        t = toolbar.layout()
        if not t:
            return
        t.setContentsMargins(8, 4, 8, 4)
        self.roll_axis = self.zoom_axis_button(tr("行高"))
        self.roll_axis.toggled.connect(lambda on: setattr(self.roll, "height_mode", on))
        t.insertWidget(t.count() - 2, self.roll_axis)
        for control in toolbar.findChildren(QPushButton):
            if control.text() in ("−", "+"):
                control.setToolTip(tr("按左侧选择缩放时间或行高。双指滑动平移。"))
        t.setSpacing(3)
        # Hide legacy checkbox hint in Workstation; replace with sleek segmented tool pills
        self.draw.hide()
        for child in toolbar.findChildren(QLabel):
            if tr("双击空拍") in child.text():
                child.hide()

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons = {}
        specs = [
            ("select", tr("选择  V"), tr("框选/移动/缩放音符，双击编辑歌词 (快捷键 V)")),
            ("note", tr("音符  B"), tr("单击或拖拉空拍绘制音符与时值 (快捷键 B)")),
            ("split", tr("切分  X"), tr("点击音符切分为两段并自动标为延音 ⌒ (快捷键 X)")),
            ("pitch", tr("音高  P"), tr("自由手绘连续 F0 音高曲线；右键擦除 (快捷键 P / 1)")),
            ("tune", tr("微调  T"), tr("上下拖动音符微调音高，按住 Alt / Option 可精调，Esc 取消。")),
            ("erase", tr("擦除  E"), tr("涂抹擦除手绘 F0 曲线，恢复 AI 自然音高 (快捷键 E / 3)")),
        ]
        insert_pos = 2
        for mode, label_txt, tip in specs:
            btn = QPushButton(label_txt)
            btn.setObjectName("toolpill")
            btn.setCheckable(True)
            btn.setToolTip(tip)
            if mode == "select":
                btn.setChecked(True)
            btn.clicked.connect(lambda _, m=mode: self.roll.set_tool(m))
            self.tool_group.addButton(btn)
            self.tool_buttons[mode] = btn
            t.insertWidget(insert_pos, btn)
            insert_pos += 1

        vib_btn = button(tr("颤音"), lambda: self.roll.add_vibrato())
        vib_btn.setToolTip(tr("为选中音符（未选则全段）叠加自然歌唱颤音曲线 (快捷键 4)"))
        batch_btn = button(tr("批量填词"), self.batch_lyrics)
        batch_btn.setToolTip(tr("一次性粘贴整句/整段歌词按音符自动分配 (Ctrl+L)"))
        t.insertWidget(insert_pos, vib_btn)
        t.insertWidget(insert_pos + 1, batch_btn)
        self.use_original = OriginalPitchCheckBox(tr("使用原唱 F0"))
        self.use_original.setObjectName("originalPitch")
        self.use_original.clicked.connect(self.toggle_original_pitch)
        t.insertWidget(t.indexOf(self.singing_language) - 1, self.use_original)

    def _sync_tool_ui(self, mode):
        super()._sync_tool_ui(mode)
        if hasattr(self, "tool_buttons") and mode in self.tool_buttons:
            btn = self.tool_buttons[mode]
            if not btn.isChecked():
                btn.setChecked(True)

    def add_menu(self, layout, title, items):
        menu = QMenu(self)
        for label, fn in items:
            menu.addAction(label, fn)
        b = QToolButton()
        b.setText(title + " ▾")
        b.setMenu(menu)
        b.setPopupMode(QToolButton.InstantPopup)
        layout.addWidget(b)
        return b

    def pair(self):
        return self.project.find(*self.target)

    def toggle_original_pitch(self, checked):
        _, clip = self.pair()
        if clip and any(clip.source_f0):
            self.change(pitch_mode="melody" if checked else "score", use_source=checked)

    def restore_original_pitch(self):
        project = deepcopy(self.project)
        _, clip = project.find(*self.target)
        if not clip or not (clip.original_take or clip.source_f0):
            return
        if clip.original_take:
            clip.source_f0, clip.original_take = clip.original_take, []
        clip.use_source = True
        clip.pitch_mode = "melody"
        clip.pitch_curve = []
        self.commit(project)

    def pitch_layer(self, score, clip):
        """Return the visible contour, its label and whether it came from transcription."""
        if not clip or not clip.notes:
            return [], "", False
        key = render_key(score.midi_only())
        measured = self.render_f0.get(key)
        if score.control == "score" and measured:
            return measured, tr("MIDI 实唱"), False
        if clip.use_source and any(clip.source_f0):
            return score.original_f0(), tr("移调后") if clip.original_take else tr("原唱"), True
        if clip.baseline_key == "edited:" + key:
            return clip.baseline_f0, tr("移调后"), False
        return (measured, tr("MIDI 实唱"), False) if measured else ([], "", False)

    def clip_ai_f0(self, track, clip):
        return self.pitch_layer(self.project.score(track, clip), clip)[0]

    def pick(self, track_id, clip_id, *, preserve=False):
        if not preserve:
            grouped = self.track_ids or self.clip_ids
            self.clear_group()
            if grouped and self.target == (track_id, clip_id or None):
                self.refresh_group()
        if self.target == (track_id, clip_id or None):
            return
        self.roll.commit_inline_lyric()
        self.stop_reference()
        self.target = (track_id, clip_id or None)
        self.roll.selection.clear()
        self.refresh()
        self.roll.center_pitch()

    def refresh(self):
        try:
            t, c = self.pair()
        except (KeyError, StopIteration):
            t = self.project.tracks[0]
            c = next(iter(t.clips), None)
            self.target = (t.id, c.id if c else None)
        self.score = self.project.score(t, c)
        self.finder.refresh()
        self.roll.ai_f0, self.pitch_origin, self.roll.ai_from_source = self.pitch_layer(self.score, c)
        local_loop = (0, 0)
        if self.project.loop_end > self.project.loop_start and c:
            la = max(0, self.project.loop_start - c.start)
            lb = max(0, self.project.loop_end - c.start)
            if lb > la:
                local_loop = (la, lb)
        self.roll.loop_range = local_loop
        self.roll.cursor_tick = max(0, self.song_tick - (c.start if c else 0))
        self.render = render_file(self.renders, self.score)
        self.render_rev = self.rev if self.render else -1
        self.update_ui()
        self.draw_tracks()
        self.schedule_live()

    def update_ui(self):
        super().update_ui()
        if not self.project:
            return
        t, c = self.pair()
        self.title.setText(
            self.project.title + ("  •" if self.project.data() != self.saved else "")
        )
        self.title.setToolTip(self.project.title + "\n" + tr("在工程菜单中重命名工程"))
        self.update_device_label()
        index = self.project.tracks.index(t) + 1
        detail = c.name if c else tr("未选片段") if t.clips else tr("空轨")
        title = tr("当前轨 {}   {}  /  {}").format(f'{index:02}', t.name, detail)
        if self.track_ids:
            title = tr("已选 {} 轨  ·  ").format(len(self.track_ids)) + title
        elif self.clip_ids:
            title = tr("已选 {} 个片段  ·  ").format(len(self.clip_ids)) + title
        self.selection_label.setToolTip(title)
        self.selection_label.setText(
            self.selection_label.fontMetrics().elidedText(title, Qt.ElideRight, 280)
        )
        self.restore_clip_btn.setVisible(bool(c and c.muted))
        has_loop_range = self.project.loop_end > self.project.loop_start
        self.clear_loop_btn.setVisible(has_loop_range)
        midi = t.kind == "midi"
        if not midi and self.focus_state is not None:
            self.restore_editor()
        self.pages.setCurrentIndex(0 if midi else 1)
        self.bounce_btn.setEnabled(bool(c and c.notes) and not self.worker.busy)
        self.sync_task_slot()
        if midi:
            n_pts = len(self.score.pitch_curve)
            has_take = bool(c and any(c.source_f0))
            self.use_original.setEnabled(has_take)
            self.use_original.setToolTip(
                tr("仅转录片段可用。取消勾选后按 MIDI 演唱，保留音高编辑。") if has_take
                else tr("该片段没有转录得到的原唱 F0。")
            )
            self.use_original.setChecked(has_take and c.use_source and self.score.control == "melody")
            self.restore_take.setVisible(bool(c and (c.original_take or (has_take and n_pts))))
            self.pitch_mode.setEnabled(bool(c))
            self.pitch_mode.setCurrentIndex(self.pitch_mode.findData(self.score.control))
            origin = self.pitch_origin
            label = tr("暗线 · {}音高").format(origin) if origin else tr("首次按谱演唱后显示 AI 音高")
            if n_pts:
                label += tr("  /  白线 · 手绘") + (tr("（MIDI 模式忽略）") if self.score.control == "score" else "")
            self.f0_mode_label.setText(label)
            self.side_reset_f0_btn.setEnabled(bool(n_pts))
        else:
            self.audio_title.setText(
                t.name + "  /  " + (c.name if c else tr("请导入音频或点击本轨录音"))
            )
            path = c.path if c else ""
            if path and Path(path).is_file():
                dur, sr, ch = audio_meta(path)
                self.audio_specs.setText(
                    tr("{} 秒  ·  {} kHz  ·  {}").format(f'{dur:.2f}', f'{sr / 1000:.1f}', tr("立体声") if ch > 1 else tr("单声道"))
                    + (tr("  ·  已静音") if c.muted else "")
                )
            else:
                self.audio_specs.setText("")
            span_ticks = self.project.span(c) if c else 1920
            self.audio_canvas.set_clip_state(
                path,
                c.start if c else 0,
                span_ticks,
                self.song_tick,
                self.project.meter,
            )
            self.sep_btn.setVisible(t.kind == "audio")
            self.add_voice_btn.setEnabled(bool(c and c.path) and not self.take)
            for b in (self.trans_btn, self.svc_btn, self.add_voice_btn):
                b.setVisible(t.kind == "vocal")
            self.audio_mute_btn.setEnabled(bool(c))
            self.audio_mute_btn.setText(tr("恢复片段声音") if (c and c.muted) else tr("静音此片段"))
            for b in (self.sep_btn, self.svc_btn, self.trans_btn):
                b.setEnabled(bool(c) and not self.worker.busy)

    # ---------- Arrangement Zoom, Scroll & Zero-Flicker Track Rows ----------
    def _arrangement_extent(self):
        p = self.project
        ticks = p.meter * 480
        last = max(
            [
                # Only a live recording extends the song. Seeking into the
                # two trailing bars must not keep adding new bars on selection.
                self.song_tick if self.take else 0,
                p.loop_end,
                *[c.start + p.span(c) for t in p.tracks for c in t.clips],
            ]
        )
        return max(8, (last + ticks - 1) // ticks + 2) * ticks

    def zoom_arrangement(self, factor, x=None):
        if not self.lanes:
            return
        lane_w = max(200, self.lanes[0].width())
        extent = self._arrangement_extent()
        fit = lane_w / max(1, extent)
        cur = max(fit, self.arr_px_per_tick)
        nxt = cur * factor
        if nxt <= fit:
            self.arr_px_per_tick = 0.0
            self.arr_scroll_x = 0
        else:
            self.arr_px_per_tick = min(0.8, nxt)
            anchor = lane_w / 2 if x is None else max(0, min(x, lane_w))
            self.arr_scroll_x = max(0, round((anchor + self.arr_scroll_x) * self.arr_px_per_tick / cur - anchor))
        self._sync_arr_scrollbar()
        # Avoid re-reading render metadata or repolishing mixer controls on every pinch frame.
        for lane in self.lanes:
            lane.px_per_tick = self.arr_px_per_tick
            lane.scroll_x = self.arr_scroll_x
            lane.update()

    def reset_arrangement_zoom(self):
        self.arr_px_per_tick = 0.0
        self.arr_scroll_x = 0
        self._sync_arr_scrollbar()
        self.draw_tracks()

    def _scroll_arrangement_by(self, delta_px):
        if self.arr_hbar_wrap.isVisible():
            self.arr_scroll.setValue(max(0, self.arr_scroll.value() + int(delta_px)))

    def _on_arr_scroll(self, val):
        self.arr_scroll_x = val
        for lane in self.lanes:
            lane.scroll_x = val
            lane.update()

    def _sync_arr_scrollbar(self):
        if not self.lanes or self.arr_px_per_tick <= 0:
            self.arr_scroll_x = 0
            self.arr_hbar_wrap.hide()
            return
        lane_w = max(200, self.lanes[0].width())
        extent = self._arrangement_extent()
        total_px = round(extent * self.arr_px_per_tick)
        max_scroll = max(0, total_px - lane_w)
        if max_scroll <= 4:
            self.arr_scroll_x = 0
            self.arr_hbar_wrap.hide()
            return
        self.arr_hbar_wrap.show()
        self.arr_scroll.blockSignals(True)
        self.arr_scroll.setPageStep(lane_w)
        self.arr_scroll.setRange(0, max_scroll)
        self.arr_scroll_x = min(self.arr_scroll_x, max_scroll)
        self.arr_scroll.setValue(self.arr_scroll_x)
        self.arr_scroll.blockSignals(False)

    def sync_voices(self, combo, track):
        if self.voice_choices is None:
            self.voice_choices = []
            for singer in voices.catalog():
                takes = singer.takes[:1] if singer.builtin else singer.takes
                for take in takes:
                    if not singer.builtin and not take.path.with_suffix(".json").is_file():
                        continue
                    name = singer.name if singer.builtin else f"{singer.name} · {take.name}"
                    self.voice_choices.append((name, "" if take.path == presets.DEFAULT else str(take.path)))
        if getattr(combo, "choices", None) is not self.voice_choices:
            combo.clear()
            combo.choices = self.voice_choices
            for name, path in self.voice_choices:
                combo.addItem(name, path)
            combo.setMaxVisibleItems(12)
        ref = "" if track.reference == str(presets.DEFAULT) else track.reference
        count = len(self.voice_choices)
        if combo.count() > count and combo.itemData(count) != ref:
            combo.removeItem(count)
        label = presets.label(ref)
        if combo.findData(ref) < 0:
            combo.addItem(label, ref)
        combo.setCurrentIndex(combo.findData(ref))
        combo.setToolTip(label + tr(" · 同轨片段共用"))

    def draw_tracks(self):
        p = self.project
        extent = self._arrangement_extent()
        sig = tuple((t.id, t.kind) for t in p.tracks)
        pending_cid = self.pending[1] if (self.pending and self.worker.busy) else ""

        if sig != self._row_signature or not self.track_area.widget():
            old_v = self.track_area.verticalScrollBar().value()
            self.end_header_drag()
            content = QWidget()
            content.setProperty("arrangement", True)
            content.setFocusPolicy(Qt.ClickFocus)
            content.installEventFilter(self)
            content.setContextMenuPolicy(Qt.CustomContextMenu)
            content.customContextMenuRequested.connect(lambda pos, w=content: self.blank_menu(w, pos))
            grid = QGridLayout(content)
            grid.setContentsMargins(6, 0, 8, 0)
            grid.setVerticalSpacing(2)
            grid.setHorizontalSpacing(4)
            grid.setColumnMinimumWidth(0, 368)
            grid.setColumnStretch(1, 1)
            if not self.lanes:
                ruler = Lane(p, None, self.target[1], extent, self.song_tick)
                ruler.setParent(self.ruler_strip)
                ruler.setProperty("arrangement", True)
                ruler.installEventFilter(self)
                ruler.located.connect(self.seek)
                ruler.loopEdited.connect(self.set_loop_range)
                ruler.zoomRequested.connect(self.zoom_arrangement)
                ruler.scrollRequested.connect(self._scroll_arrangement_by)
                ruler.show()
                self.lanes.append(ruler)
            self.lanes = self.lanes[:1]
            self._track_rows = []

            for row_idx, t in enumerate(p.tracks, start=1):
                lane = Lane(p, t, self.target[1], extent, self.song_tick)
                lane.selected.connect(self.pick)
                lane.multiSelected.connect(self.select_clips)
                lane.previewMove.connect(self.preview_move)
                lane.previewEnded.connect(self.clear_previews)
                lane.addTrackRequested.connect(self.add_track)
                lane.setProperty("arrangement", True)
                lane.installEventFilter(self)
                lane.setFixedHeight(round(self.track_height))
                lane.moved.connect(self.move_clip)
                lane.located.connect(self.seek)
                lane.createClipRequested.connect(self.create_clip_at)
                lane.contextAction.connect(self._handle_lane_action)
                lane.zoomRequested.connect(self.zoom_arrangement)
                lane.scrollRequested.connect(self._scroll_arrangement_by)
                grid.addWidget(lane, row_idx, 1)
                self.lanes.append(lane)

                head, stack = box(False, "trackHeader", 0, 3)
                h = QHBoxLayout()
                h.setSpacing(3)
                stack.addLayout(h, 1)
                mix_row = MixRow(
                    lambda key, val, tid=t.id: self.set_track(tid, key, val),
                    lambda key, val, tid=t.id: self.preview_fader(tid, key, val),
                    midi=t.kind == "midi",
                )
                head.setFixedWidth(408)
                stack.addLayout(mix_row)
                strip = Strip(self, t.id)
                stack.addWidget(strip)
                head.setCursor(Qt.PointingHandCursor)
                head.setFixedHeight(round(self.track_height))
                accent = QFrame()
                accent.setFixedWidth(4)
                h.addWidget(accent)

                name_btn = button(
                    t.name,
                    lambda _, tid=t.id: self._select_track_head(tid),
                )
                name_btn.setProperty("trackId", t.id)
                for widget in (head, name_btn):
                    widget.setContextMenuPolicy(Qt.CustomContextMenu)
                    widget.customContextMenuRequested.connect(
                        lambda pos, tid=t.id, w=widget: self.track_context(tid, w.mapToGlobal(pos))
                    )
                h.addWidget(name_btn, 1)
                disclosure = button("▸ FX", lambda _, tid=t.id: self.toggle_fx_strip(tid))
                disclosure.setFixedWidth(43)
                h.addWidget(disclosure)

                combo = None
                if t.kind == "midi":
                    combo = QComboBox()
                    combo.setFixedWidth(115)
                    combo.setToolTip(tr("本条 MIDI 轨所有片段共用的参考音色"))
                    combo.activated.connect(
                        lambda i, tid=t.id, b=combo: self.set_prompt(tid, b.itemData(i))
                    )
                    h.addWidget(combo)

                rec_btn = button("", lambda _, tid=t.id: self.record(tid))
                h.addWidget(rec_btn)

                mute_btn = button(
                    "M",
                    lambda _, tid=t.id: self.set_track(
                        tid, "mute", not self.project.find(tid)[0].mute
                    ),
                )
                mute_btn.setFixedWidth(26)
                solo_btn = button(
                    "S",
                    lambda _, tid=t.id: self.set_track(
                        tid, "solo", not self.project.find(tid)[0].solo
                    ),
                )
                solo_btn.setFixedWidth(26)
                mute_btn.setProperty("groupSwitch", True)
                solo_btn.setProperty("groupSwitch", True)
                h.addWidget(mute_btn)
                h.addWidget(solo_btn)

                for widget in (head, accent, name_btn, disclosure, combo, mix_row.gain, mix_row.readout, mix_row.pan, rec_btn, mute_btn, solo_btn):
                    if widget is not None:
                        widget.setProperty("arrangement", True)
                        widget.setProperty("trackHeader", t.id)
                        widget.setProperty("trackHandle", widget in (head, accent, name_btn))
                        widget.installEventFilter(self)
                previous = self._track_rows[-1]["id"] if self._track_rows else None
                HeightGrip(head, self, previous or t.id, True, 1 if previous else -1)
                HeightGrip(head, self, t.id, False)
                grid.addWidget(head, row_idx, 0)
                self._track_rows.append(
                    dict(
                        id=t.id,
                        lane=lane,
                        head=head,
                        strip=strip,
                        disclosure=disclosure,
                        accent=accent,
                        name=name_btn,
                        combo=combo,
                        vol=mix_row.gain,
                        pan=mix_row.pan,
                        mixer=mix_row,
                        rec=rec_btn,
                        mute=mute_btn,
                        solo=solo_btn,
                    )
                )

            grid.setRowStretch(len(p.tracks) + 1, 1)
            prev = self.track_area.takeWidget()
            self.track_area.setWidget(content)
            if prev:
                prev.deleteLater()
            self.track_area.verticalScrollBar().setValue(old_v)
            self._row_signature = sig
            self._visible_track = None

        self._sync_arr_scrollbar()

        # Update Ruler + Every Track Row in-place (Zero widget flicker!)
        self.lanes[0].set_state(
            p,
            None,
            self.target[1],
            extent,
            self.song_tick,
            frozenset(),
            "",
            self.arr_px_per_tick,
            self.arr_scroll_x,
        )
        group = self.group_clips()
        for row_info, t in zip(self._track_rows, p.tracks):
            rendered_ids = (
                frozenset(
                    c.id
                    for c in t.clips
                    if c.notes and render_file(self.renders, p.score(t, c))
                )
                if t.kind == "midi"
                else frozenset()
            )
            row_info["lane"].set_state(
                p,
                t,
                self.target[1],
                extent,
                self.song_tick,
                rendered_ids,
                pending_cid,
                self.arr_px_per_tick,
                self.arr_scroll_x,
            )
            is_sel = self.target[0] == t.id or t.id in self.track_ids
            row_info["lane"].group_clips = group
            row_info["lane"].selected_clips = self.clip_ids
            row_info["mute"].setToolTip(tr("静音所选轨道") if t.id in self.track_ids else tr("静音本轨 (Mute)"))
            row_info["solo"].setToolTip(tr("独奏所选轨道") if t.id in self.track_ids else tr("独奏本轨 (Solo)"))
            row_info["strip"].sync(t)
            self.apply_row_height(row_info)
            disclosure = row_info["disclosure"]
            disclosure.setText(("▾ " if t.id in self.fx_expanded else "▸ ") + (f"FX{len(t.effects)}" if t.effects else "FX"))
            colors = theme.colors()
            disclosure.setStyleSheet("padding:0;" + (
                f"color:{colors['activeText']};background:{colors['active']};"
                if any(e["enabled"] for e in t.effects) else ""
            ))
            disclosure.setToolTip(tr("展开或收起效果链") + "".join("\n" + e["name"] + ("" if e["enabled"] else tr(" · 旁通")) for e in t.effects))
            row_info["strip"].setEnabled(not self.take)
            row_info["name"].setText(t.name)
            row_info["name"].setToolTip(tr("{}轨 · {} · 双击重命名 · 拖动排序 · Ctrl / ⌘ 多选 · Shift 连选 · Alt + 滚轮调整轨高 · 右键设置").format(KINDS[t.kind], t.name))
            row_info["lane"].track_selected = is_sel
            if row_info.get("selected") != is_sel:
                row_info["selected"] = is_sel
                color, bg = theme.TRACKS[theme.light()][t.kind][3:]
                row_info["accent"].setStyleSheet(f"background:{color};border:0;")
                row_info["head"].setStyleSheet(
                    "QFrame#trackHeader {border-radius:10px;border:1px solid "
                    + (color if is_sel else "transparent")
                    + ";background:" + (bg if is_sel else colors["panel"]) + ";}"
                )
                name_style = (
                    f"background:transparent;color:{colors['activeText']};font-weight:700;"
                    if theme.light() else f"background:{color};color:{colors['contrast']};font-weight:700;"
                )
                row_info["name"].setStyleSheet(
                    "text-align:left;padding-left:6px;"
                    + (name_style if is_sel else "")
                )
            combo = row_info["combo"]
            if combo is not None:
                combo.blockSignals(True)
                self.sync_voices(combo, t)
                combo.blockSignals(False)

            row_info["mixer"].sync(t, bool(self.take))

            if self.target[0] == t.id:
                self.fx_button.setText(f"FX · {len(t.effects)}" if t.effects else "FX")
            rec = row_info["rec"]
            is_rec_this = bool(self.take and self.take["track"] == t.id)
            row_info["lane"].recording = self.take if is_rec_this else None
            rec_label = tr("● 录入") if t.kind == "midi" else tr("● 录音")
            rec.setText(tr("■ 停止") if is_rec_this else rec_label)
            rec.setObjectName("rec_active" if is_rec_this else "")
            rec.style().unpolish(rec)
            rec.style().polish(rec)
            rec.setEnabled(not self.take or is_rec_this)
            rec.setToolTip(
                tr("在本轨录入 MIDI 音符（电脑键盘 A–K 或 MIDI 键盘）")
                if t.kind == "midi"
                else tr("从播放头开始录制麦克风干声，按 * 开始或停止")
            )

            row_info["mute"].setStyleSheet(
                "padding:2px 0px;"
                + (f"background:{colors['accent']};color:{colors['contrast']};font-weight:700;" if t.mute else "")
            )
            row_info["solo"].setStyleSheet(
                "padding:2px 0px;"
                + ("background:#f4b952;color:#231d12;font-weight:700;" if t.solo else "")
            )

        if self._visible_track != self.target[0]:
            self._visible_track = self.target[0]
            QTimer.singleShot(0, self, self._reveal_track)

    def _reveal_track(self):
        # Scroll just enough to reveal a newly selected row, without resetting pan.
        for row in self._track_rows:
            if row["id"] == self.target[0]:
                head = row["head"]
                view = self.track_area.viewport()
                top = head.mapTo(view, QPoint()).y()
                # A visible row should stay under the pointer, even near the edge.
                visible = min(view.height(), top + head.height()) - max(0, top)
                if visible < min(24, head.height(), view.height()):
                    self.track_area.ensureWidgetVisible(head, 0, 0)
                break

    def track_context(self, tid, pos):
        self._select_track_head(tid, preserve=tid in self.track_ids)
        track, _ = self.pair()
        menu = QMenu(self)
        menu.addAction(tr("重命名轨道…"), self.rename_track)
        menu.addAction(tr("音量…"), self.volume)
        menu.addAction(tr("轨道效果…"), self.effects)
        mute = tr("取消静音") if track.mute else tr("静音轨道")
        solo = tr("取消独奏") if track.solo else tr("独奏轨道")
        if self.track_ids:
            mute = tr("取消所选轨道静音") if track.mute else tr("静音所选轨道")
            solo = tr("取消所选轨道独奏") if track.solo else tr("独奏所选轨道")
        menu.addAction(mute, lambda: self.set_track(tid, "mute", not track.mute))
        menu.addAction(solo, lambda: self.set_track(tid, "solo", not track.solo))
        menu.addSeparator()
        menu.addAction(tr("新建 MIDI 片段") if track.kind == "midi" else tr("导入音频到本轨…"), self.add_clip)
        menu.addAction(tr("上移所选轨道    Alt + ↑"), lambda: self.move_track(-1))
        menu.addAction(tr("下移所选轨道    Alt + ↓"), lambda: self.move_track(1))
        menu.addSeparator()
        menu.addAction(tr("删除当前轨道"), self.remove_track)
        menu.exec(pos)

    def select_all(self):
        focus = QApplication.focusWidget()
        if self.take or self.marquee or any(lane.drag for lane in self.lanes):
            return
        if focus and focus.property("trackHeader"):
            self.clear_group()
            self.track_ids = {t.id for t in self.project.tracks}
            self.anchor = self.target[0]
            self.refresh_group()
        elif (isinstance(focus, (Lane, AudioClipCanvas)) or focus is self.track_area.widget()
              or self.pages.isHidden() or self.pages.currentIndex() == 1):
            self.choose_clips({c.id for t in self.project.tracks for c in t.clips})
            if not isinstance(focus, Lane) or not focus.track:
                self.track_area.widget().setFocus()
        else:
            super().select_all()

    def edit_selection(self, command):
        focus = QApplication.focusWidget()
        head = focus and focus.property("trackId")
        if not isinstance(focus, (Lane, AudioClipCanvas)) and not head and focus is not self.track_area.widget():
            return super().edit_selection(command)
        if self.take or self.marquee or getattr(focus, "drag", None) or (isinstance(focus, Lane) and not focus.track):
            return
        track, clip = self.pair()
        if head and head != track.id:
            return
        if command == "remove":
            if head == track.id:
                return self.remove_track()
            return self.remove_clip()
        if command == "paste_at_cursor":
            if self.clipboard_clip is None:
                return self.status(tr("请先复制片段"))
            self.insert_clips(self.clipboard_clip, self.song_tick)
        elif command == "duplicate_selection":
            self.duplicate_clip()
        elif command == "split_selected":
            self.split_clip_at_cursor()
        elif clip and command in ("copy_selection", "cut_selection"):
            self.clipboard_clip = deepcopy(self.selected_clips())
            if command == "cut_selection":
                self.remove_clip()
            self.status(tr("已复制 {} 个片段 · 在目标轨定位后粘贴").format(len(self.clipboard_clip)))

    def _select_track_head(self, tid, *, focus=True, preserve=False):
        t, _ = self.project.find(tid)
        if self.target[0] != t.id or not self.target[1]:
            clip = next(
                (c for c in t.clips if c.start <= self.song_tick < c.start + self.project.span(c)),
                min(t.clips, key=lambda c: abs(c.start - self.song_tick), default=None),
            )
            self.pick(t.id, clip.id if clip else "", preserve=preserve)
        elif not preserve:
            self.pick(*self.target)
        if focus:
            next(row["name"] for row in self._track_rows if row["id"] == tid).setFocus()

    def _handle_lane_action(self, action, tid, cid, tick):
        if cid:
            self.pick(tid, cid, preserve=cid in self.clip_ids and action in ("mute_clip", "delete_clip", "duplicate_clip"))
        else:
            self._select_track_head(tid)
        if action == "edit_clip":
            if self.pages.isHidden():
                self.set_editor_visible(True)
        elif action == "mute_clip":
            self.mute_clip()
        elif action == "split_clip":
            self.split_clip(tid, cid, tick)
        elif action == "duplicate_clip":
            self.duplicate_clip()
        elif action == "loop_clip":
            self.loop_selected_clip()
        elif action == "bounce":
            self.bounce()
        elif action == "separate":
            self.separate()
        elif action == "transcribe":
            self.transcription()
        elif action == "add_voice":
            self.add_voice()
        elif action == "svc":
            self.convert()
        elif action == "delete_clip":
            self.remove_clip()
        elif action == "append_audio":
            self.append_audio()

    # ---------- Project & Clip Editing Actions ----------
    def commit(self, p, target=None, *, keep_playing=False):
        if self.take:
            self.status(tr("请先结束录音，再编辑工程"))
            return False
        try:
            p.validate()
        except ValueError as exc:
            self.status(str(exc))
            return False
        if p == self.project:
            return False
        self.history = (self.history + [(self.project, self.target)])[-100:]
        self.future.clear()
        self.apply_project(p, target or self.target, keep_playing=keep_playing)
        return True

    def apply_project(self, p, target, *, keep_playing=False):
        resume = (
            keep_playing or self.live.isChecked()
        ) and (self.playing or self.preparing or self.waiting_for_vocal)
        if self.marquee:
            self.marquee.finish(cancel=True)
        if self.target != target:
            self.roll.selection.clear()
            self.clear_group()
        elif self.track_ids or self.clip_ids:
            if not self.track_ids.issubset(t.id for t in p.tracks) or not self.clip_ids.issubset(
                c.id for t in p.tracks for c in t.clips
            ):
                self.clear_group()
        if self.fx_panel:
            tid = self.fx_panel.tid
            if tid != MASTER and p.master_effects != self.project.master_effects:
                self.fx_panel.disconnect_rack()
            track = p.fx_target(MASTER) if tid == MASTER else next((t for t in p.tracks if t.id == tid), None)
            if track is None:
                self.discard_fx()
            else:
                self.fx_panel.sync_track(track)
        # A selection or a fader move alone must not reload plug-ins. Switch
        # the live lane when an edit changes the audio feeding its inserts.
        edited = next((t for t in p.tracks if t.id == target[0]), None)
        previous = next((t for t in self.project.tracks if t.id == target[0]), None)
        if edited and (not previous or edited.clips != previous.clips or edited.effects != previous.effects
                       or edited.monitor != previous.monitor):
            self.edit_fx_tid = edited.id if any(e["enabled"] for e in edited.effects) else None
        self.project = p
        self.target = target
        self.rev += 1
        self.invalidate_audio()
        self.auto_save.start()
        self.refresh()
        if resume:
            if not keep_playing and self.missing():
                self.wait_for_vocal()
            else:
                self.play()

    def move_notes(self, notes, curve, move):
        if self.guard or not self.project:
            return
        p = deepcopy(self.project)
        t, c = p.find(*self.target)
        if not c or t.kind != "midi":
            return
        previous = c.notes
        c.notes, c.pitch_curve = notes, curve
        if c.source_f0:
            if not c.original_take:
                c.original_take = list(c.source_f0)
            c.source_f0 = shift_measured(c.source_f0, c.source_bpm, previous, *move)
        if (not c.use_source or not c.source_f0) and self.roll.ai_f0:
            c.baseline_f0 = shift_measured(self.roll.ai_f0, p.bpm, previous, *move)
            c.baseline_key = "edited:" + render_key(p.score(t, c).midi_only())
        self.commit(p)

    def change(self, **kwargs):
        if self.guard or not self.project:
            return
        p = deepcopy(self.project)
        t, c = p.find(*self.target)
        # An edit must use the contour that was visible when the user drew it.
        if (kwargs.get("pitch_curve") and kwargs.get("pitch_mode") == "melody"
                and c and c.source_f0 and self.roll.ai_f0):
            kwargs.setdefault("use_source", self.roll.ai_from_source)
        if "backing" in kwargs:
            self.add_audio_path(kwargs["backing"], "audio")
            return
        for k, v in kwargs.items():
            if k in ("bpm", "meter", "title", "loop_start", "loop_end"):
                setattr(p, k, v)
            elif k in ("reference", "annotation", "language") and t.kind == "midi":
                setattr(t, k, v)
            elif k in ("notes", "tail_ticks", "pitch_curve", "pitch_mode", "use_source") and t.kind == "midi":
                if not c:
                    c = Clip(t.name, self.song_tick)
                    t.clips.append(c)
                setattr(c, k, normalize_curve(v) if k == "pitch_curve" else v)
        self.commit(p, (t.id, c.id if c else None))

    def set_loop_range(self, start, end):
        if not self.project:
            return
        p = deepcopy(self.project)
        p.loop_start = max(0, int(start))
        p.loop_end = max(0, int(end))
        if p.loop_end > p.loop_start:
            self.loop.setChecked(True)
        self.commit(p, keep_playing=True)

    def loop_selected_clip(self):
        _, c = self.pair()
        if not c:
            self.status(tr("请先选中一个片段以设置循环区间"))
            return
        span = self.project.span(c)
        if span > 0:
            self.set_loop_range(c.start, c.start + span)
            self.status(tr("已设置循环区间：「{}」").format(c.name))

    def preview_fader(self, tid, key, value):
        track = replace(self.project.find(tid)[0], **{key: value})
        gain = track.fader()
        if isinstance(self.signal_cache, audio.PlaybackMix):
            self.signal_cache.gains[tid] = gain
        panel = self.fx_panel
        if panel and panel.buffers is not None:
            if isinstance(panel.monitor.dry, audio.PlaybackMix):
                panel.monitor.dry.gains[tid] = gain
            elif tid == panel.tid:
                panel.monitor.gain = gain
            else:
                panel.monitor.backing.gains[tid] = gain

    def commit_track_control(self, tid, key, value):
        if self.take:
            return
        track = self.project.find(tid)[0]
        if key != "name":
            self.preview_fader(tid, key, value)
        if getattr(track, key) == value:
            return
        # Renaming or moving a fader needs neither a new render nor a seek.
        new = replace(track, **{key: value})
        self.history = (self.history + [(self.project, self.target)])[-100:]
        self.future.clear()
        self.project = replace(
            self.project,
            tracks=[new if t.id == tid else t for t in self.project.tracks],
        )
        self.auto_save.start()
        self.title.setText(self.project.title + ("  •" if self.project.data() != self.saved else ""))
        if key == "name":
            if self.fx_panel and self.fx_panel.tid == tid:
                self.fx_panel.sync_track(new)
            self.update_ui()
            self.draw_tracks()
            return
        for row in self._track_rows:
            if row["id"] == tid:
                row["mixer"].sync(new, False)
                break

    def set_track(self, tid, key, value):
        if key in ("gain", "pan"):
            if type(value) not in (float, int) or not (-1 <= value <= 1 if key == "pan" else 0 <= value <= 2):
                raise ValueError(key)
        if key in ("name", "gain", "pan"):
            return self.commit_track_control(tid, key, value)
        p = deepcopy(self.project)
        if key in ("mute", "solo") and tid in self.track_ids:
            for track in p.tracks:
                if track.id in self.track_ids:
                    setattr(track, key, value)
        else:
            setattr(p.find(tid)[0], key, value)
        self.commit(p, keep_playing=key in ("mute", "solo", "effects", "monitor"))

    def set_prompt(self, tid, path):
        p = deepcopy(self.project)
        t, _ = p.find(tid)
        t.reference = path
        ann = Path(path).with_suffix(".json") if path else None
        t.annotation = str(ann) if ann and ann.is_file() else ""
        self.commit(p)

    def add_track(self, kind):
        p = deepcopy(self.project)
        t = Track(kind, KINDS[kind] + " " + str(len(p.tracks) + 1))
        p.tracks.append(t)
        self.commit(p, (t.id, None))

    def create_clip_at(self, tid, start_tick):
        p = deepcopy(self.project)
        t, _ = p.find(tid)
        if t.kind != "midi":
            return
        c = Clip(tr("乐段 ") + str(len(t.clips) + 1), max(0, int(start_tick)), tail_ticks=480 * p.meter * 2)
        t.clips.append(c)
        self.commit(p, (t.id, c.id))

    def add_clip(self):
        p = deepcopy(self.project)
        t, _ = p.find(*self.target)
        if t.kind != "midi":
            return self.append_audio()
        c = Clip(tr("乐段 ") + str(len(t.clips) + 1), self.song_tick)
        t.clips.append(c)
        self.commit(p, (t.id, c.id))

    def selected_clips(self):
        ids = self.clip_ids or {self.target[1]}
        return [(i, c) for i, t in enumerate(self.project.tracks) for c in t.clips if c.id in ids]

    def insert_clips(self, items, start, *, duplicate=False):
        # Preserve empty rows and relative timing. Reject an incompatible paste
        # before committing any of the copies.
        p = deepcopy(self.project)
        offset = 0 if duplicate else p.tracks.index(p.find(self.target[0])[0]) - items[0][0]
        delta = start - min(c.start for _, c in items)
        added = []
        for row, clip in items:
            if row + offset >= len(p.tracks):
                return self.status(tr("部分片段超出轨道范围，已取消整组粘贴"))
            track = p.tracks[row + offset]
            if bool(clip.path) == (track.kind == "midi"):
                return self.status(tr("请粘贴到同类轨道，音频与人声可互换"))
            pasted = replace(deepcopy(clip), start=clip.start + delta, id=identity())
            if duplicate:
                pasted.name += tr(" · 副本")
            track.clips.append(pasted)
            added.append((track.id, pasted.id))
        if self.commit(p, added[0]) and len(added) > 1:
            self.choose_clips({cid for _, cid in added})

    def duplicate_clip(self):
        items = self.selected_clips()
        if not items:
            return self.status(tr("请先选中要复制的片段"))
        first = min(c.start for _, c in items)
        span = max(c.start + self.project.span(c) for _, c in items) - first
        bar = self.project.meter * 480
        self.insert_clips(items, first + max(1, (span + bar - 1) // bar) * bar, duplicate=True)

    def split_clip_at_cursor(self):
        t, c = self.pair()
        if c:
            self.split_clip(t.id, c.id, self.song_tick)

    def split_clip(self, tid, cid, song_tick):
        p = deepcopy(self.project)
        t, c = p.find(tid, cid)
        if t.kind != "midi" or not c:
            return self.status(tr("当前仅支持在 MIDI 歌声片段上切分"))
        local_cut = round((song_tick - c.start) / 120) * 120
        span = p.span(c)
        if not (120 <= local_cut <= span - 120):
            return self.status(tr("请将播放头放在片段中间位置再切分"))
        left_notes = []
        right_notes = []
        for n in c.notes:
            if n.end <= local_cut:
                left_notes.append(n)
            elif n.tick >= local_cut:
                right_notes.append(replace(n, tick=n.tick - local_cut))
            else:
                left_notes.append(replace(n, length=local_cut - n.tick))
                right_notes.append(
                    replace(n, tick=0, length=n.end - local_cut, slur=False)
                )
        step_cut = local_cut // PITCH_STEP
        left_curve = [[s, m] for s, m in c.pitch_curve if s < step_cut]
        right_curve = [[s - step_cut, m] for s, m in c.pitch_curve if s >= step_cut]
        frame_cut = round(local_cut * 50 / (8 * (c.source_bpm or p.bpm)))
        right_take = c.original_take[frame_cut:]
        c.original_take = c.original_take[:frame_cut]
        right_source = c.source_f0[frame_cut:]
        c.source_f0 = c.source_f0[:frame_cut]
        c.notes = left_notes
        c.tail_ticks = local_cut - max((n.end for n in left_notes), default=0)
        c.pitch_curve = left_curve
        right_clip = Clip(
            c.name + tr(" · 后段"),
            c.start + local_cut,
            notes=right_notes,
            tail_ticks=max(0, span - local_cut - max((n.end for n in right_notes), default=0)),
            pitch_curve=right_curve, pitch_mode=c.pitch_mode,
            source_f0=right_source, source_bpm=c.source_bpm, original_take=right_take, use_source=c.use_source,
            muted=c.muted,
        )
        idx = t.clips.index(c)
        t.clips.insert(idx + 1, right_clip)
        self.commit(p, (t.id, right_clip.id))
        self.status(tr("已切分 MIDI 片段"))

    def rename_track(self):
        t, _ = self.pair()
        s, ok = QInputDialog.getText(self, tr("重命名轨道"), tr("轨道名"), text=t.name)
        if ok and s.strip():
            self.set_track(t.id, "name", s.strip())

    def volume(self):
        t, _ = self.pair()
        val, ok = QInputDialog.getInt(
            self, t.name, tr("轨道音量 (%)"), round(100 * t.gain), 0, 200
        )
        if ok:
            self.set_track(t.id, "gain", val / 100)

    def remove_track(self):
        p = deepcopy(self.project)
        t, _ = p.find(*self.target)
        if self.take and t.id == self.take["track"]:
            return self.status(tr("请先结束本轨录音"))
        p.tracks.remove(t)
        if not p.tracks:
            p.tracks.append(Track("midi", tr("主唱")))
        self.commit(p, (p.tracks[0].id, next((c.id for c in p.tracks[0].clips), None)))

    def remove_clip(self):
        p = deepcopy(self.project)
        t, c = p.find(*self.target)
        if c:
            ids = self.clip_ids or {c.id}
            for row in p.tracks:
                row.clips = [item for item in row.clips if item.id not in ids]
            self.commit(p, (t.id, next((x.id for x in t.clips), None)))

    def mute_clip(self):
        p = deepcopy(self.project)
        t, c = p.find(*self.target)
        if c:
            muted = not c.muted
            ids = self.clip_ids or {c.id}
            for row in p.tracks:
                for item in row.clips:
                    if item.id in ids:
                        item.muted = muted
            self.commit(p, keep_playing=True)

    def move_to_cursor(self):
        if self.target[1]:
            self.move_clip(*self.target, self.song_tick)

    def undo(self, redo):
        if not self.flush_fx():
            return
        if self.take:
            return self.status(tr("请先完成录音"))
        self.roll.commit_inline_lyric()
        src, dst = (self.future, self.history) if redo else (self.history, self.future)
        if src:
            dst.append((self.project, self.target))
            self.apply_project(*src.pop())

    saving = False

    def confirm_leave(self):
        if self.saving:
            return False
        if not self.flush_fx():
            return False
        if self.take:
            self.status(tr("请先结束本轨录音"))
            return False
        if not self.project or self.project.data() == self.saved:
            return True
        choice = QMessageBox.question(
            self,
            tr("保存工程"),
            tr("要保存当前多轨工程吗？"),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        return choice == QMessageBox.Discard or (
            choice == QMessageBox.Save and self.save()
        )

    def load_project(self, p, path=None, clean=False, confirm=True):
        p.validate()
        if confirm and not self.confirm_leave():
            return False
        if not self.worker.resident or (
            self.worker.busy and self.job and self.job[0] != "preload"
        ):
            # Drop project-specific work but preserve a compatible warm worker.
            self.cancel(keep_idle=True)
        if self.marquee:
            self.marquee.finish(cancel=True)
        self.discard_fx()
        self.fx_expanded.clear()
        self.track_heights.clear()
        self.invalidate_audio()
        self.insert_cache = InsertCache()
        self.edit_fx_tid = self.cached_chain = None
        self.clear_group()
        self.finder.reset()
        self._media_cache = {}
        self._draft_session = identity()
        self.project = p
        self.clipboard_clip = None
        self.file = path
        t = p.tracks[0]
        self.target = (t.id, t.clips[0].id if t.clips else None)
        self.song_tick = 0
        self.saved = p.data() if path or clean else {}
        self.history = []
        self.future = []
        self.renders = {}
        self.render_recipes = {}
        self.render_f0 = {}
        for track in p.tracks:
            for clip in track.clips:
                sig = render_key(p.score(track, clip))
                if (
                    clip.render_path
                    and Path(clip.render_path).is_file()
                    and clip.signature == sig
                ):
                    self.renders[clip.signature] = clip.render_path
                    if isinstance(clip.render_recipe, str) and clip.render_recipe:
                        self.render_recipes[clip.signature] = clip.render_recipe
                if clip.baseline_f0 and clip.baseline_key == render_key(p.score(track, clip).midi_only()):
                    self.render_f0[clip.baseline_key] = clip.baseline_f0
                if clip.signature == sig and clip.render_f0 and sig not in self.render_f0:
                    self.render_f0[sig] = clip.render_f0
        self.rev += 1
        self.auto_save.stop()
        self.roll.selection.clear()
        self._row_signature = None
        self.refresh()
        self.roll.center_pitch()
        if path:
            self.warm_timer.start(350)
        return True

    def new(self):
        p = Project.migrate(Score())
        p.tracks.append(Track("vocal", tr("录音")))
        self.load_project(p, clean=True)

    def load_score(self, s, path=None):
        self.load_project(Project.migrate(s), path, clean=s == demo() or s == Score())

    def open(self):
        path = QFileDialog.getOpenFileName(
            self, tr("打开工程"), "", tr("Loxi 工程 (*.sxstudio)")
        )[0]
        if path:
            self.open_project_file(path)

    def open_project_file(self, path, *, reuse=False):
        """Open a document, keeping the current session on invalid input or cancel."""
        path = Path(path)
        if self.take:
            self.status(tr("请先结束本轨录音"))
            return False
        try:
            if not path.is_file():
                raise ValueError(tr("文件不存在或尚未下载到本机"))
            if reuse and self.file and Path(self.file).resolve() == path.resolve():
                return True
            # Reject a malformed document before asking to leave. Saving in
            # that prompt can replace the very file we just validated.
            before = project_store.stamp(path)
            project = Project.open(path)
            self.roll.commit_inline_lyric()
            if not self.confirm_leave():
                return False
            if project_store.stamp(path) != before:
                project = Project.open(path)
            return self.load_project(project, str(path.absolute()), confirm=False)
        except Exception as exc:
            self.warn(tr("无法打开工程「{}」：{}").format(path.name, exc))
            return False

    def save(self, as_new=False):
        if self.saving or not self.flush_fx():
            return False
        self.roll.commit_inline_lyric()
        naming = as_new or not self.file
        path = None if naming else self.file
        if not path:
            path = QFileDialog.getSaveFileName(
                self,
                tr("保存多轨工程"),
                self.project.title + ".sxstudio",
                tr("Loxi 工程 (*.sxstudio)"),
            )[0]
        if not path:
            return False
        try:
            project = deepcopy(self.project)
            revision = self.rev
            if naming:
                if Path(path).suffix.lower() != ".sxstudio":
                    path = str(path) + ".sxstudio"
                    # The file picker only checked the name without the suffix.
                    if Path(path).exists() and QMessageBox.question(
                        self, tr("保存工程"), tr("工程「{}」已存在，是否覆盖？").format(Path(path).name),
                        QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
                    ) != QMessageBox.Yes:
                        return False
                project.title = Path(path).stem
            self.saving = True
            try:
                links = save_snapshot(self, project, path, self._media_cache)
            finally:
                self.saving = False
            # Keep changes delivered by timers or a worker during the copy dirty.
            for stack in (self.history, self.future):
                for item, _ in stack:
                    project_store.relink(item, links)
                    if naming:
                        item.title = project.title
            project_store.relink(self.project, links)
            for key, value in self.renders.items():
                self.renders[key] = links.get(value, value)
            if naming:
                self.project.title = project.title
            self.file = path
            self.saved = project.data()
            if revision == self.rev and self.saved == self.project.data():
                self.auto_save.stop()
            self.refresh()
            self.status(tr("已保存工程与素材 ") + str(path))
            return self.saved == self.project.data()
        except InterruptedError:
            self.status(tr("已取消保存"))
            return False
        except Exception as exc:
            self.warn(exc)
            return False

    def recover_write(self):
        try:
            if self.project.data() != self.saved:
                project_store.write_draft(home(), self.project.data(), self._draft_session)
        except OSError as exc:
            self.status(str(exc))

    def draft_history(self):
        from datetime import datetime
        try:
            paths = project_store.drafts(home())
            labels = []
            for path in paths:
                when = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                try:
                    title = json.loads(path.read_bytes()).get("title", "")
                except (ValueError, AttributeError):
                    title = "?"
                labels.append(f"{len(labels) + 1}. {when}    {title}")
            if not labels:
                self.status(tr("暂无历史草稿"))
                return
            label, ok = QInputDialog.getItem(self, tr("历史草稿"), tr("选择草稿"), labels, 0, False)
            if ok:
                self.recover(paths[labels.index(label)])
        except OSError as exc:
            self.warn(exc)

    def recover(self, path=None):
        try:
            self.load_project(
                Project.decode(
                    json.loads((path or home() / "recovery.json").read_text(encoding="utf8"))
                )
            )
        except Exception as exc:
            self.warn(exc)

    def finish_shutdown(self):
        if self.library_panel.tasks:
            QTimer.singleShot(200, self.finish_shutdown)
        else:
            self.close()

    def closeEvent(self, event):
        if not self.closing_after_install and not self.confirm_close():
            event.ignore()
            return
        panel = getattr(self, "library_panel", None)
        if panel and not panel.shutdown():
            event.ignore()
            self.status(tr("正在停止后台安装…"))
            self.closing_after_install = True
            self.setEnabled(False)
            QTimer.singleShot(200, self.finish_shutdown)
            return
        if panel:
            panel.close()
        if self.marquee:
            self.marquee.finish(cancel=True)
        self.midi.close()
        self.discard_fx()
        self.auto_save.stop()
        if self.project.data() != self.saved:
            self.recover_write()
        self.cancel()
        self.stop()
        self.insert_cache = InsertCache()
        self.previews.close()
        event.accept()

    def append_audio(self):
        t, _ = self.pair()
        self.import_audio(t.kind, existing=True)

    def import_audio(self, kind, existing=False):
        path = self.audio_file(tr("选择音频片段"))
        if path:
            try:
                self.add_audio_path(path, kind, self.target[0] if existing else None)
            except Exception as exc:
                self.warn(exc)

    def insert_take(self, project, track, clip):
        track.clips.append(clip)
        if not self.commit(project, (track.id, clip.id)):
            return False
        # Delete follows keyboard focus. Do not leave it on the track name
        # or the record button after selecting a newly recorded region.
        row = next(r for r in self._track_rows if r["id"] == track.id)
        row["lane"].setFocus(Qt.OtherFocusReason)
        return True

    def add_audio_path(self, path, kind, tid=None, start=None, name=None):
        p = deepcopy(self.project)
        c = Clip.wave(
            name or Path(path).stem, path, self.song_tick if start is None else start
        )
        if tid:
            t = p.find(tid)[0]
        else:
            t = Track(kind, c.name)
            p.tracks.append(t)
        return self.insert_take(p, t, c)

    def clock_update(self):
        if not self.project:
            return super().clock_update()
        t = round(self.song_tick)
        sec = self.score.seconds(self.song_tick)
        self.clock.setText(
            f"{t // (self.project.meter * 480) + 1:03} · {t // 480 % self.project.meter + 1}"
        )
        self.clock_time.setText(f"{int(sec) // 60:02}:{sec % 60:05.2f}")

    def advance(self):
        if not self.project:
            return super().advance()
        if self.player.error:
            error = self.player.error
            self.stop()
            return self.status(error)
        try:
            elapsed = self.player.playback_time(time.monotonic() - self.started)
        except Exception as exc:
            self.stop()
            self.status(tr("音频输出异常，播放已停止。") + " " + str(exc))
            return
        cur_tick = round(elapsed * self.project.bpm * PPQ / 60.0)
        if self.loop.isChecked() and self.project.loop_end > self.project.loop_start:
            end_sec = self.score.seconds(self.project.loop_end)
            if elapsed >= end_sec:
                self.seek(self.project.loop_start)
                return
        if elapsed >= self.play_end:
            self.stop()
            if self.statusBar().currentMessage() == tr("已暂停"):
                self.status(tr("播放结束"))
            start_pos = (
                self.project.loop_start
                if (self.loop.isChecked() and self.project.loop_end > self.project.loop_start)
                else 0
            )
            self.seek(start_pos)
            if self.loop.isChecked():
                self.play()
        else:
            self.set_cursor(cur_tick, follow=self.follow_playhead)

    def seek(self, t):
        # The worker prepares the whole timeline. Pick up the latest playhead
        # when it completes instead of cancelling a cold start on every seek.
        if self.preparing or self.warming or self.warm_timer.isActive():
            self.follow_playhead = True
            self.set_cursor(t, True)
            return
        super().seek(t)

    def set_cursor(self, t, follow=False):
        if self.project:
            self.song_tick = max(0, t)
            c = self.pair()[1]
            t = max(0, t - (c.start if c else 0))
        super().set_cursor(t, follow)
        for lane in self.lanes:
            lane.move_playhead(self.song_tick)
        if hasattr(self, "audio_canvas") and self.pages.currentIndex() == 1:
            self.audio_canvas.cursor_tick = self.song_tick
            self.audio_canvas.update()

    def playback_loop(self, signal):
        if not self.project or not self.loop.isChecked() or not len(signal):
            return None
        a, b = self.project.loop_start, self.project.loop_end
        if b > a:
            left, right = (round(self.score.seconds(t) * audio.RATE) for t in (a, b))
            if left < min(right, len(signal)):
                return max(0, left), min(right, len(signal))
        return 0, len(signal)

    @Slot(int, int, int)
    def mix_progress(self, token, done, total):
        if token == self.play_token and (self.preparing or self.warming):
            label = tr("准备中…") if self.preparing else tr("▶  播放")
            self.play_btn.setText(label + f" {done}/{total}")

    def audio_ready(self, token, y, error):
        if token != self.play_token:
            return
        self.mix_cancel = None
        warm_only = self.warming
        self.warming = False
        if warm_only:
            self.play_btn.setText(tr("▶  播放"))
            if error:
                # Speculation must never bypass a missing insert. Play will retry
                # normally and report any error with the correct track name.
                if self.fx_panel:
                    self.fx_panel.retire_if_hidden()
                return
        if error and self.fx_panel:
            self.fx_panel.retire_if_hidden()
        # The user can move a fader while the worker is preparing the buses.
        master = isinstance(y, tuple) and isinstance(y[0], audio.PlaybackMix)
        bus = (y[0] if master else y[1]) if isinstance(y, tuple) else y
        if isinstance(bus, audio.PlaybackMix):
            for row, track in zip(self._track_rows, self.project.tracks):
                edits = {key: row[k].sliderPosition() / 100
                         for k, key in (("vol", "gain"), ("pan", "pan"))
                         if row[k].isSliderDown()}
                bus.gains[track.id] = (replace(track, **edits) if edits else track).fader()
        if isinstance(y, tuple) and self.fx_panel:
            if not master:
                y = (y[0], bus, bus.gains[self.fx_panel.tid])
            self.preparing = False
            self.fx_panel.buffers = y
            self.fx_panel.monitor.prepare(y)
            if warm_only:
                self.fx_panel.retire_if_hidden()
            else:
                self.fx_panel.resume()
            return
        if warm_only:
            self.signal_cache = y
            return
        # The transport uses project time even when the roll displays a later clip.
        local = self.roll.cursor_tick
        self.roll.cursor_tick = self.song_tick
        try:
            super().audio_ready(token, y, error)
        finally:
            self.roll.cursor_tick = local
        if token != self.play_token or error:
            return
        if len(y):
            if self.playing:
                self.status(tr("未合成片段暂用钢琴试听") if self.missing() else tr("正在播放"))
            return
        end = max(
            (
                clip.start + self.project.span(clip)
                for track in self.project.tracks
                for clip in track.clips
                if clip.notes or clip.path
            ),
            default=0,
        )
        if not end:
            self.status(tr("工程中还没有可播放的片段"))
            return
        self.play_end = self.score.seconds(end)
        if self.song_tick >= end:
            self.set_cursor(0, True)
        self.started = time.monotonic() - self.score.seconds(self.song_tick)
        self.playing = True
        self.play_btn.setText(tr("Ⅱ  暂停"))
        self.timer.start()
        track, clip = self.pair()
        if clip and clip.muted and not track.mute and (
            track.solo or not any(t.solo for t in self.project.tracks)
        ):
            self.status(tr("当前无可听片段。「{}」已静音，可点「恢复片段声音」。").format(clip.name))
        else:
            self.status(tr("当前无可听片段。请检查轨道的静音（M）、独奏（S）和片段静音。"))

    def missing(self):
        return [
            (t, c)
            for t, c in self.project.audible()
            if t.kind == "midi" and t.monitor == "voice"
            and c.notes
            and not render_file(self.renders, self.project.score(t, c))
        ]

    def warm_playback(self):
        # Use the ordinary transport worker. A click while it is running promotes
        # that same job, including its live master, without a second set of hosts.
        if (self.take or self.exporting or self.signal_cache is not None
                or (self.fx_panel and (not self.fx_panel.transport or self.fx_panel.buffers is not None))
                or self.playing or self.preparing or self.warming or self.waiting_for_vocal
                or (self.worker.busy and not (self.job and self.job[0] == "preload"))
                or not fx.available()):
            return
        active = [(t, c) for t, c in self.project.audible() if c.notes or c.path]
        master = self.project.has_master_fx()
        if not active or not (master or any(e["enabled"] for t, _ in active for e in t.effects)):
            return
        # Don't speculatively decode an unbounded session or synthesize missing takes.
        frames = sum(self.project.span(c) for _, c in active) * 60 * audio.RATE / (self.project.bpm * PPQ)
        if frames * 8 > self.insert_cache.budget or (self.live.isChecked() and self.missing()):
            return
        self.transport_rack()
        if self.fx_panel:
            try:
                self.fx_panel.ensure_rack()
            except Exception:
                self.fx_panel.retire_if_hidden()
                return
        self.warming = True
        QThreadPool.globalInstance().start(PrepareMix(self))

    def play(self):
        self.warm_timer.stop()
        if self.take:
            return self.end_record()
        if self.playing or self.preparing or self.waiting_for_vocal:
            self.stop()
            if self.statusBar().currentMessage() != tr("已暂停"):
                self.status(tr("已暂停"))
            return
        self.roll.commit_inline_lyric()
        self.stop_reference()
        self.follow_playhead = True
        if (
            self.loop.isChecked()
            and self.project.loop_end > self.project.loop_start
            and not (self.project.loop_start <= self.song_tick < self.project.loop_end)
        ):
            self.set_cursor(self.project.loop_start, True)
        if self.live.isChecked() and self.missing():
            if self.warming:
                self.stop()
            self.wait_for_vocal()
            self.live_render()
            return
        if self.warming:
            self.warming = False
            self.preparing = True
            self.play_btn.setText(tr("准备中…"))
            return
        self.transport_rack()
        live_track = self.live_track()
        if live_track and self.fx_panel.buffers is not None:
            self.fx_panel.resume()
            return
        if not live_track and self.signal_cache is not None:
            self.audio_ready(self.play_token, self.signal_cache, "")
            return
        if live_track and self.fx_panel.transport:
            # Launch the live track and master while preparing the other tracks.
            try:
                self.fx_panel.ensure_rack()
            except Exception as exc:
                self.fx_panel.playback_error(str(exc))
                return
        self.preparing = True
        self.play_btn.setText(tr("准备中…"))
        QThreadPool.globalInstance().start(PrepareMix(self))

    def toggle_live(self, enabled):
        if not enabled and self.waiting_for_vocal:
            self.stop()
        self.schedule_live()

    def schedule_live(self):
        self.auto_timer.stop()
        self.live_due = bool(not self.exporting and self.project and self.live.isChecked() and self.missing())
        if self.live_due and not self.worker.busy and not self.take and not self.prompt_task:
            self.auto_timer.start()

    def live_render(self):
        if not self.exporting and self.project and self.live.isChecked() and not self.worker.busy:
            pending = self.missing()
            if pending:
                self.submit_svs(*pending[0], automatic=True)

    def synthesize(self, checked=False, quiet=False):
        self.roll.commit_inline_lyric()
        t, c = self.pair()
        if t.kind == "midi" and c and c.notes:
            self.submit_svs(t, c, automatic=quiet)
        else:
            self.status(tr("请先选中有音符的 MIDI 片段"))

    def render_recipe(self, params=None):
        if params is None:
            params = runtime.singer_options(self.settings, "svs", render=True)
        if not params.get("steps"):
            return ""
        distilled = params.get("meanflow")
        if distilled is None:
            distilled = runtime.meanflow("svs", self.settings["paths"])
        family = "mf" if distilled else "cfm"
        return f"{family}:{params['steps']}:{params.get('cfg', 0):g}"

    def final_renders(self):
        # A saved take without provenance must remain exportable offline.
        recipe = self.render_recipe()
        return {k: path for k, path in self.renders.items()
                if not self.render_recipes.get(k) or self.render_recipes[k] == recipe}

    def bounce(self):
        self.roll.commit_inline_lyric()
        t, c = self.pair()
        if not c or not c.notes:
            return
        path = render_file(self.final_renders(), self.project.score(t, c))
        if path:
            try:
                path = self.previews.keep(path)
            except OSError as exc:
                self.warn(exc)
                return
            self.derive(
                t,
                c,
                [
                    Track(
                        "vocal", t.name + tr(" · 渲染"), [Clip.wave(c.name, path, c.start)]
                    )
                ],
            )
        else:
            self.submit_svs(t, c, bounce=True)

    def submit_svs(self, t, c, automatic=False, bounce=False, flow=None):
        if self.worker.busy or self.take:
            self.status(tr("当前任务或录音完成后可继续"))
            return
        if self.finder.block_invalid(t, c, automatic):
            return
        # Reference transcription and pitch preparation belong to one user request.
        flow = flow or runtime.singer_options(self.settings, "svs", render=bounce or self.exporting)
        s = self.project.score(t, c)
        ref = t.reference or str(presets.DEFAULT)
        ann = t.annotation or (
            "" if t.reference else str(presets.DEFAULT.with_suffix(".json"))
        )
        try:
            if not ann:
                self.launch(
                    "transcribe",
                    LOCAL_MODELS["transcribe"],
                    source=ref,
                    for_reference=True,
                    automatic=automatic,
                    svs_flow=flow,
                )
            else:
                frames = self.clip_ai_f0(t, c) if s.control != "score" else []
                prepare_base = s.control != "score" and not frames
                target = s.midi_only() if prepare_base else s
                self.launch(
                    "svs",
                    ["svs"],
                    output=None if bounce and not prepare_base else self.previews.output(),
                    reference=ref,
                    annotation=ann,
                    segments=segments(target, ai_f0=frames),
                    control=target.control, for_pitch_base=prepare_base,
                    **flow,
                    duration_ms=round(1000 * s.seconds(s.end)),
                    automatic=automatic,
                )
            self.pending = (t.id, c.id, render_key(s), bounce)
            if not bounce and self.target[0] == t.id:
                self.preload_edit_rack(t)
            if ann and prepare_base:
                self.status(tr("先按 MIDI 演唱并提取 AI 音高，随后应用当前片段的曲线"))
            self.draw_tracks()
        except Exception as exc:
            self.failed(str(exc))
            if not automatic:
                self.warn(exc)

    def run_source(self, kind, keys, **params):
        t, c = self.pair()
        if not c or not c.path:
            return
        try:
            self.launch(kind, keys, source=c.path, **params)
            self.pending = (t.id, c.id, c.path, False)
            self.draw_tracks()
        except Exception as exc:
            self.warn(exc)

    def separate(self):
        self.run_source("separate", LOCAL_MODELS["separate"])

    def transcription(self):
        clip = self.pair()[1]
        language = self.transcription_language(clip.path if clip else "")
        if language:
            self.run_source(
                "transcribe", LOCAL_MODELS["english" if language == "en" else "transcribe"],
                language=language,
            )

    def convert(self):
        choices = {}
        for t in self.project.tracks:
            if t.kind == "midi":
                choices[tr("MIDI 轨 · ") + t.name] = (
                    t.reference or str(presets.DEFAULT)
                )
        for singer in voices.catalog():
            for take in singer.takes:
                choices[f"{singer.name} · {take.name}"] = str(take.path)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("SVC 音色转换"))
        dlg.setMinimumWidth(360)
        form = QFormLayout(dlg)
        singer_combo = QComboBox()
        for label, path in choices.items():
            singer_combo.addItem(label, path)
        singer_combo.addItem(tr("选择本地参考干声文件…"), "__browse__")
        shift_spin = QSpinBox()
        shift_spin.setRange(-24, 24)
        shift_spin.setValue(0)
        shift_spin.setSuffix(tr(" 半音"))
        form.addRow(tr("目标参考音色"), singer_combo)
        form.addRow(tr("音高移调"), shift_spin)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText(tr("开始转换"))
        btns.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() != QDialog.Accepted:
            return
        ref = singer_combo.currentData()
        if ref == "__browse__":
            ref = self.audio_file(tr("选择参考人声"))
        if ref:
            self.run_source(
                "svc",
                ["svc", "pitch", "whisper"],
                reference=ref,
                shift=shift_spin.value(),
            )

    def derive(self, t, c, tracks):
        p = deepcopy(self.project)
        src, clip = p.find(t.id, c.id)
        clip.muted = True
        pos = p.tracks.index(src) + 1
        for track in tracks:
            track.solo = src.solo
            track.gain = src.gain
            track.pan = src.pan
        p.tracks[pos:pos] = tracks
        focus = (
            (tracks[0].id, tracks[0].clips[0].id)
            if self.target == (t.id, c.id)
            else self.target
        )
        self.commit(p, focus)

    def update_device_label(self):
        res_tag = tr(" · 常驻显存") if self.worker.resident else ""
        self.device_label.setText(
            f"v{self.VERSION}    {self.actual_device or self.settings['device'].upper()}{res_tag}"
        )

    def refresh_hardware(self):
        now = time.monotonic()
        if now - getattr(self, "_hardware_probe", -60) >= 10:
            self._hardware_probe = now
            QThreadPool.globalInstance().start(runtime.Probe(runtime.detect, self.update_strategy))

    @Slot(object)
    def update_strategy(self, detected=None):
        if isinstance(detected, dict):
            self.hardware = detected
            self.hardware_changed.emit(detected)
            if hasattr(self, "library_panel"):
                self.library_panel.recommend(detected)
        local = runtime.plan(self.hardware, self.settings)
        self.strategy.setText(local)
        self.strategy.setToolTip(runtime.describe(self.hardware) + tr("\n本地歌声合成 · ") + local + "\n" +
                                 runtime.estimate(self.hardware, self.settings) + tr("\n点击设置推理设备"))

    def benchmark(self, parent=None):
        from .benchmark import BenchmarkDialog
        if getattr(self, "library_panel", None) and "move" in self.library_panel.tasks:
            self.status(tr("正在迁移模型，请稍后再试。"))
            return False
        if self.worker.busy or self.take:
            self.status(tr("请先完成录音或当前推理任务"))
            return False
        if getattr(self, "library_panel", None) and "runtime" in self.library_panel.tasks:
            self.status(tr("环境安装中，请在模型库查看进度。"))
            return False
        if self.worker.resident and self.worker.proc:
            self.status(tr("请先关闭本机模型常驻再评测"))
            return False
        self.auto_timer.stop()
        try:
            return BenchmarkDialog(self, parent or self).exec() == QDialog.Accepted
        finally:
            self.schedule_live()

    def device(self):
        current = getattr(self, "runtime_dialog", None)
        if current is not None:
            current.raise_()
            current.activateWindow()
            return
        self.refresh_hardware()
        dialog = self.runtime_dialog = runtime.RuntimeDialog(self)
        try:
            dialog.exec()
        finally:
            self.runtime_dialog = None
            dialog.deleteLater()

    def update_diagnostics(self, result):
        info = result["diagnostics"]
        self.actual_device = info["device"].upper()
        if self.actual_device == "CUDA" and self.hardware.get("rocm"):
            self.actual_device = "AMD ROCm"
        elapsed = result.get("elapsed", result.get("seconds", 0))
        mode = "FP16" if info.get("fp16") else "FP32"
        if info.get("mps_fp16"):
            mode = tr("FP16 混合精度")
        if info.get("precision_fallback"):
            mode += tr("（半精度已回退）")
        if not info.get("meanflow"):
            mode += f" · CFG Scale {info.get('cfg', 3):g}"
        load = tr("模型复用") if info["warm"] else tr("模型加载")
        startup = max(0, elapsed - sum(info[k] for k in ("load", "prepare", "synthesis", "pitch")))
        self.last_diagnostics = (
            tr("{} · {} · {} 步   |   输出 {} 秒\n整句缓存命中 {} / {}\n\n启动、传输及其他开销   {} 秒\n{}   {} 秒\n准备参考与分析模型   {} 秒\n歌声合成及写入   {} 秒\n提取音高   {} 秒\n\n本次任务总计   {} 秒").format(self.actual_device, mode, info['steps'], f"{info['audio_seconds']:.2f}", result['cache_hits'], info['phrases'], f'{startup:.2f}', load, f"{info['load']:.2f}", f"{info['prepare']:.2f}", f"{info['synthesis']:.2f}", f"{info['pitch']:.2f}", f'{elapsed:.2f}')
        )
        self.device_label.setToolTip(self.last_diagnostics)

    def job_progress(self, stage):
        if self.prompt_task:
            self.prompt_task.message(stage)
            return
        super().job_progress(stage)

    def result(self, r):
        preview = self.job and self.job[0] == "svs"
        try:
            self.accept_result(r)
        finally:
            if preview:
                self.previews.trim(self)

    def accept_result(self, r):
        if self.prompt_task:
            self.prompt_task.transcribed(r)
            return
        if r.get("diagnostics"):
            try:
                self.update_diagnostics(r)
            except (KeyError, TypeError, ValueError):
                r.pop("diagnostics", None)
        if self.job and self.job[0] == "preload":
            self.job = None
            self.render_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.update_ui()
            self.status(tr("{} 个模型已常驻 CUDA · 权重及张量 {} MiB").format(len(r['resident_models']), r['allocated_mib']))
            self.schedule_live()
            return
        if self.take:
            self.deferred_result = r
            return
        if not self.pending or not self.job:
            return
        tid, cid, key, bounce = self.pending
        kind, _, params = self.job
        resume = self.waiting_for_vocal
        self.job = self.pending = None
        self.cancel_btn.setEnabled(False)
        self.render_btn.setEnabled(True)
        self.render_btn.setText(tr("合成歌声"))
        try:
            t, c = self.project.find(tid, cid)
        except (StopIteration, KeyError):
            self.draw_tracks()
            self.schedule_live()
            return
        s = self.project.score(t, c)
        is_score = kind == "svs" or params.get("for_reference")
        if key != (render_key(s) if is_score else c.path):
            self.status(tr("输入已改变，已忽略旧结果"))
            self.draw_tracks()
            self.schedule_live()
            return
        try:
            if kind == "transcribe":
                slurs = r.get("slurs", [])
                notes = [
                    Note(s.ticks(a), max(1, s.ticks(b) - s.ticks(a)), pitch, word,
                         slur=i < len(slurs) and bool(slurs[i]))
                    for i,(a,b,pitch,word) in enumerate(r["notes"])
                ]
                if not notes:
                    raise ValueError(tr("未识别到音符"))
                f0_list = r.get("f0", [])
                if params.get("for_reference"):
                    meta = segments(Score(bpm=s.bpm, notes=notes))
                    if f0_list:
                        for part in meta:
                            start, end = part["time"]
                            contour = f0_list[round(start / 20):round(end / 20)]
                            part["f0"] = " ".join(f"{float(v):.1f}" for v in contour)
                    ann = Path(params["output"]) / "reference.json"
                    atomic_json(ann, meta)
                    self.set_track(tid, "annotation", str(ann))
                    if resume:
                        self.wait_for_vocal()
                    self.submit_svs(
                        *self.project.find(tid, cid),
                        automatic=params.get("automatic", False),
                        bounce=bounce, flow=params.get("svs_flow"),
                    )
                    return
                derived = Clip(
                    c.name, c.start, notes, source_f0=f0_list, source_bpm=s.bpm,
                    pitch_mode="score",
                )
                new_track = Track("midi", t.name + tr(" · 乐谱"), [derived], language=params.get("language", "zh"))
                self.derive(t, c, [new_track])
            elif kind == "svs" and params.get("for_pitch_base"):
                if not any(r.get("f0", [])):
                    raise ValueError(tr("未从 MIDI 实唱中提取到有声 F0，请检查歌词、音符或参考人声"))
                base_key = render_key(s.midi_only())
                self.renders[base_key] = r["audio"]
                self.render_recipes[base_key] = self.render_recipe(params)
                self.render_f0[base_key] = r["f0"]
                self.refresh()
                self.submit_svs(t, c, automatic=params.get("automatic", False), bounce=bounce,
                                flow=runtime.flow_options(params))
                return
            elif kind == "separate":
                self.derive(
                    t,
                    c,
                    [
                        Track(k, t.name + " · " + n, [Clip.wave(n, r[field], c.start)])
                        for k, n, field in (
                            ("vocal", tr("人声"), "audio"),
                            ("audio", tr("伴奏"), "backing"),
                        )
                    ],
                )
            elif kind == "svc" or bounce:
                if kind == "svs":
                    self.renders[key] = r["audio"]
                    self.render_recipes[key] = self.render_recipe(params)
                    if r.get("f0"):
                        self.render_f0[key] = r["f0"]
                name = t.name + (tr(" · 换声") if kind == "svc" else tr(" · 渲染"))
                self.derive(
                    t,
                    c,
                    [Track("vocal", name, [Clip.wave(c.name, r["audio"], c.start)])],
                )
            else:
                self.renders[key] = r["audio"]
                self.render_recipes[key] = self.render_recipe(params)
                if r.get("f0"):
                    self.render_f0[key] = r["f0"]
                resume = resume or self.playing or self.preparing
                self.invalidate_audio()
                if self.target[0] == tid and any(e["enabled"] for e in t.effects):
                    self.edit_fx_tid = tid
                if not resume and not self.exporting:
                    self.warm_timer.start(60)
            self.refresh()
            elapsed = r.get("elapsed", r.get("seconds", 0))
            device = f" · {self.actual_device}" if r.get("diagnostics") else ""
            message = tr("{} / {} 已完成{} · {} 秒").format(t.name, c.name, device, f'{elapsed:.1f}')
            if r.get("fallback_device") == "cpu":
                message += tr(" · 显存不足，已用 CPU")
            elif (r.get("diagnostics") or r).get("precision_fallback"):
                message += tr("（半精度已回退）")
            elif kind == "svc" and r.get("mps_fp16"):
                message += " · MPS · " + tr("FP16 混合精度")
            self.status(message)
            if resume:
                self.waiting_for_vocal = False
                self.play()
        except Exception as exc:
            self.failed(str(exc))

    def failed(self, msg):
        if self.prompt_task:
            self.prompt_task.finish_job(msg)
            return
        self.pending = None
        self.live_due = False
        super().failed(msg)
        self.previews.trim(self)
        self.update_ui()
        self.draw_tracks()

    def cancel(self, *, keep_idle=False):
        self.deferred_result = None
        self.pending = None
        super().cancel(keep_idle=keep_idle)
        self.previews.trim(self)
        if self.project:
            self.draw_tracks()

    def prepare_mix(self, project, *args, **kwargs):
        if not project.has_master_fx() and not any(effect["enabled"] for t in project.tracks for effect in t.effects):
            return mixdown(project, *args, **kwargs)
        # Keep the UI responsive while an external host renders the guide or WAV.
        from PySide6.QtWidgets import QProgressDialog
        progress = QProgressDialog(tr("正在处理轨道效果…"), "", 0, 0, self)
        progress.setWindowTitle(tr("混音"))
        progress.setCancelButton(None)
        progress.setWindowFlag(Qt.WindowCloseButtonHint, False)
        progress.setMinimumDuration(0)
        result = []

        def done(value):
            result.append(value)
            progress.accept()

        task = runtime.Probe(lambda: mixdown(project, *args, **kwargs), done)
        QThreadPool.globalInstance().start(task)
        while not result:
            progress.exec()
        progress.deleteLater()
        if isinstance(result[0], str):
            raise ValueError(result[0])
        return result[0]

    def export_audio(self, scope="mix"):
        if self.exporting or self.take or self.worker.busy or self.prompt_task:
            self.status(tr("当前任务或录音完成后可继续"))
            return
        self.roll.commit_inline_lyric()
        if not self.flush_fx():
            return
        self.stop()
        self.exporting = True
        resume_auto = self.auto_timer.isActive()
        self.auto_timer.stop()
        dialog = ExportDialog(self, scope)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            path = dialog.destination()
            if not path:
                return
            resume_auto = False
            progress = ExportProgress(self, dialog.options(), path)
            try:
                if progress.run():
                    self.status(tr("导出") + " · " + str(path))
                else:
                    self.status(tr("已取消导出"))
            finally:
                progress.deleteLater()
        except Exception as exc:
            self.warn(exc)
        finally:
            dialog.deleteLater()
            self.exporting = False
            if resume_auto:
                self.schedule_live()

    def audio_devices(self):
        from . import recording
        recording.configure(self)

    def toggle_record(self):
        if self.take:
            self.end_record()
        else:
            self.record(self.target[0])

    def record(self, tid):
        if self.take:
            if self.take["track"] == tid:
                self.end_record()
            return
        if not self.flush_fx():
            return
        self.discard_fx()
        t, _ = self.project.find(tid)
        is_midi = t.kind == "midi"
        try:
            from . import recording

            root = home() / "recordings"
            root.mkdir(parents=True, exist_ok=True)
            take_id = identity()
            path = root / (take_id + ".wav")
            device = None
            if is_midi:
                self.capture = MidiTake(self)
                if not self.capture.choose():
                    self.capture.close()
                    self.capture = None
                    return
            else:
                self.player.init()
                device = self.settings.get("audio_input", "")
                if device and device not in recording.devices():
                    raise ValueError(tr("录音设备已断开，请在「设置 → 音频设备」中重新选择"))
            self.stop()
            self.auto_timer.stop()
            self.guide = self.prepare_mix(
                self.project, self.renders, None, True,
                self.metronome_chk.isChecked(),
                self.render_f0,
            )
            self.take = dict(
                id=take_id,
                midi=is_midi,
                track=tid,
                start=self.song_tick,
                path=str(path),
                envelope=recording.Envelope(),
                started=None,
                stopping=False,
            )
            self.play_btn.setText(tr("■ 停止"))
            QApplication.instance().installEventFilter(self.stop_recording_key)
            if is_midi:
                self.record_started()
                self.take["performance"] = self.capture
                self.capture.start(self.project.score(t))
                self.status(
                    tr("正在录入 ") + t.name + " · " + (self.midi.name or tr("A–K 演奏，Z / X 切换八度")) + tr(" · 空格 / * 停止")
                )
            else:
                self.capture = recording.Capture(device, path)
                self.take["envelope"] = self.capture.envelope
                self.record_started()
            self.rec_timer.start()
            self.draw_tracks()
        except Exception as exc:
            self.abort_record(str(exc))

    def record_started(self):
        self.take["started"] = time.monotonic()
        self.player.stop()
        start = self.score.seconds(self.take["start"])
        if len(self.guide) > round(start * audio.RATE):
            self.player.play(self.guide, start)
        self.status(
            tr("正在录入「")
            + self.project.find(self.take["track"])[0].name
            + tr("」 · 按空格、* 或点击本轨停止")
        )

    def end_record(self):
        take = self.take
        if take["stopping"]:
            return
        take["stopping"] = True
        self.player.stop()
        if take["midi"]:
            self.capture.close()
            notes = self.capture.notes
            self.capture = None
            self.clear_take()
            if notes:
                p = deepcopy(self.project)
                t, _ = p.find(take["track"])
                clip = Clip(tr("演奏 ") + str(1 + len(t.clips)), take["start"], notes)
                self.insert_take(p, t, clip)
            else:
                self.status(tr("未录入音符"))
            return
        try:
            self.capture.close()
            self.capture = None
            self.finish_record()
        except Exception as exc:
            self.abort_record(str(exc))

    def record_tick(self):
        take = self.take
        if not take:
            return
        try:
            if self.capture and not take["midi"]:
                self.capture.drain()
            if take["started"] and not take["stopping"]:
                elapsed = time.monotonic() - take["started"]
                self.set_cursor(take["start"] + self.score.ticks(elapsed))
                if not take["midi"] and self.target[0] == take["track"]:
                    self.audio_title.setText(self.pair()[0].name + tr("  /  ● 正在录音"))
                    self.audio_specs.setText(tr("{} 秒  ·  按空格或 * 停止").format(f'{elapsed:.1f}'))
                    self.audio_canvas.live(take, self.project.bpm)
                if self.song_tick >= self.lanes[0].extent - self.project.meter * PPQ:
                    extent = self._arrangement_extent()
                    for lane in self.lanes:
                        lane.extent = extent
                        lane.update()
                    self._sync_arr_scrollbar()
                for lane in self.lanes[1:]:
                    if lane.track.id == take["track"]:
                        if lane.x_of(self.song_tick) >= lane.width() - 10:
                            self.arr_scroll.setValue(round(self.song_tick * lane.scale() - lane.width() * .7))
                        lane.update()
                        break
                if self.score.seconds(self.song_tick) >= 1199:
                    self.end_record()
        except Exception as exc:
            self.abort_record(str(exc))

    def clear_take(self):
        QApplication.instance().removeEventFilter(self.stop_recording_key)
        self.play_btn.setText(tr("▶  播放"))
        self.rec_timer.stop()
        self.player.stop()
        self.guide = None
        self.take = None
        self.update_ui()
        self.draw_tracks()
        if self.deferred_result is not None:
            result, self.deferred_result = self.deferred_result, None
            QTimer.singleShot(0, lambda: self.result(result))

    def finish_record(self):
        take = self.take
        self.clear_take()
        if self.add_audio_path(
            take["path"],
            "vocal",
            take["track"],
            take["start"],
            tr("录音 ") + str(1 + len(self.project.find(take["track"])[0].clips)),
        ):
            self.status(tr("录音已加入目标轨道"))

    def abort_record(self, message):
        if self.capture:
            self.capture.close()
            self.capture = None
        if self.take:
            self.clear_take()
        self.status(message)
