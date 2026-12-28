import zipfile
import json
import os
import shutil
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import soundfile as sf
from PySide6.QtCore import QLockFile, Qt, QTimer, Signal, QRunnable, QThreadPool, QObject
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .files import new_file
from . import __version__, audio, diagnostics, presets
from .jobs import Worker
from .prompt_view import PromptWave
from . import runtime
from .library import Library
from .models import LOCAL_MODELS, home, inference_python, model_files
from .pitch import CONTINUATIONS, apply_lyrics_to_notes, tokenize_lyrics
from .roll import Overview, Roll, pitch_name
from .score import (
    PPQ,
    LANGUAGES,
    Note,
    Score,
    archive_midis,
    atomic_json,
    demo,
    export_midi,
    explicit_phone,
    import_midi,
    phone_for,
    segments,
)
from .i18n import tr


def button(text, cb, role=""):
    b = QPushButton(text)
    b.clicked.connect(cb)
    if role:
        b.setObjectName(role)
    return b


def block(name):
    w = QFrame(objectName=name)
    l = QVBoxLayout(w)
    l.setSpacing(10)
    l.setContentsMargins(16, 16, 16, 16)
    return w, l


class AudioSignals(QObject):
    ready = Signal(int, object, str)
    inserts = Signal(int, int, int)


class PrepareAudio(QRunnable):
    def __init__(self, token, s, render, backing, signals):
        super().__init__()
        self.args = (s, render, backing)
        self.signals = signals
        self.token = token

    def run(self):
        try:
            self.signals.ready.emit(self.token, audio.soundtrack(*self.args), "")
        except Exception as exc:
            self.signals.ready.emit(self.token, None, str(exc))


class Window(QMainWindow):
    VERSION = __version__

    def __init__(self):
        super().__init__()
        home().mkdir(parents=True, exist_ok=True)
        self.settings = {
            "paths": {},
            "python": "",
            "device": "auto",
        }
        self.backed_up_settings = False
        for name in ("settings.json", "settings.previous.json"):
            try:
                data = json.loads((home() / name).read_text(encoding="utf8"))
                if isinstance(data, dict):
                    self.settings.update(data)
                    break
            except FileNotFoundError:
                break  # A deliberately removed settings file means a fresh profile.
            except (OSError, ValueError):
                continue
        self.last_settings = deepcopy(self.settings)
        runtime.profiles.migrate(self.settings)
        self.hardware = {}
        self.score = demo()
        self.file = None
        self.saved = self.score.data()
        self.history = []
        self.future = []
        self.rev = 0
        self.render = ""
        self.render_rev = -1
        self.last_diagnostics = ""
        self.job = None
        self.live_due = False
        self.waiting_for_vocal = False
        self.guard = False
        self.playing = False
        self.follow_playhead = True
        self.preparing = False
        self.play_token = 0
        self.signal_cache = None
        self.signals = AudioSignals()
        self.signals.ready.connect(self.audio_ready)
        audio.Player.output = self.settings.get("audio_output", "")
        self.player = audio.Player()
        self.progress_timer = QTimer(self, singleShot=True, interval=2000)
        self.progress_timer.timeout.connect(self.restore_progress)
        self.last_progress = (None, "")
        self.worker = Worker()
        self.worker.progress.connect(self.job_progress)
        self.worker.finished.connect(self.result)
        self.worker.failed.connect(self.failed)
        self.auto_timer = QTimer(self, singleShot=True, interval=900)
        self.auto_timer.timeout.connect(self.live_render)
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.advance)
        self.auto_save = QTimer(self, singleShot=True, interval=400)
        self.auto_save.timeout.connect(self.recover_write)
        self.setWindowTitle("Loxi Singer Studio")
        self.resize(1320, 790)
        self.layout_ui()
        self.actions()
        self.update_ui()
        QTimer.singleShot(0, self.roll.center_pitch)

    def layout_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)
        top = QFrame(objectName="header")
        h = QHBoxLayout(top)
        h.setContentsMargins(20, 11, 20, 11)
        h.addWidget(QLabel("Loxi", objectName="brand"))
        h.addWidget(QLabel("Singer Studio", objectName="product"))
        h.addSpacing(18)
        self.title = QLabel(objectName="project")
        h.addWidget(self.title)
        h.addStretch()
        h.addWidget(button(tr("模型库"), self.library))
        self.render_btn = button(tr("合成歌声"), self.synthesize, "accent")
        h.addWidget(self.render_btn)
        outer.addWidget(top)
        transport = QFrame(objectName="transport")
        row = QHBoxLayout(transport)
        row.setContentsMargins(20, 10, 20, 10)
        row.addWidget(button("▏◀", lambda: self.seek(0)))
        self.play_btn = button(tr("▶  播放"), self.play)
        row.addWidget(self.play_btn)
        self.loop = QCheckBox(tr("循环"))
        row.addWidget(self.loop)
        self.clock = QLabel("001 · 1", objectName="clock")
        row.addWidget(self.clock)
        self.clock_time = QLabel("00:00.00", objectName="muted")
        row.addWidget(self.clock_time)
        row.addStretch()
        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(20, 400)
        self.bpm.setDecimals(2)
        self.bpm.setKeyboardTracking(False)
        self.bpm.setSuffix(" BPM")
        self.bpm.valueChanged.connect(lambda x: self.change(bpm=x))
        row.addWidget(self.bpm)
        self.meter = QSpinBox()
        self.meter.setRange(2, 12)
        self.meter.setSuffix(" / 4")
        self.meter.valueChanged.connect(lambda x: self.change(meter=x))
        row.addWidget(self.meter)
        self.live = QCheckBox(tr("自动合成"))
        self.live.setToolTip(tr("改谱后自动合成。点播放可等人声就绪后从播放头开始听。"))
        self.live.toggled.connect(self.toggle_live)
        row.addWidget(self.live)
        outer.addWidget(transport)
        body = QHBoxLayout()
        body.setSpacing(1)
        body.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(body, 1)
        left, l = block("side")
        left.setFixedWidth(216)
        body.addWidget(left)
        l.addWidget(QLabel(tr("工程轨道"), objectName="heading"))
        l.addWidget(QLabel(tr("▎  主唱  /  Vocal"), objectName="track"))
        l.addWidget(QLabel(tr("参考音色"), objectName="muted"))
        self.voice_name = QLabel()
        self.voice_name.setWordWrap(True)
        self.preview_btn = button(tr("试听"), self.preview_reference)
        self.preview_btn.setToolTip(tr("试听当前参考人声原音"))
        l.addWidget(self.preview_btn)
        l.addWidget(self.voice_name)
        self.wave = PromptWave(self.player, self.preview_btn, compact=True)
        self.wave.error.connect(lambda msg: self.status(tr("无法试听参考音色：") + msg))
        self.reference_timer = self.wave.timer
        l.addWidget(self.wave)
        l.addWidget(button(tr("更换参考人声"), self.reference))
        self.ann_btn = button(tr("音色标注…"), self.annotation)
        l.addWidget(self.ann_btn)
        l.addSpacing(10)
        l.addWidget(QLabel(tr("伴奏  /  Backing"), objectName="heading"))
        self.back_name = QLabel()
        self.back_name.setWordWrap(True)
        l.addWidget(self.back_name)
        l.addWidget(button(tr("载入伴奏"), self.backing))
        self.mix = QCheckBox(tr("试听时混入伴奏"))
        self.mix.setChecked(True)
        self.mix.toggled.connect(self.invalidate_audio)
        l.addWidget(self.mix)
        l.addStretch()
        l.addWidget(QLabel(tr("音频工具"), objectName="muted"))
        for label, fn in [
            (tr("人声转乐谱"), self.transcription),
            (tr("分离人声与伴奏"), self.separate),
            (tr("翻唱换声"), self.convert),
        ]:
            l.addWidget(button(label, fn))
        middle = QWidget()
        center = QVBoxLayout(middle)
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(0)
        body.addWidget(middle, 1)
        toolbar = QFrame(objectName="toolbar")
        bar = QHBoxLayout(toolbar)
        bar.addWidget(QLabel(tr("钢琴卷帘"), objectName="heading"))
        self.draw = QCheckBox(tr("画音符"))
        self.draw.setToolTip(
            tr("开启后单击空拍添加音符，关闭后双击添加。拖音符右端可改时值。")
        )
        self.draw.toggled.connect(self.set_pen)
        bar.addWidget(self.draw)
        self.singing_language = QComboBox()
        for code, label in LANGUAGES.items():
            self.singing_language.addItem(label, code)
        self.singing_language.setToolTip(tr("决定乐谱歌词的默认发音。手动指定的音素优先。"))
        self.singing_language.activated.connect(
            lambda i: self.change(language=self.singing_language.itemData(i))
        )
        bar.addWidget(QLabel(tr("演唱语言")))
        bar.addWidget(self.singing_language)
        bar.addStretch()
        bar.addWidget(QLabel(tr("吸附"), objectName="muted"))
        self.snap = QComboBox()
        snap_key = "Option" if sys.platform == "darwin" else "Alt"
        self.snap.setToolTip(tr("移动或缩放音符时，按住 {} 可临时取消吸附。").format(snap_key))
        self.snap.addItems(["1/4", "1/8", "1/16", "1/32"])
        self.snap.setCurrentIndex(2)
        self.snap.currentIndexChanged.connect(self.set_snap)
        bar.addWidget(self.snap)
        for txt, factor in [("−", 0.8), ("+", 1.25)]:
            b = button(txt, lambda _, f=factor: self.zoom(f))
            b.setFixedWidth(30)
            bar.addWidget(b)
        center.addWidget(toolbar)
        self.roll = Roll(self.score)
        self.connect_roll(self.roll)
        center.addWidget(self.roll, 1)
        self.count = QLabel(objectName="summary")
        center.addWidget(self.count)
        self.overview = Overview(self.roll)
        self.overview.panned.connect(self.browse_score)
        center.addWidget(self.overview)
        right, r = block("side")
        right.setFixedWidth(210)
        body.addWidget(right)
        r.addWidget(QLabel(tr("音符属性"), objectName="heading"))
        self.pitch_label = QLabel("—", objectName="pitch")
        r.addWidget(self.pitch_label)
        self.noteinfo = QLabel(objectName="muted")
        self.noteinfo.setWordWrap(True)
        r.addWidget(self.noteinfo)
        form = QFormLayout()
        r.addLayout(form)
        self.lyric = QLineEdit()
        self.phone = QLineEdit()
        self.phone.setToolTip(
            tr("每个音符填一个读音。普通话可留空，按回车或点「应用」保存。")
        )
        self.slur = QCheckBox(tr("转音（延续前一字）"))
        self.slur.setToolTip(tr("勾选后歌词变为 -，与前一个音符共用歌词和发音"))
        self.slur.clicked.connect(self.set_continuation)
        self._slur_restore = None
        self.lyric.textChanged.connect(self.phone_placeholder)
        self.lyric.setToolTip(tr("输入 - 延续前一个字，填写新词恢复独立发音"))
        form.addRow(tr("歌词"), self.lyric)
        form.addRow(self.slur)
        form.addRow(button(tr("发音 ?"), self.phone_help), self.phone)
        self.apply_btn = button(tr("应用到音符"), self.apply_note)
        r.addWidget(self.apply_btn)
        self.lyric.returnPressed.connect(self.apply_note)
        self.phone.returnPressed.connect(self.apply_note)
        row = QHBoxLayout()
        r.addLayout(row)
        for txt, amount in [(tr("降半音"), -1), (tr("升半音"), 1)]:
            row.addWidget(button(txt, lambda _, a=amount: self.roll.transpose(a)))
        r.addStretch()
        r.addWidget(QLabel(tr("播放音源"), objectName="heading"))
        self.listen = QComboBox()
        self.listen.addItems([tr("音符试听"), tr("合成人声")])
        self.listen.currentIndexChanged.connect(self.invalidate_audio)
        r.addWidget(self.listen)
        r.addWidget(button(tr("导出音频…"), self.export_audio))
        self.cancel_btn = button(tr("取消任务"), self.cancel)
        r.addWidget(self.cancel_btn)
        self.statusBar().showMessage(tr("就绪"))
        self.device_label = QLabel()
        self.statusBar().addPermanentWidget(self.device_label)

    def connect_roll(self, roll):
        roll.hint.connect(self.status)
        roll.edited.connect(lambda notes: self.change(notes=notes))
        roll.notesMoved.connect(self.move_notes)
        roll.pitchEdited.connect(lambda curve: self.change(
            pitch_curve=curve, pitch_mode="melody" if curve else self.score.control
        ))
        roll.scoreEdited.connect(
            lambda notes, curve: self.change(notes=notes, pitch_curve=curve)
        )
        roll.seek.connect(self.seek)
        roll.selected.connect(self.inspector)
        roll.editLyric.connect(self.edit_lyric)
        roll.audition.connect(self.audition)
        roll.batchLyricsRequested.connect(self.batch_lyrics)
        roll.toolChanged.connect(self._sync_tool_ui)

    def _sync_tool_ui(self, mode):
        is_note = mode == "note"
        if self.draw.isChecked() != is_note:
            self.draw.blockSignals(True)
            self.draw.setChecked(is_note)
            self.draw.blockSignals(False)
        self.draw.setText(tr("画音符 · 单击空拍添加") if is_note else tr("画音符"))
        tips = {
            "select": tr("选择 (V) · 拖动框选或移动音符，拖边缘改时值，双击编辑歌词。"),
            "note": tr("音符 (B) · 单击或拖动空拍添加音符，拖边缘改时值。"),
            "split": tr("切分模式 (X)：点击音符将其切分为两段并自动标为延音 ⌒。"),
            "pitch": tr("画音高线 (P)：左键自由绘制连续 F0 旋律曲线，右键擦除回默认音高。"),
            "tune": tr("上下拖动音符微调音高，按住 Alt / Option 可精调，Esc 取消。"),
            "erase": tr("音高橡皮 (E)：涂抹擦除手绘 F0 音高线，恢复 AI 自然音高。"),
        }
        self.status(tips.get(mode, ""))

    def actions(self):
        menus = {}

        def action(menu, title, fn, key=None, role=QAction.MenuRole.NoRole):
            if menu not in menus:
                menus[menu] = self.menuBar().addMenu(menu)
            a = QAction(title, self)
            a.setMenuRole(role)
            if key:
                seqs = [QKeySequence(key)]
                if key == "Delete":
                    a.setAutoRepeat(False)
                    seqs.append(QKeySequence("Backspace"))
                if "Ctrl+" in key and sys.platform != "darwin":
                    seqs.append(QKeySequence(key.replace("Ctrl+", "Meta+")))
                a.setShortcuts(seqs)
            a.triggered.connect(fn)
            menus[menu].addAction(a)
            return a

        for title, fn, key in [
            (tr("新建工程"), self.new, "Ctrl+N"),
            (tr("打开工程…"), self.open, "Ctrl+O"),
            (tr("保存工程"), self.save, "Ctrl+S"),
            (tr("另存为…"), lambda: self.save(True), "Ctrl+Shift+S"),
            (tr("工程名称…"), self.rename, None),
            (tr("打开示例"), lambda: self.load_score(demo()), None),
            (tr("恢复上次草稿"), self.recover, None),
            *([(tr("历史草稿"), self.draft_history, None)] if hasattr(self, "draft_history") else []),
            (tr("导入 MIDI…"), self.midi_in, "Ctrl+I"),
        ]:
            action(tr("工程"), title, fn, key)
        if hasattr(self, "arrangement_layout"):
            from .export import SCOPES
            for scope, label in SCOPES.items():
                action(tr("导出"), label + "…",
                       lambda checked=False, key=scope: self.export_audio(key),
                       "Ctrl+Shift+E" if scope == "mix" else None)
            menus[tr("导出")].addSeparator()
        action(tr("导出"), tr("导出当前片段 MIDI…"), self.midi_out, "Ctrl+Shift+I")
        for title, fn, key in [
            (tr("撤销"), lambda: self.undo(False), "Ctrl+Z"),
            (tr("重做"), lambda: self.undo(True), "Ctrl+Shift+Z"),
            (tr("全选"), self.select_all, "Ctrl+A"),
            (tr("复制"), lambda: self.edit_selection("copy_selection"), "Ctrl+C"),
            (tr("剪切"), lambda: self.edit_selection("cut_selection"), "Ctrl+X"),
            (tr("粘贴"), lambda: self.edit_selection("paste_at_cursor"), "Ctrl+V"),
            (tr("重复一份"), lambda: self.edit_selection("duplicate_selection"), "Ctrl+D"),
            (tr("切分"), lambda: self.edit_selection("split_selected"), "Ctrl+E"),
            (tr("批量填词…"), self.batch_lyrics, "Ctrl+L"),
            (tr("添加自然颤音"), lambda: self.roll.add_vibrato(), None),
            (tr("重置选中音高线"), lambda: self.roll.reset_pitch_selection(), None),
            (tr("删除"), lambda: self.edit_selection("remove"), "Delete"),
        ]:
            action(tr("编辑"), title, fn, key)
        if hasattr(self, "finder"):
            action(tr("编辑"), tr("查找歌词或发音…"), self.finder.search, "Ctrl+F")
            action(tr("编辑"), tr("替换发音…"), self.finder.replace_search, "Ctrl+R")
            action(tr("编辑"), tr("显示或隐藏编辑区"), self.editor_toggle.click, "F4").setAutoRepeat(False)
            action(tr("编辑"), tr("全屏编辑钢琴卷帘"), self.toggle_editor, "F11")
            action(tr("编辑"), tr("定位发音问题"), self.finder.problems, "Ctrl+Shift+F")
            action(tr("编辑"), tr("下一处"), lambda: self.finder.step(1), "F3")
            action(tr("编辑"), tr("上一处"), lambda: self.finder.step(-1), "Shift+F3")
        action(tr("播放"), tr("播放 / 暂停"), self.play, "Space").setAutoRepeat(False)
        if hasattr(self, "toggle_record"):
            rec = action(tr("播放"), tr("开始 / 停止录制"), self.toggle_record, "*")
            # Some keyboard layouts report both "*" and Shift+8 for one key.
            # Register the symbol only, leaving raw Shift+8 to keyPressEvent.
            rec.setShortcuts([QKeySequence("*"), QKeySequence("Num+*")])
            rec.setAutoRepeat(False)
        action(tr("播放"), tr("回到开头"), lambda: self.seek(0), "Home")
        action(tr("播放"), tr("上一小节"), lambda: self.step_bar(-1), "[")
        action(tr("播放"), tr("下一小节"), lambda: self.step_bar(1), "]")
        action(tr("设置"), tr("关于 Loxi Singer Studio"), self.about_studio, role=QAction.MenuRole.AboutRole)
        action(tr("设置"), tr("推理设置…"), self.device, "Ctrl+,", QAction.MenuRole.PreferencesRole)
        if hasattr(self, "audio_devices"):
            action(tr("设置"), tr("音频设备…"), self.audio_devices)
        action(tr("设置"), tr("模型库…"), self.library)
        if hasattr(self, "benchmark"):
            action(tr("设置"), tr("性能评测…"), self.benchmark)
        action(tr("设置"), tr("最近合成耗时…"), self.show_diagnostics)
        action(tr("设置"), tr("诊断报告…"), lambda: diagnostics.show_report(self))
        self.settings_menu = menus[tr("设置")]
        from .i18n import add_language_menu
        add_language_menu(self)

    def about_studio(self):
        QMessageBox.about(
            self, tr("关于 Loxi Singer Studio"),
            tr("Loxi Singer Studio {}\n\n零样本歌声合成工作台\nLoxinity · Soul AI Lab").format(self.VERSION),
        )

    def show_diagnostics(self):
        QMessageBox.information(self, tr("最近合成耗时"), self.last_diagnostics or tr("完成一次歌声合成后可查看实际设备和各阶段耗时。"))

    def edit_selection(self, command):
        getattr(self.roll, command)()

    def step_bar(self, delta):
        bar = PPQ * self.score.meter
        cur = getattr(self, "song_tick", self.roll.cursor_tick)
        self.seek(max(0, (cur // bar + delta) * bar))

    def batch_lyrics(self):
        if not self.score.notes:
            self.status(tr("请先添加音符，再批量填词"))
            return
        sel = sorted(self.roll.selection)
        if len(sel) > 1:
            target_notes = [self.score.notes[i] for i in sel]
            scope_hint = tr("当前已选 {} 个音符").format(len(sel))
            start_idx = sel[0]
        else:
            start_idx = sel[0] if len(sel) == 1 else 0
            target_notes = self.score.notes[start_idx:]
            scope_hint = tr("从第 {} 个音符起（共 {} 个音符）").format(start_idx + 1, len(target_notes))
        initial = " ".join("-" if n.slur else n.lyric for n in target_notes)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("批量填词"))
        dlg.resize(500, 260)
        lay = QVBoxLayout(dlg)
        info = QLabel(
            tr("{}。中文自动按一字一音分配，英文按空格分词，输入「-」表示延续上一字（转音 ⌒）。").format(scope_hint)
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        editor = QPlainTextEdit(initial)
        lay.addWidget(editor, 1)
        counter = QLabel()
        lay.addWidget(counter)

        def refresh_count():
            toks = tokenize_lyrics(editor.toPlainText())
            counter.setText(tr("已解析 {} 个音节  /  目标范围 {} 个音符").format(len(toks), len(target_notes)))

        editor.textChanged.connect(refresh_count)
        refresh_count()
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText(tr("填入歌词"))
        btns.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() == QDialog.Accepted:
            tokens = tokenize_lyrics(editor.toPlainText())
            if tokens:
                if tokens[0] in CONTINUATIONS and start_idx == 0:
                    self.status(tr("片段首音需要歌词，无法设为转音"))
                    return
                updated = apply_lyrics_to_notes(
                    self.score.notes,
                    tokens,
                    start_index=start_idx,
                    selected_indices=sel if len(sel) > 1 else None,
                )
                self.change(notes=updated)
                self.status(tr("已批量填入 {} 个音节").format(min(len(tokens), len(target_notes))))

    def status(self, s):
        self.statusBar().showMessage(str(s))
        if self.worker.busy and self.job and self.last_progress[0] is self.job:
            self.progress_timer.start()

    def restore_progress(self):
        job, text = self.last_progress
        if self.worker.busy and job and job is self.job:
            self.statusBar().showMessage(text)

    def set_pen(self, enabled):
        self.roll.set_tool("note" if enabled else "select", emit_signal=False)
        self._sync_tool_ui(self.roll.tool)

    def set_continuation(self, checked):
        if len(self.roll.selection) != 1:
            return
        i = next(iter(self.roll.selection))
        note = self.score.notes[i]
        if checked:
            lyric = self.lyric.text().strip() or note.lyric
            phone = self.phone.text().strip() if lyric == note.lyric else ""
            self.lyric.setText("-")
            self.apply_note()
            if self.score.notes[i].slur:
                self._slur_restore = (self.score.notes[i], lyric, phone)
        else:
            lyric, phone = note.lyric, note.phone
            if self._slur_restore and self._slur_restore[0] is note:
                _, lyric, phone = self._slur_restore
            self.lyric.setText(lyric)
            self.phone.setText(phone)
            self.apply_note()
            self._slur_restore = None

    def phone_placeholder(self, lyric):
        tied = lyric.strip() in CONTINUATIONS
        self.slur.setChecked(tied)
        self.phone.setEnabled(len(self.roll.selection) == 1 and not tied)
        if tied:
            self.phone.clear()
            self.phone.setPlaceholderText(tr("转音 · 沿用前一字的发音"))
            return
        try:
            reading = (
                phone_for(Note(0, 1, 60, lyric), self.score.language) if lyric else ""
            )
        except ValueError:
            reading = ""
        self.phone.setPlaceholderText(
            tr("自动：{}（可改）").format(reading) if reading else tr("如 hang2 / en_L-AH1-V")
        )

    def phone_help(self):
        QMessageBox.information(
            self,
            tr("音符发音"),
            tr("选中一个音符，在「发音」框里改读音。改完按回车或点「应用」。\n\n"
            "普通话：一个汉字可留空，框里会显示自动读音。例如「银行」的「行」填 hang2，「行走」的「行」填 xing2。"
            "拼音末尾用 1–4 标声调，轻声用 5。「嗯」默认按 en4 演唱，也可填 en1。\n\n"
            "粤语：填带声调的粤拼，如「我」填 yue_ngo5。\n"
            "中英混唱：每个音符填一个汉字或英文单词。英文自动查词典，也可手填音素，如 love 填 en_L-AH1-V。"),
        )

    def warn(self, e):
        self.status(str(e))
        QMessageBox.warning(self, "Loxi Singer Studio", str(e))

    def settings_save(self):
        # Another launch can still be open during an upgrade or language restart.
        # Merge just this window's changes, so a stale window cannot clear new keys.
        path = home() / "settings.json"
        lock = QLockFile(str(path) + ".lock")
        if not lock.tryLock(1000):
            raise OSError(tr("设置正由另一个窗口保存，请稍后重试。"))
        try:
            original = None
            try:
                data = json.loads(path.read_text(encoding="utf8"))
                if not isinstance(data, dict):
                    raise ValueError
                original = data.copy()
            except FileNotFoundError:
                data = self.settings.copy()
            except ValueError:
                shutil.copyfile(path, path.with_name("settings.invalid.json"))
                data = self.settings.copy()
            for key in self.last_settings.keys() - self.settings.keys():
                data.pop(key, None)
            for key, value in self.settings.items():
                if key not in self.last_settings or self.last_settings[key] != value:
                    data[key] = value
            if original != data:
                # Keep a single local rollback copy. Incidental UI saves after a
                # device switch must not immediately overwrite the backup.
                changed_device = original and any(
                    original.get(k) != data.get(k) for k in ("device", "mps_fp16")
                )
                if original is not None and (not self.backed_up_settings or changed_device):
                    atomic_json(path.with_name("settings.previous.json"), original)
                    self.backed_up_settings = True
                atomic_json(path, data)
            self.last_settings = deepcopy(self.settings)
        finally:
            lock.unlock()

    def model_library(self):
        if not hasattr(self, "library_panel"):
            self.library_panel = Library(self.settings, self.settings_save, self)
            self.library_panel.changed.connect(self.library_activity)
            if hasattr(self, "update_strategy"):
                self.library_panel.installed.connect(
                    lambda: QThreadPool.globalInstance().start(runtime.Probe(runtime.detect, self.update_strategy))
                )
            self.library_panel.recommend(self.hardware)
        return self.library_panel

    def library_activity(self):
        count = len(self.library_panel.tasks)
        if hasattr(self, "library_btn"):
            self.library_btn.setText(tr("模型库") + (f" · {count}" if count else ""))

    def library(self):
        panel = self.model_library()
        panel.refresh()
        panel.showNormal()
        panel.raise_()
        panel.activateWindow()

    def device(self):
        mac = sys.platform == "darwin"
        vals = ["auto", "mps", "cpu"] if mac else ["auto", "cuda", "cpu"]
        val, ok = QInputDialog.getItem(
            self,
            tr("计算设备"),
            tr("推理设备"),
            vals,
            vals.index(self.settings["device"])
            if self.settings["device"] in vals
            else 0,
            False,
        )
        if ok:
            self.settings["device"] = val
            self.settings_save()
            self.cancel()
            self.touch()

    def set_snap(self, i):
        self.roll.snap = PPQ // (2**i)
        self.roll.viewport().update()

    def zoom(self, f):
        self.roll.zoom_at(self.roll.viewport().rect().center(), f, self.roll.height_mode)

    def update_ui(self):
        self.guard = True
        self.singing_language.setCurrentIndex(
            self.singing_language.findData(self.score.language)
        )
        self.bpm.setValue(self.score.bpm)
        self.meter.setValue(self.score.meter)
        self.guard = False
        if self.roll.score is not self.score:
            self.roll.cancel_pitch_edit()
        self.roll.score = self.score
        self.roll.selection = {
            i for i in self.roll.selection if i < len(self.score.notes)
        }
        self.roll.update_ranges()
        self.overview.update()
        self.title.setText(
            self.score.title + ("  •" if self.score.data() != self.saved else "")
        )
        self.count.setText(
            tr("乐谱总览     {} 个音符     /     {} 秒").format(len(self.score.notes), f'{self.score.seconds(self.score.end):.1f}')
        )
        ref = self.score.reference or str(presets.DEFAULT)
        label = presets.label(ref)
        self.voice_name.setTextFormat(Qt.PlainText)
        self.voice_name.setText(self.voice_name.fontMetrics().elidedText(label, Qt.ElideRight, 195))
        self.voice_name.setToolTip(label)
        if getattr(self, "wave_path", None) != ref:
            self.wave.load(ref)
            self.wave_path = ref
        annotated = self.reference_annotation()
        self.ann_btn.setText(tr("音色标注 ✓") if annotated else tr("音色标注…"))
        self.ann_btn.setToolTip(
            (tr("已配套") if annotated else tr("首次合成时自动转录"))
            + tr("。记录参考录音唱的字、读音、音高和时长。点击查看或导入。")
        )
        self.back_name.setText(Path(self.score.backing).name or tr("暂无伴奏"))
        self.cancel_btn.setEnabled(self.worker.busy)
        self.device_label.setText(
            tr("v{}    设备  ").format(self.VERSION) + self.settings["device"].upper() + "    "
        )
        self.inspector()
        self.clock_update()

    def inspector(self):
        sel = self.roll.selection
        one = len(sel) == 1
        self.slur.setEnabled(one and self.score.notes[next(iter(sel))].tick >
                             min(n.tick for n in self.score.notes))
        for w in (self.lyric, self.phone, self.apply_btn):
            w.setEnabled(one)
        if one:
            n = self.score.notes[next(iter(sel))]
            self.pitch_label.setText(pitch_name(n.pitch))
            self.noteinfo.setText(
                tr("片段第 {} 小节   ·   {} 拍").format(n.tick // (PPQ * self.score.meter) + 1, f'{n.length / PPQ:.2f}')
            )
            self.lyric.setText("-" if n.slur else n.lyric)
            self.phone_placeholder(self.lyric.text())
            self.phone.setText("" if n.slur else n.phone)
        else:
            self.pitch_label.setText(tr("{} 音").format(len(sel)) if sel else "—")
            self.noteinfo.setText(
                tr("已选择多个音符") if sel else tr("选中一个音符，编辑歌词和发音。")
            )
            self.lyric.clear()
            self.phone.clear()

    def edit_lyric(self, i):
        self.roll.selection = {i}
        self.inspector()
        self.roll.open_inline_lyric(i)

    def apply_note(self):
        if len(self.roll.selection) != 1:
            return
        i = next(iter(self.roll.selection))
        notes = list(self.score.notes)
        n = notes[i]
        ph = self.phone.text().strip()
        lyric = self.lyric.text().strip()
        if lyric in CONTINUATIONS:
            if n.tick == min(note.tick for note in notes):
                self.status(tr("片段首音需要歌词，无法设为转音"))
                self.inspector()
                return
            self.change(notes=apply_lyrics_to_notes(notes, [lyric], start_index=i))
            if not n.slur and self.score.notes[i].slur:
                self._slur_restore = (self.score.notes[i], n.lyric, n.phone)
            self.roll.setFocus()
            return
        if n.lyric != lyric and n.phone == ph:
            ph = ""
        if ph:
            try:
                ph = explicit_phone(ph, self.score.language)
            except ValueError as exc:
                self.status(exc)
                self.phone.setFocus()
                self.phone.selectAll()
                return
        notes[i] = replace(n, lyric=lyric, phone=ph, slur=False)
        self.change(notes=notes)
        self.roll.setFocus()

    def select_all(self):
        self.roll.selection = set(range(len(self.score.notes)))
        self.inspector()
        self.roll.viewport().update()

    def move_notes(self, notes, curve, move):
        from .pitch import shift_measured
        s = self.score
        frames = shift_measured(s.source_f0, s.source_bpm, s.notes, *move)
        self.change(notes=notes, pitch_curve=curve, source_f0=frames)

    def change(self, **kwargs):
        if self.guard:
            return
        try:
            new = replace(self.score, **kwargs).validate()
        except ValueError as e:
            self.status(e)
            self.update_ui()
            return
        if new == self.score:
            return
        self.history = (self.history + [self.score])[-120:]
        self.future.clear()
        self.score = new
        self.touch()

    def touch(self):
        self.rev += 1
        self.render_rev = -1
        resume = (
            self.live.isChecked()
            and self.listen.currentIndex() == 1
            and (self.waiting_for_vocal or self.playing or self.preparing)
            and bool(self.score.notes)
        )
        self.invalidate_audio()
        if not self.live.isChecked():
            self.listen.setCurrentIndex(0)
        elif resume:
            self.wait_for_vocal()
        self.auto_save.start()
        self.schedule_live()
        self.update_ui()

    def undo(self, redo):
        src, dst = (self.future, self.history) if redo else (self.history, self.future)
        if src:
            dst.append(self.score)
            self.score = src.pop()
            self.roll.selection.clear()
            self.touch()

    def rename(self):
        name, ok = QInputDialog.getText(self, tr("工程名称"), tr("名称"), text=self.score.title)
        if ok and name.strip():
            self.change(title=name.strip())

    def recover_write(self):
        try:
            atomic_json(home() / "recovery.json", self.score.data())
        except OSError as e:
            self.status(e)

    def recover(self):
        try:
            self.load_score(
                Score.decode(
                    json.loads((home() / "recovery.json").read_text(encoding="utf8"))
                )
            )
        except Exception as e:
            self.warn(e)

    def confirm_leave(self):
        if self.score.data() == self.saved:
            return True
        choice = QMessageBox.question(
            self,
            tr("保存工程"),
            tr("当前工程有改动，要先保存吗？"),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        return choice == QMessageBox.Discard or (
            choice == QMessageBox.Save and self.save()
        )

    def load_score(self, s, path=None):
        s.validate()
        if not self.confirm_leave():
            return
        self.cancel()
        self.stop()
        self.auto_save.stop()
        self.score = s
        self.file = path
        self.saved = s.data() if path or s == demo() or s == Score() else {}
        self.history = []
        self.future = []
        self.roll.selection.clear()
        self.roll.cursor_tick = 0
        self.roll.horizontalScrollBar().setValue(0)
        self.rev += 1
        self.render_rev = -1
        self.invalidate_audio()
        self.listen.setCurrentIndex(int(self.live.isChecked()))
        self.update_ui()
        self.roll.center_pitch()
        self.schedule_live()

    def new(self):
        self.load_score(Score())

    def open(self):
        path = QFileDialog.getOpenFileName(
            self, tr("打开工程"), "", tr("Loxi 工程 (*.sxstudio)")
        )[0]
        if path:
            try:
                self.load_score(Score.open(path), path)
            except Exception as e:
                self.warn(e)

    def save(self, as_new=False):
        path = self.file
        if as_new or not path:
            path = QFileDialog.getSaveFileName(
                self,
                tr("保存工程"),
                self.score.title + ".sxstudio",
                tr("Loxi 工程 (*.sxstudio)"),
            )[0]
        if not path:
            return False
        try:
            self.score.save(path)
            self.file = path
            self.saved = self.score.data()
            self.update_ui()
            self.status(tr("已保存 ") + str(path))
            return True
        except OSError as e:
            self.warn(e)
        return False

    def midi_in(self):
        path = QFileDialog.getOpenFileName(
            self, tr("导入 MIDI"), "", "MIDI / ZIP (*.mid *.midi *.zip)"
        )[0]
        if not path:
            return
        try:
            member = None
            if Path(path).suffix.lower() == ".zip":
                with zipfile.ZipFile(path) as archive:
                    songs = list(archive_midis(archive))
                member = songs[0]
                if len(songs) > 1:
                    member, ok = QInputDialog.getItem(
                        self, tr("选择 MIDI"), tr("曲目"), songs, 0, False
                    )
                    if not ok:
                        return
            options = import_midi(path, member)
            key = next(iter(options))
            if len(options) > 1:
                key, ok = QInputDialog.getItem(
                    self, tr("选择旋律轨"), tr("导入到主唱轨"), list(options), 0, False
                )
                if not ok:
                    return
            self.load_score(replace(options[key], language=self.score.language))
        except Exception as e:
            self.warn(e)

    def midi_out(self):
        self.roll.commit_inline_lyric()
        if not self.score.notes:
            return self.status(tr("请先选中含音符的 MIDI 片段"))
        path, selected = QFileDialog.getSaveFileName(
            self, tr("导出 MIDI"), self.score.title + ".mid",
            tr("带歌词 MIDI (*.mid);;纯音符 MIDI (*.mid)")
        )
        if path:
            try:
                export_midi(self.score, path, with_lyrics=not selected.startswith(tr("纯音符")))
            except Exception as e:
                self.warn(e)

    def audio_file(self, title):
        return QFileDialog.getOpenFileName(
            self, title, "", tr("音频 (*.wav *.mp3 *.flac *.ogg *.aif *.aiff)")
        )[0]

    def reference(self):
        path = self.audio_file(tr("选择短参考干声"))
        if path:
            ann = Path(path).with_suffix(".json")
            self.change(reference=path, annotation=str(ann) if ann.is_file() else "")

    def reference_annotation(self):
        return self.score.annotation or (
            "" if self.score.reference else str(presets.DEFAULT.with_suffix(".json"))
        )

    def annotation(self):
        annotation = self.reference_annotation()
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr("参考人声的标注"))
        dialog.setText(
            tr("这段参考人声唱了哪些字、怎么发音、每个音唱多高、唱多久？模型用这些信息来理解参考录音。")
        )
        dialog.setInformativeText(
            (
                tr("已配套：") + Path(annotation).name
                if annotation
                else tr("这段人声尚未标注。首次合成时会用音高和中文歌词转录模型生成标注。")
            )
            + tr("\n\n自带音色已配好。若你已有与这段录音对应的音色标注 JSON，可以直接导入。")
        )
        choose = dialog.addButton(tr("导入 JSON…"), QMessageBox.ActionRole)
        done = dialog.addButton(tr("关闭"), QMessageBox.RejectRole)
        dialog.setDefaultButton(done)
        dialog.exec()
        if dialog.clickedButton() != choose:
            return
        path = QFileDialog.getOpenFileName(
            self, tr("选择参考干声对应的标注"), "", "JSON (*.json)"
        )[0]
        if path:
            self.change(annotation=path)

    def backing(self):
        path = self.audio_file(tr("选择伴奏"))
        if path:
            self.change(backing=path)

    def preview_reference(self):
        if not self.reference_timer.isActive():
            position = self.wave.position
            self.stop()
            self.wave.seek(position)
        self.wave.play()

    def stop_reference(self):
        self.wave.stop()

    def audition(self, p):
        self.stop_reference()
        if not self.playing:
            try:
                self.player.audition(p)
            except Exception as e:
                self.status(tr("音频设备：") + str(e))

    def stop(self):
        message = self.statusBar().currentMessage()
        if message in (tr("正在播放"), tr("未合成片段暂用钢琴试听")) or message.startswith(tr("实时效果 · ")):
            self.status(tr("已暂停"))
        self.stop_reference()
        self.play_token += 1
        self.player.stop()
        self.timer.stop()
        self.playing = self.preparing = False
        self.waiting_for_vocal = False
        self.play_btn.setText(tr("▶  播放"))

    def invalidate_audio(self, *_):
        self.stop()
        self.signal_cache = None

    def play(self):
        self.stop_reference()
        self.follow_playhead = True
        if self.playing or self.preparing or self.waiting_for_vocal:
            self.stop()
            return
        voice = self.listen.currentIndex() == 1
        if voice and self.render_rev != self.rev:
            if self.live.isChecked() and self.score.notes:
                self.wait_for_vocal()
                self.schedule_live()
                self.live_render()
                return
            self.status(tr("请先合成当前乐谱"))
            return
        if self.signal_cache is not None:
            self.audio_ready(self.play_token, self.signal_cache, "")
            return
        self.preparing = True
        self.play_btn.setText(tr("准备中…"))
        QThreadPool.globalInstance().start(
            PrepareAudio(
                self.play_token,
                self.score,
                self.render if voice else "",
                self.mix.isChecked(),
                self.signals,
            )
        )

    def playback_loop(self, signal):
        return None

    def audio_ready(self, token, y, error):
        if token != self.play_token:
            return
        self.preparing = False
        self.play_btn.setText(tr("▶  播放"))
        if error:
            self.status(error)
            return
        self.signal_cache = y
        if not len(y):
            return
        self.play_end = len(y) / audio.RATE
        start = self.score.seconds(self.roll.cursor_tick)
        if start >= self.play_end:
            start = 0
        try:
            self.playing = self.player.play(y, start, self.playback_loop(y))
        except Exception as e:
            self.status(tr("无法打开音频输出设备：") + str(e))
            return
        if not self.playing:
            self.set_cursor(0, True)
            return
        self.started = time.monotonic() - start
        self.play_btn.setText(tr("Ⅱ  暂停"))
        self.timer.start()

    def advance(self):
        elapsed = time.monotonic() - self.started
        if elapsed >= self.play_end:
            self.stop()
            self.seek(0)
            if self.loop.isChecked():
                self.play()
        else:
            self.set_cursor(self.score.ticks(elapsed), follow=self.follow_playhead)

    def browse_score(self):
        self.follow_playhead = False

    def seek(self, t):
        self.follow_playhead = True
        if self.waiting_for_vocal:
            self.set_cursor(t, True)
            return
        was = self.playing
        self.stop()
        self.set_cursor(t, True)
        if was:
            self.play()

    def set_cursor(self, t, follow=False):
        self.roll.cursor_tick = t
        if (
            follow
            and not self.roll.keywidth <= self.roll.x(t) < self.roll.viewport().width()
        ):
            self.roll.horizontalScrollBar().setValue(round(t * self.roll.zoom / PPQ))
        self.roll.viewport().update()
        self.overview.update()
        self.clock_update()

    def clock_update(self):
        t = self.roll.cursor_tick
        sec = self.score.seconds(t)
        self.clock.setText(
            f"{t // (PPQ * self.score.meter) + 1:03} · {(t // PPQ) % self.score.meter + 1}"
        )
        self.clock_time.setText(f"{int(sec) // 60:02}:{sec % 60:05.2f}")

    def submit_job(self, kind, keys, **params):
        panel = getattr(self, "library_panel", None)
        if panel and "move" in panel.tasks:
            raise ValueError(tr("正在迁移模型，请稍后再试。"))
        if panel and "runtime" in panel.tasks and not panel.tasks["runtime"].python:
            raise ValueError(tr("环境安装中，请在模型库查看进度。"))
        resident = (
            self.settings.get("resident_models", False)
            and self.settings["device"] == "cuda"
        )
        if resident:
            # Keep installed components warm without requiring unrelated downloads.
            required = list(keys)
            for components in LOCAL_MODELS.values():
                for key in components:
                    if key in required:
                        continue
                    try:
                        model_files(key, self.settings["paths"])
                    except (ValueError, OSError):
                        continue
                    required.append(key)
            keys = required
            if not keys:
                raise ValueError(tr("请先在模型库安装需要的模型"))
        models = {}
        for key in keys:
            try:
                models[key] = model_files(key, self.settings["paths"])
            except (ValueError, OSError) as exc:
                feature = kind
                if key not in LOCAL_MODELS.get(kind, ()):
                    feature = next(
                        op for op, components in LOCAL_MODELS.items() if key in components
                    )
                reason = (
                    tr("参考音色缺少标注，自动标注需要转录功能。")
                    if params.get("for_reference") else ""
                )
                name = runtime.OPS.get(feature, tr("歌声转录"))
                option = {"asr": tr(" → 中文识别"), "parakeet": tr(" → 英文识别")}.get(key, "")
                raise ValueError(
                    tr("{}请在「模型库」下载或补齐「{}{}」。").format(reason, name, option)
                ) from exc
        if kind == "svs" and "pitch" not in models:
            try:
                models["pitch"] = model_files("pitch", self.settings["paths"])
            except (ValueError, OSError):
                pass  # The worker can extract F0 with FFT-YIN without RMVPE weights.
        if kind in ("svs", "svc"):
            for key, value in runtime.singer_options(self.settings, kind).items():
                params.setdefault(key, value)
        output = params.pop("output", None) or home() / "renders" / uuid4().hex
        if kind == "svs":
            options = runtime.profiles.svs_options(self.hardware, self.settings)
        else:
            options = dict(device=self.settings["device"])
        if kind in ("svs", "svc"):
            params["meanflow"] = runtime.meanflow(kind, self.settings["paths"])
            if kind == "svc":
                options["mps_fp16"] = runtime.profiles.mps_mixed(self.settings, kind)
        job = dict(
            kind=kind,
            models=models,
            output=str(output),
            **options,
            resident_models=resident,
            keep_current=self.worker.retention != 0 and (
                self.worker.retention != "auto" or kind == "svc"
            ),
            **params,
        )
        self.worker.submit(inference_python(self.settings), job)
        return job

    def launch(self, kind, keys, **params):
        job = self.submit_job(kind, keys, **params)
        self.job = (kind, self.rev, job)
        self.cancel_btn.setEnabled(True)
        self.render_btn.setEnabled(False)
        self.job_progress(
            tr("准备参考人声标注…") if params.get("for_reference") else tr("正在启动推理…")
        )

    def job_progress(self, stage):
        self.progress_timer.stop()
        self.last_progress = (self.job, str(stage))
        self.statusBar().showMessage(str(stage))
        if self.job and (self.job[0] == "svs" or self.job[2].get("for_reference")):
            self.render_btn.setText(stage)

    def wait_for_vocal(self):
        self.waiting_for_vocal = True
        self.play_btn.setText(tr("取消等待播放"))
        self.status(tr("人声就绪后从播放头开始播放"))

    def toggle_live(self, enabled):
        if enabled:
            self.listen.setCurrentIndex(1)
        else:
            if self.waiting_for_vocal:
                self.stop()
            if self.render_rev != self.rev:
                self.listen.setCurrentIndex(0)
        self.schedule_live()

    def schedule_live(self):
        self.auto_timer.stop()
        rendering_current = (
            self.job
            and self.job[1] == self.rev
            and (self.job[0] == "svs" or self.job[2].get("for_reference"))
        )
        self.live_due = bool(
            self.live.isChecked()
            and self.score.notes
            and self.render_rev != self.rev
            and not rendering_current
        )
        if self.live_due:
            self.auto_timer.start()

    def live_render(self):
        if self.live_due and not self.worker.busy:
            self.synthesize(quiet=True)

    def synthesize(self, checked=False, quiet=False):
        try:
            if self.worker.busy:
                return
            self.auto_timer.stop()
            self.live_due = False
            if not self.score.notes:
                raise ValueError(tr("请先添加音符"))
            ref = self.score.reference or str(presets.DEFAULT)
            ann = self.reference_annotation()
            if not ann:
                self.launch(
                    "transcribe",
                    LOCAL_MODELS["transcribe"],
                    source=ref,
                    for_reference=True,
                    automatic=quiet,
                )
                return
            self.launch(
                "svs",
                ["svs"],
                reference=ref,
                annotation=ann,
                automatic=quiet,
                segments=segments(self.score),
                duration_ms=round(1000 * self.score.seconds(self.score.end)),
            )
        except Exception as e:
            if self.waiting_for_vocal:
                self.stop()
            self.render_btn.setText(tr("重试合成"))
            self.render_btn.setToolTip(str(e))
            if quiet:
                self.status(e)
            else:
                self.warn(e)

    def transcription_language(self, path):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("转录人声"))
        form = QFormLayout(dialog)
        modes = QComboBox()
        modes.addItem(tr("音符、中文歌词与原唱F0曲线"), "zh")
        modes.addItem(tr("音符、英文歌词与原唱F0曲线"), "en")
        if path:
            source = Path(path).resolve()
            if source.parent == presets.DIRECTORY and source.name in presets.LABELS and source.name.startswith("EN_"):
                modes.setCurrentIndex(1)
        form.addRow(tr("识别内容"), modes)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("开始转录"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        return modes.currentData() if dialog.exec() == QDialog.Accepted else None

    def transcription(self):
        path = self.audio_file(tr("选择要转录的干声"))
        language = self.transcription_language(path) if path else None
        if language:
            try:
                self.launch(
                    "transcribe", LOCAL_MODELS["english" if language == "en" else "transcribe"],
                    source=path, language=language,
                )
            except Exception as e:
                self.warn(e)

    def separate(self):
        path = self.audio_file(tr("选择含伴奏的音频"))
        if path:
            try:
                self.launch("separate", ["separate"], source=path)
            except Exception as e:
                self.warn(e)

    def convert(self):
        path = self.audio_file(tr("选择要用参考音色翻唱的干声"))
        if path:
            shift, ok = QInputDialog.getInt(self, tr("翻唱"), tr("移调（半音）"), 0, -24, 24)
            if ok:
                try:
                    self.launch(
                        "svc",
                        ["svc", "pitch", "whisper"],
                        reference=self.score.reference
                        or str(presets.DEFAULT),
                        source=path,
                        shift=shift,
                    )
                except Exception as e:
                    self.warn(e)

    def result(self, r):
        if not self.job:
            return
        kind, rev, j = self.job
        self.job = None
        self.cancel_btn.setEnabled(False)
        self.render_btn.setEnabled(True)
        self.render_btn.setText(tr("合成歌声"))
        self.render_btn.setToolTip("")
        if rev != self.rev:
            self.status(tr("乐谱已修改，已保留当前版本"))
            self.schedule_live()
            return
        try:
            if kind == "transcribe":
                notes = [
                    Note(
                        self.score.ticks(a),
                        max(1, self.score.ticks(b) - self.score.ticks(a)),
                        p,
                        w,
                        slur=i < len(r.get("slurs", [])) and bool(r["slurs"][i]),
                    )
                    for i, (a, b, p, w) in enumerate(r["notes"])
                ]
                if j.get("for_reference"):
                    s = Score(notes=notes, bpm=self.score.bpm)
                    meta = segments(s)
                    # Prompt processing consumes the first segment only; crop to it in the worker.
                    ann = Path(j["output"]) / "reference.json"
                    atomic_json(ann, meta)
                    self.change(annotation=str(ann))
                    self.auto_timer.stop()
                    if not j.get("automatic") or self.live.isChecked():
                        self.synthesize(quiet=bool(j.get("automatic")))
                    return
                self.change(notes=notes, language=j.get("language", "zh"),
                            pitch_mode="score", pitch_curve=[],
                            source_f0=r.get("f0", []), source_bpm=self.score.bpm)
                self.roll.center_pitch()
            elif kind == "separate":
                self.change(backing=r["backing"])
                QMessageBox.information(
                    self, tr("分离完成"), tr("伴奏已载入。分离的人声位于\n") + r["audio"]
                )
            else:
                resume = self.waiting_for_vocal
                select_voice = not j.get("automatic") or self.listen.currentIndex() == 1
                if select_voice:
                    self.invalidate_audio()
                self.render = r["audio"]
                self.render_rev = self.rev
                if select_voice:
                    self.listen.setCurrentIndex(1)
                if kind == "svs":
                    self.live_due = False
                    self.auto_timer.stop()
                if resume and select_voice and (kind == "svs" or not self.live_due):
                    self.play()
                elif resume and self.live_due:
                    self.wait_for_vocal()
            device_note = (
                tr(" · 显存不足，已用 CPU") if r.get("fallback_device") == "cpu" else ""
            )
            self.status(tr("已完成 · {} 秒{}   ").format(f"{r['seconds']:.2f}", device_note) + j["output"])
            if self.live_due:
                self.auto_timer.start()
        except Exception as e:
            self.failed(str(e))

    def failed(self, msg):
        self.job = None
        self.cancel_btn.setEnabled(False)
        self.render_btn.setEnabled(True)
        self.render_btn.setText(tr("重试合成"))
        self.render_btn.setToolTip(msg)
        if self.live_due:
            self.auto_timer.start()
        else:
            self.auto_timer.stop()
            if self.waiting_for_vocal:
                self.stop()
        self.status(tr("任务失败：") + msg + tr("   日志：") + str(home() / "engine.log"))

    def cancel(self, *, keep_idle=False):
        self.auto_timer.stop()
        self.live_due = False
        if self.waiting_for_vocal:
            self.stop()
        if self.worker.busy or not keep_idle:
            self.worker.stop()
        self.job = None
        self.cancel_btn.setEnabled(False)
        self.render_btn.setEnabled(True)
        self.render_btn.setText(tr("合成歌声"))
        self.render_btn.setToolTip("")
        self.status(tr("就绪"))

    def export_audio(self):
        if self.render_rev != self.rev:
            self.warn(tr("请先合成歌声或完成翻唱，再导出音频。"))
            return
        name = QFileDialog.getSaveFileName(
            self,
            tr("导出音频"),
            self.score.title + ".wav",
            tr("干声 WAV (*.wav);;混入伴奏 WAV (*.wav)"),
        )
        if not name[0]:
            return
        target = Path(name[0])
        temp = None
        try:
            with new_file(target.parent, suffix=".wav") as f:
                temp = Path(f.name)
            if name[1].startswith(tr("混入")):
                sf.write(
                    temp, audio.soundtrack(self.score, self.render, True), audio.RATE
                )
            else:
                shutil.copyfile(self.render, temp)
            os.replace(temp, target)
            self.status(tr("已导出 ") + str(target))
        except Exception as e:
            self.warn(e)
        finally:
            if temp:
                temp.unlink(missing_ok=True)

    restart_on_close = False

    def confirm_close(self):
        if self.restart_on_close:
            self.roll.commit_inline_lyric()
        if not self.confirm_leave():
            return False
        if self.restart_on_close:
            from .i18n import start_replacement

            try:
                start_replacement(self)
            except OSError as exc:
                self.warn(exc)
                return False
        return True

    def closeEvent(self, e):
        if not self.confirm_close():
            e.ignore()
            return
        if self.score.data() != self.saved:
            self.recover_write()
        self.cancel()
        self.stop()
        e.accept()
