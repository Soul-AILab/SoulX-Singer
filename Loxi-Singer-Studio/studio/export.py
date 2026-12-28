"""Project audio export. Monitoring choices never change the printed mix."""
from dataclasses import dataclass, replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
import soundfile as sf
from . import theme
from PySide6.QtCore import QThreadPool, QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from . import runtime
from .i18n import tr
from .project import KINDS, mixdown, render_file
from .score import PPQ

SCOPES = {
    "mix": tr("工程混音"),
    "selected": tr("所选轨道"),
    "track": tr("当前轨道"),
    "clip": tr("当前片段"),
    "vocals": tr("人声分轨"),
    "stems": tr("全部分轨"),
}
STEMS = ("stems", "vocals")


@dataclass(frozen=True)
class Options:
    scope: str
    dry: bool = False
    format: str = "WAV"
    subtype: str = "PCM_24"
    rate: int = 44100
    track_ids: tuple[str, ...] | None = None
    loop: bool = False
    bitrate: int | None = None


def mp3_rates(rate):
    # libsndfile maps compression levels to the MPEG-1 / MPEG-2 CBR tables.
    return {128: .2, 160: 0., 96: .4} if rate == 24000 else {192: .4, 256: .2, 320: 0.}


def in_loop(p, track, clip, dry):
    # Keep audio before the left boundary for insert pre-roll and reverb tails.
    start = clip.start + min((n.tick for n in clip.notes), default=0)
    end = clip.start + (clip.seconds * p.bpm * PPQ / 60 if clip.path else p.span(clip))
    if not dry and any(fx["enabled"] for fx in track.effects):
        end += 2 * p.bpm * PPQ / 60
    if not dry and p.has_master_fx():
        end += 2 * p.bpm * PPQ / 60
    return start < p.loop_end and end > p.loop_start


def name(text):
    # Track names can contain path separators and repeat, even in a single song.
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)[:64].strip(". ") or "Studio"


def select(project, target, options):
    """Build the exact export selection before checking which voices need rendering."""
    p = replace(project, tracks=[replace(t) for t in project.tracks])
    scope = options.scope
    if scope != "mix" or options.dry:
        p.master_effects = []
    if options.loop and (scope == "clip" or p.loop_end <= p.loop_start
                         or (p.loop_end - p.loop_start) * 60 > 1200 * p.bpm * PPQ):
        raise ValueError(tr("循环区间无效"))
    if options.track_ids is not None and scope in ("mix", "stems"):
        if not options.track_ids:
            raise ValueError(tr("请至少勾选一条轨道"))
        # Explicit checkboxes override track M/S, never the clip mute state.
        p.tracks = [t for t in p.tracks if t.id in options.track_ids]
        for t in p.tracks:
            t.mute = t.solo = False
    if scope in ("track", "clip"):
        t, clip = p.find(*target)
        t.mute = t.solo = False
        p.tracks = [t]
        if scope == "clip":
            if not clip:
                raise ValueError(tr("请先选中片段"))
            t.clips = [replace(clip, muted=False, start=0)]
    elif scope == "vocals":
        p.tracks = [t for t in p.tracks if t.kind in ("midi", "vocal")]
    elif scope not in ("mix", "stems"):
        raise ValueError(scope)
    if scope in STEMS:
        for t in p.tracks:
            t.mute = t.solo = False
    audible = {c.id for t, c in p.audible() if (c.notes or c.path)
               and (not options.loop or in_loop(p, t, c, options.dry))}
    for t in p.tracks:
        t.clips = [c for c in t.clips if c.id in audible]
        if options.dry:
            t.gain, t.pan, t.effects = 1, 0, []
    p.tracks = [t for t in p.tracks if t.clips]
    if not p.tracks:
        raise ValueError(tr("没有可导出的声音"))
    return p


def missing(project, renders):
    for t, c in project.audible():
        if t.kind == "midi" and not render_file(renders, project.score(t, c)):
            yield t, c


def frame_range(p, renders, opt):
    """Compute alignment before writing so lossy stems are only encoded once."""
    def frame(tick):
        return round(tick * 60 / (p.bpm * PPQ) * opt.rate)

    if opt.loop:
        return frame(p.loop_start), frame(p.loop_end)
    if opt.scope not in STEMS:
        return 0, None
    end = 0
    for t, c in p.audible():
        path = c.path or render_file(renders, p.score(t, c))
        if not path:
            raise ValueError(tr("「{} / {}」等待合成").format(t.name, c.name))
        info = sf.info(path)
        tail = 2 * opt.rate if any(fx["enabled"] for fx in t.effects) else 0
        end = max(end, frame(c.start) + round(info.frames * opt.rate / info.samplerate) + tail)
    return 0, end


def write_audio(p, renders, opt, dest, stop):
    """Commit only finished files. Render one stem at a time and pad to a common end."""
    stems = opt.scope in STEMS
    if stems and dest.exists():
        raise FileExistsError(str(dest))
    if not stems:
        sources = [Path(c.path) for t, c in p.audible() if c.path]
        sources.extend(Path(s) for s in renders.values() if s)
        if any(s.resolve() == dest.resolve() for s in sources):
            raise ValueError(tr("请勿覆盖工程正在使用的音频"))
    if stop.is_set():
        return
    start, end = frame_range(p, renders, opt)
    codec = dict(format=opt.format, subtype=opt.subtype)
    if opt.format == "MP3":
        rates = mp3_rates(opt.rate)
        codec.update(subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT",
                     compression_level=rates[opt.bitrate or next(iter(rates))])
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "files"
        folder.mkdir()
        peak = 0.0
        staged = []
        fixed = opt.subtype != "FLOAT"
        for i, t in enumerate(p.tracks if stems else [None], 1):
            if stop.is_set():
                return
            if t:
                filename = f"{i:02d} - {name(t.name)}.{opt.format.lower()}"
                source = replace(p, tracks=[t])
            else:
                filename = dest.name
                source = p
            y = mixdown(source, renders, rate=opt.rate, limit=False, interactive=True)
            if not len(y):
                raise ValueError(tr("没有可导出的声音"))
            path = folder / filename
            # PlaybackMix.block pads past the last sound and keeps effects before
            # a loop boundary. Slice the result, never cut or re-time input notes.
            last = end if end is not None else len(y)
            def blocks():
                for offset in range(start, last, 65536):
                    if stop.is_set():
                        return
                    block = y.block(offset, min(65536, last - offset))
                    if not np.isfinite(block).all():
                        raise ValueError(tr("音频含无效采样，请检查效果器。"))
                    yield block

            # Use one gain for the entire selection, never normalize a quiet mix
            # upwards. Spool stems so the FX chain only runs once per track.
            if fixed and stems:
                raw = Path(temp) / f"{i}.wav"
                with sf.SoundFile(raw, "w", opt.rate, 2, format="WAV", subtype="FLOAT") as out:
                    for block in blocks():
                        peak = max(peak, float(np.max(np.abs(block))))
                        out.write(block)
                staged.append((raw, path))
            else:
                if fixed:
                    peak = max((float(np.max(np.abs(b))) for b in blocks()), default=0)
                gain = 0.999 / peak if peak > 0.999 else 1.0
                with sf.SoundFile(path, "w", opt.rate, 2, **codec) as out:
                    for block in blocks():
                        out.write(block * gain)
            del y
        for raw, path in staged:
            gain = 0.999 / peak if peak > 0.999 else 1.0
            with sf.SoundFile(path, "w", opt.rate, 2, **codec) as out:
                for block in sf.blocks(raw, blocksize=65536, dtype="float32"):
                    if stop.is_set():
                        return
                    out.write(block * gain)
            raw.unlink()
        if not stop.is_set():
            if stems:
                folder.rename(dest)
            else:
                path.replace(dest)
            return dest


class TrackChoice(QCheckBox):
    def hitButton(self, position):
        return self.rect().contains(position)


class ExportDialog(QDialog):
    def __init__(self, w, scope):
        super().__init__(w)
        self.setWindowTitle(tr("导出音频"))
        self.setMinimumWidth(730)
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 18, 20, 18)
        box.setSpacing(16)
        body = QHBoxLayout()
        body.setSpacing(22)
        box.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(10)
        body.addLayout(left, 5)
        self.count = QLabel(objectName="section")
        left.addWidget(self.count)
        self.pickers = QWidget()
        quick = QHBoxLayout(self.pickers)
        quick.setContentsMargins(0, 0, 0, 0)
        quick.setSpacing(5)
        for title, key in [(tr("全选"), "stems"), (tr("仅人声"), "vocals"),
                           (tr("按 M/S"), "mix"), (tr("清空"), "none")]:
            button = QPushButton(title)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _, preset=key: self.pick(preset))
            quick.addWidget(button)
        left.addWidget(self.pickers)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(180)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        theme.style(scroll, "QScrollArea {border:0; background:$surface; border-radius:9px;}")
        self.list_panel = QWidget()
        self.list_panel.setObjectName("choices")
        theme.style(self.list_panel, """
            QWidget#choices {background:$surface;}
            QCheckBox {padding:8px 6px; border-radius:6px; spacing:9px; color:$muted;}
            QCheckBox:checked {background:$active; color:$activeText;}
            QCheckBox:hover {background:$hover;}
        """)
        rows = QVBoxLayout(self.list_panel)
        rows.setContentsMargins(6, 6, 6, 6)
        rows.setSpacing(4)
        self.checks = {}
        self.labels = {}
        for i, t in enumerate(w.project.tracks, 1):
            check = TrackChoice()
            flags = ("  M" if t.mute else "") + ("  S" if t.solo else "")
            label = f"{i:02d}   {t.name}   ·   {KINDS[t.kind]}{flags}"
            check.setToolTip(label)
            check.setAccessibleName(label)
            check.setEnabled(any((c.path or c.notes) and not c.muted for c in t.clips))
            check.clicked.connect(self.refresh)
            rows.addWidget(check)
            self.checks[t.id] = check
            self.labels[t.id] = label
        rows.addStretch()
        scroll.setWidget(self.list_panel)
        left.addWidget(scroll, 1)

        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 6)
        right.addWidget(QLabel(tr("导出设置"), objectName="section"))
        form = QFormLayout()
        form.setSpacing(10)
        right.addLayout(form)
        self.range = QComboBox()
        self.range.addItem(tr("整个工程"), "song")
        p = w.project
        loop_label = tr("当前循环区间")
        if p.loop_end > p.loop_start:
            def clock(tick):
                ms = round(tick * 60000 / (p.bpm * PPQ))
                return f"{ms // 60000:02d}:{ms % 60000 / 1000:06.3f}"

            loop_label += f"   {clock(p.loop_start)} – {clock(p.loop_end)}"
        self.range.addItem(loop_label, "loop")
        self.range.addItem(tr("当前片段"), "clip")
        self.range.model().item(1).setEnabled(p.loop_end > p.loop_start)
        self.range.model().item(2).setEnabled(bool(w.pair()[1]))
        self.range.setCurrentIndex(2 if scope == "clip" else 0)
        form.addRow(tr("时间范围"), self.range)
        self.mode = QComboBox()
        self.mode.addItem(tr("混成一个文件"), "mix")
        self.mode.addItem(tr("每轨单独导出"), "stems")
        self.mode.setCurrentIndex(int(scope in STEMS))
        form.addRow(tr("输出方式"), self.mode)
        self.format = QComboBox()
        self.format.addItems(["WAV", "FLAC", "AIFF", "MP3"])
        form.addRow(tr("格式"), self.format)
        self.rate = QComboBox()
        for value in (44100, 48000, 24000):
            self.rate.addItem(f"{value/1000:g} kHz", value)
        form.addRow(tr("采样率"), self.rate)
        self.depth = QComboBox()
        self.depth.addItem("24-bit PCM", "PCM_24")
        self.depth.addItem("16-bit PCM", "PCM_16")
        self.depth.addItem("32-bit Float", "FLOAT")
        form.addRow(tr("位深"), self.depth)
        self.bitrate = QComboBox()
        form.addRow(tr("码率"), self.bitrate)
        self.form = form
        self.dry = QCheckBox(tr("干声 · 跳过效果器、音量和声像"))
        right.addWidget(self.dry)
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        theme.style(self.info, "color:$dim;")
        right.addWidget(self.info)
        right.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        self.next = buttons.addButton(tr("选择位置…"), QDialogButtonBox.AcceptRole)
        self.next.setObjectName("accent")
        self.next.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.range.currentIndexChanged.connect(self.range_changed)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.dry.clicked.connect(self.refresh)
        self.format.currentIndexChanged.connect(self.update_depth)
        self.rate.currentIndexChanged.connect(self.update_depth)
        self.update_depth()
        self.pick(scope)
        self.range_changed()
        self.resize(self.sizeHint().expandedTo(self.minimumSizeHint()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for tid, check in self.checks.items():
            text = check.fontMetrics().elidedText(self.labels[tid], Qt.ElideMiddle,
                                                   max(100, self.list_panel.width() - 56))
            check.setText(text.replace("&", "&&"))

    def pick(self, preset):
        w = self.parent()
        group = w.track_ids or {t.id for t in w.project.tracks
                                if any(c.id in w.clip_ids for c in t.clips)} or {w.target[0]}
        audible = {t.id for t, _ in w.project.audible()}
        for t in w.project.tracks:
            check = self.checks[t.id]
            checked = {
                "mix": t.id in audible, "selected": t.id in group,
                "track": t.id == w.target[0], "clip": t.id == w.target[0],
                "vocals": t.kind in ("midi", "vocal"), "stems": True, "none": False,
            }[preset]
            check.setChecked(checked and check.isEnabled())
        self.refresh()

    def range_changed(self):
        clip = self.range.currentData() == "clip"
        self.pickers.setEnabled(not clip)
        self.list_panel.setEnabled(not clip)
        self.mode.setEnabled(not clip)
        if clip:
            self.before_clip = (self.mode.currentIndex(), self.dry.isChecked(),
                                {k for k, v in self.checks.items() if v.isChecked()})
            for tid, check in self.checks.items():
                check.setChecked(tid == self.parent().target[0])
            self.mode.setCurrentIndex(0)
            self.dry.setChecked(True)
        elif hasattr(self, "before_clip"):
            index, dry, chosen = self.before_clip
            del self.before_clip
            for tid, check in self.checks.items():
                check.setChecked(tid in chosen)
            self.mode.setCurrentIndex(index)
            self.dry.setChecked(dry)
        self.refresh()

    def update_depth(self):
        flac = self.format.currentText() == "FLAC"
        if flac and self.depth.currentData() == "FLOAT":
            self.depth.setCurrentIndex(0)
        self.depth.model().item(2).setEnabled(not flac)
        mp3 = self.format.currentText() == "MP3"
        self.form.setRowVisible(self.depth, not mp3)
        self.form.setRowVisible(self.bitrate, mp3)
        previous = self.bitrate.currentData()
        self.bitrate.clear()
        for rate in mp3_rates(self.rate.currentData()):
            self.bitrate.addItem(f"{rate} kbps", rate)
        if previous:
            self.bitrate.setCurrentIndex(max(0, self.bitrate.findData(previous)))

    def options(self):
        clip = self.range.currentData() == "clip"
        ids = tuple(k for k, v in self.checks.items() if v.isChecked())
        scope = "clip" if clip else self.mode.currentData()
        fmt = self.format.currentText()
        return Options(scope, self.dry.isChecked(), fmt,
                       "MPEG_LAYER_III" if fmt == "MP3" else self.depth.currentData(),
                       self.rate.currentData(), None if clip else ids,
                       self.range.currentData() == "loop", self.bitrate.currentData())

    def refresh(self):
        w = self.parent()
        opt = self.options()
        clip = opt.scope == "clip"
        count = 1 if clip else len(opt.track_ids)
        self.count.setText(tr("导出轨道   {} / {}").format(count, len(self.checks)))
        lines = []
        if clip:
            lines.append(tr("仅导出当前片段，从片段起点开始，忽略静音。"))
        else:
            lines.append(tr("按勾选轨道导出，跳过静音片段。"))
            if w.project.loop_end <= w.project.loop_start:
                lines.append(tr("在时间尺上按住 Shift 拖动，可设置循环区间。"))
        self.next.setEnabled(False)
        self.next.setText(tr("选择位置…"))
        try:
            p = select(w.project, w.target, opt)
            files = len(p.tracks) if opt.scope in STEMS else 1
            if count != len(p.tracks):
                lines.append(tr("已跳过区间内无内容的 {} 条轨道。").format(count - len(p.tracks)))
            lines.append(tr("{} 个文件 · 立体声 · 不含试听钢琴和节拍器").format(files))
            pending = list(missing(p, w.final_renders()))
            if pending:
                lines.append(tr("需先合成 {} 个片段，将使用当前推理设置。").format(len(pending)))
                lines.extend(f"· {t.name} / {c.name}"[:42] for t, c in pending[:3])
                self.next.setText(tr("选择位置并合成…"))
            self.next.setEnabled(True)
        except ValueError as exc:
            lines.append(str(exc))
        self.info.setText("\n".join(lines))

    def destination(self):
        opt = self.options()
        w = self.parent()
        _, c = w.pair()
        if opt.scope in STEMS:
            parent = QFileDialog.getExistingDirectory(self, tr("选择分轨文件夹的保存位置"))
            if not parent:
                return
            base = Path(parent) / (name(w.project.title) + " - " + tr("分轨"))
            dest = base
            i = 2
            while dest.exists():
                dest = base.with_name(f"{base.name} ({i})")
                i += 1
            return dest
        title = c.name if opt.scope == "clip" else w.project.title
        if opt.track_ids and len(opt.track_ids) == 1:
            title = w.project.find(opt.track_ids[0])[0].name
        if opt.loop:
            title += " - " + tr("循环区间")
        suffix = "." + opt.format.lower()
        path, _ = QFileDialog.getSaveFileName(self, tr("导出音频"), name(title) + suffix,
                                              f"{opt.format} (*{suffix})")
        if path:
            dest = Path(path)
            if dest.suffix.lower() != suffix:
                dest = Path(path + suffix)
                if dest.exists():
                    raise FileExistsError(str(dest))
            for track in w.project.tracks:
                for source in [track.reference, *(clip.path for clip in track.clips)]:
                    if source and Path(source).resolve() == dest.resolve():
                        raise ValueError(tr("请勿覆盖工程正在使用的音频"))
            return dest


class ExportProgress(QDialog):
    """Use Studio's existing SVS pipeline serially, then print off the UI thread."""

    def __init__(self, w, options, dest):
        super().__init__(w)
        self.setWindowTitle(tr("导出音频"))
        self.setMinimumWidth(420)
        self.opt, self.dest = options, dest
        self.stop = Event()
        self.writing = False
        self.busy_pair = None
        self.target = w.target
        self.label = QLabel()
        self.label.setTextFormat(Qt.PlainText)
        self.label.setWordWrap(True)
        self.bar = QProgressBar()
        self.cancel = QPushButton(tr("取消任务"))
        self.cancel.clicked.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(self.label)
        box.addWidget(self.bar)
        box.addWidget(self.cancel, alignment=Qt.AlignRight)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.advance)
        self.total = None
        self.error = ""

    def run(self):
        self.timer.start()
        self.exec()
        self.timer.stop()
        if self.error:
            raise ValueError(self.error)
        return bool(self.result())

    def reject(self):
        self.stop.set()
        if self.writing:
            self.cancel.setEnabled(False)
            self.label.setText(tr("正在停止导出…"))
            return
        self.timer.stop()
        if self.busy_pair:
            self.parent().cancel()
        super().reject()

    def advance(self):
        w = self.parent()
        if w.worker.busy:
            return
        try:
            p = select(w.project, self.target, self.opt)
            pending = list(missing(p, w.final_renders()))
            if pending:
                t, c = pending[0]
                if self.busy_pair == (t.id, c.id):
                    raise ValueError(w.statusBar().currentMessage() or tr("合成未完成，已停止导出"))
                self.busy_pair = (t.id, c.id)
                self.total = self.total or len(pending)
                done = self.total - len(pending)
                self.bar.setRange(0, self.total)
                self.bar.setValue(done)
                self.label.setText(tr("正在合成 {}/{} · {} / {}").format(done+1, self.total, t.name, c.name))
                w.submit_svs(*w.project.find(t.id, c.id))
                return
            self.timer.stop()
            self.bar.setRange(0, 0)
            self.label.setText(tr("正在导出 {}…").format(self.dest.name))
            self.writing = True
            renders = dict(w.renders)
            task = runtime.Probe(lambda: write_audio(p, renders, self.opt, self.dest, self.stop), self.finish)
            QThreadPool.globalInstance().start(task)
        except Exception as exc:
            self.finish(str(exc))

    def finish(self, result):
        self.writing = False
        self.timer.stop()
        if isinstance(result, str):
            self.error = result
        if isinstance(result, Path):
            self.accept()
        else:
            super().reject()
