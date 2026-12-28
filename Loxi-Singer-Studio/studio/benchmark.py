"""Run the local SVS worker on a fixed, non-project score in an isolated process per profile."""

from datetime import datetime
from time import monotonic
from pathlib import Path
from tempfile import TemporaryDirectory

from . import theme
from PySide6.QtCore import Qt, QTimer, QThreadPool
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import profiles, runtime
from .jobs import Worker
from .models import incomplete_runtime, inference_python, model_files
from .presets import DEFAULT
from .score import demo, segments
from .i18n import tr


def fixture(settings):
    python = inference_python(settings)
    if not Path(python).is_file() or incomplete_runtime(python):
        raise ValueError(tr("请先在模型库安装本地推理环境或指定 Python。"))
    models = {"svs": model_files("svs", settings["paths"])}
    try:
        models["pitch"] = model_files("pitch", settings["paths"])
    except (ValueError, OSError):
        pass
    distilled = profiles.meanflow("svs", settings["paths"])
    score = demo()
    score.bpm = 120
    score.notes = score.notes[:6]
    return python, dict(
        kind="benchmark",
        models=models,
        control="score",
        steps=4 if distilled else 32,
        cfg=0.0 if distilled else 3.0,
        reference=str(DEFAULT),
        annotation=str(DEFAULT.with_suffix(".json")),
        segments=segments(score),
    )


def choices(hw, include_cpu, settings=None):
    use_cpu = include_cpu or hw.get("backend") == "cpu"
    return [
        p
        for p in profiles.OPTIONS
        if p.key != "mixed" and profiles.supported(p, hw, settings or {})
        and (p.device == hw.get("backend") or (p.device == "cpu" and use_cpu))
    ]


class BenchmarkDialog(QDialog):
    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.studio = window
        self.setWindowTitle(tr("本地性能评测"))
        self.setMinimumWidth(778)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.running = False
        self.generation = 0
        self.tmp = None
        self.worker = Worker()
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self.measured)
        self.worker.failed.connect(self.failed)
        self.timer = QTimer(self, singleShot=True, interval=900000)
        self.timer.timeout.connect(lambda: self.failed(tr("单项评测超时")))
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self.update_elapsed)
        self.hw = window.hardware
        self.rows = {}
        self.winner = None
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 18, 20, 18)
        box.setSpacing(12)
        box.addWidget(QLabel(tr("歌声合成  ·  本机性能"), objectName="section"))
        self.chip = QLabel(runtime.describe(self.hw))
        self.chip.setWordWrap(True)
        box.addWidget(self.chip)
        info = QLabel(
            tr("使用《山谷来风》约 3 秒和普通话 01，{} 步。每种模式首次合成 1 次，再测 3 次取中位数。\n只使用内置素材，不上传、不修改工程。开始时会释放本机已加载的模型。").format(4 if profiles.meanflow("svs", window.settings["paths"]) else 32)
        )
        info.setWordWrap(True)
        box.addWidget(info)
        self.cpu = QCheckBox(tr("同时测试 CPU（较慢）"))
        saved = window.settings.get("benchmark")
        if isinstance(saved, dict) and isinstance(saved.get("rows"), dict):
            self.cpu.setChecked("cpu" in saved["rows"])
        box.addWidget(self.cpu)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [tr("推理模式"), tr("首次"), tr("热推理"), tr("内存峰值"), tr("GPU 峰值"), tr("评测结果")]
        )
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setShowGrid(False)
        theme.style(self.table, """
            QTableWidget {background:$surface; border:1px solid $border; border-radius:9px;}
            QHeaderView::section {background:$soft; color:$dim; border:none; padding:7px 2px;}
            QTableWidget::item {padding:3px; border-bottom:1px solid $grid;}
        """)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 225)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self.table.setColumnWidth(5, 130)
        box.addWidget(self.table)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        theme.style(self.bar,
            "QProgressBar{border:none;background:$soft} QProgressBar::chunk{background:$accent}"
        )
        self.bar.hide()
        box.addWidget(self.bar)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(42)
        box.addWidget(self.summary)
        self.note = QLabel(
            tr("首次含加载与合成，热推理不复用成品。内存为推理进程 RSS，CUDA 为 PyTorch 预留峰值，Metal 为采样值。\n短句估算包含余量，长句可能需要更多。推荐只用于本地歌声合成。")
        )
        self.note.setWordWrap(True)
        theme.style(self.note, "color:$dim;font-size:12px")
        box.addWidget(self.note)
        buttons = QHBoxLayout()
        self.close_btn = QPushButton(tr("关闭"))
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.close_btn)
        buttons.addStretch()
        self.run_btn = QPushButton(tr("开始评测"))
        self.run_btn.clicked.connect(self.toggle)
        buttons.addWidget(self.run_btn)
        self.apply_btn = QPushButton(tr("应用推荐"), objectName="accent")
        self.apply_btn.clicked.connect(self.apply)
        self.apply_btn.setEnabled(False)
        buttons.addWidget(self.apply_btn)
        box.addLayout(buttons)
        self.cpu.toggled.connect(self.options_changed)
        self.preview()
        self.refresh(False)

    def refresh(self, start):
        self.generation += 1
        generation = self.generation
        self.run_btn.setEnabled(start)
        self.apply_btn.setEnabled(False)

        self.probe = runtime.Probe(
            lambda: (generation, start, runtime.detect()), self.hardware_ready
        )
        QThreadPool.globalInstance().start(self.probe)

    def hardware_ready(self, result):
        # A cancelled probe must never restart a run or touch a closed dialog.
        if not isinstance(result, tuple):
            self.finish(tr("硬件检测失败，请重新评测"))
            return
        generation, start, hw = result
        if generation != self.generation:
            return
        self.run_btn.setEnabled(True)
        if not isinstance(hw, dict):
            self.finish(tr("硬件检测失败，请重新评测"))
            return
        self.hw = hw
        if not self.studio.worker.proc:
            self.studio.update_strategy(hw)
        self.chip.setText(runtime.describe(hw))
        if start:
            self.rows = {}
            self.draw()
            self.index = 0
            self.bar.setRange(0, len(self.modes))
            self.bar.setValue(0)
            self.bar.show()
            self.next_mode()
        else:
            if hw.get("backend") == "cuda" and hw["free"] < profiles.cuda_profile(self.studio.settings).vram:
                self.cpu.setChecked(True)
            self.preview()

    def draw(self):
        self.modes = choices(self.hw, self.cpu.isChecked(), self.studio.settings)
        self.table.setRowCount(len(self.modes))
        self.table.setFixedHeight(42 + 36 * len(self.modes))
        self.cpu.setVisible(self.hw.get("backend") != "cpu")
        for i, p in enumerate(self.modes):
            row = self.rows.get(p.key)
            text = profiles.blocked(self.hw, p, row)
            self.line(i, p, row, text or (tr("完成") if row else tr("待评测")))

    def line(self, i, p, r, status, detail=""):
        fields = [profiles.display(p, self.hw), "—", "—", "—", "—", status]
        if r:
            fields[1:5] = [
                f"{r['cold']:.2f} s",
                f"{r['warm']:.3f} s",
                f"{r['rss'] / 1024:.2f} GiB",
                f"{r['gpu'] / 1024:.2f} GiB" if r["gpu"] else "—",
            ]
            detail = (
                tr("热推理  ")
                + " / ".join(f"{v:.3f} s" for v in r["runs"])
                + tr("\n模型加载  {} s").format(f"{r['load']:.2f}")
            )
        unit = tr("显存") if p.device == "cuda" else tr("内存")
        detail = (
            detail or status
        ) + tr("\n建议可用{} ≥ {} GiB").format(unit, f'{profiles.needs(p, r) / 1024:.2f}')
        for col, text in enumerate(fields):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignVCenter | (Qt.AlignLeft if not col else Qt.AlignCenter)
            )
            item.setToolTip(detail or status)
            if status == tr("推荐"):
                item.setForeground(QColor(theme.colors()["success"]))
                item.setBackground(QColor(theme.colors()["active"]))
            elif col == 5 and status not in (tr("完成"), tr("待评测")):
                item.setForeground(QColor(theme.colors()["warning"]))
            self.table.setItem(i, col, item)

    def options_changed(self):
        self.draw()
        if self.rows:
            self.show_winner(tr("已测模式"))
        if not self.running:
            self.bar.hide()

    def preview(self):
        if self.running:
            return
        saved = self.studio.settings.get("benchmark") or {}
        self.rows = {}
        self.winner = None
        if (
            isinstance(saved, dict)
            and isinstance(saved.get("rows"), dict)
            and saved.get("identity")
            == profiles.identity(self.hw, self.studio.settings)
        ):
            self.rows = {
                k: v for k, v in saved.get("rows", {}).items() if profiles.valid(v)
            }
        self.draw()
        if self.rows:
            self.show_winner(tr("上次评测  ") + saved.get("date", ""))
        else:
            self.summary.setText(runtime.estimate(self.hw, self.studio.settings))
            self.apply_btn.setEnabled(False)

    def toggle(self):
        if self.running:
            self.finish(tr("已停止，本次数据未保存。"))
            return
        w = self.studio
        if w.worker.busy or w.take:
            self.summary.setText(tr("请先结束录音或推理任务。"))
            return
        try:
            self.python, self.job = fixture(w.settings)
            self.tmp = TemporaryDirectory(prefix="soulx-benchmark-")
        except (ValueError, OSError) as exc:
            self.summary.setText(str(exc))
            return
        self.running = True
        self.winner = None
        self.cpu.setEnabled(False)
        self.run_btn.setText(tr("停止评测"))
        self.summary.setText(tr("正在刷新可用内存…"))
        w.worker.stop()
        self.refresh(True)

    def next_mode(self):
        if not self.running:
            return
        while self.index < len(self.modes):
            p = self.modes[self.index]
            if not profiles.blocked(self.hw, p):
                break
            self.index += 1
        self.bar.setValue(self.index)
        if self.index >= len(self.modes):
            self.finish("")
            self.show_winner(tr("评测完成"))
            return
        self.line(self.index, p, None, tr("评测中"))
        self.started = monotonic()
        self.clock.start()
        self.progress(tr("启动独立进程…"))
        self.timer.start()
        try:
            self.worker.submit(
                self.python, dict(self.job, output=self.tmp.name, **p.job())
            )
        except (RuntimeError, ValueError, OSError) as exc:
            self.failed(str(exc))

    def progress(self, text):
        if self.running:
            self.stage = text
            self.update_elapsed()

    def update_elapsed(self):
        if self.clock.isActive():
            elapsed = int(monotonic() - self.started)
            self.summary.setText(
                tr("{} / {}   {}   ·   {}   ·   {} 秒").format(self.index + 1, len(self.modes), self.modes[self.index].label, self.stage, elapsed)
            )

    def measured(self, result):
        if not self.running:
            return
        if not profiles.valid(result):
            self.failed(tr("数据不完整"))
            return
        self.rows[self.modes[self.index].key] = result
        self.advance(result, tr("完成"), "")

    def failed(self, reason):
        if self.running:
            self.advance(None, tr("失败 · 查看详情"), reason)

    def advance(self, row, status, detail):
        self.timer.stop()
        self.clock.stop()
        self.worker.stop()
        self.line(self.index, self.modes[self.index], row, status, detail)
        self.index += 1
        QTimer.singleShot(0, self, self.next_mode)

    def show_winner(self, heading):
        visible = {p.key: self.rows.get(p.key) for p in self.modes}
        self.winner = p = profiles.recommend(self.hw, visible)
        self.apply_btn.setEnabled(bool(p))
        if not p:
            self.summary.setText(
                tr("没有通过资源检查和评测的模式。可释放内存或测试 CPU。悬停失败项查看详情。")
            )
            return
        row = self.rows[p.key]
        self.line(self.modes.index(p), p, row, tr("推荐"))
        unit = tr("显存") if p.device == "cuda" else tr("内存")
        self.summary.setText(
            tr("{}   ·   推荐 {}   ·   热推理 {} 秒\n短句建议可用{} ≥ {} GiB。速度相差 8% 以内优先节省内存。").format(heading, profiles.display(p, self.hw), f"{row['warm']:.3f}", unit, f'{profiles.needs(p, row) / 1024:.2f}')
        )

    def finish(self, text):
        self.generation += 1
        self.running = False
        self.timer.stop()
        self.clock.stop()
        self.worker.stop()
        if self.tmp:
            self.tmp.cleanup()
            self.tmp = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText(tr("重新评测"))
        self.cpu.setEnabled(True)
        if text:
            self.rows = {}
            self.draw()
            self.bar.hide()
            self.summary.setText(text)
            self.apply_btn.setEnabled(False)

    def apply(self):
        if self.running or not self.winner:
            return
        w = self.studio
        report = dict(
            identity=profiles.identity(self.hw, w.settings),
            date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            rows={p.key: self.rows[p.key] for p in self.modes if p.key in self.rows},
        )
        w.settings.update(profiles.AUTO.settings(), benchmark=report)
        w.settings_save()
        w.update_strategy(self.hw)
        w.update_ui()
        self.accept()

    def reject(self):
        self.finish("")
        super().reject()
