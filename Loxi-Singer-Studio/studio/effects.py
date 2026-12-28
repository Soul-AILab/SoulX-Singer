"""Per-track insert rack. Modeless inspector pinned to one track."""

import time
from copy import deepcopy
from pathlib import Path
from threading import Event

from . import theme
from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer, Slot, Signal, QEventLoop
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
    QLineEdit,
)

from . import fx, audio
from .project import MASTER
from .live_fx import LiveRack, Monitor
from .fx_strip import InsertList, LibraryList
from .runtime import Probe
from .i18n import tr


class Effects(QDialog):
    progress = Signal(int, int, int, int, str)
    synced = Signal()

    def __init__(self, window, tid=None):
        super().__init__(window)
        track = window.project.fx_target(tid or window.target[0])
        self.tid = track.id
        self.transport = False
        self.setWindowTitle(tr("轨道效果 · ") + track.name)
        self.resize(870, 610)
        self.window_main = window
        self.setModal(False)
        self.host = LiveRack(self)
        self.host.received.connect(self.message)
        self.host.failed.connect(self.failure)
        self.idle_timer = QTimer(self, singleShot=True, interval=30000, timerType=Qt.PreciseTimer)
        self.idle_timer.timeout.connect(self._retire)
        self.editor = None
        self.close_timeout = QTimer(self, singleShot=True)
        self.close_timeout.timeout.connect(
            lambda: self.failure(tr("插件窗口关闭超时，未保存本次原生调节"))
        )
        self.last_sync = True
        self.closing = False
        self.buffers = None
        self.progress.connect(self.report)
        self.elapsed = QTimer(self, interval=500)
        self.elapsed.timeout.connect(self.update_progress)
        self.chain = deepcopy(track.effects)
        self.monitor = Monitor(self, self.host, self.chain)
        self.monitor.moved.connect(self.moved)
        self.monitor.stopped.connect(self.rewind)
        self.monitor.error.connect(self.playback_error)
        self.monitor.late_changed.connect(self.late_changed)
        self.cancel = Event()
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        top = QHBoxLayout()
        layout.addLayout(top)
        self.heading = QLabel("FX   /   " + track.name[:25])
        self.heading.setObjectName("section")
        self.heading.setTextFormat(Qt.PlainText)
        top.addWidget(self.heading)
        self.bus_button = self.button(
            top, tr("当前轨道") if self.tid == MASTER else "Master FX",
            lambda: window.open_fx(window.target[0] if self.tid == MASTER else MASTER),
        )
        self.bus_button.setToolTip(tr("主输出效果仅用于播放和混音导出，分轨和干声不经过主输出效果。"))
        top.addStretch()
        self.install = self.button(top, tr("启用 VST3"), lambda: self.start())
        self.full = QCheckBox(tr("重新扫描全部"))
        self.full.setToolTip(tr("默认只扫描新增或变化的插件"))
        top.addWidget(self.full)
        self.scan = self.button(top, tr("扫描常用目录"), self.standard)
        self.custom = self.button(top, tr("扫描文件夹…"), self.choose)
        self.stop = self.button(top, tr("停止扫描"), self.cancel_task)
        self.stop.hide()
        self.bar = QProgressBar()
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        theme.style(self.bar,
            "QProgressBar{border:none;background:$soft;border-radius:3px}QProgressBar::chunk{background:$accent;border-radius:3px}"
        )
        self.bar.hide()
        layout.addWidget(self.bar)
        self.search = QLineEdit(placeholderText=tr("搜索本机效果器"))
        self.search.textChanged.connect(self.filter_plugins)
        layout.addWidget(self.search)
        panels = QHBoxLayout()
        layout.addLayout(panels, 1)
        available, rack, params = QVBoxLayout(), QVBoxLayout(), QVBoxLayout()
        for column, title in [
            (available, tr("本机插件")),
            (rack, tr("插入顺序  ↓")),
            (params, tr("参数  /  归一化")),
        ]:
            panels.addLayout(column, 1)
            column.addWidget(QLabel(title))
        self.library = LibraryList()
        self.library.itemDoubleClicked.connect(self.add)
        available.addWidget(self.library)
        self.add_button = self.button(available, tr("添加到主输出  →") if self.tid == MASTER else tr("添加到轨道  →"), self.add)
        self.list = InsertList()
        self.list.currentRowChanged.connect(self.parameters)
        self.list.toggleRequested.connect(self.toggle)
        self.list.moveRequested.connect(self.move_to)
        self.list.insertRequested.connect(self.insert)
        self.list.removeRequested.connect(self.remove_at)
        self.list.itemDoubleClicked.connect(
            lambda item: window.open_fx(self.tid, self.list.row(item))
        )
        rack.addWidget(self.list)
        actions = QHBoxLayout()
        rack.addLayout(actions)
        self.up = self.button(actions, "↑", lambda: self.shift_insert(-1))
        self.down = self.button(actions, "↓", lambda: self.shift_insert(1))
        self.remove_btn = self.button(actions, tr("移除"), self.remove)
        self.native_btn = self.button(params, tr("打开原生界面"), self.native)
        self.scroll = QScrollArea(widgetResizable=True)
        params.addWidget(self.scroll)
        self.reset_btn = self.button(params, tr("恢复插件默认值"), self.reset)
        self.shortcut = QShortcut(QKeySequence("Space"), self, activated=window.play)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        hint = QLabel(
            tr("拖入中栏添加 · 双击插入项打开原生界面 · 更改即时生效 · 空格控制主走带")
        )
        hint.setObjectName("summary")
        bottom.addWidget(hint)
        bottom.addStretch()
        self.button(bottom, tr("关闭"), self.close)
        self.refresh()
        self.draw(0)

    def button(self, layout, text, fn):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(fn)
        layout.addWidget(button)
        return button

    def refresh(self):
        self.plugins = fx.registry()
        self.visible_plugins = dict(fx.visible_plugins(self.plugins))
        self.filter_plugins()
        installed = fx.available()
        self.install.setText(tr("修复组件") if installed else tr("启用 VST3"))
        self.scan.setEnabled(installed and not self.busy)
        self.custom.setEnabled(installed and not self.busy)
        self.status.setText(
            tr("本机已登记 {} 个效果器").format(len(self.visible_plugins))
            if installed
            else tr("VST3 组件用于加载效果器和显示原生窗口。启用时联网安装 Pedalboard，优先复用已有 Python 和 NumPy。")
        )

    def filter_plugins(self):
        self.library.clear()
        for key, row in sorted(
            self.visible_plugins.items(), key=lambda item: item[1]["name"].casefold()
        ):
            if self.search.text().casefold() in row["name"].casefold():
                item = QListWidgetItem(row["name"], self.library)
                item.setToolTip(row["path"])
                item.setData(Qt.UserRole, key)
        self.library.setCurrentRow(0)

    def standard(self):
        self.confirm(fx.standard_dirs())

    def choose(self):
        path = QFileDialog.getExistingDirectory(self, tr("选择可信的 VST3 插件目录"))
        if path:
            self.confirm([Path(path)])

    def confirm(self, roots):
        prompt = tr("扫描会在本机运行插件代码，请只扫描可信目录。\n\n") + "\n".join(
            map(str, roots)
        )
        if QMessageBox.question(self, tr("扫描 VST3"), prompt) == QMessageBox.Yes:
            self.start(roots)

    def start(self, roots=None):
        if self.busy:
            return
        scanning = bool(roots)
        if not scanning:
            if not self.flush_editor():
                return
            if self.monitor.channel is not None or self.window_main.preparing:
                self.window_main.stop()
            self.disconnect_rack()
        self.busy = True
        self.cancel.clear()
        for widget in (self.scan, self.custom, self.install, self.full, self.bus_button):
            widget.setEnabled(False)
        self.stop.setText(tr("停止扫描") if scanning else tr("取消安装"))
        self.stop.setEnabled(True)
        self.stop.show()
        self.bar.setRange(0, 0)
        self.bar.show()
        self.started = time.monotonic()
        self.elapsed.start()
        self.native_btn.setEnabled(False)
        self.detail = tr("正在查找 VST3 文件…") if scanning else tr("准备音频效果组件…")
        self.update_progress()
        cancel = self.cancel
        signal = self.progress
        force = self.full.isChecked()

        def work():
            try:
                if scanning:
                    return fx.scan(roots, cancel, signal.emit, force)
                return fx.install(cancel, lambda text: signal.emit(0, 0, 0, 0, text))
            except fx.Cancelled:
                return tr("已取消安装")

        QThreadPool.globalInstance().start(Probe(work, self.finished_task))

    def cancel_task(self):
        self.cancel.set()
        self.stop.setEnabled(False)
        self.detail = tr("正在停止…")
        self.update_progress()

    @Slot(int, int, int, int, str)
    def report(self, done, total, count, cached, name):
        if not self.busy or self.cancel.is_set():
            return
        if total:
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            name = (
                tr("{}/{} 个文件  ·  {} 个效果器  ·  复用 {} 个文件    ").format(done, total, count, cached)
                + name
            )
        self.detail = name
        self.update_progress()

    def update_progress(self):
        text = tr("{} 秒  ·  ").format(int(time.monotonic() - self.started)) + self.detail
        self.status.setToolTip(text)
        self.status.setText(
            self.status.fontMetrics().elidedText(
                text, Qt.ElideRight, max(400, self.width() - 45)
            )
        )

    @Slot(object)
    def finished_task(self, result):
        self.busy = False
        self.elapsed.stop()
        self.stop.hide()
        self.bar.hide()
        self.full.setEnabled(True)
        self.bus_button.setEnabled(True)
        self.install.setEnabled(True)
        self.status.setToolTip("")
        self.refresh()
        self.parameters(self.list.currentRow())
        if isinstance(result, str):
            self.status.setText(result[:200])
            self.status.setToolTip(result)
        elif result[0] == "scanned":
            _, count, errors = result
            label = tr("已停止") if self.cancel.is_set() else tr("完成")
            self.status.setText(
                tr("扫描{}  ·  找到 {} 个效果器，跳过 {} 个文件").format(label, count, len(errors))
            )
            self.draw(self.list.currentRow())
            if errors and self.isVisible() and not self.cancel.is_set():
                box = QMessageBox(
                    QMessageBox.Information, tr("扫描结果"), errors[0], parent=self
                )
                box.setDetailedText("\n".join(errors))
                box.open()
        else:
            self.status.setText(tr("VST3 已就绪  ·  选择目录扫描效果器"))
        if not self.isVisible():
            self.deleteLater()

    def add(self):
        item = self.library.currentItem()
        if item:
            self.insert(item.data(Qt.UserRole), len(self.chain))

    def insert(self, key, i):
        if key not in self.plugins:
            return
        if len(self.chain) >= 16:
            self.status.setText(tr("每轨最多 16 个效果器"))
            return
        if not self.flush_editor():
            return
        self.chain.insert(
            i, dict(id=key, name=self.plugins[key]["name"], enabled=True, params={})
        )
        self.rebuild(i)

    def draw(self, current):
        self.list.display(self.chain, current, self.plugins)
        self.parameters(self.list.currentRow())

    def toggle(self, i, on):
        self.chain[i]["enabled"] = on
        self.publish()

    def remove(self):
        self.remove_at(self.list.currentRow())

    def remove_at(self, i):
        if 0 <= i < len(self.chain) and self.flush_editor():
            self.chain.pop(i)
            self.rebuild(i)

    def shift_insert(self, delta):
        i = self.list.currentRow()
        self.move_to(i, i + delta)

    def move_to(self, i, j):
        if (
            i != j
            and 0 <= i < len(self.chain)
            and 0 <= j < len(self.chain)
            and self.flush_editor()
        ):
            self.chain.insert(j, self.chain.pop(i))
            self.rebuild(j)

    def reset(self):
        i = self.list.currentRow()
        if i >= 0 and self.flush_editor():
            self.chain[i].pop("state", None)
            self.chain[i]["params"].clear()
            self.rebuild(i)

    def publish(self, gesture=None):
        self.window_main.publish_fx(self.tid, self.chain, gesture)

    def rebuild(self, i):
        w = self.window_main
        resume = w.playing or w.preparing
        if resume:
            w.stop()
        self.disconnect_rack()
        self.draw(i)
        self.publish()
        if resume:
            w.play()

    def parameters(self, i):
        self.native_btn.setEnabled(
            not self.busy and (i >= 0 or self.editor is not None)
        )
        # Reuse only the exact row and index captured by the slider callbacks.
        row = self.chain[i] if i >= 0 else None
        defaults = self.plugins.get(row["id"], {}).get("defaults", {}) if row else {}
        binding = getattr(self, "_param_binding", None)
        if binding and binding[0] is row and binding[1] == i and binding[2] == defaults:
            for key, slider, label, title in self._param_widgets:
                value = row["params"].get(key, defaults[key])
                old = slider.blockSignals(True)
                try:
                    slider.setValue(round(value * 1000))
                finally:
                    slider.blockSignals(old)
                text = f"{title}   {value * 100:.1f}%"
                if label.text() != text:
                    label.setText(text)
            return
        self._param_binding = (row, i, defaults.copy()) if row else None
        self._param_widgets = []
        pane = QWidget()
        layout = QFormLayout(pane)
        self.scroll.setWidget(pane)
        if i < 0:
            layout.addRow(QLabel(tr("从左侧添加效果器")))
            return
        row = self.chain[i]
        for key, default in self.plugins.get(row["id"], {}).get("defaults", {}).items():
            if key in ("buffer_size_frames", "sample_rate_frames"):
                continue
            title = key.replace("_", " ").title()
            label = QLabel()
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 1000)
            value = row["params"].get(key, default)
            slider.setValue(round(value * 1000))

            def update(v, name=key, text=label, caption=title):
                row["params"][name] = v / 1000
                self.publish((self.tid, i, name))
                self.host.send(param=[i, name, v / 1000])
                text.setText(f"{caption}   {v / 10:.1f}%")

            label.setText(f"{title}   {value * 100:.1f}%")
            slider.valueChanged.connect(update)
            layout.addRow(label)
            layout.addRow(slider)
            self._param_widgets.append((key, slider, label, title))

    def ensure_rack(self):
        post = () if self.tid == MASTER else self.window_main.project.master_effects
        self.host.ensure(self.chain, post)

    def disconnect_rack(self):
        self.idle_timer.stop()
        self.buffers = None
        self.monitor.pause()
        self.host.shutdown()

    def editor_mode(self, index):
        self.editor = index
        self.close_timeout.stop()
        idle = index is None
        self.native_btn.setText(tr("打开原生界面") if idle else tr("关闭原生界面"))
        for widget in (
            self.install,
            self.up,
            self.down,
            self.add_button,
            self.remove_btn,
            self.reset_btn,
            self.scroll,
        ):
            widget.setEnabled(idle)
        self.custom.setEnabled(idle and fx.available() and not self.busy)
        self.scan.setEnabled(self.custom.isEnabled())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow():
            self.restore_native()

    def restore_native(self):
        if getattr(self, "editor", None) is not None:
            QTimer.singleShot(250, self, self.bring_forward)

    def bring_forward(self):
        if self.editor is not None and (
            self.isActiveWindow() or self.window_main.isActiveWindow()
        ):
            self.host.send(front=True)

    def native(self):
        if self.busy:
            return
        if self.editor is not None:
            self.host.send(close=True)
            self.close_timeout.start(5000)
            return
        i = self.list.currentRow()
        if i < 0:
            return
        try:
            if self.chain[i]["id"] not in self.plugins:
                raise ValueError(tr("未找到插件，请先扫描"))
            self.ensure_rack()
            self.last_sync = False
            self.editor_mode(i)
            self.host.send(open=i)
            self.status.setText(
                tr("正在编辑 · ")
                + self.chain[i]["name"]
                + tr("    可直接拖动插件旋钮，关闭窗口后同步参数")
            )
        except Exception as exc:
            self.failure(str(exc))

    def message(self, msg):
        if "closed" not in msg:
            return
        index = msg["closed"]
        self.editor_mode(None)
        if "warning" in msg:
            self.status.setText(
                tr("无法使用原生界面，仍可用右侧滑杆 · ") + msg["warning"][:100]
            )
        else:
            row = self.chain[index]
            row["params"] = msg["params"]
            row["state"] = msg["state"]
            self.status.setText(
                tr("已同步插件状态") if row["state"] else tr("仅同步了插件公开的参数")
            )
            self.parameters(self.list.currentRow())
        if not self.isVisible() and "warning" in msg:
            self.window_main.status(tr("无法打开原生界面，请点 FX 管理效果器") + " · " + msg["warning"][:100])
        self.last_sync = "warning" not in msg
        if self.last_sync:
            self.publish()
        self.synced.emit()
        self.retire_if_hidden()

    def playback_error(self, message):
        self.window_main.stop()
        self.failure(message)

    def late_changed(self, late):
        name = self.window_main.project.fx_target(self.tid).name
        self.window_main.status(
            (tr("插件处理延迟，暂时旁通 · ") if late else tr("实时效果 · ")) + name
        )

    def failure(self, message):
        self.last_sync = False
        self.editor_mode(None)
        if self.transport and self.tid != MASTER:
            # Retry the edited inserts offline instead of playing unprocessed vocals.
            w = self.window_main
            w.cached_chain = (self.tid, deepcopy(self.chain))
            w.edit_fx_tid = None
            retry = w.playing or w.preparing
            if retry or w.warming:
                w.stop()
            w.fx_panel = None
            self.done(0)
            w.status(message[:180])
            if retry:
                w.play()
            return
        if (self.window_main.preparing or self.window_main.warming) and self.tid == MASTER:
            self.window_main.stop()
        if self.monitor.channel is not None and (self.monitor.master_input or self.monitor.combined):
            self.window_main.stop()
        elif self.monitor.channel is not None:
            self.monitor.host_lost()
            message = tr("本次播放已旁通「{}」的效果器，重新播放将重试 · ").format(
                self.window_main.project.fx_target(self.tid).name
            ) + message
        self.host.shutdown(abort=True)
        self.status.setText(message[:180])
        self.window_main.status(message[:180])
        self.synced.emit()
        self.retire_if_hidden()

    def retire_if_hidden(self):
        # A strip double-click borrows the rack without presenting the library.
        # Keep its DSP alive through playback and nested editor-close callbacks.
        if not self.isVisible() and self.editor is None:
            # Keep the transport host warm across edits, not a borrowed strip editor.
            if (self.transport or self.tid == MASTER) and self.host.proc is not None:
                self.idle_timer.start()
            else:
                QTimer.singleShot(0, self, self._retire)

    def _retire(self):
        w = self.window_main
        if (w.fx_panel is self and not self.isVisible() and self.editor is None
                and not (self.closing or self.busy or w.playing or w.preparing or w.warming)):
            self.done(0)

    def flush_editor(self):
        if self.editor is None:
            return True
        if self.closing:
            return False
        self.closing = True
        loop = QEventLoop()
        self.synced.connect(loop.quit)
        self.host.send(close=True)
        self.close_timeout.start(5000)
        loop.exec(QEventLoop.ExcludeUserInputEvents)
        self.synced.disconnect(loop.quit)
        self.closing = False
        return self.editor is None and self.last_sync

    def sync_track(self, track):
        self.setWindowTitle(tr("轨道效果 · ") + track.name)
        self.heading.setText("FX   /   " + track.name[:25])
        if track.effects != self.chain:
            self.disconnect_rack()
            self.chain[:] = deepcopy(track.effects)
            self.draw(self.list.currentRow())

    def resume(self):
        w = self.window_main
        self.idle_timer.stop()
        try:
            self.ensure_rack()
            end = self.monitor.end
            lo, hi = (
                round(w.score.seconds(t) * audio.RATE)
                for t in (w.project.loop_start, w.project.loop_end)
            )
            hi = min(hi, end)
            if not w.loop.isChecked() or lo >= hi:
                lo, hi = 0, end
            self.monitor.loop = (lo, hi) if w.loop.isChecked() else None
            pos = round(w.score.seconds(w.song_tick) * audio.RATE)
            self.monitor.automatic = self.transport and self.tid != MASTER
            self.monitor.start(pos if lo <= pos < hi else lo, w.player)
            w.playing = True
            w.play_btn.setText(tr("Ⅱ  暂停"))
            w.status(tr("实时效果 · ") + w.project.fx_target(w.live_track() or self.tid).name)
        except Exception as exc:
            self.playback_error(str(exc))

    def moved(self, frame):
        w = self.window_main
        w.set_cursor(w.score.ticks(frame / audio.RATE), follow=w.follow_playhead)

    def rewind(self):
        self.window_main.stop()
        self.window_main.set_cursor(0, True)
        self.window_main.status(tr("播放结束"))

    def done(self, result):
        if not self.flush_editor():
            return
        if self.busy:
            self.cancel_task()
        w = self.window_main
        resume = w.playing or w.preparing
        if w.fx_panel is self:
            if self.isVisible():
                w.fx_geometry = self.saveGeometry()
            w.stop()
            w.fx_panel = None
        self.disconnect_rack()
        super().done(result)
        if not self.busy:
            self.deleteLater()
        if resume:
            w.play()
