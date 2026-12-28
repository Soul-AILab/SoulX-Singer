import json
import re
import time
import os
import subprocess
import threading
import sys
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QMessageBox, QComboBox,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QMenu,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QPlainTextEdit,
    QVBoxLayout,
)

from .inference_env import inference_env
from .model_storage import LocationRow, MoveModels, managed_paths
from .models import (
    CATALOG,
    DOWNLOAD_GROUPS,
    download_bytes,
    missing_components,
    bundled_python,
    download,
    home,
    inference_python,
    incomplete_runtime,
    managed_python,
    runtime_marker,
    model_files, meanflow, ORIGINAL,
)
from .diagnostics import RAW_LIMIT, raw_log, record
from . import amd_wheels, models, svc_update, windows_amd
from .score import atomic_json
from .runtime import OPS
from .setup import channels, cuda_flavor, install_commands, installer_env
from .torch_download import download_wheels
from .i18n import tr

DESCRIPTIONS = {
    "svs": tr("用 MIDI 或 F0 演唱歌词"),
    "transcribe": tr("ROSVOT 音符与原唱 F0"),
    "svc": tr("保留原唱旋律，用另一种音色演唱"),
    "separate": tr("分离人声与伴奏"),
}


def size_text(n):
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    return f"{max(1, (n + 999) // 1000)} KB"


# Different functions share pitch weights and resumable download files.
_component_locks = {key: threading.Lock() for key in CATALOG}


class Installer(QThread):
    message = Signal(str)
    progress = Signal(int, int, str)
    done = Signal(str)

    def __init__(self, kind, cuda=False, source="auto", components=(), python=None, mirrors=True,
                 *, amd_targets=(), check_svc=False, checkpoint=None):
        super().__init__()
        self.paths = {}
        self.kind = kind
        self.local_digest = None
        self.check_svc = check_svc
        self.checkpoint = checkpoint
        self.components = tuple(components)
        self.installed = []
        self.mirrors = mirrors
        self.cuda = cuda
        self.rocm = None
        self.amd_targets = amd_targets
        self.source = source
        self.python = python
        self.stopped = threading.Event()
        self.proc = None

    def cancel(self):
        self.stopped.set()
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

    def check(self):
        if self.stopped.is_set():
            raise InterruptedError(tr("已取消"))

    def run_command(self, cmd, env, report):
        with subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf8",
            errors="replace", env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            self.proc = proc
            if self.stopped.is_set():
                self.cancel()
            for line in proc.stdout:
                report(line.strip())
            status = proc.wait()
        self.check()
        return status == 0

    def run_stage(self, args, env, report, repair):
        if sys.platform != "win32" or args[1:3] != ["pip", "install"]:
            return self.run_command(args, env, report)

        # An interrupted wheel copy can leave metadata behind. A plain retry
        # may then report "Audited" without replacing the missing files.
        for attempt, delay in enumerate((0, 1, 3)):
            locked = False
            failed = None

            def observe(line):
                nonlocal locked, failed
                report(line)
                if re.search(r"(?:os error |winerror )(-2147024891|5|32|33)\b", line, re.I):
                    locked = True
                wheel = re.search(r"Failed to install:\s+.*?([\w.]+)-[^/\\ ]+\.whl\b", line, re.I)
                if wheel and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.]*", wheel[1]):
                    failed = wheel[1]

            if delay:
                report(tr("安装文件暂时无法访问，正在重试（{}/2）…").format(attempt))
                self.stopped.wait(delay)
            self.check()
            cmd = args + [arg for name in sorted(repair) for arg in ("--reinstall-package", name)]
            if self.run_command(cmd, env, observe):
                return True
            if not locked:
                return False  # Network errors may still use the alternate index.
            if failed:
                repair.add(failed)
            if not attempt:
                report(f"Python: {args[args.index('--python') + 1]}")
                report(f"uv cache: {env.get('UV_CACHE_DIR', '')}")
                report(f"TEMP: {env.get('TEMP', '')}")
        raise RuntimeError(tr("安装文件无法访问，请关闭占用文件的程序，检查目录权限后重试。"))

    def prepare(self):
        if self.cuda == windows_amd.FLAVOR and not self.python and not self.amd_targets:
            # The user can select AMD before the asynchronous hardware scan completes.
            self.amd_targets = tuple(windows_amd.devices(windows_amd.adapters(), windows_amd.processor()))
            if not self.amd_targets:
                raise RuntimeError(tr("未识别到兼容的 AMD 显卡，请检查驱动或选择 CPU。"))
        commands = install_commands(self.cuda, external=bool(self.python), targets=self.amd_targets)
        stages = [tr("准备 Python"), tr("安装 PyTorch"), tr("安装推理依赖"), tr("验证推理环境")]
        if self.python:
            commands = [[self.python, *commands[-1][1:]]]
            stages = stages[-1:]
        marker = runtime_marker(self.python or managed_python(self.cuda))
        home().mkdir(parents=True, exist_ok=True)
        if not self.python:
            marker.touch()
        # Keep the last attempt, including errors that occur before uv starts.
        log = home() / "runtime-install.log"
        raw_log(log, reset=True)

        def report(line):
            if line.startswith("LOXI_HIP "):
                self.rocm = json.loads(line[9:])
            line = re.sub(r"(https?://)[^/\s]+@", r"\1", line)
            line = re.sub(r"(https?://[^\s?]+)\?\S+", r"\1", line)
            raw_log(log, (line + "\n").encode("utf8"))
            self.message.emit(line)

        try:
            self.install_stages(commands, stages, report)
            if self.cuda == windows_amd.FLAVOR and not self.python and not self.rocm:
                raise RuntimeError(tr("AMD 验证失败。请检查显卡型号和驱动，或选择 CPU。"))
        except Exception as exc:
            report(str(exc))
            raise
        if marker:
            marker.unlink(missing_ok=True)

    def install_stages(self, commands, stages, report):
        env = inference_env(installer_env())
        wheels = []
        for i, cmd in enumerate(commands):
            self.check()
            self.progress.emit(i, len(commands), stages[i])
            record("install.phase", task=self.kind, phase=i + 1)
            report(stages[i])
            if sys.platform == "win32" and i == 1 and cmd[1:3] == ["pip", "install"]:
                flavor = "cu128" if self.cuda is True else self.cuda or "cpu"
                wheels = download_wheels(
                    flavor, self.mirrors,
                    lambda percent, name: self.progress.emit(percent, 100, name),
                    self.check, report, targets=self.amd_targets,
                )
                self.progress.emit(i, len(commands), stages[i])
                # Local wheel paths fix the CUDA build. Only ordinary dependencies
                # are resolved from PyPI, even after a mirror failure.
                if flavor == windows_amd.FLAVOR:
                    report("ROCm " + windows_amd.VERSION + " · " + ", ".join(self.amd_targets))
                    cmd += ["numpy==1.26.4", "setuptools==80.9.0"]
                else:
                    cmd = cmd[:cmd.index("--python") + 2]
                cmd += [str(path) for path in wheels]
            elif i == 2 and self.cuda == windows_amd.FLAVOR:
                # Keep the SDK meta-package and ROCm torch pinned to the same
                # local files even when resolving the remaining dependencies.
                cmd = cmd + [str(path) for path in wheels]
            repair = set()  # Carry partial installs across index fallback.
            for attempt, (args, overrides) in enumerate(channels(cmd, self.mirrors)):
                self.check()
                if attempt:
                    report(tr("镜像源不可用，改用官方源重试"))
                if "UV_PYTHON_INSTALL_MIRROR" in overrides:
                    report(overrides["UV_PYTHON_INSTALL_MIRROR"])
                if "--index-url" in args:
                    report(args[args.index("--index-url") + 1])
                if overrides or (self.mirrors and not attempt and "--index-url" in args and args != cmd):
                    overrides.setdefault("UV_HTTP_TIMEOUT", os.getenv("UV_HTTP_TIMEOUT", "90"))
                if self.run_stage(args, dict(env, **overrides), report, repair):
                    break
            else:
                if self.python:
                    raise RuntimeError(tr("环境验证失败，请检查所选 Python 和依赖。"))
                if i == 3 and self.cuda == "rocm6.4":
                    raise RuntimeError(tr("ROCm 验证失败。请检查显卡兼容性和 /dev/kfd 权限，或改用 CPU。"))
                if i == 3 and self.cuda == windows_amd.FLAVOR:
                    raise RuntimeError(tr("AMD 验证失败。请检查显卡型号和驱动，或选择 CPU。"))
                if i == 3 and self.cuda in ("cu118", "cu128", True):
                    raise RuntimeError(tr("验证失败，请检查 NVIDIA 驱动或改用 CPU。"))
                raise RuntimeError(tr("安装中断，详细原因见上一行。可再次点击安装。"))
        for path in wheels:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                report(str(exc))

    def fetch(self):
        for i, key in enumerate(self.components, 1):
            self.check()
            prefix = f"{OPS[self.kind]}  {i}/{len(self.components)}"
            last = None

            def update(msg):
                nonlocal last
                if msg == last:
                    return
                last = msg
                self.message.emit(f"{prefix} · {msg}")
                percent = re.search(r" (\d+)%$", msg)
                self.progress.emit(
                    int(percent[1]) if percent else 0, 100 if percent else 0,
                    f"{i}/{len(self.components)} · {msg}",
                )

            lock = _component_locks[key]
            while not lock.acquire(timeout=0.1):
                self.check()
                update(tr("等待共享文件"))
            try:
                self.check()
                update(tr("正在校验本地文件"))
                folder = models.model_root(self.paths) / key
                if key == "svc" and self.checkpoint:
                    # Stage the SVC file separately. The GUI commits the selection
                    # only after checking for late cancellation on the main thread.
                    download(key, folder, update, self.stopped.is_set,
                             source=self.source, files=[self.checkpoint])
                    self.check()
                    if "revision" in self.checkpoint:
                        update(tr("正在检查换声模型兼容性…"))
                        command = [self.python, "-I", "-B", "-c", svc_update.CHECK_LAYOUT,
                                   str(folder / self.checkpoint["name"])]
                        if not self.run_command(command, inference_env(installer_env()), self.message.emit):
                            raise ValueError(tr("无法验证换声模型兼容性，已保留原模型。"))
                else:
                    download(key, folder, update, self.stopped.is_set, source=self.source,
                             files=models.managed_files(key, self.paths))
                    model_files(key, {"_root": str(folder.parent)})
                    self.installed.append(key)
            finally:
                lock.release()

    def run(self):
        record("install.start", task=self.kind, source=self.source if self.kind != "runtime" else None,
               runtime=self.cuda if self.kind == "runtime" else None)
        try:
            if self.check_svc:
                self.message.emit(tr("正在检查更新…"))
                try:
                    latest = svc_update.latest_ms if self.source == "modelscope" else svc_update.latest
                    self.checkpoint = latest(models.open_download)
                except Exception as exc:
                    raise ValueError(tr("无法检查换声模型更新，已保留原模型。")) from exc
                # Earlier Studio builds used the same name AND byte count for
                # different weights. The new catalog cannot identify an old install.
                path = models.model_root(self.paths) / "svc" / models.managed_files("svc", self.paths)[0]["name"]
                if path.is_file():
                    self.message.emit(tr("正在校验本地文件"))
                    self.local_digest = models.file_digest(path, self.stopped.is_set)
            elif self.kind == "runtime":
                self.prepare()
            else:
                self.fetch()
            self.check()
            record("install.done", task=self.kind)
            self.done.emit("")
        except Exception as e:
            record("install.cancel" if self.stopped.is_set() else "install.error",
                   task=self.kind, error=type(e).__name__)
            self.done.emit(
                tr("已取消，已下载的文件会保留")
                if self.stopped.is_set()
                else str(e) or tr("安装失败")
            )


# Keep macOS panel cancellation inside the picker. A native sheet over
# the non-modal library can also dismiss its parent when cancelled.
def picker_options():
    return QFileDialog.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0)


class Library(QDialog):
    installed = Signal()
    changed = Signal()

    def __init__(self, settings, save, parent):
        super().__init__(parent)
        self.settings = settings
        self.settings.pop("model_direct", None)
        self.save = save
        self.tasks = {}
        self.svc_offer = None
        self.bars = {}
        self.stage = self.runtime_error = ""
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self.tick)
        self.buttons = []
        self.setWindowTitle(tr("模型库与运行环境"))
        self.resize(768, 608)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        sources = QHBoxLayout()
        sources.addWidget(QLabel(tr("本地模型"), objectName="section"))
        sources.addStretch()
        sources.addWidget(QLabel(tr("下载源"), objectName="fieldlabel"))
        self.source = QComboBox()
        self.source.addItem("AUTO", "auto")
        self.source.addItem("ModelScope", "modelscope")
        self.source.addItem("HF-Mirror", "mirror")
        self.source.addItem("HuggingFace", "huggingface")
        # In 1.0.0 "hf-mirror" meant automatic, not a pinned mirror.
        saved = settings.get("model_source")
        if saved == "hf-mirror":
            saved = settings["model_source"] = "auto"
        self.source.setCurrentIndex(max(0, self.source.findData(saved or "auto")))
        self.source.setToolTip(tr("自动比较可用下载源的速度。手动选择后只从所选源下载。"))
        self.source.currentIndexChanged.connect(self.save_source)
        sources.addWidget(self.source)
        layout.addLayout(sources)
        layout.addWidget(
            QLabel(
                tr("可同时下载多个模型。关掉窗口后，下载和安装会在后台继续。"),
                objectName="fieldlabel",
            )
        )
        self.labels = {}
        self.sizes = {}
        self.install_buttons = {}
        self.manage = {}
        self.repair = {}
        self.titles = {}
        self.languages = {}
        for kind, keys in DOWNLOAD_GROUPS.items():
            frame = QFrame(objectName="panel")
            grid = QGridLayout(frame)
            grid.setContentsMargins(14, 9, 12, 9)
            grid.setVerticalSpacing(2)
            grid.setHorizontalSpacing(10)
            grid.setColumnStretch(0, 1)
            name = OPS[kind]
            self.titles[kind] = QLabel(name)
            grid.addWidget(self.titles[kind], 0, 0)
            grid.addWidget(QLabel(DESCRIPTIONS[kind], objectName="fieldlabel"), 1, 0)
            if kind == "transcribe":
                options = QHBoxLayout()
                options.setSpacing(18)
                for key, label in (("asr", tr("中文识别")), ("parakeet", tr("英文识别"))):
                    option = self.languages[key] = QCheckBox(label)
                    option.setChecked(
                        key in (settings.get("lyric_downloads", ["asr", "parakeet"]) or ["asr"])
                    )
                    option.toggled.connect(self.select_languages)
                    options.addWidget(option)
                options.addStretch()
                grid.addLayout(options, 2, 0, 1, 4)
            label = self.labels[kind] = QLabel()
            size = self.sizes[kind] = QLabel(objectName="fieldlabel")
            label.setMinimumWidth(112)
            grid.addWidget(label, 0, 1)
            grid.addWidget(size, 1, 1)
            button = self.install_buttons[kind] = QPushButton(
                tr("下载"), objectName="accent"
            )
            button.setMinimumWidth(78)
            button.clicked.connect(lambda _, k=kind: self.cancel(k) if k in self.tasks else self.start(k))
            grid.addWidget(button, 0, 2, 2, 1)
            more = self.manage[kind] = QPushButton(tr("管理"))
            menu = QMenu(more)
            for key in keys:
                title = OPS[key] if key in ORIGINAL else CATALOG[key]["title"]
                action = menu.addAction(tr("定位 ") + title + "…")
                action.triggered.connect(lambda _, k=key: self.locate(k))
            menu.addSeparator()
            if kind == "svc":
                self.check_svc = menu.addAction(tr("检查换声模型更新"))
                self.check_svc.triggered.connect(lambda: self.start("svc", check_svc=True))
                self.restore_svc = menu.addAction(tr("恢复默认换声模型"))
                self.restore_svc.triggered.connect(lambda: self.start("svc", restore_svc=True))
            verify = self.repair[kind] = menu.addAction(tr("校验并修复下载的文件"))
            verify.triggered.connect(lambda _, k=kind: self.start(k, repair=True))
            more.setMenu(menu)
            grid.addWidget(more, 0, 3, 2, 1)
            bar = self.bars[kind] = self.new_bar()
            grid.addWidget(bar, grid.rowCount(), 0, 1, 4)
            layout.addWidget(frame)
        self.location = LocationRow(self)
        layout.addWidget(self.location)
        runtime_head = QHBoxLayout()
        runtime_head.addWidget(QLabel(tr("共用推理环境"), objectName="section"))
        runtime_head.addStretch()
        self.channel = QComboBox()
        self.channel.addItem(tr("国内镜像优先"), "cn")
        self.channel.addItem(tr("仅官方源"), "official")
        self.channel.setCurrentIndex(int(settings.get("runtime_source") == "official"))
        self.channel.currentIndexChanged.connect(self.save_channel)
        self.channel.setVisible(not bundled_python().is_file())
        runtime_head.addWidget(self.channel)
        layout.addLayout(runtime_head)
        self.runtime = QLabel()
        self.runtime.setWordWrap(True)
        layout.addWidget(self.runtime)
        self.bars["runtime"] = self.new_bar()
        layout.addWidget(self.bars["runtime"])
        row = QHBoxLayout()
        layout.addLayout(row)
        self.backend = QComboBox()
        self.backend.addItem(
            tr("通用环境 · CPU / Apple MPS")
            if sys.platform == "darwin"
            else tr("通用环境 · CPU"), "cpu"
        )
        if sys.platform != "darwin":
            self.backend.addItem("NVIDIA · CUDA 12.8", "cu128")
            self.backend.addItem("NVIDIA · CUDA 11.8", "cu118")
        if sys.platform == "linux":
            self.backend.addItem(tr("AMD · ROCm 6.4（实验）"), "rocm6.4")
        if windows_amd.compatible_os():
            self.backend.addItem(tr("AMD · ROCm 10.1.0（实验）"), windows_amd.FLAVOR)
        self.amd_name = self.amd_candidate = ""
        self.amd_targets = ()
        self.amd_needs_update = False
        self.amd_hint = QLabel(objectName="fieldlabel")
        self.amd_hint.setWordWrap(True)
        self.amd_hint.hide()
        layout.addWidget(self.amd_hint)
        self.picked_backend = False
        self.backend.activated.connect(self.backend_chosen)
        self.backend.setVisible(not bundled_python().is_file())
        row.addWidget(self.backend)
        for title, cb in [
            (tr("安装环境"), lambda: self.start("runtime")),
            (tr("选择已有 Python"), self.choose_python),
        ]:
            b = QPushButton(title)
            b.clicked.connect(cb)
            if title == tr("安装环境") and bundled_python().is_file():
                b.hide()
            row.addWidget(b)
            self.buttons.append(b)
        self.use_bundled = QPushButton(tr("使用内置环境"))
        self.use_bundled.clicked.connect(self.reset_python)
        row.addWidget(self.use_bundled)
        self.buttons.append(self.use_bundled)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(55)
        self.log.setPlaceholderText(
            tr("安装进度将在这里显示。已有模型可通过「管理」定位。")
        )
        self.log.document().setMaximumBlockCount(120)
        if incomplete_runtime(inference_python(settings)):
            self.runtime_error = tr("安装未完成")
            try:
                with (home() / "runtime-install.log").open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, 2) - RAW_LIMIT))
                    lines = stream.read(RAW_LIMIT).decode("utf8", errors="replace")
                self.log.setPlainText("\n".join(lines.splitlines()[-120:]))
            except OSError:
                pass
        layout.addWidget(self.log, 1)
        self.cancel_btn = QPushButton(tr("取消当前安装"))
        self.cancel_btn.clicked.connect(lambda: self.cancel("runtime"))
        layout.addWidget(self.cancel_btn)
        self.cancel_btn.setVisible(False)
        self.refresh()

    @staticmethod
    def new_bar():
        bar = QProgressBar()
        bar.setTextVisible(False)
        bar.setFixedHeight(5)
        return bar

    def backend_chosen(self, index):
        self.picked_backend = True
        self.backend.setCurrentIndex(index)
        self.update_hint()
        self.changed.emit()

    def update_hint(self):
        hint = ""
        if self.backend.currentData() == windows_amd.FLAVOR:
            hint = tr("请使用 Windows 11 25H2 和兼容驱动（Adrenalin 26.10.41.05）。")
            if self.amd_targets:
                size = sum(n for n, _ in amd_wheels.select(self.amd_targets).values())
                hint = tr("{} · 独立 Python 3.12 环境，AMD 组件约 {}。").format(
                    self.amd_candidate, size_text(size)) + " " + hint
                if self.legacy_amd():
                    hint += " " + tr("安装新版并验证成功后才会切换，旧环境保留。")
            elif self.amd_name:
                hint = tr("未识别到兼容的 AMD 显卡，请检查驱动或选择 CPU。")
        elif self.amd_candidate and self.amd_needs_update and self.backend.currentData() == "cpu":
            hint = tr("{} · AMD 推荐 Windows 11 25H2，当前建议使用 CPU。").format(self.amd_candidate)
        elif self.amd_name and not self.amd_candidate and self.backend.currentData() == "cpu":
            hint = tr("{} 未匹配到已支持的 AMD 型号，建议使用 CPU。").format(self.amd_name)
        self.amd_hint.setText(hint)
        self.amd_hint.setVisible(bool(hint))

    def legacy_amd(self):
        return Path(inference_python(self.settings)) == home() / "runtime-rocm-7.2.1/Scripts/python.exe"

    def save_channel(self):
        self.settings["runtime_source"] = self.channel.currentData()
        self.save()
        self.changed.emit()

    def recommend(self, hardware):
        self.amd_name = hardware.get("amd_adapter", "")
        self.amd_candidate = hardware.get("amd_candidate", "")
        self.amd_targets = hardware.get("amd_targets", ())
        self.amd_needs_update = hardware.get("amd_needs_update", False)
        runtime = self.tasks.get("runtime")
        if not self.picked_backend and (not runtime or runtime.python):
            flavor, tip = "cpu", ""
            if hardware.get("rocm"):
                flavor = windows_amd.FLAVOR if sys.platform == "win32" else "rocm6.4"
            elif hardware.get("backend") == "cuda":
                driver = hardware.get("driver", "")
                flavor = cuda_flavor(driver)
                tip = (tr("按 NVIDIA 驱动 {} 推荐").format(driver)
                       if flavor != "cpu" else tr("驱动版本过低或未知，建议更新驱动或使用 CPU。"))
            elif self.amd_candidate and not self.amd_needs_update:
                flavor = windows_amd.FLAVOR
            self.backend.setCurrentIndex(max(0, self.backend.findData(flavor)))
            self.backend.setToolTip(tip)
        self.update_hint()
        self.changed.emit()

    def model_tasks(self):
        return self.tasks.keys() - {"runtime"}

    def choose_folder(self, parent):
        if "move" in self.tasks:
            self.cancel("move")
            return
        worker = getattr(self.parent(), "worker", None)
        if worker and worker.busy:
            QMessageBox.information(parent, tr("模型位置"), tr("请先完成当前推理任务。"))
            return
        paths = self.settings["paths"]
        source = models.model_root(paths).resolve()
        selected = QFileDialog.getExistingDirectory(
            parent, tr("选择模型目录"), str(source), QFileDialog.ShowDirsOnly | picker_options()
        )
        if not selected or self.model_tasks():
            return
        try:
            destination = Path(selected).resolve()
            if source == destination:
                return
            models.writable_folder(destination)
            files = list(managed_paths(paths))
            if files:
                prompt = QMessageBox(parent)
                prompt.setWindowTitle(tr("更改模型位置"))
                prompt.setText(tr("要迁移已下载的模型吗？"))
                prompt.setInformativeText(tr("迁移会在校验通过后删除原目录中的对应文件。仅切换目录会保留原文件。手动指定的模型不受影响。"))
                move = prompt.addButton(tr("迁移已有模型"), QMessageBox.AcceptRole)
                switch = prompt.addButton(tr("仅切换目录"), QMessageBox.ActionRole)
                prompt.addButton(QMessageBox.Cancel)
                prompt.exec()
                if prompt.clickedButton() == switch:
                    files = []
                elif prompt.clickedButton() != move:
                    return
            if self.model_tasks() or (worker and worker.busy):
                raise ValueError(tr("请先完成当前推理任务。"))
            if worker and worker.proc:
                worker.stop()
            if not files:
                self.set_folder(destination)
                self.refresh()
                return
            if source in destination.parents or destination in source.parents:
                raise ValueError(tr("迁移时请选择与原目录互不包含的文件夹。"))
            self.move_percent = 0
            task = self.tasks["move"] = MoveModels(source, destination, files)
            task.progress.connect(self.move_progress)
            task.finished.connect(self.move_finished)
            task.start()
            self.refresh()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(parent, tr("模型位置"), str(exc))

    def set_folder(self, destination):
        previous = self.settings["paths"]
        self.settings["paths"] = dict(previous, _root=str(destination))
        try:
            self.save()
        except OSError:
            self.settings["paths"] = previous
            raise
        self.svc_offer = None
        self.installed.emit()

    def move_progress(self, percent):
        self.move_percent = percent
        self.changed.emit()

    def move_finished(self):
        task = self.tasks.pop("move")
        task.wait()
        committed = False
        error = task.error
        if task.verified and not task.stopped.is_set():
            try:
                self.set_folder(task.destination)
                committed = True
            except OSError as exc:
                error = str(exc)
        for path in task.cleanup(committed):
            self.log.appendPlainText(tr("未删除文件：") + str(path))
        task.deleteLater()
        self.refresh()
        if error and not task.stopped.is_set():
            self.log.appendPlainText(error)
            QMessageBox.warning(QApplication.activeWindow() or self, tr("模型位置"), error)

    def save_source(self):
        self.settings["model_source"] = self.source.currentData()
        self.save()
        self.refresh()

    def select_languages(self):
        if not any(option.isChecked() for option in self.languages.values()):
            # Every transcription needs a language model. Keep the last one.
            self.sender().setChecked(True)
            return
        self.settings["lyric_downloads"] = [
            k for k, option in self.languages.items() if option.isChecked()
        ]
        self.save()
        self.refresh()

    def selected(self, kind):
        return [
            key
            for key in DOWNLOAD_GROUPS[kind]
            if key not in self.languages or self.languages[key].isChecked()
        ]

    def missing(self, kind):
        return missing_components(
            kind, self.settings["paths"], components=self.selected(kind)
        )

    def refresh(self):
        preparing = "runtime" in self.tasks
        for b in self.buttons + [self.backend, self.channel]:
            b.setEnabled(not preparing)
        for option in self.languages.values():
            option.setEnabled("transcribe" not in self.tasks)
        for name, bar in self.bars.items():
            bar.setVisible(name in self.tasks)
        paths = self.settings["paths"]
        for kind, all_keys in DOWNLOAD_GROUPS.items():
            keys = self.selected(kind)
            absent = missing_components(kind, paths, components=all_keys)
            missing = [key for key in keys if key in absent]
            upgrade = kind in ORIGINAL and not meanflow(kind, paths)
            if kind == "svc":
                managed = kind not in paths
                self.check_svc.setEnabled(managed and not upgrade)
                self.restore_svc.setVisible(managed and "revision" in models.managed_files(kind, paths)[0])
                # An update discovered at one hub may not exist at the other.
                if self.svc_offer:
                    try:
                        models.model_urls(self.svc_offer, self.source.currentData())
                    except ValueError:
                        self.svc_offer = None
                if not self.check_svc.isEnabled():
                    self.svc_offer = None
                upgrade = upgrade or bool(self.svc_offer)
            if kind == "transcribe":
                for key, label in (("asr", tr("中文识别")), ("parakeet", tr("英文识别"))):
                    size = size_text(sum(f["size"] for f in CATALOG[key]["files"]))
                    state = size if key in absent else tr("已安装")
                    self.languages[key].setText(f"{label}  ·  {state}")
                    self.languages[key].setToolTip(
                        CATALOG[key]["title"] + tr("，取消勾选不会删除已安装文件")
                    )
            ready = len(keys) - len(missing)
            active = kind in self.tasks
            n = download_bytes(missing, paths)
            if not missing:
                total = sum(f["size"] for k in keys for f in models.managed_files(k, paths))
                status, size, caption = tr("本地文件"), size_text(total), tr("已安装")
            elif n:
                status, size = (tr("还需下载") if ready else tr("需下载")), size_text(n)
                caption = tr("补齐") if ready else tr("下载")
            else:
                status, size, caption = tr("已找到文件"), tr("无需下载"), tr("恢复")
            if kind == "svc" and self.svc_offer:
                caption = tr("下载") if kind in missing else tr("更新模型")
                status = tr("有可用更新")
                size = size_text(self.svc_offer["size"] + download_bytes((k for k in missing if k != kind), paths))
            elif upgrade and not missing:
                caption = tr("更新模型")
                size = size_text(download_bytes([kind], paths))
            if not active or not self.bars[kind].toolTip():
                self.labels[kind].setText(tr("处理中…") if active else status)
                self.labels[kind].setToolTip("")
            if not active or "MiB/s" not in self.bars[kind].toolTip():
                self.sizes[kind].setText(size)
            action = self.install_buttons[kind]
            action.setEnabled("move" not in self.tasks and (not self.tasks[kind].stopped.is_set() if active else bool(missing) or upgrade))
            action.setText(tr("取消") if active else caption)
            if kind in ORIGINAL:
                hint = (tr("自动选择较快的下载源，支持断点续传。")
                        if self.source.currentData() == "auto"
                        else tr("从 ModelScope 下载模型。") if self.source.currentData() == "modelscope"
                        else tr("从 HF-Mirror 下载模型。") if self.source.currentData() == "mirror"
                        else tr("从 Hugging Face 下载模型。"))
                if kind == "svc" and self.svc_offer:
                    hint += "\n" + tr("可在管理菜单中恢复默认换声模型。")
                elif upgrade:
                    hint += "\n" + tr("更新后会保留原模型，可在管理菜单中重新选择。")
                action.setToolTip(hint if not active and (missing or upgrade) else "")
            self.manage[kind].setEnabled("move" not in self.tasks and not active and not any(
                set(t.components).intersection(all_keys) for t in self.tasks.values()
            ))
            self.repair[kind].setEnabled(
                any(k not in paths and k not in missing and (k != kind or not upgrade) for k in keys)
            )
            details = []
            for key in all_keys:
                location = (
                    tr("缺少文件")
                    if key in absent
                    else paths.get(key) or models.model_root(paths) / key
                )
                title = OPS[kind] if key == kind and key in ORIGINAL else CATALOG[key]["title"]
                details.append(f"{title}  ·  {location}")
            self.manage[kind].setToolTip("\n".join(details))
        path = inference_python(self.settings)
        self.runtime.setText(
            self.stage if preparing else
            self.runtime_error if self.runtime_error else
            tr("已内置 · CPU / Apple MPS")
            if Path(path) == bundled_python()
            else path
            if Path(path).is_file() and not incomplete_runtime(path)
            else tr("本地推理需安装一次环境，所有本地模型共用。")
        )
        self.use_bundled.setVisible(
            bundled_python().is_file() and Path(path) != bundled_python()
        )
        self.cancel_btn.setVisible(preparing)
        self.cancel_btn.setEnabled(preparing and not self.tasks["runtime"].stopped.is_set())
        self.changed.emit()

    def locate(self, key):
        if len(CATALOG[key]["files"]) == 1:
            path = QFileDialog.getOpenFileName(self, tr("选择权重文件"), options=picker_options())[0]
        else:
            path = QFileDialog.getExistingDirectory(
                self, tr("选择包含这一组模型文件的目录"), options=QFileDialog.ShowDirsOnly | picker_options()
            )
        if not path:
            return
        try:
            model_files(key, {key: path})
            self.settings["paths"][key] = path
            self.save()
            self.installed.emit()
        except (ValueError, OSError) as e:
            self.log.appendPlainText(str(e))
        self.refresh()

    def reset_python(self):
        self.start("runtime", python=str(bundled_python()))

    def choose_python(self):
        p = QFileDialog.getOpenFileName(self, tr("选择推理环境的 Python 解释器"), options=picker_options())[0]
        if p:
            self.start("runtime", python=p)

    def cancel(self, kind):
        self.tasks[kind].cancel()
        self.refresh()

    def start(self, kind, repair=False, python=None, *, check_svc=False, restore_svc=False):
        if kind in self.tasks or (kind != "runtime" and "move" in self.tasks):
            return
        components = []
        checkpoint = None
        if kind == "svc" and (check_svc or restore_svc or (self.svc_offer and not repair)):
            if kind in self.settings["paths"]:
                return
            if check_svc:
                self.svc_offer = None
            else:
                checkpoint = CATALOG[kind]["files"][0] if restore_svc else self.svc_offer
                if "revision" in checkpoint:
                    python = inference_python(self.settings)
                    if not Path(python).is_file() or incomplete_runtime(python):
                        self.log.appendPlainText(tr("请先安装推理环境，再更新换声模型。"))
                        return
            if not check_svc and not restore_svc:
                components.extend(key for key in self.missing(kind) if key != kind)
            components.append(kind)
        elif kind == "runtime":
            worker = getattr(self.parent(), "worker", None)
            if worker and worker.busy and not python:
                self.log.appendPlainText(tr("请等待或取消当前任务"))
                return
            if worker and not worker.busy and not python:
                worker.stop()
            self.runtime_error = ""
            self.stage = tr("准备中…")
            self.started = time.monotonic()
            self.clock.start()
        else:
            paths = self.settings["paths"]
            missing = self.missing(kind)
            components = (
                [k for k in self.selected(kind) if k not in paths and k not in missing
                 and (k not in ORIGINAL or meanflow(k, paths))]
                if repair else missing
            )
            if not components and kind in ORIGINAL and not meanflow(kind, paths):
                components = [kind]
            if not components:
                self.refresh()
                return
            # Work on private files first if a sibling already owns the shared one.
            components.sort(key=lambda k: _component_locks[k].locked())
        task = self.tasks[kind] = Installer(
            kind, self.backend.currentData(), self.source.currentData(),
            components, python, self.channel.currentData() == "cn",
            amd_targets=self.amd_targets, check_svc=check_svc, checkpoint=checkpoint,
        )
        task.paths = dict(self.settings["paths"])
        task.message.connect(self.log.appendPlainText)
        task.progress.connect(self.progress)
        task.done.connect(self.completed)
        self.bars[kind].setRange(0, 0)
        self.bars[kind].setToolTip("")
        if kind != "runtime":
            self.log.appendPlainText(tr("正在处理「{}」…").format(OPS[kind]))
        task.start()
        self.refresh()

    def tick(self):
        secs = int(time.monotonic() - self.started)
        self.runtime.setText(f"{self.stage}    {secs // 60:02}:{secs % 60:02}")
        self.changed.emit()

    def progress(self, value, total, detail):
        kind = self.sender().kind
        bar = self.bars[kind]
        bar.setRange(0, total)
        bar.setValue(value)
        bar.setToolTip(detail)
        if kind == "runtime":
            self.stage = (f"2/4   {detail}   {value}%" if total == 100
                          else f"{value + 1}/{total}   {detail}")
            if total == 1 or value == 0:
                bar.setRange(0, 0)
            self.tick()
        else:
            parts = detail.split(" · ")
            label = parts[0] + (f"   {value}%" if total else " …")
            if len(parts) >= 2 and parts[1].split("   ")[0] == tr("合并校验"):
                label = f"{parts[0]}   {tr('合并校验')} {value}%"
                self.sizes[kind].setText("   ".join(p.split("   ")[0] for p in parts[2:]))
            elif len(parts) >= 3 and "." in parts[2]:
                host = parts[2].split("   ")[0]
                name = {"huggingface.co": "HF", "hf-mirror.com": "HF-Mirror"}.get(host)
                if host.endswith(".modelscope.cn"):
                    name = "ModelScope"
                label += "   " + (name or ("HF CDN" if host.endswith(".hf.co") else host[:16]))
                stats = "   ".join(p.split("   ")[0] for p in parts[3:])
                self.sizes[kind].setText(stats)
            else:
                self.sizes[kind].setText("")
            self.labels[kind].setText(label)
            self.labels[kind].setToolTip(detail)
            self.changed.emit()

    def completed(self, error):
        task = self.sender()
        kind = task.kind
        task.wait()
        del self.tasks[kind]
        task.deleteLater()
        if kind == "runtime":
            self.clock.stop()
            self.runtime_error = error
            if not error:
                self.bars[kind].setRange(0, 4)
                self.bars[kind].setValue(4)
                previous_hip = self.settings.get("rocm")
                upgrading_amd = self.legacy_amd() and task.cuda == windows_amd.FLAVOR and not task.python
                self.settings["rocm"] = getattr(task, "rocm", None)
                self.settings["python"] = (
                    "" if task.python == str(bundled_python()) else task.python or str(managed_python(task.cuda))
                )
                if self.settings["rocm"]:
                    self.settings["rocm_python"] = self.settings["python"]
                else:
                    self.settings.pop("rocm_python", None)
                if (not task.python and sys.platform == "win32"
                        and bool(previous_hip) != bool(self.settings["rocm"])):
                    # Respect an explicit switch of installed backend even if
                    # the previous device preference was CPU or CUDA-only.
                    self.settings["device"] = "auto"
                    self.settings.pop("benchmark", None)
                if upgrading_amd:
                    self.settings.pop("benchmark", None)
                self.update_hint()
        if not error and (task.check_svc or task.checkpoint):
            if task.stopped.is_set():
                error = tr("已取消")
            elif task.check_svc:
                latest = task.checkpoint
                if latest["sha256"] == (task.local_digest or models.managed_files("svc", task.paths)[0]["sha256"]):
                    self.log.appendPlainText(tr("默认下载版本已是最新。") if "svc" in self.missing("svc")
                                             else tr("换声模型已是最新版本。"))
                else:
                    default = CATALOG["svc"]["files"][0]
                    self.svc_offer = (default if not task.local_digest and latest["sha256"] == default["sha256"]
                                      else latest)
                    self.log.appendPlainText(tr("发现新版换声模型，可选择「下载」。") if "svc" in self.missing("svc")
                                             else tr("发现新版换声模型，可选择「更新模型」。"))
                self.refresh()
                return
            else:
                marker = models.model_root(task.paths) / "svc/active.json"
                try:
                    if "revision" in task.checkpoint:
                        atomic_json(marker, task.checkpoint)
                    else:
                        marker.unlink(missing_ok=True)
                    self.svc_offer = None
                    task.installed.append("svc")
                except OSError as exc:
                    error = str(exc)
        for key in task.installed:
            self.settings["paths"].pop(key, None)
        if task.installed or (kind == "runtime" and not error):
            try:
                self.save()
                self.installed.emit()
            except OSError as exc:
                self.log.appendPlainText(str(exc))
        if error:
            self.log.appendPlainText(f"{OPS.get(kind, '')} {error}")
        elif kind == "runtime":
            self.log.appendPlainText(tr("环境已就绪") if task.python else tr("推理环境已安装"))
        else:
            self.log.appendPlainText(
                tr("「{}」安装完成").format(OPS[kind])
                if not self.missing(kind)
                else tr("校验完成，缺少的文件可点击「补齐」下载")
            )
        self.refresh()

    def shutdown(self):
        for task in self.tasks.values():
            task.cancel()
        return not self.tasks
