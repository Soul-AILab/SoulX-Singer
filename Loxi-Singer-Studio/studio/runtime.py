"""Hardware recommendations for the desktop shell, without importing PyTorch."""

import os
import json
from pathlib import Path
import re
import platform
import subprocess
import sys
from PySide6.QtCore import QObject, QRunnable, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QFrame,
    QSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)
from engine.flow_options import CFG, STEPS, flow_options, MEANFLOW_STEPS, distilled_steps
from .models import home, meanflow, inference_python, incomplete_runtime
from . import diagnostics, profiles, windows_amd
from .i18n import tr

OPS = {
    "svs": tr("歌声合成"),
    "transcribe": tr("歌声转录"),
    "svc": tr("换声"),
    "separate": tr("音伴分离"),
}


def query(*args):
    try:
        return subprocess.check_output(
            args,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def available_mib():
    try:
        if sys.platform == "darwin":
            stats = query("vm_stat")
            page = int(re.search(r"page size of (\d+)", stats)[1])
            # Inactive pages are reclaimable, not a promise of Metal allocations.
            pages = re.findall(r"Pages (?:free|inactive|speculative):\s+(\d+)", stats)
            return sum(map(int, pages)) * page // 2**20 if pages else None
        if sys.platform == "win32":
            import ctypes

            status = (ctypes.c_ulonglong * 8)()
            status[0] = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status[2] // 2**20
        else:
            with open("/proc/meminfo") as f:
                return (
                    int(next(x.split()[1] for x in f if x.startswith("MemAvailable:")))
                    // 1024
                )
    except (TypeError, AttributeError, StopIteration, ValueError, OSError):
        pass
    return None


def verified_rocm():
    """Only opt in after the selected runtime has executed a real HIP FP16 kernel."""
    windows = windows_amd.compatible_os()
    if not windows and (sys.platform != "linux" or not os.access("/dev/kfd", os.R_OK | os.W_OK)):
        return None
    try:
        settings = json.loads((home() / "settings.json").read_text(encoding="utf8"))
        chip, hip, free, total = settings["rocm"]
        exe = inference_python(settings)
        if not Path(exe).is_file() or incomplete_runtime(exe):
            return None
        if windows:
            if settings.get("rocm_python") != exe:
                return None
            return chip, "HIP " + hip, max(0, min(total, free)) // 2**20, total // 2**20
        # Refresh free VRAM for a uniquely identifiable adapter. Do not sum cards.
        cards = []
        for card in Path("/sys/class/drm").glob("card[0-9]*/device"):
            try:
                if (card / "vendor").read_text().strip() == "0x1002":
                    size = int((card / "mem_info_vram_total").read_text())
                    if abs(size - total) < 512 * 2**20:
                        cards.append(size - int((card / "mem_info_vram_used").read_text()))
            except (OSError, ValueError):
                continue
        if len(cards) == 1:
            free = cards[0]
        return chip, "HIP " + hip, max(0, min(total, free)) // 2**20, total // 2**20
    except (ValueError, TypeError, KeyError, OSError):
        return None


def detect():
    chip, memory, backend, free = platform.machine(), 0, "cpu", 0
    total, driver = 0, platform.release()
    if sys.platform == "darwin":
        chip = query("sysctl", "-n", "machdep.cpu.brand_string") or chip
        memory = int(query("sysctl", "-n", "hw.memsize") or 0) // 2**30
        if platform.machine() == "arm64":
            backend = "mps"
    else:
        if sys.platform == "win32":
            chip = os.getenv("PROCESSOR_IDENTIFIER", chip)
            import ctypes

            size = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(
                ctypes.byref(size)
            ):
                memory = size.value // 2**20
        else:
            memory = round(
                os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
            )
            try:
                with open("/proc/cpuinfo") as info:
                    chip = next(
                        x.split(":")[-1].strip() for x in info if "model name" in x
                    )
            except (OSError, StopIteration):
                pass
        gpu = query(
            "nvidia-smi",
            "--query-gpu=name,memory.free,memory.total,driver_version,uuid",
            "--format=csv,noheader,nounits",
        )
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        for index, line in enumerate(gpu.splitlines()):
            fields = [x.strip() for x in line.rsplit(",", 4)]
            if len(fields) != 5 or not all(x.isdigit() for x in fields[1:3]):
                continue
            if visible == str(index) or (
                visible.startswith("GPU-") and fields[4].startswith(visible)
            ):
                chip, backend, free, total, driver = (
                    fields[0],
                    "cuda",
                    int(fields[1]),
                    int(fields[2]),
                    fields[3],
                )
                break
    rocm = verified_rocm()
    if rocm:
        chip, driver, free, total = rocm
        backend = "cuda"  # torch.cuda is also the PyTorch HIP device API.
    amd = {}
    if windows_amd.compatible_os():
        cards = list(windows_amd.adapters())
        if cards:
            amd["amd_adapter"] = cards[0]
            devices = windows_amd.devices(cards, windows_amd.processor())
            amd["amd_candidate"] = next(iter(devices.values()), "")
            amd["amd_targets"] = tuple(devices)
            amd["amd_needs_update"] = sys.getwindowsversion().build < 26200
    return dict(
        **amd,
        rocm=bool(rocm),
        backend=backend,
        chip=chip,
        memory=memory,
        free=free,
        total=total,
        driver=driver,
        available=available_mib(),
    )


def plan(hw, settings):
    profile, source = profiles.resolve(hw, settings)
    label = profiles.display(profile, hw).replace("Apple GPU", "MPS")
    if profile == profiles.AUTO:
        label = tr("检测设备…")
    if source == "实测":
        label += tr(" · 实测")
    return label


def estimate(hw, settings):
    profile, source = profiles.resolve(hw, settings)
    if profile == profiles.AUTO:
        return tr("正在检测可用内存…")
    row = settings["benchmark"]["rows"][profile.key] if source == "实测" else None
    required = profiles.needs(profile, row)
    unit = (
        tr("显存")
        if profile.device == "cuda"
        else tr("统一内存")
        if hw.get("backend") == "mps"
        else tr("内存")
    )
    warning = profiles.blocked(hw, profile, row)
    text = tr("短句建议可用{} ≥ {} GiB").format(unit, f'{required / 1024:.2f}')
    if source == "显存紧张":
        text = tr("显存紧张，改用 CPU · ") + text
    elif source == "余量不足":
        text = tr("实测模式余量不足，改用 CPU · ") + text
    return text + (f" · {warning}" if warning else tr(" · 长句需要更多余量"))


class Result(QObject):
    ready = Signal(object)


class Probe(QRunnable):
    def __init__(self, fn, slot):
        super().__init__()
        self.fn, self.signals = fn, Result()
        self.signals.ready.connect(slot)

    def run(self):
        try:
            result = self.fn()
        except Exception as e:
            result = str(e)
        from shiboken6 import isValid
        if isValid(self.signals):
            self.signals.ready.emit(result)


def describe(hw):
    if not hw:
        return tr("正在检测本机硬件…")
    mem = hw["memory"]
    label = tr("统一内存") if hw["backend"] == "mps" else tr("内存")
    detail = f"{label} {mem} GiB"
    if hw.get("available") is not None:
        detail += tr("（约 {} 可用）").format(f"{hw['available'] / 1024:.1f}")
    if hw["backend"] == "cuda":
        detail += tr("  ·  可用显存 {} / {} GiB").format(f"{hw['free'] / 1024:.1f}", f"{hw.get('total', 0) / 1024:.1f}")
    return f"{platform.system()}  ·  {hw['chip']}  ·  {detail}"


def singer_options(settings, kind, render=False):
    if not meanflow(kind, settings.get("paths", {})):
        return flow_options(settings.get(kind + "_flow"))
    key = "render" if kind == "svs" and render else kind
    return dict(steps=distilled_steps(settings.get(key + "_mf_steps")), cfg=0.0)


class FlowControls(QFrame):
    def __init__(self, settings):
        super().__init__(objectName="panel")
        grid = QGridLayout(self)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        self.rows = {}
        self.distilled = {}
        headers = (tr("模型"), tr("推理步数"), "CFG Scale")
        for col, title in enumerate(headers):
            grid.addWidget(QLabel(title, objectName="fieldlabel"), 0, col)
            grid.setColumnStretch(col, 1)
        for kind in ("svs", "svc"):
            if meanflow(kind, settings.get("paths", {})):
                if kind == "svs":
                    self.add_distilled(grid, settings, "svs", tr("SVS · 编辑试听"))
                    self.add_distilled(grid, settings, "render", tr("SVS · 渲染与导出"))
                else:
                    self.add_distilled(grid, settings, "svc", tr("SVC · 换声"))
                continue
            steps, cfg = QSpinBox(), QDoubleSpinBox()
            steps.setRange(*STEPS)
            cfg.setRange(*CFG)
            cfg.setDecimals(2)
            cfg.setSingleStep(0.1)
            name = OPS[kind] + " · " + kind.upper()
            self.rows[kind] = steps, cfg
            self.set_values(kind, settings.get(kind + "_flow"))
            steps.setAccessibleName(name + " " + headers[1])
            cfg.setAccessibleName(name + " " + headers[2])
            self.add_row(grid, kind, name, steps, cfg)
        tips = []
        if "svs" in self.distilled:
            tips.append(tr("默认 4 步。试听可选 2 步，渲染与导出共用同一设置。"))
        if self.rows:
            tips.append(tr("可编辑的 CFG Scale 设为 0 时关闭引导。"))
        hint = QLabel("\n".join(tips), objectName="fieldlabel")
        hint.setWordWrap(True)
        grid.addWidget(hint, grid.rowCount(), 0, 1, 4)

    def add_distilled(self, grid, settings, kind, name):
        steps = QComboBox()
        steps.setAccessibleName(name + " " + tr("推理步数"))
        for n in MEANFLOW_STEPS:
            steps.addItem(str(n), n)
        self.distilled[kind] = steps
        self.set_values(kind, settings.get(kind + "_mf_steps"))
        # Guidance is distilled. The runtime's zero disables extra guidance,
        # it is not the model's learned scale.
        fixed = QLabel(tr("模型内置"), objectName="fieldlabel")
        fixed.setAccessibleName(name + " CFG Scale · " + fixed.text())
        fixed.setEnabled(False)
        self.add_row(grid, kind, name, steps, fixed)

    def add_row(self, grid, kind, name, steps, cfg):
        row = grid.rowCount()
        reset = QPushButton(tr("恢复默认"))
        reset.setAutoDefault(False)
        reset.clicked.connect(lambda checked=False: self.set_values(kind, None))
        reset.setAccessibleName(name + " " + reset.text())
        for col, item in enumerate((QLabel(name), steps, cfg, reset)):
            grid.addWidget(item, row, col)

    def set_values(self, kind, values):
        if kind in self.distilled:
            combo = self.distilled[kind]
            combo.setCurrentIndex(combo.findData(distilled_steps(values)))
            return
        steps, cfg = self.rows[kind]
        options = flow_options(values)
        steps.setValue(options["steps"])
        cfg.setValue(options["cfg"])

    def values(self):
        values = {kind + "_flow": dict(steps=steps.value(), cfg=cfg.value())
                  for kind, (steps, cfg) in self.rows.items()}
        values.update({k + "_mf_steps": v.currentData() for k, v in self.distilled.items()})
        return values


class RuntimeDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle(tr("推理设置"))
        self.setMinimumWidth(640)
        self.hw = window.hardware
        settings = window.settings
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(9)
        box.addWidget(QLabel(tr("本地推理"), objectName="section"))
        self.chip = QLabel(describe(self.hw))
        self.chip.setWordWrap(True)
        box.addWidget(self.chip)
        self.profile = QComboBox()
        gpu = "mps" if sys.platform == "darwin" else "cuda"
        selected, _ = profiles.resolve(self.hw, settings)
        for mode in [profiles.AUTO, *profiles.OPTIONS]:
            if not profiles.supported(mode, self.hw, settings):
                continue
            if mode.device in ("auto", gpu, "cpu"):
                self.profile.addItem(profiles.display(mode, self.hw), mode.settings())
                if profiles.manual(settings) != profiles.AUTO and selected == mode:
                    self.profile.setCurrentIndex(self.profile.count() - 1)
        self.local = QLabel()
        self.local.setWordWrap(True)
        self.profile.currentIndexChanged.connect(self.refresh_plan)
        controls = QHBoxLayout()
        controls.addWidget(self.profile, 1)
        self.bench = QPushButton(tr("性能评测…"))
        self.bench.clicked.connect(self.benchmark)
        controls.addWidget(self.bench)
        box.addLayout(controls)
        box.addWidget(self.local)
        self.advanced = QPushButton()
        self.advanced.setAutoDefault(False)
        self.advanced.setCheckable(True)
        self.flow = FlowControls(settings)
        box.addWidget(self.advanced)
        box.addWidget(self.flow)
        self.advanced.toggled.connect(self.toggle_flow)
        self.toggle_flow(False)
        self.busy_hint = QLabel(
            tr("当前任务继续使用原设置。更改从下一次推理生效，性能评测需等当前任务结束。"),
            objectName="fieldlabel",
        )
        self.busy_hint.setWordWrap(True)
        box.addWidget(self.busy_hint)
        self.refresh_busy()
        # Auto synthesis can also start while the settings dialog is open.
        self.poll = QTimer(self, interval=250)
        self.poll.timeout.connect(self.refresh_busy)
        self.poll.start()
        self.refresh_plan()
        # Never target a short-lived dialog from an asynchronous hardware probe.
        # The workbench owns detection and publishes updates on the GUI thread.
        window.hardware_changed.connect(self.found)
        self.finished.connect(self.finish_dialog)
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Ok).setText(tr("应用"))
        actions.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        actions.accepted.connect(self.apply)
        actions.rejected.connect(self.reject)
        box.addWidget(actions)

    def toggle_flow(self, expanded):
        self.advanced.setText(("▾  " if expanded else "▸  ") + tr("高级参数"))
        self.flow.setVisible(expanded)
        if self.isVisible():
            self.adjustSize()

    def refresh_busy(self):
        busy = self.parent().worker.busy
        self.busy_hint.setVisible(busy)
        self.bench.setEnabled(not busy)

    @Slot(int)
    def finish_dialog(self, result):
        self.poll.stop()
        self.parent().hardware_changed.disconnect(self.found)

    @Slot(dict)
    def found(self, result):
        if result:
            self.hw = result
            self.chip.setText(describe(result))
            self.refresh_plan()

    def benchmark(self):
        if self.parent().benchmark(self):
            self.profile.setCurrentIndex(0)
        self.found(self.parent().hardware)

    def refresh_plan(self):
        config = dict(self.parent().settings, **self.profile.currentData())
        strategy = plan(self.hw, config)
        self.local.setText(
            tr("合成策略   {}\n{}").format(strategy, estimate(self.hw, config))
        )

    def apply(self):
        window = self.parent()
        previous = window.settings.copy()
        old_profile = profiles.resolve(self.hw, previous)[0]
        window.settings.update(self.profile.currentData())
        new_profile = profiles.resolve(self.hw, window.settings)[0]
        window.settings.update(self.flow.values())
        try:
            window.settings_save()
        except OSError:
            window.settings.clear()
            window.settings.update(previous)
            self.local.setText(tr("无法保存设置，请检查用户目录的写入权限。"))
            return
        if old_profile != new_profile:
            diagnostics.record("profile.changed", device=new_profile.device,
                               mps_fp16=bool(window.settings.get("mps_fp16")))
        # Submitted jobs already contain a snapshot of their inference options.
        # Cancelling here also used to discard pending renders and waiting playback.
        if not window.worker.busy and old_profile != new_profile:
            # The engine keys each singer by precision. Switching FP32/FP16 on
            # the same device requires no synchronous process teardown in Qt.
            if old_profile.device != new_profile.device:
                window.worker.stop()
            window.actual_device = ""
            window.update_device_label()
        window.update_strategy()
        self.accept()
