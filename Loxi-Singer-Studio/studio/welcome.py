"""First-run guide. The model library owns all work, including after dismissal."""

from pathlib import Path

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)
from PySide6.QtCore import Qt

from .i18n import tr
from . import windows_amd
from .model_storage import LocationRow
from .models import bundled_python, incomplete_runtime, inference_python, managed_python


class Welcome(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle(tr("快速开始"))
        self.setMinimumWidth(620)
        lib = self.lib = window.model_library()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        hero = QHBoxLayout()
        hero.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(QPixmap("loxi:loxi.png").scaled(
            72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
        hero.addWidget(logo)
        title = QVBoxLayout()
        title.addWidget(QLabel(tr("欢迎使用 Loxi Singer Studio"), objectName="wordmark"))
        title.addWidget(QLabel(tr("从《山谷来风》开始，试着让第一句歌词唱起来。")))
        hero.addLayout(title, 1)
        layout.addLayout(hero)

        panel = QFrame(objectName="panel")
        setup = QVBoxLayout(panel)
        setup.setContentsMargins(18, 16, 18, 16)
        setup.setSpacing(10)
        setup.addWidget(QLabel(tr("本地推理环境"), objectName="section"))
        self.state = QLabel(objectName="fieldlabel")
        self.state.setWordWrap(True)
        setup.addWidget(self.state)
        self.bar = lib.new_bar()
        setup.addWidget(self.bar)
        row = QHBoxLayout()
        self.backend = QComboBox()
        self.backend.setModel(lib.backend.model())
        self.backend.setCurrentIndex(lib.backend.currentIndex())
        self.backend.activated.connect(lib.backend_chosen)
        self.channel = QComboBox()
        self.channel.setModel(lib.channel.model())
        self.channel.activated.connect(lib.channel.setCurrentIndex)
        # Leave room for the full driver version and the localized source label.
        for combo in (self.backend, self.channel):
            combo.setMinimumWidth(combo.sizeHint().width() + 8)
        self.install = QPushButton(tr("安装环境"), objectName="accent")
        self.install.clicked.connect(lambda: lib.start("runtime"))
        self.choose = QPushButton(tr("选择已有 Python"))
        self.choose.clicked.connect(lib.choose_python)
        self.cancel = QPushButton(tr("取消"))
        self.cancel.clicked.connect(lambda: lib.cancel("runtime"))
        for widget in (self.backend, self.channel, self.install, self.choose, self.cancel):
            row.addWidget(widget)
        setup.addLayout(row)
        self.amd_hint = QLabel(objectName="fieldlabel")
        self.amd_hint.setWordWrap(True)
        setup.addWidget(self.amd_hint)
        setup.addSpacing(4)
        models = QHBoxLayout()
        models.addWidget(QLabel(tr("歌声合成模型"), objectName="section"))
        models.addStretch()
        self.model = QLabel(objectName="fieldlabel")
        models.addWidget(self.model)
        self.source = QComboBox()
        self.source.setModel(lib.source.model())
        self.source.setAccessibleName(tr("下载源"))
        self.source.setToolTip(lib.source.toolTip())
        self.source.activated.connect(lib.source.setCurrentIndex)
        models.addWidget(self.source)
        self.download = QPushButton()
        self.download.clicked.connect(lib.install_buttons["svs"].click)
        models.addWidget(self.download)
        setup.addLayout(models)
        setup.addWidget(LocationRow(lib))
        setup.addWidget(QLabel(tr("可同时安装和下载。进入工作台后，进度可在「模型库」查看。"),
                               objectName="fieldlabel"))
        layout.addWidget(panel)
        for i, (name, tip) in enumerate((
            (tr("听旋律"), tr("在轨道头选「钢琴」，按空格播放或暂停，无需模型。")),
            (tr("改歌词"), tr("在钢琴卷帘里双击音符，输入歌词，按回车确认。")),
            (tr("合成歌声"), tr("环境和模型就绪后，选参考音色，点击「合成歌声」，切回「人声」试听。")),
            (tr("其他能力"), tr("如有需要，可从音频轨中分离人声与伴奏。\n人声轨支持 MIDI 和歌词转录，也可用 SVC 换声。")),
        ), 1):
            line = QHBoxLayout()
            label = QLabel(f"0{i}    {name}", objectName="section")
            label.setMinimumWidth(116)
            line.addWidget(label)
            detail = QLabel(tip)
            detail.setWordWrap(True)
            line.addWidget(detail, 1)
            layout.addLayout(line)
        footer = QHBoxLayout()
        footer.addWidget(QLabel(tr("随时从「设置 → 快速开始」重新查看。"), objectName="fieldlabel"))
        footer.addStretch()
        self.enter = QPushButton(objectName="accent")
        self.enter.clicked.connect(self.accept)
        self.enter.setDefault(True)
        footer.addWidget(self.enter)
        layout.addLayout(footer)
        self.checked = False
        lib.changed.connect(self.refresh)
        if not lib.tasks.get("runtime") and not window.worker.busy:
            for path in (Path(inference_python(window.settings)), bundled_python(), managed_python()):
                if path.is_file() and not incomplete_runtime(path):
                    lib.start("runtime", python=str(path))
                    break
        self.refresh()
        # Account for wrapped instructions before Qt sizes the setup panel.
        self.ensurePolished()
        self.setMinimumWidth(max(self.minimumWidth(), layout.minimumSize().width()))
        self.setMinimumHeight(layout.totalHeightForWidth(self.minimumWidth()))

    def refresh(self):
        lib = self.lib
        task = lib.tasks.get("runtime")
        self.backend.setCurrentIndex(lib.backend.currentIndex())
        self.channel.setCurrentIndex(lib.channel.currentIndex())
        self.source.setCurrentIndex(lib.source.currentIndex())
        self.source.setEnabled("svs" not in lib.tasks)
        self.backend.setToolTip(lib.backend.toolTip())
        if task:
            self.checked = True
            self.state.setText(lib.runtime.text())
            source = lib.bars["runtime"]
            self.bar.setRange(0, source.maximum() if not task.python else 0)
            self.bar.setValue(source.value())
            self.cancel.setEnabled(not task.stopped.is_set())
        elif lib.runtime_error:
            self.state.setText(lib.runtime_error if self.backend.currentData() == windows_amd.FLAVOR else
                               tr("环境未就绪。可重试，或进入「模型库」查看安装日志。"))
        elif self.checked:
            self.state.setText(tr("已验证，可以在本机运行推理。"))
        else:
            self.state.setText(tr("合成、转录、换声和分离共用一套环境，只需安装一次。"))
        ready = self.checked and not task and not lib.runtime_error
        self.bar.setVisible(bool(task))
        self.cancel.setVisible(bool(task))
        self.choose.setVisible(not task and not ready)
        offer_amd = bool(lib.amd_candidate and (not lib.settings.get("rocm") or lib.legacy_amd())
                         and lib.backend.currentData() == windows_amd.FLAVOR)
        self.backend.setVisible(not task and (not ready or offer_amd) and not bundled_python().is_file())
        self.amd_hint.setText(lib.amd_hint.text())
        self.amd_hint.setVisible(not self.backend.isHidden() and bool(self.amd_hint.text()))
        self.install.setVisible(not self.backend.isHidden())
        self.channel.setVisible(not self.backend.isHidden())
        button = lib.install_buttons["svs"]
        self.download.setText(button.text())
        self.download.setEnabled(button.isEnabled())
        detail = lib.sizes["svs"].text()
        if "svs" in lib.tasks:
            detail = lib.labels["svs"].text() + ("\n" + detail if "MiB/s" in detail else "")
        self.model.setText(detail)
        self.enter.setText(tr("进入工作台") if ready else tr("先进入编辑器"))
