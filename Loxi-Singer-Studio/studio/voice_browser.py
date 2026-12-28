"""Audition and prepare reference takes independently of project playback."""

from dataclasses import replace
from pathlib import Path
import tempfile

from . import theme
from PySide6.QtCore import Qt, QSize, QSignalBlocker
from PySide6.QtGui import QColor, QFontMetrics, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
import soundfile as sf

from . import audio, presets, voices
from .file_drop import MIDI, drop_paths
from .models import LOCAL_MODELS
from .prompt_view import PromptWave, stamp
from .score import LANGUAGES, atomic_json
from .i18n import tr


class Words(QStyledItemDelegate):
    """Two aligned lines per word. Keep melismas together as one seek target."""

    def paint(self, p, opt, index):
        p.save()
        box = opt.rect.adjusted(1, 2, -1, -2)
        on = index.row() == self.parent().currentRow()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.colors()["active"] if on else theme.colors()["soft"]))
        p.drawRoundedRect(box, 6, 6)
        word, phone = index.data().split("\n", 1)
        font = opt.font
        for i, text in enumerate((word, phone)):
            font.setPixelSize(11 if i else 15)
            p.setFont(font)
            p.setPen(QColor(theme.colors()["activeText"] if on else theme.colors()["muted"] if i else theme.colors()["text"]))
            rect = box.adjusted(4, 2 + 21 * i, -4, -18 + 16 * i)
            p.drawText(
                rect,
                Qt.AlignCenter,
                QFontMetrics(font).elidedText(text, Qt.ElideRight, rect.width()),
            )
        p.restore()


class AddVocal(QDialog):
    """Copy the selected dry clip; never infer lyrics or upload on import."""

    def __init__(self, window, track, clip):
        super().__init__(window)
        self.setWindowTitle(tr("添加至音色库"))
        self.setMinimumWidth(370)
        self.clip = clip
        self.result_path = None
        form = QFormLayout(self)
        self.target = QComboBox()
        self.target.addItem(tr("新建歌手"))
        for singer in voices.catalog():
            if singer.folder:
                self.target.addItem(singer.name, singer)
        self.name = QLineEdit(track.name)
        self.name.setMaxLength(40)
        self.language = QComboBox()
        for code, label in LANGUAGES.items():
            self.language.addItem(label, code)
        self.language.setCurrentIndex(self.language.findData(track.language))
        self.title = QLineEdit(clip.name)
        self.title.setMaxLength(60)
        form.addRow(tr("添加到"), self.target)
        form.addRow(tr("歌手名"), self.name)
        form.addRow(tr("录音语言"), self.language)
        form.addRow(tr("录音名"), self.title)
        note = QLabel(tr("复制片段原声到本机，随后可裁剪和转录。"), objectName="fieldlabel")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        buttons.button(QDialogButtonBox.Ok).setText(tr("添加至音色库"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.target.currentIndexChanged.connect(self.sync)
        self.name.selectAll()
        self.name.setFocus()

    def sync(self):
        singer = self.target.currentData()
        self.layout().setRowVisible(self.name, not singer)
        self.language.setEnabled(not singer)
        if singer:
            self.language.setCurrentIndex(self.language.findData(singer.language))

    def accept(self):
        try:
            singer = self.target.currentData() or voices.new_singer(
                self.name.text(), self.language.currentData()
            )
            updated = voices.import_takes(singer, [self.clip.path],
                                          title=self.title.text().strip() or self.clip.name)
            self.result_path = updated.takes[-1].path
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, tr("添加至音色库"), str(exc))
            return
        super().accept()


class LyricsEditor(QDialog):
    def __init__(self, browser, index):
        super().__init__(browser)
        self.setWindowTitle(tr("编辑歌词与发音") + " · " + browser.take.name)
        self.resize(560, 490)
        self.words = browser.words
        self.singer, self.take = browser.singer, browser.take
        self.result_path = None
        body = QVBoxLayout(self)
        hint = QLabel(tr("每行一个字或单词。发音留空可自动推断。转音同步更新，时值和 F0 不变。"))
        hint.setWordWrap(True)
        body.addWidget(hint)
        self.table = table = QTableWidget(len(self.words), 3)
        table.setHorizontalHeaderLabels([tr("时间"), tr("歌词"), tr("发音")])
        table.horizontalHeader().setStretchLastSection(True)
        table.setColumnWidth(0, 108)
        table.setColumnWidth(1, 150)
        table.verticalHeader().setDefaultSectionSize(32)
        theme.style(table, "QTableWidget {background:$surface;gridline-color:$border;selection-background-color:$accent;selection-color:$contrast;} QHeaderView::section {background:$soft;color:$dim;padding:5px;border:0;}")
        for i, w in enumerate(self.words):
            when = QTableWidgetItem(stamp(w.start))
            when.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            table.setItem(i, 0, when)
            table.setItem(i, 1, QTableWidgetItem(w.text))
            table.setItem(i, 2, QTableWidgetItem(w.phone))
        body.addWidget(table)
        table.cellChanged.connect(self.lyric_changed)
        table.setCurrentCell(max(0, index), 1)
        self.feedback = QLabel(tr("保存后可应用到 MIDI 轨，原工程的引用会保留。"))
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.PlainText)
        body.addWidget(self.feedback)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        buttons.button(QDialogButtonBox.Save).setText(
            tr("保存") if self.singer.folder else tr("另存为我的歌手")
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        body.addWidget(buttons)

    def lyric_changed(self, row, col):
        if col == 1:
            phone = self.table.item(row, 2)
            word = self.words[row]
            if phone.text() in ("", word.phone):
                phone.setText(word.phone if self.table.item(row, 1).text().strip() == word.text else "")

    def accept(self):
        changes = {}
        for i, word in enumerate(self.words):
            text, phone = (self.table.item(i, j).text().strip() for j in (1, 2))
            if (text, phone) != (word.text, word.phone):
                try:
                    voices.word_phone(text, phone, self.singer.language)
                except ValueError as exc:
                    self.feedback.setText(tr("第 {} 行 · {}").format(i + 1, exc))
                    self.table.setCurrentCell(i, 2 if text else 1)
                    return
                changes[i] = text, phone
        if changes:
            try:
                self.result_path = voices.edit_annotation(self.singer, self.take, self.words, changes)
            except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
                self.feedback.setText(str(exc))
                return
        super().accept()


class VoiceBrowser(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.studio = window
        self.setWindowTitle(tr("音色库"))
        self.resize(916, 622)
        self.setAcceptDrops(True)
        self.singer = self.take = None
        self.words = []
        self.busy = False
        self.tmp = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)
        top = QHBoxLayout()
        self.heading = QLabel(objectName="section")
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(tr("搜索歌手或录音"))
        self.lang = QComboBox()
        self.lang.addItem(tr("全部语言"), "")
        for lang in LANGUAGES:
            self.lang.addItem(LANGUAGES[lang], lang)
        self.add = QPushButton(tr("＋ 导入歌手"))
        self.add.clicked.connect(lambda: self.create_singer())
        self.add.setToolTip(tr("可一次选择多条录音，也可拖入音频文件"))
        top.addWidget(self.heading)
        top.addWidget(self.search, 1)
        top.addWidget(self.lang)
        top.addWidget(self.add)
        outer.addLayout(top)
        main = QHBoxLayout()
        main.setSpacing(12)
        outer.addLayout(main, 1)
        left = QVBoxLayout()
        self.source = QComboBox()
        self.source.addItems([tr("全部歌手"), tr("我的歌手"), tr("内置歌手")])
        self.items = QListWidget()
        self.items.setFixedWidth(211)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        left.addWidget(self.source)
        self.items.itemDoubleClicked.connect(lambda _: self.rename(True) if self.more.isVisible() else None)
        self.items.setContextMenuPolicy(Qt.CustomContextMenu)
        self.items.customContextMenuRequested.connect(self.manage_at)
        left.addWidget(self.items, 1)
        self.restore = QPushButton(tr("恢复内置音色…"))
        self.restore.clicked.connect(self.restore_builtin)
        left.addWidget(self.restore)
        main.addLayout(left)
        self.panel = QFrame(objectName="panel")
        body = QVBoxLayout(self.panel)
        body.setContentsMargins(16, 14, 16, 14)
        body.setSpacing(9)
        main.addWidget(self.panel, 1)
        title = QHBoxLayout()
        self.title = QLabel(objectName="project")
        self.title.setTextFormat(Qt.PlainText)
        self.info = QLabel(objectName="fieldlabel")
        title.addWidget(self.title, 1)
        title.addWidget(self.info)
        body.addLayout(title)
        takes = QHBoxLayout()
        self.variant = QComboBox()
        self.variant.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.variant.setMinimumContentsLength(10)
        self.append = QPushButton(tr("＋ 添加录音"))
        self.append.clicked.connect(self.add_recordings)
        self.append.setToolTip(tr("可多选，也可把录音拖到此窗口加入当前歌手"))
        self.more = QPushButton(tr("管理"))
        menu = QMenu(self.more)
        menu.addAction(tr("重命名歌手…"), lambda: self.rename(True))
        menu.addAction(tr("重命名录音…"), lambda: self.rename(False))
        menu.addSeparator()
        menu.addAction(tr("从音色库移除录音…"), self.remove_take)
        menu.addAction(tr("从音色库移除歌手…"), self.remove_singer)
        self.more.setMenu(menu)
        takes.addWidget(self.variant, 1)
        takes.addWidget(self.append)
        takes.addWidget(self.more)
        body.addLayout(takes)
        self.listen = QPushButton(tr("试听"))
        self.preview = PromptWave(audio.Player(), self.listen)
        self.preview.error.connect(self.message)
        body.addWidget(self.preview)
        controls = QHBoxLayout()
        self.listen.clicked.connect(self.preview.play)
        controls.addWidget(self.listen)
        reset = QPushButton(tr("归位"))
        reset.clicked.connect(lambda: self.preview.stop())
        controls.addWidget(reset)
        controls.addStretch()
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for label, spin in ((tr("入点"), self.start), (tr("出点"), self.end)):
            controls.addWidget(QLabel(label, objectName="fieldlabel"))
            spin.setDecimals(3)
            spin.setSuffix(" s")
            spin.setSingleStep(0.05)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.change_range)
            controls.addWidget(spin)
        full = QPushButton(tr("全选"))
        full.clicked.connect(lambda: self.preview.select(0, self.preview.duration))
        controls.addWidget(full)
        self.crop = QPushButton(tr("另存选段"))
        self.crop.clicked.connect(self.save_crop)
        controls.addWidget(self.crop)
        body.addLayout(controls)
        row = QHBoxLayout()
        self.detail = QLabel(objectName="section")
        row.addWidget(self.detail, 1)
        self.edit = QPushButton(tr("编辑歌词与发音"))
        self.edit.clicked.connect(lambda: self.edit_words(self.lyrics.currentRow()))
        row.addWidget(self.edit)
        self.transcribe = QPushButton()
        self.transcribe.clicked.connect(self.start_job)
        row.addWidget(self.transcribe)
        body.addLayout(row)
        self.lyrics = QListWidget()
        self.lyrics.setFlow(QListView.LeftToRight)
        self.lyrics.setWrapping(True)
        self.lyrics.setResizeMode(QListView.Adjust)
        self.lyrics.setMovement(QListView.Static)
        self.lyrics.setSelectionMode(QAbstractItemView.NoSelection)
        self.lyrics.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.lyrics.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        theme.style(self.lyrics,
            "QListWidget {padding:6px;background:$surface;} QListWidget::item {margin:0;padding:0;}"
        )
        self.lyrics.setItemDelegate(Words(self.lyrics))
        self.lyrics.setCursor(Qt.PointingHandCursor)
        self.lyrics.setMinimumHeight(110)
        self.lyrics.itemClicked.connect(self.seek_word)
        self.lyrics.itemDoubleClicked.connect(lambda item: self.edit_words(self.lyrics.row(item)))
        body.addWidget(self.lyrics, 1)
        self.empty = QLabel(
            tr("转录这条干声后，可查看逐字歌词、发音与音高。\n建议截取一句清晰、无伴奏的演唱。"),
            objectName="fieldlabel",
        )
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setMinimumHeight(110)
        body.addWidget(self.empty, 1)
        footer = QHBoxLayout()
        self.hint = QLabel(objectName="fieldlabel")
        self.hint.setTextFormat(Qt.PlainText)
        self.hint.setWordWrap(True)
        footer.addWidget(self.hint, 1)
        self.cancel = QPushButton(tr("取消转录"))
        self.cancel.hide()
        self.cancel.clicked.connect(self.cancel_job)
        footer.addWidget(self.cancel)
        self.use = QPushButton(tr("应用到当前 MIDI 轨"), objectName="accent")
        self.use.clicked.connect(self.insert)
        footer.addWidget(self.use)
        if window.pair()[0].kind != "midi":
            self.use.hide()
            done = QPushButton(tr("完成"), objectName="accent")
            done.clicked.connect(self.accept)
            footer.addWidget(done)
        outer.addLayout(footer)
        self.locked = (
            self.source,
            self.restore,
            self.items,
            self.search,
            self.lang,
            self.add,
            self.panel,
        )
        self.preview.bounds.connect(self.bounds_changed)
        self.preview.moved.connect(self.highlight)
        self.items.currentRowChanged.connect(self.select)
        self.variant.currentIndexChanged.connect(self.recording)
        self.search.textChanged.connect(self.refresh)
        self.lang.currentIndexChanged.connect(self.refresh)
        self.source.currentIndexChanged.connect(self.refresh)
        self.finished.connect(self.cleanup)
        self.space = QShortcut(QKeySequence("Space"), self)
        self.space.activated.connect(self.toggle)
        self.search.installEventFilter(self)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.reload(Path(window.pair()[0].reference or presets.DEFAULT))
        self.items.setFocus()

    def eventFilter(self, obj, event):
        if obj is self.search:
            if event.type() == event.Type.FocusIn:
                self.space.setEnabled(False)
            elif event.type() == event.Type.FocusOut:
                self.space.setEnabled(True)
        return super().eventFilter(obj, event)

    def toggle(self):
        if self.listen.isEnabled() and not self.search.hasFocus():
            self.preview.play()

    def message(self, msg):
        self.hint.setToolTip(msg)
        self.hint.setText(msg if len(msg) <= 96 else msg[:93] + "…")

    def reload(self, target):
        self.catalog = voices.catalog()
        track = self.studio.pair()[0]
        current = Path(track.reference or presets.DEFAULT)
        self.restore.setVisible(bool(presets.preferences()))
        if (track.kind == "midi" and current.parent != presets.DIRECTORY
                and not presets.is_personal(current)
                and not any(current == t.path for s in self.catalog for t in s.takes)):
            ann = Path(track.annotation) if track.annotation else None
            take = voices.Take(presets.label(current), current, ann)
            lang = track.language
            self.catalog.insert(
                0, voices.Singer(tr("当前轨道 · ") + track.name, lang, (take,))
            )
        for widget in (self.search, self.lang, self.source):
            with QSignalBlocker(widget):
                if widget == self.search:
                    widget.clear()
                else:
                    widget.setCurrentIndex(0)
        self.refresh()
        for i, singer in enumerate(self.filtered):
            for j, take in enumerate(singer.takes):
                if target == take.path:
                    self.items.setCurrentRow(i)
                    self.variant.setCurrentIndex(j)
                    return

    def refresh(self, *_):
        match = self.search.text().casefold().strip()
        lang = self.lang.currentData()
        group = self.source.currentIndex()
        self.filtered = []
        with QSignalBlocker(self.items):
            self.items.clear()
            for singer in self.catalog:
                if (lang and singer.language != lang) or (
                    group and (group == 1) != bool(singer.folder)
                ):
                    continue
                if (
                    match
                    not in " ".join(
                        [
                            singer.name,
                            *(t.name for t in singer.takes),
                            singer.takes[0].path.stem,
                        ]
                    ).casefold()
                ):
                    continue
                self.filtered.append(singer)
                label = singer.name
                if singer.folder:
                    label += tr("   ·   {} 条").format(len(singer.takes))
                self.items.addItem(label)
                self.items.item(self.items.count() - 1).setToolTip(label)
            self.items.setCurrentRow(0)
        self.heading.setText(tr("音色库   {}").format(len(self.filtered)))
        self.select(self.items.currentRow())

    def select(self, i):
        self.preview.stop()
        self.singer = self.filtered[i] if 0 <= i < len(self.filtered) else None
        self.take = None
        self.panel.setEnabled(bool(self.singer))
        if not self.singer:
            self.use.setEnabled(False)
            self.title.setText(tr("没有匹配的歌手"))
            self.info.clear()
            self.variant.clear()
            self.show_words([], [])
            self.preview.load(None)
            self.message(tr("试试其他关键词，或导入歌手及录音。"))
            return
        s = self.singer
        self.title.setText(
            self.title.fontMetrics().elidedText(s.name, Qt.ElideRight, 245)
        )
        self.title.setTextFormat(Qt.PlainText)
        self.title.setToolTip(s.name)
        self.append.setVisible(bool(s.folder))
        self.more.setVisible(bool(s.folder or s.builtin))
        with QSignalBlocker(self.variant):
            self.variant.clear()
            self.variant.addItems(
                [f"{j + 1:02}    {t.name}" for j, t in enumerate(s.takes)]
            )
        self.recording(0)

    def recording(self, index):
        if index < 0 or not self.singer:
            return
        take = self.take = self.singer.takes[index]
        self.variant.setToolTip(take.name)
        self.annotated = False
        try:
            meta = sf.info(take.path)
            self.info.setText(
                tr("{}   ·   {} kHz   ·   {}   ·   {} 秒").format(LANGUAGES[self.singer.language], f'{meta.samplerate / 1000:g}', meta.format, f'{meta.duration:.2f}')
            )
            words, curve = [], []
            ann = take.annotation or take.path.with_suffix(".json")
            if ann.exists():
                words, curve = voices.timeline(ann)
                self.annotated = bool(words)
            self.show_words(words, curve)
            self.preview.load(take.path, curve)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self.info.clear()
            self.show_words([], [])
            self.preview.load(None)
            self.message(tr("无法读取录音或标注：") + str(exc))

    def show_words(self, words, curve):
        self.words = words
        self.lyrics.clear()
        self.lyrics.setVisible(bool(words))
        self.edit.setVisible(bool(words))
        self.empty.setVisible(not words)
        count = (
            f"   ·   {len(words)} " + (tr("词") if self.singer.language == "en" else tr("字"))
            if words
            else ""
        )
        self.detail.setText(tr("歌词与发音") + count + ("    /    F0" if curve else ""))
        for word in words:
            phone = word.phone.partition("_")[2] or word.phone
            item = QListWidgetItem(word.text + "\n" + phone)
            item.setSizeHint(
                QSize(
                    max(48, min(180, max(len(phone) * 7, len(word.text) * 10) + 16)), 49
                )
            )
            item.setToolTip(
                f"{word.text}   {word.phone}\n{stamp(word.start)} – {stamp(word.end)}"
            )
            self.lyrics.addItem(item)

    def highlight(self, pos):
        index = next(
            (i for i, w in enumerate(self.words) if w.start <= pos < w.end), -1
        )
        if self.lyrics.currentRow() != index:
            self.lyrics.setCurrentRow(index)
            if index >= 0:
                self.lyrics.scrollToItem(self.lyrics.item(index))
            self.lyrics.viewport().update()

    def seek_word(self, item):
        self.preview.seek(self.words[self.lyrics.row(item)].start)

    def change_range(self, *_):
        a, b = self.start.value(), self.end.value()
        if self.sender() == self.start:
            a = min(a, b - 0.1)
        else:
            b = max(b, a + 0.1)
        self.preview.select(a, b)

    def bounds_changed(self, start, end):
        length = self.preview.duration
        for widget, v in ((self.start, start), (self.end, end)):
            with QSignalBlocker(widget):
                widget.setMaximum(length)
                widget.setValue(v)
        if not self.take:
            return
        changed = start > 0.0005 or end < length - 0.0005
        ready = 0 < length <= 60 and not changed
        self.crop.setEnabled(changed and end - start >= 0.0999)
        self.use.setEnabled(
            ready
            and self.annotated
            and not self.busy
            and self.studio.pair()[0].kind == "midi"
        )
        self.transcribe.setEnabled(ready and bool(self.singer.folder))
        self.transcribe.setVisible(bool(self.singer.folder))
        self.transcribe.setText(
            (tr("重新转录") if self.annotated else tr("转录标注"))
        )
        self.transcribe.setToolTip(
            (tr("粤语录音使用中文识别，再按粤拼标注，请核对歌词和读音。")
             if self.singer.language == "yue" else tr("使用当前歌手语言识别歌词、音符和 F0。"))
            + tr("使用本地转录模型。")
        )
        if changed:
            self.message(tr("选段 {} 秒。另存后可单独转录，原录音保留。").format(f'{end - start:.2f}'))
        elif length > 60:
            self.message(tr("请拖动波形两端手柄，另存一段 60 秒以内的干声。"))
        elif not self.annotated and not self.singer.folder:
            self.message(
                tr("这是当前轨的外部录音。点击「导入歌手」添加干声，或拖动手柄另存选段再转录。")
            )
        elif self.annotated:
            self.message(
                tr("点击歌词或波形定位，空格试听。拖动两端手柄或按住 Shift 拖选。")
            )
        else:
            self.message(
                (tr("使用中文识别，再生成粤拼。请核对歌词和读音。")
                 if self.singer.language == "yue" else tr("转录后可应用到 MIDI 轨。"))
                + tr("使用本地转录模型。")
            )

    def choose_files(self):
        return QFileDialog.getOpenFileNames(
            self,
            tr("选择一条或多条干声"),
            "",
            tr("录音 (*.wav *.flac *.mp3 *.ogg *.aif *.aiff)"),
        )[0]

    def dragEnterEvent(self, event):
        paths = drop_paths(event)
        if not self.busy and paths and not any(p.suffix.lower() in MIDI for p in paths):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dropEvent(self, event):
        paths = drop_paths(event)
        if self.busy or not paths or any(p.suffix.lower() in MIDI for p in paths):
            return
        event.setDropAction(Qt.CopyAction)
        event.accept()
        if self.singer and self.singer.folder:
            self.import_files(self.singer, paths)
        else:
            self.create_singer(paths)

    def create_singer(self, paths=None):
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("导入歌手"))
        form = QFormLayout(dlg)
        name = QLineEdit()
        name.setMaxLength(40)
        name.setPlaceholderText(tr("填写歌手名称"))
        lang = QComboBox()
        for code in LANGUAGES:
            lang.addItem(LANGUAGES[code], code)
        form.addRow(tr("歌手"), name)
        form.addRow(tr("录音语言"), lang)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("导入") if paths else tr("选择录音…"))
        buttons.button(QDialogButtonBox.Ok).setEnabled(False)
        name.textChanged.connect(
            lambda t: buttons.button(QDialogButtonBox.Ok).setEnabled(bool(t.strip()))
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec():
            singer = voices.new_singer(name.text(), lang.currentData())
            if paths:
                self.import_files(singer, paths)
            else:
                self.add_recordings(singer=singer)

    def add_recordings(self, checked=False, singer=None):
        paths = self.choose_files()
        if paths:
            self.import_files(singer or self.singer, paths)

    def import_files(self, singer, paths, bounds=None):
        try:
            self.preview.stop()
            updated = voices.import_takes(singer, paths, bounds)
            self.reload(updated.takes[len(singer.takes)].path)
        except (OSError, RuntimeError, ValueError) as exc:
            self.message(tr("导入失败：") + str(exc))

    def save_crop(self):
        s = self.singer
        if not s.folder:
            s = voices.new_singer(s.name + tr(" · 选段"), s.language)
        self.import_files(s, [self.take.path], (self.preview.start, self.preview.end))

    def manage_at(self, pos):
        item = self.items.itemAt(pos)
        if item:
            self.items.setCurrentItem(item)
            if self.more.isVisible():
                self.more.menu().exec(self.items.viewport().mapToGlobal(pos))

    def edit_words(self, index):
        if not self.words or self.busy:
            return
        self.preview.stop()
        dlg = LyricsEditor(self, index)
        if dlg.exec() and dlg.result_path:
            self.reload(dlg.result_path)
            self.message(tr("已保存标注。应用到 MIDI 轨后生效。"))
        dlg.deleteLater()

    def restore_builtin(self):
        if QMessageBox.question(
            self, tr("恢复内置音色…"), tr("恢复所有内置歌手和录音的名称与可见性？个人音色不受影响。"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes:
            try:
                voices.restore_presets()
                self.reload(presets.DEFAULT)
            except OSError as exc:
                self.message(str(exc))

    def rename(self, singer):
        s = self.singer
        value, ok = QInputDialog.getText(
            self,
            tr("重命名"),
            tr("歌手名") if singer else tr("录音名"),
            text=s.name if singer else self.take.name,
        )
        if ok and value.strip():
            name = value.strip()[:60]
            others = (
                (x.name for x in self.catalog if x != s)
                if singer
                else (t.name for t in s.takes if t != self.take)
            )
            if name.casefold() in {n.casefold() for n in others}:
                self.message(tr("名称已经存在，请换一个名称。"))
                return
            if singer:
                s = replace(s, name=name)
            takes = [
                voices.Take(name, t.path) if not singer and t == self.take else t
                for t in s.takes
            ]
            try:
                s.save(takes)
                self.reload(self.take.path)
            except OSError as exc:
                self.message(str(exc))

    def remove_singer(self):
        self.remove_entry(True)

    def remove_take(self):
        self.remove_entry(False)

    def remove_entry(self, whole):
        singer = self.singer
        question = (tr("移除歌手「{}」和全部 {} 条录音？").format(singer.name, len(singer.takes))
                    if whole else tr("移除录音「{}」？最后一条移除后歌手会隐藏。").format(self.take.name))
        if QMessageBox.question(
            self, tr("从音色库移除"), question + tr("保留原文件供旧工程使用。"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self.preview.stop()
        try:
            kept = [] if whole else [t for t in singer.takes if t != self.take]
            singer.save(kept)
            self.reload(kept[0].path if kept else None)
        except OSError as exc:
            self.message(str(exc))

    def start_job(self):
        w = self.studio
        if self.busy or not self.transcribe.isEnabled() or not self.singer.folder:
            return
        if w.worker.busy or w.job or w.take:
            self.message(tr("请等待当前推理或录音结束。"))
            return
        self.preview.stop()
        w.auto_timer.stop()
        self.busy = True
        w.prompt_task = self
        self.use.setEnabled(False)
        self.cancel.show()
        for widget in self.locked:
            widget.setEnabled(False)
        lang = self.singer.language
        self.message(tr("正在转录录音 · ") + tr("本地"))
        try:
            self.tmp = tempfile.TemporaryDirectory(prefix="soulx-prompt-")
            w.submit_job(
                "transcribe",
                LOCAL_MODELS["english" if lang == "en" else "transcribe"],
                source=str(self.take.path),
                # v1 and local ASR accept zh/en. Keep yue for the prompt phonemes.
                language="zh" if lang == "yue" else lang,
                output=self.tmp.name,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.finish_job(str(exc))

    def transcribed(self, result):
        try:
            annotation = voices.prompt_annotation(
                result, self.singer.language, self.preview.duration
            )
            path = self.take.path
            if path.with_suffix(".json").exists():
                s = voices.import_takes(self.singer, [path], annotation=annotation)
                path = s.takes[-1].path
            else:
                atomic_json(path.with_suffix(".json"), annotation)
            self.finish_job("")
            self.reload(path)
            if self.annotated:
                self.message(tr("转录完成。点击歌词核对发音和位置，再应用到当前 MIDI 轨。"))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OverflowError,
            RuntimeError,
        ) as exc:
            self.finish_job(tr("转录结果不可用：") + str(exc))

    def finish_job(self, msg):
        self.studio.prompt_task = None
        self.busy = False
        if self.tmp:
            self.tmp.cleanup()
            self.tmp = None
        for widget in self.locked:
            widget.setEnabled(True)
        self.cancel.hide()
        self.bounds_changed(self.preview.start, self.preview.end)
        self.message(msg)

    def cancel_job(self):
        if self.busy:
            self.studio.worker.stop()
            self.finish_job(tr("已取消转录，录音未修改。"))

    def cleanup(self, *_):
        self.preview.stop()
        self.cancel_job()

    def insert(self):
        if self.use.isEnabled() and self.take and self.studio.pair()[0].kind == "midi":
            if self.take.annotation is None and self.take.path != Path(
                self.studio.pair()[0].reference
            ):
                self.studio.set_prompt(self.studio.target[0], str(self.take.path))
            self.accept()
