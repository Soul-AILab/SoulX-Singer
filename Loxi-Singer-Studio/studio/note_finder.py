"""Search the project in song time, but select notes in clip-local time."""

from dataclasses import dataclass, replace
from functools import lru_cache

from . import theme
from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
)

from .score import Note, PPQ, explicit_phone, phone_for
from .i18n import tr


@lru_cache(maxsize=8192)
def reading(language, lyric, phone):
    try:
        return phone_for(Note(0, 1, 60, lyric, phone), language), ""
    except ValueError as error:
        return phone, str(error)


@dataclass(frozen=True)
class Hit:
    target: tuple
    index: int
    tick: int
    error: str


def matches(project, query="", problems=False, target=None):
    """Return one hit per starting note, including phrases spanning adjacent notes."""
    query = "".join(query.casefold().split())
    found = []
    for t in project.tracks:
        if t.kind != "midi":
            continue
        for c in t.clips:
            if target and target != (t.id, c.id):
                continue
            notes = sorted(((i, n) for i, n in enumerate(c.notes) if not n.slur), key=lambda pair: pair[1].tick)
            lyrics = ["".join(n.lyric.casefold().split()) for _, n in notes]
            text = "".join(lyrics)
            pos = 0
            for (i, n), word in zip(notes, lyrics):
                phone, error = reading(t.language, n.lyric, n.phone)
                if (not problems or error) and (
                    not query
                    or query in phone.casefold()
                    or text.find(query, pos, pos + len(word) + len(query) - 1) >= 0
                ):
                    found.append(Hit((t.id, c.id), i, c.start + n.tick, error))
                pos += len(word)
    return sorted(found, key=lambda hit: hit.tick)


class NoteFinder(QFrame):
    def __init__(self, window):
        super().__init__(objectName="editbar")
        self.w = window
        self.blocked_hit = None
        self.revision = None
        self.issues = []
        self.hits = []
        self.current = None
        self.open_button = QPushButton(tr("查找替换 ▾"))
        self.open_button.setToolTip(
            tr("查找歌词、拼音或音素 (Ctrl / ⌘ + F)，替换发音 (Ctrl / ⌘ + R)")
        )
        self.open_button.clicked.connect(self.toggle)
        self.issue_button = QPushButton()
        theme.style(self.issue_button, "color:$error")
        self.issue_button.clicked.connect(lambda: self.problems(self.blocked_hit))
        box = QVBoxLayout(self)
        box.setContentsMargins(7, 4, 7, 4)
        box.setSpacing(4)
        row = QHBoxLayout()
        box.addLayout(row)
        self.scope = QComboBox()
        self.scope.addItems([tr("当前片段"), tr("全工程")])
        self.scope.currentIndexChanged.connect(self.refresh)
        self.query = QLineEdit()
        self.query.setClearButtonEnabled(True)
        self.query.setPlaceholderText(tr("歌词、拼音或音素"))
        self.query.setMinimumWidth(130)
        self.query.setMaxLength(200)
        self.query.textChanged.connect(self.filter)
        self.query.returnPressed.connect(lambda: self.step(1))
        self.only_errors = QPushButton(tr("仅发音问题"))
        self.only_errors.setCheckable(True)
        self.only_errors.setObjectName("toolpill")
        self.only_errors.clicked.connect(self.filter)
        self.counter = QLabel()
        self.prev = QPushButton(tr("上一处"))
        self.next = QPushButton(tr("下一处"))
        self.prev.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.replacement = QLineEdit()
        self.replacement.setPlaceholderText(tr("新发音，如 hang2"))
        self.replacement.setToolTip(tr("每次替换一个音符的发音，保留原歌词。片段全替换仅匹配完整的字词或发音。"))
        self.replacement.setMaxLength(128)
        self.replace_one = QPushButton(tr("替换"))
        self.replace_all = QPushButton(tr("片段全替换"))
        self.replace_one.clicked.connect(self.replace_phone)
        self.replacement.returnPressed.connect(self.replace_phone)
        self.replace_all.clicked.connect(lambda: self.replace_phone(True))
        self.replacement.textChanged.connect(self.enable_replace)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        close = QPushButton(tr("关闭"))
        close.clicked.connect(self.dismiss)
        for widget in (
            self.scope, self.query,
            self.only_errors,
            self.counter,
            self.prev,
            self.next,
            self.replacement, self.replace_one, self.replace_all,
            close,
        ):
            row.addWidget(widget, int(widget in (self.query, self.replacement)))
        box.addWidget(self.detail)
        for key, fn in (
            ("Escape", self.dismiss),
            ("Shift+Return", lambda: self.step(-1)),
        ):
            shortcut = QShortcut(key, self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(fn)
        self.hide()

    def reset(self):
        self.hide()
        self.open_button.setText(tr("查找替换 ▾"))
        self.blocked_hit = None
        self.revision = None
        self.issues = []
        self.scope.blockSignals(True)
        self.scope.setCurrentIndex(0)
        self.scope.blockSignals(False)
        self.replacement.clear()
        self.query.clear()
        self.current = None
        self.only_errors.setChecked(False)

    def toggle(self):
        if self.isHidden():
            self.search()
        else:
            self.dismiss()

    def dismiss(self):
        self.hide()
        self.open_button.setText(tr("查找替换 ▾"))
        self.scope.setCurrentIndex(0)
        self.refresh()
        self.w.roll.setFocus()

    def target(self):
        return None if self.scope.currentIndex() else self.w.target

    def refresh(self):
        key = self.w.rev, self.target()
        if self.revision != key:
            self.blocked_hit = None
            before = self.issues
            same_target = self.revision and self.revision[1] == key[1]
            self.revision = key
            self.issues = matches(self.w.project, problems=True, target=self.target())
            if same_target and before and not self.issues:
                self.w.status(tr("发音检查通过"))
        self.issue_button.setVisible(bool(self.issues or self.blocked_hit))
        if self.blocked_hit:
            self.issue_button.setText(tr("定位待合成片段"))
            self.issue_button.setToolTip(self.describe(self.blocked_hit))
        else:
            self.issue_button.setText(tr("发音问题 · {}").format(len(self.issues)))
            self.issue_button.setToolTip(self.scope.currentText() + tr(" · 点击定位"))
        self.update_hits()

    def enable_replace(self):
        local = bool(self.target() and self.replacement.text().strip())
        self.replace_one.setEnabled(bool(local and self.current))
        self.replace_all.setEnabled(bool(local and self.hits and self.query.text().strip()))
        self.replacement.setEnabled(bool(self.target()))

    def replace_phone(self, all_matches=False):
        w = self.w
        if not self.target() or w.take:
            return
        w.roll.commit_inline_lyric()
        t, c = w.pair()
        if not c or not self.hits or (not all_matches and not self.current):
            return
        try:
            value = explicit_phone(self.replacement.text(), t.language)
        except ValueError as exc:
            w.status(str(exc))
            self.detail.setToolTip(str(exc))
            self.fit_detail()
            self.replacement.selectAll()
            return
        query = self.query.text().strip().casefold()
        notes = list(c.notes)
        changed = 0
        for hit in self.hits if all_matches else [self.current]:
            if hit.target != w.target:
                return
            note = notes[hit.index]
            phone = reading(t.language, note.lyric, note.phone)[0].casefold()
            if all_matches and (not query or query not in (
                note.lyric.casefold(), phone, phone.partition("_")[2], note.phone.casefold()
            )):
                continue
            if note.phone != value:
                notes[hit.index] = replace(note, phone=value)
                changed += 1
        if not changed:
            self.detail.setText(tr("未修改。片段全替换需要输入完整的字词或发音。"))
            return
        old = self.current
        rev = w.rev
        w.change(notes=notes)
        if rev == w.rev:
            return
        if not all_matches and self.hits:
            self.jump(next((h for h in self.hits if h.tick > old.tick), self.hits[0]))
        w.status(tr("已替换 {} 个音符的发音，可撤销").format(changed))

    def update_hits(self):
        if self.isHidden() or not (
            self.query.text().strip() or self.only_errors.isChecked()
        ):
            self.hits = []
        elif self.only_errors.isChecked() and not self.query.text().strip():
            self.hits = self.issues
        else:
            self.hits = matches(
                self.w.project, self.query.text(), self.only_errors.isChecked(), self.target()
            )
        if self.current not in self.hits or (
            self.current and self.current.target != self.w.target
        ):
            self.current = None
        self.mark()

    def mark(self):
        self.enable_replace()
        w = self.w
        w.roll.issue_indices = {h.index for h in self.issues if h.target == w.target}
        w.roll.match_indices = {
            h.index for h in self.hits if h.target == w.target and not self.isHidden()
        }
        w.roll.viewport().update()
        w.overview.update()
        total = len(self.hits)
        self.prev.setEnabled(bool(total))
        self.next.setEnabled(bool(total))
        index = self.hits.index(self.current) + 1 if self.current else 0
        self.counter.setText(f"{index} / {total}" if total else "")
        if not self.target():
            msg = tr("全工程仅查找，切回当前片段可替换发音")
            if self.current:
                msg += " · " + self.describe(self.current)
        elif self.current:
            msg = self.describe(self.current)
        elif total:
            msg = tr("点击下一处继续定位")
        elif self.only_errors.isChecked() and not self.query.text():
            msg = tr("没有待修正的发音")
        else:
            msg = (
                tr("未找到匹配音符")
                if self.query.text()
                else tr("回车下一处，Shift + 回车上一处")
            )
        self.detail.setToolTip(msg)
        self.fit_detail()

    def fit_detail(self):
        self.detail.setText(
            self.detail.fontMetrics().elidedText(
                self.detail.toolTip(), Qt.ElideRight, max(180, self.detail.width())
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_detail()

    def describe(self, hit):
        p = self.w.project
        t, c = p.find(*hit.target)
        note = c.notes[hit.index]
        bar, beat = divmod(hit.tick / PPQ, p.meter)
        loc = tr("工程 {} 小节 {} 拍 · {} / {}").format(int(bar) + 1, f'{beat + 1:g}', t.name, c.name)
        return (
            loc
            + " · "
            + (
                hit.error
                or f"「{note.lyric}」 {reading(t.language, note.lyric, note.phone)[0]}"
            )
        )

    def expand(self):
        if self.w.pair()[0].kind != "midi":
            self.w.status(tr("请先选择 MIDI 片段"))
            return False
        if self.w.pages.isHidden():
            self.w.set_editor_visible(True)
        self.w.roll.commit_inline_lyric()
        self.open_button.setText(tr("收起 ▴"))
        self.show()
        return True

    def replace_search(self):
        self.search()
        if self.isVisible():
            self.scope.setCurrentIndex(0)
            if self.query.text():
                self.replacement.setFocus()
                self.replacement.selectAll()

    def search(self):
        if not self.expand():
            return
        self.only_errors.setChecked(False)
        self.update_hits()
        self.query.setFocus()
        self.query.selectAll()

    def problems(self, hit=None):
        if isinstance(hit, Hit) and hit.target != self.w.target:
            self.w.pick(*hit.target)
        if not self.expand():
            return
        self.hide()
        self.query.clear()
        self.only_errors.setChecked(True)
        self.show()
        self.update_hits()
        if self.hits and not self.w.take:
            self.jump(hit if hit in self.hits else self.hits[0])
            self.w.phone.setFocus()
            self.w.phone.selectAll()

    def filter(self):
        if not self.isHidden():
            self.update_hits()
            if self.hits:
                self.jump(self.hits[0])

    def step(self, delta):
        if self.isHidden():
            if not self.expand():
                return
            self.update_hits()
        if self.hits:
            index = (
                self.hits.index(self.current)
                if self.current
                else (-1 if delta > 0 else 0)
            )
            self.jump(self.hits[(index + delta) % len(self.hits)])
        else:
            self.query.setFocus()

    def jump(self, hit):
        w = self.w
        if w.take:
            w.status(tr("请先结束录音再定位"))
            return
        w.roll.commit_inline_lyric()
        if hit not in self.hits:
            return
        w.stop()
        w.pick(*hit.target)
        self.current = hit
        roll = w.roll
        n = w.score.notes[hit.index]
        roll.selection = {hit.index}
        w.set_cursor(hit.tick)
        roll.horizontalScrollBar().setValue(
            round(
                n.tick * roll.zoom / PPQ - (roll.viewport().width() - roll.keywidth) / 3
            )
        )
        roll.verticalScrollBar().setValue(
            round(
                (127.5 - n.pitch) * roll.row
                - (roll.viewport().height() - roll.ruler) / 2
            )
        )
        if w.arr_px_per_tick:
            w.arr_scroll.setValue(
                round(hit.tick * w.arr_px_per_tick - w.lanes[0].width() / 3)
            )
        w._reveal_track()
        w.inspector()
        self.mark()
        w.status(self.describe(hit))

    def block_invalid(self, track, clip, automatic):
        target = track.id, clip.id
        issues = self.issues
        if self.target() and target != self.target():
            issues = matches(self.w.project, problems=True, target=target)
        hit = next((h for h in issues if h.target == target), None)
        if not hit:
            return False
        w = self.w
        if not automatic or w.waiting_for_vocal:
            self.problems(hit)
        elif target != w.target and not self.issues:
            self.blocked_hit = hit
            self.refresh()
        w.auto_timer.stop()
        w.live_due = False
        w.status(self.describe(hit) + tr("  ·  点「") + self.issue_button.text() + tr("」定位"))
        return True
