"""The rack and the track header use the same insert/drop ordering."""

from . import theme
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QListWidget,
    QListWidgetItem,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QWidget,
)
from .i18n import tr


class LibraryList(QListWidget):
    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setDefaultDropAction(Qt.CopyAction)


class InsertList(QListWidget):
    insertRequested = Signal(str, int)
    moveRequested = Signal(int, int)
    removeRequested = Signal(int)
    toggleRequested = Signal(int, bool)

    def __init__(self):
        super().__init__()
        self.setDragDropMode(QListWidget.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(True)
        self.itemChanged.connect(self.toggle)
        self.setToolTip(tr("双击打开原生界面 · 拖动排序 · 取消勾选旁通 · Delete 移除"))

    def toggle(self, item):
        self.toggleRequested.emit(self.row(item), item.checkState() == Qt.Checked)

    def display(self, chain, current, plugins=None):
        self.blockSignals(True)
        while self.count() > len(chain):
            self.takeItem(self.count() - 1)
        for index, row in enumerate(chain):
            missing = plugins is not None and row["id"] not in plugins
            item = self.item(index)
            if item is None:
                item = QListWidgetItem(self)
            item.setText((tr("未找到 · ") if missing else "") + row["name"])
            item.setCheckState(Qt.Checked if row["enabled"] else Qt.Unchecked)
            item.setToolTip(row["name"] + " · " + self.toolTip())
        self.blockSignals(False)
        self.setCurrentRow(max(0, min(current, len(chain) - 1)))

    def dragEnterEvent(self, event):
        if event.source() is self or isinstance(event.source(), LibraryList):
            super().dragEnterEvent(event)
        else:
            event.ignore()

    def dropEvent(self, event):
        # Custom drops bypass QAbstractItemView.dropEvent. Clear the drag state
        # so the next click can toggle an insert immediately.
        self.setState(self.State.NoState)
        self.viewport().update()
        src = event.source()
        point = event.position().toPoint()
        index = self.indexAt(point)
        slot = (
            index.row() + int(point.y() > self.visualRect(index).center().y())
            if index.isValid()
            else self.count()
        )
        if src is self:
            i = src.currentRow()
            if i < 0:
                return
            self.moveRequested.emit(i, slot - int(slot > i))
        elif isinstance(src, LibraryList) and src.currentItem():
            self.insertRequested.emit(src.currentItem().data(Qt.UserRole), slot)
        else:
            event.ignore()
            return
        # The model already performed the move. Avoid Qt deleting the source again.
        event.setDropAction(Qt.CopyAction)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            self.removeRequested.emit(self.currentRow())
        else:
            super().keyPressEvent(event)


class Strip(QWidget):
    """Compact, expandable track inserts. All actions address a stable track ID."""

    def __init__(self, w, tid):
        super().__init__()
        self.tid = tid
        self.w = w
        self.signature = None
        row = QHBoxLayout(self)
        row.setContentsMargins(7, 0, 2, 1)
        row.setSpacing(4)
        self.list = InsertList()
        theme.style(self.list,
            "QListWidget{background:$surface;border-radius:6px;padding:1px;} QListWidget::item{padding:2px 5px;height:19px;}"
        )
        row.addWidget(self.list, 1)
        self.list.itemDoubleClicked.connect(
            lambda item: w.open_fx(tid, self.list.row(item))
        )
        self.list.toggleRequested.connect(
            lambda i, on: w.edit_insert(tid, "toggle", i, on)
        )
        self.list.removeRequested.connect(lambda i: w.edit_insert(tid, "remove", i))
        self.list.moveRequested.connect(lambda i, j: w.edit_insert(tid, "move", i, j))
        self.list.insertRequested.connect(
            lambda key, i: w.edit_insert(tid, "insert", i, key)
        )
        buttons = QVBoxLayout()
        buttons.setSpacing(2)
        row.addLayout(buttons)
        for name, tip, fn in [
            ("＋", tr("打开本轨效果器库"), lambda: w.open_fx(tid)),
            (
                "−",
                tr("移除选中效果器"),
                lambda: w.edit_insert(tid, "remove", self.list.currentRow()),
            ),
        ]:
            b = QPushButton(name)
            b.setToolTip(tip)
            b.setFixedWidth(30)
            theme.style(b, "padding:0;min-height:21px;")
            b.clicked.connect(fn)
            buttons.addWidget(b)
        self.hide()

    def sync(self, track):
        signature = tuple((r["id"], r["name"], r["enabled"]) for r in track.effects)
        if self.signature != signature:
            self.signature = signature
            self.list.display(track.effects, self.list.currentRow())
        expanded = self.tid in self.w.fx_expanded
        extra = max(54, min(4, len(signature)) * 24 + 6) if expanded else 0
        self.setFixedHeight(extra)
        self.setVisible(expanded)
        return extra
