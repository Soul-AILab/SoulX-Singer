"""Studio's display language is independent of voices and project lyrics."""

import json
import os
from pathlib import Path
import sys
from .models import home


def language():
    try:
        data = json.loads((home() / "settings.json").read_text(encoding="utf8"))
        requested = data.get("ui_language")
    except (OSError, ValueError, AttributeError):
        requested = "zh"
    return resolve_language(requested)


def resolve_language(requested):
    if requested == "system":
        try:
            from PySide6.QtCore import QLocale
        except ImportError:  # A headless worker may share the desktop profile.
            return "zh"

        return "zh" if QLocale.system().language() == QLocale.Chinese else "en"
    return "en" if requested == "en" else "zh"


# Snapshot once. Native menus and translated lists are built at app startup.
LANGUAGE = language()
if LANGUAGE == "en":
    from ._english import MESSAGES
else:
    MESSAGES = {}


def tr(source):
    return MESSAGES.get(source, source)


def start_replacement(window):
    """Launch the same desktop build, carrying only the current saved document."""
    from PySide6.QtCore import QProcess, QProcessEnvironment

    process = QProcess()
    args = []
    program = sys.executable
    env = QProcessEnvironment.systemEnvironment()
    env.insert("LOXI_STUDIO_RESTART", "1")
    if getattr(sys, "frozen", False):
        env.insert("PYINSTALLER_RESET_ENVIRONMENT", "1")
    else:
        entry = Path(__file__).resolve().parents[1] / "app.py"
        launcher = entry.parent.parent / "MacOS" / "Loxi Singer Studio"
        if sys.platform == "darwin" and launcher.is_file():
            program = str(launcher)
        else:
            args.append(str(entry))
    if not hasattr(window, "project") and hasattr(window, "letter"):
        args.extend(["--design", window.letter])
    if window.file and Path(window.file).is_file():
        args.append(str(Path(window.file).absolute()))
    process.setProcessEnvironment(env)
    process.setProgram(program)
    process.setArguments(args)
    if not process.startDetached():
        raise OSError(tr("无法重新启动 Studio，请稍后手动重启。"))


def busy_for_restart(window):
    return bool(
        getattr(window, "take", None)
        or window.worker.busy
        or getattr(getattr(window, "library_panel", None), "tasks", None)
        or getattr(getattr(window, "fx_panel", None), "busy", False)
    )


def prompt_restart(window, target):
    from PySide6.QtWidgets import QMessageBox

    window.status(tr("界面语言将在下次启动时切换。"))
    dialog = QMessageBox(window)
    dialog.setWindowTitle(tr("界面语言"))
    dialog.setText(
        tr("现在重启 Studio 并切换到{}吗？").format(
            "English" if target == "en" else "简体中文"
        )
    )
    later = dialog.addButton(tr("稍后重启"), QMessageBox.RejectRole)
    now = dialog.addButton(tr("立即重启"), QMessageBox.AcceptRole)
    now.setObjectName("accent")
    dialog.setEscapeButton(later)
    busy = busy_for_restart(window)
    if busy:
        dialog.setInformativeText(
            tr("录制或任务正在进行。结束后可再次选择此语言重启。")
        )
        now.setEnabled(False)
    else:
        dialog.setInformativeText(tr("有未保存的修改时，Studio 会先询问是否保存。"))
    dialog.setDefaultButton(later if busy else now)
    dialog.exec()
    restart = dialog.clickedButton() is now
    dialog.deleteLater()
    if not restart:
        return

    if busy_for_restart(window):
        window.status(tr("录制或任务正在进行。结束后可再次选择此语言重启。"))
        return

    window.restart_on_close = True
    try:
        window.close()
    finally:
        window.restart_on_close = False


def add_language_menu(window):
    from PySide6.QtGui import QActionGroup

    menu = window.language_menu = window.settings_menu.addMenu("界面语言 / Language")
    # Retain the QAction wrapper when PySide hands out the submenu.
    window.language_action = menu.menuAction()
    group = window.language_group = QActionGroup(menu)
    current = window.settings.get("ui_language", "zh")

    def select(action):
        requested = action.data()
        previous = window.settings.get("ui_language", "zh")
        if requested != previous:
            window.settings["ui_language"] = requested
            try:
                window.settings_save()
            except OSError as exc:
                window.settings["ui_language"] = previous
                for choice in group.actions():
                    choice.setChecked(choice.data() == previous)
                window.warn(exc)
                return
        target = resolve_language(requested)
        if target != LANGUAGE:
            prompt_restart(window, target)
        elif requested != previous:
            window.status(tr("语言设置已保存，当前界面无需重启。"))

    for code, label in (
        ("system", "跟随系统 / System"),
        ("zh", "简体中文"),
        ("en", "English"),
    ):
        action = menu.addAction(label)
        action.setCheckable(True)
        action.setData(code)
        group.addAction(action)
        action.setChecked(code == current)
    group.triggered.connect(select)
