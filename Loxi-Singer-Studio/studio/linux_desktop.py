"""Per-user file handling for the extracted Linux desktop application."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

APP_ID = "com.loxinity.SingerStudio"
MIME = "application/x-loxi-singer-studio"
DOCUMENT = f"""<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="{MIME}">
    <comment>Loxi Singer Studio Project</comment>
    <comment xml:lang="zh">Loxi 歌声工程</comment>
    <glob pattern="*.sxstudio"/>
  </mime-type>
</mime-info>
"""


def desktop_entry(executable, icon):
    # Desktop Entry string escapes are decoded before Exec argument quoting.
    program = "".join("\\" + c if c in '"\\$`' else c for c in str(executable))
    program = program.replace("\\", "\\\\").replace("%", "%%")
    image = str(icon).replace("\\", "\\\\")
    return f"""[Desktop Entry]
Type=Application
Name=Loxi Singer Studio
Exec="{program}" %f
Icon={image}
Terminal=false
Categories=AudioVideo;Audio;Music;
MimeType={MIME};
"""


def _install(path, data):
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return True


def _run(*args):
    # System helpers must use system libraries, not PyInstaller's Qt dependencies.
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH_ORIG", "")
    return subprocess.run(args, check=True, timeout=15, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.strip()


def register():
    """Refresh our entries on first run and relocation, leaving user defaults intact."""
    try:
        root = Path(os.getenv("XDG_DATA_HOME", ""))
        if not root.is_absolute():
            root = Path.home() / ".local/share"
        app = Path(sys.executable).resolve()
        if any(c in str(app) for c in "\r\n"):
            return
        icon = Path(__file__).resolve().parent / "assets/loxi.png"
        mime, apps = root / "mime", root / "applications"
        changed = _install(mime / "packages" / (APP_ID + ".xml"), DOCUMENT.encode())
        if changed or not (mime / (MIME + ".xml")).exists():
            _run("update-mime-database", str(mime))
        entry = desktop_entry(app, icon)
        changed = _install(apps / (APP_ID + ".desktop"), entry.encode())
        cache = apps / "mimeinfo.cache"
        if changed or not cache.exists() or APP_ID.encode() not in cache.read_bytes():
            if shutil.which("update-desktop-database"):
                _run("update-desktop-database", str(apps))
            elif shutil.which("xdg-mime") and not _run("xdg-mime", "query", "default", MIME):
                _run("xdg-mime", "default", APP_ID + ".desktop", MIME)
    except (OSError, subprocess.SubprocessError) as exc:
        from .diagnostics import record
        record("desktop.registration_failed", error=type(exc).__name__)
