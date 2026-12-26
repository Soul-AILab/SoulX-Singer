"""Build on the native OS using the UI interpreter, PyInstaller 6.16 and uv."""

import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Loxi-Singer-Studio"


def build(work, out):
    work = work.resolve()
    out = out.resolve()
    work.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    uv = Path(sys.executable).parent / ("uv.exe" if os.name == "nt" else "uv")
    data_engine = work / "engine-sources"
    shutil.copytree(
        ROOT / "engine",
        data_engine,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--add-data",
        f"{ROOT / 'studio/assets/*.png'}:studio/assets",
        "--name",
        NAME,
        "--workpath",
        str(work / "cache"),
        "--distpath",
        str(work / "app"),
        "--specpath",
        str(work),
        "--add-data",
        f"{data_engine}:engine",
        "--add-data",
        f"{ROOT / 'studio/catalog.json'}:studio",
        "--add-binary",
        f"{uv}:tools",
        "--add-data",
        f"{ROOT / 'design/draw.json'}:design",
        "--collect-data",
        "pypinyin",
        "--collect-data",
        "ToJyutping",
        "--copy-metadata",
        "ToJyutping",
        "--collect-all",
        "_soundfile_data",
        "--hidden-import",
        "backports.tarfile",
        "--copy-metadata",
        "pygame",
        "--copy-metadata",
        "mido",
        "--exclude-module",
        "tkinter",
    ]
    if sys.platform in ("darwin","win32"):
        icon = "loxi.icns" if sys.platform == "darwin" else "loxi.ico"
        cmd += ["--icon",str(ROOT / "studio/assets" / icon)]
    for n in ("LICENSE", "NOTICE", "README.md"):
        cmd += ["--add-data", f"{ROOT / n}:."]
    if sys.platform.startswith("linux"):
        from ctypes.util import find_library

        search = os.environ.get("LD_LIBRARY_PATH", "").split(":") + [
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib/aarch64-linux-gnu",
        ]
        for name in (
            "xcb-cursor",
            "xcb-icccm",
            "xcb-image",
            "xcb-keysyms",
            "xcb-render-util",
            "xcb-xkb",
            "xcb-util",
            "xkbcommon-x11",
        ):
            soname = find_library(name)
            candidates = [
                p
                for d in search
                if d
                for p in Path(d).glob(f"lib{name}.so.*")
                if p.is_file()
            ]
            if not candidates:
                raise RuntimeError(f"缺少构建依赖 lib{name}")
            p = next(
                (p for p in candidates if p.name == soname),
                min(candidates, key=lambda p: len(p.name)),
            )
            cmd += ["--add-binary", f"{p}:."]
    subprocess.run([*cmd, str(ROOT / "app.py")], check=True, cwd=ROOT)
    if sys.platform.startswith("linux"):
        path = out / f"{NAME}-1.0.1-linux-{platform.machine()}.tar.gz"
        with tarfile.open(path, "w:gz", compresslevel=5) as f:
            f.add(work / "app" / NAME, arcname=NAME)
    elif sys.platform == "darwin":
        info = work / "app" / (NAME + ".app") / "Contents" / "Info.plist"
        if __package__:
            from .build_portable import project_document_types
        else:
            from build_portable import project_document_types
        settings = plistlib.loads(info.read_bytes())
        settings.update(project_document_types(settings["CFBundleIconFile"]))
        settings.update(CFBundleName="Loxi Singer Studio", CFBundleDisplayName="Loxi Singer Studio", CFBundleShortVersionString="1.0.1", CFBundleVersion="1.0.1",
                        NSMicrophoneUsageDescription="录制人声和音频到您选择的轨道。")
        info.write_bytes(plistlib.dumps(settings))
        if __package__:
            from .mac_sign import sign
        else:
            from mac_sign import sign
        sign(info.parents[1])
        path = out / f"{NAME}-1.0.1-macOS-{platform.machine()}.dmg"
        subprocess.run(
            [
                "hdiutil",
                "create",
                "-ov",
                "-format",
                "UDZO",
                "-srcfolder",
                str(work / "app" / (NAME + ".app")),
                str(path),
            ],
            check=True,
        )
    else:
        path = out / f"{NAME}-1.0.1-windows-x64.zip"
        shutil.make_archive(str(path.with_suffix("")), "zip", work / "app", NAME)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=ROOT / "build")
    p.add_argument("--out", type=Path, default=ROOT / "dist/release")
    a = p.parse_args()
    print(build(a.work, a.out))
