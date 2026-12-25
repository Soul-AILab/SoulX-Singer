"""Stage a native Windows x64 or Apple Silicon application using CPython and platform wheels.

The archive and wheelhouse come from scripts/fetch_portable.py. The host can differ
from the target; the app and inference runtime both execute on the target OS.
"""

import argparse
import json
import plistlib
import shutil
import subprocess
import sys
import os
import tempfile
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle_mac_inference(res, python, prepared=None):
    runtime = res / "inference"
    shutil.copytree(python, runtime, symlinks=True)
    site = runtime / "lib/python3.10/site-packages"
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    if prepared is None:
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch) / "packages"
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    "3.10",
                    "--python-version",
                    "3.10",
                    "--python-platform",
                    "aarch64-apple-darwin",
                    "--target",
                    str(target),
                    "-r",
                    str(ROOT / "scripts/pylock.macos-arm64.toml"),
                ],
                env=dict(os.environ, CC="false"),
                check=True,
            )
            install_mac_packages(target, site)
    else:
        install_mac_packages(prepared, site)


def install_mac_packages(source, site):
    # Console entry points generated for the build host are unused by the worker.
    for item in source.iterdir():
        if item.name in ("bin", "__pycache__") or item.name.startswith("."):
            continue
        if item.is_dir():
            shutil.copytree(item, site / item.name, dirs_exist_ok=True, symlinks=True)
        else:
            shutil.copy2(item, site / item.name)
    for package in ("torch", "torchaudio", "funasr", "librosa", "transformers"):
        if not (site / package / "__init__.py").is_file():
            raise RuntimeError(f"Missing inference package: {package}")


def project_document_types(icon="loxi.icns"):
    """Declare the JSON project document for Finder, Open With and Dock drops."""
    uti = "com.loxinity.singerstudio.project"
    return dict(
        CFBundleDocumentTypes=[dict(
            CFBundleTypeName="Loxi Singer Studio Project",
            CFBundleTypeRole="Editor",
            LSHandlerRank="Owner",
            LSItemContentTypes=[uti],
            CFBundleTypeExtensions=["sxstudio"],
            CFBundleTypeIconFile=icon,
        )],
        UTExportedTypeDeclarations=[dict(
            UTTypeIdentifier=uti,
            UTTypeDescription="Loxi Singer Studio Project",
            UTTypeConformsTo=["public.json"],
            UTTypeTagSpecification={"public.filename-extension": ["sxstudio"]},
        )],
    )


def install_mac_launcher(app):
    """Compile a real app entry point, without exec'ing the private interpreter."""
    exe = app / "MacOS" / "Loxi Singer Studio"
    exe.parent.mkdir(exist_ok=True)
    if sys.platform == "darwin":
        compiler = ["xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=12.0"]
    else:
        compiler = ["zig", "cc"] if shutil.which("zig") else [sys.executable, "-m", "ziglang", "cc"]
        compiler += ["-target", "aarch64-macos.12.0"]
    subprocess.run(
        [
            *compiler, "-Os", str(ROOT / "scripts/mac_launcher.c"),
            "-L", str(app / "Resources/python/lib"), "-lpython3.10",
            "-Wl,-rpath,@executable_path/../Resources/python/lib", "-o", str(exe),
        ],
        check=True,
    )
    (app / "Info.plist").write_bytes(
        plistlib.dumps(
            dict(
                **project_document_types(),
                CFBundleIdentifier="ai.soul.singerstudio",
                CFBundleIconFile="loxi.icns",
                CFBundleName=exe.name,
                CFBundleDisplayName=exe.name,
                CFBundlePackageType="APPL",
                CFBundleVersion="1.0.0",
                CFBundleShortVersionString="1.0.0",
                CFBundleExecutable=exe.name,
                LSMinimumSystemVersion="12.0",
                NSHighResolutionCapable=True,
                NSMicrophoneUsageDescription="录制人声和音频到您选择的轨道。",
            )
        )
    )


def stage(target, cache, dest, mac_runtime_site=None):
    mac = target == "mac"
    app = dest / "Loxi Singer Studio.app" / "Contents" if mac else dest
    res = app / "Resources" if mac else app
    py = res / "python"
    py.mkdir(parents=True)
    if mac:
        with tarfile.open(cache / "python-mac.tar.gz") as tf:
            tf.extractall(res, filter="data")
        bundle_mac_inference(res, py, mac_runtime_site)
        site = py / "lib/python3.10/site-packages"
        install_mac_launcher(app)
    else:
        with zipfile.ZipFile(cache / "python-win.zip") as z:
            z.extractall(py)
        site = py / "Lib/site-packages"
        (py / "python310._pth").write_text(
            "python310.zip\n.\n..\nLib/site-packages\nimport site\n"
        )
    site.mkdir(exist_ok=True, parents=True)
    # Reused wheel caches may still contain Qt plugins from an older release.
    packages = json.loads((ROOT / "scripts/portable.lock.json").read_text())[target]
    for package in packages:
        if package["runtime"]:
            continue
        whl = cache / f"wheels-{target}" / package["name"]
        with zipfile.ZipFile(whl) as z:
            for m in z.infolist():
                if m.is_dir():
                    continue
                name = m.filename
                if ".data/scripts/" in name:
                    if name.rsplit("/", 1)[-1] not in ("uv", "uv.exe"):
                        continue
                    path = res / "tools" / Path(name).name
                else:
                    path = site / name
                path.parent.mkdir(exist_ok=True, parents=True)
                with z.open(m) as src, path.open("wb") as out:
                    shutil.copyfileobj(src, out)
                mode = (m.external_attr >> 16) & 0o777
                if mode:
                    path.chmod(mode)
    if mac:
        shutil.copy2(ROOT/"studio/assets/loxi.icns",res/"loxi.icns")
        (res / "tools/uv").chmod(0o755)
    # External uv inherits its own interpreter environment. Keep its TLS roots relocatable.
    (res / "design").mkdir()
    shutil.copy2(ROOT / "design/draw.json", res / "design/draw.json")
    for name in ["studio", "engine"]:
        shutil.copytree(
            ROOT / name,
            res / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ["app.py", "LICENSE", "NOTICE", "README.md"]:
        shutil.copy2(ROOT / name, res / name)
    if mac:
        if __package__:
            from .mac_sign import sign
        else:
            from mac_sign import sign
        sign(app.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=["win", "mac"])
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--mac-runtime-site",
        type=Path,
        help="use a pre-staged locked Apple Silicon site-packages directory",
    )
    args = p.parse_args()
    stage(args.target, args.cache, args.dest, args.mac_runtime_site)
