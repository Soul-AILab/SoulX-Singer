"""Isolated VST3 discovery, runtime setup and offline rendering."""

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from threading import Lock
from .diagnostics import record

import numpy as np

from .models import ENGINE, home, managed_python, bundled_python
from .score import atomic_json
from .setup import channels, installer_env, uv_path
from .i18n import tr


class Cancelled(Exception):
    pass


def shared_python():
    # Portable builds already have a regular interpreter and NumPy. A frozen
    # executable cannot run scripts, so prefer the local inference runtime there.
    if not getattr(sys, "frozen", False):
        exe = Path(sys.executable)
        return exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
    return next((p for p in (bundled_python(), managed_python()) if p.is_file()), None)


def addon():
    abi = (
        "310"
        if getattr(sys, "frozen", False)
        else f"{sys.version_info.major}{sys.version_info.minor}"
    )
    return home() / "fx-addon" / ("cp" + abi)


def legacy():
    return (
        home()
        / "fx-runtime"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )


def python():
    if os.getenv("SOULX_FX_PYTHON"):
        return Path(os.environ["SOULX_FX_PYTHON"])
    if (addon() / "pedalboard" / "__init__.py").is_file() and shared_python():
        return shared_python()
    return legacy()


def available():
    exe = python()
    return exe.is_file() and (
        exe != legacy()
        or (exe.parent.parent / ".fx-ok").exists()
        or any(
            exe.parent.parent.glob("lib/python*/site-packages/pedalboard/__init__.py")
        )
        or (exe.parent.parent / "Lib/site-packages/pedalboard/__init__.py").is_file()
    )


def command(exe=None, folder=None):
    if exe is None:
        exe = python()
        if not os.getenv("SOULX_FX_PYTHON") and exe != legacy():
            folder = addon()
    return [str(exe), "-I", "-B", "-u", str(ENGINE / "fx_host.py")] + (
        ["--addon", str(folder)] if folder else []
    )


def run(cmd, timeout, cancel=None, progress=None):
    env = installer_env()
    if len(cmd) > 1 and cmd[1] in ("pip", "venv"):
        try:
            settings = json.loads((home() / "settings.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            settings = {}
        choices = list(channels(cmd, settings.get("runtime_source") != "official"))
        for i, (args, extra) in enumerate(choices):
            try:
                return run_process(args, timeout, cancel, progress, dict(env, **extra))
            except RuntimeError:
                if i + 1 == len(choices):
                    raise
                if progress:
                    progress(tr("镜像源不可用，改用官方源重试"))
    return run_process(cmd, timeout, cancel, progress, env)


def run_process(cmd, timeout, cancel, progress, env):
    if cancel and cancel.is_set():
        raise Cancelled()
    end = time.monotonic() + timeout
    with subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        previous = ""
        try:
            while True:
                try:
                    _, err = proc.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired as exc:
                    if cancel and cancel.is_set():
                        raise Cancelled()
                    if time.monotonic() > end:
                        raise RuntimeError(tr("超过 {} 秒，已终止").format(timeout))
                    if progress and exc.stderr:
                        lines = exc.stderr.decode(errors="replace").strip().splitlines()
                        if lines and previous != lines[-1]:
                            previous = lines[-1]
                            if previous.startswith(
                                (
                                    "Downloading ",
                                    "Downloaded ",
                                    "Prepared ",
                                    "Installed ",
                                )
                            ):
                                progress("2/3  " + previous[:140])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        if proc.returncode:
            lines = err.decode(errors="replace").strip().splitlines()
            failure = RuntimeError(
                lines[-1][:240] if lines else f"插件进程退出 ({proc.returncode})"
            )
            failure.native_code = proc.returncode & 0xffffffff
            failure.child_pid = proc.pid
            raise failure


def install(cancel=None, progress=lambda text: None):
    if os.getenv("SOULX_FX_PYTHON"):
        progress(tr("验证指定的插件环境"))
        return ("ready", invoke({}, cancel=cancel))
    exe = shared_python()
    uv = uv_path()
    if exe:
        progress(tr("1/3  检查已有 Python 和 NumPy"))
        try:
            run([str(exe), "-I", "-B", "-c", "import numpy"], 15, cancel)
        except (RuntimeError, OSError):
            exe = None
    if exe:
        target = addon()
        target.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "addon"
            progress(tr("2/3  下载 VST3 支持组件 Pedalboard · 复用 Python 和 NumPy"))
            run(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(exe),
                    "--target",
                    str(stage),
                    "--no-deps",
                    "--link-mode=copy",
                    "--only-binary=:all:",
                    "pedalboard==0.9.22",
                ],
                180,
                cancel,
                progress,
            )
            progress(tr("3/3  验证组件"))
            version = invoke({}, cancel=cancel, worker=command(exe, stage))
            if cancel and cancel.is_set():
                raise Cancelled()
            backup = Path(tmp) / "old"
            if target.exists():
                target.rename(backup)
            try:
                stage.rename(target)
            except OSError:
                if backup.exists():
                    backup.rename(target)
                raise
            return ("ready", version)
    progress(tr("1/3  未找到可复用环境，正在准备 Python 3.10"))
    run(
        [
            uv,
            "venv",
            "--allow-existing",
            "--python",
            "3.10",
            str(home() / "fx-runtime"),
        ],
        300,
        cancel,
        progress,
    )
    progress(tr("2/3  安装 NumPy 和 Pedalboard"))
    run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(legacy()),
            "--only-binary=:all:",
            "numpy==1.26.4",
            "pedalboard==0.9.22",
        ],
        300,
        cancel,
        progress,
    )
    progress(tr("3/3  验证组件"))
    version = invoke({}, cancel=cancel)
    (legacy().parent.parent / ".fx-ok").touch()
    return ("ready", version)


def invoke(request, signal=None, *, cancel=None, worker=None):
    if not worker and not available():
        raise ValueError(tr("请在轨道效果中启用 VST3"))
    with TemporaryDirectory(prefix="soulx-fx-") as folder:
        root = Path(folder)
        atomic_json(root / "in.json", request)
        if signal is not None:
            np.save(root / "in.npy", signal, allow_pickle=False)
        run(
            (worker or command()) + [folder],
            30 if signal is None else 180,
            cancel,
        )
        result = json.loads((root / "out.json").read_text(encoding="utf8"))
        if signal is None:
            return result
        out = np.load(root / "out.npy", allow_pickle=False)
        if out.shape != signal.shape or not np.isfinite(out).all():
            raise ValueError(tr("插件返回无效的立体声音频"))
        return out


def standard_dirs():
    if sys.platform == "darwin":
        return [p / "Library/Audio/Plug-Ins/VST3" for p in (Path("/"), Path.home())]
    if os.name == "nt":
        return [
            Path(os.environ["COMMONPROGRAMFILES"]) / "VST3",
            Path(os.environ["LOCALAPPDATA"]) / "Programs/Common/VST3",
        ]
    return [Path.home() / ".vst3", Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3")]


_shell_lock = Lock()


def internal_shell(path):
    name = path.name.casefold()
    if not name.startswith("waveshell"):
        return False
    parents = tuple(p.casefold() for p in path.parts[:-1])
    return (name == "waveshell-internalsynth-vst3.vst3"
            or any(p.endswith(".bundle") for p in parents)
            or (parents[-2:] == ("win", "shells") and "waves" in parents and "data" in parents))


def bundles(root, cancel=None):
    if internal_shell(root):
        return
    if root.suffix.lower() == ".vst3":
        yield root
        return
    for base, folders, files in os.walk(root):
        if cancel and cancel.is_set():
            return
        for name in folders[:] + files:
            if name.lower().endswith(".vst3"):
                if name in folders:
                    folders.remove(name)
                path = Path(base) / name
                if not internal_shell(path):
                    yield path


def registry():
    path = home() / "plugins.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def fingerprint(path):
    # Track both the bundle and the binary (in-place upgrades need not touch the bundle).
    files = [path]
    if path.is_dir():
        contents = path / "Contents"
        files.extend(p for p in contents.glob("*/*") if p.is_file())
        files.extend(p for p in contents.glob("*.plist") if p.is_file())
    digest = hashlib.sha256()
    for item in sorted(files):
        stat = item.stat()
        digest.update(f"{item}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def wave_identity(path):
    """Identify duplicate WaveShell installs without changing path-based project IDs."""
    if not path.name.lower().startswith("waveshell"):
        return ""
    files = [path] if path.is_file() else sorted(
        f for f in (path / "Contents").glob("*/*") if f.is_file() and
        (f.suffix.lower() in (".vst3", ".so") or f.parent.name == "MacOS"))
    if not files:
        return ""
    digest = hashlib.sha256()
    for item in files:
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def visible_plugins(plugins):
    seen = set()
    for ident, row in plugins.items():
        if internal_shell(Path(row["path"])) or row.get("quarantined"):
            continue
        if row.get("binary"):
            key = row["binary"], row["name"]
            if key in seen:
                continue
            seen.add(key)
        yield ident, row


def scan(roots, cancelled, progress=lambda *args: None, force=False):
    plugins = registry()
    errors = []
    paths = set()
    progress(0, 0, 0, 0, tr("正在查找 VST3 文件…"))
    for root in roots:
        for path in bundles(root, cancelled):
            if cancelled.is_set():
                break
            paths.add(path.resolve())
    total = len(paths)
    done = count = cached = 0

    def report(name):
        progress(done, total, count, cached, name)

    quarantine = home() / "fx-scan-failures.json"
    try:
        blocked = json.loads(quarantine.read_text(encoding="utf8"))
        if not isinstance(blocked, dict):
            blocked = {}
    except (OSError, ValueError):
        blocked = {}

    def inspect(path):
        stamp = fingerprint(path)
        existing = [v for v in by_path.get(str(path), []) if v.get("stamp") == stamp]
        if not force and stamp in blocked:
            raise RuntimeError(tr("上次扫描发生原生崩溃，已跳过。可强制重新扫描。"))
        if existing and not force:
            if "binary" not in existing[0]:
                binary = wave_identity(path)
                for row in existing:
                    row["binary"] = binary
            return existing, True
        if path.name.casefold().startswith("waveshell"):
            with _shell_lock:
                if cancelled.is_set():
                    raise Cancelled()
                rows = invoke({"scan": str(path)}, cancel=cancelled)
        else:
            rows = invoke({"scan": str(path)}, cancel=cancelled)
        binary = wave_identity(path)
        return [dict(row, path=str(path), stamp=stamp, binary=binary) for row in rows], False

    by_path = {}
    for row in plugins.values():
        by_path.setdefault(row["path"], []).append(row)
    remaining = iter(sorted(paths))
    jobs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        while not cancelled.is_set():
            while len(jobs) < 3:
                path = next(remaining, None)
                if path is None:
                    break
                jobs[pool.submit(inspect, path)] = path
            if not jobs:
                break
            report("、".join(p.name for p in jobs.values()))
            completed, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in completed:
                path = jobs.pop(job)
                try:
                    rows, hit = job.result()
                except Cancelled:
                    continue
                except Exception as exc:
                    native = getattr(exc, "native_code", None)
                    if native is not None:
                        record("fx.scan_exit", task="scan", phase=f"pid-{exc.child_pid}",
                               code=f"0x{native:08X}")
                    if native == 0xC0000005:
                        try:
                            blocked[fingerprint(path)] = "0xC0000005"
                            for entry in by_path.get(str(path), []):
                                entry["quarantined"] = True
                        except OSError:
                            pass
                    errors.append(f"{path.name} · {exc}")
                else:
                    if hit:
                        cached += 1
                    else:
                        plugins = {
                            k: v for k, v in plugins.items() if v["path"] != str(path)
                        }
                        for row in rows:
                            blocked.pop(row["stamp"], None)
                            ident = hashlib.sha256(
                                (str(path) + "\0" + row["name"]).encode()
                            ).hexdigest()
                            plugins[ident] = row
                    count += len(rows)
                done += 1
    report("")
    if not cancelled.is_set():
        # A new scan also evicts uninstalled bundles, without dropping entries
        # that merely timed out or need authorization.
        plugins = {k: v for k, v in plugins.items() if Path(v["path"]).exists()}
    if blocked or quarantine.exists():
        atomic_json(quarantine, blocked)
    atomic_json(home() / "plugins.json", plugins)
    return ("scanned", count, errors)


def resolve(effects, live=False):
    plugins = registry()
    chain = []
    for insert in effects:
        if not live and not insert["enabled"]:
            continue
        plugin = plugins.get(insert["id"])
        if not plugin or not Path(plugin["path"]).exists():
            if live and not insert["enabled"]:
                chain.append(None)
                continue
            raise ValueError(tr("找不到 {}，请重新扫描、旁通或移除").format(insert['name']))
        chain.append(
            dict(
                path=plugin["path"],
                name=plugin["name"],
                params=insert["params"],
                state=insert.get("state", ""),
            )
        )
    return chain


def process(effects, signal, rate):
    chain = resolve(effects)
    return invoke(dict(chain=chain, rate=rate), signal) if chain else signal
