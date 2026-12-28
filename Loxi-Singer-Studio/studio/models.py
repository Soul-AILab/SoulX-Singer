import errno
import hashlib
from http.client import IncompleteRead
import json
import os
import ssl
from functools import lru_cache
import sys
import time
import urllib.request
from urllib.parse import urlsplit
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, local, Condition
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from .files import new_file
from . import __version__, svc_update, windows_amd

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
CATALOG = json.loads(
    (Path(__file__).parent / "catalog.json").read_text(encoding="utf8")
)


# On disk each component has one owner, even when several features use it.
# Desktop SVS can extract F0 with FFT-YIN when RMVPE isn't installed.
LOCAL_MODELS = {
    "svs": ("svs",),
    "transcribe": ("pitch", "rosvot", "asr"),
    "english": ("pitch", "rosvot", "parakeet"),
    "svc": ("svc", "pitch", "whisper"),
    "separate": ("separate",),
}


def home():
    override = os.getenv("LOXI_STUDIO_HOME") or os.getenv("SOULX_STUDIO_HOME")
    if override:
        return Path(override).resolve()
    # Saved model, recording and interpreter paths can be absolute. Reuse the
    # original profile in place on upgrade, including after a language restart.
    if sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    elif os.name == "nt":
        root = Path(os.environ["LOCALAPPDATA"])
    else:
        root = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share"))
        old = root / "soulx-singer-studio"
        return old if old.is_dir() else root / "loxi-singer-studio"
    old = root / "SoulX Singer Studio"
    return old if old.is_dir() else root / "Loxi Singer Studio"


def writable_folder(path):
    """Check a real create/write/delete. Windows ACLs can make os.access unreliable."""
    path.mkdir(parents=True, exist_ok=True)
    handle = new_file(path)
    probe = Path(handle.name)
    try:
        with handle:
            handle.write(b"1")
    finally:
        probe.unlink()


# Original checkpoints remain usable after an upgrade. Only download MeanFlow.
ORIGINAL = {"svs": ("model.pt", 2818092278), "svc": ("model-svc.pt", 2793965154)}


def model_root(paths=None):
    return Path((paths or {}).get("_root") or home() / "models")


def managed_files(key, paths=None):
    files = CATALOG[key]["files"]
    if key == "svc":
        return [svc_update.active(model_root(paths) / key, files[0])]
    return files


def meanflow(key, paths):
    """Prefer the new weights, keeping explicitly selected original files usable."""
    if key not in ORIGINAL:
        return False
    folder = Path(paths.get(key) or model_root(paths) / key)
    name, size = ORIGINAL[key]
    if folder.is_file():
        return folder.stat().st_size != size
    info = (CATALOG[key]["files"] if paths.get(key) else managed_files(key, paths))[0]
    candidate = folder / info["name"]
    if candidate.is_file() and candidate.stat().st_size == info["size"]:
        return True
    old = folder / name
    return not (old.is_file() and old.stat().st_size == size)


def model_files(key, paths):
    folder = Path(paths.get(key) or model_root(paths) / key)
    if key in ORIGINAL and not meanflow(key, paths):
        return [str((folder if folder.is_file() else folder / ORIGINAL[key][0]).resolve())]
    files = []
    specs = CATALOG[key]["files"] if paths.get(key) else managed_files(key, paths)
    for f in specs:
        # Accept either the upstream repository root or its component subdirectory.
        relative = Path(f["name"])
        candidates = [folder / relative]
        if len(relative.parts) > 1:
            candidates.append(folder.joinpath(*relative.parts[1:]))
        if len(CATALOG[key]["files"]) == 1 and folder.is_file():
            candidates.insert(0, folder)
        match = next(
            (p for p in candidates if p.is_file() and p.stat().st_size == f["size"]),
            None,
        )
        if match is None:
            raise ValueError(
                f"请在模型库安装或定位 {CATALOG[key]['title']}（缺少 {f['name']}）"
            )
        files.append(str(match.resolve()))
    return files


# Download selection is independent of the minimum requirements of each job.
DOWNLOAD_GROUPS = {
    "svs": LOCAL_MODELS["svs"],
    "transcribe": tuple(dict.fromkeys(LOCAL_MODELS["transcribe"] + LOCAL_MODELS["english"])),
    "svc": LOCAL_MODELS["svc"],
    "separate": LOCAL_MODELS["separate"],
}


def missing_components(kind, paths, *, components=None):
    missing = []
    for key in LOCAL_MODELS[kind] if components is None else components:
        try:
            model_files(key, paths)
        except (ValueError, OSError):
            missing.append(key)
    return missing


def download_bytes(keys, paths=None):
    """Estimate missing whole files in the managed cache, excluding complete files."""
    size = 0
    for key in keys:
        for info in managed_files(key, paths):
            target = model_root(paths) / key / info["name"]
            if not target.is_file() or target.stat().st_size != info["size"]:
                size += info["size"]
    return size


class DownloadRedirect(urllib.request.HTTPRedirectHandler):
    # Python 3.10 does not handle HTTP 308. Preserve Range on GET redirects
    # exactly as for 307, including the standard redirect count/loop limits.
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.type == "https" and urlsplit(newurl).scheme != "https":
            raise ValueError("Insecure download redirect")
        return super().redirect_request(req, fp, 307 if code == 308 else code, msg, headers, newurl)


def open_download(request, timeout):
    # Relocatable macOS Python can have no system CA bundle at its OpenSSL prefix.
    ca = ROOT / "inference/lib/python3.10/site-packages/certifi/cacert.pem"
    handlers = [DownloadRedirect()]
    if sys.platform == "darwin" and ca.is_file():
        handlers.append(urllib.request.HTTPSHandler(context=download_ssl_context(str(ca))))
    # HF Mirror rejects urllib's default client on small files such as Whisper config.json.
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", f"Loxi-Singer-Studio/{__version__}")]
    return opener.open(request, timeout=timeout)


@lru_cache(maxsize=1)
def download_ssl_context(ca):
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=ca)
    return context


class IntegrityError(ValueError):
    pass


class DownloadSlots:
    """Bound network workers across model tasks and give queued blocks a fair turn."""

    def __init__(self, limit):
        self.free = limit
        self.changed = Condition()
        self.waiting = deque()

    @contextmanager
    def acquire(self, stopped):
        ticket = object()
        with self.changed:
            self.waiting.append(ticket)
            try:
                while not self.free or self.waiting[0] is not ticket:
                    if stopped():
                        raise InterruptedError("已取消")
                    self.changed.wait(0.2)
                self.free -= 1
            finally:
                self.waiting.remove(ticket)
                self.changed.notify_all()
        try:
            yield
        finally:
            with self.changed:
                self.free += 1
                self.changed.notify_all()


_model_slots = DownloadSlots(8)


class Transfer:
    """Compare actual block throughput, including connection and redirect overhead."""

    def __init__(self, info, progress):
        self.info = info
        self.progress = progress
        self.rates = {}
        self.endpoints = {}
        self.samples = deque([(time.monotonic(), 0)])
        self.last = 0
        self.network = 0
        self.host = ""

    def observe(self, host, size, elapsed):
        sample = size / max(0.001, elapsed)
        self.rates[host] = 0.4 * self.rates.get(host, sample) + 0.6 * sample

    def choose(self, available, index):
        if len(available) == 1:
            return available[0]
        # Spread the first requests over all origins. After measuring, don't
        # give one CDN twice the traffic merely because it has two front doors.
        if not any(self.rates.get(u, 0) for u in available):
            return available[index % len(available)]
        ranked = sorted(available, key=lambda u: self.rates.get(u, 0), reverse=True)
        seen, pool = set(), []
        for url in ranked:
            if self.rates.get(url, 0) * 1.35 < self.rates[ranked[0]]:
                break
            endpoint = self.endpoints.get(url) or url
            if endpoint not in seen:
                seen.add(endpoint)
                pool.append(url)
        return pool[index % len(pool)]

    def sluggish(self, host, size, elapsed):
        # A single connection can stall even if the rest of this host is fast.
        # Allow a fresh connection in official-only mode, too.
        if elapsed < 6:
            return False
        current = size / elapsed
        other = max((v for u, v in self.rates.items() if u != host), default=0)
        return other > 3 * current or self.rates.get(host, 0) > 5 * current

    def update(self, done, host, count):
        now = time.monotonic()
        if host and count > 0:
            self.network += count
            self.host = self.endpoints.get(host) or urlsplit(host).hostname
        total = self.info["size"]
        if now - self.last < 0.45 and done < total:
            return
        self.last = now
        self.samples.append((now, self.network))
        while len(self.samples) > 2 and self.samples[1][0] < now - 6:
            self.samples.popleft()
        start, previous = self.samples[0]
        speed = (self.network - previous) / max(0.1, now - start)
        stats = ""
        if self.host and now - start >= 0.4:
            stats = f" · {self.host}"
            if speed >= 0.01 * 1048576:
                stats += f" · {speed / 1048576:.2f} MiB/s"
                eta = round(max(0, total - done) / speed)
                if 0 < eta < 86400:
                    stats += f" · ETA {eta//60:02}:{eta%60:02}"
        self.progress(f"{Path(self.info['name']).name}{stats}   {done * 100 // total}%")


def ranged_file(info, tmp, progress, stopped, *, log=None, transfer=None):
    """Resume blocks and partial model ranges; verify the assembled file before publication."""
    block_size = 8 * 1024 * 1024
    pieces = tmp.parent / (".parts-" + info["sha256"])
    if pieces.is_symlink():
        raise ValueError("Invalid download folder")
    pieces.mkdir(exist_ok=True)
    offsets = range(0, info["size"], block_size)
    lock = Lock()
    aborted = Event()
    urls = info.get("urls") or [info["url"]]
    attempts = 1 if info.get("fallback") else max(5 if transfer else 3, len(urls))
    failed = set()
    worker = local()
    received = 0

    def advance(count, host=None):
        nonlocal received
        with lock:
            received += count
            if transfer:
                # 100% is reserved for a successfully verified file.
                transfer.update(min(received, info["size"] - 1), host, count)
            else:
                progress(received)

    def fetch(start):
        if aborted.is_set():
            return
        if transfer:
            with _model_slots.acquire(stopped):
                fetch_block(start)
        else:
            fetch_block(start)

    def fetch_block(start):
        if aborted.is_set():
            return
        if stopped():
            raise InterruptedError("已取消")
        end = min(start + block_size, info["size"]) - 1
        part = pieces / str(start)
        size = end - start + 1
        if part.is_file() and part.stat().st_size == size:
            advance(size)
            return

        if transfer:
            scratch = pieces / f"{start}.partial"
            if scratch.is_symlink() or (scratch.exists() and scratch.stat().st_nlink > 1):
                raise ValueError("Invalid partial download")
            scratch.touch(exist_ok=True)
            retained = scratch.stat().st_size
            if retained >= size:
                scratch.unlink()
                scratch.touch()
            elif retained:
                advance(retained)
        else:
            with new_file(pieces) as f:
                scratch = Path(f.name)
        previous = None
        try:
            for attempt in range(attempts):
                if stopped():
                    raise InterruptedError("已取消")
                if aborted.is_set():
                    return
                if transfer and attempt >= 2:
                    from .i18n import tr
                    progress(tr("正在重连（第 {} 次）…").format(attempt))
                    for _ in range(10 * 2 ** (attempt - 2)):
                        if aborted.wait(0.1):
                            return
                        if stopped():
                            raise InterruptedError("已取消")
                with lock:
                    available = [u for u in urls if u not in failed] or urls
                    if transfer:
                        if previous and len(urls) > 1:
                            available = [u for u in available if u != previous] or [u for u in urls if u != previous]
                        host = transfer.choose(available, start // block_size)
                    else:
                        # Preserve runtime package source priorities.
                        if getattr(worker, "host", None) not in available:
                            worker.host = available[(start // block_size) % min(2, len(available))]
                        host = worker.host

                # Only verified ranges are appended. Retain the partial block
                # across slow connections, even when the next request changes host.
                offset = scratch.stat().st_size
                pos = start + offset
                request = urllib.request.Request(
                    host + f"?download=true&part={pos}&retry={attempt}",
                    headers={"Range": f"bytes={pos}-{end}"},
                )
                retry = attempt + 1 < attempts
                timeout = 20 if len(urls) > 1 or info.get("fallback") else 45
                if transfer and retry:
                    timeout = 12
                began = time.monotonic()
                written = 0
                try:
                    with open_download(request, timeout=timeout) as r, scratch.open("ab") as f:
                        if transfer:
                            endpoint = urlsplit(getattr(r, "geturl", lambda: host)()).hostname
                            with lock:
                                transfer.endpoints[host] = endpoint
                        if r.headers.get("Content-Range") != f"bytes {pos}-{end}/{info['size']}":
                            raise ValueError("服务器未返回请求的数据范围")
                        read = getattr(r, "read1", r.read) if transfer else r.read
                        while data := read(256 * 1024):
                            if aborted.is_set():
                                return
                            if stopped():
                                raise InterruptedError("已取消")
                            if offset + written + len(data) > size:
                                raise ValueError("下载块过长")
                            f.write(data)
                            written += len(data)
                            advance(len(data), host)
                            if transfer and retry and size - offset - written > 256 * 1024:
                                elapsed = time.monotonic() - began
                                if elapsed >= 6:
                                    with lock:
                                        if transfer.sluggish(host, written, elapsed):
                                            raise TimeoutError("Slow model download")
                    if scratch.stat().st_size != size:
                        raise IOError("下载块不完整")
                except InterruptedError:
                    aborted.set()
                    raise
                except (ValueError, OSError, IncompleteRead) as exc:
                    if not retry or getattr(exc, "errno", None) in (errno.ENOSPC, errno.EACCES, errno.EROFS):
                        aborted.set()
                        raise
                    previous = host
                    if not transfer or isinstance(exc, ValueError) or scratch.stat().st_size >= size:
                        scratch.write_bytes(b"")
                        advance(-offset - written)
                    with lock:
                        if host not in failed and log:
                            log(f"{urlsplit(host).hostname} · retry")
                        failed.add(host)
                    continue
                os.replace(scratch, part)
                if transfer:
                    with lock:
                        transfer.observe(host, written, time.monotonic() - began)
                return
        finally:
            if not transfer:
                scratch.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=6 if len(urls) > 1 else 4) as pool:
        for _ in pool.map(fetch, offsets):
            pass
    if transfer:
        from .i18n import tr
        phase = tr("合并校验")
        progress(f"{phase}   0%")
        began = last = time.monotonic()
        merged = 0
    digest = hashlib.sha256()
    with tmp.open("wb") as out:
        for start in offsets:
            if stopped():
                raise InterruptedError("已取消")
            with (pieces / str(start)).open("rb") as part:
                while data := part.read(1024 * 1024):
                    if stopped():
                        raise InterruptedError("已取消")
                    out.write(data)
                    digest.update(data)
                    if transfer:
                        merged += len(data)
                        now = time.monotonic()
                        if now - last >= 0.5:
                            last = now
                            total = info["size"]
                            seconds = round((total - merged) * (now - began) / merged)
                            eta = f" · ETA {seconds//60:02}:{seconds%60:02}" if 0 < seconds < 86400 else ""
                            progress(f"{phase} · {merged/1048576:.0f}/{total/1048576:.0f} MiB"
                                     f"{eta}   {min(99, merged * 100 // total)}%")
    if stopped():
        raise InterruptedError("已取消")
    if digest.hexdigest() != info["sha256"]:
        shutil.rmtree(pieces, ignore_errors=True)
        raise IntegrityError("文件完整性校验失败，请重新下载")
    if transfer:
        progress(f"{phase}   100%")
    return pieces


def model_urls(info, source):
    url = info["url"]
    ms = info.get("modelscope")
    if source == "modelscope":
        if not ms:
            from .i18n import tr
            raise ValueError(tr("此版本未在 ModelScope 上提供，请切换下载源。"))
        return [ms]
    if url.startswith("https://huggingface.co/"):
        mirror = url.replace("https://huggingface.co/", "https://hf-mirror.com/", 1)
        if source == "mirror":
            return [mirror]
        if source in ("auto", "hf-mirror"):
            return ([ms] if ms else []) + [mirror, url]
    if info.get("ms_only") and source not in ("auto", "hf-mirror"):
        from .i18n import tr
        raise ValueError(tr("请切回 ModelScope 或自动下载该版本。"))
    return [url]


def file_digest(path, stopped):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            if stopped():
                raise InterruptedError("已取消")
            digest.update(block)
    return digest.hexdigest()


def download(
    key, folder, progress=lambda msg: None, stopped=lambda: False, source="hf-mirror",
    *, files=None,
):
    if files is None:
        files = managed_files(key) if Path(folder) == model_root() / key else CATALOG[key]["files"]
    for f in files:
        target = Path(folder) / f["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == f["size"]:
            if file_digest(target, stopped) == f["sha256"]:
                continue
        required = f["size"]
        if required > 32 * 1024 * 1024:
            pieces = target.parent / (".parts-" + f["sha256"])
            cached = sum(p.stat().st_size for p in pieces.glob("*")
                         if p.name.removesuffix(".partial").isdigit() and p.is_file())
            required += max(0, required - cached)
        if shutil.disk_usage(target.parent).free < required:
            from .i18n import tr
            raise OSError(errno.ENOSPC, tr("模型目录可用空间不足，请更改位置或释放空间。"))
        urls = model_urls(f, source)
        for index, url in enumerate(urls):
            if stopped():
                raise InterruptedError("已取消")
            progress(f"{target.name} · {urlsplit(url).hostname or '本地文件'}")
            try:
                spec = dict(f, url=url, fallback=index < len(urls)-1)
                if index == 0 and len(urls) > 1 and f["size"] > 32 * 1024 * 1024:
                    # If mixed ranges fail verification, retry each remaining source independently.
                    spec.update(urls=urls, fallback=False)
                try:
                    download_file(spec, target, progress, stopped)
                except IntegrityError:
                    if len(urls) > 1 and "urls" not in spec:
                        raise
                    # A bad mixed download implicates no single origin. Retry
                    # the first one alone before the outer loop tries the rest.
                    spec.pop("urls", None)
                    spec["fallback"] = len(urls) > 1
                    download_file(spec, target, progress, stopped)
                break
            except InterruptedError:
                raise
            except (ValueError, OSError, IncompleteRead) as e:
                if index == len(urls) - 1 or getattr(e, "errno", None) in (errno.ENOSPC, errno.EACCES, errno.EROFS):
                    raise
                next_source = urlsplit(urls[index + 1]).hostname
                label = "HF-Mirror" if next_source == "hf-mirror.com" else "Hugging Face"
                progress(f"{urlsplit(url).hostname} 下载失败，切换 {label}（{type(e).__name__}）")


def download_file(f, target, progress, stopped):
    with new_file(target.parent) as out:
        tmp = Path(out.name)
    try:
        if f["size"] > 32 * 1024 * 1024 and f["url"].startswith("https://"):
            pieces = ranged_file(f, tmp, progress, stopped, transfer=Transfer(f, progress))
            os.replace(tmp, target)
            shutil.rmtree(pieces, ignore_errors=True)
            return
        attempts = 1 if f.get("fallback") else 3
        for attempt in range(attempts):
            try:
                digest = hashlib.sha256()
                size = 0
                url = f["url"] + (f"?retry={time.time_ns()}" if attempt else "")
                with (
                    open_download(url, timeout=20 if f.get("fallback") else 40) as response,
                    tmp.open("wb") as out,
                ):
                    while block := response.read(1024 * 1024):
                        if stopped():
                            raise InterruptedError("已取消")
                        out.write(block)
                        digest.update(block)
                        size += len(block)
                        progress(f"{target.name}   {size * 100 // f['size']}%")
                if size != f["size"] or digest.hexdigest() != f["sha256"]:
                    raise ValueError(f"{target.name} 校验失败")
                break
            except InterruptedError:
                raise
            except (OSError, ValueError):
                if attempt + 1 == attempts or stopped():
                    raise
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def managed_python(flavor=None):
    if flavor == windows_amd.FLAVOR:
        return home() / f"runtime-rocm-{windows_amd.VERSION}" / "Scripts/python.exe"
    env = home() / "runtime"
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def bundled_python():
    return ROOT / "inference" / "bin" / "python3.10"


def runtime_marker(path):
    for version in (windows_amd.VERSION, "7.2.1"):
        if Path(path) == home() / f"runtime-rocm-{version}" / "Scripts/python.exe":
            return home() / f".runtime-rocm-{version}-installing"
    if Path(path) == managed_python():
        return home() / ".runtime-installing"
    return None


def incomplete_runtime(path):
    marker = runtime_marker(path)
    return marker is not None and marker.exists()


def inference_python(settings):
    if settings.get("python") and Path(settings["python"]) != managed_python():
        return settings["python"]
    bundled = bundled_python()
    return str(bundled if bundled.is_file() else managed_python())
