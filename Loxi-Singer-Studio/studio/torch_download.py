"""Pinned Windows runtime artifacts, independent of the PyPI mirror."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import time

from . import amd_wheels, models, windows_amd
from .i18n import tr

# SHA-256 from https://download.pytorch.org/whl/{flavor}/{project}/
# The release ships a 64-bit CPython 3.10 interpreter on Windows.
VERSIONS = {"cu118": "2.7.1", "cu128": "2.8.0", "cpu": "2.8.0"}
WHEELS = {
    "cu118": {
        "torch": (2817209444, "af4833e36a8e964681a4dad7775f559cf043bd42c9d0c0b5e0619f9d0e44cb56"),
        "torchaudio": (4088269, "da55035d325d4523981c48413da8e34321ef6d9306fa71b04b96dc04b3ed8318"),
    },
    "cu128": {
        "torch": (3461427674, "43938e9a174c90e5eb9e906532b2f1e21532bbfa5a61b65193b4f54714d34f9e"),
        "torchaudio": (4672929, "5d7a9d913e2744573ed3b7ec2f781ed39833c81c9c41859973ec10ac174c2366"),
    },
    "cpu": {
        "torch": (619389681, "7cc4af6ba954f36c2163eab98cf113c137fc25aa8bbf1b06ef155968627beed2"),
        "torchaudio": (2496147, "e9e68f16f1afe108f0cb1c7d636d0242fdc43cbbcaab222a72a373b9d2799134"),
    },
}


def sources(flavor, name, mirrors):
    if flavor == windows_amd.FLAVOR:
        package = name.split("-", 1)[0].replace("_", "-")
        return [f"https://stable.repo.amd.com/rocm/whl-next/{package}/" + name.replace("+", "%2B")]
    path = flavor + "/" + name.replace("+", "%2B")
    urls = [
        "https://download.pytorch.org/whl/" + path,
        "https://download-r2.pytorch.org/whl/" + path,
    ]
    if mirrors:
        urls[:0] = [
            f"https://mirrors.aliyun.com/pytorch-wheels/{flavor}/{name}",
            "https://mirror.nju.edu.cn/pytorch/whl/" + path,
        ]
    return urls


def valid(path, size, digest, check):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check()
            h.update(chunk)
    return h.hexdigest() == digest


def download_wheels(flavor, mirrors, progress, check, log, *, targets=()):
    folder = models.home() / "wheel-cache"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    files = amd_wheels.select(targets) if flavor == windows_amd.FLAVOR else WHEELS[flavor]
    for artifact, (size, digest) in files.items():
        check()
        if flavor == windows_amd.FLAVOR:
            name, package = artifact, artifact.split("-", 1)[0]
        else:
            package = artifact
            name = f"{package}-{VERSIONS[flavor]}+{flavor}-cp310-cp310-win_amd64.whl"
        path = folder / name
        paths.append(path)
        if valid(path, size, digest, check):
            continue
        urls = sources(flavor, name, mirrors)
        info = dict(name=name, urls=urls, size=size, sha256=digest)
        last = 0
        logged = -1

        def update(done):
            nonlocal last, logged
            now = time.monotonic()
            if now - last >= 0.25 or done == size:
                last = now
                unit, scale = ("KB", 1e3) if size < 1e6 else ("MB", 1e6)
                detail = f"{package} · {done / scale:.1f} / {size / scale:.1f} {unit}"
                percent = done * 100 // size
                progress(percent, detail)
                if percent // 10 > logged:
                    log(f"{detail} · {percent}%")
                    logged = percent // 10

        log(tr("分块下载并校验 {}").format(name))
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            tmp = Path(out.name)
        try:
            try:
                parts = models.ranged_file(info, tmp, update, check, log=log)
            except models.IntegrityError:
                if not mirrors or flavor == windows_amd.FLAVOR:
                    raise
                log(tr("文件校验失败，改用官方源重新下载"))
                info["urls"] = sources(flavor, name, False)
                parts = models.ranged_file(info, tmp, update, check, log=log)
            check()
            tmp.replace(path)
            shutil.rmtree(parts, ignore_errors=True)
        finally:
            tmp.unlink(missing_ok=True)
    return paths
