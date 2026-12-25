"""Fetch pinned native editor runtimes for the portable packager (Python 3.12+)."""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, path, expected=None, china_mirror=False):
    def valid():
        if not path.is_file() or not expected:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected

    if valid():
        return
    import shutil

    urls = [url]
    if china_mirror and expected and url.startswith("https://files.pythonhosted.org/packages/"):
        urls.insert(0, url.replace("files.pythonhosted.org", "mirrors.aliyun.com/pypi"))
    for source in urls:
        try:
            with urllib.request.urlopen(source, timeout=120) as response, path.open("wb") as f:
                shutil.copyfileobj(response, f)
            if expected and not valid():
                raise ValueError(f"校验失败 {path.name}")
            return
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            if source == url:
                raise


def main(target, cache, china_mirror=False):
    dest = cache / f"wheels-{target}"
    dest.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((ROOT / "scripts/portable.lock.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        jobs = []
        for f in manifest[target]:
            parent = cache if f["runtime"] else dest
            jobs.append(pool.submit(fetch, f["url"], parent / f["name"], f["sha256"], china_mirror))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=["win", "mac"])
    p.add_argument("cache", type=Path)
    p.add_argument("--china-mirror", action="store_true")
    args = p.parse_args()
    main(args.target, args.cache, args.china_mirror)
