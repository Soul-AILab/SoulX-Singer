"""Install a tested three-platform build locally. Never push installers to Git."""

import argparse
import hashlib
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1] / "dist" / "release"
PLATFORMS = ("linux-x86_64.tar.gz", "macOS-arm64.dmg", "windows-x64.exe")
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def version_key(text):
    if not VERSION.fullmatch(text):
        raise ValueError(f"Invalid version {text!r}")
    return tuple(map(int, text.split(".")))


def installers(folder, version):
    version_key(version)
    # Verified archives from before the rebrand retain their original filenames.
    name = "Loxi-Singer-Studio"
    if not (folder / f"{name}-{version}-{PLATFORMS[0]}").is_file() and (
        folder / "SHA256SUMS"
    ).is_file():
        name = "SoulX-Singer-Studio"
    return [
        folder / f"{name}-{version}-{platform}" for platform in PLATFORMS
    ]


def checksum(folder, version):
    rows = []
    for path in installers(folder, version):
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or unsafe installer: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(f"{digest.hexdigest()}  {path.name}\n")
    return "".join(rows)


def verify(folder, version):
    manifest = folder / "SHA256SUMS"
    if (
        folder.is_symlink()
        or manifest.is_symlink()
        or manifest.read_text("ascii") != checksum(folder, version)
    ):
        raise ValueError(f"Invalid release or checksum: {folder}")


def existing(root):
    # The first desktop build predates version directories.
    if (root / "SHA256SUMS").is_file():
        yield "0.1.0", root
    for folder in root.iterdir():
        if VERSION.fullmatch(folder.name) and (folder / "SHA256SUMS").is_file():
            yield folder.name, folder


def publish(source, version, root=ROOT, *, apply=False, retire_typo=False):
    """Copy atomically, verify before pruning, leave non-release files untouched."""
    version_key(version)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or source.is_symlink():
        raise ValueError("Use real directories")
    destination = root / version
    if destination.is_symlink() or destination.exists():
        raise ValueError(f"Refusing to overwrite {destination}")
    digest = checksum(source, version)
    if (source / "SHA256SUMS").exists():
        verify(source, version)
    old = sorted(existing(root), key=lambda row: version_key(row[0]), reverse=True)
    # The historical 3.0.0 release was reissued as 0.3.0. Opt in only for that migration.
    if retire_typo:
        if ("0.3.0", root / "0.3.0") not in old or version_key(version) >= (3, 0, 0):
            raise ValueError("Expected the historical 0.3.0 correction")
        old.sort(key=lambda row: row[0] == "3.0.0")
    if old and version_key(old[0][0]) >= version_key(version):
        raise ValueError("Publish a newer release")
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = [pool.submit(verify, folder, name) for name, folder in old]
        for check in checks:
            check.result()
    print("Keep:", version, *[v for v, _ in old[:1]])
    print("Retire:", *[v for v, _ in old[1:]])
    if not apply:
        return
    with TemporaryDirectory(dir=root) as staging:
        stage = Path(staging)
        for path in installers(source, version):
            shutil.copy2(path, stage / path.name)
        (stage / "SHA256SUMS").write_bytes(digest.encode("ascii"))
        verify(stage, version)
        stage.rename(destination)
    verify(destination, version)
    if old:
        verify(old[0][1], old[0][0])
    for name, folder in old[1:]:
        for path in installers(folder, name) + [folder / "SHA256SUMS"]:
            path.unlink()
        if folder != root and not any(folder.iterdir()):
            folder.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("source", type=Path, help="Directory of tested installers")
    parser.add_argument(
        "--apply", action="store_true", help="Copy and retain latest two local versions"
    )
    parser.add_argument(
        "--retire-typo",
        action="store_true",
        help="Retire historical 3.0.0 corrected to 0.3.0",
    )
    args = parser.parse_args()
    publish(args.source, args.version, apply=args.apply, retire_typo=args.retire_typo)
