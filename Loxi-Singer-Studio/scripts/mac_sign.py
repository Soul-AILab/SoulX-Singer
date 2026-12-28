"""Ad-hoc signing for local macOS test builds. No Developer ID or notarization."""

from pathlib import Path
import shutil
import subprocess
import sys


def prepare_frameworks(resources):
    # Some PySide wheels flatten the three top-level framework links during
    # extraction. Restore the standard versioned layout before sealing resources.
    qt = resources / "python/lib/python3.10/site-packages/PySide6/Qt/lib"
    for framework in qt.glob("*.framework"):
        version = framework / "Versions/A"
        if not (version / framework.stem).is_file():
            raise ValueError(f"Missing framework executable in {framework}")
        copy = framework / "Resources"
        if copy.is_dir() and not copy.is_symlink():
            for path in copy.rglob("*"):
                if path.is_file() and path.read_bytes() != (version / path.relative_to(framework)).read_bytes():
                    raise ValueError(f"Conflicting framework resources in {framework}")
            shutil.rmtree(copy)
        for name, target in (
            ("Versions/Current", "A"),
            ("Resources", "Versions/Current/Resources"),
            (framework.stem, f"Versions/Current/{framework.stem}"),
        ):
            link = framework / name
            if not link.is_symlink():
                link.symlink_to(target)


def sign(app):
    app = Path(app).resolve()
    resources = app / "Contents/Resources"
    prepare_frameworks(resources)
    notice = resources / "NOTICE"
    if notice.is_file():
        notice.write_text(notice.read_text(encoding="utf8").replace(
            "/qt/6.8/6.8.3/", "/qt/6.9/6.9.3/"), encoding="utf8")
    if sys.platform == "darwin":
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", "--timestamp=none",
                        str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", "--verbose=2",
                        str(app)], check=True)
    else:
        subprocess.run(["rcodesign", "sign", str(app)], check=True)
    seal = app / "Contents/_CodeSignature/CodeResources"
    if not seal.is_file() or not seal.stat().st_size:
        raise RuntimeError(f"Missing macOS resource seal for {app}")
