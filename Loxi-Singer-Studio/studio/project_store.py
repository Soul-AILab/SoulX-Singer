"""Project media are immutable once imported. Publish the document last."""
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Event

from . import presets
from .files import new_file
from .i18n import tr
from .score import atomic_json


def stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def stream_hash(path, cancel, target=None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if cancel.is_set():
                raise InterruptedError
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
    return digest.hexdigest()


def verify(path, digest, cache, cancel):
    if path.is_symlink():
        raise OSError(tr("素材目标不能为符号链接"))
    before = stamp(path)
    if cache.get(path) != (before, digest):
        if stream_hash(path, cancel) != digest or stamp(path) != before:
            raise OSError(tr("素材校验失败，未覆盖工程") + " · " + path.name)
        cache[path] = before, digest


def store(src, folder, key, cache, cancel):
    before = stamp(src)
    # Content-addressed files can be reused on save, including after reopening.
    digest = src.stem.split("--")[0]
    if re.fullmatch("[0-9a-f]{64}", digest) and src.parent.suffix == ".media":
        verify(src, digest, cache, cancel)
    if src.parent == folder:
        return src
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink():
        raise OSError(tr("素材目标不能为符号链接"))
    with new_file(folder) as stream:
        tmp = Path(stream.name)
        try:
            digest = stream_hash(src, cancel, stream)
            stream.close()
            if stamp(src) != before or tmp.stat().st_size != before[2]:
                raise OSError(tr("保存期间素材发生变化，请重试"))
            stem = digest
            if key == "reference" and presets.is_personal(src):
                slug = "".join(c if c.isalnum() or c in " ·_-" else "_" for c in presets.label(src))
                stem += "--" + slug[:36].strip()
            dest = folder / (stem + src.suffix.lower())
            if dest.exists() or dest.is_symlink():
                verify(dest, digest, cache, cancel)
            else:
                os.replace(tmp, dest)
                cache[dest] = stamp(dest), digest
            return dest
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def pack(path, data, fields, cache, cancel=None):
    cancel = cancel or Event()
    folder = path.with_suffix(".media")
    links = {}
    for obj, key in fields:
        value = obj[key]
        if value not in links:
            src = Path(value).resolve()
            if preset := presets.portable(str(src)):
                obj[key] = preset
                continue
            if not src.is_file():
                if key == "render_path":
                    obj[key] = ""
                    obj["render_recipe"] = ""
                    continue
                raise FileNotFoundError(tr("素材缺失，未覆盖工程") + " · " + str(src))
            links[value] = str(store(src, folder, key, cache, cancel))
        obj[key] = Path(os.path.relpath(links[value], path.parent)).as_posix()
    if cancel.is_set():
        raise InterruptedError
    atomic_json(path, data)
    return links


def relink(project, links):
    for track in project.tracks:
        track.reference = links.get(track.reference, track.reference)
        track.annotation = links.get(track.annotation, track.annotation)
        for clip in track.clips:
            clip.path = links.get(clip.path, clip.path)
            clip.render_path = links.get(clip.render_path, clip.render_path)


def write_draft(root, data, session):
    """Keep the most recent draft of the previous sessions, including legacy drafts."""
    last = root / "recovery.json"
    if last.is_file():
        old = last.read_bytes()
        try:
            previous = json.loads(old).get("session")
        except (ValueError, AttributeError):
            previous = None
        if previous != session:
            directory = root / "drafts"
            directory.mkdir(exist_ok=True)
            name = hashlib.sha256(old).hexdigest()[:24] + ".json"
            with new_file(directory) as stream:
                tmp = Path(stream.name)
                stream.write(old)
            os.replace(tmp, directory / name)
            for item in drafts(root)[10:]:
                item.unlink(missing_ok=True)
    atomic_json(last, dict(data, session=session))


def drafts(root):
    return sorted((p for p in (root / "drafts").glob("*.json")
                   if re.fullmatch("[0-9a-f]{24}", p.stem)),
                  key=lambda p: p.stat().st_mtime_ns, reverse=True)
