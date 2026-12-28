"""Local singers own immutable audio takes. Projects can keep referencing retired takes."""

from dataclasses import dataclass, field, replace
import json
import math
import shutil
from pathlib import Path
from uuid import uuid4

import soundfile as sf

from . import presets
from .models import home
from .score import LANGUAGES, Note, Score, atomic_json, phone_for, segments
from .i18n import tr


@dataclass(frozen=True)
class Take:
    name: str
    path: Path
    annotation: Path = None


@dataclass(frozen=True)
class Singer:
    name: str
    language: str
    takes: tuple
    folder: Path = None
    builtin: bool = False

    def save(self, takes):
        takes = tuple(takes)
        if self.builtin:
            prefs = presets.preferences()
            for old in self.takes:
                entry = prefs.setdefault(old.path.name, {})
                new = next((t for t in takes if t.path == old.path), None)
                if new is None:
                    entry["hidden"] = True
                elif new.name != old.name:
                    entry["name"] = new.name
                if self.name != presets.LABELS[old.path.name].partition(" · ")[0]:
                    entry["singer"] = self.name
                else:
                    entry.pop("singer", None)
            atomic_json(home() / "voices" / "presets.json", prefs)
        else:
            if not self.folder:
                raise ValueError(tr("请选择个人歌手和录音"))
            index = self.folder / "singer.json"
            retired = json.loads(index.read_text(encoding="utf8")).get("retired", []) if index.exists() else []
            active = {t.path for t in takes}
            retired.extend(dict(name=t.name, file=t.path.name) for t in self.takes if t.path not in active)
            atomic_json(index, dict(
                name=self.name, language=self.language, retired=retired,
                takes=[dict(name=t.name, file=t.path.name) for t in takes],
            ))
        return replace(self, takes=takes)


def restore_presets():
    atomic_json(home() / "voices" / "presets.json", {})


def catalog():
    singers = []
    for file in sorted((home() / "voices").glob("*/singer.json")):
        try:
            item = json.loads(file.read_text(encoding="utf8"))
            takes = tuple(
                Take(t["name"], file.parent / t["file"])
                for t in item["takes"]
                if Path(t["file"]).name == t["file"]
                and t["file"].endswith(".flac")
                and isinstance(t["name"], str)
            )
            if (
                takes
                and item["language"] in LANGUAGES
                and isinstance(item["name"], str)
            ):
                singers.append(
                    Singer(item["name"], item["language"], takes, file.parent)
                )
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            continue
    singers.sort(key=lambda s: s.name.casefold())
    prefs = presets.preferences()
    for (name, a), (_, b) in zip(presets.voices(), presets.voices(1)):
        takes = []
        for path, label in ((a, tr("录音 A")), (b, tr("录音 B"))):
            pref = prefs.get(path.name, {})
            if not pref.get("hidden"):
                name = pref.get("singer", name)
                takes.append(Take(pref.get("name", label), path))
        if takes:
            singers.append(Singer(name, a.name[:2].lower(), tuple(takes), builtin=True))
    return singers


def new_singer(name, language):
    name = name.strip()
    if not name or language not in LANGUAGES:
        raise ValueError(tr("请填写歌手名称并选择录音语言。"))
    existing = {s.name.casefold() for s in catalog()}
    base, n = name, 1
    while name.casefold() in existing:
        n += 1
        name = f"{base} ({n})"
    return Singer(name, language, (), home() / "voices" / uuid4().hex)


def import_takes(singer, paths, bounds=None, annotation=None, *, title=None, replace_take=None):
    """Stage the entire batch before publishing a new index. Keep source files untouched."""
    if not singer.folder or not paths:
        raise ValueError(tr("请选择个人歌手和录音"))
    if replace_take is not None and (len(paths) != 1 or paths[0] != replace_take.path
                                     or bounds or not annotation or replace_take not in singer.takes):
        raise ValueError(tr("请选择个人歌手和录音"))
    singer.folder.mkdir(parents=True, exist_ok=True)
    created = []
    takes = list(singer.takes)
    try:
        for path in paths:
            path = Path(path)
            dest = singer.folder / (uuid4().hex + ".flac")
            created.append(dest)
            if replace_take is not None:
                # Revisions share immutable managed audio, but have distinct sidecars.
                try:
                    dest.hardlink_to(path)
                except OSError:
                    shutil.copyfile(path, dest)
                atomic_json(dest.with_suffix(".json"), annotation)
                takes[takes.index(replace_take)] = replace(replace_take, path=dest)
                continue
            with sf.SoundFile(path) as src:
                sr = src.samplerate
                if not 8000 <= sr <= 96000 or not 1 <= src.channels <= 2:
                    raise ValueError(tr("请选择 8–96 kHz 的单声道或立体声录音"))
                a, b = (
                    (0, len(src)) if bounds is None else [round(x * sr) for x in bounds]
                )
                b = min(b, len(src))
                if a < 0 or not sr * 0.1 <= b - a <= sr * 600:
                    raise ValueError(tr("单条素材须为 0.1 秒至 10 分钟"))
                src.seek(a)
                with sf.SoundFile(dest, "w", sr, 1, subtype="PCM_24") as out:
                    for block in src.blocks(
                        blocksize=65536, frames=b - a, dtype="float32", always_2d=True
                    ):
                        out.write(block.mean(axis=1))
            original = next((t.name for t in singer.takes if t.path == path), path.stem)
            label = title or original + (
                tr(" · 裁剪") if bounds else tr(" · 转录") if annotation else ""
            )
            name, i = label, 1
            while any(t.name == name for t in takes):
                i += 1
                name = f"{label} ({i})"
            takes.append(Take(name, dest))
            if annotation:
                atomic_json(dest.with_suffix(".json"), annotation)
        return singer.save(takes)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
        raise


def prompt_annotation(result, language, duration):
    """Convert aligned events to SoulX at millisecond resolution, independent of project tempo."""
    score = Score(bpm=125, language=language)  # 480 ticks/beat → 1000 ticks/sec
    ties = result.get("slurs", [])
    if len(result["notes"]) > 1500:
        raise ValueError(tr("转录返回的音符过多"))
    if result.get("recognized_words") == 0:
        raise ValueError(tr("未识别到歌词，请检查录音语言或选择清晰的干声"))
    for i, (a, b, pitch, lyric) in enumerate(result["notes"]):
        start = max(score.notes[-1].end if score.notes else 0, score.ticks(a))
        end = min(round(duration * 1000), score.ticks(b))
        if end <= start:
            continue
        slur = bool(score.notes and i < len(ties) and ties[i])
        score.notes.append(Note(start, end - start, pitch, lyric, slur=slur))
    parts = segments(score)
    if len(parts) != 1:
        raise ValueError(tr("请截取一段有歌词的短句再转录"))
    part = parts[0]
    start, end = part["time"]
    values = result.get("f0", [])[round(start / 20) : round(end / 20)]
    if values:
        if not all(math.isfinite(v) and 0 <= v < 5000 for v in values):
            raise ValueError(tr("转录返回的音高无效"))
        part["f0"] = " ".join(f"{v:.1f}" for v in values)
    return parts


@dataclass
class Word:
    start: float
    end: float
    text: str
    phone: str
    tokens: list = field(default_factory=list, compare=False)


def timeline(path):
    words, curve = [], []
    for part_id, part in enumerate(json.loads(Path(path).read_text(encoding="utf8"))):
        pos = part["time"][0] / 1000
        for i, value in enumerate(part.get("f0", "").split()):
            hz = float(value)
            if not 0 <= hz < 5000:
                raise ValueError(tr("音高无效"))
            curve.append((pos + i * 0.02, hz))
        for token, (text, phone, dur, kind) in enumerate(zip(
            *(part[k].split() for k in ("text", "phoneme", "duration", "note_type")),
            strict=True,
        )):
            end = pos + float(dur)
            if not pos < end or not math.isfinite(end):
                raise ValueError(tr("时值无效"))
            if kind == "3" and words and abs(words[-1].end - pos) < 0.001:
                words[-1].end = end
                words[-1].tokens.append((part_id, token))
            elif kind != "1" and text not in ("<SP>", "<AP>"):
                words.append(Word(pos, end, text, phone, [(part_id, token)]))
            pos = end
    return words, curve


def word_phone(text, phone, language):
    if not text or any(c.isspace() for c in text) or text in ("-", "<AP>", "<SP>"):
        raise ValueError(tr("每格请填写一个字或单词。"))
    return phone_for(Note(0, 1, 60, text, phone), language)


def edit_annotation(singer, take, words, changes):
    """Publish a new take version, keeping all timing, F0 and slur assignments."""
    source = take.annotation or take.path.with_suffix(".json")
    parts = json.loads(source.read_text(encoding="utf8"))
    tokens = [(p["text"].split(), p["phoneme"].split()) for p in parts]
    for index, (text, phone) in changes.items():
        reading = word_phone(text, phone, singer.language)
        for part, token in words[index].tokens:
            tokens[part][0][token] = text
            tokens[part][1][token] = reading
    for part, (texts, phones) in zip(parts, tokens):
        part["text"], part["phoneme"] = " ".join(texts), " ".join(phones)
    if not singer.folder:
        singer = new_singer(singer.name + tr(" · 副本"), singer.language)
    slot = singer.takes.index(take) if singer.takes else 0
    updated = import_takes(singer, [take.path], annotation=parts, title=take.name,
                           replace_take=take if singer.takes else None)
    return updated.takes[slot].path
