"""Arrangement state. Clip time is local, track starts are measured in project ticks."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import os
import shutil
import tempfile
from uuid import uuid4

import numpy as np
import soundfile as sf

from . import audio, presets
from .pitch import normalize_curve
from .score import media_path, Note, Score, atomic_json, LANGUAGES, migrate_pitch_mode
from .i18n import tr

MASTER = "@master"
KINDS = {"midi": tr("MIDI 歌声"), "vocal": tr("人声"), "audio": tr("音频")}


def identity():
    return uuid4().hex


@dataclass
class Clip:
    name: str
    start: int = 0
    notes: list = field(default_factory=list)
    tail_ticks: int = 0
    path: str = ""
    seconds: float = 0
    muted: bool = False
    render_path: str = ""
    signature: str = ""
    pitch_curve: list = field(default_factory=list)
    render_f0: list = field(default_factory=list)
    id: str = field(default_factory=identity)

    pitch_mode: str = "score"
    source_f0: list = field(default_factory=list)
    source_bpm: float = 0
    baseline_key: str = ""
    baseline_f0: list = field(default_factory=list)
    render_recipe: str = ""

    @classmethod
    def wave(cls, name, path, start=0):
        duration = sf.info(path).duration
        if not 0 < duration <= 1200:
            raise ValueError(tr("音频长度须在 20 分钟以内"))
        return cls(name, start, path=str(path), seconds=duration)


@dataclass
class Track:
    kind: str
    name: str
    clips: list = field(default_factory=list)
    reference: str = ""
    annotation: str = ""
    language: str = "zh"
    mute: bool = False
    solo: bool = False
    gain: float = 1
    id: str = field(default_factory=identity)
    effects: list = field(default_factory=list)
    pan: float = 0
    monitor: str = "voice"

    def fader(self):
        """Post-insert stereo balance. Preserve both channels at unity in the center."""
        if not self.pan:
            return self.gain
        return self.gain * np.array(
            [1 - max(self.pan, 0), 1 + min(self.pan, 0)], dtype=np.float32
        )


@dataclass
class Project:
    title: str
    bpm: float
    meter: int
    tracks: list
    loop_start: int = 0
    loop_end: int = 0
    master_effects: list = field(default_factory=list)

    def fx_target(self, tid):
        if tid == MASTER:
            return Track("audio", tr("主输出"), id=MASTER, effects=self.master_effects)
        return self.find(tid)[0]

    def has_master_fx(self):
        return any(row["enabled"] for row in self.master_effects)

    @classmethod
    def migrate(cls, s):
        s.validate()
        clip = Clip(
            s.title,
            notes=s.notes,
            tail_ticks=s.tail_ticks,
            pitch_curve=list(s.pitch_curve), pitch_mode=s.control,
            source_f0=s.source_f0, source_bpm=s.source_bpm,
        )
        tracks = [Track("midi", tr("主唱"), [clip], s.reference, s.annotation, s.language)]
        if s.backing:
            try:
                backing = Clip.wave(tr("伴奏"), s.backing)
            except (OSError, RuntimeError):
                backing = Clip(tr("伴奏"), path=s.backing)
            tracks.append(Track("audio", tr("伴奏"), [backing], gain=0.65))
        return cls(s.title, s.bpm, s.meter, tracks)

    def score(self, track, clip=None):
        score = Score(
            self.title,
            self.bpm,
            self.meter,
            clip.notes if clip else [],
            track.reference,
            track.annotation,
            tail_ticks=clip.tail_ticks if clip else 0,
            language=track.language,
            pitch_curve=list(clip.pitch_curve) if clip else [],
            pitch_mode=clip.pitch_mode if clip else "",
            source_f0=clip.source_f0 if clip else [], source_bpm=clip.source_bpm if clip else 0,
        )

        # Edited AI pitch belongs to this clip, never the shared MIDI render cache.
        if (clip and score.control == "melody" and not score.source_f0
                and clip.baseline_key.startswith("edited:")
                and clip.baseline_key == "edited:" + render_key(score.midi_only())):
            score.source_f0 = clip.baseline_f0
            score.source_bpm = self.bpm
        return score

    def span(self, clip):
        if clip.path:
            return round(clip.seconds * self.bpm * 8)
        return max((n.end for n in clip.notes), default=0) + clip.tail_ticks

    def find(self, track_id, clip_id=None):
        track = next(t for t in self.tracks if t.id == track_id)
        clip = next((c for c in track.clips if c.id == clip_id), None)
        if clip_id and clip is None:
            raise KeyError(tr("片段已删除"))
        return track, clip

    def audible(self):
        solo = any(t.solo for t in self.tracks)
        for track in self.tracks:
            if not track.mute and (not solo or track.solo):
                for clip in track.clips:
                    if not clip.muted:
                        yield track, clip

    def validate(self):
        Score(self.title, self.bpm, self.meter).validate()
        if (
            type(self.loop_start) is not int
            or type(self.loop_end) is not int
            or self.loop_start < 0
            or self.loop_end < 0
        ):
            raise ValueError(tr("循环区间无效"))
        if not self.tracks:
            raise ValueError(tr("工程至少需要一条轨道"))
        ids = set()
        # Validate the bus with the same schema and reserve its ID.
        for t in [self.fx_target(MASTER), *self.tracks]:
            if (
                t.kind not in KINDS
                or t.monitor not in ("voice", "piano")
                or t.language not in LANGUAGES
                or not 0 <= t.gain <= 2
                or type(t.pan) not in (int, float) or not -1 <= t.pan <= 1
            ):
                raise ValueError(tr("轨道类型、语言、音量或声像无效"))
            if not isinstance(t.effects, list) or len(t.effects) > 16:
                raise ValueError(tr("每轨最多插入 16 个效果器"))
            for effect in t.effects:
                if (
                    not isinstance(effect, dict)
                    or set(effect) - {"state"} != {"id", "name", "enabled", "params"}
                    or not isinstance(effect.get("state", ""), str)
                    or len(effect.get("state", "")) > 8 * 1024**2
                    or not isinstance(effect["id"], str)
                    or not isinstance(effect["name"], str)
                    or type(effect["enabled"]) is not bool
                    or not isinstance(effect["params"], dict)
                    or any(not isinstance(k, str) or type(v) not in (int, float) or not 0 <= v <= 1
                           for k, v in effect["params"].items())
                ):
                    raise ValueError(tr("轨道效果器参数无效"))
            for item in [t, *t.clips]:
                if (
                    not isinstance(item.id, str)
                    or not item.id
                    or item.id in ids
                    or not isinstance(item.name, str)
                ):
                    raise ValueError(tr("轨道或片段标识无效"))
                ids.add(item.id)
            for c in t.clips:
                if (
                    not isinstance(c.baseline_key, str)
                    or type(c.start) is not int
                    or c.start < 0
                    or not math.isfinite(c.seconds)
                    or c.seconds < 0
                ):
                    raise ValueError(tr("片段时间无效"))
                if (t.kind == "midi") == bool(c.path) or (c.path and c.notes):
                    raise ValueError(tr("片段与轨道类型不匹配"))
                c.notes = self.score(t, c).validate(clip_boundary=True).notes
                if (c.start + self.span(c)) * 60 / (self.bpm * 480) > 1200:
                    raise ValueError(tr("工程最长 20 分钟"))
        return self

    def data(self):
        return dict(version=2, **asdict(self))

    @classmethod
    def decode(cls, data):
        if data.get("version") == 1:
            return cls.migrate(Score.decode(data))
        if data.get("version") != 2:
            raise ValueError(tr("无法识别工程版本"))
        tracks = []
        for row in data["tracks"]:
            clips = []
            for c in row["clips"]:
                item = dict(c, notes=[Note(**n) for n in c["notes"]])
                if "pitch_curve" in item:
                    item["pitch_curve"] = normalize_curve(item["pitch_curve"])
                if not item.get("pitch_mode"):
                    item["pitch_mode"] = "melody" if item.get("pitch_curve") else "score"
                item.setdefault("render_f0", [])
                # The previous transcriber stored original F0 in the render slot until first SVS.
                if "source_f0" not in item and item["render_f0"] and not item.get("render_path"):
                    item["source_f0"] = item["render_f0"]
                    item["source_bpm"] = data["bpm"]
                migrate_pitch_mode(item)
                clips.append(Clip(**item))
            tracks.append(Track(**dict(row, clips=clips)))
        return cls(
            data["title"],
            data["bpm"],
            data["meter"],
            tracks,
            int(data.get("loop_start", 0)),
            int(data.get("loop_end", 0)),
            data.get("master_effects", []),
        ).validate()

    @classmethod
    def open(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("version") == 1:
            return cls.migrate(Score.open(path))
        # Follow Finder renames only for file-derived titles. Older versions kept
        # the starter title even after Save As.
        if data["title"] == data.get("saved_stem", "山谷来风"):
            data["title"] = path.stem
        for obj, key in media_fields(data):
            value = obj[key]
            obj[key] = (
                presets.resolve(value)
                if value.startswith("preset://")
                else media_path(path.parent, value)
            )
        return cls.decode(data)

    def save(self, path, renders=None, render_f0=None, recipes=None):
        path = Path(path).resolve()
        data = self.validate().data()
        data["saved_stem"] = path.stem
        if renders is not None:
            for track, row in zip(self.tracks, data["tracks"]):
                if track.kind == "midi":
                    for clip, item in zip(track.clips, row["clips"]):
                        score = self.score(track, clip)
                        key = render_key(score)
                        base = render_key(score.midi_only())
                        if clip.baseline_key != "edited:" + base:
                            cached = clip.baseline_f0 if clip.baseline_key == base else []
                            item["baseline_f0"] = [] if score.source_f0 else (render_f0 or {}).get(base, cached)
                            item["baseline_key"] = base if item["baseline_f0"] else ""
                        item["render_path"] = renders.get(key, "")
                        item["render_recipe"] = (recipes or {}).get(
                            key, clip.render_recipe if clip.signature == key else ""
                        ) if item["render_path"] else ""
                        saved_f0 = clip.render_f0 if clip.signature == key else []
                        item["render_f0"] = (render_f0 or {}).get(key, saved_f0)
                        item["signature"] = key if item["render_path"] or item["render_f0"] else ""
        folder = path.with_suffix(".media")
        copied = {}
        for obj, key in media_fields(data):
            src = Path(obj[key]).resolve()
            if preset := presets.portable(str(src)):
                obj[key] = preset
                continue
            if src not in copied:
                if src.parent == folder or not src.is_file():
                    dest = src
                else:
                    folder.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    with src.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1 << 20), b""):
                            digest.update(chunk)
                    stem = digest.hexdigest()
                    if key == "reference" and presets.is_personal(src):
                        # Keep the singer visible on computers without this local library.
                        title = presets.label(src)
                        slug = "".join(c if c.isalnum() or c in " ·_-" else "_" for c in title)
                        stem += "--" + slug[:36].strip()
                    dest = folder / (stem + src.suffix.lower())
                    if not dest.is_file():
                        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                            tmp = Path(f.name)
                        try:
                            shutil.copyfile(src, tmp)
                            os.replace(tmp, dest)
                        finally:
                            tmp.unlink(missing_ok=True)
                try:
                    copied[src] = Path(os.path.relpath(dest, path.parent)).as_posix()
                except ValueError:
                    copied[src] = str(dest)
            obj[key] = copied[src]
        atomic_json(path, data)


def media_fields(data):
    for t in data["tracks"]:
        for key in ("reference", "annotation"):
            if t[key]:
                yield t, key
        for c in t["clips"]:
            for key in ("path", "render_path"):
                if c.get(key):
                    yield c, key


@lru_cache(maxsize=128)
def asset_digest(path, size, mtime_ns, score_preset=False):
    if score_preset:
        rows = json.loads(Path(path).read_text(encoding="utf8"))
        for row in rows:
            row.pop("f0", None)
        # Keep the bundled v0.2.0 score annotation digest. Melody uses the full file.
        encoded = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        return hashlib.sha256(encoded.encode()).hexdigest()
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_key(score):
    if score.control == "score":
        score = score.midi_only()
    data = score.data()
    if score.control == "score":
        data.pop("pitch_mode")
    else:
        data["pitch_mode"] = score.control
        data["pitch_algorithm"] = "measured-v1"
    # A score without pitch edits keeps its v0.2.0 render signature.
    if not data["pitch_curve"]:
        del data["pitch_curve"]
    for key in ("title", "meter", "backing"):
        data.pop(key)
    for key in ("reference", "annotation"):
        if data[key] and Path(data[key]).is_file():
            stat = Path(data[key]).stat()
            score_preset = key == "annotation" and score.control == "score" and presets.portable(data[key])
            data[key] = asset_digest(data[key], stat.st_size, stat.st_mtime_ns, bool(score_preset))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def render_file(renders, score):
    path = renders.get(render_key(score))
    return path if path and Path(path).is_file() else ""


def mixdown(project, renders, vocal=True, include_audio=True, metronome=False, render_f0=None, rate=audio.RATE, *, limit=True, interactive=False, preview=None):
    from . import fx

    if not interactive:
        preview = None
    parts = []
    buses = {}
    end = 0
    for t, c in project.audible():
        if preview and preview.cancel.is_set():
            raise fx.Cancelled()
        s = project.score(t, c)
        if t.kind == "midi":
            if not c.notes:
                continue
            # None is transport mode. Offline exports always require the real take.
            use_voice = t.monitor == "voice" if vocal is None else vocal
            path = render_file(renders, s) if use_voice else ""
            if vocal is True and not path:
                raise ValueError(tr("「{} / {}」等待合成").format(t.name, c.name))
            frames = None
            if not path and s.control != "score" and not s.source_f0 and render_f0:
                frames = render_f0.get(render_key(s.midi_only()))
            samples = audio.read_audio(path, rate) if path else audio.resample(audio.soundtrack(s, ai_f0=frames), audio.RATE, rate)
        elif include_audio:
            samples = audio.read_audio(c.path, rate)
        else:
            continue
        start = round(s.seconds(c.start) * rate)
        if any(item["enabled"] for item in t.effects):
            buses.setdefault(t.id, []).append((start, samples))
        else:
            parts.append((start, samples, t.id))
        end = max(end, start + len(samples))

    def render_track(track):
        if preview and preview.cancel.is_set():
            raise fx.Cancelled()
        clips = buses[track.id]
        first = min(start for start, _ in clips)
        # Sum overlaps before the inserts and leave two seconds for delay/reverb.
        last = max(start + len(samples) for start, samples in clips) + 2 * rate
        def build_bus():
            bus = np.zeros((last - first, 2), dtype=np.float32)
            for start, samples in clips:
                bus[start-first:start-first+len(samples)] += samples
            return bus

        try:
            if preview:
                wet = preview.cache.process(track, clips, first, rate, build_bus, preview.cancel)
            else:
                wet = fx.process(track.effects, build_bus(), rate)
        except fx.Cancelled:
            raise
        except Exception as exc:
            raise ValueError(tr("「{}」轨道效果处理失败 · {}").format(track.name, exc)) from exc
        return first, wet, track.id

    tracks = [t for t in project.tracks if t.id in buses]
    rendered = preview.render(render_track, tracks) if preview else map(render_track, tracks)
    for first, wet, tid in rendered:
        parts.append((first, wet, tid))
        end = max(end, first + len(wet))
    if metronome and end == 0:
        bar_ticks = project.meter * 480
        end = round((8 * bar_ticks * 60 / (project.bpm * 480)) * rate)
    master = project.has_master_fx() and bool(parts)
    mix = audio.PlaybackMix(parts, end, {t.id: t.fader() for t in project.tracks}, limit and not master)
    if master:
        # Sum with full headroom. Apply limiting and the guide click only after mastering.
        end += 2 * rate
        try:
            wet = fx.process(project.master_effects, mix.block(0, end), rate)
        except Exception as exc:
            raise ValueError(tr("「{}」轨道效果处理失败 · {}").format(tr("主输出"), exc)) from exc
        mix = audio.PlaybackMix([(0, wet, MASTER)], end, {MASTER: 1.0}, limit)
    if metronome and end > 0:
        mix.add_clicks(audio.metronome_track(end, project.bpm, project.meter, rate))
    return mix if interactive else mix.block(0, end)
