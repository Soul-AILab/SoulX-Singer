"""The editor stores musical time in quarter-note ticks; the model consumes seconds."""

from bisect import bisect_left
from functools import lru_cache
import io
import gzip
import zipfile
import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .files import new_file
from . import presets
from .pitch import normalize_curve, phrase_f0_string, resolve_slurs, CONTINUATIONS
from .i18n import tr

PPQ = 480
LANGUAGES = {"zh": tr("普通话"), "yue": tr("粤语"), "en": tr("英语")}
MODEL_LANGUAGES = {"zh": "Mandarin", "yue": "Cantonese", "en": "English"}


def media_path(directory, value):
    """Read legacy Windows relative paths without rewriting real POSIX filenames."""
    path = directory / value
    if os.name != "nt" and "\\" in value and not path.is_file():
        portable = value.replace("\\", "/")
        if not portable.startswith("/") and not Path(value).is_absolute():
            path = directory / portable
    return str(path.resolve())


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with new_file(path.parent, text=True) as f:
        tmp = f.name
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass(frozen=True)
class Note:
    tick: int
    length: int
    pitch: int
    lyric: str = "啦"
    phone: str = ""
    slur: bool = False

    @property
    def end(self):
        return self.tick + self.length


@dataclass
class Score:
    title: str = tr("新建工程")
    bpm: float = 108
    meter: int = 4
    notes: list = field(default_factory=list)
    reference: str = ""
    annotation: str = ""
    backing: str = ""
    tail_ticks: int = 0
    language: str = "zh"
    pitch_curve: list = field(default_factory=list)

    pitch_mode: str = ""
    source_f0: list = field(default_factory=list)
    source_bpm: float = 0

    @property
    def control(self):
        return self.pitch_mode or ("melody" if self.pitch_curve else "score")

    def midi_only(self):
        return replace(self, pitch_mode="score", pitch_curve=[], source_f0=[], source_bpm=0)

    def original_f0(self):
        if not self.source_f0 or self.bpm == self.source_bpm:
            return self.source_f0
        ratio = self.bpm / self.source_bpm
        size = math.ceil(len(self.source_f0) / ratio)
        return [self.source_f0[min(round(i * ratio), len(self.source_f0) - 1)] for i in range(size)]

    def seconds(self, tick):
        return tick * 60 / (self.bpm * PPQ)

    def ticks(self, seconds):
        return round(seconds * self.bpm * PPQ / 60)

    def validate(self, *, clip_boundary=False):
        if self.pitch_mode not in ("", "score", "melody"):
            raise ValueError(tr("未知的音高合成模式"))
        if self.source_f0 and (not 20 <= self.source_bpm <= 400 or
                len(self.source_f0) > 60001 or any(not math.isfinite(v) or v < 0 for v in self.source_f0)):
            raise ValueError(tr("原唱 F0 数据无效"))
        if self.language not in LANGUAGES:
            raise ValueError(tr("无法识别演唱语言"))
        if not isinstance(self.title, str) or not all(
            isinstance(x, str) for x in (self.reference, self.annotation, self.backing)
        ):
            raise ValueError(tr("工程名称或素材路径无效"))
        if (
            not isinstance(self.bpm, (float, int))
            or not math.isfinite(self.bpm)
            or not 20 <= self.bpm <= 400
            or self.meter not in range(2, 13)
        ):
            raise ValueError(tr("支持 20–400 BPM 和每小节 2–12 个四分音符"))
        end = 0
        for n in sorted(self.notes, key=lambda n: n.tick):
            if (
                any(type(i) is not int for i in (n.tick, n.length, n.pitch))
                or n.tick < end
                or n.length < 1
                or not 1 <= n.pitch <= 127
            ):
                raise ValueError(tr("主唱轨需要单声部旋律，请移开重叠音符并检查音域"))
            if (
                not isinstance(n.lyric, str)
                or not n.lyric.strip()
                or len(n.lyric) > 100
                or not isinstance(n.phone, str)
                or type(n.slur) is not bool
            ):
                raise ValueError(tr("请为每个音符输入歌词"))
            end = n.end
        # A standalone score may represent part of a phrase. Only editable
        # clip boundaries require a new syllable at the first note.
        self.notes = resolve_slurs(self.notes, preserve_first=not clip_boundary)
        if type(self.tail_ticks) is not int or self.tail_ticks < 0:
            raise ValueError(tr("尾部休止时值无效"))
        if not isinstance(self.pitch_curve, list):
            raise ValueError(tr("音高曲线格式无效"))
        for item in self.pitch_curve:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not isinstance(item[0], int)
                or item[0] < 0
                or not isinstance(item[1], (int, float))
                or not math.isfinite(item[1])
                or not 1 <= item[1] <= 127
            ):
                raise ValueError(tr("音高曲线超出有效音域"))
        if self.seconds(end + self.tail_ticks) > 1200:
            raise ValueError(tr("单个工程最长 20 分钟"))
        return self

    @property
    def end(self):
        return max((n.end for n in self.notes), default=0) + self.tail_ticks

    def data(self):
        data = dict(version=1, **asdict(self))
        for key in ("pitch_mode", "source_f0", "source_bpm"):
            if not data[key]:
                del data[key]
        return data

    @classmethod
    def decode(cls, data):
        data = dict(data)
        if data.pop("version", None) != 1:
            raise ValueError(tr("无法识别工程版本"))
        data["notes"] = [Note(**n) for n in data["notes"]]
        if "pitch_curve" in data:
            data["pitch_curve"] = normalize_curve(data["pitch_curve"])
        migrate_pitch_mode(data)
        return cls(**data).validate()

    def save(self, path):
        data = self.validate().data()
        for key in ("reference", "annotation", "backing"):
            if data[key] and (preset := presets.portable(data[key])):
                data[key] = preset
            elif data[key]:
                try:
                    data[key] = Path(os.path.relpath(data[key], Path(path).resolve().parent)).as_posix()
                except ValueError:  # Separate Windows drives
                    pass
        atomic_json(path, data)

    @classmethod
    def open(cls, path):
        s = cls.decode(json.loads(Path(path).read_text(encoding="utf-8")))
        for key in ("reference", "annotation", "backing"):
            if getattr(s, key).startswith("preset://"):
                setattr(s, key, presets.resolve(getattr(s, key)))
            elif getattr(s, key):
                setattr(
                    s,
                    key,
                    media_path(Path(path).resolve().parent, getattr(s, key)),
                )
        return s


def migrate_pitch_mode(data):
    """Keep editable pitch layers when opening projects made with the retired mode."""
    if data.get("pitch_mode") == "joint":
        data["pitch_mode"] = "melody" if data.get("pitch_curve") or data.get("source_f0") else "score"


@lru_cache(maxsize=1)
def vocabulary():
    path = (
        Path(__file__).resolve().parents[1]
        / "engine/soulxsinger/utils/phoneme/phone_set.json"
    )
    return set(json.loads(path.read_text(encoding="utf-8")))


def explicit_phone(value, language="zh"):
    raw = value.strip()
    prefix, sep, syllable = raw.partition("_")
    if not sep:
        prefix, syllable = language, raw
    prefix = prefix.lower()
    if prefix == "en":
        syllable = syllable.upper()
        tokens = ["en_" + sound for sound in syllable.split("-")]
    else:
        syllable = syllable.lower()
        if prefix == "zh":
            syllable = syllable.replace("ü", "u:").replace("v", "u:")
        tokens = [prefix + "_" + syllable]
    if prefix not in ("zh", "en", "yue") or any(t not in vocabulary() for t in tokens):
        raise ValueError(
            tr("无法识别发音「{}」。普通话示例 hang2，粤语 yue_ngo5，英语 en_L-AH1-V。").format(raw)
        )
    return prefix + "_" + syllable


@lru_cache(maxsize=1)
def english_readings():
    path = (
        Path(__file__).resolve().parents[1]
        / "engine/soulxsinger/utils/phoneme/cmudict.dict.gz"
    )
    readings = {}
    with gzip.open(path, "rt", encoding="utf-8") as words:
        for line in words:
            word, *phones = line.partition("#")[0].split()
            if "(" not in word:
                readings[word] = "en_" + "-".join(phones)
    return readings


def phone_for(n, language="zh"):
    if n.phone:
        return explicit_phone(n.phone, language)
    if n.lyric.startswith(("zh_", "yue_", "en_")):
        return explicit_phone(n.lyric)
    # The model accepts a language prefix per note. Keep the track language
    # for Han characters and use the same word dictionary on every track.
    word = n.lyric.strip().replace("’", "'")
    if word.isascii() and any(c.isalpha() for c in word):
        reading = english_readings().get(word.lower().strip(",.!?;:"))
        if reading:
            return explicit_phone(reading)
        raise ValueError(
            tr("英语词典中没有「{}」，请填写英语歌词或音素，如 en_L-AH1-V。").format(n.lyric)
        )
    if language == "yue":
        import ToJyutping

        if len(n.lyric) == 1:
            for _, readings in ToJyutping.get_jyutping_candidates(n.lyric):
                for reading in readings or []:
                    if "yue_" + reading in vocabulary():
                        return "yue_" + reading
        raise ValueError(tr("请为「{}」填写粤拼，如 ngo5。").format(n.lyric))
    # Chinese characters on English tracks default to Mandarin.
    # Pypinyin's syllabic n/ng readings are absent from the singer vocabulary.
    if n.lyric == "嗯":
        return explicit_phone("en4", "zh")
    from pypinyin import pinyin, Style

    if len(n.lyric) == 1:
        readings = pinyin(
            n.lyric, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True
        )[0]
        candidates = ["zh_" + r.replace("ü", "u:").replace("v", "u:") for r in readings]
        for ph in candidates:
            if ph in vocabulary():
                return ph
    raise ValueError(tr("「{}」无可用普通话读音，请每个音符填一个字或指定发音，如 hang2").format(n.lyric))


def render_phrases(s):
    # At the score's fixed tempo this many ticks correspond to one minute.
    limit = int(s.bpm * PPQ)
    notes = []
    for n in sorted(s.notes, key=lambda note: note.tick):
        while n.length > limit:
            notes.append(replace(n, length=limit))
            n = replace(n, tick=n.tick + limit, length=n.length - limit, slur=True)
        notes.append(n)

    start = 0
    while start < len(notes):
        end = start + 1
        breath = None
        word = None
        while end < len(notes) and notes[end].end - notes[start].tick <= limit:
            if not notes[end].slur:
                word = end
                if s.seconds(notes[end].tick - notes[end - 1].end) >= 0.5:
                    breath = end
            end += 1
        if end < len(notes):
            next_gap = s.seconds(notes[end].tick - notes[end - 1].end)
            if next_gap < 0.5:
                if breath is not None:
                    end = breath
                elif notes[end].slur and word is not None:
                    end = word
        yield notes[start:end]
        start = end


def segments(s, ai_f0=None):
    s.validate()
    if ai_f0 is None:
        ai_f0 = s.original_f0()
    result = []
    for phrase in render_phrases(s):
        start = phrase[0].tick
        end = start
        rows = []
        for n in phrase:
            if n.tick > end:
                rows.append(("<SP>", "<SP>", s.seconds(n.tick - end), 0, 1))
            rows.append(
                (
                    n.lyric,
                    phone_for(n, s.language),
                    s.seconds(n.length),
                    n.pitch,
                    3 if n.slur else 2,
                )
            )
            end = n.end
        text, phones, durations, pitches, kinds = zip(*rows)
        entry = dict(
            language=MODEL_LANGUAGES[s.language],
            time=[round(s.seconds(start) * 1000), round(s.seconds(end) * 1000)],
            text=" ".join(text),
            phoneme=" ".join(phones),
            duration=" ".join(f"{d:.7f}" for d in durations),
            note_pitch=" ".join(map(str, pitches)),
            note_type=" ".join(map(str, kinds)),
        )
        f0_str = phrase_f0_string(s, phrase, ai_f0=ai_f0)
        if f0_str:
            entry["f0"] = f0_str
        result.append(entry)
    return result


def from_metadata(items, bpm=108):
    s = Score(bpm=bpm)
    declared = {part.get("language") for part in items}
    if len(declared) == 1:
        s.language = next(
            (k for k, v in MODEL_LANGUAGES.items() if v in declared), "zh"
        )
    for part in items:
        sec = part["time"][0] / 1000
        if part.get("f0"):
            first = round(sec * 50)
            values = [float(v) for v in part["f0"].split()]
            end = min(first + len(values), round(part["time"][1] / 20))
            if first < 0 or end < first or end > 60001:
                raise ValueError(tr("标注的 F0 时间范围无效"))
            s.source_f0.extend([0.0] * max(0, end - len(s.source_f0)))
            s.source_f0[first:end] = values[:end - first]
            s.source_bpm = bpm
        cols = [
            part[k].split() for k in ("duration", "note_pitch", "phoneme", "note_type")
        ]
        words = part.get("text", part["phoneme"]).split()
        if len(set(map(len, [*cols, words]))) != 1:
            raise ValueError(tr("标注中的歌词、音素与时长数量不一致"))
        for dur, pitch, ph, kind, word in zip(*cols, words):
            start = s.ticks(sec)
            sec += float(dur)
            length = s.ticks(sec) - start
            if length > 0 and int(pitch) > 0 and ph not in ("<SP>", "<AP>"):
                s.notes.append(
                    Note(start, length, int(pitch), word, ph, int(kind) == 3)
                )
    return s.validate()


def demo():
    notes = []
    tick = 0
    for pitch, beats, word in zip(
        [60, 64, 67, 69, 67, 64, 62, 65, 69, 72, 71, 67, 64, 62, 60],
        [1, 1, 1, 1, 1.5, 0.5, 2, 1, 1, 1.5, 0.5, 2, 1, 1, 3],
        "风从山谷来轻轻落在你的手心里啊",
    ):
        notes.append(Note(tick, round(beats * PPQ * 0.94), pitch, word))
        tick += round(beats * PPQ)
    return Score(title="山谷来风", notes=notes)


def archive_midis(archive):
    choices = {}
    for member in archive.infolist():
        name = member.filename
        if (
            "__MACOSX" in Path(name).parts
            or Path(name).name.startswith("._")
            or Path(name).suffix.lower() not in (".mid", ".midi")
        ):
            continue
        if not member.flag_bits & 0x800:
            try:
                name = name.encode("cp437").decode("utf-8")
            except UnicodeError:
                pass
        choices[name] = member
    if not choices:
        raise ValueError(tr("压缩包里没有 MIDI"))
    return choices


def import_midi(path, member=None):
    import mido
    from collections import defaultdict, deque

    if member is not None:
        with zipfile.ZipFile(path) as archive:
            info = archive_midis(archive)[member]
            if info.file_size > 16 * 1024 * 1024:
                raise ValueError(tr("压缩包中的 MIDI 超过 16 MiB"))
            raw = archive.read(info)
    else:
        raw = Path(path).read_bytes()
    for encoding in ("utf-8", "gb18030", "latin1"):
        try:
            mid = mido.MidiFile(file=io.BytesIO(raw), charset=encoding, clip=False)
            break
        except UnicodeDecodeError:
            continue
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError(tr("仅支持使用 PPQ 的标准 MIDI 0 / 1"))
    events = []
    for track_id, track in enumerate(mid.tracks):
        tick = 0
        for message in track:
            tick += message.time
            events.append((tick, track_id, message))
    active = defaultdict(deque)
    lyrics = defaultdict(lambda: defaultdict(deque))
    groups = defaultdict(list)
    track_end = {}
    tempo = 500000
    bpm = 120
    meter = 4
    sec = 0
    last = 0
    for tick, track, m in sorted(events, key=lambda row: row[0]):
        sec += mido.tick2second(tick - last, mid.ticks_per_beat, tempo)
        last = tick
        track_end[track] = sec
        if m.type == "set_tempo":
            tempo = m.tempo
            if tick == 0:
                bpm = mido.tempo2bpm(tempo)
        elif m.type == "time_signature" and tick == 0:
            if m.denominator == 4 and 2 <= m.numerator <= 12:
                meter = m.numerator
        elif m.type == "lyrics":
            lyrics[track][tick].append(m.text.strip())
        elif m.type in ("note_on", "note_off") and m.channel != 9:
            key = (track, m.channel, m.note)
            if m.type == "note_on" and m.velocity:
                active[key].append((sec, tick))
            elif active[key]:
                begin, origin = active[key].popleft()
                groups[track, m.channel].append((begin, sec, m.note, origin))
    if any(active.values()):
        raise ValueError(tr("MIDI 有未结束的音符"))
    result = {}
    for (track, channel), notes in groups.items():
        s = Score(Path(member or path).stem, bpm, meter)
        words = lyrics.get(track, {})
        if not words and len(lyrics) == 1 and len(groups) == 1:
            words = next(iter(lyrics.values()))
        onsets = sorted(words)
        tolerance = mid.ticks_per_beat // 100
        voices = []
        for begin, end, pitch, origin in sorted(notes):
            pos = bisect_left(onsets, origin)
            nearby = sorted(
                onsets[max(0, pos - 1) : pos + 1], key=lambda t: abs(t - origin)
            )
            matched = next(
                (t for t in nearby if words[t] and abs(t - origin) <= tolerance),
                None,
            )
            word = (words[matched].popleft() if matched is not None else "") or "啦"
            if word in ("<SP>", "<AP>") or pitch == 0:
                continue
            start = s.ticks(begin)
            voice = next((line for line in voices if line[-1].end <= start), None)
            if voice is None:
                voice = []
                voices.append(voice)
            slur = word in CONTINUATIONS and bool(voice)
            if word in CONTINUATIONS:
                word = voice[-1].lyric if voice else "啦"
            voice.append(Note(start, max(1, s.ticks(end) - start), pitch, word, slur=slur))
        label = (
            tr("轨道 {} · {} · Ch {}").format(track + 1, mid.tracks[track].name or tr("旋律"), channel + 1)
        )
        for index, voice in enumerate(voices, 1):
            suffix = tr(" · 声部 {}").format(index) if len(voices) > 1 else ""
            tail = max(0, s.ticks(track_end[track]) - voice[-1].end)
            result[label + suffix] = replace(s, notes=voice, tail_ticks=tail)
    if not result:
        raise ValueError(tr("MIDI 未包含旋律轨"))
    return result


def export_midi(s, path, *, with_lyrics=True):
    import mido

    s.validate()
    out = mido.MidiFile(ticks_per_beat=PPQ, charset="utf-8")
    tr = out.add_track()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(s.bpm)))
    tr.append(mido.MetaMessage("time_signature", numerator=s.meter))
    last = 0
    for n in sorted(s.notes, key=lambda n: n.tick):
        delay = n.tick - last
        if with_lyrics:
            tr.append(mido.MetaMessage("lyrics", text="-" if n.slur else n.lyric, time=delay))
            delay = 0
        tr.append(mido.Message("note_on", note=n.pitch, velocity=88, time=delay))
        tr.append(mido.Message("note_off", note=n.pitch, time=n.length))
        last = n.end
    tr.append(mido.MetaMessage("end_of_track", time=s.tail_ticks))
    out.save(path)
