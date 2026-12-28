"""Local media imports shared by Finder/Explorer drops and the MIDI dialog."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import zipfile

from . import theme
from PySide6.QtCore import Qt, QPoint
from PySide6.QtWidgets import QFileDialog, QFrame, QInputDialog

from .pitch import normalize_curve
from .project import Clip, Track
from .score import PPQ, archive_midis, import_midi
from .i18n import tr

MIDI = {".mid", ".midi", ".zip"}
MEDIA = MIDI | {".wav", ".flac", ".aif", ".aiff", ".mp3", ".ogg"}


def score_track(name, s, bpm, start):
    """Keep the file's real-time durations when adopting the project tempo."""
    s.validate()
    ratio = bpm / s.bpm
    notes = [
        replace(
            n,
            tick=round(n.tick * ratio),
            length=max(1, round(n.end * ratio) - round(n.tick * ratio)),
        )
        for n in s.notes
    ]
    c = Clip(
        s.title,
        start,
        notes,
        round(s.tail_ticks * ratio),
        pitch_curve=normalize_curve(
            [(round(step * ratio), midi) for step, midi in s.pitch_curve]
        ),
        source_f0=s.original_f0(),
        source_bpm=bpm if s.source_f0 else 0,
        pitch_mode=s.control,
    )
    return Track("midi", name, [c], s.reference, s.annotation, s.language)


def drop_paths(event):
    if not event.possibleActions() & Qt.CopyAction:
        return []
    paths = []
    urls = event.mimeData().urls()
    for url in urls:
        if not url.isLocalFile():
            return []
        path = Path(url.toLocalFile())
        if not path.is_absolute():
            return []
        if path.suffix.lower() == ".sxstudio":
            # A document replaces the whole project. Never silently import
            # other dropped files into the wrong project.
            return [path] if len(urls) == 1 else []
        if path.suffix.lower() not in MEDIA:
            return []
        paths.append(path)
    return paths


class FileImport:
    def init_import(self):
        self.setAcceptDrops(True)
        self.media_marker = QFrame(self)
        self.media_marker.setAttribute(Qt.WA_TransparentForMouseEvents)
        theme.style(self.media_marker, "background:$cursor;")
        self.media_marker.hide()
        self.drop_hint = ""

    def midi_in(self):
        path = QFileDialog.getOpenFileName(
            self, tr("导入 MIDI 为歌声轨"), "", "MIDI / ZIP (*.mid *.midi *.zip)"
        )[0]
        if path:
            self.import_paths([Path(path)], None, self.song_tick)

    def midi_entries(self, path):
        member = None
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                choices = list(archive_midis(z))
            member = choices[0]
            if len(choices) > 1:
                member, ok = QInputDialog.getItem(
                    self, tr("导入 MIDI"), tr("曲目"), choices, 0, False
                )
                if not ok:
                    return []
        scores = import_midi(path, member)
        if len(scores) == 1:
            score = next(iter(scores.values()))
            return [(score.title, score)]
        return scores.items()

    def insert_scores(self, entries):
        self.insert_media(
            [
                score_track(name, s, self.project.bpm, self.song_tick)
                for name, s in entries
            ],
            None,
        )

    def import_paths(self, paths, tid, start):
        if self.take:
            self.status(tr("请先结束录音，再导入文件"))
            return False
        tracks = []
        try:
            for path in paths:
                if not path.is_file():
                    raise ValueError(tr("文件不存在或尚未下载到本机"))
                if path.suffix.lower() in MIDI:
                    entries = self.midi_entries(path)
                    if not entries:
                        return False
                    tracks.extend(
                        score_track(name, s, self.project.bpm, start)
                        for name, s in entries
                    )
                else:
                    clip = Clip.wave(path.stem, str(path), start)
                    tracks.append(Track("audio", clip.name, [clip]))
            return self.insert_media(tracks, tid)
        except Exception as exc:
            self.warn(tr("无法导入「{}」：{}").format(path.name, exc or '文件格式无效'))
            return False

    def insert_media(self, tracks, tid):
        if not tracks:
            return False
        self.roll.commit_inline_lyric()
        p = deepcopy(self.project)
        dest = p.find(tid)[0] if tid else None
        chosen = None
        for track in tracks:
            clip = track.clips[0]
            end = clip.start + p.span(clip)
            if (
                dest
                and (dest.kind == "midi") == (track.kind == "midi")
                and not any(
                    p.span(old)
                    and old.start < end
                    and clip.start < old.start + p.span(old)
                    for old in dest.clips
                )
            ):
                # A blank project starts with a zero-length MIDI placeholder.
                # Avoid leaving a clickable sliver under the imported notes.
                if dest.kind == "midi" and len(dest.clips) == 1:
                    old = dest.clips[0]
                    if old == Clip(old.name, clip.start, id=old.id):
                        dest.clips.clear()
                dest.clips.append(clip)
                track, dest = dest, None
            else:
                p.tracks.append(track)
            chosen = chosen or (track.id, clip.id)
        if not self.commit(p, chosen):
            return False
        if tracks[0].kind == "midi":
            self.roll.horizontalScrollBar().setValue(0)
            self.roll.center_pitch()
        next(
            row["lane"] for row in self._track_rows if row["id"] == chosen[0]
        ).setFocus()
        self.status(tr("已导入 {} 个片段 · 可一次撤销").format(len(tracks)))
        return True

    def drop_target(self, event):
        pos = event.position().toPoint()
        area = self.track_area.viewport()
        ruler = self.lanes[0]
        inside = area.rect().contains(area.mapFrom(self, pos))
        tid = None
        if inside:
            for row in self._track_rows:
                lane = row["lane"]
                if 0 <= lane.mapFrom(self, pos).y() < lane.height():
                    tid = row["id"]
                    break
        point = ruler.mapFrom(self, pos)
        if 0 <= point.x() < ruler.width() and (inside or ruler.rect().contains(point)):
            tick = ruler.tick_of(point.x())
            if not event.modifiers() & Qt.AltModifier:
                tick = round(tick / 120) * 120
            return tid, tick
        return tid, self.song_tick

    def dragEnterEvent(self, event):
        self.dragMoveEvent(event)

    def dragMoveEvent(self, event):
        paths = drop_paths(event)
        if self.take or not paths:
            self.clear_drop()
            event.ignore()
            return
        event.setDropAction(Qt.CopyAction)
        event.accept()
        if paths[0].suffix.lower() == ".sxstudio":
            self.media_marker.hide()
            self.drop_hint = tr("打开工程") + " · " + paths[0].name
            self.status(self.drop_hint)
            return
        tid, start = self.drop_target(event)
        ruler = self.lanes[0]
        x = round(ruler.x_of(start))
        if 0 <= x < ruler.width():
            pt = ruler.mapTo(self, QPoint(x, 0))
            self.media_marker.setGeometry(
                pt.x(), pt.y(), 2, ruler.height() + self.track_area.height()
            )
            self.media_marker.show()
            self.media_marker.raise_()
        else:
            self.media_marker.hide()
        track = self.project.find(tid)[0] if tid else None
        compatible = track and (track.kind == "midi") == (
            paths[0].suffix.lower() in MIDI
        )
        dest = tr("「{}」空位或新轨").format(track.name) if compatible else tr("新轨")
        bar, tick = divmod(start, self.project.meter * PPQ)
        self.drop_hint = tr("导入 {} 个文件到{} · 第 {} 小节，第 {} 拍").format(len(paths), dest, bar + 1, f'{tick / PPQ + 1:g}')
        self.status(self.drop_hint)

    def clear_drop(self):
        self.media_marker.hide()
        if self.statusBar().currentMessage() == self.drop_hint:
            self.statusBar().clearMessage()
        self.drop_hint = ""

    def dragLeaveEvent(self, event):
        self.clear_drop()
        event.accept()

    def dropEvent(self, event):
        self.clear_drop()
        paths = drop_paths(event)
        if not paths:
            event.ignore()
            return
        if paths[0].suffix.lower() == ".sxstudio":
            accepted = self.open_project_file(paths[0], reuse=True)
        else:
            accepted = self.import_paths(paths, *self.drop_target(event))
        if accepted:
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()
