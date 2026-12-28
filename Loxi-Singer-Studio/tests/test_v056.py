"""Studio 0.5.6 transport, lyric continuation and printed audio."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from studio import audio
from studio.export import ExportDialog, ExportProgress, Options, missing, select, write_audio
from studio.note_finder import matches
from studio.pitch import apply_lyrics_to_notes, split_note_at, tokenize_lyrics
from studio.project import Project, Track, Clip, mixdown, render_key
from studio.score import Note, segments, export_midi, import_midi
from studio.workstation import Workstation


class Studio056(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, SOULX_STUDIO_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.wav = self.root / "sample.wav"
        sf.write(self.wav, np.full(4410, .25), 44100)
        notes = [Note(0, 480, 60, "行", "zh_hang2"), Note(480, 480, 65, "啊"),
                 Note(960, 480, 64, "来")]
        self.c = Clip("A", notes=notes)
        self.t = Track("midi", "A/B", [self.c], monitor="piano")
        self.v = Track("vocal", "A/B", [Clip.wave("B", self.wav, 480)], mute=True, gain=.5)
        self.a = Track("audio", "C", [Clip.wave("C", self.wav, 960)], solo=True)
        self.p = Project("Music", 120, 4, [self.t, self.v, self.a])
        self.target = (self.v.id, self.v.clips[0].id)
        self.renders = {render_key(self.p.score(self.t, self.c)): str(self.wav)}

    def window(self):
        w = Workstation()
        w.load_project(self.p, clean=True, confirm=False)
        w.show()
        self.app.processEvents()

        def close():
            w.saved = w.project.data()
            w.close()
            w.deleteLater()
            self.app.processEvents()

        self.addCleanup(close)
        return w

    def test_monitor_undo_and_cancel_in_full_screen(self):
        self.a.solo = False
        w = self.window()
        switch = w._track_rows[0]["mixer"].monitor
        self.assertEqual(switch.group.checkedId(), 1)
        self.assertFalse(w.missing())
        switch.group.button(0).click()
        self.assertEqual(len(w.missing()), 1)
        self.assertEqual(Project.decode(w.project.data()).tracks[0].monitor, "voice")
        w.undo(False)
        self.assertEqual(w.pair()[0].monitor, "piano")
        self.assertFalse(w.listen.isVisible() or w.mix.isVisible())
        w.toggle_editor()
        w.cancel_btn.setEnabled(True)
        self.assertTrue(w.cancel_btn.isVisible())
        self.assertFalse(w.render_btn.isVisible())
        w.cancel_btn.setEnabled(False)
        w.toggle_editor()
        self.assertTrue(w.render_btn.isVisible())

    def test_mix_routes_and_missing_files(self):
        self.a.solo = False
        self.p.tracks.append(Track("midi", "voice", [replace(self.c, id="other")]))
        with patch.object(audio, "soundtrack", return_value=np.zeros((4410, 2))) as piano:
            y = mixdown(self.p, self.renders, None, rate=44100)
            self.assertEqual(piano.call_count, 1)
            self.assertAlmostEqual(y[100, 0], .25)
            self.assertAlmostEqual(y[-50, 1], .25)
            self.assertAlmostEqual(mixdown(self.p, self.renders, rate=44100)[100, 0], .5)
            self.assertEqual(piano.call_count, 1)
            stale = dict.fromkeys(self.renders, str(self.root / "deleted.wav"))
            mixdown(self.p, stale, None)
            self.assertEqual(piano.call_count, 3)
            with self.assertRaises(ValueError):
                mixdown(self.p, stale)

    def test_inherited_lyric_and_phone(self):
        w = self.window()
        w.roll.selection = {1}
        w.inspector()
        w.lyric.setText("-")
        w.apply_note()
        self.assertFalse(w.phone.isEnabled())
        w.roll.open_inline_lyric(2)
        w.roll.inline_edit.setText("—")
        w.roll.commit_inline_lyric()
        part = segments(w.score)[0]
        self.assertEqual(part["text"], "行 行 行")
        self.assertEqual(part["phoneme"], "zh_hang2 zh_hang2 zh_hang2")
        self.assertEqual(part["note_type"], "2 3 3")
        self.assertEqual(len(matches(w.project, "行")), 1)
        w.roll.selection = {0}
        w.inspector()
        w.lyric.setText("水")
        w.apply_note()
        self.assertEqual(segments(w.score)[0]["text"], "水 水 水")
        w.roll.selection = {1}
        w.inspector()
        w.lyric.setText("风")
        w.apply_note()
        self.assertTrue(w.phone.isEnabled())
        self.assertEqual(segments(w.score)[0]["text"], "水 风 风")
        self.assertEqual(segments(w.score)[0]["note_type"], "2 2 3")
        w.change(notes=w.score.notes[2:])
        self.assertFalse(w.score.notes[0].slur)

    def test_split_and_midi_round_trip(self):
        notes, _ = split_note_at(self.c.notes, 0, 240)
        self.assertEqual(notes[1].phone, "zh_hang2")
        self.c.notes = apply_lyrics_to_notes(notes, tokenize_lyrics("云-—雨"))
        path = self.root / "song.mid"
        export_midi(self.p.score(self.t, self.c), path)
        s = next(iter(import_midi(path).values()))
        self.assertEqual([n.slur for n in s.notes], [False, True, True, False])
        self.assertEqual(segments(s)[0]["text"], "云 云 云 雨")

    def test_export_scope_and_dry_clip(self):
        original = self.p.data()
        self.assertEqual(select(self.p, self.target, Options("mix")).tracks, [self.a])
        track = select(self.p, self.target, Options("track"))
        self.assertEqual(track.tracks[0].clips[0].start, 480)
        y = mixdown(track, {}, rate=44100)
        self.assertEqual(len(y), 26460)
        self.assertAlmostEqual(y[-50, 0], .125)
        clip = select(self.p, self.target, Options("clip", dry=True))
        self.assertEqual(clip.tracks[0].clips[0].start, 0)
        self.assertEqual(clip.tracks[0].gain, 1)
        self.assertEqual(self.p.data(), original)
        self.v.clips[0].muted = True
        self.assertEqual(len(select(self.p, self.target, Options("vocals")).tracks), 1)
        self.assertFalse(select(self.p, self.target, Options("clip")).tracks[0].clips[0].muted)

    def test_stems_and_encoding_readback(self):
        for fmt, subtype, rate in [("WAV","PCM_24",44100), ("FLAC","PCM_16",24000),
                                   ("AIFF","FLOAT",48000)]:
            with self.subTest(fmt=fmt):
                opt = Options("stems", False, fmt, subtype, rate)
                p = select(self.p, self.target, opt)
                self.assertEqual(len(list(missing(p, {}))), 1)
                dest = self.root / fmt
                write_audio(p, self.renders, opt, dest, Event())
                files = sorted(dest.iterdir())
                self.assertEqual(len(files), 3)
                for i, f in enumerate(files):
                    info = sf.info(f)
                    self.assertEqual((info.format, info.subtype, info.samplerate), (fmt, subtype, rate))
                    data, _ = sf.read(f)
                    self.assertEqual(data.shape, (rate * 11 // 10, 2))
                    start = rate * i // 2
                    self.assertFalse(data[:start].any())
                    self.assertAlmostEqual(data[start+500, 1], .125 if i == 1 else .25, places=4)
                    self.assertFalse(data[start+rate//10:].any())

    def test_cancel_and_source_protection(self):
        stop = Event()
        dest = self.root / "existing.wav"
        dest.write_bytes(b"unchanged")
        opt = Options("mix")
        p = select(self.p, self.target, opt)
        with self.assertRaises(ValueError):
            write_audio(p, {}, opt, self.wav, stop)
        stop.set()
        write_audio(p, {}, opt, dest, stop)
        self.assertEqual(dest.read_bytes(), b"unchanged")
        write_audio(self.p, self.renders, Options("stems"), self.root / "stems", stop)
        self.assertFalse((self.root / "stems").exists())

    def test_export_renders_piano_track_before_writing(self):
        w = self.window()
        dlg = ExportDialog(w, "vocals")
        dlg.depth.setCurrentIndex(2)
        dlg.format.setCurrentText("FLAC")
        self.assertEqual(dlg.options().subtype, "PCM_24")
        self.assertTrue(dlg.next.isEnabled())
        dest = self.root / "voices"
        progress = ExportProgress(w, dlg.options(), dest)
        timer = QTimer(progress, singleShot=True)
        timer.timeout.connect(progress.reject)
        timer.start(5000)
        with patch.object(w, "submit_svs", side_effect=lambda t,c: w.renders.update(self.renders)) as svs:
            self.assertTrue(progress.run())
            svs.assert_called_once()
        timer.stop()
        self.assertEqual(len(list(dest.glob("*.flac"))), 2)
        self.assertEqual(w.pair()[0].monitor, "piano")
