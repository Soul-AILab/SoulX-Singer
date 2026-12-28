import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import mido
import soundfile as sf
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio.design_window import DesignWindow
from studio.presets import voices
from studio.score import (
    Score,
    Note,
    archive_midis,
    export_midi,
    import_midi,
    phone_for,
    vocabulary,
)


class SelectedStudioTests(unittest.TestCase):
    def test_pen_and_reading_in_selected_design(self):
        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SOULX_STUDIO_HOME=tmp),
        ):
            w = DesignWindow("C")
            w.load_score(Score(notes=[Note(0, 480, 60, "行")]))
            w.show()
            app.processEvents()
            w.roll.center_pitch()
            roll = w.roll
            w.draw.click()
            self.assertIn("单击空拍", w.draw.text())
            point = QPoint(round(roll.x(720)), round(roll.y(60) + roll.row / 2))
            QTest.mouseClick(roll.viewport(), Qt.LeftButton, pos=point)
            self.assertEqual(len(w.score.notes), 2)
            occupied = QPoint(round(roll.x(240)), round(roll.y(62) + roll.row / 2))
            QTest.mouseClick(roll.viewport(), Qt.LeftButton, pos=occupied)
            self.assertIn("已有主唱音符", w.statusBar().currentMessage())
            QTest.mouseClick(
                roll.viewport(),
                Qt.LeftButton,
                pos=roll.rect(w.score.notes[0]).center().toPoint(),
            )
            self.assertIn("自动", w.phone.placeholderText())
            for value in ("hang2", "zh_xing2", "yue_ngo5", "en_L-AH1-V"):
                w.phone.setText(value)
                QTest.keyClick(w.phone, Qt.Key_Return)
                self.assertEqual(
                    w.score.notes[0].phone, "zh_hang2" if value == "hang2" else value
                )
            w.phone.setText("en_L-NOPE")
            w.apply_btn.click()
            self.assertIn("无法识别发音", w.statusBar().currentMessage())
            self.assertEqual(w.score.notes[0].phone, "en_L-AH1-V")
            w.phone.clear()
            w.apply_btn.click()
            self.assertEqual(w.score.notes[0].phone, "")
            w.saved = w.score.data()
            w.close()

    def test_displaced_lyrics_and_rests_inside_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            midi = mido.MidiFile(ticks_per_beat=480, charset="utf-8")
            words, notes = midi.add_track(), midi.add_track()
            for i, (word, pitch) in enumerate(
                [("侣", 65), ("-", 67), ("<SP>", 0), ("-", 69), ("<SP>", 0)]
            ):
                words.append(
                    mido.MetaMessage("lyrics", text=word, time=480 if i else 2)
                )
                notes.append(mido.Message("note_on", note=pitch))
                notes.append(mido.Message("note_off", note=pitch, time=480))
            midi.save(root / "source.mid")
            with zipfile.ZipFile(root / "曲.zip", "w") as z:
                z.write(root / "source.mid", "样例/曲.mid")
                z.writestr("__MACOSX/._曲.mid", b"")
            with zipfile.ZipFile(root / "曲.zip") as z:
                self.assertEqual(list(archive_midis(z)), ["样例/曲.mid"])
            s = next(
                iter(import_midi(root / "曲.zip", "样例/曲.mid").values())
            ).validate()
            self.assertEqual([n.tick for n in s.notes], [0, 480, 1440])
            self.assertEqual([n.slur for n in s.notes], [False, True, True])
            self.assertEqual({n.lyric for n in s.notes}, {"侣"})
            self.assertEqual(s.tail_ticks, 480)
            self.assertEqual(phone_for(s.notes[0]), "zh_lu:3")
            export_midi(s, root / "roundtrip.mid")
            restored = next(iter(import_midi(root / "roundtrip.mid").values()))
            self.assertEqual((s.notes, s.end), (restored.notes, restored.end))

    def test_all_preset_annotations_and_portable_paths(self):
        self.assertEqual(len(list(voices())), 50)
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "voice.sxstudio"
            for _, wav in [*voices(), *voices(1)]:
                annotation = wav.with_suffix(".json")
                row = json.loads(annotation.read_text(encoding="utf-8"))[0]
                self.assertAlmostEqual(
                    sum(map(float, row["duration"].split())),
                    sf.info(wav).duration,
                    delta=0.035,
                )
                columns = [
                    row[k].split()
                    for k in ("text", "phoneme", "duration", "note_type", "note_pitch")
                ]
                self.assertEqual(len(set(map(len, columns))), 1)
                for ph in columns[1]:
                    tokens = (
                        ["en_" + p for p in ph[3:].split("-")]
                        if ph.startswith("en_")
                        else [ph]
                    )
                    self.assertTrue(set(tokens) <= vocabulary())
                s = Score(reference=str(wav), annotation=str(annotation))
                s.save(project)
                self.assertTrue(
                    json.loads(project.read_text())["reference"].startswith("preset://")
                )
                self.assertEqual(Score.open(project), s)

    def test_reference_audition_does_not_move_playhead(self):
        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SOULX_STUDIO_HOME=tmp),
        ):
            w = DesignWindow("C")
            w.seek(720)
            w.preview_btn.click()
            self.assertTrue(w.player.reference_playing())
            self.assertEqual(w.roll.cursor_tick, 720)
            self.assertFalse(w.playing)
            w.presets.activated.emit(1)
            self.assertFalse(w.player.reference_playing())
            w.preview_btn.click()
            self.assertTrue(w.player.reference_playing())
            w.preview_btn.click()
            self.assertFalse(w.player.reference_playing())
            import numpy as np

            wav = Path(tmp) / "短试听.wav"
            sf.write(wav, np.full(2400, 0.03), 24000)
            w.change(reference=str(wav))
            w.preview_btn.click()
            QTest.qWait(350)
            self.assertFalse(w.reference_timer.isActive())
            self.assertEqual(w.preview_btn.text(), "试听")
            self.assertEqual(w.roll.cursor_tick, 720)
            w.saved = w.score.data()
            w.close()
            app.processEvents()

    def test_c_overview_moves_editor_and_presets_undo(self):
        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SOULX_STUDIO_HOME=tmp),
        ):
            w = DesignWindow("C")
            w.load_score(Score(notes=[Note(0, 480, 60), Note(480 * 128, 480, 64)]))
            w.show()
            QTest.qWait(40)
            self.assertGreater(w.overview.width(), w.width() * 0.65)
            QTest.mouseClick(
                w.overview, Qt.LeftButton, pos=QPoint(w.overview.width() * 3 // 4, 20)
            )
            self.assertEqual(w.roll.cursor_tick, 0)
            bar = w.roll.horizontalScrollBar()
            anchor = QPoint(w.overview.width() * 3 // 4, 20)
            before = bar.value()
            w.roll.selection = {1}
            QTest.mousePress(w.overview, Qt.LeftButton, pos=anchor)
            self.assertEqual(bar.value(), before)
            QTest.mouseMove(w.overview, anchor - QPoint(95, 0))
            QTest.mouseRelease(w.overview, Qt.LeftButton, pos=anchor - QPoint(95, 0))
            self.assertLess(bar.value(), before)
            self.assertEqual(w.roll.selection, {1})
            self.assertEqual(w.roll.cursor_tick, 0)
            self.assertFalse(w.follow_playhead)
            w.seek(960)
            self.assertTrue(w.follow_playhead)
            self.assertEqual(w.roll.cursor_tick, 960)
            w.presets.activated.emit(1)
            self.assertEqual(w.score.reference, str(next(voices())[1]))
            w.undo(False)
            self.assertEqual(w.presets.currentIndex(), 0)
            w.saved = w.score.data()
            w.close()
            app.processEvents()
