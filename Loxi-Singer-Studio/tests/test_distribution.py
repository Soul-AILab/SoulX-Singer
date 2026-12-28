import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle
from app import STYLE
from studio import models
from studio.design_window import DesignWindow
from studio.library import Library


class DistributionTests(unittest.TestCase):
    def test_fallback_verifies_bytes_and_remembers_manual_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good, bad = root / "original", root / "mirror"
            good.write_bytes(b"right")
            bad.write_bytes(b"wrong")
            entry = dict(
                name="model.pt",
                size=5,
                sha256=hashlib.sha256(b"right").hexdigest(),
                url=good.as_uri(),
            )
            def urls(info, source):
                return [bad.as_uri(), info["url"]] if source == "hf-mirror" else [info["url"]]

            with patch.dict(models.CATALOG, fixture={"files": [entry]}), patch.object(models, "model_urls", urls):
                messages = []
                models.download("fixture", root / "cache", messages.append)
                self.assertEqual((root / "cache/model.pt").read_bytes(), b"right")
                self.assertTrue(any("切换 Hugging Face" in m for m in messages))
                with patch.object(
                    models, "open_download", wraps=models.open_download
                ) as get:
                    models.download("fixture", root / "cache")
                    get.assert_not_called()
                    models.download("fixture", root / "manual", source="huggingface")
                    self.assertEqual(get.call_args.args[0], good.as_uri())

    def test_upgrade_prefers_bundle_and_preserves_custom_runtime(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SOULX_STUDIO_HOME=tmp),
            patch.object(models, "ROOT", Path(tmp)),
        ):
            self.assertEqual(models.inference_python({}), str(models.managed_python()))
            exe = models.bundled_python()
            exe.parent.mkdir(parents=True)
            exe.touch()
            self.assertEqual(
                models.inference_python({"python": str(models.managed_python())}),
                str(exe),
            )
            self.assertEqual(
                models.inference_python({"python": "/custom/python"}), "/custom/python"
            )

    def test_popup_item_text_and_background(self):
        app = QApplication.instance() or QApplication([])
        orig, style = app.palette(), app.styleSheet()
        app.setStyle("Fusion")
        app.setStyleSheet(STYLE)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SOULX_STUDIO_HOME=tmp),
        ):
            window = DesignWindow("C")
            lib = Library(window.settings, lambda: None, window)
            try:
                app.setPalette(window.popup_palette(orig))
                window.show()
                lib.show()
                for combo in (
                    lib.source,
                    lib.backend,
                    window.snap,
                    window.listen,
                    window.presets,
                ):
                    if combo.window() != lib:
                        lib.hide()
                    combo.showPopup()
                    QTest.qWait(15)
                    view = combo.view()
                    self.assertFalse(
                        combo.style().styleHint(QStyle.SH_ComboBox_Popup, None, combo)
                    )
                    view.setCurrentIndex(combo.model().index(0, 0))
                    QTest.qWait(10)
                    self.assertTrue(view.isVisible())
                    rows = min(2, combo.count())
                    image = view.viewport().grab().toImage()
                    for i in range(rows):
                        rect = view.visualRect(combo.model().index(i, 0))
                        scale = image.devicePixelRatio()
                        rect = rect.toRectF().adjusted(2, 1, -2, -1)
                        pixels = [
                            image.pixelColor(x, y).getRgb()[:3]
                            for x in range(round(rect.left() * scale), min(image.width(), round(rect.right() * scale)))
                            for y in range(round(rect.top() * scale), min(image.height(), round(rect.bottom() * scale)))
                        ]

                        def visible(bg, fg):
                            # Antialiasing can blend every glyph pixel. Require
                            # the expected background and multiple high-coverage
                            # pixels close to the intended foreground.
                            base = QColor(window.c[bg]).getRgb()[:3]
                            ink = QColor(window.c[fg]).getRgb()[:3]
                            if pixels.count(base) < len(pixels) // 4:
                                return False
                            tolerance = max(abs(a - b) for a, b in zip(base, ink)) * .25
                            return sum(max(abs(a - b) for a, b in zip(rgb, ink)) <= tolerance
                                       for rgb in pixels) >= 3

                        self.assertTrue(visible("field", "ink") or visible("note", "noteink"),
                                        (combo.currentText(), i, scale))
                    combo.hidePopup()
            finally:
                lib.close()
                window.close()
                app.setStyleSheet(style)
                app.setPalette(orig)
