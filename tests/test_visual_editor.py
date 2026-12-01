"""Drive the actual Visual Editor buttons with local files and real CPU speech."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from traceback import format_exc
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
)

from movie_review_studio import commentary, editorial, image_providers, narration, production, render
from movie_review_studio.app import Studio
from movie_review_studio.media import ffmpeg
import test_mandatory_audio_pipeline as fixtures


def button(dialog, text):
    return next(item for item in dialog.findChildren(QPushButton) if item.text() == text)


def write_word(path, text):
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                         'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
                         + text + '</w:t></w:r></w:p></w:body></w:document>')


class VisualEditorTests(TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        self.gui = QApplication.instance() or QApplication([])
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.studio = Studio(self.root)
        self.addCleanup(self.studio.close)
        self.errors = []
        error = patch.object(self.studio, "error", side_effect=self.errors.append)
        background = patch.object(self.studio, "background", side_effect=self.run_work)
        for mock in (error, background):
            mock.start()
            self.addCleanup(mock.stop)

    def run_work(self, _, work, apply, **kwargs):
        try:
            result = work(lambda _: None)
        except Exception as error:
            (kwargs.get("on_error") or self.studio.error)(str(error))
        else:
            apply(result)

    def visual(self, operate, *, accept=True, automatic=False):
        failures = []

        def drive():
            dialog = self.gui.activeModalWidget()
            try:
                self.assertIsInstance(dialog, QDialog)
                operate(dialog)
                if accept:
                    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
                else:
                    dialog.reject()
            except Exception:
                failures.append(format_exc())
                dialog.reject()

        QTimer.singleShot(25, drive)
        from movie_review_studio.visual_editor import open_visual_editor
        open_visual_editor(self.studio, research_now=automatic)
        self.assertFalse(failures, "\n".join(failures))
        self.assertFalse(self.errors, str(self.errors))

    def test_empty_project_research_and_untimed_import_callbacks(self):
        studio = self.studio
        studio.film_card.update(title="The Straight Story", year="1999")
        text = "Émilie visits the countryside.\n\nShe goes home."
        txt, docx = self.root / "notepad.txt", self.root / "word.docx"
        txt.write_text(text, encoding="utf-16")
        write_word(docx, "Émilie visits the countryside.")
        sent = []

        def discovery(cache, film, spoken, *args, **kwargs):
            sent.append(tuple(row["text"] for row in spoken))
            return [], {}

        def interact(dialog):
            preview = dialog.findChild(QPlainTextEdit)
            self.assertEqual(preview.toPlainText(), "")
            button(dialog, "Research online").click()
            import_file = button(dialog, "Import Commentary TXT / DOCX")
            with patch("movie_review_studio.visual_editor.QFileDialog.getOpenFileNames", return_value=([str(txt)], "")):
                import_file.click()
            self.assertEqual(preview.toPlainText(), text)
            self.assertTrue(preview.isReadOnly())
            button(dialog, "Research online").click()
            with patch("movie_review_studio.visual_editor.QFileDialog.getOpenFileNames", return_value=([str(docx)], "")):
                import_file.click()
            self.assertEqual(preview.toPlainText(), "Émilie visits the countryside.")
            with patch("movie_review_studio.visual_editor.QInputDialog.getMultiLineText", return_value=(text, True)):
                button(dialog, "Paste Commentary Text").click()
            self.assertEqual(preview.toPlainText(), text)

        normal_exec = QDialog.exec

        def dismiss_results(dialog):
            if dialog.windowTitle() == "Online image results":
                return QDialog.DialogCode.Rejected
            return normal_exec(dialog)

        with patch.object(image_providers, "discovery", side_effect=discovery), patch.object(QDialog, "exec", dismiss_results):
            self.visual(interact, automatic=True)
        self.assertEqual(sent, [(), (), (text,)])
        self.assertEqual(studio.visual["commentary_input"]["text"], [text])

    def test_three_documents_and_srt_vtt_callbacks(self):
        studio = self.studio
        length = 3 * narration.RATE
        studio.voice_recording = narration.Recording(self.root / "merged.wav", length * 3,
                                                       tuple((i * length, 0, length) for i in range(3)))
        parts = [self.root / f"part {i}.txt" for i in range(1, 4)]
        for index, path in enumerate(parts, 1):
            path.write_text(f"Part {index} commentary.", encoding="utf-8-sig")
        srt, vtt = self.root / "captions.srt", self.root / "captions.vtt"
        srt.write_text("1\n00:00:00,100 --> 00:00:01,200\nSRT narration.\n", encoding="utf-8")
        vtt.write_text("WEBVTT\n\n00:00:00.100 --> 00:00:01.200\nVTT narration.\n", encoding="utf-8")

        def interact(dialog):
            preview = dialog.findChild(QPlainTextEdit)
            import_file = button(dialog, "Import Commentary TXT / DOCX")
            original_exec = QDialog.exec

            def confirm_order(inner):
                if inner.windowTitle() == "Confirm commentary part order":
                    from PySide6.QtWidgets import QComboBox
                    for menu, index in zip(inner.findChildren(QComboBox), (1, 2, 0)):
                        menu.setCurrentIndex(index)
                    return QDialog.DialogCode.Accepted
                return original_exec(inner)

            with patch.object(QDialog, "exec", confirm_order), patch(
                "movie_review_studio.visual_editor.QFileDialog.getOpenFileNames",
                return_value=([str(p) for p in (parts[2], parts[0], parts[1])], ""),
            ):
                import_file.click()
            self.assertEqual(preview.toPlainText(), "\n\n".join(f"Part {i} commentary." for i in (1, 2, 3)))
            with patch.object(studio, "voice_sync_valid", return_value=True):
                for path, sentence in ((srt, "SRT narration."), (vtt, "VTT narration.")):
                    with patch("movie_review_studio.visual_editor.QFileDialog.getOpenFileNames", return_value=([str(path)], "")):
                        import_file.click()
                    button(dialog, "Generate Narration Timing").click()
                    self.assertIn(f"0.100 | 1.200 | {sentence}", preview.toPlainText())
                    self.assertFalse(preview.isReadOnly())

        self.visual(interact)
        self.assertEqual(studio.visual["image_narration"]["cues"][0]["text"], "VTT narration.")

    def test_missing_and_different_film_images_keep_documented_status(self):
        studio = self.studio
        studio.film_card.update(title="The Straight Story", year="1999", imdb_id="tt0166896")
        picture = self.root / "present.png"
        self.assertTrue(cv2.imwrite(str(picture), np.full((80, 80, 3), 128, dtype=np.uint8)))
        studio.visual = {"assets": [
            dict(path=str(self.root / "missing.png"), description="Missing", status="authorized",
                 note="Fixture approval", movie_identity="imdb:tt0166896"),
            dict(path=str(picture), description="Other film", status="documented exception",
                 note="Fixture documentation", movie_identity="imdb:tt0000000"),
        ]}

        def inspect(dialog):
            self.assertTrue(any(
                "2 approved records · 0 distinct eligible local images · 1 missing files · 1 film identity mismatches"
                in label.text() for label in dialog.findChildren(QLabel)))

        self.visual(inspect)
        self.assertEqual([entry["note"] for entry in studio.visual["assets"]],
                         ["Fixture approval", "Fixture documentation"])

    @skipUnless(os.getenv("MRS_REAL_SPEECH_MODEL"), "Offline faster-whisper model required")
    def test_existing_project_recovers_images_and_renders_gui_timing(self):
        root, studio = self.root, self.studio
        model = root / "speech-models" / "base.en"
        shutil.copytree(os.environ["MRS_REAL_SPEECH_MODEL"], model, ignore=shutil.ignore_patterns(".cache"))
        source, brand, music = (root / name for name in ("movie.mp4", "brand.mp4", "music.wav"))
        fixtures.MandatoryAudioPipelineTests.make_movie(root, source, shots=135)
        ffmpeg("-f", "lavfi", "-i", "color=blue:s=96x64:r=8:d=7", "-f", "lavfi", "-i", "sine=f=470:d=7",
               "-c:v", "libx264", "-c:a", "aac", str(brand))
        ffmpeg("-f", "lavfi", "-i", "sine=f=175:d=3", str(music))
        paragraphs = [" ".join([sentence] * 4) for sentence in (
            "Richard Farnsworth sits by the window.", "Richard Farnsworth watches the morning light.",
            "Richard Farnsworth remembers the open road.")]
        parts = []
        for index, text in enumerate(paragraphs):
            path = root / f"part-{index}.wav"
            if os.name == "nt":
                code = ("Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{text}'); $s.Dispose()")
                subprocess.run(["powershell", "-NoProfile", "-Command", code], check=True)
            else:
                ffmpeg("-f", "lavfi", "-i", f"flite=text='{text}':voice=slt", str(path))
            parts.append(path)
        txt, docx = root / "commentary.txt", root / "commentary.docx"
        original = " ".join(paragraphs)
        txt.write_text(original, encoding="utf-8-sig")
        write_word(docx, original)

        def open_path(path, action):
            with patch("movie_review_studio.app.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                action()

        with (patch("movie_review_studio.app.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes),
              patch("movie_review_studio.app.QMessageBox.information"),
              patch("movie_review_studio.local_ai.request", side_effect=AssertionError("Ollama unavailable")),
              patch.object(render, "dimensions", return_value=(320, 180))):
            open_path(source, studio.import_movie)
            studio.cinema_settings = {"opening": 20, "count": 3, "length": 15, "ending": 15, "extended": True}
            studio.voice_trim, studio.voice_pause = False, 450
            studio.branding = dict(path=str(brand), enabled=True, audio=True, duration=production.media_duration(brand))
            studio.film_card.update(enabled=True, title="The Straight Story", year="1999", cast="Richard Farnsworth")
            studio.load_voice_parts(0, parts)
            open_path(music, lambda: studio.import_audio("music"))
            studio.generate(imported=True)
            self.assertTrue(studio.voice_sync_valid(), self.errors)
            asset_url = "https://example.invalid/saved.png"
            from hashlib import sha256
            cached = root / f"research-asset-{sha256(asset_url.encode()).hexdigest()}.png"
            pixels = np.repeat(np.repeat(np.random.default_rng(91).integers(70, 210, (12, 18, 3), dtype=np.uint8),
                                         48, axis=0), 48, axis=1)
            self.assertTrue(cv2.imwrite(str(cached), pixels))
            approved = dict(path=str(root / "old cache" / cached.name), download=asset_url,
                            status="authorized", note="Generated fixture approval", description="Actor portrait",
                            category="actor", subject="Richard Farnsworth", signature=editorial.image_signature(cached))
            studio.visual = dict(enabled=True, assets=[approved], movie_rights="unknown")
            path = root / "project.mrs.json"
            studio.write_project(path)
            open_path(path, studio.open_project)
            self.assertEqual(studio.visual["assets"][0], dict(approved, path=str(cached)))

            def generate(dialog):
                self.assertTrue(any("1 approved records · 1 distinct eligible local images" in label.text()
                                    for label in dialog.findChildren(QLabel)))
                preview = dialog.findChild(QPlainTextEdit)
                for document in (txt, docx):
                    with patch("movie_review_studio.visual_editor.QFileDialog.getOpenFileNames",
                               return_value=([str(document)], "")):
                        button(dialog, "Import Commentary TXT / DOCX").click()
                    self.assertEqual(preview.toPlainText(), original)
                    button(dialog, "Generate Narration Timing").click()
                    self.assertIn(" | ", preview.toPlainText())
                    self.assertTrue(any("Timing ready." in label.text() for label in dialog.findChildren(QLabel)))

            self.visual(generate)
            cues = studio.image_cues()
            self.assertGreaterEqual(len(cues), 6)
            self.assertTrue(studio.image_slots)
            studio.write_project(path)
            open_path(path, studio.open_project)
            self.assertEqual(studio.image_cues(), cues)
            self.assertEqual(studio.visual["commentary_input"]["text"], [original])
            self.assertEqual(studio.visual["assets"][0]["note"], approved["note"])
            self.assertTrue(studio.image_slots)
            studio.visual.update(movie_rights="authorized", movie_note="Generated fixture.")
            output = root / "review.mp4"
            with patch("movie_review_studio.app.QFileDialog.getSaveFileName", return_value=(str(output), "")):
                studio.export()
            self.assertFalse(self.errors, str(self.errors))
            report = json.loads(output.with_suffix(".export-diagnostics.json").read_text())
            self.assertEqual(report["video_audio_delta_seconds"], 0)
            self.assertTrue(report["film_overlay"]["matched_pixels"])
            self.assertEqual(len(report["decoded_image_checks"]), len(studio.image_slots))
            self.assertFalse(report["decoded_black_intervals"])
            if evidence := os.getenv("MRS_VISUAL_EVIDENCE"):
                target = Path(evidence)
                target.mkdir(parents=True, exist_ok=True)
                for file in (output, output.with_suffix(".export-diagnostics.json"),
                             next(root.glob("narration-aligned-*.srt"))):
                    shutil.copyfile(file, target / file.name)
