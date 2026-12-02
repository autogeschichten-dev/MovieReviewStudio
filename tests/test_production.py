"""UNSPOKEN production timeline and decoded export coverage."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import os
import shutil

import numpy as np

from movie_review_studio import adaptive, director, local_ai, narration, production, render, smart
from movie_review_studio.analysis import Analysis
from movie_review_studio.media import ffmpeg, frame_clock, inspect
from movie_review_studio.model import Clip, validate
from movie_review_studio.render import RATE
import test_mandatory_audio_pipeline as fixtures


class ProductionTimingTests(TestCase):
    def test_adaptive_narration_lengths(self):
        fps = Fraction(1)
        movie = SimpleNamespace(fps=fps, has_audio=True)
        candidates = [Clip(i, i + 5, 1, (), (), (), shot=i) for i in range(0, 15000, 12)]
        analysis = Analysis(15000, 0, candidates)
        settings = {"extended": True, "opening": 20, "ending": 15, "length": 15, "count": 3}
        for minutes in (13, 15, 17, 20):
            with self.subTest(minutes=minutes):
                duration = minutes * 60
                part = duration * RATE // 3
                voice = narration.Recording(Path("unused.wav"), duration * RATE,
                                           tuple((i * part, 0, part) for i in range(3)))
                draft = adaptive.native_audio(candidates[:duration // 5 + 16], settings, True, fps)
                items, _, schedule, length, _ = adaptive.fit_recording(
                    voice, draft, movie, analysis, None, 5, lambda _: None)
                self.assertEqual(length, voice.frames)
                self.assertEqual(sum(c.frames for c in items), duration + 80)
                self.assertEqual(schedule[-1][-1], voice.frames)
                self.assertEqual({c.role for c in items if c.movie_audio},
                                 {"Opening", "Highlight 1", "Highlight 2", "Highlight 3", "Ending"})
                validate(items, fps, analysis.frames)

    def test_overlay_timing_follows_narration_offset_across_original_audio(self):
        movie = Fraction(25)
        clips = [Clip(start, start + length, 1, (), (), (), original=bool(role), role=role)
                 for start, length, role in [(0, 110, "Opening"), (300, 110, "Opening"),
                                             (600, 110, "Opening"), (900, 110, "Opening"),
                                             (1200, 100, ""), (1500, 100, "Highlight 1"),
                                             *[(1900 + i * 300, 125, "") for i in range(8)]]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "branding.mp4"
            path.touch()
            branding = {"enabled": True, "path": str(path), "duration": 7}
            card = dict(production.CARD_DEFAULTS, enabled=True, title="Film")
            self.assertEqual(production.card_timing(clips, movie, branding, card, True), (1115, 250))
            self.assertEqual(production.card_timing(clips, movie, branding, card, True, 105), (1320, 250))
            self.assertEqual(production.card_timing(clips, movie, branding, card, False), (0, 0))

    def test_motion_is_stable_during_hold_and_static_mode(self):
        from PySide6.QtWidgets import QApplication
        from movie_review_studio.motion import FilmGraphic, font_families

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        self.assertEqual(font_families(), ("Cormorant Garamond", "Inter"))
        card = dict(production.CARD_DEFAULTS, title="Ázərbaycan · 世界の映画 " * 10, director="Göksel")
        for width, height in ((1280, 720), (1920, 800), (720, 1280)):
            with self.subTest(width=width, height=height):
                graphic = FilmGraphic(width, height, card, (.12, .13))
                self.assertGreaterEqual(graphic.x, width * .12)
                self.assertLessEqual(graphic.y + graphic.h, height * .87)
                frames = [graphic.frame(elapsed, 10) for elapsed in (0, .3, 3, 7, 9.4)]
                alphas = [frame.pixelColor(2, graphic.h // 2).alpha() for frame in frames]
                self.assertEqual(alphas[0], 0)
                self.assertTrue(0 < alphas[1] < alphas[2])
                self.assertTrue(0 < alphas[-1] < alphas[2])
                self.assertEqual(frames[2], frames[3])
                static = FilmGraphic(width, height, dict(card, animated=False))
                self.assertEqual(static.frame(0, 10), static.frame(9.9, 10))

    def test_missing_branding_disabled_card_and_optional_credentials(self):
        clips = [Clip(0, 5, 1, (), (), ())]
        self.assertEqual(production.branding_timing(clips, Fraction(1),
                                                   {"enabled": True, "path": "/missing.webm", "duration": 9}), (0, 0))
        self.assertEqual(production.card_timing(clips, Fraction(1), {}, {"title": "Film"}, True), (0, 0))
        with TemporaryDirectory() as folder, patch.object(production, "json_request") as request:
            with self.assertRaisesRegex(ValueError, "API key"):
                production.lookup(Path(folder), "", s="Film")
            request.assert_not_called()
            request.return_value = {"Response": "True", "Title": "Film", "imdbRating": "N/A"}
            first = production.movie_details(Path(folder), "fixture", "tt1234567")
            self.assertEqual(first, {"title": "Film"})
            self.assertEqual(production.movie_details(Path(folder), "fixture", "tt1234567"), first)
            request.assert_called_once()


@skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ProductionExportTests(TestCase):
    def test_fast_montage(self):
        self.check_workflow(directed=False)

    def test_ai_director(self):
        self.check_workflow(directed=True)

    def test_fast_montage_auto_places_approved_images_in_local_review(self):
        self.check_workflow(directed=False, auto_images=True)

    def check_workflow(self, directed, auto_images=False):
        from PySide6.QtGui import QColor, QImage
        from PySide6.QtWidgets import QApplication, QDialog
        from movie_review_studio.app import Studio

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, brand, music, poster = [root / name for name in ("movie.mp4", "brand.mov", "music.wav", "poster.png")]
            fixtures.MandatoryAudioPipelineTests.make_movie(root, source, shots=135)
            ffmpeg("-f", "lavfi", "-i", "color=green:s=64x96:r=8:d=7",
                   "-f", "lavfi", "-i", f"sine=f=820:r={RATE}:d=7",
                   "-c:v", "libx264", "-c:a", "aac", str(brand))
            ffmpeg("-f", "lavfi", "-i", f"sine=f=170:r={RATE}:d=2", str(music))
            image = QImage(64, 96, QImage.Format.Format_RGB32)
            image.fill(QColor("#ae7955"))
            self.assertTrue(image.save(str(poster)))
            parts = [root / f"part-{i}.wav" for i in range(3)]
            for part in parts:
                ffmpeg("-f", "lavfi", "-i", f"sine=f=1100:r={RATE}:d=25", str(part))
            studio = Studio(root)
            studio.cinema_settings = {"opening": 20, "count": 3, "length": 15, "ending": 15, "extended": True}
            self.addCleanup(studio.close)
            studio.voice_trim = False
            studio.voice_pause = 0
            studio.branding = {"path": str(brand), "enabled": True, "audio": True, "duration": production.media_duration(brand)}
            studio.film_card = dict(production.CARD_DEFAULTS, enabled=True, title="A Film",
                                    year="2013", genre="Drama", director="Director", country="India",
                                    rating="8.0", poster=str(poster), opacity=100)

            def inline(_, work, apply, **kwargs):
                apply(work(lambda _: None))

            def plan(movie, analysis, original, provider, mode, lang, target, text, cache, progress, **kwargs):
                clips = smart.assemble(analysis.candidates, [], movie.fps, analysis.frames, target,
                                       smart.AudioEvidence(), progress, adaptive=True)
                return clips, [director.ScriptSection("part-1", "A film.", ())]

            with (
                patch.object(studio, "background", side_effect=inline),
                patch.object(studio, "error", side_effect=lambda message: self.fail(message)),
                patch.object(render, "dimensions", return_value=(320, 180)),
                patch("movie_review_studio.app.QMessageBox.information"),
                patch.object(local_ai, "discover", return_value=("fixture", {local_ai.DEFAULT_MODEL: "fixture"})),
                patch.object(local_ai, "whisper_python", return_value=""),
                patch.object(director.VisionProvider, "from_environment", return_value=SimpleNamespace(url="", cloud=False)),
                patch.object(director, "plan", side_effect=plan),
                patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            ):
                with patch("movie_review_studio.app.QFileDialog.getOpenFileName", return_value=(str(source), "")):
                    studio.import_movie()
                if auto_images:
                    from movie_review_studio import editorial
                    import cv2
                    rng = np.random.default_rng(625)
                    images = []
                    for index in range(14):
                        path = root / f"approved-{index}.png"
                        pixels = np.repeat(np.repeat(rng.integers(60, 225, (12, 18, 3), dtype=np.uint8), 48, axis=0), 48, axis=1)
                        self.assertTrue(cv2.imwrite(str(path), pixels))
                        images.append(dict(path=str(path), status="authorized", note="Generated for test.",
                                           category="actor", subject="Richard Farnsworth", description="Actor portrait fixture",
                                           signature=editorial.image_signature(path)))
                    studio.visual = dict(movie_rights="unknown", coverage=21, assets=images)
                    captions = root / "narration.srt"
                    captions.write_text("1\n00:00:00,000 --> 00:01:15,000\nRichard Farnsworth performance.\n", encoding="utf-8")
                    studio.voice_captions = captions
                studio.load_voice_parts(0, parts)
                with patch("movie_review_studio.app.QFileDialog.getOpenFileName", return_value=(str(music), "")):
                    studio.import_audio("music")
                if directed:
                    studio.open_director()
                    studio.process_voice("sync")
                else:
                    studio.generate()
                self.assertTrue(studio.voice_sync_valid())
                self.assertEqual(studio.voice_recording.duration, 75)
                report = studio.validation_report()
                self.assertTrue(report["passed"])
                if auto_images:
                    self.assertTrue(studio.visual["enabled"])
                    self.assertAlmostEqual(report["image_coverage"]["image_coverage"], 20, delta=1)
                    self.assertLessEqual(report["image_coverage"]["image_coverage"], 20)
                    self.assertTrue(all("Richard Farnsworth" in image.narration for image in studio.image_slots))
                audio = [clip for clip in studio.clips if clip.movie_audio]
                self.assertEqual({clip.role for clip in audio},
                                 {"Opening", "Highlight 1", "Highlight 2", "Highlight 3", "Ending"})
                self.assertEqual(sum(clip.frames for clip in audio if clip.role == "Opening"), 20)
                self.assertTrue(all(0 < clip.frames <= 5 and not clip.picture for clip in audio))
                brand_frames = report["branding"]["frames"]
                self.assertEqual(report["branding"]["start_frame"], 20)
                self.assertGreaterEqual(brand_frames, 7)
                overlay = report["film_information"]["start_frame"]
                self.assertEqual(overlay, 20 + brand_frames + 20)
                self.assertEqual(report["film_information"]["frames"], 10)
                out = root / "review.mp4"
                with patch("movie_review_studio.app.QFileDialog.getSaveFileName", return_value=(str(out), "")):
                    if auto_images:
                        self.assertEqual(studio.local_review_button.text(), "Local Review Export")
                        self.assertTrue(studio.local_review_button.isEnabled())
                        with patch.object(studio, "error") as rejected:
                            studio.export_button.click()
                        self.assertIn("copyright-exception basis for the movie", rejected.call_args.args[0])
                        self.assertFalse(out.exists())
                        import json
                        denied = json.loads(out.with_suffix(".export-diagnostics.json").read_text())
                        self.assertEqual(denied["export_mode"], "Publication Export")
                        self.assertIn("publication rights documentation", denied["stage"])
                        before, scan, clips = studio.visual.copy(), studio.analysis, tuple(studio.clips)
                        with patch("movie_review_studio.app.analyze", side_effect=AssertionError("Unexpected rescan")):
                            studio.local_review_button.click()
                        self.assertEqual(studio.visual, before)
                        self.assertIs(studio.analysis, scan)
                        self.assertEqual(tuple(studio.clips), clips)
                    else:
                        studio.export()
                if auto_images:
                    import json
                    diagnostics = json.loads(out.with_suffix(".export-diagnostics.json").read_text())
                    self.assertEqual(len(diagnostics["decoded_image_checks"]), len(studio.image_slots))
                    self.assertEqual(diagnostics["export_mode"], "Local Review Export")
                    self.assertIn("private review only", diagnostics["publication_notice"])
                    self.assertTrue(diagnostics["footage_source_fragments_checked"])
                    self.assertEqual(diagnostics["video_audio_delta_seconds"], 0)
                    self.assertTrue(diagnostics["film_overlay"]["matched_pixels"])
                    self.assertTrue(all(row["kind"] != "unwanted" for row in diagnostics["decoded_black_intervals"]))
            movie = inspect(out)
            self.assertEqual(frame_clock(movie)[0], 75 + sum(clip.frames for clip in audio) + brand_frames)
            samples = np.frombuffer(ffmpeg("-i", str(out), "-vn", "-ac", "1", "-ar", "8000",
                                          "-f", "s16le", "pipe:1", binary=True), dtype="<i2")

            def spectrum(second):
                start = second * 8000 + 2000
                return np.abs(np.fft.rfft(samples[start:start + 4000] * np.hanning(4000)))

            self.assertAlmostEqual(np.argmax(spectrum(21)) * 2, 820, delta=2)
            for row in report["fragments"]:
                if row["audio_mode"] == "original":
                    expected = 330 + 37 * ((row["source_start_frame"] // 4) % 7)
                    signal = spectrum(row["timeline_start_frame"])
                    self.assertAlmostEqual(np.argmax(signal) * 2, expected, delta=2)
                    self.assertLess(signal[85], signal.max() * .02)
                    self.assertLess(signal[550], signal.max() * .02)
            self.assertAlmostEqual(np.argmax(spectrum(overlay + 1)) * 2, 1100, delta=2)
            frames = np.frombuffer(ffmpeg("-i", str(out), "-an", "-pix_fmt", "rgb24", "-f", "rawvideo",
                                         "-threads", "1", "pipe:1", binary=True), dtype=np.uint8).reshape(-1, 180, 320, 3)
            region = frames[:, 150:153, 30:85].astype(np.int16)
            graphite = np.array([16, 18, 17])
            deviations = np.abs(region - graphite).max(axis=3)
            self.assertGreater((deviations[overlay + 3] < 10).mean(), .8)
            self.assertLess((deviations[overlay - 1] < 10).mean(), .3)
            self.assertLess((deviations[overlay + 10] < 10).mean(), .3)
            self.assertGreater(frames[21, 90, 160, 1], 90)
            self.assertLess(frames[21, 90, 5, :].max(), 12)
            if auto_images and (output_folder := os.getenv("MRS_LOCAL_EXPORT_EVIDENCE")):
                evidence = Path(output_folder)
                evidence.mkdir(parents=True, exist_ok=True)
                for path in (out, out.with_suffix(".export-diagnostics.json"), out.with_suffix(".timeline-validation.json")):
                    shutil.copyfile(path, evidence / path.name)
            studio.close()
            app.processEvents()
