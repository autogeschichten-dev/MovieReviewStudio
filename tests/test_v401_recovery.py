from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from movie_review_studio import export_footage, film_identity, footage, production
from movie_review_studio.analysis import Analysis
from movie_review_studio.media import Media
from movie_review_studio.model import Clip, validate


class FilmTests(TestCase):
    film = dict(title="Incendies", year="2010", director="Denis Villeneuve",
                imdb_id="tt1255953", runtime="131 min")

    def test_corrupt_release_and_translated_title(self):
        self.assertEqual(film_identity.filename("[Scene] Incendies.2010.1080p.BluRay.x264"), ("Incendies", "2010"))
        self.assertEqual(film_identity.filename("AmÃ©lie_(2001)_WEB-DL"), ("Amélie", "2001"))
        self.assertEqual(film_identity.filename("七人の侍.1954.720p"), ("七人の侍", "1954"))
        film_identity.validate(dict(self.film, aliases=["Die Frau die singt"]),
                               {"title": "Die Frau, die singt", "year": "2010"}, 7860)

    def test_reject_documentary_wrong_id_runtime_and_director(self):
        film_identity.validate(self.film, self.film, 7855)
        documentary = dict(self.film, title="Se souvenir des cendres – Regards sur Incendies",
                           imdb_id="tt1756720", genre="Documentary", runtime="44 min")
        for record in (documentary, dict(self.film, runtime="44 min"), dict(self.film, type="series"),
                       dict(self.film, genre="Short"), dict(self.film, title="Incendies Trailer"),
                       dict(self.film, imdb_id="tt1756720")):
            with self.subTest(record=record), self.assertRaises(ValueError):
                film_identity.validate(record, self.film, 7860)
        for field in ("year", "director", "title"):
            with self.assertRaises(ValueError):
                film_identity.validate(self.film, {field: "wrong"})
        changed = film_identity.change_card(dict(documentary, enabled=True, poster="old"),
                                            dict(documentary, enabled=True, poster="old", imdb_id="tt1255953"))
        self.assertTrue(changed["enabled"])
        self.assertFalse(changed["poster"] or changed["runtime"])

    def test_manual_imdb_supersedes_stale_tmdb(self):
        with TemporaryDirectory() as folder, patch.object(production, "json_request", side_effect=[
            {"movie_results": [{"id": 46738}]},
            dict(id=46738, title="Incendies", imdb_id="tt1255953", runtime=131),
        ]) as request:
            data = production.tmdb_details(Path(folder), "fixture", imdb="tt1255953", tmdb="123")
            self.assertIn("find/tt1255953", request.call_args_list[0].args[0])
            self.assertEqual(data["runtime"], "131 min")
            self.assertEqual(data["tmdb_id"], "46738")

    def test_ambiguous_title_needs_selection(self):
        rows = [dict(id=n, title="Incendies", release_date="2010-01-01") for n in (1, 2)]
        with TemporaryDirectory() as folder, patch.object(production, "json_request", return_value={"results": rows}):
            result = production.tmdb_details(Path(folder), "fixture", title="Incendies", year="2010", choices=True)
            self.assertEqual(result["choices"], rows)


def cut(start, frames):
    return Clip(start, start + frames, 1., (), (), (), shot=start)


class RepairTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.movie = Media(self.root / "movie", 320, 180, Fraction(24000, 1001), 800, True, 0)
        self.movie.path.write_bytes(b"fixture")
        self.bad = cut(500, 119)

    def run_repair(self, pool, edits, bad=None):
        scan = Analysis(18000, 0, pool)
        report = {}
        def screen(movie, clip, frames):
            return "BLACK_FRAME" if clip.start == (bad or self.bad).start else None
        with patch.object(export_footage, "inspect_fragment", side_effect=screen), patch.object(
                export_footage, "source_fragment", side_effect=lambda m, a, start, end, c: cut(start, end - start)):
            result = export_footage.repair(self.movie, scan, edits, self.root, 5, report, lambda _: None)
        validate(result, self.movie.fps, scan.frames)
        self.assertEqual(sum(c.frames for c in edits), sum(c.frames for c in result))
        return result, report["footage_repairs"][0]

    def test_fractional_split_preserves_audio_neighbors_and_frame_count(self):
        left, right = cut(0, 90), cut(1400, 110)
        broken = replace(self.bad, role="Highlight 2", original=True)
        result, report = self.run_repair([cut(400, 60), cut(800, 59)], [left, broken, right])
        self.assertEqual(report["stage"], "split")
        self.assertEqual([result[0], result[-1]], [left, right])
        self.assertEqual([c.frames for c in result[1:-1]], [60, 59])
        self.assertTrue(all(c.movie_audio and c.role == broken.role for c in result[1:-1]))

    def test_rebuild_only_local_section(self):
        left, right = replace(cut(0, 80), locked=True), replace(cut(1700, 80), locked=True)
        result, report = self.run_repair([cut(900, 119), cut(1200, 90)], [left, self.bad, cut(800, 90), right])
        self.assertEqual(report["stage"], "local")
        self.assertEqual((result[0], result[-1]), (left, right))

    def test_exhaustion_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "119 frames"):
            self.run_repair([], [self.bad])

    def test_black_and_credit_mattes_vs_dark_grayscale(self):
        gray = np.zeros((180, 320), np.uint8)
        self.assertTrue(footage.blank(gray))
        gray[20:160] = np.linspace(1, 15, 320).astype(np.uint8)
        self.assertFalse(footage.blank(gray))
        card = np.zeros((180, 320, 3), np.uint8)
        for y in (50, 90, 130):
            cv2.putText(card, "CAST AND CREW", (40, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (240,)*3, 2)
        self.assertEqual(footage.classify([footage.observe(card)] * 4, boundary=False, tail=True,
                                          has_faces=False)[0], "END_CREDITS")

    def test_expanded_source_recovers_a_constrained_inner_slice(self):
        # Both endpoints touch a neighbor. Only the middle of the shot fits.
        left = replace(cut(0, 119), locked=True)
        right = replace(cut(480, 119), locked=True)
        bad = cut(239, 119)
        result, details = self.run_repair([cut(235, 129)], [left, bad, right], bad)
        self.assertEqual(details["stage"], "expanded")
        self.assertEqual((result[1].start, result[1].end), (240, 359))

    def test_decoded_fractional_repair_picture_and_matching_native_sound(self):
        from movie_review_studio import render
        from movie_review_studio.media import ffmpeg, inspect, frame_clock
        source = self.root / "fixture.mp4"
        output = self.root / "review.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=black:s=160x90:r=24000/1001:d=20",
               "-f", "lavfi", "-i", r"aevalsrc=0.2*sin(2*PI*if(lt(t\,12)\,440\,880)*t):s=48000:d=20",
               "-vf", "drawbox=color=red:t=fill:enable='between(n,144,203)',"
               "drawbox=color=blue:t=fill:enable='between(n,360,418)'",
               "-c:v", "libx264", "-c:a", "aac", str(source))
        movie = inspect(source)
        frames, offset = frame_clock(movie)
        broken = replace(cut(0, 119), original=True, role="Opening")
        scan = Analysis(frames, offset, [broken, cut(144, 60), cut(360, 59)])
        report = {}
        with patch.object(render, "dimensions", return_value=(160, 90)):
            render.render(movie, scan, [broken], None, None, self.root, lambda _: None,
                          fitted_duration=True, destination=output, diagnostics=report)
        self.assertEqual(report["footage_repairs"][0]["stage"], "split")
        self.assertLess(abs(report["video_audio_delta_seconds"]), 1 / 48000)
        self.assertFalse(report["decoded_black_intervals"])
        raw = ffmpeg("-i", str(output), "-map", "0:v", "-pix_fmt", "rgb24", "-f", "rawvideo",
                     "-threads", "1", "pipe:1", binary=True)
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160, 3)
        self.assertEqual(len(frames), 119)
        self.assertTrue(np.all(frames[:60, :, :, 0] > 200))
        self.assertTrue(np.all(frames[60:, :, :, 2] > 200))
        pcm = ffmpeg("-i", str(output), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1", binary=True)
        samples = np.frombuffer(pcm, "<i2")
        for second, hz in [(1, 440), (3, 880)]:
            part = samples[8000 * second:8000 * (second + 1)]
            self.assertEqual(np.argmax(abs(np.fft.rfft(part))), hz)

    def test_repair_action_reuses_analysis_preserves_assets_and_relinks_narration(self):
        import json
        import os
        from PySide6.QtWidgets import QApplication, QMessageBox
        from movie_review_studio.app import Studio
        from movie_review_studio.director import ScriptSection
        from movie_review_studio.media import identity

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        studio = Studio(self.root)
        self.addCleanup(studio.close)
        studio.movie = self.movie
        studio.source_key = identity(self.movie.path)
        studio.analysis = Analysis(18000, 0, [cut(400, 60), cut(800, 59)])
        studio.clips = [self.bad]
        studio.script = [ScriptSection("part-1", "Narration", ((500, 619, "old shot"),), ())]
        studio.voice = self.root / "voice.wav"
        studio.voice_sync = dict(stamp=studio.voice_edit_stamp(), schedule=[[0, 0, 42]])
        studio.film_card.update(FilmTests.film, enabled=True)
        studio.branding = dict(enabled=True, path="intro.mp4")
        studio.music = self.root / "music.wav"
        studio.visual = dict(assets=[dict(status="unknown", path="photo.jpg")])
        studio.sync_film_identity()
        studio.title.setText("Incorrect")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            studio.confirm_import_identity()
        self.assertEqual(studio.title.text(), "Incendies")
        with patch.object(studio, "background", side_effect=lambda msg, work, apply: apply(work(lambda _: None))), \
             patch.object(studio, "refresh"), patch("movie_review_studio.app.analyze") as analyze, \
             patch.object(export_footage, "inspect_fragment", side_effect=lambda m, c, n: "BLACK_FRAME" if c == self.bad else None):
            studio.repair_failed_clips()
            analyze.assert_not_called()
        self.assertTrue(studio.voice_sync_valid())
        self.assertEqual(studio.voice_sync["schedule"], [[0, 0, 42]])
        self.assertEqual(len(studio.script[0].evidence), 2)
        project = self.root / "review.mrs.json"
        studio.write_project(project)
        payload = json.loads(project.read_text(encoding="utf-8"))
        self.assertEqual(payload["film_card"]["imdb_id"], "tt1255953")
        self.assertTrue(payload["film_card"]["enabled"])
        self.assertEqual(payload["branding"], studio.branding)
        self.assertEqual(payload["music"], str(studio.music))
        self.assertEqual(payload["visual"], studio.visual)
        self.assertEqual(payload["voice"], str(studio.voice))
        app.processEvents()

    def test_clip_144_with_1779_candidates_only_two_fit(self):
        # Hundreds of nominally eligible clips lie outside the chronological gap.
        before = [cut(300 * n, 119) for n in range(143)]
        bad = cut(42900, 119)
        after = [cut(43500, 119)]
        pool = [cut(45000 + n * 300, 119) for n in range(1777)]
        pool.extend([cut(42850, 60), cut(43200, 59)])
        scan = Analysis(600000, 0, pool)
        report = {}
        with patch.object(export_footage, "inspect_fragment",
                          side_effect=lambda m, c, n: "BLACK_FRAME" if c == bad else None):
            result = export_footage.repair(self.movie, scan, before + [bad] + after, self.root, 5,
                                            report, lambda _: None)
        self.assertEqual(report["footage_repairs"][0]["clip"], 144)
        self.assertEqual(result, before + pool[-2:] + after)
