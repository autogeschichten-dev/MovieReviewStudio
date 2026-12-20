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
