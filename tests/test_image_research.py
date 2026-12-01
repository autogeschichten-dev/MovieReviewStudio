from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from movie_review_studio import editorial, image_research as research, production
from movie_review_studio.model import Clip
from movie_review_studio.render_clock import RATE


FILM = dict(title="Perfect Days", original_title="PERFECT DAYS", year="2023", imdb_id="tt27503384",
            tmdb_id="976893", director="Wim Wenders", cast="Koji Yakusho", locations="Tokyo",
            synopsis="A cleaner visits public toilets around Tokyo.", characters="Hirayama")


class ImageResearchTests(TestCase):
    def test_metadata_queries_and_missing_categories(self):
        cues = [dict(text="Hirayama cleans public toilets in Tokyo.")]
        queries = research.queries(FILM, cues)
        for phrase in ("tt27503384", "976893", "Wim Wenders", "Koji Yakusho", "Hirayama", "Tokyo", "public toilets"):
            self.assertTrue(any(phrase in query.text for query in queries))
        with patch.object(research, "vetted", return_value=None):
            def search(cache, text, *, scope):
                self.assertTrue(scope)
                self.assertNotIn("director photograph", text)
                return []
            research.research(Path("."), FILM, cues,
                              [dict(status="authorized", category="director", subject="Wim Wenders")],
                              search, lambda _: None, missing_only=True)

    def test_scope_rejects_remakes_and_preserves_independent_approved_assets(self):
        query = research.Query("stills", "")
        good = research.vetted(dict(title="Perfect Days (2023 film)", description="tt27503384"), query, FILM)
        self.assertTrue(good)
        for text in ("Perfect Days (1991 film)", "Perfect Days (2023 film) tt99999999", "Days of Heaven (2023 film)"):
            self.assertIsNone(research.vetted(dict(title=text), query, FILM))
        self.assertFalse(research.asset_eligible(good, dict(FILM, imdb_id="tt99999999", tmdb_id="1")))
        self.assertTrue(research.asset_eligible({"category": "director"}, FILM))
        self.assertTrue(research.asset_eligible(dict(good, movie_identity="tmdb:976893"), FILM))

    def test_narration_clock_skips_native_audio_gaps(self):
        cues = [{"start": 2, "end": 8, "text": "Wim Wenders uses framing."}]
        timeline = research.project_cues(cues, [(0, 0, 5 * RATE), (10 * RATE, 5 * RATE, 10 * RATE)], Fraction(5))
        self.assertEqual(timeline, ((10, 25, cues[0]["text"]), (50, 65, cues[0]["text"])))

    def test_researched_asset_uses_timed_speech_and_current_identity(self):
        clips = [Clip(i * 50, i * 50 + 25, 1, (), (), (), shot=i) for i in range(5)]
        with TemporaryDirectory() as folder:
            image = Path(folder) / "asset.png"
            image.touch()
            asset = research.vetted(dict(title="Perfect Days 2023 film still", description="Hirayama sweeps."),
                                    research.Query("stills", ""), FILM)
            asset.update(path=str(image), status="authorized", note="Fixture license.")
            config = dict(enabled=True, movie_rights="authorized", assets=[asset])
            without_note = dict(config, assets=[dict(asset, note="")])
            self.assertFalse(editorial.plan(clips, Fraction(5), {}, without_note, (), 5, film=FILM,
                                            timed=[(50, 75, "Hirayama sweeps.")])[0])
            timed = [(50, 75, "Hirayama sweeps."), (75, 100, "Wim Wenders frames the scene.")]
            stills, stats = editorial.plan(clips, Fraction(5), {}, config, (), 5, film=FILM, timed=timed, strict=True)
            self.assertEqual(stills[0].position, 50)
            self.assertEqual(stats["image_coverage"], 20)
            self.assertFalse(editorial.plan(clips, Fraction(5), {}, config, (), 5,
                                           film=dict(FILM, imdb_id="tt99999999"), timed=timed)[0])

    def test_film_information_button_saves_identity_and_opens_research(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialog, QPushButton
        from movie_review_studio.app import Studio

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            studio = Studio(Path(folder))
            try:
                studio.title.setText("unrelated-source-filename")
                studio.film_card.update(FILM)

                def activate(dialog):
                    button = next(item for item in dialog.findChildren(QPushButton)
                                  if item.text() == "Find Images for This Movie")
                    button.click()
                    return dialog.result()

                with patch.object(QDialog, "exec", activate), patch(
                        "movie_review_studio.visual_editor.open_visual_editor") as manager:
                    studio.configure_film_card()
                manager.assert_called_once_with(studio, research_now=True)
                self.assertEqual(studio.film_card["imdb_id"], FILM["imdb_id"])
                self.assertEqual(studio.film_card["title"], FILM["title"])
            finally:
                studio.close()

    def test_straight_story_rejects_incidental_production_mentions(self):
        film = dict(title="The Straight Story", year="1999", imdb_id="tt0166896", tmdb_id="404",
                    director="David Lynch")
        query = research.Query("publicity", "")
        for title in ("Mulholland Drive publicity photograph", "Ronnie Rocket screenplay"):
            self.assertIsNone(research.vetted({"title": title, "description": "Lynch also directed The Straight Story (1999)."},
                                              query, film))
        self.assertIsNotNone(research.vetted({"title": "The Straight Story (1999) poster"}, query, film))

    def test_tmdb_resolves_an_exact_title_and_year(self):
        with TemporaryDirectory() as folder, patch.object(production, "json_request", side_effect=[
            {"results": [{"id": 404, "title": "The Straight Story", "release_date": "1999-05-21"},
                         {"id": 70, "title": "The Straight Story", "release_date": "2012-01-01"}]},
            {"id": 404, "title": "The Straight Story", "release_date": "1999-05-21"},
        ]):
            result = production.tmdb_details(Path(folder), "fixture", title="The Straight Story", year="1999")
        self.assertEqual(result["tmdb_id"], "404")

    def test_tmdb_enrichment_is_keyed_to_existing_imdb_id(self):
        result = dict(id=976893, title="Perfect Days", imdb_id=FILM["imdb_id"], release_date="2023-05-25",
                      credits={"cast": [{"name": "Koji Yakusho", "character": "Hirayama"}]})
        with TemporaryDirectory() as folder, patch.object(
                production, "json_request", side_effect=[{"movie_results": [{"id": 976893}]}, result]):
            fields = production.tmdb_details(Path(folder), "fixture", imdb=FILM["imdb_id"])
        self.assertEqual((fields["tmdb_id"], fields["characters"]), ("976893", "Hirayama"))


class ProviderTests(TestCase):
    def test_connection_probe_reports_proxy_and_missing_key(self):
        from movie_review_studio import image_providers as providers
        from urllib.error import URLError

        with patch.object(providers, "build_opener") as opener:
            opener.return_value.open.side_effect = [URLError("Tunnel connection failed: 403 Forbidden"),
                                                   URLError("Tunnel connection failed: 403 Forbidden")]
            result = providers.connections("", lambda _: None)
        self.assertIn("proxy", result[providers.COMMONS])
        self.assertIn("403", result[providers.OPENVERSE])
        self.assertIn("API key", result[providers.TMDB])

    def test_fallback_keeps_provider_provenance_and_requires_approval(self):
        from movie_review_studio import image_providers as providers

        row = dict(title="Koji Yakusho, Japanese actor", description="Photograph of Koji Yakusho, actor",
                   url="https://example.org/image", download="https://example.org/photo.jpg",
                   license="CC BY", status="authorized")
        with TemporaryDirectory() as folder, patch.object(
                editorial, "commons", side_effect=ValueError("Proxy HTTP 403")), patch.object(
                providers, "openverse", return_value=[row]):
            found, result = providers.discovery(Path(folder), FILM, (), [], "", lambda _: None)
        self.assertIn("403", result[providers.COMMONS])
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["provider"], found[0]["status"]), (providers.OPENVERSE, "unknown"))

    def test_tmdb_binds_artwork_to_verified_movie_and_preserves_distinct_images(self):
        from movie_review_studio import image_providers as providers

        with TemporaryDirectory() as folder, patch.object(
                production, "tmdb_details", return_value=FILM), patch.object(
                providers, "request_json", return_value={"posters": [{"file_path": "/one.jpg"}, {"file_path": "/two.jpg"}]}):
            rows = providers.tmdb_images(Path(folder), FILM, "fixture")
        self.assertEqual(len({row["download"] for row in rows}), 2)
        self.assertTrue(all(row["status"] == "unknown" for row in rows))
        self.assertEqual(rows[0]["movie_identity"], "imdb:tt27503384")

    def test_official_candidate_requires_https_and_keeps_rights_pending(self):
        from movie_review_studio import image_providers as providers

        with self.assertRaises(ValueError):
            providers.official(FILM, "http://example.org", "https://example.org/film.jpg", "Poster")
        row = providers.official(FILM, "https://example.org/press", "https://example.org/film.jpg", "Poster")
        self.assertEqual((row["status"], row["movie_identity"]), ("unknown", "imdb:tt27503384"))
