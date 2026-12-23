from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from movie_review_studio import film_identity, production


class MetadataTests(TestCase):
    camel = dict(title="The Story of the Weeping Camel", year="2003",
                 imdb_id="tt0373861", runtime="87 min", genre="Documentary / Drama",
                 country="Mongolia, Germany")

    def test_feature_metadata_through_omdb(self):
        for record in (self.camel,
                       dict(title="Incendies", year="2010", imdb_id="tt1255953",
                            runtime="131 min", genre="Drama"),
                       dict(title="A Separation", year="2011", imdb_id="tt1832382",
                            runtime="123 min", genre="Drama"),
                       dict(self.camel, genre="Animation, Documentary")):
            with self.subTest(record=record), TemporaryDirectory() as folder:
                reply = dict(Response="True", Type="movie", Title=record["title"],
                             Year=record["year"], imdbID=record["imdb_id"],
                             Genre=record["genre"], Runtime=record["runtime"])
                with patch.object(production, "lookup", return_value=reply):
                    details = production.movie_details(Path(folder), "fixture", record["imdb_id"])
                film_identity.validate(details, record, film_identity.minutes(record["runtime"]) * 60)

    def test_reject_unrelated_documentary_and_bonus_video(self):
        feature = dict(title="Incendies", year="2010")
        extra = dict(title="Se souvenir des cendres – Regards sur Incendies",
                     year="2010", imdb_id="tt1756720", runtime="44 min", genre="Documentary")
        with self.assertRaisesRegex(ValueError, "different film"):
            film_identity.validate(extra, feature, 131 * 60)
        with self.assertRaisesRegex(ValueError, "IMDb ID mismatch"):
            film_identity.validate(extra, dict(feature, imdb_id="tt1255953"), 131 * 60)
        with self.assertRaisesRegex(ValueError, "bonus material"):
            film_identity.validate(dict(extra, title="Incendies: Behind-the-scenes"), feature)

    def test_same_id_allows_translated_title_and_edition_runtime(self):
        film_identity.validate(dict(self.camel, title="Die Geschichte vom weinenden Kamel"),
                               self.camel, 96 * 60)
        with self.assertRaisesRegex(film_identity.MetadataUncertain, "Runtime mismatch"):
            film_identity.validate(self.camel, self.camel, 120 * 60)

    def test_explicit_override_and_cancel(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox
        from movie_review_studio.app import confirm_metadata_override

        app = QApplication.instance() or QApplication([])
        for accept in (False, True):
            def click():
                dialog = app.activeModalWidget()
                button = next(b for b in dialog.buttons() if b.text() == "Use this metadata anyway")
                (button if accept else dialog.button(QMessageBox.StandardButton.Cancel)).click()

            QTimer.singleShot(0, click)
            self.assertEqual(confirm_metadata_override(None, "Runtime mismatch."), accept)
