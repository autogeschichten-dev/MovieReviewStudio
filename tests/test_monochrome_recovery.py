from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from movie_review_studio import analysis, planning, render
from movie_review_studio.media import ffmpeg, frame_clock, inspect
from movie_review_studio.model import Clip, validate


class MonochromeRecoveryTests(TestCase):
    def test_sparse_observations_can_expand_to_non_linear_production_length(self):
        # Tight source neighbors cannot be cut consecutively. Cuts at distant
        # source times still meet the same rules when interleaved in the edit.
        fps = Fraction(24000, 1001)
        clips = [Clip(i * 120, i * 120 + 119, 1., (), (), (), shot=i) for i in range(379)]
        source_frames = 379 * 120
        desired = round(Fraction("999.123") * fps)
        self.assertLess(sum(c.frames for c, _ in planning.longest_route(
            {str(c.start): planning.Shot(str(c.start), c, "", 0, "") for c in clips}, [], fps, 15)), desired)
        matched = {f"s{c.start}": planning.Shot(f"s{c.start}", c, "office", 0, "")
                   for c in clips[:37]}
        owners = dict.fromkeys(matched, 0)
        selected, _, _ = planning.fill_picture(clips, [], fps, source_frames, 15,
                                              desired, desired, matched, owners, [desired], lambda _: 0)
        picture = [c for c, _ in selected]
        self.assertGreaterEqual(sum(clip.frames for clip in picture), desired)
        self.assertTrue(any(a.start > b.start for a, b in zip(picture, picture[1:])))
        validate(picture, fps, source_frames, min_gap=15)

    def test_cached_dark_picture_recovery_and_decoded_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "pictures.bgr"
            rng = np.random.default_rng(1952)
            gray = np.repeat(np.repeat(rng.integers(10, 50, (9, 16), dtype=np.uint8), 18, axis=0), 15, axis=1)
            mono = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.putText(mono, "I want to live.", (45, 148), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (225, 225, 225), 1, cv2.LINE_AA)
            black = np.zeros_like(mono)
            credits = black.copy()
            for y in (38, 69, 100, 131):
                cv2.putText(credits, "Pictures and credits", (30, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (240, 240, 240), 1, cv2.LINE_AA)
            color = mono.copy()
            color[:, :, 1] = 130
            raw.write_bytes(b"".join(item.tobytes() for item in (mono, credits, black, color)))
            source = root / "narrow.mp4"
            ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "240x162", "-framerate", "1/8",
                   "-i", str(raw), "-vf", "fps=5", "-c:v", "libx264", str(source))
            movie = inspect(source)
            frames, offset = frame_clock(movie)
            rows = (dict(start=0, end=20, classification="UNCERTAIN", reason="Old picture detail heuristic"),
                    dict(start=40, end=60, classification="TITLE_CARD", reason="Text-only credits"),
                    dict(start=80, end=100, classification="BLACK_FRAME", reason="No picture detail"))
            original = analysis.Analysis(frames, offset, [Clip(120, 140, 1., (), (), (), shot=3)],
                                         (40, 80, 120), rows)
            recovered = analysis.recover_cached_picture(movie, original, root, lambda _: None)
            self.assertEqual(recovered.recovered, (0,))
            self.assertEqual(recovered.rejection_counts(), {"TITLE_CARD": 1, "BLACK_FRAME": 1})
            with patch("movie_review_studio.export_footage.inspect_fragment", side_effect=AssertionError("Cache ignored")):
                self.assertEqual(analysis.recover_cached_picture(movie, original, root, lambda _: None), recovered)
            output = root / "review.mp4"
            report = {}
            with patch.object(render, "dimensions", return_value=(320, 180)):
                render.render(movie, recovered, recovered.candidates, None, None, root, lambda _: None,
                              fitted_duration=True, destination=output, diagnostics=report)
            self.assertEqual(report["video_audio_delta_seconds"], 0)
            self.assertFalse(report["decoded_black_intervals"])
            self.assertEqual(report["decoded_source_samples"], 40)

    def test_confirmed_metadata_survives_first_and_same_source_import(self):
        import os
        from PySide6.QtWidgets import QApplication
        from movie_review_studio.app import Studio
        from movie_review_studio.media import Media

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        gui = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            studio = Studio(root)
            studio.title.setText("Ikiru")
            studio.year.setValue(1952)
            studio.title.editingFinished.emit()
            movie = Media(root / "unrelated-import-name.mp4", 1488, 1080, Fraction(24000, 1001),
                          10., False, 0.)
            studio.apply_movie((movie, "fixture"))
            studio.apply_movie((movie, "fixture"))
            self.assertEqual((studio.title.text(), studio.year.value()), ("Ikiru", 1952))
            self.assertEqual((studio.film_card["title"], studio.film_card["year"]), ("Ikiru", "1952"))
            studio.close()
            gui.processEvents()
