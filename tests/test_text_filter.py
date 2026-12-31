from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from movie_review_studio import analysis, footage
from movie_review_studio.shorts import select_windows


def title_card(text="MOVIE TITLE", background=240, ink=10):
    frame = np.full((180, 320, 3), background, np.uint8)
    cv2.putText(frame, text, (17, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (ink,) * 3, 2)
    return frame


class TextFilterTests(TestCase):
    def test_multiframe_title_cards_with_either_polarity(self):
        for card in (title_card(), title_card(background=0, ink=245)):
            with patch.object(footage, "recognize", return_value="Movie title") as ocr:
                (decision, _), _ = footage.classify_frames([card] * 4)
            self.assertEqual(decision, "TITLE_CARD")
            self.assertEqual(ocr.call_count, 2)

    def test_subtitles_and_environmental_text_survive(self):
        grid = np.random.default_rng(5).integers(45, 180, (9, 16, 3), dtype=np.uint8)
        scene = grid.repeat(20, axis=0).repeat(20, axis=1)
        subtitled = scene.copy()
        cv2.putText(subtitled, "Where are we going?", (44, 159), cv2.FONT_HERSHEY_SIMPLEX,
                    .6, (240,) * 3, 1)
        sign = scene.copy()
        cv2.putText(sign, "STATION", (132, 64), cv2.FONT_HERSHEY_SIMPLEX, .5, (240,) * 3, 1)
        for frame in (scene, subtitled, sign):
            self.assertEqual(footage.classify_frames([frame] * 4, use_ocr=False)[0][0], "CLEAN_MOVIE_SCENE")

    def test_disabling_text_filter_keeps_black_exclusion(self):
        token = footage.text_filter_enabled.set(False)
        try:
            self.assertEqual(footage.classify_frames([title_card()] * 3)[0][0], "CLEAN_MOVIE_SCENE")
            self.assertEqual(footage.classify_frames([np.full((180, 320, 3), 14, np.uint8)] * 3)[0][0],
                             "BLACK_FRAME")
        finally:
            footage.text_filter_enabled.reset(token)

    def test_short_selection_excludes_rejected_seconds(self):
        rejected = np.array([False, True, False, False, False, False])
        results = select_windows(np.ones(6), np.zeros(6, bool), 3, 2, excluded=rejected)
        self.assertEqual(len(results), 1)
        self.assertGreaterEqual(results[0].start, 2)

    def test_restoration_retains_overlapping_black_rejection(self):
        from dataclasses import asdict
        from movie_review_studio.model import Clip

        with TemporaryDirectory() as folder:
            root = Path(folder)
            restored = Clip(0, 20, 0., (), (), (), shot=0)
            card = dict(start=0, end=20, classification="TITLE_CARD")
            black = dict(start=0, end=20, classification="BLACK_FRAME")
            analysis.atomic_json(root / f"text-restored-{footage.FILTER_VERSION}-source.json", [asdict(restored)])
            scan = analysis.Analysis(40, 0., [], rejected=(card, black))
            result = analysis.apply_restorations(scan, root, "source")
            self.assertEqual(result.rejected, (card, black))
            self.assertEqual(result.candidates, [])
