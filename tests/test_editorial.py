"""Editorial coverage and decoded picture/audio regression tests."""
from dataclasses import replace
from fractions import Fraction
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

from movie_review_studio import adaptive, editorial, footage, production, render, smart
from movie_review_studio.analysis import Analysis
from movie_review_studio.media import ffmpeg, inspect
from movie_review_studio.model import Clip, validate


def cut(start, fps=5, **flags):
    return Clip(start * fps, (start + 5) * fps, 1, (), (), (), shot=start, **flags)


class EditorialTests(TestCase):
    def test_order_visits_regions_without_disturbing_native_audio_joins(self):
        opening = [cut(0, original=True, role="Opening"), cut(10, original=True, role="Opening")]
        body = [cut(i) for i in range(20, 221, 10)]
        closing = [cut(230, original=True, role="Ending"), cut(240, original=True, role="Ending")]
        ordered = editorial.reorder(opening + body + closing, Fraction(5), 1250, 5)
        validate(ordered, Fraction(5), 1250)
        self.assertCountEqual(ordered, opening + body + closing)
        self.assertEqual([c.movie_audio for c in ordered], [True] * 2 + [False] * len(body) + [True] * 2)
        self.assertEqual(set(editorial.region(c, 1250) for c in ordered[2:6]), {0, 1, 2})
        self.assertTrue(any(a.start > b.start for a, b in zip(ordered, ordered[1:])))

    def test_fast_selection_and_duration_recovery_keep_nonlinear_order(self):
        fps = Fraction(5)
        candidates = [cut(i) for i in range(0, 300, 10)]
        chosen = smart.assemble(candidates, [], fps, 1500, 65, smart.AudioEvidence(), lambda _: None,
                                adaptive=True, nonlinear=True)
        self.assertTrue(any(a.start > b.start for a, b in zip(chosen, chosen[1:])))
        recovered = adaptive.grow_picture(chosen, [], 20, type("Media", (), {"fps": fps})(),
                                          Analysis(1500, 0, candidates), 5, (), nonlinear=True)
        validate(recovered, fps, 1500)
        self.assertGreater(sum(c.frames for c in recovered), sum(c.frames for c in chosen))
        self.assertEqual([c for c in recovered if c in chosen], chosen)

    def test_display_lettering_on_textured_matte_and_normal_subtitles(self):
        background = np.random.default_rng(20).integers(10, 42, (180, 320, 3), dtype=np.uint8)
        matte = background.copy()
        cv2.putText(matte, "ECHO", (26, 115), cv2.FONT_HERSHEY_DUPLEX, 1.8, (235, 235, 235),
                    3, cv2.LINE_AA)
        subtitle = background.copy()
        cv2.putText(subtitle, "A normal subtitle.", (87, 165), cv2.FONT_HERSHEY_SIMPLEX,
                    .47, (235, 235, 235), 1, cv2.LINE_AA)
        for picture, expected in ((matte, "TITLE_CARD"), (subtitle, "CLEAN_MOVIE_SCENE")):
            result, _ = footage.classify([footage.observe(picture)] * 6, boundary=False, tail=False,
                                         has_faces=False)
            self.assertEqual(result, expected)

    def test_insufficient_image_rights_and_coverage_block_export_plan(self):
        clips = [cut(i) for i in range(0, 100, 10)]
        with self.assertRaisesRegex(ValueError, "Document permission"):
            editorial.plan(clips, Fraction(5), {}, {"enabled": True}, (), 5, strict=True)
        stills, stats = editorial.plan(clips, Fraction(5), {}, dict(enabled=True, movie_rights="authorized"),
                                       (), 5, strict=True)
        self.assertEqual(stills, ())
        self.assertEqual(stats["image_coverage"], 0)


@skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class EditorialExportTests(TestCase):
    def test_technical_color_bars_are_rejected(self):
        raw = ffmpeg("-f", "lavfi", "-i", "smptebars=size=320x180", "-frames:v", "1",
                     "-pix_fmt", "bgr24", "-c:v", "rawvideo", "-f", "rawvideo", "-threads", "1",
                     "pipe:1", binary=True)
        frame = footage.observe(np.frombuffer(raw, np.uint8).reshape(180, 320, 3))
        reason, _ = footage.classify([frame] * 5, boundary=False, tail=False, has_faces=False)
        self.assertEqual(reason, "TEST_PATTERN")

    def test_decoded_picture_includes_animated_images_and_preserves_audio(self):
        from PySide6.QtWidgets import QApplication

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            movie_path = root / "movie.mp4"
            narration = root / "narration.wav"
            branding = root / "branding.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=size=224x126:rate=5:duration=116",
                   "-f", "lavfi", "-i", "sine=frequency=411:duration=116",
                   "-c:v", "libx264", "-threads", "2", "-c:a", "aac", str(movie_path))
            ffmpeg("-f", "lavfi", "-i", "sine=frequency=997:duration=45", str(narration))
            ffmpeg("-f", "lavfi", "-i", "color=c=0x567789:size=224x126:rate=5:duration=15",
                   "-c:v", "libx264", str(branding))
            from movie_review_studio import image_research

            provider_rows = []
            paths = {}
            card = dict(production.CARD_DEFAULTS, title="Perfect Days", year="2023", imdb_id="tt27503384", tmdb_id="976893", enabled=True,
                        delay=17, duration=10)
            for i, color in enumerate(((30, 188, 202), (184, 56, 110), (28, 87, 244))):
                path = root / f"desert-{i}.png"
                photo = np.full((480, 960, 3), color, np.uint8)
                cv2.circle(photo, (330 + i * 130, 180 + i * 20), 135, (210, 215, 245), -1)
                cv2.rectangle(photo, (470, 285), (880, 440), (75, 49, 129), -1)
                self.assertTrue(cv2.imwrite(str(path), photo))
                url = f"https://example.org/asset/{i}"
                paths[url] = path
                provider_rows.append(dict(title="Perfect Days (2023 film)", description="Colored desert rock formations",
                                          url=url, download=url, license="CC BY 4.0"))
            discovered = image_research.research(root, card, (), (),
                                                lambda *_args, **_kwargs: provider_rows, lambda _: None)
            self.assertEqual(len(discovered), 3)
            assets = [dict(row, path=str(paths[row["url"]]), signature=editorial.image_signature(paths[row["url"]]),
                           status="authorized", note="Fixture author granted reuse.") for row in discovered]
            clips = [cut(i) for i in range(0, 111, 10)]
            clips[0] = replace(clips[0], role="Opening", original=True)
            clips[6] = replace(clips[6], role="Highlight 1", original=True)
            clips[-1] = replace(clips[-1], role="Ending", original=True)
            movie = inspect(movie_path)
            clips = editorial.reorder(clips, movie.fps, 580, 5)
            scan = Analysis(580, 0, clips)
            args = (movie, scan, clips, narration, None, root, lambda _: None)
            brand = dict(enabled=True, path=str(branding), duration=15, audio=False)
            visual = dict(enabled=True, movie_rights="authorized", coverage=20, assets=assets)
            output, baseline = root / "editorial.mp4", root / "baseline.mp4"
            report = {}
            with patch.object(render, "dimensions", return_value=(224, 126)):
                render.render(*args, destination=output, fitted_duration=True, branding=brand, card=card,
                              visual=visual, diagnostics=report,
                              timed_images=((25, 275, "Perfect Days is the title used in this generated-media fixture."),))
                render.render(*args, destination=baseline, fitted_duration=True, branding=brand, card=card)
            self.assertEqual(report["image_coverage"]["image_coverage"], 20)
            self.assertEqual(report["actual_video_frames"], 375)
            self.assertEqual(len(report["decoded_image_checks"]), 3)
            self.assertTrue(all(len(item["sample_offsets"]) == 3 for item in report["decoded_image_checks"]))
            self.assertEqual(report["video_audio_delta_seconds"], 0)
            self.assertEqual(report["decoded_black_intervals"], [])
            self.assertGreater(report["film_overlay"]["matched_pixels"], 100)

            def decoded_audio(path):
                return ffmpeg("-i", str(path), "-vn", "-f", "s16le", "pipe:1", binary=True)
            self.assertEqual(decoded_audio(output), decoded_audio(baseline))

            def decoded_picture(path):
                pixels = ffmpeg("-i", str(path), "-an", "-vf", "scale=56:32", "-pix_fmt", "rgb24",
                                "-threads", "1", "-f", "rawvideo", "pipe:1", binary=True)
                return np.frombuffer(pixels, np.uint8).reshape(-1, 32, 56, 3).astype(np.int16)
            picture, control = (decoded_picture(path) for path in (output, baseline))
            for row in report["image_segments"]:
                self.assertIn(row["url"], paths)
                self.assertEqual(row["status"], "authorized")
                first, count = row["position"], row["frames"]
                self.assertGreater(np.mean(np.abs(picture[first] - control[first])), 25)
                self.assertGreater(np.mean(np.abs(picture[first] - picture[first + count - 1])), 1)
