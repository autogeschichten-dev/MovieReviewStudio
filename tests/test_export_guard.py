"""Decoded-output regressions for the final footage and overlay guards."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import os
import shutil

from movie_review_studio import analysis, footage, production, render
from movie_review_studio.media import ffmpeg, inspect, frame_clock
from movie_review_studio.model import Clip


@skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ExportGuardTests(TestCase):
    def test_cached_black_edit_is_replaced_and_checked_in_decoded_mp4(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"
            # Four different source regions. Black was incorrectly admitted by
            # this deliberately stale candidate list.
            args = []
            for color, duration in (("black", 2), ("red", 7), ("blue", 7), ("green", 7)):
                args += ["-f", "lavfi", "-i", f"color={color}:s=128x72:r=5:d={duration}"]
            ffmpeg(*args, "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0",
                   "-c:v", "libx264", str(source))
            movie = inspect(source)
            count, offset = frame_clock(movie)
            rejected = Clip(0, 10, 0, (), (), (), shot=0)
            replacement = Clip(10, 20, 1, (), (), (), shot=1)
            later = Clip(60, 70, 1, (), (), (), shot=2)
            scan = analysis.Analysis(count, offset, [rejected, replacement, later])
            report = {}
            out = root / "clean.mp4"
            with patch.object(render, "dimensions", return_value=(128, 72)):
                render.render(movie, scan, [rejected, later], None, None, root, lambda _: None,
                              fitted_duration=True, destination=out, diagnostics=report)
            self.assertEqual(report["footage_repairs"][0]["replacement_source_frames"], [10, 20])
            self.assertEqual(report["decoded_black_intervals"], [])
            self.assertEqual(frame_clock(inspect(out))[0], 20)
            self.assertTrue(footage.decoded_black(source, movie.fps, count))

    def test_overlay_keeps_clock_across_branding_colour_change(self):
        from PySide6.QtWidgets import QApplication
        from movie_review_studio.overlay_verify import graphic_for, verify_composited
        from movie_review_studio.render_clock import RenderClock, verify_output

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color, matrix in (("movie", "red", "bt709"), ("brand", "blue", "smpte170m")):
                ffmpeg("-f", "lavfi", "-i", f"color={color}:s=160x90:r=5:d=2",
                       "-c:v", "libx264", "-bf", "0", "-colorspace", matrix,
                       "-video_track_timescale", "5", str(root / f"{name}.mp4"))
            concat = root / "timeline.ffconcat"
            concat.write_text("file 'movie.mp4'\nfile 'brand.mp4'\nfile 'movie.mp4'\n", encoding="ascii")
            source = root / "assembly.mp4"
            clock = RenderClock(Fraction(5), 30)
            ffmpeg("-f", "concat", "-safe", "1", "-i", str(concat), "-f", "lavfi",
                   "-i", "anullsrc=r=48000:cl=stereo:d=6", "-map", "0:v", "-map", "1:a",
                   "-c:v", "copy", "-bsf:v", clock.packet_clock, "-c:a", "aac",
                   "-movie_timescale", "48000", "-video_track_timescale", "5", str(source))
            movie = inspect(source)
            card = dict(production.CARD_DEFAULTS, enabled=True, title="A Film", duration=2)
            dims = (160, 90)
            graphic = graphic_for(movie, card, dims)
            destination = root / "overlay.mp4"
            with patch.object(render, "dimensions", return_value=dims):
                render.apply_film_card(movie, source, card, 13, 10, False, root, destination, graphic=graphic)
            report = {}
            verify_output(destination, clock, report)
            self.assertEqual(report["actual_video_frames"], 30)
            self.assertGreater(verify_composited(source, destination, dims, movie.fps, 13, 10, graphic)["matched_pixels"], 100)

    def test_enabled_overlay_cannot_silently_omit_its_schedule(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "movie.mp4"
            ffmpeg("-f", "lavfi", "-i", "color=blue:s=128x72:r=5:d=2",
                   "-c:v", "libx264", str(source))
            movie = inspect(source)
            clips = [Clip(0, 10, 1, (), (), (), shot=1)]
            analysis_result = analysis.Analysis(10, 0, clips)
            out = root / "output.mp4"
            card = dict(production.CARD_DEFAULTS, enabled=True, title="A Film")
            with self.assertRaisesRegex(ValueError, "Merge & Synchronize narration"):
                render.render(movie, analysis_result, clips, None, None, root, lambda _: None,
                              fitted_duration=True, destination=out, card=card)
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "runs past the montage"):
                production.require_card_timing(clips, movie.fps, {}, card, True)
