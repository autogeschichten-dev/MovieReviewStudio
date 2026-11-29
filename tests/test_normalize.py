"""Real timestamp-based CFR detection and VFR normalization."""
from fractions import Fraction
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from movie_review_studio.analysis import analyze
from movie_review_studio.media import VariableFrameTiming, ffmpeg, frame_clock, identity, inspect
from movie_review_studio.normalize import prepare_movie


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg required")
class SourceNormalizationTests(TestCase):
    def test_vfr_working_copy_preserves_source_geometry_audio_timing_and_cache(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mkv"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=192x82:r=25:d=4",
                   "-itsoffset", "0.120", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3.88",
                   "-vf", "select='not(eq(mod(n,7),2))',setsar=4/3",
                   "-fps_mode", "vfr", "-c:v", "libx264", "-threads", "2", "-c:a", "pcm_s16le", str(source))
            original = inspect(source)
            self.assertEqual(original.fps, Fraction(25))
            with self.assertRaises(VariableFrameTiming):
                frame_clock(original)
            before = identity(source)
            progress = []
            working = prepare_movie(source, root / "cache", progress.append)
            self.assertEqual(working.original_path, source)
            self.assertEqual(frame_clock(working)[0], 100)
            self.assertEqual((working.width, working.height, working.sar, working.fps),
                             (192, 82, Fraction(4, 3), Fraction(25)))
            self.assertAlmostEqual(working.duration, original.duration, delta=.04)
            self.assertEqual(identity(source), before)
            self.assertIn("Normalizing source · 100%", progress)
            for path in (source, working.path):
                result = ffmpeg("-i", str(path), "-map", "0:a:0", "-vn", "-af", "aresample=48000:async=1:first_pts=0",
                                "-f", "s16le", "pipe:1", binary=True)
                if path == source:
                    expected = result
                else:
                    self.assertEqual(result, expected)
            self.assertEqual(expected[:5760 * 2], bytes(5760 * 2))
            analysis = analyze(working, root / "cache", progress.append)
            self.assertEqual(analysis.frames, 100)
            self.assertTrue(list((root / "cache").glob(f"analysis-*-{identity(working.path)}.json")))
            with patch("movie_review_studio.normalize.transcode", side_effect=AssertionError("Cache miss")):
                self.assertEqual(prepare_movie(source, root / "cache", progress.append), working)

    def test_cfr_source_keeps_its_path_and_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=192x82:r=25:d=1", "-c:v", "libx264", str(source))
            before = identity(source)
            with patch("movie_review_studio.normalize.transcode", side_effect=AssertionError("CFR was re-encoded")):
                self.assertEqual(prepare_movie(source, root / "cache", lambda _: None), inspect(source))
            self.assertEqual(identity(source), before)
            self.assertFalse((root / "cache").exists())
