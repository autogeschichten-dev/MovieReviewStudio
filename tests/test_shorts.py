from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from movie_review_studio.media import ffmpeg, inspect
from movie_review_studio.shorts import Short, generate, select_windows


class ShortsTests(TestCase):
    def test_middle_peak_does_not_prevent_full_batch(self):
        scores = np.array([0, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(select_windows(scores, np.zeros(8, bool), 4, 2),
                         [Short(0, 4), Short(4, 4)])

    def test_dark_excerpt_is_excluded(self):
        self.assertEqual(select_windows(np.ones(8), np.array([1]*4 + [0]*4), 4, 2),
                         [Short(4, 4)])

    def test_exports_multiple_vertical_mp4s_with_audio(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "Montage.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=12:duration=6",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                   "-c:v", "libx264", "-c:a", "aac", str(source))
            (root / "Shorts").mkdir()
            results = generate(source, root, 2, 3, lambda _: None)
            self.assertEqual([clip for _, clip in results], [Short(0, 3), Short(3, 3)])
            for path, _ in results:
                self.assertEqual(path.parent.name, "Shorts-2")
                video = inspect(path)
                self.assertEqual((video.width, video.height, video.fps), (1080, 1920, 30))
                self.assertTrue(video.has_audio)
                self.assertAlmostEqual(video.duration, 3, places=2)
                ffmpeg("-xerror", "-i", str(path), "-f", "null", "-")

    def test_separate_narration_adapts_duration_and_exports_caption(self):
        from movie_review_studio.shorts import select_voice_windows
        clips = select_voice_windows(np.ones(10), np.zeros(10, bool), [2.4, 3.1])
        self.assertEqual([clip.duration for clip in clips], [2.4, 3.1])
        self.assertTrue(clips[0].start >= clips[1].start + clips[1].duration)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "Montage.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=12:duration=7",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=7",
                   "-c:v", "libx264", "-c:a", "aac", str(source))
            voice = root / "voice.wav"
            ffmpeg("-f", "lavfi", "-i", "sine=frequency=880:duration=2.4", str(voice))
            caption = root / "caption.srt"
            caption.write_text("1\n00:00:00,000 --> 00:00:01,500\nWhat if tradition is wrong?\n", encoding="utf-8")
            results = generate(source, root, 1, 30, lambda _: None,
                               voices=[voice], subtitles=[caption])
            path, clip = results[0]
            self.assertAlmostEqual(clip.duration, 2.4)
            result = inspect(path)
            self.assertAlmostEqual(result.duration, 2.4, places=1)
            self.assertTrue(result.has_audio)
            self.assertEqual((result.width, result.height), (1080, 1920))
            data = ffmpeg("-i", str(path), "-vn", "-ac", "1", "-ar", "8000",
                          "-f", "s16le", "pipe:1", binary=True)
            samples = np.frombuffer(data, dtype="<i2").astype(float)
            freq = np.argmax(np.abs(np.fft.rfft(samples[:8000])))
            self.assertAlmostEqual(freq, 880, delta=2)
