from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from movie_review_studio import footage
from movie_review_studio.editor import Timeline
from movie_review_studio.export_footage import inspect_fragment, decoded_source_checks, DecodedFootageError
from movie_review_studio.media import ffmpeg, inspect
from movie_review_studio.model import Clip
from movie_review_studio.render_clock import RenderClock


class CreditValidationTests(TestCase):
    def test_rolling_red_cast_credits_after_ffmpeg_decode(self):
        frames = np.zeros((30, 180, 320, 3), np.uint8)
        for i, frame in enumerate(frames):
            for y, name in enumerate(("CAST AND CREW", "Alex Martin", "Sam Brown", "Jules Lee")):
                cv2.putText(frame, name, (42, 60 + y * 29 - i), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 0, 220), 1, cv2.LINE_AA)
        # Put the roll after cinematic footage so it is classified as an ending.
        scene = np.full((100, 180, 320, 3), 90, dtype=np.uint8)
        frames = np.concatenate([scene, frames])
        with TemporaryDirectory() as folder:
            raw, movie = (Path(folder) / name for name in ("rolling.bgr", "rolling.mp4"))
            raw.write_bytes(frames.tobytes())
            ffmpeg("-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x180", "-r", "10",
                   "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(movie))
            self.assertEqual(inspect_fragment(inspect(movie), Clip(103, 130, 0, (), (), ()), 130), "END_CREDITS")
            with self.assertRaises(DecodedFootageError):
                decoded_source_checks(movie, RenderClock(Fraction(10), 130), [(103, 130, 0)], {})

    def test_static_white_and_red_cast_lists(self):
        for color in [(232, 232, 232), (0, 0, 205)]:
            frame = np.zeros((180, 320, 3), np.uint8)
            for y in (58, 91, 124):
                cv2.putText(frame, "CAST AND CREW", (45, y), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1)
            scene = footage.observe(frame)
            self.assertEqual(footage.classify([scene] * 4, boundary=False, tail=True, has_faces=False)[0],
                             "END_CREDITS")

    def test_preview_uses_exact_frame_at_branding_shifted_boundary(self):
        from movie_review_studio.app import Studio

        starts = [0, 288, 407]
        timeline = SimpleNamespace(starts=starts, total=526, branding=(119, 169),
                                   set_frame=Mock(), press=None, drag_row=None)
        timeline.row_at_frame = lambda frame: Timeline.row_at_frame(timeline, frame)
        studio = SimpleNamespace(
            movie=SimpleNamespace(path=Path("film.mp4"), fps=Fraction(24000, 1001)),
            entries=[SimpleNamespace(position=pos, segment=SimpleNamespace(start=source))
                     for pos, source in zip(starts, [0, 3200, 181000])],
            timeline=timeline, image_slots=[], montage_playback=False, play_entry=None,
            analysis=SimpleNamespace(offset=0), set_active_clip=Mock(), load_player=Mock(),
            film_overlay_timing=lambda: (0, 0), playhead=Mock(),
        )
        for frame, row in [(406, 1), (407, 2)]:
            Studio.seek_timeline(studio, frame / timeline.total)
            entry = studio.entries[row]
            expected = round((entry.segment.start + frame - entry.position) * 1000 / studio.movie.fps)
            self.assertEqual(studio.load_player.call_args.kwargs["position"], expected)
            studio.set_active_clip.assert_called_with(row)
