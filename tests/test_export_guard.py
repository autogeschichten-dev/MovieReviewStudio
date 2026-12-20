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

            from movie_review_studio import export_footage
            alternate = Clip(25, 35, 1, (), (), (), shot=3)
            scan = analysis.Analysis(count, offset, [rejected, replacement, alternate, later])
            retry_report = {}
            actual_check = export_footage.decoded_source_checks
            calls = []

            def reject_first_decoded_attempt(path, clock, intervals, details):
                calls.append(path)
                if len(calls) == 1:
                    raise export_footage.DecodedFootageError(0, "TITLE_CARD", "Fixture decoded rejection")
                actual_check(path, clock, intervals, details)

            with patch.object(render, "dimensions", return_value=(128, 72)), patch.object(
                export_footage, "decoded_source_checks", side_effect=reject_first_decoded_attempt,
            ):
                render.render(movie, scan, [rejected, later], None, None, root, lambda _: None,
                              fitted_duration=True, destination=out, diagnostics=retry_report)
            self.assertEqual(len(calls), 2)
            self.assertEqual(retry_report["decoded_source_retry"]["rejected_source_frames"], [10, 20])
            self.assertEqual(retry_report["footage_repairs"][-1]["replacement_source_frames"], [25, 35])
            self.assertGreater(retry_report["decoded_source_samples"], 0)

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

    def test_1080p_export_replaces_four_bad_source_ranges_and_keeps_dark_subtitles(self):
        import cv2
        import json
        import numpy as np
        from movie_review_studio.media import invoke
        from movie_review_studio.render import RATE

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "screening-fixture.mp4"
            rng = np.random.default_rng(44)
            black = np.zeros((180, 320, 3), dtype=np.uint8)

            def lettering(rows, color=(240, 240, 240)):
                frame = black.copy()
                for y, text in rows:
                    cv2.putText(frame, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, .65,
                                color, 2, cv2.LINE_AA)
                return frame

            def picture(low, high):
                return np.repeat(np.repeat(rng.integers(low, high, (9, 16, 3), dtype=np.uint8),
                                           20, axis=0), 20, axis=1)

            dark = picture(9, 55)
            cv2.putText(dark, "We made it home.", (68, 155), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (225, 225, 225), 1, cv2.LINE_AA)
            bad = [black, lettering([(90, "A Quiet Evening")]),
                   lettering([(75, "STUDIO NINE"), (115, "PICTURES PRESENTS")]),
                   lettering([(45, "Cast and Crew"), (80, "Direction by Alex"),
                              (108, "Music by Sam"), (142, "Thank you")], (0, 0, 230))]
            frames = [frame for card in bad for frame in (card, picture(55, 180))] + [dark, picture(70, 210)]
            raw = root / "plates.bgr"
            raw.write_bytes(b"".join(frame.tobytes() for frame in frames))
            ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "320x180",
                   "-framerate", "1/8", "-i", str(raw), "-f", "lavfi", "-i",
                   rf"aevalsrc=0.18*sin(2*PI*(200+60*floor(t/8))*t):s={RATE}:d=80",
                   "-vf", "fps=5,setsar=3/4", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(source))
            movie = inspect(source)
            count, offset = frame_clock(movie)
            all_clips = [Clip(i * 40, i * 40 + 10, 1, (), (), (), shot=i) for i in range(10)]
            from dataclasses import replace
            selected = [replace(all_clips[0], original=True, role="Opening"), *all_clips[2:9:2]]
            scan = analysis.Analysis(count, offset, all_clips)
            voice, music = root / "voice.wav", root / "music.wav"
            ffmpeg("-f", "lavfi", "-i", f"sine=f=930:r={RATE}:d=8", str(voice))
            ffmpeg("-f", "lavfi", "-i", f"sine=f=160:r={RATE}:d=10", str(music))
            out = root / "screened.mp4"
            report = {}
            render.render(movie, scan, selected, voice, music, root, lambda _: None, destination=out,
                          fitted_duration=True, diagnostics=report, isolated_native=True, mix=render.Mix())
            self.assertEqual(len(report["footage_repairs"]), 4)
            self.assertEqual([row["replacement_source_frames"][0] for row in report["footage_repairs"]],
                             [40, 120, 200, 280])
            self.assertFalse(report["decoded_black_intervals"])
            self.assertGreater(report["decoded_source_samples"], 0)
            self.assertEqual(report["video_audio_delta_seconds"], 0)
            self.assertEqual(report["encoding"]["quality"], "High Quality")
            streams = json.loads(invoke(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)]))["streams"]
            self.assertEqual((streams[0]["codec_name"], streams[0]["width"], streams[0]["height"]), ("h264", 1920, 1080))
            self.assertEqual((streams[1]["codec_name"], streams[1]["sample_rate"], streams[1]["channels"]), ("aac", "48000", 2))
            frame = ffmpeg("-ss", "9", "-i", str(out), "-frames:v", "1", "-vf", "scale=320:180",
                           "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1", binary=True)
            decoded = np.frombuffer(frame, np.uint8).reshape(180, 320, 3)
            self.assertLess(decoded[:, :35].max(), 15)
            self.assertLess(decoded[:, -35:].max(), 15)
            active = cv2.resize(decoded[:, 40:280], (320, 180))
            self.assertLess(np.abs(active.astype(np.int16) - dark).mean(), 5)
            samples = ffmpeg("-ss", "0.5", "-i", str(out), "-t", "1", "-vn", "-ac", "1", "-ar", "8000",
                             "-f", "s16le", "pipe:1", binary=True)
            pcm = np.frombuffer(samples, dtype="<i2")
            self.assertEqual(np.argmax(np.abs(np.fft.rfft(pcm))), 260)
            if evidence := os.getenv("MRS_QUALITY_EVIDENCE"):
                target = Path(evidence)
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out, target / out.name)
                (target / "screened-diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def test_music_mix_is_two_db_quieter_without_changing_narration(self):
        import numpy as np
        import wave
        from movie_review_studio.media import Media
        from movie_review_studio.render import RATE

        with TemporaryDirectory() as directory:
            root = Path(directory)
            voice, music = root / "voice.wav", root / "music.wav"
            for frequency, path in ((930, voice), (160, music)):
                ffmpeg("-f", "lavfi", "-i", f"sine=f={frequency}:r={RATE}:d=4", str(path))
            movie = Media(root / "unused.mp4", 128, 72, Fraction(5), 4, False, 0)
            clips = [Clip(0, 20, 1, (), (), (), shot=1)]
            peaks = []
            for trim in (1, render.MUSIC_TRIM):
                folder = root / str(trim)
                folder.mkdir()
                with patch.object(render, "MUSIC_TRIM", trim):
                    audio = render.audio_track(movie, clips, voice, music, folder, render.Mix())
                with wave.open(str(audio), "rb") as pcm:
                    pcm.setpos(RATE)
                    left = np.frombuffer(pcm.readframes(RATE), dtype="<i2")[::2]
                    spectrum = np.abs(np.fft.rfft(left))
                peaks.append((spectrum[160], spectrum[930]))
            self.assertAlmostEqual(20 * np.log10(peaks[1][0] / peaks[0][0]), -2, delta=.06)
            self.assertAlmostEqual(peaks[1][1] / peaks[0][1], 1, delta=.002)
