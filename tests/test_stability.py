"""Production regressions with decoded FFmpeg output."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import json
import os
import shutil

import cv2
import numpy as np

from movie_review_studio import adaptive, analysis, editorial, footage, narration, production, render
from movie_review_studio.media import ffmpeg, frame_clock, inspect
from movie_review_studio.model import fragment_issues
from movie_review_studio.normalize import prepare_movie
from movie_review_studio.render_clock import RATE, RenderClock, verify_output


class EditorialTests(TestCase):
    def test_promotions_and_credits_are_not_ordinary_dark_or_subtitled_scenes(self):
        card = footage.Evidence(False, (68, 94, 114), True, True)
        rolling = footage.Evidence(False, (61, 87, 107), True, True)
        subtitled = footage.Evidence(False, (160, 172), False, True)
        dark = footage.Evidence(False, (), False, True)
        self.assertEqual(footage.classify([card] * 5, boundary=True, tail=False, has_faces=False,
                                          readable_text="Blue Sky Studios")[0], "PRODUCTION_LOGO")
        self.assertEqual(footage.classify([card] * 5, boundary=True, tail=False, has_faces=False,
                                          readable_text="Visit our website")[0], "ADVERTISEMENT")
        self.assertEqual(footage.classify([card, rolling] * 3, boundary=False, tail=True,
                                          has_faces=False)[0], "END_CREDITS")
        for frame in (subtitled, dark):
            self.assertEqual(footage.classify([frame] * 5, boundary=True, tail=True,
                                              has_faces=False)[0], "CLEAN_MOVIE_SCENE")


@skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ExportClockTests(TestCase):
    def test_decoded_dark_and_subtitled_picture_survives_credit_screening(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw, source = root / "sample.bgr", root / "source.mp4"
            dark = np.repeat(np.random.default_rng(4).integers(18, 67, (18, 32, 3), dtype=np.uint8)
                             .repeat(10, axis=0).repeat(10, axis=1)[None, ...], 75, axis=0)
            pixels = np.zeros((375, 180, 320, 3), dtype=np.uint8)
            for i in range(75):
                for row, text in enumerate(("MOVIE COMPANY", "DISTRIBUTION", "ALL RIGHTS RESERVED")):
                    cv2.putText(pixels[i], text, (42, 55 + row * 24), cv2.FONT_HERSHEY_SIMPLEX, .60, (245,)*3, 2)
                cv2.putText(dark[i], "An ordinary subtitle.", (65, 164), cv2.FONT_HERSHEY_SIMPLEX, .5, (245,)*3, 1)
                for row in range(4):
                    cv2.putText(pixels[300+i], "END CREDIT PERSON", (65, 63 + row * 21 - i // 5),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (250,)*3, 1)
            pixels[100:175] = dark
            pixels[190:280] = np.clip(dark[0].astype(int) + 115, 0, 255).astype(np.uint8)
            raw.write_bytes(pixels.tobytes())
            ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "320x180", "-framerate", "25",
                   "-i", str(raw), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(source))
            scan = analysis.analyze(inspect(source), root, lambda _: None)
            self.assertTrue(any(c.start <= 130 < c.end for c in scan.candidates))
            self.assertTrue(any(c.start <= 240 < c.end for c in scan.candidates))
            self.assertFalse(any(c.start < 75 or c.end > 300 for c in scan.candidates))
            kinds = {row["classification"] for row in scan.rejected}
            self.assertIn("END_CREDITS", kinds)
            self.assertIn("BLACK_FRAME", kinds)
            self.assertTrue(kinds & {"TITLE_CARD", "PRODUCTION_LOGO"})

    def test_fractional_branding_with_delayed_video_and_aac_tail(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "offset.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x72:r=30:d=2",
                   "-f", "lavfi", "-i", "sine=f=500:d=2.4", "-vf", "setpts=PTS+0.2/TB",
                   "-c:v", "libx264", "-c:a", "aac", str(source))
            from dataclasses import replace
            movie = replace(inspect(source), fps=Fraction(24000, 1001))
            brand = root / "brand.mp4"
            count = 58
            with patch.object(render, "dimensions", return_value=(128, 72)):
                render.render_branding(movie, source, count, True, brand)
            self.assertEqual(frame_clock(inspect(brand)), (count, 0.0))
            self.assertEqual(footage.decoded_black(brand, movie.fps, count), [])
            clock = RenderClock(movie.fps, count)
            muxed = root / "muxed.mp4"
            ffmpeg("-i", str(brand), "-f", "lavfi", "-i", f"sine=f=500:r={RATE}", "-c:v", "copy",
                   "-bsf:v", clock.packet_clock, "-af", f"atrim=end_sample={clock.samples}",
                   "-c:a", "aac", "-movie_timescale", str(RATE), str(muxed))
            result = {}
            verify_output(muxed, clock, result)
            self.assertEqual(result["actual_video_frames"], count)
            self.assertEqual(result["actual_audio_end_seconds"], clock.samples / RATE)


@skipUnless(os.getenv("MRS_LONG_RENDER") == "1" and shutil.which("ffmpeg"), "Enable production-length export regression")
class FullProductionExport(TestCase):
    def test_fractional_source_production_export(self):
        from PySide6.QtWidgets import QApplication

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fps = Fraction(24000, 1001)
            raw, source = root / "plates.bgr", root / "vfr.mp4"
            candidates = []
            random = np.random.default_rng(2026)
            with raw.open("wb") as stream:
                for i in range(230):
                    cells = random.integers(35, 218, (9, 16, 3), dtype=np.uint8)
                    frame = np.repeat(np.repeat(cells, 8, axis=0), 8, axis=1)
                    stream.write(frame.tobytes())
                    sig = analysis.signature(cv2.resize(frame, (320, 180)))
                    candidates.append(analysis.make_clip(i * 251 + 1, [sig] * 119, 1., i))
            ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "128x72",
                   "-framerate", "24000/251251", "-i", str(raw),
                   "-f", "lavfi", "-i", rf"aevalsrc=0.20*sin(2*PI*(300+37*mod(floor(t*24000/251251)\,11))*t):s={RATE}:d=2410",
                   "-vf", f"fps={fps},select='not(eq(mod(n,251),140))'", "-fps_mode", "vfr",
                   "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-shortest", str(source))
            movie = prepare_movie(source, root, lambda _: None)
            self.assertEqual(movie.fps, fps)
            self.assertEqual(movie.original_path, source)
            frames, offset = frame_clock(movie)
            scan = analysis.Analysis(frames, offset, candidates, tuple(c.start for c in candidates))
            brand, music = root / "brand.mp4", root / "music.wav"
            ffmpeg("-f", "lavfi", "-i", "color=blue:s=128x72:r=30:d=6.8", "-f", "lavfi", "-i", "sine=f=880:d=7",
                   "-vf", "setpts=PTS+0.2/TB", "-c:v", "libx264", "-c:a", "aac", str(brand))
            ffmpeg("-f", "lavfi", "-i", "sine=f=175:d=4", str(music))
            part_paths = [root / f"narration-{i}.wav" for i in range(3)]
            for i, (seconds, frequency) in enumerate(zip((310, 310, 341.133), (850, 940, 1070))):
                sec = f":duration={seconds}"
                af = ("-af", "volume='if(between(t,150,150.4),0,1)':eval=frame") if i == 1 else ()
                ffmpeg("-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate={RATE}{sec}",
                       *af, str(part_paths[i]))
            parts = [narration.read_part(path, root, lambda _: None) for path in part_paths]
            recording = narration.merge(parts, 0, False, root, lambda _: None)
            config = dict(production=True, extended=True, opening=15, count=3, length=15, length_3=10, ending=10)
            draft = adaptive.native_audio(candidates, config, True, fps)
            clips, _, schedule, samples, _ = adaptive.fit_recording(
                recording, draft, movie, scan, root, 5, lambda _: None, production=True)
            self.assertGreaterEqual(len(clips), 200)
            self.assertEqual(schedule[0][0], 0)
            self.assertEqual(schedule[-1][-1], recording.frames)
            self.assertEqual(sum(c.role == "Opening" for c in clips), 3)
            self.assertTrue(all(2 <= sum(c.role == f"Highlight {i}" for c in clips) <= 3 for i in range(1, 4)))
            self.assertFalse(fragment_issues(clips, fps, frames))
            adaptive.validate_editorial_audio(clips, fps, config)
            bed = narration.materialize(recording, schedule, samples, root)
            branding = dict(path=str(brand), enabled=True, audio=True, duration=production.media_duration(brand))
            card = dict(production.CARD_DEFAULTS, enabled=True, title="Production Timing", director="Test")
            visual = None
            if os.getenv("MRS_LONG_EDITORIAL") == "1":
                ordered = editorial.reorder(clips, fps, frames, 5)
                self.assertCountEqual(ordered, clips)
                self.assertTrue(any(a.start > b.start for a, b in zip(ordered, ordered[1:])))
                clips = ordered
                assets = []
                for image in range(46):
                    path = root / f"chart-{image}.png"
                    chart = np.repeat(np.repeat(random.integers(65, 220, (9, 16, 3), dtype=np.uint8), 60, axis=0), 60, axis=1)
                    self.assertTrue(cv2.imwrite(str(path), chart))
                    assets.append(dict(path=str(path), signature=editorial.image_signature(path),
                                       status="authorized", note="Generated for test.", description="A synthetic test color chart",
                                       section="Manual narration match", start=0, end=1030))
                visual = dict(enabled=True, coverage=20, movie_rights="authorized", assets=assets)
            diagnostics = {}
            destination = root / "long.mp4"
            try:
                with patch.object(render, "dimensions", return_value=(192, 108)):
                    render.render(movie, scan, clips, bed, music, root, lambda _: None, destination=destination,
                                  fitted_duration=True, managed_voice=True, mix=render.Mix(),
                                  branding=branding, card=card, isolated_native=True, diagnostics=diagnostics,
                                  visual=visual)
            finally:
                print("PRODUCTION EXPORT", len(clips), json.dumps(diagnostics, sort_keys=True), flush=True)
            if visual:
                self.assertAlmostEqual(diagnostics["image_coverage"]["image_coverage"], 20, delta=1)
                self.assertGreater(len(diagnostics["image_segments"]), 36)
                self.assertFalse(any(item["kind"] == "unwanted" for item in diagnostics["decoded_black_intervals"]))
            self.assertAlmostEqual(diagnostics["actual_video_end_seconds"], 1028, delta=12)
            self.assertEqual(diagnostics["expected_video_frames"], diagnostics["actual_video_frames"])
            self.assertLess(abs(diagnostics["video_audio_delta_seconds"]), 1 / RATE)
            on, _ = production.card_timing(clips, fps, branding, card, True)
            d = float(on / fps) + 3
            data = ffmpeg("-ss", str(d), "-i", str(destination), "-frames:v", "1",
                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1", binary=True)
            image = np.frombuffer(data, dtype=np.uint8).reshape(108, 192, 3)
            self.assertGreater(np.mean(image[87:90, 14:40].max(axis=2) < 55), .5)
            pcm = np.frombuffer(ffmpeg("-i", str(destination), "-map", "0:a", "-ar", "8000",
                                      "-ac", "1", "-f", "s16le", "pipe:1", binary=True), dtype="<i2")
            brand_at, brand_frames = production.branding_timing(clips, fps, branding)

            def peak(second):
                start = int(8000 * (second + .5))
                signal = pcm[start:start + 3200]
                return np.abs(np.fft.rfft(signal * np.hanning(len(signal))))

            self.assertAlmostEqual(np.argmax(peak(float(brand_at/fps))) * 2.5, 880, delta=3)
            played = 0
            for clip in clips:
                if clip.movie_audio:
                    second = (played + (brand_frames if played >= brand_at else 0)) / fps
                    expected = 300 + 37 * (clip.start // 251 % 11)
                    signal = peak(float(second))
                    self.assertAlmostEqual(np.argmax(signal)*2.5, expected, delta=3)
                    self.assertLess(signal[70], signal.max() * .03)
                played += clip.frames
            first_narration = float((brand_at + brand_frames) / fps)
            signal = peak(first_narration)
            self.assertAlmostEqual(np.argmax(signal)*2.5, 850, delta=3)
            self.assertGreater(signal[70], signal.max() * .01)
            if target := os.getenv("MRS_TEST_ARTIFACTS"):
                target = Path(target)
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(destination, target / "production-length.mp4")
                (target / "production-length.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
