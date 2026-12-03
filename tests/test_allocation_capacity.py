"""Reproduce the large source-capacity failure and exercise the rebuilt edit."""
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

from movie_review_studio import allocation, analysis, narration, planning, production, render
from movie_review_studio.media import ffmpeg, frame_clock, inspect
from movie_review_studio.model import Clip, validate


def indexed(fps, color=False):
    period = int(5 * fps) + 1
    count = 1629
    rng = np.random.default_rng(450)
    rows, plates = [], []
    for index in range(count):
        gray = np.repeat(np.repeat(rng.integers(30, 145, (8, 12), dtype=np.uint8), 4, axis=0), 4, axis=1)
        picture = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if color:
            picture[:, :, 1] = (picture[:, :, 1].astype(np.uint16) * 3 // 2).astype(np.uint8)
        signature = analysis.signature(picture)
        start = index * period
        length = int(5 * fps)
        if fps != 1:
            length = 117 - (index < 172)
        rows.append(Clip(start, start + length, 1., (signature,), (signature,), (signature,), shot=index // 33))
        plates.append(picture)
    return rows, plates, count * period


class AllocationCapacityTests(TestCase):
    def test_1629_cached_candidates_supply_fractional_frame_target(self):
        fps = Fraction(24000, 1001)
        candidates, _, frames = indexed(fps)
        start = candidates[0]
        # An overlapping shorter alternative, a duplicate, and an invalid timestamp.
        pool = [*candidates, replace(start, end=start.end - 1), start, replace(start, start=-1)]
        semantic = {f"s{clip.start}": planning.Shot(f"s{clip.start}", clip, "urns of water " * 6, 0, "")
                    for clip in candidates[:30]}
        report = {}
        goal = round(Fraction("999.123") * fps)
        route, _, _ = planning.fill_picture(pool, [], fps, frames, 5, goal, goal, semantic,
                                              dict.fromkeys(semantic, 0), [goal], lambda _: 0, diagnostics=report)
        timeline = [clip for clip, _ in route]
        validate(timeline, fps, frames, min_gap=5)
        self.assertLess(report["chronological_seconds"], 250)
        self.assertEqual(report["technical_exclusions"], {"duplicate_source_interval": 1, "invalid_source_range": 1})
        self.assertGreater(report["technical_only"], 1500)
        self.assertLess(report["unique_technical_seconds"], report["indexed_seconds"])
        self.assertGreaterEqual(sum(c.frames for c in timeline), goal)
        self.assertLess(len({c.shot for c in timeline}), len(timeline))
        self.assertTrue(any(a.start > b.start for a, b in zip(timeline, timeline[1:])))
        self.assertTrue(all(c.frames / fps <= 5 for c in timeline))
        if evidence := os.getenv("MRS_ALLOCATION_EVIDENCE"):
            output = Path(evidence)
            output.mkdir(parents=True, exist_ok=True)
            report["allocated_seconds"] = float(sum(c.frames for c in timeline) / fps)
            (output / "fractional-allocation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def test_global_cut_search_distinguishes_a_shared_frame_from_a_shared_run(self):
        from movie_review_studio.model import cut_issue

        clips, _, _ = indexed(Fraction(1))
        left, right = clips[0], clips[80]
        gray = left.samples[0]
        other = right.samples[0]
        left = replace(left, samples=(gray, gray, gray), last=(gray, gray, gray))
        right = replace(right, samples=(gray, other, other), first=(gray, other, other))
        self.assertIsNone(cut_issue(left, right, Fraction(1), 5))
        self.assertEqual(cut_issue(left, replace(right, samples=left.samples), Fraction(1), 5),
                         "similar_visuals")


@skipUnless(os.getenv("MRS_ALLOCATOR_EXPORT") == "1" and shutil.which("ffmpeg"), "Enable long allocator media fixture")
class AllocationMediaTests(TestCase):
    def test_long_monochrome_and_color_edits_render_and_decode(self):
        from PySide6.QtWidgets import QApplication
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        for color in (False, True):
            with self.subTest(color=color), TemporaryDirectory() as folder:
                root = Path(folder)
                candidates, plates, frames = indexed(Fraction(1), color)
                raw, source = root / "frames.bgr", root / "source.mp4"
                raw.write_bytes(b"".join(picture.tobytes() for picture in plates))
                ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "48x32",
                       "-framerate", "1/6", "-i", str(raw), "-f", "lavfi", "-i",
                       f"sine=f=320:r=48000:d={frames}", "-vf", "fps=1", "-c:v", "libx264",
                       "-preset", "ultrafast", "-c:a", "aac", "-b:a", "32k", "-shortest", str(source))
                movie = inspect(source)
                frames, offset = frame_clock(movie)
                candidates = [c for c in candidates if c.end <= frames]
                audit = {}
                route, _, _ = planning.fill_picture(candidates, [], movie.fps, frames, 5, 999, 999,
                                                      {}, {}, [999], lambda _: None, diagnostics=audit)
                clips = [clip for clip, _ in route]
                clips[-4] = replace(clips[-4], end=clips[-4].end - (sum(c.frames for c in clips) - 999))
                for role, position in (("Opening", 0), ("Highlight 1", 40), ("Highlight 2", 90),
                                       ("Highlight 3", 140), ("Ending", len(clips) - 3)):
                    for j in range(position, position + 3):
                        clips[j] = replace(clips[j], role=role, original=True)
                narration_files = []
                for index in range(3):
                    path = root / f"voice-{index}.wav"
                    ffmpeg("-f", "lavfi", "-i", f"sine=f={800 + 50 * index}:r=48000:d=308", str(path))
                    narration_files.append(narration.read_part(path, root, lambda _: None))
                voice = narration.merge(narration_files, 0, False, root, lambda _: None)
                validate(clips, movie.fps, frames, final=True, narration_samples=voice.frames)
                schedule = []
                cursor = spoken = 0
                for original, first, last in render.audio_spans(clips):
                    if not original:
                        count = (last - first) * narration.RATE
                        schedule.append((cursor, spoken, spoken + count))
                        spoken += count
                    cursor += (last - first) * narration.RATE
                bed = narration.materialize(voice, schedule, cursor, root)
                music, brand = root / "music.wav", root / "branding.mp4"
                ffmpeg("-f", "lavfi", "-i", "sine=f=160:r=48000:d=3", str(music))
                ffmpeg("-f", "lavfi", "-i", "color=green:s=96x64:r=8:d=7",
                       "-f", "lavfi", "-i", "sine=f=470:d=7", "-c:v", "libx264", "-c:a", "aac", str(brand))
                branding = dict(path=str(brand), enabled=True, audio=True, duration=7)
                card = dict(production.CARD_DEFAULTS, enabled=True, title="Allocation fixture", year="1952")
                out, details = root / "review.mp4", {}
                with patch.object(render, "dimensions", return_value=(320, 180)):
                    render.render(movie, analysis.Analysis(frames, offset, candidates), clips,
                                  bed, music, root, lambda _: None, destination=out, mix=render.Mix(),
                                  managed_voice=True, isolated_native=True, narration_samples=voice.frames,
                                  branding=branding, card=card, diagnostics=details)
                self.assertEqual(details["actual_video_end_seconds"], 1006)
                self.assertEqual(details["video_audio_delta_seconds"], 0)
                self.assertFalse(details["decoded_black_intervals"])
                self.assertTrue(details["film_overlay"]["matched_pixels"])
                if evidence := os.getenv("MRS_ALLOCATION_EVIDENCE"):
                    target = Path(evidence)
                    target.mkdir(parents=True, exist_ok=True)
                    kind = "color" if color else "monochrome"
                    shutil.copyfile(out, target / f"{kind}-1006s.mp4")
                    (target / f"{kind}-diagnostics.json").write_text(json.dumps(
                        {"allocation": audit, "export": details}, indent=2), encoding="utf-8")
                app.processEvents()
