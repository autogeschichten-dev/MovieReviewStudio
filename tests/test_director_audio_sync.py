"""AI Director → three-part Voice-over Manager → frame-exact FFmpeg export."""
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

import cv2
import numpy as np

from movie_review_studio import adaptive, analysis as shot_analysis, director, local_ai, narration
from movie_review_studio.analysis import (
    Analysis, atomic_json, cutaway_without_visible_speaker, make_clip, observed_face, signature,
)
from movie_review_studio.media import Media, ffmpeg, inspect
from movie_review_studio.model import Clip, timeline_entries, validate
from movie_review_studio.render import RATE
from movie_review_studio.smart import AudioEvidence


class SectionBudgetTests(TestCase):
    def test_graph_reuses_later_synchronous_shot_without_assuming_unknown_face_is_silent(self):
        fps = Fraction(24000, 1001)
        movie = Media(Path("unused.mp4"), 128, 72, fps, 40, True, 0)
        anchor, unknown, reaction, scenery = [
            Clip(start, start + 96, 1, (), (), (), shot=start)
            for start in (0, 96, 192, 576)
        ]
        analysis = Analysis(960, 0, [anchor, unknown, reaction, scenery])
        report = {}
        with patch.object(shot_analysis, "cutaway_without_visible_speaker",
                          side_effect=lambda _, clip, __, **kwargs: (
                              "faceless" if clip == scenery else "missing_face_evidence")):
            with self.assertRaisesRegex(ValueError, "No suitable"):
                shot_analysis.highlight_picture(movie, analysis, 0, 288, None, (), 5)
            actual = shot_analysis.highlight_picture(
                movie, analysis, 0, 288, None, (), 5, fallback=True, chain_report=report)
        self.assertEqual(actual, (anchor, scenery, reaction))
        self.assertEqual(report["fallback_result"], "complete")
        self.assertEqual(report["achievable_seconds"], report["required_seconds"])
        self.assertGreaterEqual(report["compatible_fragment_pairs"], 2)

    def test_rebuild_recovers_capacity_when_local_insertion_is_blocked(self):
        movie = SimpleNamespace(fps=Fraction(1), has_audio=True)
        def clip(start, role=""):
            return Clip(start, start + 4, 1, (), (), (), shot=start, original=bool(role), role=role)
        opening, ending = clip(0, "Opening"), clip(54, "Ending")
        originals = [opening, ending]
        body = [clip(12), clip(34)]
        cached = [clip(start) for start in (9, 18, 27, 36, 45)]
        analysis = Analysis(60, 0, [*originals, *body, *cached])
        local = adaptive.grow_picture(body, originals, 12, movie, analysis, 5, ())
        self.assertLess(sum(c.frames for c in local), 20)
        rebuilt = adaptive.rebuild_picture(local, originals, [opening], [ending], movie, analysis, 5)
        self.assertEqual(rebuilt, cached)
        validate([opening, *rebuilt, ending], movie.fps, analysis.frames, min_gap=5)

    def test_file_boundaries_work_without_pauses_and_keep_supplied_sentence(self):
        fps = Fraction(24000, 1001)
        recording = narration.Recording(Path("unused.wav"), 12 * RATE,
                                        ((0, 0, 3 * RATE), (3 * RATE, 0, 4 * RATE), (7 * RATE, 0, 5 * RATE)))
        self.assertEqual(adaptive.part_breaks(recording, 3, fps, ()), [(3 * RATE, 1), (7 * RATE, 2)])
        cues = [{"start": 8, "end": 9, "text": "One sentence."}]
        self.assertEqual(adaptive.part_breaks(recording, 3, fps, cues),
                         [(3 * RATE, 1), (7 * RATE, 1), (9 * RATE, 1)])

    def test_later_slots_are_evaluated_when_earlier_slots_have_no_valid_picture(self):
        movie = SimpleNamespace(fps=Fraction(1), has_audio=True)
        candidates = [Clip(i, i + 4, 1, (), (), (), shot=i) for i in range(0, 4000, 20)]
        analysis = Analysis(4000, 0, candidates)
        audio = AudioEvidence((.2,) * 80000, (.2,) * 80000)
        audit = []

        def select(_, __, start, end, **options):
            if options["role"] != "Ending":
                raise ValueError("Fixture: no valid chain")
            return Clip(start, end, 1, (), (), (), highlight=True, role="Ending")

        with patch.object(adaptive, "fingerprint_highlight", side_effect=select):
            chosen = adaptive.cinema(movie, analysis, audio, None, lambda _: None,
                {"opening": 10, "count": 3, "length": 12, "ending": 10}, audit=audit)
        self.assertEqual([c.role for c in chosen], ["Ending"])
        self.assertEqual(len(audit), 5)
        for row in audit:
            self.assertGreater(row["unique_passages_tried"], 0)
            self.assertLessEqual(row["counts"]["passages_tried"], row["search_budget"])


@skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class DirectorAudioSyncTests(TestCase):
    @staticmethod
    def source(root):
        """A cached study timeline with portrait, repeated angles and detail shots."""
        fps = Fraction(24000, 1001)
        face = cv2.imread(str(Path(__file__).with_name("fixtures") / "nasa-astronaut-face.jpg"))
        face = cv2.resize(face, (64, 72))
        rng = np.random.default_rng(928)
        raw = root / "shots.bgr"
        candidates = []
        with raw.open("wb") as stream:
            for shot in range(1324):
                group = shot % 11
                tiles = rng.integers(35, 220, (9, 16, 3), dtype=np.uint8)
                frame = np.repeat(np.repeat(tiles, 8, axis=0), 8, axis=1)
                if group in (1, 3, 5, 7):
                    frame[:, 32:96] = face
                if shot and shot % 29 == 0:
                    frame = prior.copy()
                prior = frame.copy()
                for bit in range(11):
                    frame[:8, bit * 11:(bit + 1) * 11] = 238 if (shot >> bit) & 1 else 16
                stream.write(frame.tobytes())
                fingerprint = signature(cv2.resize(frame, (320, 180)))
                candidates.append(make_clip(119 * shot, [fingerprint] * 119, 1.0, shot))
        source = root / "fractional-source.mp4"
        seconds = float(Fraction(1324 * 119, 1) / fps)
        ffmpeg("-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "128x72",
               "-framerate", "24000/119119", "-i", str(raw),
               "-f", "lavfi", "-i", rf"aevalsrc=0.20*sin(2*PI*(330+37*mod(floor(t*24000/119119)\,11))*t):s={RATE}:d={seconds}",
               "-vf", f"fps={fps},select='not(eq(mod(n,119),59))'", "-fps_mode", "vfr",
               "-c:v", "libx264", "-preset", "ultrafast",
               "-threads", "2", "-g", "119", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source))
        return source, Analysis(1324 * 119, 0, candidates, tuple(c.start for c in candidates))

    def test_cached_director_then_voice_manager_and_decoded_export(self):
        from PySide6.QtCore import QThreadPool
        from PySide6.QtWidgets import QApplication, QDialog, QPushButton
        from movie_review_studio.app import Studio

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        application = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as work:
            root = Path(work)
            source, analysis = self.source(root)
            studio = Studio(root)
            studio.cinema_settings = {"opening": 10, "count": 3, "length": 12, "ending": 10}
            self.addCleanup(studio.close)
            def inline(_, work, apply, **kwargs):
                apply(work(lambda _: None))

            with patch.object(studio, "background", side_effect=inline), \
                 patch("movie_review_studio.app.QFileDialog.getOpenFileName", return_value=(str(source), "")):
                studio.import_movie()
            movie = studio.movie
            self.assertEqual(movie.original_path, source)
            self.assertEqual(movie.fps, Fraction(24000, 1001))
            studio.analysis = analysis
            studio.target.setValue(1050)
            studio.voice_pause = 0
            studio.voice_trim = False
            model, digest = local_ai.DEFAULT_MODEL, "fixture-digest"
            vision = local_ai.VisionBatch(movie, analysis, root, model, digest)
            descriptions = {
                1: "A woman listens in a close-up with her mouth closed.",
                3: "A woman is speaking in a close-up.",
                5: "A woman silently watches.",
                7: "A woman's face fills the frame.",
            }
            visible = analysis.candidates[::2] + analysis.candidates[1:205:2]
            for clip in visible:
                text = descriptions.get(clip.shot % 11, "Colorful objects sit on a patterned surface.")
                atomic_json(vision.observation_path(clip), {
                    "source_in": float(clip.start / movie.fps), "source_out": float(clip.end / movie.fps),
                    "timestamp": float((clip.start + 48) / movie.fps), "description": text,
                })
            portrait = analysis.candidates[1]
            detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
            self.assertEqual(cutaway_without_visible_speaker(movie, portrait, detector, diagnose=True),
                             "missing_face_evidence")
            self.assertTrue(cutaway_without_visible_speaker(
                movie, portrait, detector, face=observed_face({"description": descriptions[1]})))
            self.assertFalse(cutaway_without_visible_speaker(
                movie, portrait, detector, face=observed_face({"description": descriptions[3]})))

            def complete(messages, *_):
                schema = json.loads(messages[0]["text"].rsplit("Output schema: ", 1)[1])["properties"]
                if "shots" in schema:
                    return {"text": "A woman watches near the colorful objects.",
                            "shots": schema["shots"]["items"]["enum"]}
                return {next(iter(schema)): "The picture alternates between the woman and patterned objects."}

            def accept_draft_dialog(dialog):
                next(b for b in dialog.findChildren(QPushButton) if b.text() == "Retry Planning Only").click()
                return QDialog.DialogCode.Accepted

            with patch.object(adaptive, "cinema", side_effect=AssertionError("Native audio must bypass allocation")), \
                 patch.object(shot_analysis, "highlight_picture", side_effect=AssertionError("Native audio needs no cutaways")), \
                 patch.object(adaptive, "quiet_ranges", side_effect=AssertionError("File joins need no pause scan")), \
                 patch.object(director, "read_transcript", side_effect=AssertionError("No new transcription")), \
                 patch.object(adaptive.random, "randrange", side_effect=random.Random(847).randrange), \
                 patch.object(studio, "background", side_effect=inline), \
                 patch.object(studio, "error", side_effect=lambda message: self.fail(message)), \
                 patch.object(studio, "approve_audio_omissions", side_effect=lambda omissions: self.assertFalse(omissions) or True), \
                 patch.object(local_ai, "discover", return_value=("fixture", {model: digest})), \
                 patch.object(local_ai, "release_model"), \
                 patch.object(local_ai, "whisper_python", return_value=""), \
                 patch.object(local_ai, "describe_image", side_effect=AssertionError("The cached workflow should not call vision inference")), \
                 patch.object(director.VisionProvider, "from_environment",
                              return_value=SimpleNamespace(url="", cloud=False, complete=complete)), \
                 patch.object(QDialog, "exec", accept_draft_dialog), \
                 patch("movie_review_studio.app.QMessageBox.information"):
                studio.open_director()
                application.processEvents()
                self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
                application.processEvents()
                self.assertTrue(studio.script)
                # Match the reported draft: 19,181 narrated frames plus five
                # full 119-frame native-audio clips, with no unused script ranges.
                draft = []
                room = 19181
                for clip in studio.clips:
                    if clip.movie_audio:
                        parent = analysis.candidates[clip.shot]
                        draft.append(replace(parent, original=True, role=clip.role))
                    elif room:
                        last = clip.start + min(clip.frames, room)
                        draft.append(adaptive.resized(movie, analysis, clip, clip.start, last, root))
                        room -= draft[-1].frames
                self.assertEqual(room, 0)
                studio.clips = draft
                body = [clip for clip in draft if not clip.movie_audio]
                reserved = [clip for clip in draft if clip.movie_audio]
                studio.script = [replace(section, evidence=tuple((clip.start, clip.end, text)
                                         for clip in body for first, last, text in section.evidence
                                         if first <= clip.start < clip.end <= last), alternatives=())
                                 for section in studio.script]
                validate(draft, movie.fps, analysis.frames)
                self.assertEqual(sum(clip.frames for clip in draft), 19776)
                self.assertEqual(adaptive.grow_picture(body, reserved, 555, movie, analysis, 5, studio.script), body)
                selected = [(clip.start, clip.end) for clip in reserved]
                self.assertEqual(len(set(selected)), 5)
                self.assertEqual(selected[0], (draft[0].start, draft[0].end))
                self.assertEqual(selected[-1], (draft[-1].start, draft[-1].end))
                parts = []
                for i, duration in enumerate((203.25, 202.5, 417.383)):
                    path = root / f"voice-{i}.wav"
                    # Continuous signal throughout each file, no imported silence or captions.
                    ffmpeg("-f", "lavfi", "-i", f"sine=f=1100:r={RATE}:d={duration}", str(path))
                    parts.append(path)
                studio.load_voice_parts(0, parts)
                studio.open_voice_manager()
                next(b for b in studio.voice_manager.findChildren(QPushButton) if b.text() == "Merge & Synchronize").click()
                self.assertTrue(studio.voice_sync_valid())
                self.assertAlmostEqual(studio.voice_recording.duration, 823.133, places=3)
                originals = [c for c in studio.clips if c.movie_audio]
                self.assertEqual([c.role for c in originals], ["Opening", "Highlight", "Highlight", "Highlight", "Ending"])
                self.assertEqual((originals[0].start, originals[0].end), selected[0])
                self.assertEqual((originals[-1].start, originals[-1].end), selected[-1])
                self.assertNotEqual([(c.start, c.end) for c in originals], selected)
                self.assertEqual([start for _, start, _ in studio.voice_sync["schedule"][1:]],
                                 [start for start, _, _ in studio.voice_recording.boundaries[1:]])
                self.assertTrue(all(not c.highlight and not c.picture for c in originals))
                self.assertTrue(all(c.frames / movie.fps <= 5 for c in studio.clips))
                self.assertEqual(studio.validation_report()["violations"], [])
                self.assertTrue(19736 <= sum(c.frames for c in studio.clips if not c.movie_audio) <= 19738)
                self.assertEqual(len({c.shot for c in studio.clips}), len(studio.clips))
                out = root / "review.mp4"
                with patch("movie_review_studio.app.QFileDialog.getSaveFileName", return_value=(str(out), "")):
                    studio.export()
            exported = inspect(out)
            expected_duration = sum(clip.frames for clip in studio.clips) / movie.fps
            self.assertAlmostEqual(exported.duration, float(expected_duration), delta=1 / movie.fps)
            self.assertAlmostEqual(exported.duration, 847.949, delta=3 / movie.fps)
            raw_picture = ffmpeg("-i", str(out), "-an", "-vf", "scale=128:72,crop=128:1:0:4:exact=1",
                                  "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1", binary=True)
            picture = np.frombuffer(raw_picture, dtype=np.uint8).reshape(-1, 128, 3)
            ids = sum((picture[:, bit * 11 + 5, 0] > 128).astype(int) << bit for bit in range(11))
            normalized_frames = ffmpeg("-i", str(movie.path), "-an", "-vf", "crop=128:1:0:4:exact=1",
                                       "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1", binary=True)
            pixel_rows = np.frombuffer(normalized_frames, dtype=np.uint8).reshape(-1, 128, 3)
            source_ids = sum((pixel_rows[:, bit * 11 + 5, 0] > 128).astype(int) << bit for bit in range(11))
            np.testing.assert_array_equal(ids, [source_ids[frame] for entry in timeline_entries(studio.clips, movie.fps)
                                               for frame in range(entry.segment.start, entry.segment.end)])
            raw = ffmpeg("-i", str(out), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1", binary=True)
            signal = np.frombuffer(raw, dtype="<i2")
            with wave.open(str(studio.voice_recording.path), "rb") as dry, wave.open(str(studio.voice), "rb") as bed:
                for position, start, end in studio.voice_sync["schedule"]:
                    dry.setpos(start)
                    bed.setpos(position)
                    self.assertEqual(bed.readframes(end - start), dry.readframes(end - start))
            cursor = voiced_checks = 0
            fft_window = np.hanning(4000)
            for clip in studio.clips:
                seconds = float(cursor / movie.fps)
                if clip.movie_audio or clip.frames > movie.fps:
                    first = round((seconds + .25) * 8000)
                    spectrum = np.abs(np.fft.rfft(signal[first:first + 4000] * fft_window))
                    if clip.movie_audio:
                        source_hz = 330 + 37 * ((clip.start // 119) % 11)
                        self.assertLessEqual(abs(np.argmax(spectrum) * 2 - source_hz), 2)
                        self.assertLess(spectrum[550], spectrum.max() * .03)
                    elif spectrum[550] > 10000:
                        voiced_checks += 1
                        for hz in range(330, 701, 37):
                            self.assertLess(max(spectrum[hz // 2 - 1:hz // 2 + 2]), max(spectrum[550] * .05, 2500))
                cursor += clip.frames
            self.assertGreater(voiced_checks, 100)
            studio.close()
        application.processEvents()
