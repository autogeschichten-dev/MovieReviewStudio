from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zipfile import ZipFile
from types import SimpleNamespace
import os
import subprocess

from movie_review_studio import commentary, editorial, narration
from movie_review_studio.media import ffmpeg


class CommentaryTests(TestCase):
    def test_unicode_word_document_and_unmatched_text(self):
        text = "Émilie visits Tokyo. Missing sentence."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "review.txt").write_text("\ufeff" + text, encoding="utf-8")
            docx = root / "review.docx"
            with ZipFile(docx, "w") as archive:
                archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                                 'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
                                 + text + '</w:t></w:r></w:p></w:body></w:document>')
            self.assertEqual(commentary.read_document(docx), commentary.read_document(root / "review.txt"))
            cues, missing = commentary.align(text, [
                dict(text="Émilie", start=.1, end=.3), dict(text="visits", start=.3, end=.6),
                dict(text="Tokyo", start=.7, end=1.1)])
            self.assertEqual(cues, [dict(start=.1, end=1.1, text="Émilie visits Tokyo.")])
            self.assertEqual(missing, ["Missing sentence."])
            commentary.write_captions(root, cues)
            for suffix in ("srt", "vtt"):
                path = next(root.glob(f"*.{suffix}"))
                self.assertEqual(narration.parse_captions(path.read_text(encoding="utf-8")), cues)

    def test_part_offsets_account_for_removed_head_and_inserted_pauses(self):
        rate = narration.RATE
        recording = narration.Recording(Path("merged.wav"), 15 * rate,
                                        ((0, rate, 4 * rate), (5 * rate, rate, 4 * rate),
                                         (10 * rate, rate, 4 * rate)))
        paths = [SimpleNamespace(path=Path(f"part-{index}.wav")) for index in range(3)]
        speech = dict(cues=[dict(start=2., end=3., text="Picture first.")], tokens=[
            dict(start=2., end=2.5, text="Picture"), dict(start=2.5, end=3., text="first.")])
        with patch.object(commentary, "recognize", return_value=speech):
            cues, missing = commentary.timing(recording, paths, ["Picture first."] * 3, [], None,
                                               Path("."), lambda _: None)
        self.assertEqual([(cue["start"], cue["end"]) for cue in cues], [(1, 2), (6, 7), (11, 12)])
        self.assertFalse(missing)
        self.assertEqual(commentary.read_preview("1.0 | 2.0 | Picture first.\n| | Later", recording),
                         (cues[:1], ["Later"]))

    def test_private_placement_does_not_change_publication_validation(self):
        from movie_review_studio.model import Clip
        clips = [Clip(i, i + 3, 1., (), (), (), shot=i) for i in (0, 20, 40, 60)]
        config = dict(enabled=True, movie_rights="unknown")
        editorial.plan(clips, 1, {}, config, [], 5)
        from movie_review_studio.app import publication_note
        self.assertIn("documentation unresolved for movie", publication_note(config, None))
        asset = dict(status="authorized", note="Written permission", license="Rights holder authorization required")
        self.assertEqual(editorial.normalize_rights(asset)["license"], "See documented usage basis")


@skipUnless(os.getenv("MRS_REAL_SPEECH_MODEL"), "Set a local faster-whisper base.en model directory")
class CPURecognitionTests(TestCase):
    def test_three_spoken_files_with_no_ollama(self):
        import shutil
        sentences = ["The train crosses the countryside.", "Richard Farnsworth sits by the window.",
                     "The road leads home through the forest."]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "speech-models" / "base.en"
            shutil.copytree(os.environ["MRS_REAL_SPEECH_MODEL"], model, ignore=shutil.ignore_patterns(".cache"))
            parts = []
            for index, sentence in enumerate(sentences):
                wav = root / f"part-{index}.wav"
                if os.name == "nt":
                    script = ("Add-Type -AssemblyName System.Speech; "
                              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                              f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{sentence}'); $s.Dispose()")
                    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
                else:
                    ffmpeg("-f", "lavfi", "-i", f"flite=text='{sentence}':voice=slt", str(wav))
                parts.append(narration.read_part(wav, root, print))
            recording = narration.merge(parts, 500, True, root, print)
            text = " ".join(sentences)
            with patch("movie_review_studio.local_ai.request", side_effect=AssertionError("Ollama must be independent")):
                cues, missing = commentary.timing(recording, parts, [text], [], None, root, print)
            self.assertEqual([row["text"] for row in cues], sentences)
            self.assertFalse(missing)
            for cue, (start, _, length) in zip(cues, recording.boundaries):
                self.assertGreaterEqual(cue["start"], start / narration.RATE)
                self.assertLessEqual(cue["end"], (start + length) / narration.RATE)
            with patch("faster_whisper.WhisperModel", side_effect=AssertionError("Cached timing should be reused")):
                self.assertEqual(commentary.timing(recording, parts, sentences, [], None, root, print), (cues, []))
