from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from uuid import uuid4
import json
import os

from movie_review_studio import local_ai, planning
from movie_review_studio.media import identity, source_cache_key, source_fingerprint


class SourceIsolationTests(TestCase):
    def test_source_binding_preserves_old_key_and_detects_stat_collision(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            a, b = cache / "first.mp4", cache / "second.mp4"
            a.write_bytes(b"mono")
            b.write_bytes(b"rgb!")
            before = a.stat()
            key = source_cache_key(a, cache)
            self.assertEqual(key, identity(a))
            self.assertNotEqual(source_cache_key(b, cache), key)
            original = source_fingerprint(a)
            a.write_bytes(b"rgb!")
            os.utime(a, ns=(before.st_atime_ns, before.st_mtime_ns))
            if identity(a) == key:
                self.assertNotEqual(source_cache_key(a, cache), key)
            self.assertNotEqual(source_fingerprint(a), original)

    def test_stale_wrong_project_and_wrong_media_reports_are_ignored(self):
        from movie_review_studio.app import Studio

        with TemporaryDirectory() as directory:
            cache = Path(directory)
            a, b = cache / "first.mp4", cache / "second.mp4"
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            project, other = uuid4().hex, uuid4().hex
            current = SimpleNamespace(cache=cache, movie=SimpleNamespace(path=a), project_id=project)
            old = cache / f"ai-planning-{identity(a)}.txt"
            old.write_text("older report without a source header")
            stale = cache / f"ai-planning-{project}-99.jsonl"
            valid = cache / f"ai-planning-{project}-01.jsonl"
            foreign = cache / f"ai-planning-{other}-99.jsonl"
            for path, media, identifier in ((stale, b, project), (valid, a, project), (foreign, a, other)):
                planning.record(path, source_sha256=source_fingerprint(media), project_id=identifier, diagnostic_schema=1)
            self.assertEqual(Studio.current_ai_report(current), valid)
            self.assertIn("timestamp_utc", json.loads(valid.read_text()))
            current.movie.path = b
            current.project_id = other
            self.assertIsNone(Studio.current_ai_report(current))
            current.movie.path = a
            current.project_id = project
            self.assertEqual(Studio.current_ai_report(current), valid)

    def test_repeated_visual_response_and_misbound_record_are_rejected(self):
        with self.assertRaisesRegex(local_ai.ObservationError, "repeated"):
            local_ai.normalize_observation("Urns of water are visible. " * 5)
        self.assertEqual(planning.visual_text(["The subtitles say the film is about a website."]), "")
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            media = cache / "movie.mp4"
            media.write_bytes(b"fixture")
            clip = SimpleNamespace(start=0, end=10)
            batch = local_ai.VisionBatch(SimpleNamespace(path=media, fps=10), SimpleNamespace(candidates=[clip]),
                                         cache, "moondream", "fixture")
            observation = dict(source_in=0, source_out=1, timestamp=.5, description="A person stands at a door.")
            target = batch.observation_path(clip)
            target.write_text(json.dumps(dict(observation, source_key="wrong")))
            self.assertEqual(batch.cached_observations(), {})
            target.write_text(json.dumps(observation))
            self.assertEqual(batch.cached_observations(), {0: observation})
