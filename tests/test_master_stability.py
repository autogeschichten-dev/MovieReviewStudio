from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import os
import shutil
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from movie_review_studio import analysis, credentials, export_footage, image_providers, imported_narration, local_ai
from movie_review_studio.media import ffmpeg, inspect
from movie_review_studio.model import Clip
from movie_review_studio.session_diagnostics import redact


class StabilityTests(TestCase):
    def test_real_loopback_service_can_stop_and_reconnect(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                payload = ({"version": "fixture"} if self.path == "/api/version" else
                           {"models": [{"name": "moondream:latest", "digest": "fixture"}]})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
            def log_message(self, *_):
                pass

        def serve(server):
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            return worker

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        with patch.object(local_ai, "endpoint", return_value=f"http://127.0.0.1:{port}"):
            for attempt in range(2):
                thread = serve(server)
                try:
                    self.assertIn("moondream:latest", local_ai.discover()[1])
                    with patch.object(local_ai.subprocess, "Popen") as start:
                        self.assertEqual(local_ai.start_server()[0], "fixture")
                        start.assert_not_called()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()
                with self.assertRaises(local_ai.OllamaRefused):
                    local_ai.discover()
                if not attempt:
                    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def test_narration_txt_uses_original_cue_timestamps(self):
        aligned = imported_narration.align_commentary("The tractor enters a quiet field.\n\nA storm moves closer.", [
            dict(start=1, end=6, text="The tractor enters a quiet field."),
            dict(start=9, end=12, text="A storm moves closer."),
        ])
        self.assertEqual([(cue["start"], cue["end"]) for cue in aligned], [(1, 6), (9, 12)])

    def test_rational_json_and_redaction(self):
        with TemporaryDirectory() as directory:
            saved = Path(directory, "timing.json")
            analysis.atomic_json(saved, {"fps": Fraction(24000, 1001)})
            self.assertEqual(json.loads(saved.read_text())["fps"], {"numerator": 24000, "denominator": 1001})
        self.assertNotIn("sentinel", redact("https://example.org/?api_key=sentinel Authorization: Bearer sentinel"))

    def test_read_token_stays_in_authorization_header(self):
        with patch.object(image_providers, "fetch", return_value=b'{"images":{}}') as request:
            image_providers.tmdb_connection("", "fixture-token")
        self.assertNotIn("fixture-token", request.call_args.args[0])
        self.assertEqual(request.call_args.kwargs["bearer"], "fixture-token")
        with self.assertRaisesRegex(ValueError, "Read Access Token"):
            image_providers.tmdb_connection("eyJtoken")

    @skipUnless(os.name == "nt", "DPAPI is available on Windows")
    def test_windows_credentials_migrate_plaintext_to_dpapi(self):
        from PySide6.QtCore import QSettings
        with TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "isolated.ini"), QSettings.Format.IniFormat)
            settings.setValue("production/tmdb_key", "test-credential")
            with patch.object(credentials, "settings", return_value=settings):
                self.assertEqual(credentials.load("tmdb_key"), "test-credential")
                self.assertFalse(settings.contains("production/tmdb_key"))
                self.assertNotIn("test-credential", settings.value("production/tmdb_key_protected", "", str))
                self.assertEqual(credentials.load("tmdb_key"), "test-credential")


@skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class OpeningRecoveryTests(TestCase):
    def test_cinematic_fractional_source_recovers_a_rejected_opening(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scope.mp4"
            fps = Fraction(24000, 1001)
            ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=640x216:r={fps}:d=66",
                   "-vf", "hue=s=0,scale=1280:432,pad=1280:544:0:56:black",
                   "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", str(source))
            movie = inspect(source)
            self.assertEqual((movie.width, movie.height, movie.fps), (1280, 544, fps))
            clips = [Clip(i, i + 119, 1., (), (), (), shot=i) for i in (0, 245, 490, 735, 980, 1225)]
            clips[0] = Clip(0, 18, 1., (), (), (), shot=0)
            clips[1] = Clip(245, 269, 1., (), (), (), shot=245)
            scan = analysis.Analysis(1582, 0, clips, rejected=(
                {"start": 0, "end": 18, "classification": "BLACK_FRAME"},))
            records = []
            rebuilt = export_footage.recover_opening(movie, scan, [*clips[:3], clips[-1]], 5,
                                                       lambda _: None, record=lambda **row: records.append(row))
            self.assertNotIn(clips[0], rebuilt)
            self.assertEqual(rebuilt[-1], clips[-1])
            self.assertEqual(sum(c.frames for c in rebuilt[:3]), 357)
            self.assertTrue(any(row.get("reason") == "BLACK_FRAME" for row in records))
            self.assertTrue(any(row.get("active_picture", [0, 0])[1] > 0 for row in records))
