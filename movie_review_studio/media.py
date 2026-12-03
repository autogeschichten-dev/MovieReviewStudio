"""FFmpeg integration and media identity."""
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import logging
import subprocess
import sys


class Cancelled(Exception):
    pass


cancellation = ContextVar("media_cancellation", default=None)


@dataclass(frozen=True)
class Media:
    path: Path
    width: int
    height: int
    fps: Fraction
    duration: float
    has_audio: bool
    offset: float
    sar: Fraction = Fraction(1)
    original_path: Path | None = None


def tool_path(name: str) -> str:
    if getattr(sys, "frozen", False):
        return str(Path(sys._MEIPASS) / "ffmpeg-bin" / f"{name}.exe")
    return name


def invoke(args: list[str], *, binary: bool = False, diagnostics: bool = False):
    command = [tool_path(args[0]), *args[1:]]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    stop = cancellation.get()
    if stop is None:
        result = subprocess.run(command, capture_output=True, creationflags=flags)
        stdout, stderr, code = result.stdout, result.stderr, result.returncode
    else:
        if stop.is_set():
            raise Cancelled()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags) as process:
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=.25)
                    code = process.returncode
                    break
                except subprocess.TimeoutExpired:
                    if stop.is_set():
                        process.kill()
                        process.communicate()
                        raise Cancelled()
    if code:
        message = stderr.decode("utf-8", "replace").strip()
        logging.error("%s failed: %s", args[0], message)
        error = RuntimeError(message.splitlines()[-1] if message else f"{args[0]} exited with {code}.")
        error.media_details = message
        raise error
    data = stderr if diagnostics else stdout
    return data if binary else data.decode("utf-8", "replace")


def inspect(path: Path, *, video: bool = True, allow_untimed=False) -> Media:
    data = json.loads(invoke(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
    fmt = data["format"]
    has_audio = any(stream["codec_type"] == "audio" for stream in data["streams"])
    if not video:
        if not has_audio:
            raise ValueError("The file contains no audio stream.")
        return Media(path, 0, 0, Fraction(0), float(fmt.get("duration", 0)), True, 0)
    stream = next((item for item in data["streams"]
                   if item["codec_type"] == "video" and not item.get("disposition", {}).get("attached_pic")), None)
    if stream is None or stream != next(item for item in data["streams"] if item["codec_type"] == "video"):
        raise ValueError("The first video stream must contain the movie.")
    if any(item.get("rotation", 0) for item in stream.get("side_data_list", [])):
        raise ValueError("Rotate the source into its display orientation before importing.")
    for reported in (stream.get("r_frame_rate"), stream.get("avg_frame_rate")):
        try:
            fps = Fraction(reported)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if 1 <= fps <= 120:
            break
    else:
        if not allow_untimed:
            raise ValueError("The movie needs a supported video frame rate between 1 and 120 FPS.")
        fps = Fraction(0)
    offset = float(stream.get("start_time", 0)) - float(fmt.get("start_time", 0))
    duration = float(stream.get("duration", fmt.get("duration", 0)))
    sar = stream.get("sample_aspect_ratio", "1:1")
    return Media(path, stream["width"], stream["height"], fps, duration, has_audio, offset,
                 Fraction(sar.replace(":", "/")) if sar not in ("N/A", "0:1") else Fraction(1))


def identity(path: Path) -> str:
    stat = path.stat()
    return hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()


@lru_cache(maxsize=16)
def _content_sha256(path, size, modified, changed):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            stop = cancellation.get()
            if stop is not None and stop.is_set():
                raise Cancelled()
            digest.update(block)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (size, modified, changed):
        raise ValueError("The source media changed while its fingerprint was being verified.")
    return digest.hexdigest()


def source_fingerprint(path):
    path = path.resolve()
    stat = path.stat()
    # Windows creation time does not reliably track in-place changes.
    digest = _content_sha256.__wrapped__ if sys.platform == "win32" else _content_sha256
    return digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def source_cache_key(path, cache):
    """Bind the existing path-based cache namespace to verified file content."""
    from .analysis import atomic_json

    legacy = identity(path)
    fingerprint = source_fingerprint(path)
    marker = cache / f"source-fingerprint-{legacy}.json"
    try:
        bound = json.loads(marker.read_text(encoding="ascii"))
    except FileNotFoundError:
        atomic_json(marker, {"schema": 1, "sha256": fingerprint})
        return legacy
    except (OSError, ValueError):
        bound = None
    if bound == {"schema": 1, "sha256": fingerprint}:
        return legacy
    return hashlib.sha256(f"source-v1:{legacy}:{fingerprint}".encode()).hexdigest()


class VariableFrameTiming(ValueError):
    pass


def frame_timestamps(path: Path) -> list[float]:
    output = invoke(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                     "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)])
    values = [line.split(",", 1)[0] for line in output.splitlines()]
    timestamps = [float(value) for value in values if value and value != "N/A"]
    if not timestamps:
        raise ValueError("The movie has no timestamped frames.")
    return timestamps


def frame_clock(media: Media, timestamps=None) -> tuple[int, float]:
    timestamps = frame_timestamps(media.path) if timestamps is None else timestamps
    origin = timestamps[0]
    tolerance = min(0.002, 0.2 / float(media.fps))
    for index, timestamp in enumerate(timestamps):
        if abs(timestamp - origin - float(index / media.fps)) > tolerance:
            raise VariableFrameTiming("The movie uses variable frame timing.")
    return len(timestamps), origin


def ffmpeg(*args: str, binary: bool = False):
    return invoke(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-filter_threads", "2", "-filter_complex_threads", "2", *args], binary=binary)


def seconds(value) -> str:
    return f"{float(value):.9f}"


def video_seek(media: Media, frame: int) -> list[str]:
    # Seek into the gap before the requested frame to avoid timestamp rounding.
    start = max(0, media.offset + float(Fraction(2 * frame - 1, 2) / media.fps))
    return ["-ss", seconds(start), "-threads", "2", "-i", str(media.path)]
