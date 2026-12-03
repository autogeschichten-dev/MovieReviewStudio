"""Prepare frame-addressable working media for sources with variable timestamps."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from queue import Empty, Queue
from statistics import median
from threading import Thread
import subprocess
import sys
import tempfile

from .media import (Cancelled, VariableFrameTiming, cancellation, frame_clock, frame_timestamps,
                    identity, inspect, invoke, tool_path)


def working_rate(nominal, timestamps):
    gaps = [right - left for left, right in zip(timestamps, timestamps[1:]) if right > left]
    if not gaps:
        if nominal:
            return nominal
        raise ValueError("Could not infer a usable frame rate from the source timestamps.")
    typical = median(gaps)
    # Some containers advertise the smallest timestamp tick as their frame rate.
    # Keep a plausible declared cadence if real timestamps use it, including skipped frames.
    nearest = min((Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001),
                   *(Fraction(rate) for rate in (15, 24, 25, 30, 48, 50, 60, 90, 120))),
                  key=lambda rate: abs(float(1 / rate) - typical))
    if nominal:
        interval = float(1 / nominal)
        if abs(interval - typical) <= .002 or (
                sum(abs(gap - interval) <= .002 for gap in gaps) >= len(gaps) / 3
                and sum(abs(gap / interval - round(gap / interval)) <= .05 for gap in gaps) >= .9 * len(gaps)):
            return nominal
    if abs(float(1 / nearest) - typical) <= .002:
        return nearest
    measured = Fraction(1 / typical).limit_denominator(1001)
    if 1 <= measured <= 120:
        return measured
    if nominal:
        return nominal
    raise ValueError("The movie needs a supported video frame rate between 1 and 120 FPS.")


def transcode(source, destination, fps, encoder, audio_codec, progress):
    options = (["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "18", "-b:v", "0"]
               if encoder == "h264_nvenc" else ["-preset", "fast", "-crf", "17"])
    command = [tool_path("ffmpeg"), "-nostdin", "-v", "error", "-y", "-filter_threads", "2",
               "-progress", "pipe:1", "-nostats", "-copyts", "-start_at_zero", "-i", str(source.path),
               "-map", "0:v:0", "-map", "0:a?", "-vf", f"fps={fps}:eof_action=pass", "-fps_mode", "cfr",
               "-c:v", encoder, *options, "-g", str(round(fps * 2)), "-c:a", audio_codec,
               "-movflags", "+faststart", str(destination)]
    stop = cancellation.get()
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    progress("Normalizing source · 0%")
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, creationflags=flags) as process:
        messages = Queue()

        def read():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)

        reader = Thread(target=read, daemon=True)
        reader.start()
        reported = 0
        try:
            while True:
                if stop is not None and stop.is_set():
                    raise Cancelled()
                try:
                    line = messages.get(timeout=.25)
                except Empty:
                    continue
                if line is None:
                    break
                if line.startswith(b"out_time_us="):
                    value = line.partition(b"=")[2].strip()
                    if value.lstrip(b"-").isdigit() and source.duration > 0:
                        percent = min(99, int(int(value) / 10000 / source.duration))
                        if percent > reported:
                            progress(f"Normalizing source · {percent}%")
                            reported = percent
            if process.wait():
                errors.seek(0)
                message = errors.read().decode("utf-8", "replace").strip()
                raise RuntimeError(message if message else f"{encoder} could not normalize the movie.")
        finally:
            if process.poll() is None:
                process.kill()
            reader.join()
    progress("Normalizing source · 100%")


def prepare_movie(path: Path, cache: Path, progress):
    """Keep CFR sources unchanged and cache a separate, validated working copy for VFR."""
    source = inspect(path, allow_untimed=True)
    from .media import source_cache_key
    original_key = identity(path)
    source_key = source_cache_key(path, cache) if cache.is_dir() else original_key
    destination = cache / f"normalized-cfr-v1-{source_key}.mov"

    def checked(candidate):
        result = inspect(candidate)
        frame_clock(result)
        if ((result.width, result.height, result.sar, result.has_audio) !=
                (source.width, source.height, source.sar, source.has_audio)
                or abs(result.duration - source.duration) > max(.10, 2 / float(result.fps))
                or abs(result.offset - source.offset) > max(.05, 1 / float(result.fps))):
            raise ValueError("The working copy changed the source geometry, duration, or audio alignment.")
        if identity(path) != original_key or source_cache_key(path, cache) != source_key:
            raise ValueError("The original movie changed during import. Import it again.")
        return replace(result, original_path=path)

    if destination.is_file():
        progress("Validating cached CFR working copy…")
        try:
            return checked(destination)
        except (RuntimeError, ValueError):
            progress("The cached working copy needs to be regenerated…")

    progress("Checking source frame timestamps…")
    timestamps = frame_timestamps(path)
    if source.fps:
        try:
            frame_clock(source, timestamps)
        except VariableFrameTiming:
            pass
        else:
            if identity(path) != original_key or (cache.is_dir() and source_cache_key(path, cache) != source_key):
                raise ValueError("The original movie changed during import. Import it again.")
            return source
    fps = working_rate(source.fps, timestamps)

    encoders = invoke(["ffmpeg", "-hide_banner", "-encoders"])
    cache.mkdir(parents=True, exist_ok=True)
    source_key = source_cache_key(path, cache)
    destination = cache / f"normalized-cfr-v1-{source_key}.mov"
    with tempfile.TemporaryDirectory(prefix="normalize-", dir=cache) as folder:
        pending = Path(folder) / "working.mov"

        def encode(encoder, audio_codec="copy"):
            progress(f"Preparing {fps} FPS working copy with {encoder}…")
            transcode(source, pending, fps, encoder, audio_codec, progress)
            progress("Validating the CFR working copy…")
            result = checked(pending)
            if result.fps != fps:
                raise ValueError("The converted movie does not have the requested frame rate.")
            return result

        result = None
        if "h264_nvenc" in encoders:
            try:
                result = encode("h264_nvenc")
            except (RuntimeError, ValueError):
                progress("NVIDIA encoding unavailable or unsuitable. Switching to CPU…")
        if result is None:
            try:
                result = encode("libx264")
            except RuntimeError as error:
                if not source.has_audio or "codec" not in str(error).lower():
                    raise
                progress("Copying this audio codec was unsupported. Using lossless audio…")
                result = encode("libx264", "alac")
        pending.replace(destination)
    return replace(result, path=destination)
