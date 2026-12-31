"""Exact-range video rendering and highlight-aware audio assembly."""
from dataclasses import dataclass, replace
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import math
import shutil
import tempfile
import wave

from .analysis import Analysis
from .media import Media, ffmpeg, identity, invoke, seconds, video_seek
from .model import DEFAULT_SOURCE_GAP, Clip, MAX_CLIP_SECONDS, timeline_entries, validate
from .model import has_picture_gap
from .render_clock import RATE, RenderClock, sample_at, verify_output

VERSION = "render-9"
QUALITY = {
    "Standard": (21, "fast", "p5"),
    "High Quality": (17, "medium", "p6"),
    "Maximum Quality": (14, "slow", "p7"),
}
DEFAULT_QUALITY = "High Quality"
MUSIC_TRIM = 10 ** (-2 / 20)


def encoding_options(quality, hardware):
    crf, preset, nvenc = QUALITY[quality]
    if hardware:
        return ("-c:v", "h264_nvenc", "-preset", nvenc, "-tune", "hq",
                "-rc", "vbr", "-cq", str(crf), "-b:v", "0")
    return ("-c:v", "libx264", "-threads", "3", "-preset", preset, "-crf", str(crf))


def nvenc_available(width, height, fps, options):
    try:
        ffmpeg("-f", "lavfi", "-i", f"color=s={width}x{height}:r={fps}",
               "-frames:v", "2", *options, "-pix_fmt", "yuv420p", "-f", "null", "-")
    except (OSError, RuntimeError):
        return False
    return True


@dataclass(frozen=True)
class Mix:
    original: float = 1.0
    voice: float = .92
    music: float = .24


def dimensions(movie: Media, preview: bool) -> tuple[int, int]:
    if not preview:
        return 1920, 1080
    width, height = 640, 360
    ratio = Fraction(movie.width, movie.height) * movie.sar
    if ratio > Fraction(width, height):
        return width, max(2, round(width / ratio / 2) * 2)
    return max(2, round(height * ratio / 2) * 2), height


def render_clip(movie: Media, clip: Clip, destination: Path, preview: bool, *, fade=False, lossless=False):
    if not 0 < clip.frames / movie.fps <= MAX_CLIP_SECONDS:
        raise ValueError("Each video segment must be at most 5 seconds.")
    width, height = dimensions(movie, preview)
    ratio = Fraction(movie.width, movie.height) * movie.sar
    picture_w = min(width, max(2, round(height * ratio / 2) * 2))
    picture_h = min(height, max(2, round(width / ratio / 2) * 2))
    fade_frames = min(clip.frames - 1, round(movie.fps))
    fading = f",fade=t=out:s={clip.frames - fade_frames - 1}:n={fade_frames}" if fade and fade_frames else ""
    ffmpeg(*video_seek(movie, clip.start), "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", f"scale={picture_w}:{picture_h}:flags=lanczos,setsar=1,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setpts=N*{movie.fps.denominator}/{movie.fps.numerator}/TB{fading}",
           "-frames:v", str(clip.frames), "-r", str(movie.fps), "-fps_mode", "cfr",
           "-c:v", "libx264", "-threads", "3", "-preset", "ultrafast" if preview else "fast",
           "-crf", "0" if lossless else "25" if preview else "17", "-pix_fmt", "yuv420p",
           # Independently encoded clips need identical decode/display order at every join.
           "-bf", "0",
           "-video_track_timescale", str(movie.fps.numerator), str(destination))
    frames = invoke(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=nb_frames", "-of", "csv=p=0", str(destination)]).strip()
    if frames != str(clip.frames):
        raise RuntimeError(f"Expected {clip.frames} frames at source frame {clip.start}, got {frames}.")


def frame_selection(indices):
    """Keep FFmpeg's expression depth logarithmic for production-length edits."""
    if len(indices) == 1:
        return f"eq(n\\,{indices[0]})"
    middle = len(indices) // 2
    return f"({frame_selection(indices[:middle])}+{frame_selection(indices[middle:])})"


def verify_stills(path, samples, graphic, layout, overlay_start, overlay_frames):
    """Compare each image's first, middle and last decoded frames with its source animation."""
    import numpy as np

    def decode(source, indices):
        selected = frame_selection(indices)
        pixels = ffmpeg("-i", str(source), "-an", "-vf", f"select={selected},scale=96:54",
                        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo",
                        "-threads", "1", "pipe:1", binary=True)
        if len(pixels) != len(indices) * 96 * 54 * 3:
            raise ValueError("The decoder could not verify the scheduled image frames.")
        return np.frombuffer(pixels, np.uint8).reshape(-1, 54, 96, 3).astype(np.int16)

    offsets = [[0, still.frames // 2, still.frames - 1] for still, _ in samples]
    global_frames = [still.position + frame for (still, _), indices in zip(samples, offsets) for frame in indices]
    decoded = decode(path, global_frames)
    result = []
    for index, ((still, part), indices) in enumerate(zip(samples, offsets)):
        expected = decode(part, indices)
        errors = []
        for local, frame in enumerate(indices):
            actual = decoded[index * 3 + local]
            difference = np.abs(actual - expected[local])
            mask = np.ones((54, 96), dtype=bool)
            if graphic and overlay_start <= still.position + frame < overlay_start + overlay_frames:
                x0, x1 = int(graphic.x * 96 / layout[0]) - 4, int((graphic.x + graphic.w) * 96 / layout[0]) + 5
                y0, y1 = int(graphic.y * 54 / layout[1]) - 4, int((graphic.y + graphic.h) * 54 / layout[1]) + 5
                mask[max(0, y0):y1, max(0, x0):x1] = False
            errors.append(float(difference[mask].mean()))
        if max(errors) > 14:
            raise ValueError(f"Decoded image at frame {still.position} differs from its scheduled animation.")
        result.append({"start_frame": still.position, "frames": still.frames, "sample_offsets": indices,
                       "max_pixel_error": max(errors), "motion": still.motion})
    return result


def render_still(movie, still, destination, preview, *, lossless=False):
    from PySide6.QtGui import QImage, QImageReader
    from .editorial import subject_anchor

    reader = QImageReader(still.path)
    reader.setAutoTransform(True)
    picture = reader.read().convertToFormat(QImage.Format.Format_RGBA8888)
    if picture.isNull():
        raise ValueError(f"Cannot decode image {Path(still.path).name}: {reader.errorString()}")
    width, height = dimensions(movie, preview)
    anchor_x, anchor_y = subject_anchor(still.path)
    # Oversample the canvas so that subpixel movement survives zoompan's integer crop.
    ease = f"(0.5-0.5*cos(PI*on/{max(1, still.frames - 1)}))"
    zoom, x, y = {
        "Push in": (f"1+0.10*{ease}", f"{anchor_x:.4f}", f"{anchor_y:.4f}"),
        "Pull out": (f"1.10-0.10*{ease}", f"{anchor_x:.4f}", f"{anchor_y:.4f}"),
        "Pan across": ("1.10", f"({anchor_x:.4f}-0.2)+0.4*{ease}", f"{anchor_y:.4f}"),
        "Tilt up": ("1.10", f"{anchor_x:.4f}", f"({anchor_y:.4f}+0.2)-0.4*{ease}"),
    }.get(still.motion, ("1.06", "0.5", "0.48"))
    filters = (
        f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width * 2}:{height * 2}:(iw-ow)*{anchor_x:.4f}:(ih-oh)*{anchor_y:.4f},setsar=1,"
        f"zoompan=z='{zoom}':x='(iw-iw/zoom)*({x})':y='(ih-ih/zoom)*({y})':"
        f"d={still.frames}:s={width}x{height}:fps={movie.fps},format=yuv420p"
    )
    # The bundled media build has no PNG decoder. Feed the Qt-decoded frame
    # on the same raw RGBA input path already used by the film graphic.
    rgba = destination.with_suffix(".rgba")
    try:
        with rgba.open("wb") as stream:
            stream.write(picture.constBits())
        ffmpeg("-f", "rawvideo", "-pixel_format", "rgba",
               "-video_size", f"{picture.width()}x{picture.height()}", "-framerate", str(movie.fps),
               "-i", str(rgba), "-map", "0:v:0", "-an", "-vf", filters, "-frames:v", str(still.frames),
               "-c:v", "libx264", "-threads", "3", "-preset", "ultrafast" if preview else "fast",
               "-crf", "0" if lossless else "25" if preview else "17", "-bf", "0",
               "-video_track_timescale", str(movie.fps.numerator), str(destination))
    finally:
        rgba.unlink(missing_ok=True)
    count = invoke(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_frames", "-of", "csv=p=0", str(destination)]).strip()
    if count != str(still.frames):
        raise ValueError(f"Image animation produced {count} frames instead of {still.frames}.")


def audio_spans(clips: list[Clip]) -> list[tuple[bool, int, int]]:
    spans = []
    cursor = 0
    for clip in clips:
        end = cursor + clip.frames
        if spans and not clip.movie_audio and not spans[-1][0]:
            spans[-1] = (False, spans[-1][1], end)
        else:
            spans.append((clip.movie_audio, cursor, end))
        cursor = end
    return spans


def audio_track(movie: Media, clips: list[Clip], voice: Path | None, music: Path | None, folder: Path, mix: Mix | None = None, progress=lambda _: None, *, managed_voice=False, isolated_native=False, final=False) -> Path:
    def samples(frame):
        return sample_at(frame, movie.fps)

    # Normalize narration and one cycle of music for sample-accurate seeking.
    inputs = {}
    for name, path in (("voice", voice), ("music", music)):
        if path:
            normalized = folder / f"{name}.wav"
            ffmpeg("-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(RATE), str(normalized))
            with wave.open(str(normalized), "rb") as source:
                if source.getnframes() == 0:
                    raise ValueError(f"The {name} track contains no audio samples.")
                inputs[name] = normalized, source.getnframes()
    originals = iter(clip for clip in clips if clip.movie_audio)
    bed_cursor = 0
    output = folder / "audio.wav"
    spans = audio_spans(clips)
    required = sum(samples(end) - samples(start) for original, start, end in spans if not original)
    if managed_voice and ("voice" not in inputs or inputs["voice"][1] != required):
        raise ValueError("The synchronized narration does not match this edit. Run Merge & Synchronize again.")
    if final and "voice" in inputs and inputs["voice"][1] > required:
        raise ValueError(f"Narration needs {inputs['voice'][1] / RATE:.3f} s but only {required / RATE:.3f} s "
                         "of narrated picture is available. Synchronize or adjust the duration.")
    with wave.open(str(output), "wb") as result:
        result.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        for index, (highlight, start, end) in enumerate(spans):
            progress(f"Mixing audio region {index + 1} of {len(spans)}…")
            count = samples(end) - samples(start)
            target = folder / "span.wav"
            limit = f"apad=whole_len={count},atrim=end_sample={count}"
            if highlight:
                clip = next(originals)
                timestamp = max(0, movie.offset + float(clip.start / movie.fps))
                fade = min(round(.012 * RATE), count // 2)
                edges = f"afade=t=in:ss=0:ns={fade},afade=t=out:ss={count - fade}:ns={fade}"
                # Decode the native source interval once, then fit the output sample clock.
                original = f"aresample={RATE}:first_pts=0,{limit},{edges}"
                args = ["-ss", seconds(timestamp), "-t", seconds(clip.frames / movie.fps), "-i", str(movie.path)]
                if mix and "music" in inputs and clip.role != "Ending" and not (isolated_native and clip.original):
                    path, length = inputs["music"]
                    args += ["-stream_loop", "-1", "-ss", seconds(Fraction(samples(start) % length, RATE)),
                             "-i", str(path)]
                    filters = (f"[0:a:0]{original},volume={mix.original}[dialogue];"
                               f"[1:a:0]{limit},{edges},volume={mix.music * MUSIC_TRIM * .18}[music];"
                               "[dialogue][music]amix=inputs=2:normalize=0,alimiter=limit=0.98:level=false:latency=true[mix]")
                    ffmpeg(*args, "-filter_complex", filters, "-map", "[mix]", "-ac", "2", "-ar", str(RATE), str(target))
                else:
                    gain = mix.original if mix else 1
                    ffmpeg(*args, "-map", "0:a:0", "-vn", "-af", f"{original},volume={gain}",
                           "-ac", "2", "-ar", str(RATE), str(target))
            else:
                args = []
                filters = []
                fade = min(RATE // 4, count // 2)
                for name, (path, length) in inputs.items():
                    if name == "voice" and bed_cursor >= length:
                        continue
                    offset = bed_cursor if name == "voice" else (samples(start) if mix else bed_cursor) % length
                    if name == "music":
                        args += ["-stream_loop", "-1"]
                    args += ["-ss", seconds(Fraction(offset, RATE)), "-i", str(path)]
                    fade_ins = f",afade=t=in:ss=0:ns={fade}" if index else ""
                    fade_outs = f",afade=t=out:ss={count - fade}:ns={fade}" if index < len(spans) - 1 else ""
                    if name == "voice" and managed_voice:
                        fade_ins = fade_outs = ""
                    gain = "0.92" if name == "voice" else "0.16"
                    if mix:
                        gain = mix.voice if name == "voice" else mix.music * MUSIC_TRIM
                        if name == "music":
                            narration_samples = min(count, max(0, inputs.get("voice", (None, 0))[1] - bed_cursor))
                            if narration_samples:
                                gain = f"'if(lt(t,{narration_samples / RATE}),{gain * .5},{gain})':eval=frame"
                    filters.append(f"[{len(filters)}:a]{limit},volume={gain}{fade_ins}{fade_outs}[{name}]")
                labels = "".join(f"[{name}]" for name in inputs if any(item.endswith(f"[{name}]") for item in filters))
                if filters:
                    limiter = ",alimiter=limit=0.98:level=false:latency=true" if mix else ""
                    filters.append(f"{labels}amix=inputs={len(filters)}:normalize=0{limiter}[mix]")
                    ffmpeg(*args, "-filter_complex", ";".join(filters), "-map", "[mix]",
                           "-ac", "2", "-ar", str(RATE), str(target))
                else:
                    ffmpeg("-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo", "-af", f"atrim=end_sample={count}",
                           str(target))
                bed_cursor += count
            with wave.open(str(target), "rb") as source:
                if source.getnframes() != count:
                    raise RuntimeError(f"Audio span {index + 1} has an unexpected length.")
                while block := source.readframes(RATE):
                    result.writeframesraw(block)
    return output


def preview_chunk(cache: Path, source_key: str, clip: Clip, *, fade=False) -> Path:
    return cache / f"{VERSION}-{source_key}-{clip.start}-{clip.end}{'-fade' if fade else ''}.mp4"


def render_selection(movie: Media, analysis: Analysis, clips: list[Clip], row: int,
                     voice: Path | None, music: Path | None, cache: Path, progress, *, mix: Mix | None = None, managed_voice=False, fade_ending=False,
                     isolated_native=False) -> Path:
    entry = timeline_entries(clips, movie.fps)[row]
    assembly = render(movie, analysis, clips, voice, music, cache, progress, mix=mix, managed_voice=managed_voice, fade_ending=fade_ending, isolated_native=isolated_native)
    destination = cache / f"{assembly.stem}-clip-{row + 1}.mp4"
    if destination.is_file():
        return destination
    start = round(entry.position * RATE / movie.fps)
    end = round((entry.position + entry.segment.frames) * RATE / movie.fps)
    with tempfile.TemporaryDirectory(prefix=".mrs-", dir=cache) as temporary:
        folder = Path(temporary)
        fade = fade_ending and row == len(timeline_entries(clips, movie.fps)) - 1 and entry.segment.role == "Ending"
        video = preview_chunk(cache, identity(movie.path), entry.segment, fade=fade)
        if not video.is_file():
            video = folder / "video.mp4"
            render_clip(replace(movie, offset=analysis.offset), entry.segment, video, True, fade=fade)
        result = folder / "selected.mp4"
        progress("Preparing the selected clip with its montage audio…")
        ffmpeg("-i", str(video), "-i", str(assembly), "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-af", f"atrim=start_sample={start}:end_sample={end},asetpts=PTS-STARTPTS",
               "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(result))
        result.replace(destination)
    return destination


def render_branding(movie, path, frames, preview, destination, *, lossless=False):
    from .media import inspect
    width, height = dimensions(movie, preview)
    stem = inspect(path)
    lead = max(0, round(stem.offset * movie.fps))
    vf = (f"setpts=PTS-STARTPTS,fps={movie.fps}:round=up:eof_action=pass,scale='max(2,trunc(min({width},{height}*dar)/2)*2)':"
          f"'max(2,trunc(min({height},{width}/dar)/2)*2)':flags=lanczos,setsar=1,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,tpad=start_mode=clone:start={lead}:stop_mode=clone:stop={frames},"
          f"setpts=N*{movie.fps.denominator}/{movie.fps.numerator}/TB")
    ffmpeg("-i", str(path), "-map", "0:v:0", "-an", "-vf", vf, "-frames:v", str(frames),
           "-r", str(movie.fps), "-fps_mode", "cfr", "-c:v", "libx264", "-threads", "3", "-preset", "ultrafast" if preview else "fast",
           "-crf", "0" if lossless else "25" if preview else "17", "-pix_fmt", "yuv420p", "-bf", "0",
           "-video_track_timescale", str(movie.fps.numerator), str(destination))
    count = invoke(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_frames", "-of", "csv=p=0", str(destination)]).strip()
    if count != str(frames):
        raise RuntimeError(f"Branding normalization encoded {count} frames; expected {frames}.")


def insert_branding_audio(clock, audio, path, enabled, folder):
    from .media import inspect
    before = sample_at(clock.brand_start, clock.fps)
    length = clock.brand_samples
    raw = folder / "brand.wav"
    if enabled and inspect(path).has_audio:
        ffmpeg("-i", str(path), "-map", "0:a:0", "-vn", "-af",
               f"aresample={RATE}:first_pts=0,apad=whole_len={length},atrim=end_sample={length}",
               "-ar", str(RATE), "-ac", "2", str(raw))
    else:
        ffmpeg("-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo", "-af", f"atrim=end_sample={length}", str(raw))
    output = folder / "branded-audio.wav"
    with wave.open(str(output), "wb") as out, wave.open(str(audio), "rb") as base, wave.open(str(raw), "rb") as intro:
        out.setparams(base.getparams())
        while before:
            size = min(before, RATE)
            out.writeframesraw(base.readframes(size))
            before -= size
        for source in (intro, base):
            while block := source.readframes(RATE):
                out.writeframesraw(block)
    return output


def apply_film_card(movie, video, card, start, frames, preview, folder, output, *, graphic=None, encoder=None):
    from PySide6.QtGui import QImage
    from .overlay_verify import graphic_for
    from .media import Cancelled, cancellation

    graphic = graphic or graphic_for(movie, card, dimensions(movie, preview))
    rgba = folder / "film-card.rgba"
    span = float(frames / movie.fps)
    stop = cancellation.get()
    if graphic.animated:
        entrance, exit_time = graphic.animation_times(span)
        hold_start = math.ceil(entrance * movie.fps)
        hold_end = math.floor((span - exit_time) * movie.fps) + 1
    else:
        hold_start, hold_end = 0, frames
    hold = None
    with rgba.open("wb") as stream:
        for index in range(frames):
            if stop is not None and stop.is_set():
                raise Cancelled()
            if hold_start <= index < hold_end and hold is not None:
                image = hold
            else:
                image = graphic.frame(float(index / movie.fps), span).convertToFormat(QImage.Format.Format_RGBA8888)
                if hold_start <= index < hold_end:
                    hold = image
            stream.write(image.constBits())
    clock = f"{movie.fps.denominator}/{movie.fps.numerator}"
    # The assembly already has an exact frame clock. Keep its timestamps
    # through cuts that carry different H.264 VUI colour metadata. A filter
    # graph restart would reset the frame counter and consume the card input.
    filters = (f"[0:v]settb={clock}[base];"
               f"[1:v:0]settb={clock},setpts=N+{start}[card];"
               f"[base][card]overlay=x={graphic.x}:y={graphic.y}:"
               "eof_action=pass:repeatlast=0[v]")
    ffmpeg("-reinit_filter", "0", "-i", str(video), "-f", "rawvideo", "-pixel_format", "rgba",
           "-video_size", f"{graphic.w}x{graphic.h}", "-framerate", str(movie.fps), "-i", str(rgba),
           "-filter_complex", filters, "-map", "[v]", "-map", "0:a:0", "-c:a", "copy",
           *(encoder or encoding_options(DEFAULT_QUALITY, False)), "-pix_fmt", "yuv420p",
           "-r", str(movie.fps), "-fps_mode", "cfr", "-bf", "0", "-enc_time_base", clock,
           "-video_track_timescale", str(movie.fps.numerator), "-movie_timescale", str(RATE),
           "-movflags", "+faststart", str(output))


def render(movie: Media, analysis: Analysis, clips: list[Clip], voice: Path | None,
           music: Path | None, cache: Path, progress, *, destination: Path | None = None, mix: Mix | None = None,
           min_gap=DEFAULT_SOURCE_GAP, managed_voice=False, fitted_duration=False, fade_ending=False, narration_samples=None,
           branding=None, card=None, isolated_native=False, narration_offset=0, diagnostics=None, overlay_test=False,
           visual=None, sections=(), timed_images=(), quality=DEFAULT_QUALITY, _forced=None) -> Path:
    preview = destination is None
    preview_quality = preview or overlay_test
    full_quality = not preview_quality
    if quality not in QUALITY:
        raise ValueError("Select a supported export quality preset.")
    if has_picture_gap(clips):
        raise ValueError("Fill unresolved picture gaps before rendering.")
    validate(clips, movie.fps, analysis.frames, final=not preview and not overlay_test and (narration_samples is not None or not fitted_duration), has_audio=movie.has_audio,
             min_gap=min_gap, narration_samples=narration_samples)
    from .production import branding_timing, require_card_timing
    from . import export_footage
    branding, card = branding or {}, card or {}
    brand_start, brand_frames = branding_timing(clips, movie.fps, branding)
    clock = RenderClock(movie.fps, sum(clip.frames for clip in clips), brand_start, brand_frames)
    diagnostics = {} if diagnostics is None else diagnostics
    diagnostics.update(clock.expected())

    def stage(message):
        diagnostics["stage"] = message
        progress(message)
    movie = replace(movie, offset=analysis.offset)
    if not preview:
        stage("Validating selected source footage…")
        original = clips
        clips = export_footage.repair(movie, analysis, clips, cache, min_gap, diagnostics, progress,
                                     nonlinear=bool(visual and visual.get("enabled")), forced=_forced)
        sections = export_footage.relink_sections(sections, original, clips)
    from .editorial import plan, region, REGIONS
    if visual and visual.get("enabled") and not preview and not overlay_test:
        if not voice:
            raise ValueError("Import the complete narration before exporting a non-linear film essay.")
        if any(clip.highlight for clip in clips):
            raise ValueError("Replace legacy audio passages with native original audio on the matching movie clips.")
    stills, stats = plan(clips, movie.fps, branding, visual or {}, sections, min_gap,
                         film=card, timed=timed_images)
    if visual and visual.get("enabled"):
        diagnostics["image_coverage"] = stats
        diagnostics["image_segments"] = [vars(still) for still in stills]
    graphic = None
    if overlay_test:
        overlay_start = round(movie.fps * 2)
        overlay_frames = min(round(card.get("duration", 10) * movie.fps), clock.frames - 2 * overlay_start)
    else:
        overlay_start, overlay_frames = require_card_timing(clips, movie.fps, branding, card, bool(voice), narration_offset)
    if overlay_frames:
        stage("Validating the film information graphic…")
        from .overlay_verify import graphic_for, visible_frame
        graphic = graphic_for(movie, card, dimensions(movie, preview_quality))
        visible_frame(graphic, movie.fps, overlay_frames)
        diagnostics["film_overlay"] = {"start_frame": overlay_start, "frames": overlay_frames}
    if not preview:
        if visual and visual.get("enabled"):
            from .model import adjacent_conflict
            entries = timeline_entries(clips, movie.fps)
            hidden = {row for still in stills for row in range(still.row, still.row + still.count)}
            visible = [entry.segment for row, entry in enumerate(entries) if row not in hidden]
            if stills and not any(a.start > b.start for a, b in zip(visible, visible[1:])):
                raise ValueError("The visible movie clips remain in source order. Regenerate the non-linear visual timeline.")
            diagnostics["visible_movie_regions"] = {name: sum(region(clip, analysis.frames) == number for clip in visible)
                                                     for number, name in enumerate(REGIONS)}
            for still in stills:
                stop = still.row + still.count
                if still.row and stop < len(entries) and adjacent_conflict(
                        entries[still.row - 1].segment, entries[stop].segment, movie.fps, min_gap):
                    raise ValueError("A source repair changed the movie clips around an image. "
                                     "Replace the flagged source fragment and regenerate visuals.")
    brand_path = Path(branding["path"]) if brand_frames else None
    poster = Path(card["poster"]) if overlay_frames and card.get("poster") else None
    poster = poster if poster and poster.is_file() else None
    assets = (movie.path, voice, music, brand_path, poster, *(Path(still.path) for still in stills))
    entries = timeline_entries(clips, movie.fps)
    identities = [identity(path) if path else None for path in assets]
    key_data = (VERSION, identities, [(c.start, c.end, c.highlight, c.cuts, c.original, c.muted, c.role, [(part.start, part.end) for part in c.picture]) for c in clips],
                (mix.original, mix.voice, mix.music) if mix else None, branding, card, isolated_native, overlay_start, overlay_frames, "film-motion-v3", [vars(still) for still in stills])
    if managed_voice:
        key_data += ("managed-narration",)
    if fade_ending:
        key_data += ("fade-ending",)
    key = hashlib.sha256(json.dumps(key_data).encode()).hexdigest()
    destination = destination or cache / f"preview-{key}.mp4"
    if destination.resolve() in {path.resolve() for path in assets if path}:
        raise ValueError("Export to a different file from the imported media.")
    if preview and destination.is_file():
        return destination
    retry = None
    with tempfile.TemporaryDirectory(prefix=".mrs-", dir=destination.parent) as temporary:
        folder = Path(temporary)
        if overlay_frames and not preview and not overlay_test:
            stage("Testing film information compositing…")
            probe_frames = min(overlay_frames, max(3, round(movie.fps)))
            layout = dimensions(movie, preview_quality)
            preview_base = folder / "card-probe-base.mp4"
            preview_card = folder / "card-probe-result.mp4"
            ffmpeg("-f", "lavfi", "-i", f"color=c=0x767676:s={layout[0]}x{layout[1]}:r={movie.fps}",
                   "-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo",
                   "-t", seconds((probe_frames + 2) / movie.fps), "-c:v", "libx264",
                   "-preset", "ultrafast", "-threads", "2", "-c:a", "aac", str(preview_base))
            apply_film_card(movie, preview_base, card, 1, probe_frames, preview_quality, folder, preview_card,
                            graphic=graphic)
            from .overlay_verify import verify_composited
            verify_composited(preview_base, preview_card, layout, movie.fps, 1, probe_frames, graphic)
            preview_base.unlink()
            preview_card.unlink()
        listing = []
        previous_us = 0
        brand_added = 0
        image_samples = []
        movie_intervals = []
        restored_intervals = set()
        still_slots = {still.row + 1: still for still in stills}
        still_covered = {row for still in stills for row in range(still.row + 2, still.row + still.count + 1)}
        for index, entry in enumerate(entries, 1):
            if index in still_covered:
                continue
            if brand_frames and entry.position == brand_start:
                stage("Preparing branding intro…")
                render_branding(movie, brand_path, brand_frames, preview_quality, folder / "branding.mp4", lossless=full_quality)
                brand_added = brand_frames
                end_us = round((entry.position + brand_added) * 1_000_000 / movie.fps)
                listing.extend(("file 'branding.mp4'", f"duration {seconds(Fraction(end_us - previous_us, 1_000_000))}"))
                previous_us = end_us
            clip = entry.segment
            stage(f"Rendering video clip {index} of {len(entries)}…")
            name = f"clip-{index:04}.mp4"
            part = folder / name
            fade = fade_ending and index == len(entries) and clip.role == "Ending"
            cached = preview_chunk(cache, identities[0], clip, fade=fade)
            still = still_slots.get(index)
            if still:
                stage(f"Animating image · {still.section}")
                render_still(movie, still, part, preview_quality, lossless=full_quality)
                image_samples.append((still, part))
            else:
                begin = entry.position + brand_added
                interval = (begin, begin + clip.frames, entry.edit_index)
                movie_intervals.append(interval)
                if export_footage.text_restored(analysis, clip.start, clip.end):
                    restored_intervals.add(interval)
            if not still and preview and cached.is_file():
                shutil.copyfile(cached, part)
            elif not still:
                render_clip(movie, clip, part, preview_quality, fade=fade, lossless=full_quality)
                if preview:
                    pending = folder / "chunk.mp4"
                    shutil.copyfile(part, pending)
                    pending.replace(cached)
            end_us = round((entry.position + (still.frames if still else clip.frames) + brand_added) * 1_000_000 / movie.fps)
            listing.extend((f"file '{name}'", f"duration {seconds(Fraction(end_us - previous_us, 1_000_000))}"))
            previous_us = end_us
        if brand_frames and not brand_added:
            render_branding(movie, brand_path, brand_frames, preview_quality, folder / "branding.mp4", lossless=full_quality)
            listing.extend(("file 'branding.mp4'", f"duration {seconds(brand_frames / movie.fps)}"))
        concat = folder / "clips.ffconcat"
        concat.write_text("\n".join(listing) + "\n", encoding="ascii")
        stage("Mixing narration, music and original-audio highlights…")
        audio = audio_track(movie, clips, voice, music, folder, mix, progress, managed_voice=managed_voice,
                            isolated_native=isolated_native, final=not preview)
        if brand_frames:
            audio = insert_branding_audio(clock, audio, brand_path, branding.get("audio", True), folder)
        with wave.open(str(audio), "rb") as pcm:
            if pcm.getnframes() != clock.samples:
                raise ValueError(f"PCM mix contains {pcm.getnframes()} samples; expected {clock.samples}.")
        stage("Assembling the exact frame and sample clocks…")
        intermediate = folder / "result.mp4"
        ffmpeg("-f", "concat", "-safe", "1", "-i", str(concat), "-i", str(audio),
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-bsf:v", clock.packet_clock,
               "-c:a", "aac", "-b:a", "320k" if full_quality else "256k", "-movie_timescale", str(RATE),
               "-video_track_timescale", str(movie.fps.numerator), "-movflags", "+faststart", str(intermediate))
        if not preview:
            count = invoke(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_frames", "-of", "csv=p=0", str(intermediate)]).strip()
            diagnostics["assembled_video_frames"] = count
            if count != str(clock.frames):
                raise RuntimeError(f"Video assembly contains {count} frames; expected {clock.frames}.")
        if full_quality or overlay_frames:
            output = folder / "encoded.mp4"
            stage("Encoding the final MP4…" if full_quality else "Animating the film information graphic…")
            cpu = encoding_options(quality, False)
            gpu = encoding_options(quality, True)
            layout = dimensions(movie, preview_quality)
            hardware = full_quality and nvenc_available(*layout, movie.fps, gpu)

            def encode(encoder):
                if overlay_frames:
                    apply_film_card(movie, intermediate, card, overlay_start, overlay_frames,
                                    preview_quality, folder, output, graphic=graphic, encoder=encoder)
                else:
                    ffmpeg("-i", str(intermediate), "-map", "0:v:0", "-map", "0:a:0",
                           *encoder, "-pix_fmt", "yuv420p", "-bf", "0", "-c:a", "copy",
                           "-fps_mode", "passthrough", "-video_track_timescale", str(movie.fps.numerator),
                           "-movie_timescale", str(RATE), "-movflags", "+faststart", str(output))

            encoder = gpu if hardware else cpu
            try:
                encode(encoder)
            except (RuntimeError, OSError):
                if not hardware:
                    raise
                stage("NVIDIA encoding failed; switching to libx264…")
                encoder = cpu
                encode(encoder)
            if full_quality:
                diagnostics["encoding"] = dict(quality=quality, video_args=list(encoder), width=layout[0],
                                               height=layout[1], audio="AAC stereo, 48000 Hz, 320 kbps",
                                               music_trim_db=-2, faststart=True)
            if overlay_frames:
                from .overlay_verify import verify_composited
                diagnostics["film_overlay"].update(verify_composited(
                    intermediate, output, layout, movie.fps, overlay_start, overlay_frames, graphic))
            intermediate = output
        if identities != [identity(path) if path else None for path in assets]:
            raise ValueError("An imported file changed during rendering. Import the media again.")
        if not preview:
            stage("Checking decoded video and audio clocks…")
            try:
                verify_output(intermediate, clock, diagnostics)
            except ValueError:
                if not diagnostics.get("video_clock_valid") or not overlay_frames:
                    raise
                # Replace only the overlay remux's AAC stream, using the original exact PCM mix.
                diagnostics["initial_mux_audio"] = {key: val for key, val in diagnostics.items()
                                                    if key.startswith("actual_audio")}
                stage("Remuxing the verified picture with the original PCM mix…")
                output = folder / "corrected-audio.mp4"
                ffmpeg("-i", str(intermediate), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "320k" if full_quality else "256k", "-movie_timescale", str(RATE),
                       "-video_track_timescale", str(movie.fps.numerator), "-movflags", "+faststart", str(output))
                intermediate = output
                verify_output(intermediate, clock, diagnostics)
        if not preview and image_samples:
            stage("Verifying every scheduled image in the decoded MP4…")
            diagnostics["decoded_image_checks"] = verify_stills(
                intermediate, image_samples, graphic, dimensions(movie, preview_quality), overlay_start, overlay_frames)
        if not preview:
            stage("Scanning the decoded MP4 for unwanted source footage…")
            try:
                export_footage.verify_black(intermediate, clock, fade_ending and clips[-1].role == "Ending", diagnostics)
                if full_quality:
                    plain = []
                    for start, end, index in movie_intervals:
                        if (start, end, index) in restored_intervals:
                            continue
                        if overlay_frames and start < overlay_start + overlay_frames and overlay_start < end:
                            plain.extend((a, b, index) for a, b in
                                         ((start, overlay_start), (overlay_start + overlay_frames, end)) if a < b)
                        else:
                            plain.append((start, end, index))
                    export_footage.decoded_source_checks(intermediate, clock, plain, diagnostics)
            except export_footage.DecodedFootageError as error:
                index = next((index for start, end, index in movie_intervals if start <= error.frame < end), None)
                if index is None or _forced is not None or not full_quality:
                    raise
                clip = clips[index]
                diagnostics["decoded_source_retry"] = dict(frame=error.frame, classification=error.reason,
                                                         clip=index + 1, rejected_source_frames=[clip.start, clip.end])
                retry = {(clip.start, clip.end): error.reason}
        if retry is None:
            stage("Finishing output…")
            intermediate.replace(destination)
            return destination
    progress("Replacing rejected decoded source footage and retrying the export once…")
    return render(movie, analysis, clips, voice, music, cache, progress, destination=destination, mix=mix,
                  min_gap=min_gap, managed_voice=managed_voice, fitted_duration=fitted_duration,
                  fade_ending=fade_ending, narration_samples=narration_samples, branding=branding, card=card,
                  isolated_native=isolated_native, narration_offset=narration_offset, diagnostics=diagnostics,
                  visual=visual, sections=sections, timed_images=timed_images, quality=quality, _forced=retry)
