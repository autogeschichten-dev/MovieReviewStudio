"""Select and export excerpts from a completed montage."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import re
import textwrap
import shutil

import cv2
import numpy as np

from . import footage

from .media import ffmpeg, inspect, seconds


@dataclass(frozen=True)
class Short:
    start: int
    duration: float


def select_windows(activity, dark, duration, count, *, excluded=None):
    """Rank sustained activity and keep selected ranges disjoint."""
    length = len(activity)
    scores = {}
    for start in range(length - duration + 1):
        end = start + duration
        if (not dark[start] and np.mean(dark[start:end]) <= .10
                and (excluded is None or not np.any(excluded[start:end]))):
            scores[start] = .75 * np.mean(activity[start:end]) + .25 * np.mean(activity[start:start + 3])

    # Maximize the score for each possible count. This avoids selecting a
    # middle excerpt that leaves too little space for the requested batch.
    best = np.full((count + 1, length + 1), -np.inf)
    best[0] = 0
    take = np.zeros(best.shape, dtype=bool)
    for amount in range(1, count + 1):
        for end in range(duration, length + 1):
            start = end - duration
            best[amount, end] = best[amount, end - 1]
            score = best[amount - 1, start] + scores.get(start, -np.inf)
            if score > best[amount, end]:
                best[amount, end] = score
                take[amount, end] = True

    amount = int(np.flatnonzero(np.isfinite(best[:, length]))[-1])
    selected = []
    end = length
    while amount:
        if take[amount, end]:
            end -= duration
            selected.append(Short(end, duration))
            amount -= 1
        else:
            end -= 1
    return selected[::-1]


def sample_activity(source, length, has_audio, *, crop="", use_ocr=True):
    width, height = 160, 90
    raw = ffmpeg("-i", str(source), "-map", "0:v:0", "-an",
                 "-vf", f"fps=2,{crop}scale={width}:{height}",
                 "-frames:v", str(2 * length), "-pix_fmt", "bgr24", "-threads", "1",
                 "-f", "rawvideo", "pipe:1", binary=True)
    pictures = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    length = len(pictures) // 2
    frames = np.array([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                       for frame in pictures[:length * 2:2]], dtype=np.float32)
    dark = (frames <= 18).mean(axis=(1, 2)) > .985 if length else np.empty(0, dtype=bool)
    motion = np.r_[0., np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))] if length else np.empty(0)
    activity = np.clip(motion / 40, 0, 1)
    excluded = np.zeros(length, dtype=bool)
    for index in range(length):
        (category, _), _ = footage.classify_frames(
            pictures[2 * index:2 * index + 2], boundary=index < length * .12,
            tail=index >= length * .78, use_ocr=use_ocr)
        excluded[index] = category != "CLEAN_MOVIE_SCENE"
    if has_audio and len(frames):
        rate = 4000
        raw = ffmpeg("-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(rate),
                     "-t", str(len(frames)), "-f", "s16le", "pipe:1", binary=True)
        samples = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        samples = np.pad(samples[:len(frames) * rate], (0, max(0, len(frames) * rate - len(samples))))
        rms = np.sqrt(np.mean(samples.reshape(-1, rate) ** 2, axis=1))
        activity = .65 * activity + .35 * np.clip(rms / .20, 0, 1)
    return activity, dark, excluded


def select_voice_windows(activity, dark, durations):
    """Select a separate non-overlapping visual excerpt for each voice track."""
    remaining = np.ones(len(activity), dtype=bool)
    selected = [None] * len(durations)
    for index in sorted(range(len(durations)), key=lambda i: -durations[i]):
        duration = durations[index]
        size = math.ceil(duration)
        scores = []
        for start in range(len(activity) - size + 1):
            end = start + size
            if remaining[start:end].all() and not dark[start:end].any():
                score = .75 * np.mean(activity[start:end]) + .25 * np.mean(activity[start:start+3])
                scores.append((float(score), -start))
        if not scores:
            raise ValueError(f"No separate clean {duration:.1f}s excerpt for Short {index+1}. "
                             "Choose a longer montage or shorter narration.")
        _, negative_start = max(scores)
        start = -negative_start
        selected[index] = Short(start, duration)
        remaining[start:start+size] = False
    return selected


def vertical_filter(framing="blur", overlay_index=None):
    """Preserve the film's aspect ratio; avoid static black letterboxing."""
    fit = ("scale='max(2,trunc(min(1080,1920*dar)/2)*2)':"
           "'max(2,trunc(min(1920,1080/dar)/2)*2)',setsar=1")
    fill = ("scale='max(1080,ceil(1920*dar/2)*2)':"
            "'max(1920,ceil(1080/dar/2)*2)',crop=1080:1920,setsar=1")
    if framing == "fill":
        graph = f"[0:v]{fill}[picture]"
    elif framing == "fit":
        graph = f"[0:v]{fit},pad=1080:1920:(ow-iw)/2:(oh-ih)/2[picture]"
    elif framing == "blur":
        graph = ("[0:v]split[background][foreground];"
                 f"[background]{fill},scale=360:640,boxblur=18:2,scale=1080:1920,"
                 f"setsar=1,eq=brightness=-0.13[back];[foreground]{fit}[front];"
                 "[back][front]overlay=(W-w)/2:(H-h)/2[picture]")
    else:
        raise ValueError("Unknown Shorts framing.")
    final = "[picture]fps=30"
    if overlay_index is not None:
        return graph + ";" + final + f"[base];[base][{overlay_index}:v]overlay=0:0,format=yuv420p[video]"
    return graph + ";" + final + ",format=yuv420p[video]"


def read_subtitles(path, duration):
    if not path:
        return []
    def time(value):
        h, m, sec, ms = map(int, re.split(r"[:,.]", value))
        return h*3600 + m*60 + sec + ms/1000
    cues = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig").strip()):
        lines = block.splitlines()
        for i, line in enumerate(lines):
            match = re.search(r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})", line)
            if match:
                start, end = time(match[1]), min(duration, time(match[2]))
                caption = re.sub(r"<[^>]*>", "", " ".join(lines[i+1:])).strip()
                if 0 <= start < end and caption:
                    cues.append((start,end,caption))
                break
    if not cues:
        raise ValueError("The SRT does not contain any valid captions within the Short.")
    return sorted(cues)


def create_overlay(folder, duration, subtitle, brand):
    # PNG sequence avoids libass and drawtext dependencies in the bundled Windows FFmpeg.
    from PIL import Image, ImageDraw, ImageFont
    font_path = Path(__file__).parent / "assets" / "fonts" / "Inter.ttf"
    def font(size):
        try:
            return ImageFont.truetype(str(font_path), size)
        except OSError:
            return ImageFont.truetype("DejaVuSans.ttf", size)
    cues = read_subtitles(subtitle, duration)
    boundaries = sorted({0., duration, *(t for start,end,_ in cues for t in (start,end))})
    records = ["ffconcat version 1.0"]
    last = None
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        image = Image.new("RGBA", (1080,1920))
        draw = ImageDraw.Draw(image)
        if brand:
            draw.text((540,190), "U N S P O K E N", anchor="mm", font=font(34),
                      fill="white", stroke_width=2, stroke_fill=(15,15,15,210))
        caption = " ".join(value for a,b,value in cues if a <= (start+end)/2 < b)
        if caption:
            lines = textwrap.wrap(caption, width=30)
            fs = max(32, min(54, 180//max(1,len(lines))))
            draw.multiline_text((515,1490), "\n".join(lines), anchor="mm", align="center",
                                font=font(fs), fill="white", stroke_width=3, stroke_fill="black",
                                spacing=9)
        last = f"overlay-{index:04d}.png"
        image.save(folder / last)
        records.extend((f"file '{last}'", f"duration {end-start:.6f}"))
    records.append(f"file '{last}'")
    path = folder / "overlay.ffconcat"
    path.write_text("\n".join(records)+"\n", encoding="ascii")
    return path


def render_short(source, clip, output, voice=None, subtitle=None, framing="blur", brand=True):
    with TemporaryDirectory(prefix="short-caption-") as name:
        args = ["-ss", seconds(clip.start), "-i", str(source)]
        if voice:
            args += ["-i", str(voice)]
        overlay_index = None
        if brand or subtitle:
            overlay_index = 2 if voice else 1
            overlay = create_overlay(Path(name), clip.duration, subtitle, brand)
            args += ["-f", "concat", "-safe", "0", "-i", str(overlay)]
        graph = vertical_filter(framing, overlay_index)
        args += ["-filter_complex", graph, "-map", "[video]",
                 "-map", "1:a:0" if voice else "0:a:0?",
                 "-t", seconds(clip.duration),
                 "-c:v", "libx264", "-threads", "3", "-preset", "fast",
                 "-crf", "18", "-maxrate", "20M", "-bufsize", "40M",
                 "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                 "-movflags", "+faststart", str(output)]
        ffmpeg(*args)


def generate(source: Path, destination: Path, count: int, duration: int, progress,
             *, voices=None, subtitles=None, framing="fit", brand=False):
    media = inspect(source)
    length = math.floor(media.duration)
    voices = list(voices or [None] * count)
    subtitles = list(subtitles or [None] * count)
    if len(voices) != count or len(subtitles) != count:
        raise ValueError("Voiceover and subtitle slots must match the number of Shorts.")
    durations = []
    for index, voice in enumerate(voices, 1):
        actual = inspect(Path(voice), video=False).duration if voice else duration
        if not math.isfinite(actual) or not 1 <= actual <= 180:
            raise ValueError(f"Short {index} narration must be between 1 and 180 seconds.")
        durations.append(math.ceil(actual * 30) / 30)
    if length < max(durations):
        raise ValueError("The montage is shorter than the requested Short.")
    progress("Analyzing motion and audio in the montage…")
    activity, dark, excluded = sample_activity(source, length, media.has_audio)
    for first, end in footage.decoded_black(source, media.fps, round(media.duration * media.fps)):
        excluded[int(first / media.fps):math.ceil(end / media.fps)] = True
    clips = (select_voice_windows(activity, dark | excluded, durations) if any(voices)
             else select_windows(activity, dark, duration, count, excluded=excluded))
    if not clips:
        raise ValueError("No suitable excerpt was found. Try a shorter duration or a different montage.")

    aspect = media.width * media.sar / media.height
    width = max(2, int(min(1080, 1920 * aspect) / 2) * 2)
    height = max(2, int(min(1920, 1080 / aspect) / 2) * 2)
    crop = f"crop={width}:{height}," if framing != "fill" else ""
    with TemporaryDirectory(prefix=".shorts-", dir=destination) as staging:
        results = []
        for index, clip in enumerate(clips):
            progress(f"Rendering Short {index + 1} of {len(clips)}…")
            output = Path(staging) / f"Short-{index + 1:02d}.mp4"
            # Screen decoded picture before applying any user-authored text.
            render_short(source, clip, output, voice=voices[index], framing=framing, brand=False)
            frames = round(clip.duration * 30)
            if footage.decoded_black(output, 30, frames):
                raise ValueError(f"{output.name} failed decoded black-frame validation.")
            _, _, invalid = sample_activity(output, math.floor(clip.duration), False, crop=crop, use_ocr=False)
            if len(invalid) != math.floor(clip.duration) or np.any(invalid):
                raise ValueError(f"{output.name} failed decoded footage validation.")
            if subtitles[index] or brand:
                render_short(source, clip, output, voice=voices[index], subtitle=subtitles[index],
                             framing=framing, brand=brand)
                if footage.decoded_black(output, 30, frames):
                    raise ValueError(f"{output.name} failed final black-frame validation.")
            results.append((output, clip))
        target = new_batch_folder(destination)
        try:
            return [(path.replace(target / path.name), clip) for path, clip in results]
        except OSError:
            shutil.rmtree(target)
            raise


def new_batch_folder(destination):
    number = 1
    while True:
        target = destination / ("Shorts" if number == 1 else f"Shorts-{number}")
        try:
            target.mkdir()
            return target
        except FileExistsError:
            number += 1


def export_batch(paths, destination, progress):
    """Copy the exact reviewed MP4s to a new folder without overwriting exports."""
    with TemporaryDirectory(prefix=".shorts-export-", dir=destination) as folder:
        staged = []
        for index, path in enumerate(paths, 1):
            progress(f"Saving Short {index} of {len(paths)}…")
            staged.append(Path(shutil.copyfile(path, Path(folder) / path.name)))
        progress("Finishing Shorts export…")
        target = new_batch_folder(destination)
        try:
            for path in staged:
                path.replace(target / path.name)
        except OSError:
            shutil.rmtree(target)
            raise
        return target
