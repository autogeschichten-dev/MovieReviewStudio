"""Select and export excerpts from a completed montage."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import shutil

import cv2
import numpy as np

from . import footage

from .media import ffmpeg, inspect, seconds


@dataclass(frozen=True)
class Short:
    start: int
    duration: int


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


def generate(source: Path, destination: Path, count: int, duration: int, progress):
    media = inspect(source)
    length = math.floor(media.duration)
    if length < duration:
        raise ValueError(f"The montage must be at least {duration} seconds long.")
    progress("Analyzing motion and audio in the montage…")
    activity, dark, excluded = sample_activity(source, length, media.has_audio)
    for first, end in footage.decoded_black(source, media.fps, round(media.duration * media.fps)):
        excluded[int(first / media.fps):math.ceil(end / media.fps)] = True
    clips = select_windows(activity, dark, duration, count, excluded=excluded)
    if not clips:
        raise ValueError("No suitable excerpt was found. Try a shorter duration or a different montage.")

    # Retain the whole source picture, including any existing captions or overlay.
    filters = ("scale='max(2,trunc(min(1080,1920*dar)/2)*2)':"
               "'max(2,trunc(min(1920,1080/dar)/2)*2)',setsar=1,"
               "pad=1080:1920:(ow-iw)/2:(oh-ih)/2,"
               "fps=30,format=yuv420p")
    aspect = media.width * media.sar / media.height
    picture_width = max(2, int(min(1080, 1920 * aspect) / 2) * 2)
    picture_height = max(2, int(min(1920, 1080 / aspect) / 2) * 2)
    crop = f"crop={picture_width}:{picture_height},"
    with TemporaryDirectory(prefix=".shorts-", dir=destination) as staging:
        names = []
        for index, clip in enumerate(clips, 1):
            progress(f"Exporting Short {index} of {len(clips)}…")
            name = f"Short-{index:02d}.mp4"
            ffmpeg("-ss", seconds(clip.start), "-i", str(source), "-t", seconds(clip.duration),
                   "-map", "0:v:0", "-map", "0:a:0?", "-vf", filters,
                   "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "19",
                   "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(Path(staging) / name))
            output = Path(staging) / name
            if footage.decoded_black(output, 30, clip.duration * 30):
                raise ValueError(f"{name} failed decoded black-frame validation.")
            _, _, invalid = sample_activity(output, clip.duration, False, crop=crop, use_ocr=False)
            if len(invalid) != clip.duration or np.any(invalid):
                raise ValueError(f"{name} failed decoded footage validation.")
            names.append(name)

        # Create a fresh output directory so repeat exports preserve previous work.
        number = 1
        while True:
            target = destination / ("Shorts" if number == 1 else f"Shorts-{number}")
            try:
                target.mkdir()
            except FileExistsError:
                number += 1
            else:
                break
        try:
            for name in names:
                (Path(staging) / name).replace(target / name)
        except OSError:
            shutil.rmtree(target)
            raise
    return [(target / name, clip) for name, clip in zip(names, clips)]
