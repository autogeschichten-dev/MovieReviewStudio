"""Select and export excerpts from a completed montage."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import shutil

import numpy as np

from .media import ffmpeg, inspect, seconds


@dataclass(frozen=True)
class Short:
    start: int
    duration: int


def select_windows(activity, dark, duration, count):
    """Rank sustained activity and keep selected ranges disjoint."""
    length = len(activity)
    scores = {}
    for start in range(length - duration + 1):
        end = start + duration
        if not dark[start] and np.mean(dark[start:end]) <= .10:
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


def sample_activity(source, length, has_audio):
    width, height = 96, 54
    raw = ffmpeg("-i", str(source), "-map", "0:v:0", "-an",
                 "-vf", f"fps=1,scale={width}:{height},format=gray",
                 "-frames:v", str(length), "-pix_fmt", "gray", "-threads", "1",
                 "-f", "rawvideo", "pipe:1", binary=True)
    frames = np.frombuffer(raw, np.uint8).reshape(-1, width * height).astype(np.float32)
    dark = (frames <= 18).mean(axis=1) > .985
    motion = np.r_[0., np.abs(np.diff(frames, axis=0)).mean(axis=1)] if len(frames) else np.empty(0)
    activity = np.clip(motion / 40, 0, 1)
    if has_audio and len(frames):
        rate = 4000
        raw = ffmpeg("-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(rate),
                     "-t", str(len(frames)), "-f", "s16le", "pipe:1", binary=True)
        samples = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        samples = np.pad(samples[:len(frames) * rate], (0, max(0, len(frames) * rate - len(samples))))
        rms = np.sqrt(np.mean(samples.reshape(-1, rate) ** 2, axis=1))
        activity = .65 * activity + .35 * np.clip(rms / .20, 0, 1)
    return activity, dark


def generate(source: Path, destination: Path, count: int, duration: int, progress):
    media = inspect(source)
    length = math.floor(media.duration)
    if length < duration:
        raise ValueError(f"The montage must be at least {duration} seconds long.")
    progress("Analyzing motion and audio in the montage…")
    activity, dark = sample_activity(source, length, media.has_audio)
    clips = select_windows(activity, dark, duration, count)
    if not clips:
        raise ValueError("No suitable excerpt was found. Try a shorter duration or a different montage.")

    # Retain the whole source picture, including any existing captions or overlay.
    filters = ("scale='max(2,trunc(min(1080,1920*dar)/2)*2)':"
               "'max(2,trunc(min(1920,1080/dar)/2)*2)',setsar=1,"
               "pad=1080:1920:(ow-iw)/2:(oh-ih)/2,"
               "fps=30,format=yuv420p")
    with TemporaryDirectory(prefix=".shorts-", dir=destination) as staging:
        names = []
        for index, clip in enumerate(clips, 1):
            progress(f"Exporting Short {index} of {len(clips)}…")
            name = f"Short-{index:02d}.mp4"
            ffmpeg("-ss", seconds(clip.start), "-i", str(source), "-t", seconds(clip.duration),
                   "-map", "0:v:0", "-map", "0:a:0?", "-vf", filters,
                   "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "19",
                   "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(Path(staging) / name))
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
