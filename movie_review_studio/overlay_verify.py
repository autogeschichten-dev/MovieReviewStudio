"""Validate generated overlay assets and confirm actual encoded compositing."""
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage

from .media import ffmpeg, seconds
from .motion import FilmGraphic, picture_insets


def graphic_for(movie, card, dimensions):
    if poster := card.get("poster"):
        if not Path(poster).is_file() or QImage(poster).isNull():
            raise ValueError("Film information poster cannot be read. Relink it or clear the poster field.")
    return FilmGraphic(*dimensions, card, picture_insets(movie.path, movie.duration))


def visible_frame(graphic, fps, count):
    duration = float(count / fps)
    entrance, exit_time = graphic.animation_times(duration)
    index = min(count - 1, round((entrance + duration - exit_time) * fps / 2))
    if not graphic.animated:
        index = count // 2
    image = graphic.frame(float(index / fps), duration).convertToFormat(QImage.Format.Format_RGBA8888)
    rgba = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(graphic.h, graphic.w, 4)
    if np.count_nonzero(rgba[:, :, 3] >= 24) < 4:
        raise ValueError("Film information graphic has no visible pixels. Check its opacity, metadata, and duration.")
    return index, rgba.copy()


def verify_composited(before, after, dimensions, fps, start, frames, graphic):
    index, rgba = visible_frame(graphic, fps, frames)
    position = max(0, (start + index - .25) / fps)
    width, height = dimensions

    def pixels(path):
        raw = ffmpeg("-ss", seconds(position), "-i", str(path), "-map", "0:v:0", "-an",
                     "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1",
                     "pipe:1", binary=True)
        if len(raw) != width * height * 3:
            raise ValueError("Could not decode the expected film information frame from the MP4.")
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)[
            graphic.y:graphic.y+graphic.h, graphic.x:graphic.x+graphic.w].astype(np.float32)

    base, result = pixels(before), pixels(after)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    expected = base + (rgba[:, :, :3] - base) * alpha
    contrast = np.mean(np.abs(expected - base), axis=2)
    mask = contrast > 14
    if np.count_nonzero(mask) < 4:
        raise ValueError("Could not distinguish the film information graphic from picture at its scheduled frame.")
    uncomposited = float(contrast[mask].mean())
    residual = float(np.abs(expected[mask] - result[mask]).mean())
    if residual > max(8., uncomposited * .65):
        raise ValueError("Film information was generated, but the decoded MP4 is missing its expected composite.")
    return {"checked_frame": start + index, "matched_pixels": int(np.count_nonzero(mask)),
            "mean_uncomposited_error": uncomposited, "mean_composited_error": residual}
