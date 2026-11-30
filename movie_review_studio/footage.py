"""Conservative visual screening for automatic movie footage selection."""
from dataclasses import dataclass
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np


@dataclass(frozen=True)
class Evidence:
    black: bool
    rows: tuple
    central_text: bool
    flat: bool


def observe(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    black = np.mean(gray < 17) > .985 and np.std(gray) < 8
    border = np.r_[gray[:height // 10].ravel(), gray[-height // 10:].ravel()]
    background = float(np.median(border))
    flat = np.mean(np.abs(gray.astype(np.int16) - background) < 20) > .72
    # Credit glyphs are small, high-contrast components aligned in rows.
    mask = (gray > max(115, background + 55)).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows = np.zeros(height, dtype=int)
    for x, y, w, h, area in components[1:]:
        if 2 <= w <= 29 and 4 <= h <= 23 and 6 <= area <= 320 and width * .08 <= x <= width * .90:
            rows[min(height - 1, y + h // 2)] += 1
    bands = np.convolve(rows, np.ones(5, dtype=int), mode="same") >= 5
    centers = np.flatnonzero(np.diff(np.r_[False, bands, False]))[::2]
    central = any(height * .17 <= row <= height * .73 for row in centers)
    return Evidence(bool(black), tuple(int(row) for row in centers), central, bool(flat))


def classify(samples, *, boundary, tail, has_faces, readable_text=""):
    if not samples:
        return "UNCERTAIN", "No usable frame samples were decoded"
    if sum(frame.black for frame in samples) * 2 >= len(samples):
        return "BLACK_FRAME", "Most samples contain no picture detail"
    card = [frame for frame in samples if frame.central_text and frame.flat]
    if len(card) * 5 < len(samples) * 3 or has_faces:
        return "CLEAN_MOVIE_SCENE", "Sampled picture contains scene detail"
    text = readable_text.casefold()
    if re.search(r"subscribe|visit our|www\.|download|sponsored|advertisement|streaming|torrent", text):
        return "ADVERTISEMENT", "Promotional wording on a text-dominant card"
    if re.search(r"all rights reserved|copyright|distributed by|warning", text):
        return "TITLE_CARD", "Copyright, disclaimer or distribution card"
    if tail and all(len(frame.rows) >= 2 for frame in card):
        moving = any(a.rows != b.rows for a, b in zip(card, card[1:]))
        return "END_CREDITS", ("Moving rows of credit lettering" if moving else "Sustained multi-row credits on a flat background")
    if boundary and re.search(r"studio|pictures|productions|films|entertainment|presents", text):
        return "PRODUCTION_LOGO", "Studio or distributor text on an introductory card"
    if all(len(frame.rows) >= 3 for frame in card):
        return "END_CREDITS" if tail else "TITLE_CARD", "Persistent multi-row text dominates the picture"
    if boundary:
        return "TITLE_CARD", "Persistent central lettering on a predominantly flat boundary shot"
    return "UNCERTAIN", "Persistent stand-alone text or logo with little scene detail"


def recognize(frame):
    """Optional local OCR is used only for likely boundary cards."""
    command = shutil.which("tesseract")
    if not command:
        return ""
    ok, data = cv2.imencode(".png", cv2.resize(frame, None, fx=2, fy=2))
    if not ok:
        return ""
    try:
        result = subprocess.run([command, "stdin", "stdout", "--psm", "11"], input=data.tobytes(),
                                capture_output=True, timeout=3,
                                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.decode("utf-8", "replace") if result.returncode == 0 else ""
