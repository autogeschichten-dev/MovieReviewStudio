"""Conservative visual screening for automatic movie footage selection."""
from contextvars import ContextVar
from dataclasses import dataclass
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np


text_filter_enabled = ContextVar("text_filter_enabled", default=True)
TEXT_REJECTIONS = frozenset({"TITLE_CARD", "END_CREDITS", "PRODUCTION_LOGO", "ADVERTISEMENT", "UNCERTAIN"})
FILTER_VERSION = "405"


@dataclass(frozen=True)
class Evidence:
    black: bool
    rows: tuple
    central_text: bool
    flat: bool
    card_graphic: bool = False
    test_bars: bool = False
    display_lettering: bool = False
    empty_matte_ink: bool = False
    scene_structure: bool = False
    flat_title: bool = False
    large_center_text: bool = False


def active_picture(frames):
    """Crop only stable, symmetric dark mattes supported across the clip."""
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames])
    h, w = gray.shape[1:]

    def edges(axis):
        values = gray if axis == 1 else gray.transpose(0, 2, 1)
        dark = ((values <= 18).mean(axis=2) >= .98).mean(axis=0) >= .9
        size = len(dark)
        first = next((i for i, valid in enumerate(dark) if not valid), size)
        last = next((i for i, valid in enumerate(dark[::-1]) if not valid), size)
        if (size * .025 <= min(first, last) and max(first, last) <= size * .23
                and abs(first - last) <= size * .04):
            return first, last
        return 0, 0

    top, bottom = edges(1)
    left, right = edges(2)
    return (left, top, w - right, h - bottom)


def blank(gray):
    """Allow low-key monochrome picture when large-scale detail survives the noise floor."""
    if np.mean(gray < 17) <= .985 or np.std(gray) >= 8:
        return False
    blocks = cv2.resize(gray, (16, 9), interpolation=cv2.INTER_AREA)
    return np.percentile(blocks, 90) - np.percentile(blocks, 10) < 7


def observe(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    black = blank(gray) and frame.max() < 82
    border = np.r_[gray[:height // 10].ravel(), gray[-height // 10:].ravel()]
    background = float(np.median(border))
    flat = np.mean(np.abs(gray.astype(np.int16) - background) < 20) > .72
    # Credit glyphs are small, high-contrast components aligned in rows.
    peak = frame.max(axis=2)
    chroma = peak - frame.min(axis=2)
    colored = (peak >= 82) & (chroma >= 45)
    mask = ((gray > max(115, background + 55)) | colored).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows = np.zeros(height, dtype=int)
    display_glyphs = []
    for x, y, w, h, area in components[1:]:
        if 2 <= w <= 29 and 4 <= h <= 23 and 6 <= area <= 320 and width * .08 <= x <= width * .90:
            rows[min(height - 1, y + h // 2)] += 1
        if (width * .035 <= x + w / 2 <= width * .95 and height * .18 <= y + h / 2 <= height * .83
                and height * .045 <= h <= height * .45 and width * .009 <= w <= width * .23
                and .15 <= area / (w * h) <= .86 and .19 <= w / h <= 1.8):
            display_glyphs.append((w, h, area))
    bands = np.convolve(rows, np.ones(5, dtype=int), mode="same") >= 5
    centers = np.flatnonzero(np.diff(np.r_[False, bands, False]))[::2]
    central = any(height * .17 <= row <= height * .73 for row in centers)
    foreground = gray > max(70, background + 42)
    total = int(foreground.sum())
    center = int(foreground[height//6:height*4//5, width//8:width*7//8].sum())
    # Logos can contain one large glyph rather than a line of normal-sized text.
    graphic = (background < 24 and flat and .006 < total / gray.size < .20
               and center >= total * .97 and np.mean(gray < 32) > .83)
    # Large display lettering may have only three glyphs and can be animated
    # over a grainy, colored matte. Ordinary bottom-aligned subtitles do not qualify.
    display = (flat and background < 53 and np.mean(gray <= 92) >= .81
               and sum(item[2] for item in display_glyphs) >= gray.size * .003
               and len(display_glyphs) >= 3
               and any(item[1] >= height * .095 for item in display_glyphs))
    # A test pattern has sustained flat color across nearly the full upper field,
    # with several sharp, vertically aligned color changes across the width.
    active = frame[height // 7:height * 3 // 5:max(1, height // 18), width // 14:-width // 14].astype(np.int16)
    row = np.median(active, axis=0)
    transitions = np.max(np.abs(np.diff(row, axis=0)), axis=1) > 50
    bars = (5 <= int(np.count_nonzero(transitions)) <= 14
            and np.median(np.max(np.abs(active - row), axis=2)) < 7
            and np.mean(np.ptp(row, axis=1) > 100) > .45)
    # Check the dark field outside the lettering. A dark scene ordinarily has
    # structured intermediate tones there, even when it carries subtitles.
    ink = ((gray >= max(38, background + 25)) | colored).astype(np.uint8)
    ink_ratio = float(ink.mean())
    spread = cv2.dilate(ink, np.ones((3, 3), dtype=np.uint8))
    field = gray[spread == 0]
    # Judge photographic structure outside bright overlays at a coarse scale.
    # This leaves grain, grayscale and subtitles out of the title-card decision.
    visible_field = (spread == 0).astype(np.float32)
    area = cv2.resize(visible_field, (12, 8), interpolation=cv2.INTER_AREA)
    average = cv2.resize(gray.astype(np.float32) * visible_field, (12, 8), interpolation=cv2.INTER_AREA)
    blocks = (average / np.maximum(area, .01))[area > .85]
    structure = blocks.size >= 32 and np.percentile(blocks, 85) - np.percentile(blocks, 15) >= 12
    matte = (not structure and background < 27 and .001 < ink_ratio < .22 and field.size > gray.size * .58
             and float(field.std()) < 5.5 and float(np.percentile(field, 95)) < 30
             and (central or graphic or len(display_glyphs) >= 3 or len(centers) >= 2))
    # Detect either text polarity on a flat field, including black on white.
    contrast = np.abs(gray.astype(np.int16) - background)
    contrast_mask = (contrast >= 48).astype(np.uint8)
    _, _, letters, _ = cv2.connectedComponentsWithStats(contrast_mask)
    glyphs = [(x, y, w, h) for x, y, w, h, area in letters[1:]
              if 3 <= w <= 46 and 8 <= h <= 55 and 25 <= area <= 1600
              and .18 <= w / h <= 1.6 and height * .19 <= y + h / 2 <= height * .77]
    large_center_text = (len(glyphs) >= 4
                         and max(x + w for x, y, w, h in glyphs) - min(x for x, y, w, h in glyphs) >= width * .38
                         and sum(h >= height * .09 for x, y, w, h in glyphs) >= 4)
    flat_title = flat and .007 <= contrast_mask.mean() <= .20 and large_center_text
    return Evidence(bool(black), tuple(int(row) for row in centers), central, bool(flat), bool(graphic),
                    bool(bars), bool(display), bool(matte), bool(structure), bool(flat_title), bool(large_center_text))


def classify(samples, *, boundary, tail, has_faces, readable_text=""):
    if not samples:
        return "UNCERTAIN", "No usable frame samples were decoded"
    if sum(frame.black for frame in samples) * 2 >= len(samples):
        return "BLACK_FRAME", "Most samples contain no picture detail"
    if sum(frame.test_bars for frame in samples) * 5 >= len(samples) * 4:
        return "TEST_PATTERN", "Sustained technical color bars"
    if not text_filter_enabled.get():
        return "CLEAN_MOVIE_SCENE", "Text and credits screening is disabled"
    text = readable_text.casefold()
    promotional = re.search(r"\b(?:subscribe|visit our|sponsored|advertisement)\b|www\.", text)
    if promotional and sum(frame.large_center_text for frame in samples) >= max(2, (len(samples) + 1) // 2):
        return "ADVERTISEMENT", "Sustained large promotional lettering"
    if sum(frame.flat_title for frame in samples) >= max(2, (len(samples) + 1) // 2):
        return ("END_CREDITS" if tail else "TITLE_CARD", "Large central lettering on a flat field")
    # A hard exclusion above wins. For title-like text, use independently
    # visible scene structure even when no frontal face is detected.
    if sum(frame.scene_structure for frame in samples) * 2 >= len(samples):
        return "CLEAN_MOVIE_SCENE", "Active picture retains photographic structure outside lettering"
    if sum(frame.empty_matte_ink for frame in samples) >= max(1, (len(samples) + 2) // 3):
        if tail:
            return "END_CREDITS", "Isolated lettering over an empty active picture"
        if boundary:
            return "PRODUCTION_LOGO", "Isolated graphic or lettering over an introductory matte"
        return "TITLE_CARD", "Isolated lettering over an empty active picture"
    if not has_faces and sum(frame.display_lettering for frame in samples) >= max(2, (len(samples) + 2) // 3):
        if tail:
            return "END_CREDITS", "High-contrast display lettering over a dark matte"
        if boundary:
            return "PRODUCTION_LOGO", "Isolated display lettering over an introductory matte"
        return "TITLE_CARD", "Persistent display lettering over a dark, textured matte"
    card = [frame for frame in samples if frame.central_text and frame.flat]
    if len(card) * 5 < len(samples) * 3:
        if (boundary or tail) and not has_faces and sum(f.card_graphic for f in samples) * 5 >= len(samples) * 4:
            return ("END_CREDITS" if tail else "PRODUCTION_LOGO",
                    "Sustained isolated lettering or logo on a flat, dark background")
        return "CLEAN_MOVIE_SCENE", "Sampled picture contains scene detail"
    if has_faces and not all(f.card_graphic or len(f.rows) >= 2 for f in card):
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


def classify_frames(frames, *, boundary=False, tail=False, has_faces=False, use_ocr=True):
    """Classify several pictures after removing stable letterbox mattes."""
    left, top, right, bottom = active_picture(frames)
    pictures = [cv2.resize(frame[top:bottom, left:right], (320, 180)) for frame in frames]
    samples = [observe(frame) for frame in pictures]
    text = ""
    if text_filter_enabled.get() and use_ocr and not has_faces:
        likely = [i for i, item in enumerate(samples)
                  if item.large_center_text or item.flat and item.central_text]
        for index in dict.fromkeys(likely[:1] + likely[-1:]):
            text += "\n" + recognize(pictures[index])
    return classify(samples, boundary=boundary, tail=tail, has_faces=has_faces, readable_text=text), samples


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

# Scan every decoded frame. The high ratio and low luma ceiling leave letterbox
# bars and shadow detail alone while detecting full-frame blank material.
BLACK_FILTER = "blackdetect=d=0:pix_th=0.035:pic_th=0.995"
BLACK_LOG = re.compile(r"black_start:([-\d.eE+]+)\s+black_end:([-\d.eE+]+)")


def black_intervals(log, fps, count, *, origin=0):
    """Convert FFmpeg's half-open intervals to frame ranges on the render clock."""
    ranges = []
    for first, last in BLACK_LOG.findall(log):
        a, b = round((float(first) - origin) * fps), round((float(last) - origin) * fps)
        a = min(count, max(0, a))
        if a < count:
            ranges.append((a, min(count, max(a + 1, b))))
    return ranges


def decoded_black(path, fps, count):
    from .media import invoke
    # Append one known white frame to close an interval at the true EOF boundary.
    data = invoke(["ffmpeg", "-nostdin", "-hide_banner", "-v", "info", "-threads", "2",
                   "-filter_threads", "2", "-i", str(path), "-map", "0:v:0", "-an", "-sn",
                   "-vf", f"scale=160:90,tpad=stop=1:color=white,{BLACK_FILTER}",
                   "-f", "null", "-"], diagnostics=True)
    return black_intervals(data, fps, count)
