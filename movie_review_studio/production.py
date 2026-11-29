"""Production assets, film information and export geometry."""
from fractions import Fraction
from hashlib import sha256
from itertools import takewhile
from json import loads, dumps
from math import ceil
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .analysis import atomic_json
from .media import identity, inspect, invoke

FIELDS = {
    "title": "Film title", "original_title": "Original film title", "year": "Release year",
    "genre": "Genre", "director": "Director", "country": "Country", "rating": "IMDb rating",
}
CARD_DEFAULTS = {"enabled": False, "delay": 20, "duration": 8,
                 "position": "Upper left", "scale": 100, "opacity": 82}


def media_duration(path):
    # Include a trailing audio track when it is longer than the video stream.
    info = loads(invoke(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]))
    return max(inspect(path).duration, float(info["format"].get("duration", 0)))


def branding_timing(clips, fps, branding):
    first = sum(c.frames for c in takewhile(lambda c: c.movie_audio and c.role == "Opening", clips))
    if not clips or not branding.get("enabled") or not branding.get("path") or not Path(branding["path"]).is_file():
        return first, 0
    return first, ceil(Fraction(str(branding["duration"])) * fps)


def card_timing(clips, fps, branding, card, has_voice):
    if not has_voice or not card.get("enabled") or not any(card.get(key) for key in (*FIELDS, "poster")):
        return 0, 0
    narration = sum(c.frames for c in takewhile(lambda c: c.movie_audio, clips))
    first, brand_frames = branding_timing(clips, fps, branding)
    start = narration + (brand_frames if narration >= first else 0) + round(card.get("delay", 20) * fps)
    duration = min(round(card.get("duration", 8) * fps), sum(c.frames for c in clips) + brand_frames - start)
    return start, max(0, duration)


def json_request(url):
    try:
        with urlopen(Request(url, headers={"User-Agent": "Movie Review Studio"}), timeout=8) as response:
            return loads(response.read(1_000_000))
    except (OSError, ValueError):
        raise ValueError("Movie lookup is unavailable. You can enter the information manually.") from None


def lookup(cache, key, **query):
    if not key.strip():
        raise ValueError("Set an OMDb API key to search. Manual editing is available.")
    stamp = sha256(dumps(query, sort_keys=True).encode()).hexdigest()
    saved = cache / f"omdb-{stamp}.json"
    if saved.is_file():
        return loads(saved.read_text(encoding="utf-8"))
    result = json_request("https://www.omdbapi.com/?" + urlencode({"apikey": key.strip(), **query}))
    if result.get("Response") == "True":
        atomic_json(saved, result)
    return result


def lookup_poster(cache, raw):
    if not raw or raw == "N/A":
        return ""
    url = urlsplit(raw)
    if url.scheme != "https" or url.hostname not in {"m.media-amazon.com", "images-na.ssl-images-amazon.com",
                                                      "ia.media-imdb.com"}:
        return ""
    path = cache / f"poster-{sha256(raw.encode()).hexdigest()}.png"
    if path.is_file():
        return str(path)
    from PySide6.QtGui import QImage
    try:
        with urlopen(Request(raw, headers={"User-Agent": "Movie Review Studio"}), timeout=8) as response:
            image = QImage.fromData(response.read(8_000_000))
    except OSError:
        return ""
    return str(path) if not image.isNull() and image.save(str(path)) else ""


def movie_details(cache, key, imdb_id):
    found = lookup(cache, key, i=imdb_id)
    if found.get("Response") != "True":
        raise ValueError(found.get("Error", "The selected film could not be loaded."))
    names = {"title": "Title", "year": "Year", "genre": "Genre", "director": "Director",
             "country": "Country", "rating": "imdbRating"}
    fields = {name: found[field] for name, field in names.items()
              if found.get(field) and found[field] != "N/A"}
    poster = lookup_poster(cache, found.get("Poster"))
    if poster:
        fields["poster"] = poster
    return fields


def card_image(width, height, card, destination):
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter

    scale = card.get("scale", 100) / 100
    unit = max(1, round(min(width / 1280, height / 720) * 16 * scale))
    poster = QImage(card.get("poster", ""))
    edge = 2 * unit
    poster_width = 7 * unit if not poster.isNull() else 0
    box_width = min(width - 2 * edge, 38 * unit)
    box_height = min(height - 2 * edge, 13 * unit)
    image = QImage(box_width, box_height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    surface = QColor(26, 28, 31, round(255 * card.get("opacity", 82) / 100))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(surface)
    painter.drawRoundedRect(image.rect(), unit // 2, unit // 2)
    if poster_width:
        cover = poster.scaled(poster_width, box_height - 2 * unit,
                              Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        painter.drawImage(unit + (poster_width - cover.width()) // 2, (box_height - cover.height()) // 2, cover)
    left = edge + poster_width
    available = max(1, box_width - left - unit)
    title_font = QFont("Georgia")
    title_font.setPixelSize(round(unit * 2.4))
    painter.setFont(title_font)
    painter.setPen(QColor("#f6f1e7"))
    title = card.get("title") or card.get("original_title", "")
    text_box = QRect(left, unit, available, 6 * unit)
    painter.drawText(text_box, int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignVCenter), title)
    secondary = QFont("Segoe UI")
    secondary.setPixelSize(round(unit * 1.12))
    painter.setFont(secondary)
    metrics = QFontMetrics(secondary)
    rows = [
        "  ·  ".join(card[k] for k in ("year", "genre") if card.get(k)),
        "  ·  ".join(card[k] for k in ("director", "country") if card.get(k)),
        f'★  IMDb {card["rating"]}' if card.get("rating") else "",
    ]
    if card.get("original_title") and card["original_title"] != title:
        rows.insert(0, card["original_title"])
    y = 7 * unit
    for row in filter(None, rows):
        painter.setPen(QColor("#ceb582") if row.startswith("★") else QColor("#eee9df"))
        painter.drawText(left, y, metrics.elidedText(row, Qt.TextElideMode.ElideRight, available))
        y += round(1.35 * unit)
    painter.end()
    if not image.save(str(destination)):
        raise ValueError("The film information graphic could not be saved.")
    position = card.get("position", "Upper left")
    return (width - box_width - edge if position.endswith("right") else edge,
            height - box_height - edge if position.startswith("Lower") else edge)
