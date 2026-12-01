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
    "original_language": "Original language", "language": "Languages reported by OMDb",
    "runtime": "Runtime", "cast": "Main cast",
}
CARD_DEFAULTS = {"enabled": False, "delay": 20, "duration": 10, "entrance": 1.0, "exit": 0.9,
                 "position": "Lower left", "scale": 100, "opacity": 82, "animated": True}


def media_duration(path):
    # Include a trailing audio track when it is longer than the video stream.
    info = loads(invoke(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]))
    return max(inspect(path).duration, float(info["format"].get("duration", 0)))


def branding_timing(clips, fps, branding):
    first = sum(c.frames for c in takewhile(lambda c: c.movie_audio and c.role == "Opening", clips))
    if not clips or not branding.get("enabled") or not branding.get("path") or not Path(branding["path"]).is_file():
        return first, 0
    return first, ceil(Fraction(str(branding["duration"])) * fps)


def narration_start(clips, fps, branding, offset_frames=0):
    brand_at, brand_frames = branding_timing(clips, fps, branding)
    cursor = 0
    for clip in clips:
        if not clip.movie_audio:
            if offset_frames < clip.frames:
                frame = cursor + offset_frames
                return frame + (brand_frames if frame >= brand_at else 0)
            offset_frames -= clip.frames
        cursor += clip.frames
    return None


def card_timing(clips, fps, branding, card, has_voice, offset_frames=0):
    if not has_voice or not card.get("enabled") or not any(card.get(key) for key in (*FIELDS, "poster")):
        return 0, 0
    narration = narration_start(clips, fps, branding, offset_frames)
    if narration is None:
        return 0, 0
    _, brand_frames = branding_timing(clips, fps, branding)
    start = narration + round(card.get("delay", CARD_DEFAULTS["delay"]) * fps)
    duration = min(round(card.get("duration", CARD_DEFAULTS["duration"]) * fps),
                   sum(c.frames for c in clips) + brand_frames - start)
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
             "country": "Country", "rating": "imdbRating", "language": "Language", "runtime": "Runtime", "cast": "Actors"}
    fields = {name: found[field] for name, field in names.items()
              if found.get(field) and found[field] != "N/A"}
    poster = lookup_poster(cache, found.get("Poster"))
    if poster:
        fields["poster"] = poster
    return fields


def require_card_timing(clips, fps, branding, card, has_voice, offset_frames=0):
    """Report why an enabled card cannot be scheduled instead of omitting it."""
    if not card.get("enabled"):
        return 0, 0
    if not any(card.get(key) for key in (*FIELDS, "poster")):
        raise ValueError("Film information overlay is enabled. Enter film metadata or add a poster.")
    if not has_voice:
        raise ValueError("Film information overlay is enabled. Merge & Synchronize narration so its start is known.")
    narration = narration_start(clips, fps, branding, offset_frames)
    if narration is None:
        raise ValueError("Film information overlay is enabled but the timeline has no narrated picture.")
    start, frames = card_timing(clips, fps, branding, card, has_voice, offset_frames)
    requested = round(card.get("duration", CARD_DEFAULTS["duration"]) * fps)
    if requested <= 0:
        raise ValueError("Film information overlay duration must cover at least one video frame.")
    if frames < requested:
        raise ValueError("Film information overlay runs past the montage. Shorten its delay or duration in Film Information Manager.")
    return start, frames
