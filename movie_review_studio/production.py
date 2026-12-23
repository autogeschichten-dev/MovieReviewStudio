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
RESEARCH_FIELDS = {"synopsis": "Synopsis", "imdb_id": "IMDb ID", "tmdb_id": "TMDB ID",
                   "locations": "Filming locations", "characters": "Character names"}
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
    saved = cache / f"omdb-v2-{stamp}.json"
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
    found = lookup(cache, key, i=imdb_id, plot="full")
    if found.get("Response") != "True":
        raise ValueError(found.get("Error", "The selected film could not be loaded."))
    names = {"title": "Title", "year": "Year", "genre": "Genre", "director": "Director",
             "country": "Country", "rating": "imdbRating", "language": "Language", "runtime": "Runtime", "cast": "Actors",
             "synopsis": "Plot", "imdb_id": "imdbID"}
    fields = {name: found[field] for name, field in names.items()
              if found.get(field) and found[field] != "N/A"}
    if found.get("imdbID") and found["imdbID"].lower() != imdb_id.lower():
        raise ValueError("IMDb ID mismatch. Check the selected record.")
    if found.get("Type", "movie") != "movie":
        fields["type"] = found["Type"]
    poster = lookup_poster(cache, found.get("Poster"))
    if poster:
        fields["poster"] = poster
    return fields


def tmdb_details(cache, key, *, imdb="", tmdb="", title="", year="", requester=None, token="", choices=False):
    """Enrich the selected film through an explicit external ID."""
    import re

    from .image_providers import tmdb_auth
    auth = tmdb_auth(key, token)
    if imdb:
        tmdb = ""
    if ((not imdb and not tmdb and (not title or not re.fullmatch(r"[0-9]{4}", year))) or (imdb and not re.fullmatch(r"tt\d{5,}", imdb))
            or (tmdb and not re.fullmatch(r"[0-9]+", tmdb))):
        raise ValueError("Enter a valid IMDb or TMDB ID, or confirm the title and four-digit release year.")
    stamp = sha256(dumps([imdb, tmdb, title, year]).encode()).hexdigest()
    cache_path = cache / f"tmdb-movie-v2-{stamp}.json"
    if cache_path.is_file():
        return loads(cache_path.read_text(encoding="utf-8"))

    def request(path, **params):
        url = "https://api.themoviedb.org/3/" + path + "?" + urlencode({**auth, **params})
        if token:
            from .image_providers import request_json
            return (requester or request_json)(url, bearer=token)
        return (requester or json_request)(url)

    if not tmdb:
        if imdb:
            found = request(f"find/{imdb}", external_source="imdb_id").get("movie_results", ())
        else:
            from .film_identity import key as normalize
            by_year = [row for row in request("search/movie", query=title, year=year).get("results", ())
                       if row.get("release_date", "")[:4] == year]
            # TMDB sometimes returns only a localized title in the search list.
            # Verify alternative titles from the full record before accepting it.
            found = [row for row in by_year if normalize(title) in
                     {normalize(row.get("title", "")), normalize(row.get("original_title", ""))}] or by_year
        if choices and len(found) > 1:
            return {"choices": found}
        if len(found) != 1:
            raise ValueError("TMDB did not return a unique film. Confirm title and year or enter its ID.")
        tmdb = str(found[0]["id"])
    movie = request(f"movie/{tmdb}", append_to_response="credits,external_ids,alternative_titles")
    if str(movie.get("id")) != tmdb or imdb and movie.get("imdb_id") != imdb:
        raise ValueError("The TMDB film does not match the selected external IDs.")
    credits = movie.get("credits", {})
    actors = credits.get("cast", ())[:8]
    values = {
        "title": movie.get("title", ""), "original_title": movie.get("original_title", ""),
        "year": movie.get("release_date", "")[:4], "original_language": movie.get("original_language", ""),
        "synopsis": movie.get("overview", ""), "imdb_id": movie.get("imdb_id") or "", "tmdb_id": tmdb,
        "director": ", ".join(person["name"] for person in credits.get("crew", ()) if person.get("job") == "Director"),
        "cast": ", ".join(person["name"] for person in actors),
        "characters": ", ".join(person["character"] for person in actors if person.get("character")),
        "genre": ", ".join(item["name"] for item in movie.get("genres", ())),
        "country": ", ".join(item["name"] for item in movie.get("production_countries", ())),
    }
    if movie.get("runtime"):
        values["runtime"] = f"{movie['runtime']} min"
    values["aliases"] = [row["title"] for row in movie.get("alternative_titles", {}).get("titles", []) if row.get("title")]
    from .film_identity import validate
    if not choices:
        validate(values, {"imdb_id": imdb, "title": title, "year": year})
    enriched = {name: value for name, value in values.items() if value}
    atomic_json(cache_path, enriched)
    return enriched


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
