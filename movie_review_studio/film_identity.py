"""Resolve provider records against the imported feature before applying them."""
import re
import unicodedata


def clean(text):
    text = unicodedata.normalize("NFKC", str(text))
    for encoding in ("cp1252", "latin1"):
        try:
            text = text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
    return "".join(c for c in text if c != "\ufffd" and not unicodedata.category(c).startswith("C"))


def key(value):
    folded = unicodedata.normalize("NFKD", clean(value).casefold())
    return "".join(c for c in folded if c.isalnum())


def filename(stem):
    text = re.sub(r"^[\s._-]*(?:\[[^]]+\]\s*)+", "", clean(stem))
    text = re.sub(r"[._]+", " ", text).strip()
    year = re.search(r"(?<=\D)((?:18|19|20)\d{2})(?!\d)", text)
    title = text[:year.start()] if year else text
    title = re.split(r"(?i)\b(?:[48]k|(?:480|576|720|1080|2160)[pi]|web[ -]?(?:dl|rip)|blu[ -]?ray|"
                     r"b[dr]rip|dvdrip|[xh] ?26[45]|hevc|remux|hdr10?|aac|dts|yify|yts)\b", title)[0]
    return title.strip(" -()[]{}") or text, year[1] if year else ""


def minutes(value):
    match = re.search(r"(?:(\d+)\s*h\s*)?(\d+)\s*(?:min|m\b|$)", str(value), re.I)
    return int(match[1] or 0) * 60 + int(match[2]) if match else 0


def validate(record, expected, duration=0):
    imdb = expected.get("imdb_id", "").strip().lower()
    if imdb and (not re.fullmatch(r"tt\d{5,}", imdb) or imdb != record.get("imdb_id")):
        raise ValueError("IMDb ID mismatch. Check the selected record.")
    title = record.get("title", "")
    if (record.get("type", "movie").lower() != "movie"
            or re.search(r"\b(short|documentary)\b", record.get("genre", ""), re.I)
            or re.search(r"\b(trailer|making[ -]of|behind the scenes|featurette)\b", title, re.I)):
        raise ValueError("This record describes a documentary, short or promotional video.")
    runtime = minutes(record.get("runtime"))
    if duration and runtime and abs(runtime - duration / 60) > max(5, duration / 600):
        raise ValueError(f"Runtime mismatch. The file is {duration / 60:.1f} minutes and this record is {runtime} minutes.")
    if not imdb:
        names = {key(expected.get(k, "")) for k in ("title", "original_title")} - {""}
        aliases = {key(record.get(k, "")) for k in ("title", "original_title")}
        aliases.update(key(alias) for alias in record.get("aliases", ()))
        if names and not names.intersection(aliases):
            raise ValueError("Film title mismatch. Enter a translated or original title, or confirm the IMDb ID.")
        for field in ("year", "director"):
            if expected.get(field) and record.get(field) and key(expected[field]) != key(record[field]):
                raise ValueError(f"Film {field} mismatch. Check the record or use the IMDb ID.")


def change_card(old, new):
    """Discard inherited facts on a manual identity change. Keep graphic settings."""
    from .production import FIELDS, RESEARCH_FIELDS
    changed = any(old.get(k, "") != new.get(k, "") for k in ("title", "year", "imdb_id", "tmdb_id"))
    if not changed:
        return new
    result = new.copy()
    # Adding an identifier for an already confirmed record is enrichment.
    if (old.get("imdb_id") and old.get("imdb_id") == new.get("imdb_id")
            and all(old.get(k) == new.get(k) for k in ("title", "year"))):
        return result
    for field in (set(FIELDS) | set(RESEARCH_FIELDS) | {"poster"}) - {"title", "year"}:
        if new.get(field) == old.get(field):
            result[field] = ""
    return result
