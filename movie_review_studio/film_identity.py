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


class MetadataUncertain(ValueError):
    """The user can confirm a record with inconclusive identity evidence."""


def validate(record, expected, duration=0):
    imdb = expected.get("imdb_id", "").strip().lower()
    record_id = (record.get("imdb_id") or "").strip().lower()
    if imdb and (not re.fullmatch(r"tt[0-9]{5,}", imdb) or record_id and imdb != record_id):
        raise ValueError("IMDb ID mismatch. Check the selected record.")
    matched_id = bool(imdb and imdb == record_id)
    runtime = minutes(record.get("runtime"))
    kind = (record.get("type") or "movie").strip().lower()
    title = record.get("title", "")
    bonus = re.search(r"\b(?:trailer|making[ -]of|behind[ -]the[ -]scenes|featurette|"
                      r"bonus (?:material|feature)|promotional (?:video|film)|interview with)\b", title, re.I)
    short = re.search(r"\bshort\b", record.get("genre", ""), re.I) or 0 < runtime <= 40
    if not matched_id and (bonus or short or kind in {"episode", "series", "short", "trailer", "video game"}):
        raise ValueError("This record appears to be a short, series entry or bonus material.")
    warnings = []
    if imdb and not record_id:
        warnings.append("The provider did not return an IMDb ID.")
    if bonus or short or kind not in {"movie", "film", "documentary", "tv movie"}:
        warnings.append("The provider record may describe a different type of release.")
    names = {key(expected.get(k, "")) for k in ("title", "original_title")} - {""}
    aliases = {key(record.get(k, "")) for k in ("title", "original_title")}
    aliases.update(key(alias) for alias in record.get("aliases", ()))
    title_mismatch = bool(names and not names.intersection(aliases))
    if not matched_id and title_mismatch:
        warnings.append("Film title mismatch.")
    for field in ("year", "director"):
        if expected.get(field) and record.get(field) and key(expected[field]) != key(record[field]):
            warnings.append(f"Film {field} mismatch.")
    if duration and runtime:
        imported_minutes = duration / 60
        tolerance = max(8, imported_minutes * (.15 if matched_id else .10))
        if abs(runtime - imported_minutes) > tolerance:
            if not matched_id and title_mismatch and abs(runtime - imported_minutes) > imported_minutes * .25:
                raise ValueError("The title and runtime identify a different film or bonus feature.")
            warnings.append(f"Runtime mismatch. The file is {imported_minutes:.1f} minutes "
                            f"and this record is {runtime} minutes.")
    if warnings:
        raise MetadataUncertain("\n".join(warnings))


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
