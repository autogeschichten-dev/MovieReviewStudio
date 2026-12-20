"""Film identity, Commons query planning and narration-timed image evidence."""
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, floor
import json
import re
import unicodedata

from .render_clock import RATE

FILM_CATEGORIES = {"stills", "behind the scenes", "publicity"}


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(text)).casefold()))


def contains(text, phrase):
    phrase = normalize(phrase)
    return bool(phrase) and f" {phrase} " in f" {normalize(text)} "


def names(value):
    return [item.strip() for item in re.split(r"[,;\n]", value or "") if item.strip()]


def identity_key(card):
    imdb = normalize(card.get("imdb_id", ""))
    tmdb = normalize(card.get("tmdb_id", ""))
    if imdb:
        return f"imdb:{imdb}"
    if tmdb:
        return f"tmdb:{tmdb}"
    title, year = normalize(card.get("title", "")), release_year(card)
    return f"title:{title}:{year}" if title and year else ""


def release_year(card):
    match = re.search(r"\b(?:18|19|20)\d{2}\b", card.get("year", ""))
    return match[0] if match else ""


def asset_eligible(asset, card):
    bound = asset.get("movie_identity")
    if not bound:
        return True
    if bound == identity_key(card):
        return asset.get("movie_year", release_year(card)) == release_year(card)
    scheme, _, identifier = bound.partition(":")
    if scheme == "title":
        return identifier in {f"{normalize(card.get(field, ''))}:{release_year(card)}"
                              for field in ("title", "original_title")}
    return (scheme in {"imdb", "tmdb"} and identifier == normalize(card.get(f"{scheme}_id", ""))
            and asset.get("movie_year", release_year(card)) == release_year(card))


@dataclass(frozen=True)
class Query:
    category: str
    text: str
    subject: str = ""


def queries(card, cues=()):
    title, year = card.get("title", "").strip(), release_year(card)
    if not title or not year:
        raise ValueError("Confirm the official title and release year in Film Information Manager.")
    directors = names(card.get("director"))
    cast = names(card.get("cast"))[:4]
    locations = names(card.get("locations"))[:4]
    film = f'"{title}" {year}'
    result = [
        Query("stills", f"{film} film stills"),
        Query("stills", f"{film} movie photographs"),
        Query("publicity", f"{film} poster"),
        Query("publicity", f"{film} press photos"),
        Query("behind the scenes", f'{film} {" ".join(directors[:1])} behind the scenes'),
        Query("publicity", f"{film} official publicity"),
    ]
    for alias in (card.get("original_title", ""), card.get("imdb_id", ""),
                  f'TMDB {card["tmdb_id"]}' if card.get("tmdb_id") else ""):
        if alias and normalize(alias) != normalize(title):
            result.append(Query("stills", f'"{alias}" film'))
    result.extend(Query("director", f'"{name}" director photograph', name) for name in directors[:2])
    result.extend(Query("actor", f'"{name}" actor portrait', name) for name in cast)
    result.extend(Query("location", f'"{place}" photograph', place) for place in locations)
    spoken = " ".join(cue["text"] for cue in cues)
    # Only send the specific shared topic to the provider, never the narration.
    for topic in ("public toilets", "urban parks", "tea ceremony", "street photography",
                  "temple architecture", "commuter trains", "film cameras", "street markets"):
        if contains(spoken, topic) and contains(card.get("synopsis", ""), topic):
            result.append(Query("context", f'"{topic}" {card.get("country", "").split(",")[0]} photograph', topic))
    for subject in (*cast, *names(card.get("characters"))[:3]):
        if contains(spoken, subject):
            result.append(Query("stills", f'{film} "{subject}"', subject))
    for cue in cues:
        topic = str(cue.get("research_topic", "")).strip()
        if topic and contains(spoken, topic):
            result.append(Query("context", f'"{topic}" photograph', topic))
    return tuple(dict.fromkeys(result))


def vetted(row, query, card):
    text = " ".join(str(row.get(field, "")) for field in ("title", "description", "categories"))
    base = dict(row, category=query.category, subject=query.subject)
    # Exif/upload years do not prove a film's release year. Require attribution
    # to a specific title and corroborating release or external-ID evidence.
    if query.category in FILM_CATEGORIES:
        if query.subject and not contains(text, query.subject):
            return None
        year = release_year(card)
        titles = [card.get("title", ""), card.get("original_title", "")]
        ids = [card.get("imdb_id", ""), f'TMDB {card["tmdb_id"]}' if card.get("tmdb_id") else ""]
        stated_imdb = set(re.findall(r"\btt\d{5,}\b", text.casefold()))
        stated_tmdb = set(re.findall(r"\btmdb(?:\s+(?:id|movie))?[ /:#]+(\d+)\b", text.casefold()))
        if ((stated_imdb and card.get("imdb_id") and card["imdb_id"].lower() not in stated_imdb)
                or (stated_tmdb and card.get("tmdb_id") and str(card["tmdb_id"]) not in stated_tmdb)):
            return None
        attributed = " ".join(str(row.get(field, "")) for field in ("title", "description"))
        anchored = any(contains(row.get("title", ""), title) or
                       bool(re.search(rf"(?:from|for|of|on set of) (?:the film )?{re.escape(normalize(title))}\b",
                                      normalize(row.get("description", "")))) for title in titles if title)
        if not anchored and not any(contains(attributed, item) for item in ids if item):
            return None
        years = set()
        for title in filter(None, titles):
            years.update(re.findall(rf"{re.escape(normalize(title))} (?:film )?((?:18|19|20)\d{{2}})\b", normalize(text)))
        if years - {year} or not (year in years or any(contains(text, item) for item in ids if item)):
            return None
        return dict(base, movie_identity=identity_key(card), movie_year=year, relevance="Film title and identity evidence")
    if not contains(text, query.subject):
        return None
    if query.category in {"actor", "director"}:
        occupation = {"actor", "actress", "film", "cinema"} if query.category == "actor" else {"director", "filmmaker", "film"}
        if not occupation.intersection(normalize(text).split()):
            return None
    return dict(base, relevance="Named narration subject")


def research(cache, card, cues, assets, search, progress, *, missing_only=False, rejected=None):
    active = [asset for asset in assets if asset_eligible(asset, card)
              and asset.get("status") in {"authorized", "documented exception"}]
    completed = {(row.get("category"), row.get("subject", "")) for row in active}
    candidates = {}
    seen = {row.get("url") for row in active}
    counted = set()
    pending = list(queries(card, cues))
    rank = {"stills": 0, "publicity": 0, "behind the scenes": 1, "director": 2, "actor": 2}
    pending.sort(key=lambda query: ((query.category, query.subject) in completed, rank.get(query.category, 3)))
    if missing_only:
        pending = [query for query in pending if (query.category, query.subject) not in completed]
    scope = sha256(json.dumps(["verified-v2", identity_key(card), sorted((k, str(v)) for k, v in card.items()
                    if k in {"title", "original_title", "year", "director", "cast", "locations"})]).encode()).hexdigest()
    for number, query in enumerate(pending, 1):
        progress(f"Researching {query.category} · {number}/{len(pending)}")
        for row in search(cache, query.text, scope=scope):
            found = vetted(row, query, card)
            if found and row.get("url") and row.get("download") and row["url"] not in seen:
                candidates.setdefault(row["url"], found)
            elif not found and rejected is not None and row.get("url") not in counted:
                reason = "unverified film identity" if query.category in FILM_CATEGORIES else "unmatched subject"
                rejected[reason] = rejected.get(reason, 0) + 1
                counted.add(row.get("url"))
        if len(candidates) >= 80:
            break
    return list(candidates.values())


def project_cues(cues, schedule, fps):
    """Map subtitles on the merged recording clock to pre-branding video frames."""
    result = []
    for position, first, last in schedule:
        for cue in cues:
            start = max(first, round(cue["start"] * RATE))
            end = min(last, round(cue["end"] * RATE))
            if end > start and cue.get("text", "").strip():
                result.append((floor((position + start - first) * fps / RATE),
                               ceil((position + end - first) * fps / RATE), cue["text"]))
    return tuple(sorted(result))


def relevance(asset, spoken, card):
    if not spoken:
        return 0
    category = asset.get("category")
    subject = asset.get("subject", "")
    if subject:
        if contains(spoken, subject):
            return 4
        if category in {"director", "actor"}:
            surname = subject.split()[-1] if subject.split() else ""
            associated = names(card.get("director" if category == "director" else "cast"))
            if (len(surname) >= 4 and sum(person.split()[-1].casefold() == surname.casefold() for person in associated) == 1
                    and contains(spoken, surname)):
                return 3
        return 0
    if category in FILM_CATEGORIES:
        references = [card.get("title", ""), card.get("original_title", "")]
        references.extend(names(card.get("characters")))
        if any(contains(spoken, name) for name in references):
            return 3
    from .editorial import words
    shared = words(asset.get("description", "")) & words(spoken)
    return len(shared) if len(shared) >= 2 else 0
