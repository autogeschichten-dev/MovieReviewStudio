"""Public image provider requests and explicit license-review candidates."""
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import editorial, image_research, production
from .media import Cancelled, cancellation

USER_AGENT = "MovieReviewStudio/3.9 (https://github.com/autogeschichten-dev/MovieReviewStudio)"
COMMONS = "Wikimedia Commons"
TMDB = "TMDB"
OPENVERSE = "Openverse"
OFFICIAL = "Official publicity"
LICENSES = "cc0,pdm,by,by-sa"


def https_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 443)):
        raise ValueError("Use an HTTPS image or source URL without credentials or a custom port.")
    return parsed


def public_image(url, hosts=()):
    host = https_url(url).hostname
    if host in hosts:
        return
    if hosts:
        raise ValueError("The image URL redirects outside the provider’s approved domains.")
    if not all(ip_address(row[4][0]).is_global for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)):
        raise ValueError("Image URLs must resolve to public internet addresses.")


def fetch(url, *, limit, progress=None, image_hosts=None, bearer=""):
    https_url(url)

    class Redirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if image_hosts is None:
                if https_url(newurl).hostname != https_url(url).hostname:
                    raise ValueError("Provider API redirected to an unexpected host.")
            else:
                public_image(newurl, image_hosts)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    try:
        if image_hosts is not None:
            public_image(url, image_hosts)
        headers = {"User-Agent": USER_AGENT}
        if bearer:
            headers["Authorization"] = "Bearer " + bearer
        with build_opener(Redirect()).open(Request(url, headers=headers), timeout=10) as reply:
            total = int(reply.headers.get("Content-Length", "0") or 0)
            if total > limit:
                raise ValueError("The provider response exceeds the download limit.")
            data = bytearray()
            while chunk := reply.read(64 * 1024):
                stop = cancellation.get()
                if stop is not None and stop.is_set():
                    raise Cancelled()
                data.extend(chunk)
                if len(data) > limit:
                    raise ValueError("The provider response exceeds the download limit.")
                if progress:
                    progress(f"Downloading image · {min(100, len(data) * 100 // total)}%"
                             if total else f"Downloading image · {len(data) / 1024:.0f} KiB")
    except HTTPError as error:
        if error.code in (401, 403):
            raise ValueError(f"HTTP {error.code} from {https_url(url).hostname}. Check provider credentials and access.") from None
        raise ValueError(f"HTTP {error.code} from {https_url(url).hostname}.") from None
    except (URLError, OSError) as error:
        reason = str(getattr(error, "reason", error))
        if "tunnel" in reason.casefold():
            raise ValueError(f"Network proxy rejected access to {https_url(url).hostname} ({reason}).") from None
        raise ValueError(f"Could not reach {https_url(url).hostname}. Check the internet connection and proxy.") from None
    return bytes(data)


def request_json(url, *, bearer=""):
    payload = json.loads(fetch(url, limit=4_000_000, bearer=bearer))
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("The provider returned an API error.")
    return payload


def tmdb_auth(key, token=""):
    if not token and key.lstrip().startswith("eyJ"):
        raise ValueError("Use the TMDB API Read Access Token field for a bearer token.")
    if not token and not key.strip():
        raise ValueError("Enter a TMDB v3 API key or API Read Access Token.")
    return {"api_key": key.strip()} if not token else {}


def tmdb_connection(key, token=""):
    params = tmdb_auth(key, token)
    endpoint = "https://api.themoviedb.org/3/configuration?" + urlencode(params)
    data = request_json(endpoint, bearer=token) if token else request_json(endpoint)
    if "images" not in data:
        raise ValueError("TMDB returned an unexpected configuration response.")
    return "TMDB connection verified."


def omdb_connection(key):
    if not key:
        raise ValueError("Enter an OMDb API key.")
    data = request_json("https://www.omdbapi.com/?" + urlencode({"apikey": key, "i": "tt0166896"}))
    if data.get("Response") != "True":
        raise ValueError(data.get("Error", "OMDb refused the request."))
    return "OMDb connection verified."


def tmdb_images(cache, film, key, *, probe=False, token=""):
    params = tmdb_auth(key, token)
    if probe:
        tmdb_connection(key, token)
    details = production.tmdb_details(cache, key, imdb=film.get("imdb_id", ""), tmdb=film.get("tmdb_id", ""),
                                      title=film.get("title", ""), year=image_research.release_year(film),
                                      requester=request_json, token=token, choices=bool(film.get("imdb_id")))
    from .film_identity import MetadataUncertain, validate
    if "choices" in details:
        raise ValueError("The provider returned multiple image sources for this film.")
    imdb = film.get("imdb_id", "").strip().lower()
    matched_id = bool(imdb and imdb == (details.get("imdb_id") or "").lower())
    if not matched_id and image_research.release_year(details) != image_research.release_year(film):
        raise ValueError("The TMDB record does not match the saved release year.")
    try:
        validate(details, film)
    except MetadataUncertain:
        # A saved IMDb ID identifies the image source across edition differences.
        if not matched_id:
            raise
    movie_id = details["tmdb_id"]
    url = f"https://api.themoviedb.org/3/movie/{movie_id}/images?" + urlencode(params)
    data = request_json(url, bearer=token) if token else request_json(url)
    rows = []
    for group, category, label in (("backdrops", "stills", "Film still or backdrop"), ("posters", "publicity", "Poster")):
        for entry in data.get(group, ())[:40]:
            path = entry.get("file_path", "")
            if not re.fullmatch(r"/[\w.-]+\.(?:jpg|jpeg|png|webp)", path, re.I):
                continue
            rows.append(dict(description=f"{film['title']} · {label}", category=category, subject="", relevance="Verified TMDB film ID",
                             resolution=f"{entry.get('width', '?')} × {entry.get('height', '?')}",
                             url=f"https://www.themoviedb.org/movie/{movie_id}/images/{group}",
                             download=f"https://image.tmdb.org/t/p/original{path}",
                             thumbnail=f"https://image.tmdb.org/t/p/w342{path}", provider=TMDB,
                             movie_identity=image_research.identity_key(film), movie_year=image_research.release_year(film),
                             license="Rights holder authorization required", status="unknown"))
    return rows


def openverse(cache, query, *, scope=""):
    key = sha256(f"{scope}:{query}".encode()).hexdigest()
    path = cache / f"openverse-{key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    data = request_json("https://api.openverse.org/v1/images/?" +
                        urlencode({"q": query, "license": LICENSES, "page_size": 8, "mature": "false"}))
    rows = []
    for item in data.get("results", ()):
        if item.get("license") not in LICENSES.split(",") or not item.get("foreign_landing_url") or not item.get("url"):
            continue
        thumb = item.get("thumbnail") or ""
        rows.append(dict(title=item.get("title") or "", description=item.get("title") or "Licensed image",
                         url=item["foreign_landing_url"], download=item["url"], thumbnail=thumb, provider=OPENVERSE,
                         resolution=f"{item.get('width', '?')} × {item.get('height', '?')}", license=item["license"].upper(), license_url=item.get("license_url") or "",
                         attribution=item.get("creator") or "", status="unknown"))
    production.atomic_json(path, rows)
    return rows


def discovery(cache, film, cues, assets, key, progress, *, missing_only=False, token=""):
    rows, status = [], {}
    rejected = {}
    providers = (
        (COMMONS, lambda: image_research.research(cache, film, cues, assets, editorial.commons, progress,
                                                missing_only=missing_only, rejected=rejected)),
        (TMDB, lambda: tmdb_images(cache, film, key, token=token)),
        (OPENVERSE, lambda: image_research.research(cache, film, cues, assets, openverse, progress,
                                                  missing_only=missing_only, rejected=rejected)),
    )
    known = {row.get("download") for row in assets}
    for name, search in providers:
        if name == TMDB and not (key or token):
            status[name] = "Set an API key to search TMDB."
            continue
        progress(f"Searching {name}…")
        try:
            found = search()
        except (ValueError, OSError) as error:
            status[name] = str(error)
            continue
        status[name] = f"{len(found)} candidates passed metadata checks."
        for row in found:
            if row["download"] not in known:
                rows.append(dict(row, provider=name, status="unknown"))
                known.add(row["download"])
    priority = {"stills": 0, "publicity": 0, "behind the scenes": 1, "director": 2, "actor": 2}
    rows.sort(key=lambda row: priority.get(row.get("category"), 3))
    status["Results"] = (f"{sum(row.get('category') in image_research.FILM_CATEGORIES for row in rows)} film-specific · "
                         f"{sum(row.get('category') not in image_research.FILM_CATEGORIES for row in rows)} contextual")
    if rejected:
        status["Rejected"] = " · ".join(f"{count} {reason}" for reason, count in sorted(rejected.items()))
    return rows[:80], status


def connections(key, progress, *, token=""):
    checks = [(COMMONS, "https://commons.wikimedia.org/w/api.php?action=query&meta=siteinfo&format=json"),
              (OPENVERSE, "https://api.openverse.org/v1/images/?q=Tokyo&page_size=1")]
    if key:
        checks.append((TMDB, "https://api.themoviedb.org/3/configuration?" + urlencode({"api_key": key})))
    result = {}
    for name, endpoint in checks:
        progress(f"Testing {name}…")
        try:
            payload = request_json(endpoint)
            expected = {COMMONS: "query", OPENVERSE: "results", TMDB: "images"}[name]
            if expected not in payload:
                raise ValueError("The endpoint returned an unexpected response.")
        except (ValueError, OSError) as error:
            result[name] = str(error)
        else:
            result[name] = "Connected · live API response verified"
    if token:
        try:
            result[TMDB] = tmdb_connection("", token)
        except ValueError as error:
            result[TMDB] = str(error)
    elif not key:
        result[TMDB] = "Set an API key or read token to test TMDB."
    return result


def official(film, page, image, description):
    if not image_research.identity_key(film):
        raise ValueError("Confirm the selected film in Film Information Manager.")
    https_url(page)
    https_url(image)
    return dict(provider=OFFICIAL, url=page, download=image, description=description,
                movie_identity=image_research.identity_key(film), movie_year=image_research.release_year(film),
                category="publicity", status="unknown", license="Review the rights holder’s terms")


def recover_downloaded_asset(cache, asset, project_directory=None):
    """Relink a saved record to a provable local copy without changing documented rights."""
    recovered = editorial.normalize_rights(asset)
    original = Path(asset["path"]) if asset.get("path") else None
    if original and original.is_absolute() and original.is_file():
        return recovered
    candidates = []
    if original and not original.is_absolute() and project_directory:
        candidates.append((project_directory / original, False))
    if asset.get("download"):
        name = sha256(asset["download"].encode()).hexdigest()
        candidates.append((cache / f"research-asset-{name}.png", True))
    if original and original.name.startswith(("research-asset-", "editorial-")):
        candidates.append((cache / original.name, False))
    expected = asset.get("signature")
    for path, provider_copy in candidates:
        if not path.is_file() or expected is None and not provider_copy:
            continue
        try:
            signature = editorial.image_signature(path)
        except (OSError, ValueError):
            continue
        if expected is None or signature == expected:
            return dict(recovered, path=str(path.resolve()), signature=signature)
    return recovered


def image_path(cache, row, *, thumbnail=False, progress=None):
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QImage

    url = row.get("thumbnail") if thumbnail else row.get("download")
    if not url:
        raise ValueError("The provider did not supply a thumbnail.")
    host = {COMMONS: ("upload.wikimedia.org",), TMDB: ("image.tmdb.org",)}.get(row.get("provider"), ())
    if thumbnail and row.get("provider") == OPENVERSE:
        host = ("api.openverse.org",)
    path = cache / f"research-{'thumb' if thumbnail else 'asset'}-{sha256(url.encode()).hexdigest()}.png"
    if not path.is_file():
        image = QImage.fromData(fetch(url, limit=2_000_000 if thumbnail else 18_000_000,
                                      progress=progress, image_hosts=host))
        if image.isNull():
            raise ValueError("The provider did not return a decodable image.")
        if thumbnail:
            image = image.scaled(QSize(180, 104), Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        with NamedTemporaryFile(dir=cache, suffix=".png", delete=False) as handle:
            pending = Path(handle.name)
        try:
            if not image.save(str(pending)):
                raise ValueError("The image cache could not be written.")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return path


def download(cache, row, progress):
    path = image_path(cache, row, progress=progress)
    return dict(row, path=str(path), signature=editorial.image_signature(path))
