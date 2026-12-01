"""Non-linear picture ordering and frame-aligned narration stills."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from json import loads
from pathlib import Path
from statistics import median
import re
from urllib.parse import urlencode

import cv2
import numpy as np

from .analysis import atomic_json
from .model import adjacent_conflict, timeline_entries
from .production import branding_timing

APPROVED = {"authorized", "documented exception"}
MOTIONS = ("Push in", "Pull out", "Pan across", "Tilt up")
REGIONS = ("Beginning", "Middle", "End")
STOP = set("about after again also among and are before been being but can could does during for from have having into its just like more most near only other over same some than that the their them then there these they this those through too under upon very was were what when where which while who will with would your".split())


def region(clip, source_frames):
    return min(2, (clip.start + clip.end) * 3 // (2 * source_frames))


def reorder(clips, fps, source_frames, gap, *, sections=()):
    """Swap independent fragments within each existing audio run, preserving all audio joins."""
    result = list(clips)
    if any(clip.highlight or clip.gap for clip in clips):
        return result
    assigned = {(a, b): part.id for part in sections for a, b, _ in part.evidence}

    def run_key(clip):
        section = assigned.get((clip.start, clip.end)) if not clip.movie_audio else None
        return clip.movie_audio, clip.role, section

    start = 0
    while start < len(result):
        key = run_key(result[start])
        end = start + 1
        while end < len(result) and run_key(result[end]) == key:
            end += 1
        for i in range(start, end - 1):
            left = result[i - 1] if i else None
            current = result[i]
            desired = (region(left, source_frames) + 2) % 3 if left else 2
            if current.locked or region(current, source_frames) == desired:
                continue
            options = sorted(range(i + 1, end), key=lambda j: ((region(result[j], source_frames) - desired) % 3, j))
            for j in options:
                if result[j].locked or region(result[j], source_frames) == region(current, source_frames):
                    continue
                result[i], result[j] = result[j], current
                joins = {i - 1, i, j - 1, j}
                if all(not adjacent_conflict(result[k], result[k + 1], fps, gap)
                       for k in joins if 0 <= k < len(result) - 1):
                    break
                result[i], result[j] = current, result[i]
        start = end
    return result


def words(value):
    return set(re.findall(r"[^\W_]{3,}", value.casefold())) - STOP


@dataclass(frozen=True)
class Still:
    row: int
    count: int
    position: int
    frames: int
    path: str
    motion: str
    section: str
    url: str
    status: str
    license: str
    attribution: str
    narration: str = ""


def image_signature(path):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QImageReader
    reader = QImageReader(str(path))
    size = reader.size()
    if size.width() < 720 or size.height() < 480:
        raise ValueError("Use an image of at least 720 × 480 pixels.")
    reader.setScaledSize(size.scaled(384, 384, Qt.AspectRatioMode.KeepAspectRatio))
    photo = reader.read().convertToFormat(QImage.Format.Format_Grayscale8)
    if photo.isNull():
        raise ValueError(f"Could not decode {Path(path).name}.")
    pixels = np.frombuffer(photo.constBits(), np.uint8).reshape(photo.height(), photo.bytesPerLine())[:, :photo.width()]
    coeff = cv2.dct(cv2.resize(pixels, (32, 32)).astype(np.float32))[:8, :8].ravel()
    return sum(1 << i for i, active in enumerate(coeff > np.median(coeff[1:])) if active)


def subject_anchor(path):
    """Estimate a stable crop anchor from concentrated image detail."""
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QImage, QImageReader

    reader = QImageReader(str(path))
    reader.setScaledSize(reader.size().scaled(QSize(240, 240), Qt.AspectRatioMode.KeepAspectRatio))
    picture = reader.read().convertToFormat(QImage.Format.Format_Grayscale8)
    if picture.isNull():
        return .5, .48
    pixels = np.frombuffer(picture.constBits(), np.uint8).reshape(picture.height(), picture.bytesPerLine())[:, :picture.width()]
    detail = np.abs(cv2.Laplacian(cv2.GaussianBlur(pixels, (5, 5), 0), cv2.CV_32F))
    # Suppress edges from borders and favor the interior when framing is ambiguous.
    detail[:picture.height() // 10] = 0
    detail[-picture.height() // 10:] = 0
    detail[:, :picture.width() // 10] = 0
    detail[:, -picture.width() // 10:] = 0
    if not detail.sum():
        return .5, .48
    y, x = np.indices(detail.shape)
    return tuple(float(np.clip((axis * detail).sum() / detail.sum() / length, .2, .8))
                 for axis, length in ((x, picture.width()), (y, picture.height())))


def approved_image(asset):
    return asset.get("status") in APPROVED and bool((asset.get("note") or "").strip())


def plan(clips, fps, branding, config, sections, gap, *, strict=False, film=None, timed=()):
    from .image_research import asset_eligible, relevance

    film = film or {}
    entries = timeline_entries(clips, fps)
    brand_at, brand_frames = branding_timing(clips, fps, branding)
    total = sum(c.frames for c in clips) + brand_frames
    percentage = config.get("coverage", 20)
    lower, upper = max(19, percentage - 1), min(21, percentage + 1)
    target = round(Fraction(total * percentage, 100))
    stats = {"total_frames": total, "image_frames": 0, "image_coverage": 0.0,
             "target_image_frames": target, "duplicates_rejected": 0}
    if not config.get("enabled") or not total:
        return (), stats
    if config.get("movie_rights") not in APPROVED:
        if strict:
            raise ValueError("Document permission or a copyright-exception basis for the movie in Visual Editor.")
        return (), stats
    by_range = {(a, b): section for section in sections for a, b, _ in section.evidence}
    by_id = {section.id: section for section in sections}
    opportunities = []
    for index, entry in enumerate(entries):
        clip = entry.segment
        if clip.movie_audio or clip.gap or clip.locked or clips[entry.edit_index].highlight:
            continue
        section = by_range.get((clip.start, clip.end))
        size = clip.frames
        for stop in range(index + 1, len(entries) + 1):
            if size > Fraction(17, 2) * fps:
                break
            if size >= Fraction(9, 2) * fps:
                if not (index and stop < len(entries) and adjacent_conflict(
                        entries[index - 1].segment, entries[stop].segment, fps, gap)):
                    center = entry.position + Fraction(size, 2)
                    spoken = " ".join(text for first, last, text in timed
                                      if first < center + fps and last > center - fps
                                      and first < entry.position + size and last > entry.position)
                    opportunities.append((index, stop, entry.position, size, section, spoken))
            if stop == len(entries):
                break
            nxt = entries[stop]
            part = nxt.segment
            if (part.movie_audio or part.gap or part.locked or clips[nxt.edit_index].highlight
                    or (not timed and by_range.get((part.start, part.end)) != section)
                    or entry.position < brand_at <= nxt.position):
                break
            size += part.frames

    matches = []
    seen = []
    pinned = config.get("image_positions", {})
    suppressed = set(config.get("excluded_images", ()))
    occupied = set(pinned.values())
    for image in config.get("assets", []):
        if (image.get("path") in suppressed or not approved_image(image) or not Path(image.get("path", "")).is_file()
                or not asset_eligible(image, film)):
            continue
        researched = bool(image.get("category"))
        if researched and not timed:
            continue
        signature = image.get("signature")
        if signature is not None and any((signature ^ prior).bit_count() <= 8 for prior in seen):
            stats["duplicates_rejected"] += 1
            continue
        if signature is not None:
            seen.append(signature)
        assigned = by_id.get(image.get("section"))
        tags = words(image.get("description", ""))
        options = []
        for row, stop, start, length, section, spoken in opportunities:
            position = start + (brand_frames if start >= brand_at else 0)
            desired = pinned.get(image["path"])
            if desired is None and any(position < end and start < position + length
                                       for start, end in config.get("excluded_image_ranges", ())):
                continue
            if (desired is not None and position != desired) or (desired is None and position in occupied):
                continue
            if assigned and not timed and section != assigned:
                continue
            score = len(tags & words(section.text)) if section else 0
            if image.get("section") == "Manual narration match":
                score = int(image.get("start") is not None)
            elif image.get("section") and not assigned:
                continue
            first, last = image.get("start"), image.get("end")
            if first is not None and (start < first * fps or (start + length) > last * fps):
                continue
            if timed and image.get("section") != "Manual narration match":
                score = relevance(image, spoken, film)
                if assigned and not score:
                    score = len(words(assigned.text) & words(spoken)) if not researched else 0
            if score or assigned and not timed:
                options.append((row, stop, start, length, section, score))
        if options:
            matches.append((image, options))

    def schedule(favor_duration, candidates):
        matches = candidates.copy()
        chosen = []
        covered = 0
        typical = median(item[3] for item in opportunities) if opportunities else 6 * fps
        desired_count = max(1, round(target / typical))
        while matches and (covered < target or any(image["path"] in pinned for image, _ in matches)):
            # Spread placements over the whole edit, including when only a few sections have imagery.
            desired = total * (len(chosen) + .5) / max(desired_count, len(chosen) + 1)
            options = [((-3 if matches[n][0]["path"] in pinned else 0) + abs(start - desired) / total - min(score, 10) * .02 - favor_duration * float(length / fps), n, row, stop, start, length, section)
                       for n, (_, items) in enumerate(matches) for row, stop, start, length, section, score in items
                       if all(stop < other.row or row > other.row + other.count for other in chosen)
                       and (covered + length) * 100 <= total * upper]
            if not options:
                break
            _, n, row, stop, start, length, section = min(options, key=lambda item: item[:6])
            image, _ = matches.pop(n)
            position = start + (brand_frames if start >= brand_at else 0)
            chosen.append(Still(row, stop - row, position, length, image["path"], image.get("motion", MOTIONS[0]),
                                section.id if section and image.get("section") != "Manual narration match"
                                else image.get("section") or image.get("subject") or "Timed narration",
                                image.get("url", ""), image["status"],
                                image.get("license", ""), image.get("attribution", ""),
                                next((text for r, end, _, _, _, text in opportunities if r == row and end == stop), "")
                                or (section.text if section else "")))
            covered += length
        return chosen, covered

    chosen, covered = schedule(0, matches)
    if covered * 100 < total * lower:
        for preference in (.12, .32, 1.0):
            alternative, length = schedule(preference, matches)
            if length > covered:
                chosen, covered = alternative, length
            if covered * 100 >= total * lower:
                break
    coverage = 100 * covered / total
    stats.update(image_frames=covered, image_coverage=coverage)
    if strict and not lower <= coverage <= upper:
        raise ValueError(f"Image coverage is {coverage:.1f}%. Add distinct approved images matched to narration "
                         f"to reach {lower}–{upper}% of the complete export.")
    return tuple(sorted(chosen, key=lambda still: still.row)), stats


def commons(cache, query, *, scope=""):
    """Discover Commons originals with provenance. Approval remains an editorial decision."""
    if not query.strip():
        return []
    key = sha256(f"v3:{scope}:{query.strip()}".encode()).hexdigest()
    saved = cache / f"commons-{key}.json"
    if saved.is_file():
        return loads(saved.read_text(encoding="utf-8"))
    parameters = dict(action="query", generator="search", gsrnamespace=6, gsrsearch=query + " filetype:bitmap",
                      gsrlimit=18, prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=1600, format="json", maxlag=5)
    url = "https://commons.wikimedia.org/w/api.php?" + urlencode(parameters)
    from .image_providers import request_json
    payload = request_json(url)
    rows = []
    for page in payload.get("query", {}).get("pages", {}).values():
        if not page.get("imageinfo"):
            continue
        info = page["imageinfo"][0]
        metadata = info.get("extmetadata", {})
        def field(key):
            from html import unescape
            return unescape(re.sub(r"<[^>]+>", "", metadata.get(key, {}).get("value", ""))).strip()
        rows.append(dict(title=page.get("title", ""), categories=field("Categories"), resolution=f"{info.get('width', '?')} × {info.get('height', '?')}", description=field("ImageDescription")[:450] or page.get("title", "").removeprefix("File:"), url=info.get("descriptionurl", ""),
                         download=info.get("url", ""), thumbnail=info.get("thumburl", ""), license=field("LicenseShortName"),
                         license_url=field("LicenseUrl"), attribution=field("Artist"), status="unknown"))
    atomic_json(saved, rows)
    return rows
