"""Decode the entire source and index shot-contained edit candidates."""
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scenedetect.detectors import ContentDetector

from . import footage
from .media import Media, ffmpeg, frame_clock, identity, invoke, source_cache_key, tool_path, video_seek
from .model import Clip, MAX_CLIP_SECONDS, Signature, adjacent_conflict, highlight_cuts, overlaps, validate

WIDTH, HEIGHT = 320, 180
FRAME_BYTES = WIDTH * HEIGHT * 3
VERSION = "analysis-12"
THUMBNAIL_VERSION = "analysis-6"


@dataclass(frozen=True)
class Analysis:
    frames: int
    offset: float
    candidates: list[Clip]
    shot_starts: tuple[int, ...] = ()
    rejected: tuple[dict, ...] = ()
    recovered: tuple[int, ...] = ()
    restored: tuple[tuple[int, int], ...] = ()

    def rejection_counts(self):
        from collections import Counter
        return dict(Counter(row["classification"] for row in self.rejected))

    def rejection_summary(self):
        kinds = self.rejection_counts()
        return ", ".join(f"{count} {kind.lower().replace('_', ' ')}" for kind, count in sorted(kinds.items()))


def thumbnail_path(cache: Path, source_key: str, frame: int) -> Path:
    return cache / f"{THUMBNAIL_VERSION}-{source_key}-thumbs" / f"{frame}.jpg"


def save_thumbnail(cache: Path, source_key: str, index: int, frame: np.ndarray):
    path = thumbnail_path(cache, source_key, index)
    path.parent.mkdir(exist_ok=True)
    image = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
    encoded, data = cv2.imencode(".jpg", image)
    if encoded:
        path.write_bytes(data.tobytes())


def signature(frame: np.ndarray) -> Signature:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thumbnail = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    bits = coefficients > np.median(coefficients[1:])
    return Signature(int.from_bytes(np.packbits(bits).tobytes(), "big"), thumbnail.tobytes().hex())


def make_clip(start, fingerprints, score, shot):
    positions = np.linspace(0, len(fingerprints) - 1, min(5, len(fingerprints)), dtype=int)
    return Clip(start, start + len(fingerprints), score, tuple(fingerprints[:3]),
                tuple(fingerprints[-3:]), tuple(fingerprints[index] for index in positions), shot=shot)


def measure(frame, previous):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = np.mean(gray < 28)
    spread = np.std(gray)
    sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
    motion = float(cv2.absdiff(previous, gray).mean()) if previous is not None else 0
    # Edge structure around the thirds, fairly exposed frames, and moderate motion.
    edges = cv2.Canny(gray, 70, 150)
    composition = edges[30:150, 50:270].mean() / 255
    color = np.mean(frame.max(axis=2).astype(np.int16) - frame.min(axis=2))
    text_like = dark > .64 and color < 13 and np.mean(gray > 185) > .007
    black = np.mean(gray < 18) > .97
    unusable = black or spread < 8 or sharpness < 12
    quality = (min(sharpness / 450, 1) + min(spread / 55, 1)
               + min(composition * 10, 1) + max(0, 1 - abs(motion - 12) / 25))
    return gray, float(quality), black, unusable, text_like


def clip_from_dict(item):
    return Clip(item["start"], item["end"], item["score"],
                *(tuple(Signature(**entry) for entry in item[key]) for key in ("first", "last", "samples")),
                highlight=item["highlight"], shot=item["shot"], production_card=item.get("production_card", False))


def atomic_json(path: Path, payload):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            from .timing_json import exact
            json.dump(exact(payload), stream, ensure_ascii=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def apply_restorations(scan, cache, key):
    if not footage.text_filter_enabled.get():
        return scan
    path = cache / f"text-restored-{footage.FILTER_VERSION}-{key}.json"
    if not path.is_file():
        return scan
    try:
        restored = [clip_from_dict(row) for row in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError, KeyError):
        return scan
    restored = [clip for clip in restored if not any(
        clip.start < row["end"] and row["start"] < clip.end
        for row in scan.rejected if row["classification"] not in footage.TEXT_REJECTIONS)]
    ranges = {(clip.start, clip.end) for clip in restored}
    return replace(scan, candidates=sorted(scan.candidates + restored, key=lambda clip: clip.start),
                   rejected=tuple(row for row in scan.rejected
                                  if (row["start"], row["end"]) not in ranges
                                  or row["classification"] not in footage.TEXT_REJECTIONS),
                   restored=tuple(sorted(ranges)))


def analyze(media: Media, cache: Path, progress) -> Analysis:
    original = identity(media.path)
    key = source_cache_key(media.path, cache)
    result_path = cache / f"{VERSION}-{int(footage.text_filter_enabled.get())}-{key}.json"
    if result_path.exists():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            progress("Loaded cached shot analysis.")
            scan = Analysis(payload["frames"], payload["offset"],
                            [clip_from_dict(item) for item in payload["candidates"]],
                            tuple(payload["shot_starts"]), tuple(payload["rejected"]))
            return apply_restorations(scan, cache, key)
        except (ValueError, KeyError, TypeError):
            progress("Rebuilding an unreadable analysis cache.")
    progress("Checking source frame timestamps…")
    count, origin = frame_clock(media)
    format_start = float(json.loads(invoke(
        ["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-of", "json", str(media.path)]
    ))["format"].get("start_time", 0))
    offset = origin - format_start
    cv2.setNumThreads(2)
    detector = ContentDetector(threshold=25, min_scene_len=1)
    limit = int(MAX_CLIP_SECONDS * media.fps)
    minimum = max(1, round(float(media.fps) * .40))
    candidates = []
    fingerprints = []
    metrics = []
    samples = []
    rejected = []
    black_start = None
    previous = None
    first_frame = None
    start = 0
    shot = 0
    shot_starts = []
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    faces = cv2.CascadeClassifier(str(cascade_path)) if cascade_path.is_file() else None

    def finish():
        if len(fingerprints) >= minimum and metrics:
            quality, unusable, _ = np.mean(metrics, axis=0)
            gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
            face_count = len(faces.detectMultiScale(gray, 1.18, 4, minSize=(25, 25))) if faces is not None and not faces.empty() else 0
            boundary = start < count * .12
            tail = start >= count * .78
            (category, reason), observations = footage.classify_frames(
                samples, boundary=boundary, tail=tail, has_faces=face_count > 0)
            if category == "CLEAN_MOVIE_SCENE" and unusable >= .72 and not face_count and not any(
                    item.scene_structure for item in observations):
                category, reason = "UNCERTAIN", "Insufficient picture detail across the candidate"
            if category == "CLEAN_MOVIE_SCENE":
                candidates.append(make_clip(start, fingerprints, float(quality) + .65 * min(face_count, 2), shot))
                save_thumbnail(cache, key, start, first_frame)
            else:
                rejected.append(dict(start=start, end=start + len(fingerprints), classification=category, reason=reason))
        fingerprints.clear()
        metrics.clear()
        samples.clear()

    command = [tool_path("ffmpeg"), "-nostdin", "-v", "info", "-threads", "2", "-i", str(media.path),
               "-map", "0:v:0", "-an", "-sn", "-filter_threads", "2", "-vf", f"{footage.BLACK_FILTER},scale={WIDTH}:{HEIGHT}",
               "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-threads", "1", "pipe:1"]
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=errors,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    ) as process:
        index = 0
        try:
            while raw := process.stdout.read(FRAME_BYTES):
                if len(raw) != FRAME_BYTES:
                    raise RuntimeError("Incomplete frame from the movie decoder.")
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))
                cuts = detector.process_frame(index, frame)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                black = footage.blank(gray) and frame.max() < 82
                if black and black_start is None:
                    black_start = index
                elif not black and black_start is not None:
                    rejected.append(dict(start=black_start, end=index, classification="BLACK_FRAME", reason="No picture detail"))
                    black_start = None
                if cuts or len(fingerprints) == limit or black:
                    finish()
                    previous = None
                if cuts:
                    shot += 1
                    shot_starts.append(index)
                if not black:
                    if not fingerprints:
                        start = index
                        first_frame = frame
                    fingerprints.append(signature(frame))
                    if (index - start) % 4 == 0:
                        previous, quality, _, unusable, credits = measure(frame, previous)
                        metrics.append((quality, unusable, credits))
                    if (index - start) % max(1, round(media.fps / 4)) == 0:
                        samples.append(frame.copy())
                index += 1
                if index % 240 == 0:
                    progress(f"Analyzing movie shots… {min(100, index * 100 // count)}%")
        finally:
            if sys.exc_info()[0] is not None and process.poll() is None:
                process.kill()
        if process.wait():
            errors.seek(0)
            raise RuntimeError(errors.read().decode("utf-8", "replace").strip() or "Movie decoding failed.")
        errors.seek(0)
        # FFmpeg rebases the input to its format start before running the filter.
        detected = footage.black_intervals(errors.read().decode("utf-8", "replace"),
                                           media.fps, count, origin=offset)
    finish()
    for first, end in detected:
        if any(c.start < end and first < c.end for c in candidates):
            rejected.append(dict(start=first, end=end, classification="BLACK_FRAME",
                                 reason="FFmpeg blackdetect found a blank interval"))
    candidates = [c for c in candidates if not any(c.start < b and a < c.end for a, b in detected)]
    if black_start is not None:
        rejected.append(dict(start=black_start, end=index, classification="BLACK_FRAME", reason="No picture detail"))
    if index != count:
        raise ValueError(f"The decoder returned {index} frames, but the source clock lists {count}.")
    if identity(media.path) != original or source_cache_key(media.path, cache) != key:
        raise ValueError("The source changed during analysis. Import it again.")
    atomic_json(result_path, {"frames": count, "offset": offset, "candidates": [asdict(c) for c in candidates],
                              "shot_starts": shot_starts, "rejected": rejected})
    return apply_restorations(Analysis(count, offset, candidates, tuple(shot_starts), tuple(rejected)), cache, key)



def recover_cached_picture(movie, scan, cache, progress):
    """Recheck ambiguous cached ranges without rebuilding shot or AI evidence."""
    from .export_footage import inspect_fragment

    if scan.recovered or not scan.shot_starts:
        return scan
    uncertain = {"UNCERTAIN", "TITLE_CARD", "PRODUCTION_LOGO"}
    old = [row for row in scan.rejected if row["classification"] in uncertain
           and 0 < row["end"] - row["start"] <= int(5 * movie.fps)]
    if not old:
        return scan
    report = cache / f"picture-recovery-405-{source_cache_key(movie.path, cache)}.json"
    try:
        saved = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    candidates = list(scan.candidates)
    retained = list(scan.rejected)
    restored = []
    movie = replace(movie, offset=scan.offset)
    work = sorted(old, key=lambda row: (-(row["end"] - row["start"]), row["start"]))
    for index, row in enumerate(work, 1):
        start, end = row["start"], row["end"]
        if any(start < c.end and c.start < end for c in candidates):
            continue
        if any(start < other["end"] and other["start"] < end for other in retained
               if other is not row and other["classification"] not in uncertain):
            continue
        key = f"{start}:{end}"
        if key not in saved:
            progress(f"Checking cached picture ranges · {index}/{len(work)}")
            number = bisect_right(scan.shot_starts, start)
            if number < len(scan.shot_starts) and end > scan.shot_starts[number]:
                continue
            seed = Clip(start, end, 0., (), (), (), shot=number)
            reason = inspect_fragment(movie, seed, scan.frames)
            if reason:
                saved[key] = {"classification": reason}
            else:
                try:
                    clip = fingerprint_highlight(movie, scan, start, end, cache=cache, candidate=seed)
                except RuntimeError:
                    saved[key] = {"classification": "DECODE_ERROR"}
                else:
                    saved[key] = {"clip": asdict(clip)}
            atomic_json(report, saved)
        result = saved[key]
        if "clip" in result:
            candidates.append(clip_from_dict(result["clip"]))
            retained.remove(row)
            restored.append(start)
    progress(f"Cached source picture · recovered {len(restored)} usable ranges · {scan.rejection_summary()}")
    return replace(scan, candidates=sorted(candidates, key=lambda clip: clip.start),
                   rejected=tuple(retained), recovered=tuple(restored))


def observed_face(observation):
    """Classify explicit observations, leaving ambiguous faces and missing evidence unknown."""
    facts = [observation.get("description")]
    for field in ("actions", "visible_facts", "expressions"):
        values = observation.get(field)
        if isinstance(values, list):
            facts.extend(values)
    text = " ".join(value.lower() for value in facts if isinstance(value, str))
    text = re.sub(r"\b(?:not|without) (?:speaking|talking)\b", "", text)
    if re.search(r"\b(speak(?:s|ing)?|talk(?:s|ing)?|shout(?:s|ing)?)\b", text):
        return "speaking_face"
    if re.search(r"\b(listen(?:s|ing)?|mouth closed|closed mouth|silent reaction|silently watches)\b", text):
        return "silent_face"
    return "unknown"


def cutaway_without_visible_speaker(media, clip, detector, *, face="unknown", diagnose=False):
    """Screen sampled picture for usable scenery or an explicitly observed silent reaction."""
    def result(status):
        return status if diagnose else status in {"faceless", "silent_face"}

    if face == "speaking_face":
        return result(face)
    if detector.empty():
        return result("missing_face_evidence")
    samples = 7 if face == "silent_face" else 3
    indices = sorted(set(np.linspace(0, clip.frames - 1, min(samples, clip.frames), dtype=int)))
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    data = ffmpeg(*video_seek(media, clip.start), "-map", "0:v:0", "-an",
                  "-vf", f"select={select},scale={WIDTH}:{HEIGHT}",
                  "-frames:v", str(len(indices)), "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
                  "-f", "rawvideo", "-threads", "1", "pipe:1", binary=True)
    if len(data) != FRAME_BYTES * len(indices):
        return result("unusable_cutaway")
    visible = False
    prior_mouth = None
    for frame in np.frombuffer(data, dtype=np.uint8).reshape((-1, HEIGHT, WIDTH, 3)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 4, minSize=(18, 18))
        visible |= bool(len(faces))
        _, _, black, unusable, text = measure(frame, None)
        if black or unusable or text > .55:
            return result("unusable_cutaway")
        if face == "silent_face" and len(faces):
            if len(faces) != 1:
                return result("ambiguous_face_motion")
            x, y, w, h = faces[0]
            mouth = cv2.resize(gray[y + h * 2 // 3:y + h, x + w // 5:x + w * 4 // 5], (24, 12))
            if prior_mouth is not None and float(cv2.absdiff(mouth, prior_mouth).mean()) > 26:
                return result("ambiguous_face_motion")
            prior_mouth = mouth
    return result(face if face == "silent_face" else "missing_face_evidence" if visible else "faceless")


def source_fragment(media, analysis, start, end, cache):
    parent = next((c for c in analysis.candidates if c.start <= start < end <= c.end and c.shot is not None), None)
    if parent is None:
        raise ValueError("Picture range is not inside an analyzed source shot.")
    return parent if (start, end) == (parent.start, parent.end) else fingerprint_highlight(
        media, analysis, start, end, cache=cache, candidate=parent)


def picture_chain(media, analysis, start, end, cache, nearby, synchronous, screened,
                  observations, detector, min_gap, evaluated, report):
    """Find an exact frame count with timestamp-locked picture and screened cutaways."""
    from collections import Counter
    from math import ceil
    from .model import cut_issue, source_gap

    required = end - start
    fps = media.fps
    counts = Counter()
    separation = ceil(max(5, min_gap) * fps)
    minimum = max(1, round(float(fps) * .40))
    cutaways = []
    if evaluated is not None:
        evaluated.update((c.start, c.end) for c in synchronous)
    for candidate in nearby:
        key = candidate.start, candidate.end
        if evaluated is not None:
            evaluated.add(key)
        if key not in screened:
            screened[key] = cutaway_without_visible_speaker(
                media, candidate, detector, face=observed_face(observations.get(candidate.start, {})),
                diagnose=True)
        status = screened[key]
        counts[str(status)] += 1
        if status in (True, "faceless", "silent_face"):
            cutaways.append(candidate)
            if len(cutaways) == 18:
                break

    # Exact source slices are their own graph nodes. Recompute trimmed fingerprints
    # before accepting an edge, then reuse that result when another route visits it.
    slices = {}
    edges = {}
    longest = 0
    visits = 0
    limit = 640
    nodes = set()
    failures = set()

    def find(picture, cursor):
        nonlocal longest, visits
        longest = max(longest, cursor)
        if cursor == required:
            return tuple(picture)
        state = (cursor, picture[-1] if picture else None, frozenset(c.shot for c in picture))
        if state in failures or visits >= limit:
            return None
        visits += 1
        timestamp = start + cursor
        aligned = [c for c in synchronous if c.start <= timestamp < c.end]
        for candidate in (*aligned, *cutaways):
            if candidate.shot in state[2]:
                continue
            first = timestamp if candidate in aligned else candidate.start
            maximum = min(candidate.end - first, required - cursor, int(MAX_CLIP_SECONDS * fps))
            if maximum < minimum:
                continue
            # Try a full fragment, or finish at a source cut so the next piece
            # can use its own sound. A final fragment may be shorter by any amount.
            lengths = {maximum, *(c.start - timestamp for c in synchronous
                                  if 0 < c.start - timestamp < maximum)}
            lengths.update(c.start - first - separation for c in cutaways
                           if 0 < c.start - first - separation < maximum)
            if 0 < required - cursor - maximum < minimum:
                lengths.add(required - cursor - minimum)
            for length in sorted(lengths, reverse=True):
                if length < minimum or 0 < required - cursor - length < minimum:
                    continue
                last = first + length
                key = first, last, candidate.shot
                if picture and source_gap(picture[-1], replace(candidate, start=first, end=last)) < separation:
                    edges.setdefault(((picture[-1].start, picture[-1].end, picture[-1].shot), key), "source_gap")
                    continue
                if key not in slices:
                    if (first, last) == (candidate.start, candidate.end):
                        slices[key] = candidate
                    else:
                        slices[key] = fingerprint_highlight(
                            media, analysis, first, last, cache=cache, candidate=candidate)
                piece = slices[key]
                nodes.add(key)
                if picture:
                    previous = state[1]
                    edge = (previous.start, previous.end, previous.shot), key
                    if edge not in edges:
                        edges[edge] = cut_issue(previous, piece, fps, min_gap)
                    if edges[edge]:
                        continue
                found = find([*picture, piece], cursor + length)
                if found:
                    return found
        failures.add(state)
        return None

    chain = find([], 0)
    accepted = sum(reason is None for reason in edges.values())
    report.update(
        fallback_result="complete" if chain else "graph_limit" if visits >= limit else
        "no_verified_picture" if not cutaways and not synchronous else "no_complete_compatible_chain",
        semantic_screen=dict(counts), semantic_screened_candidates=sum(counts.values()),
        semantic_eligible_cutaways=len(cutaways), missing_face_evidence=counts["missing_face_evidence"],
        valid_individual_fragments=len({(c.start, c.end) for c in (*synchronous, *cutaways)}),
        fragment_pairs_considered=len(edges),
        pairs_after_source_separation=sum(reason != "source_gap" for reason in edges.values()),
        compatible_fragment_pairs=accepted,
        incompatible_pairs=dict(Counter(reason for reason in edges.values() if reason)),
        examined_slices=len(nodes), longest_chain_frames=longest, required_frames=required,
        achievable_seconds=float(longest / fps), required_seconds=float(required / fps),
    )
    return chain


def highlight_picture(media, analysis, start, end, cache, reserved, min_gap, screened=None, *,
                      rejected=None, related=(), picture_index=None, observations=None, evaluated=None,
                      visual_context=None, fallback=False, chain_report=None):
    from collections import Counter
    from .model import cut_issue
    if rejected is None:
        rejected = Counter()
    if screened is None:
        screened = {}
    fps = media.fps
    needed = end - start
    media = replace(media, offset=analysis.offset)
    anchor = None
    nearby = []
    synchronous = []
    remaining = Counter()
    observations = observations or {}
    if picture_index is None:
        ordered = sorted(analysis.candidates, key=lambda clip: clip.start)
        picture_index = (tuple(c.start for c in ordered), ordered)
    starts, ordered = picture_index
    local_radius = 180 * fps

    def fragment(candidate, first, last):
        if first == candidate.start and last == candidate.end:
            return candidate
        return fingerprint_highlight(media, analysis, first, last, cache=cache, candidate=candidate)

    def nearby_indices(first, last):
        # Include candidates beginning up to one fragment before the query interval.
        return range(bisect_left(starts, first - 5 * fps), bisect_right(starts, last))

    indices = set(nearby_indices(start - local_radius, end + local_radius))
    for first, last in related:
        indices.update(nearby_indices(first, last))
    contextual = set()
    if visual_context:
        topics = set().union(*(visual_context.get(starts[i], set())
                               for i in nearby_indices(start - 12 * fps, end + 12 * fps)))
        if len(topics) >= 2:
            contextual = {i for i in nearby_indices(start - 300 * fps, end + 300 * fps)
                          if len(topics.intersection(visual_context.get(starts[i], ()))) >= 2}
            indices.update(contextual)
    rejected["outside_indexed_context"] += len(ordered) - len(indices)
    for index in sorted(indices):
        candidate = ordered[index]
        distance = max(0, start - candidate.end, candidate.start - end)
        grounded = index in contextual or any(a < candidate.end and candidate.start < b for a, b in related)
        if not 0 < candidate.frames <= int(MAX_CLIP_SECONDS * fps):
            rejected["invalid_fragment_duration"] += 1
            continue
        remaining["duration"] += 1
        remaining["not_production_card"] += int(not candidate.production_card)
        remaining["known_source_shot"] += int(not candidate.production_card and candidate.shot is not None)
        if candidate.production_card:
            rejected["production_card"] += 1
        elif candidate.shot is None:
            rejected["unknown_shot"] += 1
        elif any(overlaps(candidate, clip) for clip in reserved):
            rejected["reserved_picture"] += 1
        elif fallback and candidate.start < end and start < candidate.end:
            synchronous.append(candidate)
        elif candidate.start <= start < candidate.end:
            anchor = fragment(candidate, start, min(end, candidate.end))
        elif candidate.start < end and candidate.end > start:
            rejected["out_of_sync_passage_picture"] += 1
        elif distance > local_radius and not grounded:
            rejected["outside_local_context_without_link"] += 1
        else:
            nearby.append((distance, grounded, candidate))
    nearby.sort(key=lambda row: (row[0], not row[1], -row[2].frames, -row[2].score, row[2].start))
    detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if chain_report is not None:
        chain_report.update(indexed_candidates=len(indices), individual_filters=dict(remaining),
                            technical_candidates=len(nearby) + len(synchronous) + int(anchor is not None))
    if fallback:
        chain_report = chain_report if chain_report is not None else {}
        context = [c for distance, grounded, c in nearby if distance <= 45 * fps or grounded][:48]
        chain_report.update(context_candidates=len(context), synchronous_candidates=len(synchronous))
        chain = picture_chain(media, analysis, start, end, cache, context, synchronous, screened,
                              observations, detector, min_gap, evaluated, chain_report)
        if chain:
            return chain
        raise ValueError(f"No verified picture chain for this audio passage ({chain_report['fallback_result']}). "
                         f"Placed {chain_report['longest_chain_frames']} of {needed} required frames.")
    for seconds in (45, 90, 180):
        pool = [c for distance, grounded, c in nearby
                if distance <= seconds * fps or grounded and seconds == 180][:96]
        budget = 320

        def chain(picture, remaining):
            nonlocal budget
            if not remaining:
                return tuple(picture)
            for candidate in pool:
                if budget <= 0:
                    rejected["picture_search_budget"] += 1
                    break
                if any(candidate.shot == used.shot for used in picture):
                    rejected["reused_source_shot"] += 1
                    continue
                piece_end = min(candidate.end, candidate.start + remaining)
                approximate = replace(candidate, end=piece_end)
                if picture and (reason := cut_issue(picture[-1], approximate, fps, min_gap)):
                    rejected[reason] += 1
                    continue
                key = candidate.start, candidate.end
                budget -= 1
                if evaluated is not None:
                    evaluated.add(key)
                if key not in screened:
                    screened[key] = cutaway_without_visible_speaker(
                        media, candidate, detector, face=observed_face(observations.get(candidate.start, {})),
                        diagnose=True)
                status = screened[key]
                if status not in (True, "faceless", "silent_face"):
                    rejected[status if isinstance(status, str) else "unusable_cutaway"] += 1
                    continue
                if status == "silent_face":
                    rejected["silent_face_eligible"] += 1
                elif candidate.start not in observations:
                    rejected["cutaway_without_cached_description"] += 1
                piece = fragment(candidate, candidate.start, piece_end)
                if picture and (reason := cut_issue(picture[-1], piece, fps, min_gap)):
                    rejected[reason] += 1
                    continue
                result = chain([*picture, piece], remaining - piece.frames)
                if result:
                    return result
            return None

        # A synchronous anchor is useful, but can prevent the only complete strict chain.
        for prefix in ([anchor], []) if anchor else ([],):
            result = chain(prefix, needed - sum(c.frames for c in prefix))
            if result:
                return result
    raise ValueError("No suitable non-adjacent picture for this original-audio range. The allocation report lists the rejected cuts.")

def fingerprint_highlight(media: Media, analysis: Analysis, start: int, end: int, *,
                          cache: Path | None = None, cuts: tuple[int, ...] | None = None,
                          role: str = "", candidate: Clip | None = None, picture=None,
                          reserved=(), min_gap=5, screened=None, rejected=None, related=(),
                          picture_index=None, observations=None, evaluated=None, visual_context=None,
                          fallback=False, chain_report=None) -> Clip:
    if candidate:
        if not candidate.start <= start < end <= candidate.end:
            raise ValueError("A fragment must stay inside its analyzed source shot.")
    else:
        minimum, maximum = (1, 30) if role in {"Opening", "Ending"} else (1, 15) if role == "Highlight" else (10, 15)
        if not media.has_audio or not 0 <= start < end <= analysis.frames or not minimum <= (end - start) / media.fps <= maximum:
            raise ValueError(f"An original-audio group needs a {minimum}–{maximum} second source range.")
        clip = Clip(start, end, 0, (), (), (), True, role=role)
        if cuts is not None and picture is None:
            # Open old projects with unresolved cuts visible. Every playback/render path audits these pieces.
            legacy_cuts = cuts or highlight_cuts(start, end, media.fps, analysis.shot_starts)
            return replace(clip, cuts=legacy_cuts, legacy_shots=tuple(
                bisect_right(analysis.shot_starts, point) for point in (start, *legacy_cuts)))
        fragments = (highlight_picture(media, analysis, start, end, cache, reserved, min_gap, screened,
                                       rejected=rejected, related=related, picture_index=picture_index,
                                       observations=observations, evaluated=evaluated, visual_context=visual_context,
                                       fallback=fallback, chain_report=chain_report) if picture is None
                     else tuple(Clip(row[0], row[1], 0, (), (), (), gap=True) if len(row) > 2 and row[2]
                                else source_fragment(media, analysis, row[0], row[1], cache) for row in picture))
        clip = replace(clip, picture=fragments)
        validate([clip], media.fps, analysis.frames, has_audio=media.has_audio, min_gap=min_gap)
        return clip

    media = replace(media, offset=analysis.offset)
    clip = replace(candidate, start=start, end=end)
    length = end - start
    middle = np.linspace(0, length - 1, min(5, length), dtype=int)
    edge = min(3, length)
    indices = sorted(set(range(edge)) | set(range(length - edge, length)) | set(middle))
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    data = ffmpeg(*video_seek(media, start), "-map", "0:v:0", "-an",
                  "-vf", f"select={select},scale={WIDTH}:{HEIGHT}",
                  "-frames:v", str(len(indices)), "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
                  "-f", "rawvideo", "-threads", "1", "pipe:1", binary=True)
    if len(data) != FRAME_BYTES * len(indices):
        raise RuntimeError("The decoder could not read the requested source fragment.")
    frames = np.frombuffer(data, dtype=np.uint8).reshape((-1, HEIGHT, WIDTH, 3))
    fingerprints = {index: signature(frame) for index, frame in zip(indices, frames)}
    if cache:
        save_thumbnail(cache, identity(media.path), start, frames[0])
    return replace(clip, first=tuple(fingerprints[i] for i in range(edge)),
                   last=tuple(fingerprints[i] for i in range(length - edge, length)),
                   samples=tuple(fingerprints[i] for i in middle))
