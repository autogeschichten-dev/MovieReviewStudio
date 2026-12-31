"""Verify the exact source frames used by the renderer, including saved edits."""
from bisect import bisect_left
from dataclasses import replace
from math import ceil
from fractions import Fraction
import json
from functools import lru_cache

import cv2
import numpy as np

from . import footage
from .analysis import recover_cached_picture, source_fragment
from .media import ffmpeg, source_cache_key, video_seek
from .model import adjacent_conflict, overlaps, validate, video_segments


@lru_cache(maxsize=1)
def face_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def inspect_fragment(movie, clip, source_frames, measurements=None):
    size = (320, 180)
    try:
        raw = ffmpeg("-xerror", *video_seek(movie, clip.start), "-map", "0:v:0", "-an", "-sn",
                     "-vf", f"scale={size[0]}:{size[1]}", "-frames:v", str(clip.frames),
                     "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-threads", "1",
                     "pipe:1", binary=True)
    except RuntimeError:
        return "DECODE_ERROR"
    expected = clip.frames * size[0] * size[1] * 3
    if len(raw) != expected:
        return "INCOMPLETE_SOURCE"
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, size[1], size[0], 3)
    step = max(1, round(movie.fps / 5))
    left, top, right, bottom = footage.active_picture(frames[::step])
    active = frames[:, top:bottom, left:right]
    pixels = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in active])
    if measurements is not None:
        measurements.update(active_picture=[left, top, right, bottom],
                            sampled_frames=len(active[::step]), mean_luma=float(pixels[::step].mean()))
    for frame, gray in zip(active, pixels):
        if footage.blank(gray) and frame.max() < 82:
            return "BLACK_FRAME"
    indices = sorted(set(range(0, len(active), step)) | {len(active) - 1})
    face = False
    if footage.text_filter_enabled.get():
        observations = [footage.observe(cv2.resize(active[index], size)) for index in indices]
        if observations[0].empty_matte_ink or observations[-1].empty_matte_ink:
            return "END_CREDITS" if clip.start >= source_frames * .78 else "TITLE_CARD"
        if any(sample.flat and (sample.central_text or sample.card_graphic) for sample in observations):
            detector = face_detector()
            face = not detector.empty() and any(len(detector.detectMultiScale(
                pixels[index], 1.18, 4, minSize=(25, 25))) for index in {0, clip.frames // 2})
    (category, _), _ = footage.classify_frames(
        [active[index] for index in indices], boundary=clip.start < source_frames * .12,
        tail=clip.start >= source_frames * .78, has_faces=face)
    return None if category == "CLEAN_MOVIE_SCENE" else category


def relink_sections(sections, original, repaired):
    """Keep narration links on the same timeline frames after a source substitution."""
    if not sections or original == repaired:
        return sections
    # These edits keep protected groups intact. Use top-level frame intervals.
    owners = {(a, b): section.id for section in sections for a, b, _ in section.evidence}
    links = {}
    cursor = 0
    for clip in original:
        links[cursor] = (clip.start, clip.end)
        cursor += clip.frames
    starts = list(links)
    replacements = {}
    cursor = 0
    for clip in repaired:
        index = bisect_left(starts, cursor + clip.frames // 2 + 1) - 1
        source = links[starts[index]]
        if source in owners:
            replacements.setdefault(source, []).append((clip.start, clip.end))
        cursor += clip.frames
    result = []
    for section in sections:
        evidence = []
        for a, b, text in section.evidence:
            if (a, b) not in links.values():
                evidence.append((a, b, text))
            for interval in replacements.get((a, b), ()):
                label = text if interval == (a, b) else "Picture linked to this narration section"
                evidence.append((*interval, label))
        result.append(replace(section, evidence=tuple(evidence)))
    return result


def text_restored(analysis, start, end):
    return any(first <= start < end <= last for first, last in getattr(analysis, "restored", ()))


def repair(movie, analysis, clips, cache, min_gap, diagnostics, progress, *, nonlinear=False, forced=None):
    result = list(clips)
    screened = {}
    rejected = getattr(analysis, "rejected", ())
    repairs = diagnostics.setdefault("footage_repairs", [])
    source_key = source_cache_key(movie.path, cache)
    forced = dict(forced or {})
    invalid_candidates = diagnostics.setdefault("invalid_cached_candidates", [])
    candidate_ranges = {(c.start, c.end) for c in getattr(analysis, "candidates", ())}

    def check(clip):
        key = clip.start, clip.end
        if key not in screened:
            recorded = next((row["classification"] for row in rejected
                             if clip.start < row["end"] and row["start"] < clip.end
                             and row["classification"] != "OUTSIDE_SOURCE_RANGE"
                             and (footage.text_filter_enabled.get()
                                  or row["classification"] not in footage.TEXT_REJECTIONS)), None)
            decoded = next((reason for (start, end), reason in forced.items()
                            if clip.start < end and start < clip.end), None)
            restored = text_restored(analysis, *key)
            known = decoded or recorded or (
                "PRODUCTION_LOGO" if clip.production_card and footage.text_filter_enabled.get() and not restored else None)
            if known:
                screened[key] = known
            else:
                enabled = footage.text_filter_enabled.get() and not restored
                saved = cache / f"footage-v6-{int(enabled)}-{source_key}-{clip.start}-{clip.end}.json"
                try:
                    screened[key] = json.loads(saved.read_text(encoding="ascii"))
                except (OSError, ValueError):
                    from .analysis import atomic_json
                    token = footage.text_filter_enabled.set(enabled)
                    try:
                        measured = inspect_fragment(movie, clip, analysis.frames)
                    finally:
                        footage.text_filter_enabled.reset(token)
                    screened[key] = measured
                    if measured not in {"DECODE_ERROR", "INCOMPLETE_SOURCE"}:
                        atomic_json(saved, measured)
            if screened[key] and key in candidate_ranges:
                invalid_candidates.append({"source_frames": list(key), "classification": screened[key]})
        return screened[key]

    ordered = not nonlinear and all(a.start <= b.start for a, b in zip(result, result[1:]))
    expanded = False
    fragments = {}

    def search(first, stop, split, wide=False):
        """Replace a homogeneous audio interval, counting only integer source frames."""
        edit = result[first]
        total = sum(c.frames for c in result[first:stop])
        before, after = result[:first], result[stop:]
        used = sorted((p.start, p.end) for c in before + after for p in video_segments(c, movie.fps))
        # Production audio has a maximum of three physical cuts per named group.
        named = edit.role in {"Opening", "Ending"} or edit.role.startswith("Highlight ")
        siblings = sum(c.movie_audio and c.role == edit.role for c in before + after)
        limit = max(1, 3 - siblings) if edit.movie_audio and named else 6
        distance = ceil(max(5, min_gap) * movie.fps)
        left = before[-1] if before else None
        right = after[0] if after else None
        lo = left.end if ordered and left else 0
        hi = right.start if ordered and right else analysis.frames
        pool = sorted((c for c in analysis.candidates if not (c.production_card or c.gap or c.highlight)
                       and c.start < hi and c.end > lo and c.shot is not None),
                      key=lambda c: (c.shot != edit.shot, abs(c.start - edit.start), -c.score))
        minimum = max(1, round(.4 * movie.fps))
        # Exact fits get the entire pool. Bound combinatorial retries separately.
        budget = max(512, 2 * len(pool)) if not split else 512
        initial = budget
        maximum = int(5 * movie.fps)

        def assemble(chain, remaining):
            nonlocal budget
            previous = chain[-1] if chain else left
            for candidate in pool:
                if budget <= 0:
                    return
                if ordered and previous and candidate.end <= previous.end:
                    continue
                size = min(candidate.frames, remaining, maximum)
                sizes = [size]
                if split and len(chain) + 1 < limit and remaining >= 2 * minimum:
                    sizes.extend([min(size, remaining - minimum), min(size, remaining // 2)])
                for count in dict.fromkeys(sizes):
                    tail = remaining - count
                    if count <= 0 or tail and (not split or len(chain) + 1 >= limit or min(tail, count) < minimum):
                        continue
                    starts = [candidate.start, candidate.end - count]
                    if wide:
                        starts.append(candidate.start + (candidate.frames - count) // 2)
                        for neighbor in (previous, right):
                            if neighbor:
                                starts.extend([neighbor.end + distance, neighbor.start - distance - count])
                    for start in dict.fromkeys(starts):
                        end = start + count
                        if start < candidate.start or end > candidate.end:
                            continue
                        if start < lo or end > hi or ordered and previous and start < previous.end:
                            continue
                        cut = replace(candidate, start=start, end=end, role=edit.role,
                                      original=edit.original, muted=edit.muted)
                        pos = bisect_left(used, (end,))
                        if (pos and used[pos - 1][1] > start) or any(overlaps(cut, old) for old in chain):
                            continue
                        # Check cheap geometric constraints before decoding a trimmed candidate.
                        neighbors = [n for n in (previous, right if not tail else None) if n]
                        if any(adjacent_conflict(n, replace(cut, first=(), last=(), samples=()),
                                                 movie.fps, min_gap) for n in neighbors):
                            continue
                        if budget <= 0:
                            return
                        budget -= 1
                        if (initial - budget) % 50 == 0:
                            progress(f"Checking repair alternatives · {initial - budget} tried")
                        if check(cut):
                            continue
                        if count != candidate.frames:
                            try:
                                if (start, end) not in fragments:
                                    fragments[start, end] = source_fragment(movie, analysis, start, end, cache)
                                fragment = fragments[start, end]
                            except (ValueError, RuntimeError):
                                continue
                            cut = replace(fragment, role=edit.role, original=edit.original, muted=edit.muted)
                        if previous and adjacent_conflict(previous, cut, movie.fps, min_gap):
                            continue
                        pieces = chain + [cut]
                        if tail:
                            found = assemble(pieces, tail)
                            if found:
                                return found
                        else:
                            if edit.movie_audio and len(pieces) < stop - first:
                                continue
                            try:
                                validate(before + pieces + after, movie.fps, analysis.frames,
                                         has_audio=movie.has_audio, min_gap=min_gap)
                            except ValueError:
                                continue
                            return pieces
        found = assemble([], total)
        if budget <= 0:
            diagnostics["repair_budget_exhausted"] = True
        return found

    i = 0
    while i < len(result):
        edit = result[i]
        progress(f"Checking selected source footage · {i + 1}/{len(result)}")
        invalid = next(((part, risk) for part in video_segments(edit, movie.fps)
                        if (risk := check(part))), None)
        if invalid is None:
            i += 1
            continue
        part, reason = invalid
        if reason in {"END_CREDITS", "TITLE_CARD", "PRODUCTION_LOGO", "ADVERTISEMENT", "TEST_PATTERN"}:
            forced[part.start, part.end] = reason
            # A shorter cut must not reintroduce part of the confirmed card.
            for key in list(screened):
                if key[0] < part.end and part.start < key[1]:
                    del screened[key]
        item = {"clip": i + 1, "rejected_source_frames": [part.start, part.end], "classification": reason,
                "timeline_seconds": float(sum(c.frames for c in result[:i]) / movie.fps),
                "source_seconds": float(part.start / movie.fps), "status": "unresolved"}
        repairs.append(item)
        if edit.highlight or edit.locked:
            raise ValueError(f"Clip {i + 1} contains {reason}. Replace this protected or legacy edit in Smart Editor.")
        windows = [(i, i + 1)]
        for neighbor in (i - 1, i + 1):
            if 0 <= neighbor < len(result):
                old = result[neighbor]
                if not (old.locked or old.highlight or old.gap) and (
                        old.role, old.muted, old.original) == (edit.role, edit.muted, edit.original):
                    windows.append((min(i, neighbor), max(i, neighbor) + 1))
        if 0 < i < len(result) - 1 and len(windows) == 3:
            windows.append((i - 1, i + 2))
        attempts = [("single", *windows[0], False), ("split", *windows[0], True)]
        attempts.extend(("local", a, b, True) for a, b in windows[1:])
        attempts.extend(("expanded", a, b, True) for a, b in windows)
        for stage, first, stop, split in attempts:
            if stage == "expanded" and not expanded:
                analysis = recover_cached_picture(movie, analysis, cache, progress)
                rejected = analysis.rejected
                for key in list(screened):
                    if screened[key] and any(c.start <= key[0] and c.end >= key[1]
                                              for c in analysis.candidates if c.start in analysis.recovered):
                        del screened[key]
                expanded = True
            pieces = search(first, stop, split, stage == "expanded")
            if pieces:
                result[first:stop] = pieces
                ranges = [[c.start, c.end] for c in pieces]
                item.update(stage=stage, status="replaced", replacement_source_frames=ranges[0] if len(ranges) == 1 else ranges,
                            replaced_rows=[first + 1, stop])
                i = first + len(pieces)
                break
        else:
            limit = " Search budget reached." if diagnostics.get("repair_budget_exhausted") else ""
            raise ValueError(f"Clip {i + 1} contains {reason}. Cannot place {edit.frames} frames from "
                             f"{len(analysis.candidates)} candidates after split, local and expanded searches "
                             f"with {min_gap}s separation. Checked {len(screened)} ranges.{limit} "
                             "Review source limits and protected neighbors in Smart Editor.")
    diagnostics["footage_source_fragments_checked"] = len(screened)
    if repairs:
        validate(result, movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
    return result


class DecodedFootageError(ValueError):
    def __init__(self, frame, reason, message):
        self.frame, self.reason = frame, reason
        super().__init__(message)


def decoded_source_checks(path, clock, intervals, diagnostics):
    """Sample physical movie intervals from the encoded video, outside authored overlays."""
    size = 160, 90
    step = max(1, round(clock.fps / 5))
    count = 0
    for first in range(0, len(intervals), 18):
        batch = intervals[first:first + 18]
        base = batch[0][0]
        groups = [list(range(start - base, end - base, step)) for start, end, _ in batch]
        samples = sorted({frame for group in groups for frame in group})
        gates = [f"between(n,{group[0]},{group[-1]})*not(mod(n-{group[0]},{step}))"
                 for group in groups]
        filters = f"trim=end_frame={samples[-1] + 1},select='" + "+".join(gates) + "'"
        raw = ffmpeg("-ss", str(max(0.0, float(Fraction(2 * base - 1, 2) / clock.fps))),
                     "-i", str(path), "-map", "0:v:0", "-an", "-vf", filters + ",scale=160:90",
                     "-frames:v", str(len(samples)), "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
                     "-threads", "1", "-f", "rawvideo", "pipe:1", binary=True)
        expected = len(samples) * size[0] * size[1] * 3
        if len(raw) != expected:
            raise ValueError("Could not verify every scheduled sample in the decoded MP4.")
        frames = dict(zip(samples, np.frombuffer(raw, dtype=np.uint8).reshape(-1, size[1], size[0], 3)))
        for group, (start, end, _) in zip(groups, batch):
            data = [frames[n] for n in group]
            (category, _), evidence = footage.classify_frames(
                data, tail=start >= clock.frames * .78, use_ocr=False)
            # Require repeated structural evidence on movie picture. Single black frames
            # and transitions are handled separately by the full-frame FFmpeg pass.
            if category in {"TITLE_CARD", "END_CREDITS", "PRODUCTION_LOGO", "ADVERTISEMENT", "TEST_PATTERN"}:
                raise DecodedFootageError(start, category,
                    f"Decoded MP4 contains text-only movie footage at {float(start / clock.fps):.3f} seconds.")
            count += len(evidence)
    diagnostics["decoded_source_samples"] = count


def verify_black(path, clock, fade_ending, diagnostics):
    ranges = footage.decoded_black(path, clock.fps, clock.frames)
    brand_end = clock.brand_start + clock.brand_frames
    ending = clock.frames - round(clock.fps) if fade_ending else clock.frames
    rows = []
    for a, b in ranges:
        branding = (clock.brand_frames and clock.brand_start <= a < b <= brand_end
                    and (b - a) / clock.fps <= Fraction(3, 4))
        authored = ending <= a < b
        rows.append({"start_frame": a, "end_frame": b,
                     "kind": "branding transition" if branding else "ending fade" if authored else "unwanted"})
    diagnostics["decoded_black_intervals"] = rows
    unwanted = [row for row in rows if row["kind"] == "unwanted"]
    if unwanted:
        first = unwanted[0]
        raise DecodedFootageError(first["start_frame"], "BLACK_FRAME",
                                  f"Decoded export contains {len(unwanted)} unexpected black interval(s). "
                                  f"The first starts at {float(first['start_frame']/clock.fps):.3f} seconds.")


def recover_opening(movie, analysis, clips, min_gap, progress, *, nonlinear=False, record=lambda **_: None):
    """Reserve three checked opening clips from the existing shot index."""
    from .model import adjacent_conflict

    if len(clips) < 4:
        return clips
    movie = replace(movie, offset=analysis.offset)
    original, body = list(clips[:3]), list(clips[3:])
    limit = int(5 * movie.fps)
    checked = {}

    def check(clip):
        key = clip.start, clip.end
        if key not in checked:
            rejection = next((row["classification"] for row in getattr(analysis, "rejected", ())
                              if row["start"] < clip.end and clip.start < row["end"]), None)
            measurements = {}
            checked[key] = rejection or inspect_fragment(movie, clip, analysis.frames, measurements)
            record(stage="opening source check", source_frames=key, source_seconds=[float(v / movie.fps) for v in key],
                   reason=checked[key] or "clean", **measurements)
        return not checked[key]

    valid = [check(clip) for clip in original]
    if all(valid) and sum(c.frames for c in original) >= 3 * limit - 2:
        return clips
    if any(clip.locked for clip in original):
        if all(valid):
            return clips
        raise ValueError("The opening contains protected footage that failed source validation. Unlock or replace it.")
    progress("Recovering opening picture from cached source cuts…")
    chronological = not nonlinear
    pool = sorted((clip for clip in analysis.candidates
                   if 0 < clip.frames <= limit and not (clip.locked or clip.production_card or clip.gap)
                   and not any(overlaps(clip, reserved) for reserved in body)),
                  key=lambda clip: (-clip.frames, clip.start))
    unique = {(clip.start, clip.end): clip for clip in [*original, *pool]}
    candidates = sorted(unique.values(), key=lambda c: (-c.frames, c.start))
    routes = [()]
    for slot in range(3):
        choices = []
        for route in routes:
            for clip in candidates[:160]:
                if clip in route or any(overlaps(clip, old) or clip.shot is not None and clip.shot == old.shot for old in route):
                    continue
                if route and (adjacent_conflict(route[-1], clip, movie.fps, min_gap)
                              or chronological and route[-1].start >= clip.start):
                    continue
                if slot == 2 and adjacent_conflict(clip, body[0], movie.fps, min_gap):
                    continue
                choices.append((*route, clip))
        choices.sort(key=lambda route: (-sum(c.frames for c in route), tuple(c.start for c in route)))
        if slot < 2:
            routes = choices[:64]
        else:
            for route in choices[:160]:
                if sum(c.frames for c in route) < 9.5 * movie.fps:
                    break
                if all(check(clip) for clip in route):
                    updated = [*route, *body]
                    validate(updated, movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
                    record(stage="opening reserved", source_frames=[(c.start, c.end) for c in route],
                           seconds=float(sum(c.frames for c in route) / movie.fps))
                    return updated
    if all(valid) and sum(c.frames for c in original) >= 9.5 * movie.fps:
        return clips
    raise ValueError(f"Could not reserve three clean opening fragments. Screened {len(checked)} source ranges "
                     f"from {len(candidates)} compatible cached cuts within the recovery budget.")
