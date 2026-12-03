"""Verify the exact source frames used by the renderer, including saved edits."""
from dataclasses import replace
from fractions import Fraction
import json
from functools import lru_cache

import cv2
import numpy as np

from . import footage
from .analysis import source_fragment
from .media import ffmpeg, source_cache_key, video_seek
from .model import overlaps, validate, video_segments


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
    for gray in pixels:
        if np.mean(gray <= 14) >= .995 and np.std(gray) < 8:
            return "BLACK_FRAME"
    evidence = [footage.observe(cv2.resize(frame, size)) for frame in active[::step]]
    face = False
    if any(sample.flat and (sample.central_text or sample.card_graphic) for sample in evidence):
        detector = face_detector()
        face = not detector.empty() and any(len(detector.detectMultiScale(
            pixels[index], 1.18, 4, minSize=(25, 25))) for index in {0, clip.frames // 2})
    category, _ = footage.classify(evidence, boundary=clip.start < source_frames * .12,
                                   tail=clip.start >= source_frames * .78, has_faces=face,
                                   readable_text=footage.recognize(active[clip.frames // 2])
                                   if not face and any(item.flat and item.central_text for item in evidence) else "")
    return None if category == "CLEAN_MOVIE_SCENE" else category


def repair(movie, analysis, clips, cache, min_gap, diagnostics, progress, *, nonlinear=False, forced=None):
    result = list(clips)
    screened = {}
    rejected = getattr(analysis, "rejected", ())
    repairs = diagnostics.setdefault("footage_repairs", [])
    source_key = source_cache_key(movie.path, cache)
    forced = forced or {}

    def check(clip):
        key = clip.start, clip.end
        if key not in screened:
            recorded = next((row["classification"] for row in rejected
                             if clip.start < row["end"] and row["start"] < clip.end
                             and row["classification"] != "OUTSIDE_SOURCE_RANGE"), None)
            decoded = next((reason for (start, end), reason in forced.items()
                            if clip.start < end and start < clip.end), None)
            known = decoded or recorded or ("PRODUCTION_LOGO" if clip.production_card else None)
            if known:
                screened[key] = known
            else:
                saved = cache / f"footage-v3-{source_key}-{clip.start}-{clip.end}.json"
                if saved.is_file():
                    try:
                        screened[key] = json.loads(saved.read_text(encoding="ascii"))
                    except (OSError, ValueError):
                        screened[key] = inspect_fragment(movie, clip, analysis.frames)
                else:
                    from .analysis import atomic_json
                    measured = inspect_fragment(movie, clip, analysis.frames)
                    screened[key] = measured
                    # A validated result can be reused with any editorial workflow.
                    atomic_json(saved, measured)
        return screened[key]

    for i, edit in enumerate(result):
        progress(f"Checking selected source footage · {i + 1}/{len(result)}")
        reason = next((risk for part in video_segments(edit, movie.fps) if (risk := check(part))), None)
        if reason is None:
            continue
        item = {"clip": i + 1, "rejected_source_frames": [edit.start, edit.end], "classification": reason}
        repairs.append(item)
        if edit.highlight or edit.locked:
            raise ValueError(f"Clip {i + 1} contains {reason.lower().replace('_', ' ')}. Replace this protected "
                             "or legacy edit in Smart Editor before exporting.")
        other = [clip for index, clip in enumerate(result) if index != i]
        ordered = not nonlinear and all(a.start <= b.start for a, b in zip(result, result[1:]))
        lo = other[i-1].end if ordered and i else 0
        hi = other[i].start if ordered and i < len(other) else analysis.frames
        candidates = sorted(
            (c for c in analysis.candidates if c.frames >= edit.frames and not c.production_card
             and c.start >= lo and c.start + edit.frames <= hi),
            key=lambda c: (c.shot != edit.shot, abs(c.start - edit.start), -c.score))
        for candidate in candidates:
            cut = replace(candidate, end=candidate.start + edit.frames)
            if any(overlaps(cut, old) for old in other) or check(cut):
                continue
            if cut.end < candidate.end:
                cut = source_fragment(movie, analysis, cut.start, cut.end, cache)
            cut = replace(cut, role=edit.role, original=edit.original, muted=edit.muted)
            proposed = [*result[:i], cut, *result[i+1:]]
            try:
                validate(proposed, movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
            except ValueError:
                continue
            result[i] = cut
            item["replacement_source_frames"] = [cut.start, cut.end]
            break
        else:
            raise ValueError(f"Clip {i + 1} contains {reason.lower().replace('_', ' ')}. No clean replacement "
                             f"of {float(Fraction(edit.frames) / movie.fps):.3f} seconds fits its neighbors. "
                             "Select another scene or regenerate the montage.")
    diagnostics["footage_source_fragments_checked"] = len(screened)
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
            left, top, right, bottom = footage.active_picture(data)
            evidence = [footage.observe(cv2.resize(frame[top:bottom, left:right], (320, 180))) for frame in data]
            # Require repeated structural evidence on movie picture. Single black frames
            # and transitions are handled separately by the full-frame FFmpeg pass.
            if len(evidence) >= 2 and sum(frame.empty_matte_ink for frame in evidence) * 2 >= len(evidence):
                raise DecodedFootageError(start, "TITLE_CARD",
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
