"""Narration-driven planning and frame-accurate picture edits."""
from collections import Counter
from dataclasses import replace
from bisect import bisect_left
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from math import ceil
import re
import random

from .analysis import fingerprint_highlight
from .model import adaptive_frames, adjacent_conflict, has_picture_gap, narration_frames as sample_frames, overlaps, validate
from .narration import last_pause, quiet_ranges
from .render import RATE, audio_spans


def narration_frames(recording, fps):
    return sample_frames(recording.frames, fps)


def duration_totals(recording, clips, fps):
    groups = {"Opening": 0, "Highlight": 0, "Ending": 0}
    for clip in clips:
        if clip.movie_audio:
            role = clip.role if clip.role in ("Opening", "Ending") else "Highlight"
            groups[role] += clip.frames
    narrated = recording.duration if recording else 0
    return (narrated, *(float(frames / fps) for frames in groups.values()),
            float(adaptive_frames(clips, fps, recording.frames if recording else 0) / fps))


def placeholder(clip):
    return replace(clip, first=(), last=(), samples=(), locked=False, gap=True, original=False, highlight=False)


def resized(movie, analysis, clip, start, end, cache):
    if (start, end) == (clip.start, clip.end):
        return clip
    if clip.highlight:
        fresh = fingerprint_highlight(movie, analysis, start, end, cache=cache, role=clip.role or "Highlight")
        return replace(fresh, muted=clip.muted, locked=clip.locked)
    return fingerprint_highlight(movie, analysis, start, end, cache=cache, candidate=clip)


def gap_candidate(movie, analysis, edits, index, cache, min_gap, section=None, manual=None):
    gap = edits[index]
    used = [c for c in edits if not c.gap]
    if manual is None:
        ranges = [*section.evidence, *((a, b, "") for a, b in section.alternatives)] if section else []
        if not ranges:
            ranges = [(gap.start, gap.end, "")]
        options = [c for c in analysis.candidates if not c.production_card and c.frames >= gap.frames
                   and not overlaps(c, gap) and (not section or any(a <= c.start < b or c.start <= a < c.end for a, b, _ in ranges))]
        options.sort(key=lambda c: (min(abs(c.start - a) for a, _, _ in ranges), -c.score))
    else:
        options = [manual]
    for candidate in options:
        if candidate.frames < gap.frames:
            continue
        if any(overlaps(candidate, c) for c in used):
            continue
        replacement = resized(movie, analysis, candidate, candidate.start, candidate.start + gap.frames, cache)
        trial = [*edits[:index], replacement, *edits[index + 1:]]
        try:
            validate(trial, movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
        except ValueError:
            continue
        return replacement
    raise ValueError("No valid full-length replacement was found. Choose another scene or leave the gap open.")


def replace_audio_picture(movie, analysis, cache, edits, index, fragment, min_gap, manual=None):
    import cv2
    from .analysis import cutaway_without_visible_speaker, source_fragment

    group = edits[index]
    old = group.picture[fragment]
    audio_start = group.start + sum(c.frames for c in group.picture[:fragment])
    context = round(45 * movie.fps)
    candidates = [manual] if manual else sorted(analysis.candidates, key=lambda c: abs(c.start - audio_start))
    detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    for candidate in candidates:
        if candidate.production_card or candidate.frames < old.frames or candidate.shot is None:
            continue
        in_sync = candidate.start <= audio_start and audio_start + old.frames <= candidate.end
        start = audio_start if in_sync else candidate.start
        if not in_sync:
            if abs(start - audio_start) > context or not cutaway_without_visible_speaker(
                    replace(movie, offset=analysis.offset), candidate, detector):
                continue
        piece = source_fragment(movie, analysis, start, start + old.frames, cache)
        if any(piece.shot == c.shot for i, c in enumerate(group.picture) if i != fragment and not c.gap):
            continue
        picture = [*group.picture[:fragment], piece, *group.picture[fragment + 1:]]
        changed = replace(group, picture=tuple(picture))
        try:
            validate([*edits[:index], changed, *edits[index + 1:]], movie.fps, analysis.frames,
                     has_audio=movie.has_audio, min_gap=min_gap)
        except ValueError:
            continue
        return changed
    raise ValueError("No replacement can preserve this original-audio passage with the required picture separation.")


def production_audio(clips, settings, fps):
    """Choose whole independent clips from the ends and three interior regions."""
    if settings.get("production"):
        return editorial_audio(clips, settings, fps)
    result = list(clips)
    roles = {}

    def select(indices, seconds, role):
        used = 0
        for index in indices:
            if index in roles or used + clips[index].frames > seconds * fps:
                break
            roles[index] = role
            used += clips[index].frames

    if not settings.get("disable_Opening"):
        select(range(len(clips)), settings["opening"], "Opening")
    if not settings.get("disable_Ending"):
        select(range(len(clips) - 1, -1, -1), settings["ending"], "Ending")
    body = [i for i in range(1, len(clips) - 1) if i not in roles]
    count = settings["count"]
    for slot in range(count):
        region = body[slot * len(body) // count:(slot + 1) * len(body) // count]
        # Start near the center of the region, leaving room for the audio section.
        length = settings.get(f"length_{slot + 1}", settings["length"])
        start = max(0, len(region) // 2 - ceil(length / 4))
        select(region[start:], length, f"Highlight {slot + 1}")
    for index, role in roles.items():
        result[index] = replace(clips[index], original=True, role=role)
    return result


def editorial_audio(clips, settings, fps):
    """Reserve independent native-audio cut windows in the chronological edit."""
    opening = 0 if settings.get("disable_Opening") else 3
    ending = 0 if settings.get("disable_Ending") else 2 if settings["ending"] < 12 else 3
    if len(clips) < opening + ending + 3 * settings["count"] + 1:
        raise ValueError("Too few eligible movie fragments to reserve the opening, highlights, and ending.")
    roles = {}
    if opening:
        roles.update((index, "Opening") for index in range(opening))
    if ending:
        roles.update((index, "Ending") for index in range(len(clips) - ending, len(clips)))
    body = range(opening, len(clips) - ending)
    count = settings["count"]
    for slot in range(count):
        region = body[slot * len(body) // count:(slot + 1) * len(body) // count]
        goal = settings.get(f"length_{slot + 1}", settings["length"]) * fps
        windows = [region[start:start + size] for size in (2, 3) for start in range(len(region) - size + 1)]
        eligible = [(window, sum(clips[i].frames for i in window)) for window in windows
                    if all(not (clips[i].gap or clips[i].production_card or clips[i].locked) for i in window)]
        if not eligible:
            raise ValueError(f"Not enough clean movie fragments in highlight region {slot + 1}.")
        window, length = min(eligible, key=lambda item: (abs(item[1] - goal),
                             abs((item[0].start + item[0].stop) - (region.start + region.stop))))
        if length < 9.5 * fps:
            raise ValueError(f"Clean footage in highlight region {slot + 1} provides only {float(length/fps):.3f} s in three fragments.")
        roles.update((i, f"Highlight {slot + 1}") for i in window)
    if any(clips[i].production_card or clips[i].gap for i in roles):
        raise ValueError("The native-audio reservation contains rejected footage.")
    for label in ("Opening", "Ending"):
        group = [clips[i] for i, name in roles.items() if name == label]
        if group and sum(c.frames for c in group) < 9.5 * fps:
            raise ValueError(f"The {label.lower()} has too little clean source picture across its three fragments.")
    return [replace(clip, original=True, role=roles[i]) if i in roles else clip for i, clip in enumerate(clips)]


def validate_editorial_audio(clips, fps, settings):
    if settings.get("omit_auto_audio"):
        return
    roles = ["Opening", *(f"Highlight {i}" for i in range(1, settings["count"] + 1)), "Ending"]
    previous = -1
    for role in roles:
        if settings.get(f"disable_{role}"):
            continue
        indices = [i for i, c in enumerate(clips) if c.movie_audio and c.role == role and not c.highlight]
        first, last = (indices[0], indices[-1]) if indices else (-1, -1)
        seconds = sum(clips[i].frames for i in indices) / fps
        minimum = 3 if role == "Opening" else 2
        if (not minimum <= len(indices) <= 3 or first <= previous or
                indices != list(range(first, last + 1)) or
                (role == "Opening" and first != 0) or (role == "Ending" and last != len(clips) - 1) or
                not 9.5 <= seconds <= 15):
            raise ValueError(f"The {role.lower()} needs {minimum}–3 independent native-audio fragments in its own "
                             "section. Restore the section or generate and synchronize again.")
        if role.startswith("Highlight") and previous >= 0 and first == previous + 1:
            raise ValueError(f"{role} needs its own narration boundary.")
        previous = last


def native_audio(clips, settings, has_audio, fps, min_gap=5):
    """Mark existing picture edits, sampling one internal clip per timeline region."""
    if not clips or not has_audio or settings.get("omit_auto_audio"):
        return clips
    if settings.get("extended"):
        return production_audio(clips, settings, fps)
    roles = {}
    if settings["opening"] and not settings.get("disable_Opening"):
        roles[0] = "Opening"
    if len(clips) > 1 and settings["ending"] and not settings.get("disable_Ending"):
        roles[len(clips) - 1] = "Ending"
    internal = len(clips) - 2
    count = min(settings["count"], max(0, internal))
    for region in range(count):
        first = 1 + region * internal // count
        last = 1 + (region + 1) * internal // count
        options = [i for i in range(first, last)
                   if all(not adjacent_conflict(clips[index], clips[i], fps, min_gap) for index in roles)]
        if options:
            roles[options[random.randrange(len(options))]] = "Highlight"
    return [replace(clip, original=True, role=roles[i]) if i in roles else clip
            for i, clip in enumerate(clips)]


def audio_structure(settings, clips):
    if settings.get("omit_auto_audio") or settings.get("native_audio"):
        return {}
    expected = {"Opening": int(bool(settings["opening"]) and not settings.get("disable_Opening")),
                "Highlight": settings["count"],
                "Ending": int(bool(settings["ending"]) and not settings.get("disable_Ending"))}
    present = dict.fromkeys(expected, 0)
    for group in clips:
        if group.highlight and group.movie_audio:
            role = group.role if group.role in {"Opening", "Ending"} else "Highlight"
            present[role] += 1
    return {role: [expected[role], present[role]] for role in expected if present[role] < expected[role]}


def cinema(movie, analysis, evidence, cache, progress, settings, existing=(), script=(), min_gap=5, *,
           reserved=(), omissions=None, bookend_neighbors=(), audit=None, pause_fractions=(), observations=None):
    if omissions is None:
        omissions = []
    if audit is None:
        audit = []
    expected = {role: count for role, count in (
        ("Opening", int(bool(settings["opening"]))), ("Highlight", settings["count"]),
        ("Ending", int(bool(settings["ending"])))) if count and not settings.get(f"disable_{role}")}
    if not movie.has_audio:
        if expected:
            omissions.append("The movie has no original audio stream.")
        return []
    from .planning import tokens

    screened = {}
    ambience = {
        start for start, row in (observations or {}).items()
        if re.search(r"\b(wind|rain|water|river|waves|storm|birds|fire|waterfall|forest)\b",
                     f"{row.get('description', '')} {row.get('environment', [])}", re.I)
    }
    visual_context = {
        start: tokens(" ".join([str(row.get("description", "")),
                               *(str(row.get(key, [])) for key in ("objects", "environment"))]))
        for start, row in (observations or {}).items()
    }
    ordered = sorted(analysis.candidates, key=lambda c: c.start)
    picture_index = (tuple(c.start for c in ordered), ordered)

    def joins(group):
        if not bookend_neighbors:
            return True
        if group.role == "Opening":
            return not adjacent_conflict(group, bookend_neighbors[0], movie.fps, min_gap)
        if group.role == "Ending":
            return not adjacent_conflict(bookend_neighbors[-1], group, movie.fps, min_gap)
        return True

    available = [c for c in analysis.candidates if not c.production_card]
    starts = {c.start for c in available}
    by_start = {c.start: c for c in available}
    marked = []
    for clip in existing:
        try:
            validate([clip], movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
        except ValueError:
            if clip.locked:
                raise ValueError("Unlock the legacy original-audio group before rebuilding its picture.")
            try:
                repaired = fingerprint_highlight(movie, analysis, clip.start, clip.end, cache=cache, role=clip.role,
                                                 reserved=(*marked, *reserved), min_gap=min_gap, screened=screened,
                                                 picture_index=picture_index, observations=observations, visual_context=visual_context)
            except ValueError:
                progress("Skipped legacy audio group: no suitable non-adjacent picture.")
            else:
                marked.append(replace(repaired, muted=clip.muted))
        else:
            marked.append(clip)
    sections = [("Opening", settings["opening"], 0.18, script[0].evidence if script else ()),
                *[("Highlight", settings["length"], (i + 1) / (settings["count"] + 1), ())
                  for i in range(settings["count"])],
                ("Ending", settings["ending"], 0.82, script[-1].evidence if script else ())]
    rows = []
    passage_evidence = {}
    seen = Counter()
    missing = {role: wanted - found for role, (wanted, found) in audio_structure(settings, marked).items()}
    for role, seconds, position, relevant in sections:
        seen[role] += 1
        if seen[role] > missing.get(role, 0):
            continue
        if role == "Highlight" and pause_fractions:
            position = min(pause_fractions, key=lambda value: abs(value - position))
        related = [(a, b) for a, b, _ in relevant]
        counts = Counter()
        row = {"role": role, "slot": seen[role], "observed_dialogue_cues": len(evidence.captions),
               "requested_seconds": seconds, "counts": counts}
        audit.append(row)
        attempts = []
        fallback_rank = {}
        durations = (seconds,) if role != "Highlight" else tuple(dict.fromkeys((seconds, 12, 10, 15)))
        for duration in durations:
            length = round(duration * movie.fps)
            for start in starts:
                end = start + length
                if end > analysis.frames:
                    counts["passage_outside_movie"] += 1
                    continue
                key = start, end
                if key not in passage_evidence:
                    first, last = start / movie.fps, end / movie.fps
                    left = max(0, int((first + analysis.offset) * 20))
                    right = min(len(evidence.peaks), int((last + analysis.offset) * 20))
                    peaks = evidence.peaks[left:right]
                    passage_evidence[key] = (
                        (evidence.score(float(first + analysis.offset), float(last + analysis.offset)),
                         sum(any(a < point < b for a, b in evidence.captions) for point in (first, last)),
                         any(a < last and first < b for a, b in evidence.captions))
                        if peaks and max(peaks) >= .003 else None)
                sound_and_boundaries = passage_evidence[key]
                if sound_and_boundaries is None:
                    counts["no_audible_waveform"] += 1
                    continue
                sound, boundaries, speech_overlap = sound_and_boundaries
                support = any(start <= a < end for a, _, _ in relevant)
                score = (sound + .20 * by_start[start].score + float(support) - boundaries
                         - 2 * abs(start / analysis.frames - position) - .04 * abs(duration - seconds))
                attempts.append((duration != seconds, -score, start, end))
                # A visible environmental subject and audible waveform are useful
                # leads. Neither a missing subtitle nor a waveform proves silence.
                fallback_rank[start, end] = (duration != seconds, speech_overlap, start not in ambience)
        bins = ({}, {})
        for alternative, _, start, end in sorted(attempts):
            buckets = bins[alternative].setdefault(start // max(1, round(30 * movie.fps)), [])
            if len(buckets) < 8:
                buckets.append((start, end))
        # Try most slots at their requested length, with room for shorter recovery passages.
        diverse = [[bucket[i] for i in range(8) for bucket in group.values() if i < len(bucket)]
                   for group in bins]
        diverse = [*diverse[0][:72], *diverse[1][:24], *diverse[0][72:], *diverse[1][24:]]
        probes = [(start, end, False) for start, end in diverse[:24]]
        # Favor evidence of an ambient setting while keeping ranked passages from
        # each temporal bin. The same soundtrack may succeed with a new chain.
        options = sorted(diverse[:96], key=fallback_rank.__getitem__)
        shorter = [pair for pair in options if fallback_rank[pair][0]]
        if shorter:
            options = list(dict.fromkeys((*options[:60], *shorter[:12], *options[60:])))
        probes.extend((start, end, True) for start, end in options[:72])
        rows.append((role, related, probes, row))
    best = {}
    tested = [set() for _ in rows]
    evaluated = [set() for _ in rows]
    roots = [{} for _ in rows]
    fallback_groups = [set() for _ in rows]
    visits = 0
    passage_limit = 96

    def conflicting_audio(start, end, chosen):
        return any(start < c.end and c.start < end for c in chosen if c.movie_audio)

    def propose(index, start, end, fallback, chosen):
        role, related, _, row = rows[index]
        counts = row["counts"]
        if conflicting_audio(start, end, chosen):
            counts["reserved_audio"] += 1
            return None
        key = start, end, fallback
        if key in roots[index]:
            cached = roots[index][key]
            if cached is not None and (chosen == marked or cached.picture and
                                       not any(overlaps(cached, c) for c in chosen)):
                counts["cached_compatible_picture"] += 1
                return cached
            if cached is None and chosen == marked:
                return None
        if counts["passages_tried"] >= passage_limit:
            row["search_budget_exhausted"] = True
            return None
        counts["passages_tried"] += 1
        tested[index].add((start, end))
        chain_report = {}
        if fallback:
            counts["fallback_passages_tried"] += 1
        try:
            group = fingerprint_highlight(movie, analysis, start, end, cache=cache, role=role,
                reserved=(*chosen, *reserved), min_gap=min_gap, screened=screened,
                rejected=counts, related=related, picture_index=picture_index,
                observations=observations, evaluated=evaluated[index], visual_context=visual_context,
                fallback=fallback, chain_report=chain_report)
        except ValueError as error:
            counts["no_complete_picture_chain"] += 1
            chain_report["failure"] = str(error)
            group = None
        if fallback:
            row.setdefault("fallback_trials", []).append({"audio_frames": [start, end], **chain_report})
        if group is not None and not joins(group):
            counts["bookend_join"] += 1
            group = None
        if group is not None:
            counts["valid_passages"] += 1
            if fallback:
                fallback_groups[index].add(group)
        if chosen == marked:
            roots[index][key] = group
        return group

    # Give each section independent candidates before trying combinations of reservations.
    progress("Screening original-audio passages for every requested section…")
    for index, (_, _, candidates, row) in enumerate(rows):
        row.update(search_budget=passage_limit, eligible_passages=len(candidates), search_budget_exhausted=False)
        # Screen the top semantic choices, then give the graph an independent probe.
        for start, end, fallback in candidates[:36]:
            if propose(index, start, end, fallback, marked) is not None:
                break

    def reserve(index, selected):
        nonlocal best, visits
        if len(selected) > len(best):
            best = dict(selected)
        if index == len(rows):
            return len(best) == len(rows)
        if len(selected) + len(rows) - index <= len(best):
            return False
        visits += 1
        if visits > 1024:
            return False
        _, _, candidates, row = rows[index]
        chosen = [*marked, *selected.values()]
        for start, end, fallback in candidates:
            group = propose(index, start, end, fallback, chosen)
            if group is None:
                continue
            if reserve(index + 1, {**selected, index: group}):
                return True
            row["counts"]["backtracked"] += 1
        return reserve(index + 1, selected)

    progress("Reserving original-audio picture before narrated footage…")
    reserve(0, {})
    for index, (_, _, _, row) in enumerate(rows):
        row["search_budget_exhausted"] = row["counts"]["passages_tried"] >= passage_limit
        row["unique_passages_tried"] = len(tested[index])
        row["unique_picture_candidates_checked"] = len(evaluated[index])
        row["combination_budget_exhausted"] = visits > 1024
        if index in best:
            group = best[index]
            row["selected_source_frames"] = [group.start, group.end]
            row["fallback_selected"] = group in fallback_groups[index]
        trials = row.get("fallback_trials", ())
        if trials:
            longest = max(trials, key=lambda trial: trial.get("longest_chain_frames", 0))
            row["best_fallback_trial"] = longest
    marked = [*marked, *best.values()]
    for role, (count, found) in audio_structure(settings, marked).items():
        omissions.append(f"{role}: found {found} of {count} requested original-audio sections with valid picture; see audio allocation report.")
    return marked


def bookends(clips):
    return ([c for c in clips if c.role == "Opening"] +
            [c for c in clips if c.role not in {"Opening", "Ending"}] +
            [c for c in clips if c.role == "Ending"])


def voiced_cues(quiet, cues):
    """Keep only physically quiet intervals outside timestamped speech."""
    speech = sorted((int(cue["start"] * RATE), ceil(cue["end"] * RATE)) for cue in cues)
    result = []
    index = 0
    for first, last in quiet:
        while index < len(speech) and speech[index][1] <= first:
            index += 1
        cursor = first
        for offset in range(index, len(speech)):
            start, end = speech[offset]
            if start >= last:
                break
            if start > cursor:
                result.append((cursor, start - 1))
            cursor = max(cursor, end + 1)
            if cursor > last:
                break
        if cursor <= last:
            result.append((cursor, last))
    return result


def join_removed_cut(clips, index, movie, analysis, cache):
    """Restore a source fragment split by an original-audio cut that has since been removed."""
    if not 0 < index < len(clips):
        return clips
    left, right = clips[index - 1:index + 1]
    if (left.end != right.start or left.movie_audio or right.movie_audio or left.locked or right.locked
            or left.role or right.role or left.gap or right.gap):
        return clips
    parent = next((clip for clip in getattr(analysis, "candidates", ())
                   if clip.start <= left.start < right.end <= clip.end and clip.shot == left.shot == right.shot), None)
    if parent:
        joined = resized(movie, analysis, parent, left.start, right.end, cache)
    elif left.shot is not None and left.shot == right.shot and (right.end - left.start) / movie.fps <= 5:
        # Both verified pieces came from one selected source range. The caller revalidates the joined cut.
        joined = replace(left, end=right.end, last=right.last, samples=left.samples + right.samples)
    else:
        return clips
    return [*clips[:index - 1], joined, *clips[index + 1:]]


def positions(picture, fps):
    cursor = samples = 0
    interruptions = []
    schedule = []
    for original, start, end in audio_spans(picture):
        count = round(end * RATE / fps) - round(start * RATE / fps)
        if original:
            if cursor and (not interruptions or samples != interruptions[-1]):
                interruptions.append(samples)
        else:
            schedule.append((samples, samples + count))
            samples += count
        cursor = end
    return schedule, samples, interruptions


def break_candidates(cuts, total, inserted, quiet, preferred, fps):
    """Use the existing picture clock to project quiet intervals onto eligible source cuts."""
    candidates = set()
    samples_per_frame = Fraction(RATE) / fps
    # Original audio inserts shift the sub-frame audio clock by less than one sample per edit.
    # The final trial checks the exact count using the same frame-clock math as the renderer.
    for low, high in quiet:
        begin = max(1, ceil(low / samples_per_frame) - 1)
        end = min(total - 1, int(high / samples_per_frame) + 1)
        if begin > end:
            continue
        first = bisect_left(cuts, begin)
        last = bisect_left(cuts, end + 1)
        candidates.update(cuts[first:last])
        sample = min(high, max(low, round(preferred * samples_per_frame)))
        frame = round(sample / samples_per_frame)
        candidates.update((frame - 1, frame, frame + 1))
    previous = max(inserted, default=0)
    return sorted((frame for frame in candidates if previous < frame < total),
                  key=lambda frame: (abs(frame - preferred), frame))


def retime_cut(body, offsets, frame, movie, analysis, cache):
    index = bisect_left(offsets, frame)
    for cut in (index, index - 1):
        if not 0 <= cut < len(body) - 1:
            continue
        left, right = body[cut:cut + 2]
        shift = frame - offsets[cut]
        sizes = left.frames + shift, right.frames - shift
        if (left.locked or right.locked or left.role or right.role or left.shot == right.shot
                or not all(0 < size / movie.fps <= 5 for size in sizes)):
            continue
        edited = []
        for clip, size in zip((left, right), sizes):
            parent = next((c for c in getattr(analysis, "candidates", ())
                           if c.shot == clip.shot and c.start <= clip.start and clip.start + size <= c.end), None)
            if size <= clip.frames:
                parent = clip
            if parent is None:
                break
            edited.append(resized(movie, analysis, parent, clip.start, clip.start + size, cache))
        if len(edited) == 2:
            return [*body[:cut], *edited, *body[cut + 2:]]
    return None


def insert_groups(body, opening, ending, groups, recording, quiet, movie, analysis, cache, min_gap, progress, notices, omissions):
    fps = movie.fps
    total = sum(c.frames for c in body)

    def candidate_picture(picture, offsets):
        out = list(opening)
        frame = 0
        for clip in picture:
            if frame in offsets:
                out.append(offsets[frame])
            out.append(clip)
            frame += clip.frames
        return [*out, *ending]

    best = None
    attempts = 0

    def search(number, picture, offsets, moved, skipped):
        nonlocal best, attempts
        if best and len(skipped) >= len(best[2]):
            return False
        if number == len(groups):
            result = candidate_picture(picture, offsets)
            try:
                validate(result, fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
            except ValueError:
                return False
            best = result, moved, skipped
            return not skipped
        group, preferred = groups[number]
        cuts = list(accumulate(c.frames for c in picture))
        candidates = break_candidates(cuts, total, offsets, quiet, preferred, fps)
        if group.locked:
            candidates = [preferred] if preferred in candidates else []
        for frame in candidates:
            if attempts >= 320:
                break
            attempts += 1
            at = bisect_left(cuts, frame)
            try:
                trial = picture if cuts[at] == frame else retime_cut(picture, cuts, frame, movie, analysis, cache)
            except (OSError, RuntimeError, ValueError):
                continue
            if trial is None:
                continue
            anchors = {**offsets, frame: group}
            proposed = candidate_picture(trial, anchors)
            if any(audio not in proposed for audio in anchors.values()):
                continue
            _, capacity, boundaries = positions(proposed, fps)
            if capacity < recording.frames or any(
                    point < recording.frames and last_pause(quiet, point, point) is None for point in boundaries):
                continue
            try:
                validate(proposed, fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
            except ValueError:
                continue
            next_moved = moved if frame == preferred else [*moved, frame]
            if search(number + 1, trial, anchors, next_moved, skipped):
                return True
        if group.locked:
            return False
        return search(number + 1, picture, offsets, moved, [*skipped, group])

    search(0, body, {}, [], [])
    if best is None:
        validate(candidate_picture(body, {}), fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
        raise ValueError("A protected original-audio cut could not be aligned to a verified pause.")
    result, moved, skipped = best
    for frame in moved:
        note = f"Moved original-audio cut to {float(frame / fps):.1f} s of narration."
        notices.append(note)
        progress(note)
    for group in skipped:
        note = f"Skipped original audio at source {float(group.start / fps):.1f} s: no compatible verified pause and strict picture join."
        notices.append(note)
        if omissions is not None:
            omissions.append(note)
        progress(note)
    return result


def grow_picture(body, originals, needed, movie, analysis, min_gap, script, *, nonlinear=False):
    """Extend only with unused cached footage that satisfies existing cut protections."""
    fps = movie.fps
    sources = [*body, *originals]
    permitted = [(a, b) for section in script for a, b, _ in section.evidence]
    permitted.extend(pair for section in script for pair in section.alternatives)
    def supported(clip):
        return not script or any(a <= clip.start < clip.end <= b for a, b in permitted)

    candidates = [c for c in unused_picture(analysis, sources) if 0 < c.frames <= 5 * fps and supported(c)]
    result = list(body)
    for clip in sorted(candidates, key=lambda c: (-c.score, c.start)):
        if any(reuses_picture(clip, item) for item in result):
            continue
        placements = []
        for index in range(len(result) + 1):
            left = result[index - 1] if index else originals[0] if originals and originals[0].role == "Opening" else None
            right = result[index] if index < len(result) else originals[-1] if originals and originals[-1].role == "Ending" else None
            # Keep added picture between its neighbors in source order when both are narrated.
            if not nonlinear and left and not left.movie_audio and left.start >= clip.start:
                continue
            if not nonlinear and right and not right.movie_audio and clip.start >= right.start:
                continue
            if ((left and adjacent_conflict(left, clip, fps, min_gap))
                    or (right and adjacent_conflict(clip, right, fps, min_gap))):
                continue
            distance = min((abs(clip.start - neighbor.start) for neighbor in (left, right) if neighbor), default=0)
            if nonlinear:
                from .editorial import region
                repeats = sum(region(clip, analysis.frames) == region(neighbor, analysis.frames)
                              for neighbor in (left, right) if neighbor)
                placements.append((repeats, distance, index))
            else:
                placements.append((0, distance, index))
        if not placements:
            continue
        _, _, index = min(placements)
        result.insert(index, clip)
        needed -= clip.frames
        if needed <= 0:
            break
    return result


def reuses_picture(clip, used):
    return overlaps(clip, used) or (clip.shot is not None and any(
        clip.shot == piece.shot for piece in used.picture or (used,)))


def unused_picture(analysis, reserved):
    return (clip for clip in getattr(analysis, "candidates", ())
            if not clip.production_card and not clip.movie_audio and not clip.gap
            and not any(reuses_picture(clip, used) for used in reserved))


def rebuild_picture(body, originals, opening, ending, movie, analysis, min_gap, target=None):
    """Redistribute unused movie picture while keeping the protected edits."""
    from .planning import Shot, longest_route

    protected = [clip for clip in body if clip.locked or clip.role]
    anchors = [*opening, *protected, *ending]
    candidates = (clip for clip in unused_picture(analysis, [*originals, *protected])
                  if 0 < clip.frames <= 5 * movie.fps)
    pool = {str(clip.start): Shot(str(clip.start), clip, "", 0, "") for clip in candidates}
    route = (longest_route(pool, anchors, movie.fps, min_gap)
             if anchors == sorted(anchors, key=lambda clip: clip.start) else [])
    rebuilt = [clip for clip, _ in route if not clip.movie_audio]
    best = max((body, rebuilt), key=lambda clips: sum(clip.frames for clip in clips))
    if target is not None and sum(clip.frames for clip in best) < target:
        from .allocation import allocate
        reserved_frames = sum(clip.frames for clip in anchors if clip.movie_audio)
        preferred = {(clip.start, clip.end) for clip in body}
        options = {(clip.start, clip.end): clip for clip in analysis.candidates
                   if not (clip.production_card or clip.movie_audio or clip.gap)
                   and 0 <= clip.start < clip.end <= analysis.frames and clip.frames <= 5 * movie.fps}
        route, _ = allocate([(clip, key) for key, clip in options.items()], anchors,
                            movie.fps, analysis.frames, min_gap, target + reserved_frames,
                            preferred, lambda _: None, {})
        if route:
            return [clip for clip, _ in route if not clip.movie_audio]
    return best


def part_breaks(recording, count, fps, cues, *, distributed=False):
    """Use actual file joins, adding supplied sentence marks where needed."""
    points = []
    previous_end = 0
    for start, _, length in recording.boundaries:
        if start:
            aligned = round(int(Fraction(start, RATE) * fps) * RATE / fps)
            points.append(aligned if previous_end <= aligned <= start else start)
        previous_end = start + length
    if len(points) < count:
        sentences = [round(cue["end"] * RATE) for cue in cues
                     if cue.get("text", "").rstrip().endswith((".", "?", "!"))
                     and not any(other["start"] < cue["end"] < other["end"] for other in cues)]
        supplied = sorted(point for point in set(sentences) - set(points) if 0 < point < recording.frames)
        points.extend(supplied[:count - len(points)])
    points = sorted(set(point for point in points if 0 < point < recording.frames))
    if distributed:
        separation = recording.frames // (count * 4)
        points = [point for point in points if separation <= point <= recording.frames - separation]
        if len(points) < count:
            quiet = [(start + end) // 2 for start, end in quiet_ranges(recording)]
            for slot in range(1, count + 1):
                target = recording.frames * slot // (count + 1)
                choices = [point for point in quiet if separation <= point <= recording.frames - separation
                           and all(abs(point - old) >= separation for old in points)]
                if choices and len(points) < count:
                    points.append(min(choices, key=lambda point: abs(point - target)))
        if len(points) < count:
            raise ValueError(f"Found {len(points)} usable narration joins for {count} highlights. "
                             "Add a part boundary or a short pause so no spoken content is cut.")
        return [(point, 1) for point in sorted(points)[:count]]
    if not points:
        return []
    slots = Counter(points[(2 * i + 1) * len(points) // (2 * count)] for i in range(count))
    return sorted(slots.items())


def fit_native_parts(recording, clips, movie, analysis, cache, min_gap, progress, script, breaks, sections=(), *, production=False, nonlinear=False):
    """Fit narrated blocks to file joins, then use the next valid montage clips as native audio."""
    fps = movie.fps
    opening = [clip for clip in clips if clip.movie_audio and clip.role == "Opening"]
    ending = [clip for clip in clips if clip.movie_audio and clip.role == "Ending"]
    body = [replace(clip, original=False, role="") if clip.movie_audio else clip
            for clip in clips if clip not in opening and clip not in ending]
    audio_count = sum(count for _, count in breaks)
    cuts = [*breaks, (recording.frames, 0)]
    starts = [0, *(sample for sample, _ in breaks)]
    budgets = [ceil(Fraction(stop - start, RATE) * fps) for start, (stop, _) in zip(starts, cuts)]
    # Allow for whole source fragments consumed by the audio slots and boundary trims.
    reserve = sum(budgets) + sum(frames for _, frames in sections) + int(5 * fps) * (audio_count + len(breaks))
    pending_sections = iter(sections)
    available = sum(clip.frames for clip in body)
    bookends = opening + ending
    if available < reserve:
        body = grow_picture(body, bookends, reserve - available, movie, analysis, min_gap, (), nonlinear=nonlinear)
        if sum(clip.frames for clip in body) < reserve:
            body = rebuild_picture(body, bookends, opening, ending, movie, analysis, min_gap, reserve)

    progress("Fitting narrated picture to imported part and sentence boundaries…")
    result = list(opening)
    for frames, (_, count) in zip(budgets, cuts):
        first = bisect_left(list(accumulate(clip.frames for clip in body)), frames) + 1
        if count:
            targets = [next(pending_sections) for _ in range(count)] if sections else []
            for index in range(first, len(body)):
                end = index
                marked = []
                if targets:
                    for role, target in targets:
                        frames_used = 0
                        while end < len(body) and not (body[end].locked or body[end].role):
                            size = end - index if production else 0
                            if (production and (size >= 3 or size >= 2 and frames_used >= 9.5 * fps
                                                and frames_used + body[end].frames > target)
                                    or frames_used + body[end].frames > (15 * fps if production else target)):
                                break
                            marked.append(replace(body[end], original=True, role=role))
                            frames_used += body[end].frames
                            end += 1
                        if (production and (frames_used < 9.5 * fps or len([c for c in marked if c.role == role]) < 2)
                                or not production and frames_used < max(1, target - int(5 * fps) + 1)):
                            marked = [c for c in marked if c.role != role]
                            break
                    if len({c.role for c in marked}) != count:
                        continue
                else:
                    end = index + count
                    marked = [replace(clip, original=True, role="Highlight") for clip in body[index:end]
                              if not clip.locked and not clip.role]
                    if len(marked) != count:
                        continue
                if end >= len(body):
                    continue
                try:
                    fitted = fit_run(body[:index], frames, result[-1] if result else None,
                                     movie, analysis, cache, min_gap, following=marked[0])
                    validate([*result[-1:], *fitted, *marked, body[end]], fps, analysis.frames,
                             has_audio=movie.has_audio, min_gap=min_gap)
                except ValueError:
                    continue
                result.extend([*fitted, *marked])
                body = body[end:]
                break
            else:
                raise ValueError("The available footage cannot cover a narration section and its native-audio clips under the strict cut rules.")
        else:
            if sum(clip.frames for clip in body) < frames:
                raise ValueError("The available footage cannot cover the final narration section.")
            result.extend(fit_run(body, frames, result[-1] if result else None, movie, analysis, cache,
                                  min_gap, following=ending[0] if ending else None))
    result.extend(ending)
    validate(result, fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
    spans, length, _ = positions(result, fps)
    schedule = []
    for (position, capacity), start, (stop, _) in zip(spans, starts, cuts, strict=True):
        if capacity - position < stop - start:
            raise ValueError("The frame clock cannot retain every narration sample at the selected boundary.")
        schedule.append((position, start, stop))
    return result, fitted_evidence(script, result), tuple(schedule), length, False


def fitted_evidence(script, result):
    return [replace(section, evidence=tuple(
        (clip.start, clip.end, description) for clip in result if not clip.movie_audio
        for a, b, description in section.evidence if a <= clip.start < clip.end <= b
    )) for section in script]


def fit_recording(recording, clips, movie, analysis, cache, min_gap, progress, *, script=(), cues=(), notices=None, omissions=None, restored=(), production=False, nonlinear=False):
    """Fit picture first, then insert original audio only at verified narration pauses."""
    from .narration import section_blocks

    if has_picture_gap(clips):
        raise ValueError("Fill unresolved picture gaps before synchronizing.")
    if notices is None:
        notices = []
    fps = movie.fps
    active = [clip for clip in clips if clip.movie_audio and clip.role not in {"Opening", "Ending"}]
    if (active and not restored and not any(clip.highlight for clip in clips)
            and all(clip.role.startswith("Highlight") and not clip.locked for clip in active)):
        targets = Counter()
        for clip in active:
            if clip.role != "Highlight":
                targets[clip.role] += clip.frames
        breaks = part_breaks(recording, len(targets) or len(active), fps, cues, distributed=production)
        if breaks:
            return fit_native_parts(recording, clips, movie, analysis, cache, min_gap, progress, script, breaks,
                                    tuple(targets.items()), production=production, nonlinear=nonlinear)
    quiet = voiced_cues(quiet_ranges(recording), cues)
    clips = [*clips, *restored]
    opening = [c for c in clips if c.movie_audio and c.role == "Opening"]
    ending = [c for c in clips if c.movie_audio and c.role == "Ending"]
    body = []
    groups = []
    source_frames = 0
    join_at = None
    for clip in clips:
        if clip.movie_audio:
            if clip.role not in {"Opening", "Ending"}:
                groups.append((clip, source_frames))
                join_at = len(body)
            continue
        body.append(clip)
        if join_at is not None:
            body = join_removed_cut(body, join_at, movie, analysis, cache)
        join_at = None
        source_frames += clip.frames
    original = [*opening, *(group for group, _ in groups), *ending]
    original_frames = sum(clip.frames for clip in original)
    picture_target = adaptive_frames(clips, fps, recording.frames)
    total = picture_target - original_frames
    conflicts = [c for c in body if any(overlaps(c, group) for group in original)]
    free = [c for c in body if c not in conflicts]
    while opening and free and adjacent_conflict(opening[-1], free[0], fps, min_gap):
        conflicts.append(free.pop(0))
    while ending and free and adjacent_conflict(free[-1], ending[0], fps, min_gap):
        conflicts.append(free.pop())
    if any(c.locked for c in conflicts):
        raise ValueError("Reserved original audio overlaps protected narrated picture.")
    if conflicts:
        body = [c for c in body if c not in conflicts]
        note = f"Reallocated {len(conflicts)} narrated clips to reserve original-audio picture."
        notices.append(note)
        progress(note)
    available = sum(clip.frames for clip in body)
    if available < total:
        progress(f"Picture budget: {float(picture_target / fps):.3f} s including original audio. "
                 f"Adding {float((total - available) / fps):.3f} s of narrated picture…")
        body = grow_picture(body, original, total - available, movie, analysis, min_gap, script, nonlinear=nonlinear)
        expanded = sum(clip.frames for clip in body)
        if expanded < total and not any(clip.highlight for clip in original):
            if script:
                body = grow_picture(body, original, total - expanded, movie, analysis, min_gap, (), nonlinear=nonlinear)
                expanded = sum(clip.frames for clip in body)
            if expanded < total:
                progress("Redistributing narrated picture across unused cached cuts…")
                body = rebuild_picture(body, original, opening, ending, movie, analysis, min_gap, total)
                expanded = sum(clip.frames for clip in body)
        if expanded < total:
            raise ValueError(f"Narration needs {float(total / fps):.3f} s of picture. "
                             f"{float(expanded / fps):.3f} s could be placed using the selected picture and eligible cached cuts.")
        note = f"Added {float((expanded - available) / fps):.1f} s from cached footage to fit narration."
        notices.append(note)
        progress(note)

    def fit_sections(blocks):
        picture = []
        narrated = 0
        for number, (items, _, audio_end) in enumerate(blocks, 1):
            progress(f"Fitting narrated picture · section {number}/{len(blocks)}")
            finish = total if audio_end == recording.frames else round(Fraction(audio_end, RATE) * fps)
            amount = finish - narrated
            if sum(clip.frames for clip in items) < amount:
                raise ValueError("This script section does not have enough picture for its recorded duration.")
            previous = picture[-1] if picture else opening[-1] if opening else None
            following = ending[0] if finish == total and ending else None
            picture.extend(fit_run(items, amount, previous, movie, analysis, cache, min_gap, following=following))
            narrated = finish
        if narrated != total:
            raise ValueError("The fitted picture does not cover the recording.")
        return picture

    sections, aligned = list(script), False
    if script and cues:
        try:
            blocks, aligned_sections, aligned = section_blocks(recording, body, script, cues, quiet, fps)
            body_fitted = fit_sections(blocks)
            sections = aligned_sections
        except (ValueError, RuntimeError):
            aligned = False
            note = "Could not apply precise script timing. Preserved the existing order of narrated picture."
            notices.append(note)
            progress(note)
    if not aligned:
        body_fitted = fit_sections([(body, 0, recording.frames)])
    newly_restored = [group for group in restored if group.role not in {"Opening", "Ending"}]
    anchors = {group: round(total * Fraction(i + 1, len(newly_restored) + 1))
               for i, group in enumerate(newly_restored)}
    groups = [(group, anchors.get(group, frame if group.locked else round(Fraction(frame * total, max(1, source_frames)))))
              for group, frame in groups]
    if anchors:
        groups.sort(key=lambda item: item[1])
    result = insert_groups(body_fitted, opening, ending, groups, recording, quiet, movie, analysis,
                           cache, min_gap, progress, notices, omissions)
    spans, length, _ = positions(result, fps)
    if length < recording.frames:
        raise ValueError("The fitted frame clock leaves an uncovered narration sample.")
    schedule = tuple((first, first, min(end, recording.frames)) for first, end in spans if first < recording.frames)
    validate(result, fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
    return result, fitted_evidence(sections, result), schedule, length, aligned


def fit_run(run, frames, previous, movie, analysis, cache, min_gap, *, following=None):
    remaining = sum(c.frames for c in run) - frames
    edits = list(run)
    for index in range(len(edits) - 1, -1, -1):
        if not remaining:
            break
        clip = edits[index]
        if clip.locked or clip.role:
            continue
        left = edits[index - 1] if index else previous
        right = edits[index + 1] if index + 1 < len(edits) else following
        if clip.frames > remaining:
            trimmed = resized(movie, analysis, clip, clip.start, clip.end - remaining, cache)
            if any(neighbor and adjacent_conflict(neighbor, trimmed, movie.fps, min_gap) for neighbor in (left, right)):
                continue
            edits[index] = trimmed
            remaining = 0
            break
        if left and right and adjacent_conflict(left, right, movie.fps, min_gap):
            continue
        edits.pop(index)
        remaining -= clip.frames
    if remaining:
        raise ValueError("Locked clips or protected cuts leave too much picture for this narration section.")
    return edits
