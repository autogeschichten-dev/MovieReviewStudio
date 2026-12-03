"""Deterministic capacity recovery from verified, frame-indexed movie ranges."""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil

from .model import DEFAULT_SOURCE_GAP, cut_issue, overlaps, source_gap, validate, video_segments


def coverage(candidates):
    """Count the union of the source intervals, independent of edit order."""
    total = right = 0
    for clip in sorted(candidates, key=lambda cut: (cut.start, cut.end)):
        total += max(0, clip.end - max(clip.start, right))
        right = max(right, clip.end)
    return total


def schedule_ranges(rows, weight, backwards=False):
    """Maximum-weight disjoint ranges. Alternatives with a shared start are retained."""
    def bounds(clip):
        return (-clip.end, -clip.start) if backwards else (clip.start, clip.end)

    ordered = sorted(rows, key=lambda row: bounds(row[0])[::-1])
    ends = [bounds(clip)[1] for clip, _ in ordered]
    best = [(0., 0)]
    choices = []
    for i, (clip, sid) in enumerate(ordered):
        start, _ = bounds(clip)
        before = bisect_right(ends, start, hi=i)
        take = (best[before][0] + weight(clip, sid), best[before][1] + clip.frames)
        choices.append(before if take > best[-1] else None)
        best.append(max(take, best[-1]))
    ranges = []
    cursor = len(ordered)
    while cursor:
        previous = choices[cursor - 1]
        if previous is None:
            cursor -= 1
        else:
            ranges.append(ordered[cursor - 1])
            cursor = previous
    return ranges


def allocate(rows, reserved, fps, source_frames, min_gap, target, prefer, progress, diagnostics, relevance=None):
    """Choose disjoint source coverage, then find a compatible editorial order."""
    gap_frames = ceil(max(DEFAULT_SOURCE_GAP, min_gap) * fps)
    opening = [clip for clip in reserved if clip.role == "Opening"]
    ending = [clip for clip in reserved if clip.role == "Ending"]
    middle = [clip for clip in reserved if clip.role not in {"Opening", "Ending"}]
    reserved_picture = [part for clip in reserved for part in video_segments(clip, fps)]
    by_id = {sid: clip for clip, sid in rows}
    # Cache join decisions only for the current search. Timestamp checks avoid
    # evaluating visual signatures for joins that already fail source separation.
    @lru_cache(maxsize=250_000)
    def join(left, right):
        a, b = by_id[left], by_id[right]
        tail = video_segments(a, fps)[-1]
        head = video_segments(b, fps)[0]
        if source_gap(tail, head) < gap_frames:
            return "overlap" if overlaps(tail, head) else "insufficient_source_gap"
        return cut_issue(tail, head, fps, min_gap)

    locked_rows = [(clip, f"reserved-{i}") for i, clip in enumerate(opening + middle + ending)]
    by_id.update((sid, clip) for clip, sid in locked_rows)
    available = [(clip, sid) for clip, sid in rows
                 if not any(overlaps(clip, original) for original in reserved_picture)
                 and not any(clip.shot is not None and clip.shot == original.shot
                             and source_gap(clip, original) < gap_frames for original in reserved_picture)]
    protected_frames = sum(clip.frames for clip in reserved)
    max_disjoint = schedule_ranges(available, lambda clip, _: clip.frames)
    upper = protected_frames + sum(clip.frames for clip, _ in max_disjoint)
    diagnostics.update(
        reserved_intersection_or_same_shot_gap=len(rows) - len(available),
        available_unique_seconds=float(coverage([clip for clip, _ in available]) / fps),
        disjoint_upper_bound_seconds=float(upper / fps),
        search_attempts=[],
    )
    if upper < target:
        return [], upper

    best_frames = 0
    opening_n, ending_n = len(opening), len(ending)

    def ranked(item):
        clip, sid = item
        return relevance(clip, sid) if relevance else (2 if sid in prefer else 0) + clip.score

    for attempt in range(4):
        if attempt == 0:
            disjoint = max_disjoint
        else:
            def weight(clip, sid):
                preference = ranked((clip, sid))
                return clip.frames + (min(12., max(0., preference)) if attempt == 2 else 0.)
            disjoint = schedule_ranges(available, weight, backwards=attempt % 2 == 1)
        disjoint_ids = {sid for _, sid in disjoint}
        # Visit widely separated source regions first, while preferring
        # narration-grounded footage within each region.
        lanes = [[] for _ in range(16)]
        for clip, sid in available:
            lane = min(15, clip.start * 16 // source_frames)
            lanes[lane].append((clip, sid))
        for lane in lanes:
            lane.sort(key=lambda item: (item[1] in disjoint_ids, ranked(item), item[0].frames,
                                        item[0].start if attempt % 2 else -item[0].start), reverse=True)
        stride_order = (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
        lane_order = stride_order[attempt:] + stride_order[:attempt]
        timeline = list(locked_rows)
        source = sorted((part.start, part.end) for part in reserved_picture)
        starts = [start for start, _ in source]
        shots = defaultdict(list)
        exact = set()

        def mark(clip):
            if clip.shot is not None:
                shots[clip.shot].append(clip)
            if clip.samples:
                exact.add(tuple(sample.pixels for sample in clip.samples))

        for clip in reserved_picture:
            mark(clip)
        rejections = Counter()
        frames = protected_frames
        for depth in range(max(map(len, lanes), default=0)):
            for lane in lane_order:
                if depth >= len(lanes[lane]):
                    continue
                clip, sid = lanes[lane][depth]
                position = bisect_right(starts, clip.start)
                if ((position and source[position - 1][1] > clip.start)
                        or (position < len(source) and clip.end > source[position][0])):
                    rejections["previously_selected_overlap"] += 1
                    continue
                if clip.shot is not None and any(source_gap(clip, other) < gap_frames for other in shots[clip.shot]):
                    rejections["previously_selected_same_shot_gap"] += 1
                    continue
                if clip.samples and tuple(sample.pixels for sample in clip.samples) in exact:
                    rejections["identical_sample_sequence"] += 1
                    continue
                reasons = Counter()
                # Prefer append before the ending; alternate attempts also
                # try the reverse construction order from a fresh reservation set.
                slots = range(opening_n, len(timeline) - ending_n + 1)
                if attempt % 2 == 0:
                    slots = reversed(slots)
                for slot in slots:
                    reason = ((join(timeline[slot - 1][1], sid) if slot else None)
                              or (join(sid, timeline[slot][1]) if slot < len(timeline) else None))
                    if not reason:
                        break
                    reasons[reason] += 1
                else:
                    rejections["no_compatible_join"] += 1
                    for reason in reasons:
                        rejections[f"join_{reason}"] += 1
                    continue
                timeline.insert(slot, (clip, sid))
                source.insert(position, (clip.start, clip.end))
                starts.insert(position, clip.start)
                mark(clip)
                frames += clip.frames
                if frames >= target:
                    break
            if frames >= target:
                break
        diagnostics["search_attempts"].append(dict(
            pass_number=attempt + 1, seconds=float(frames / fps), reasons=dict(rejections)))
        progress(f"Deterministic allocation · pass {attempt + 1}/4 · {float(frames / fps):.3f} s")
        if frames > best_frames:
            best_frames = frames
        if frames >= target:
            validate([clip for clip, _ in timeline], fps, source_frames, min_gap=min_gap)
            reserved_ids = {sid for _, sid in locked_rows}
            return [(clip, None if sid in reserved_ids else sid) for clip, sid in timeline], frames
    return [], best_frames
