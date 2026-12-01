"""Rank already validated movie fragments against timed imported commentary."""
import re

from . import director, editorial, image_research, local_ai, planning
from .model import adjacent_conflict, validate


def align_commentary(text, cues):
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    if not paragraphs or not cues:
        raise ValueError("A commentary TXT needs timestamped narration for alignment.")
    sections = [director.ScriptSection(f"part-{i}", item, ()) for i, item in enumerate(paragraphs, 1)]
    aligned = director.match_recording(sections, cues)
    return [dict(start=aligned[item.id][0], end=aligned[item.id][1], text=item.text) for item in sections]


def rank_picture(movie, analysis, clips, cues, schedule, cache, vision_model, min_gap, progress):
    """Swap equal-frame muted fragments only. Native audio and the narration clock are invariant."""
    digest = local_ai.VisionBatch.remembered_digest(cache, vision_model)
    if not cues or not digest:
        return clips, "Deterministic montage · timestamped commentary or cached visual descriptions unavailable."
    vision = local_ai.VisionBatch(movie, analysis, cache, vision_model, digest)
    shots = planning.registry(analysis.candidates, vision.cached_observations(), movie, analysis.frames)
    descriptions = {(shot.clip.start, shot.clip.end): editorial.words(shot.text) for shot in shots.values()}
    if not descriptions:
        return clips, "Deterministic montage · no usable cached visual descriptions."
    timed = image_research.project_cues(cues, schedule, movie.fps)
    result = list(clips)
    topics = []
    descriptions_by_clip = {}
    position = 0
    for clip in clips:
        topics.append(editorial.words(" ".join(text for first, last, text in timed
                                                 if first < position + clip.frames and last > position)))
        descriptions_by_clip[clip] = descriptions.get((clip.start, clip.end), set())
        position += clip.frames
    swapped = 0
    for index, clip in enumerate(result):
        if clip.movie_audio or clip.locked or clip.role or not topics[index]:
            continue
        current = len(topics[index] & descriptions_by_clip[clip])
        candidates = sorted(
            (j for j in range(index + 1, len(result)) if result[j].frames == clip.frames
             and not (result[j].movie_audio or result[j].locked or result[j].role)),
            key=lambda j: -len(topics[index] & descriptions_by_clip[result[j]]))
        for j in candidates:
            proposed = result[j]
            if len(topics[index] & descriptions_by_clip[proposed]) <= current:
                break
            result[index], result[j] = proposed, clip
            if not any(adjacent_conflict(result[k], result[k + 1], movie.fps, min_gap)
                       for k in {index - 1, index, j - 1, j} if 0 <= k < len(result) - 1):
                swapped += 1
                break
            result[index], result[j] = clip, proposed
    validate(result, movie.fps, analysis.frames, has_audio=movie.has_audio, min_gap=min_gap)
    progress(f"Imported commentary · {swapped} compatible footage placements improved from cached descriptions")
    return result, (f"Cached visual matching improved {swapped} picture placements." if swapped else
                    "Deterministic montage · cached descriptions yielded no stronger compatible placements.")
