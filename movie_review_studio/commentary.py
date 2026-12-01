"""Import commentary and align it to independently recognized speech."""
import re
import sys
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from .analysis import atomic_json
from .media import Cancelled, ffmpeg, identity

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def read_document(path):
    if path.suffix.lower() == ".docx":
        with ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > 8_000_000:
                raise ValueError("The Word commentary is too large.")
            root = ElementTree.fromstring(archive.read(info))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        prefix = "{" + ns["w"] + "}"
        values = {prefix + name: value for name, value in (("br", "\n"), ("cr", "\n"), ("tab", "\t"))}
        return "\n".join("".join((node.text or "") if node.tag == prefix + "t" else values.get(node.tag, "")
                                 for node in paragraph.iter()) for paragraph in root.findall(".//w:p", ns))
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")


def words(text):
    return TOKEN.findall(text.casefold())


def align(text, recognized):
    sentences = [sentence.strip() for sentence in SENTENCE.split(text) if sentence.strip()]
    reference = [token for sentence in sentences for token in words(sentence)]
    spoken = [(token, row["start"], row["end"]) for row in recognized for token in words(row["text"])]
    match = SequenceMatcher(None, reference, [item[0] for item in spoken], autojunk=False)
    mapped = {i + delta: spoken[j + delta] for i, j, count in match.get_matching_blocks()
              for delta in range(count)}
    cues, unmatched = [], []
    cursor = 0
    for sentence in sentences:
        count = len(words(sentence))
        found = [mapped[index] for index in range(cursor, cursor + count) if index in mapped]
        cursor += count
        if found and len(found) >= .65 * count and found[-1][2] > found[0][1]:
            cues.append(dict(start=found[0][1], end=found[-1][2], text=sentence))
        else:
            unmatched.append(sentence)
    return cues, unmatched


def recognize(audio, cache, progress):
    import json
    try:
        from faster_whisper import WhisperModel
        import numpy as np
    except (ImportError, OSError) as error:
        raise RuntimeError(f"CPU transcription dependencies could not load: {error}") from error

    stamp = sha256(f"{identity(audio)}:base.en:words:1".encode()).hexdigest()
    saved = cache / f"narration-speech-{stamp}.json"
    if saved.is_file():
        progress(f"Narration transcription · reused timing for {audio.name}")
        return json.loads(saved.read_text(encoding="utf-8"))
    progress(f"Narration transcription · loading CPU base.en for {audio.name}")
    bundled = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "narration-model"
    local = cache / "speech-models" / "base.en"
    packaged = next((path for path in (local, bundled) if (path / "model.bin").is_file()), None)
    try:
        model = WhisperModel(str(packaged) if packaged else "base.en", device="cpu", compute_type="int8", cpu_threads=6,
                             download_root=str(cache / "speech-models"))
    except Exception as error:
        raise RuntimeError(f"Could not load or download the faster-whisper base.en model: {error}") from error
    try:
        pcm = ffmpeg("-i", str(audio), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                     "-f", "s16le", "pipe:1", binary=True)
        signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    except Cancelled:
        raise
    except Exception as error:
        raise RuntimeError(f"Could not decode narration audio {audio.name}: {error}") from error
    try:
        segments, info = model.transcribe(signal, language="en", beam_size=3, word_timestamps=True,
                                           vad_filter=True)
        cues, tokens = [], []
        for number, segment in enumerate(segments, 1):
            progress(f"Narration transcription · {audio.name} · {min(100, round(100 * segment.end / info.duration))}% · {number} speech segments")
            if segment.text.strip():
                cues.append(dict(start=segment.start, end=segment.end, text=segment.text.strip()))
            tokens.extend(dict(start=word.start, end=word.end, text=word.word)
                          for word in (segment.words or ()) if word.end > word.start)
    except Cancelled:
        raise
    except Exception as error:
        raise RuntimeError(f"CPU transcription failed for {audio.name}: {error}") from error
    if not cues:
        raise ValueError(f"No English speech was recognized in {audio.name}.")
    result = dict(cues=cues, tokens=tokens)
    atomic_json(saved, result)
    return result


def timing(recording, parts, documents, timed, captions, cache, progress):
    from .narration import RATE, transcript

    if timed:
        return sorted(timed, key=lambda cue: cue["start"]), []
    if not documents:
        existing = transcript(recording, parts, captions, cache, progress, supplied_only=True)
        if existing:
            return existing, []
    cues, tokens, unmatched, aligned_parts = [], [], [], []
    for index, (part, (position, head, length)) in enumerate(zip(parts, recording.boundaries)):
        progress(f"Narration part {index + 1}/{len(parts)} · {part.path.name}")
        speech = recognize(part.path, cache, progress)

        def transfer(rows):
            return [dict(row, start=(position + start) / RATE, end=(position + end) / RATE)
                    for row in rows
                    if (end := min(length, round(row["end"] * RATE) - head)) >
                    (start := max(0, round(row["start"] * RATE) - head))]

        cue_part, token_part = transfer(speech["cues"]), transfer(speech["tokens"])
        cues.extend(cue_part)
        tokens.extend(token_part)
        if len(documents) == len(parts):
            aligned, missing = align(documents[index], token_part)
            aligned_parts.extend(aligned)
            unmatched.extend(missing)
    if not documents:
        return cues, []
    if len(documents) == len(parts):
        return aligned_parts, unmatched
    return align("\n".join(documents), tokens)


def write_captions(cache, cues):
    import json
    key = sha256(json.dumps(cues, sort_keys=True).encode()).hexdigest()

    def clock(seconds, separator):
        whole, milli = divmod(round(seconds * 1000), 1000)
        minute, second = divmod(whole, 60)
        hour, minute = divmod(minute, 60)
        return f"{hour:02}:{minute:02}:{second:02}{separator}{milli:03}"

    for extension, separator in (("srt", ","), ("vtt", ".")):
        destination = cache / f"narration-aligned-{key}.{extension}"
        body = "\n\n".join(f"{index}\n{clock(row['start'], separator)} --> "
                            f"{clock(row['end'], separator)}\n{row['text']}"
                            for index, row in enumerate(cues, 1))
        destination.write_text(("WEBVTT\n\n" if extension == "vtt" else "") + body + "\n", encoding="utf-8")


def caption_parts(documents, recording):
    from .narration import RATE, parse_captions

    cues = []
    if len(documents) not in (1, len(recording.boundaries)):
        raise ValueError("Timed commentary parts must match the imported narration parts.")
    for index, text in enumerate(documents):
        rows = parse_captions(text)
        if not rows:
            raise ValueError(f"Commentary captions {index + 1} contain no valid time cues.")
        position, head, length = ((0, 0, recording.frames) if len(documents) == 1 else
                                  recording.boundaries[index])
        for row in rows:
            start = max(0, round(row["start"] * RATE) - head)
            end = min(length, round(row["end"] * RATE) - head)
            if end > start:
                cues.append(dict(row, start=(position + start) / RATE, end=(position + end) / RATE))
    if not cues:
        raise ValueError("Commentary captions fall outside the imported narration.")
    return cues


def read_preview(text, recording):
    from math import isfinite
    if not recording:
        raise ValueError("Import and merge narration before editing timestamps.")
    cues, unmatched = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            start, end, sentence = (part.strip() for part in line.split("|", 2))
            if not sentence:
                raise ValueError
            if not (start or end):
                unmatched.append(sentence)
                continue
            start, end = float(start), float(end)
            if not (isfinite(start) and isfinite(end) and 0 <= start < end <= recording.duration + .0005):
                raise ValueError
        except ValueError:
            raise ValueError(f"Timing preview line {number} must contain valid start and end seconds and text.") from None
        cues.append(dict(start=start, end=end, text=sentence))
    return sorted(cues, key=lambda cue: cue["start"]), unmatched
