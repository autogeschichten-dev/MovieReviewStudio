"""Integer frame and sample clocks shared by montage rendering and verification."""
from dataclasses import dataclass
from fractions import Fraction
import json

from .media import invoke
from .model import NARRATION_SAMPLE_RATE

RATE = NARRATION_SAMPLE_RATE
AAC_FRAME = 1024


def sample_at(frame, fps):
    return round(frame * RATE / fps)


@dataclass(frozen=True)
class RenderClock:
    fps: Fraction
    movie_frames: int
    brand_start: int = 0
    brand_frames: int = 0

    @property
    def frames(self):
        return self.movie_frames + self.brand_frames

    @property
    def samples(self):
        return sample_at(self.frames, self.fps)

    @property
    def brand_samples(self):
        return self.samples - sample_at(self.movie_frames, self.fps)

    @property
    def packet_clock(self):
        ticks = self.fps.denominator
        return f"setts=pts=N*{ticks}:dts=N*{ticks}:duration={ticks}:time_base=1/{self.fps.numerator}"

    def expected(self):
        return dict(output_fps=str(self.fps), audio_rate=RATE, expected_video_frames=self.frames,
                    expected_audio_samples=self.samples, expected_video_seconds=float(self.frames / self.fps),
                    expected_audio_seconds=self.samples / RATE)


def verify_output(path, clock, report):
    """Check decoded frame positions and PCM extent, including the AAC tail access unit."""
    report.update(clock.expected())
    streams = json.loads(invoke(["ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type,codec_name,time_base,start_pts,duration_ts,sample_rate",
        "-of", "json", str(path)]))["streams"]
    video = next((row for row in streams if row["codec_type"] == "video"), None)
    audio = next((row for row in streams if row["codec_type"] == "audio"), None)
    if not video or not audio:
        raise ValueError("The encoded MP4 does not contain both required streams.")
    video_base, audio_base = Fraction(video["time_base"]), Fraction(audio["time_base"])
    video_pts, audio_samples = [], 0
    first_audio, audio_end = None, None
    contiguous = True
    # Compact frame output avoids loading pixel or PCM buffers into the application.
    decoded = invoke(["ffprobe", "-v", "error", "-threads", "2", "-show_frames",
        "-show_entries", "frame=media_type,best_effort_timestamp,nb_samples", "-of",
        "compact=p=0:nk=0", str(path)])
    for line in decoded.splitlines():
        frame = dict(field.split("=", 1) for field in line.split("|") if "=" in field)
        if "media_type" not in frame:
            continue
        stamp = int(frame["best_effort_timestamp"])
        if frame["media_type"] == "video":
            video_pts.append(stamp)
        elif frame["media_type"] == "audio":
            tick = Fraction(stamp) * audio_base * RATE
            if first_audio is None:
                first_audio = tick
            elif tick != audio_end:
                contiguous = False
            count = int(frame["nb_samples"])
            audio_samples += count
            audio_end = tick + count
    video_end = Fraction(int(video["start_pts"]) + int(video["duration_ts"])) * video_base
    audio_tail = Fraction(int(audio["start_pts"]) + int(audio["duration_ts"])) * audio_base
    report.update(actual_video_frames=len(video_pts), actual_video_start_seconds=float(video_pts[0] * video_base) if video_pts else None,
                  actual_video_end_seconds=float(video_end), actual_audio_start_seconds=float(first_audio / RATE) if first_audio is not None else None,
                  actual_audio_end_seconds=float(audio_tail), actual_audio_samples=audio_samples,
                  actual_audio_decoded_seconds=audio_samples / RATE, actual_audio_decoded_end_seconds=float(audio_end / RATE) if audio_end is not None else None,
                  video_audio_delta_seconds=float(video_end - audio_tail))
    # MP4's edit list is measured to one audio sample. AAC-LC decoding may expose
    # the remainder of the last 1024-sample access unit past that presentation end.
    padding = AAC_FRAME - 1 if audio.get("codec_name") == "aac" else 0
    video_good = (len(video_pts) == clock.frames and
                  all(pts * video_base == index / clock.fps for index, pts in enumerate(video_pts)) and
                  video_end == clock.frames / clock.fps)
    audio_good = (audio.get("sample_rate") == str(RATE) and first_audio == 0 and contiguous and
                  abs(audio_tail * RATE - clock.samples) <= 1 and clock.samples <= audio_samples <= clock.samples + padding)
    report.update(video_clock_valid=video_good, audio_clock_valid=audio_good)
    if not video_good or not audio_good:
        raise ValueError(f"Encoded timing mismatch. Video {len(video_pts)}/{clock.frames} frames. "
                         f"Audio {audio_samples}/{clock.samples} decoded samples. "
                         f"A/V end difference {float(video_end - audio_tail):.6f} s.")
