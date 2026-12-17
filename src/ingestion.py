import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2


FrameSamples = Iterator[tuple[float, cv2.typing.MatLike]]
DecodedFrames = Iterator[tuple[float, cv2.typing.MatLike, bool]]


def validate_sample_rate(rate: float) -> None:
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("sample rate must be finite and positive")


@contextmanager
def decode_video(path: Path, rate: float = 1.0):
    """Stream (seconds, BGR frame, selected for sampling) for every decoded frame."""
    validate_sample_rate(rate)
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open video: {path}")

        width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not all(math.isfinite(x) and x > 0 for x in (width, height, fps, frame_count)):
            raise ValueError(f"Incomplete video metadata: {path}")

        metadata = {
            "filename": path.name,
            "width": int(width),
            "height": int(height),
            "fps": fps,
            "frame_count": int(frame_count),
            "duration_seconds": round(frame_count / fps, 6),
        }
        yield metadata, _frames(video, fps, int(frame_count), rate)
    finally:
        video.release()


@contextmanager
def read_video(path: Path, rate: float = 1.0):
    """Provide the metadata and sampled frames from a single capture."""
    with decode_video(path, rate) as (metadata, frames):
        yield metadata, ((seconds, frame) for seconds, frame, sampled in frames if sampled)


def get_metadata(path: Path) -> dict[str, str | int | float]:
    """Read stream metadata without decoding frames."""
    with read_video(path) as (metadata, _):
        return metadata


def sample_frames(path: Path, rate: float = 1.0) -> FrameSamples:
    """Yield (seconds from the first frame, BGR frame) pairs in playback order."""
    with read_video(path, rate) as (_, samples):
        yield from samples


def _frames(video: cv2.VideoCapture, fps: float, frame_count: int, rate: float) -> DecodedFrames:
    decoded = 0
    last_interval = -1
    previous_time = 0.0
    while True:
        ok, frame = video.read()
        if not ok or frame is None:
            break

        pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if decoded == 0:
            first_pts = pts
            seconds = 0.0
        else:
            seconds = pts - first_pts
            if not math.isfinite(seconds) or seconds <= previous_time:
                seconds = previous_time + 1 / fps
        previous_time = seconds
        decoded += 1

        # Allow for roundoff at boundaries. If the product overflows, sample every frame.
        position = seconds * rate + 1e-9
        interval = math.floor(position) if math.isfinite(position) else last_interval + 1
        sampled = interval > last_interval
        if sampled:
            last_interval = interval
        yield seconds, frame, sampled

    if decoded < frame_count:
        raise ValueError(f"Only decoded {decoded} of {frame_count} reported frames")
