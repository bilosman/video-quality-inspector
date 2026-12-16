from pathlib import Path

import cv2


def get_metadata(path: Path) -> dict[str, str | int | float]:
    """Read stream metadata without decoding the entire video."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open video: {path}")

        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(width, height, fps, frame_count) <= 0:
            raise ValueError(f"Incomplete video metadata: {path}")

        return {
            "filename": path.name,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": round(frame_count / fps, 6),
        }
    finally:
        video.release()
