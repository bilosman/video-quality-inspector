import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ExposureThresholds:
    underexposure_threshold: float = 40.0
    overexposure_threshold: float = 220.0
    dark_pixel_cutoff: int = 10
    bright_pixel_cutoff: int = 245

    def __post_init__(self):
        if not 0 <= self.underexposure_threshold < self.overexposure_threshold <= 255:
            raise ValueError("Expected 0 <= --underexposure-threshold < --overexposure-threshold <= 255")
        if not 0 <= self.dark_pixel_cutoff < self.bright_pixel_cutoff <= 255:
            raise ValueError("Expected 0 <= --dark-pixel-cutoff < --bright-pixel-cutoff <= 255")


DEFAULT_EXPOSURE = ExposureThresholds()


@dataclass(frozen=True)
class Exposure:
    mean_brightness: float
    dark_pixel_ratio: float
    bright_pixel_ratio: float
    underexposed: bool
    overexposed: bool


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def detect_blur(frame: np.ndarray) -> float:
    """Return Laplacian variance at native resolution. Lower scores suggest blur."""
    gray = to_grayscale(frame)
    # Keep both positive and negative edge responses before computing variance.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(laplacian))


def measure_exposure(
    frame: np.ndarray, thresholds: ExposureThresholds = DEFAULT_EXPOSURE
) -> Exposure:
    """Measure brightness and extreme pixel fractions, using the mean for flags."""
    gray = to_grayscale(frame)
    brightness = float(np.mean(gray))
    return Exposure(
        mean_brightness=brightness,
        dark_pixel_ratio=float(np.mean(gray < thresholds.dark_pixel_cutoff)),
        bright_pixel_ratio=float(np.mean(gray > thresholds.bright_pixel_cutoff)),
        underexposed=brightness < thresholds.underexposure_threshold,
        overexposed=brightness > thresholds.overexposure_threshold,
    )


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute grayscale difference without unsigned subtraction wraparound."""
    return float(np.mean(cv2.absdiff(to_grayscale(a), to_grayscale(b))))


@dataclass(frozen=True)
class FreezeThresholds:
    freeze_diff_threshold: float = 1.0
    freeze_min_seconds: float = 2.0

    def __post_init__(self):
        if not 0 <= self.freeze_diff_threshold <= 255:
            raise ValueError("--freeze-diff-threshold must be between 0 and 255")
        if not math.isfinite(self.freeze_min_seconds) or self.freeze_min_seconds <= 0:
            raise ValueError("--freeze-min-seconds must be finite and positive")


DEFAULT_FREEZE = FreezeThresholds()


class FreezeDetector:
    """Track sustained similarity in playback order, keeping one previous frame."""

    def __init__(self, thresholds: FreezeThresholds = DEFAULT_FREEZE):
        self.thresholds = thresholds
        self.freeze_count = 0
        self.frozen_seconds = 0.0
        self.first_freeze_start_seconds: float | None = None
        self._previous: np.ndarray | None = None
        self._run_start = 0.0
        self._counted_duration = 0.0

    def update(self, seconds: float, frame: np.ndarray) -> None:
        gray = to_grayscale(frame)
        previous = self._previous
        self._previous = gray
        if previous is None or (
            frame_difference(previous, gray) >= self.thresholds.freeze_diff_threshold
        ):
            self._run_start = seconds
            self._counted_duration = 0.0
            return

        duration = seconds - self._run_start
        # Subtracting playback timestamps can round an exact boundary down.
        if duration + 1e-9 < self.thresholds.freeze_min_seconds:
            return

        # Count the full run when it qualifies, then only its extension, including at EOF.
        if self._counted_duration == 0:
            self.freeze_count += 1
            if self.first_freeze_start_seconds is None:
                self.first_freeze_start_seconds = self._run_start
        self.frozen_seconds += duration - self._counted_duration
        self._counted_duration = duration
