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
