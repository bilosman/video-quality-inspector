import cv2
import numpy as np
import pytest

from src import metrics


def test_uniform_grayscale_has_no_edges():
    frame = np.full((32, 32), 128, dtype=np.uint8)
    assert metrics.detect_blur(frame) == 0


def test_bgr_stripes_have_known_laplacian_variance():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    frame[:, 1::2, 0] = 255
    # Pure blue becomes gray 29. Two opposite neighbors give responses of ±58.
    assert metrics.detect_blur(frame) == 58**2


def test_gaussian_blur_reduces_checkerboard_score():
    y, x = np.indices((128, 128))
    sharp = (((x // 8 + y // 8) % 2) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (17, 17), sigmaX=3)

    assert metrics.detect_blur(blurred) < 100 < metrics.detect_blur(sharp)


@pytest.mark.parametrize(
    "brightness, underexposed, overexposed",
    [
        (0, True, False),
        (39, True, False),
        (40, False, False),
        (220, False, False),
        (221, False, True),
        (255, False, True),
    ],
)
def test_exposure_uses_strict_frame_mean_thresholds(brightness, underexposed, overexposed):
    frame = np.full((4, 4), brightness, dtype=np.uint8)
    exposure = metrics.measure_exposure(frame)
    assert exposure.mean_brightness == brightness
    assert exposure.underexposed == underexposed
    assert exposure.overexposed == overexposed


def test_extreme_pixels_are_counted_separately_from_frame_exposure():
    gray = np.array([[0, 9, 10], [245, 246, 255]], dtype=np.uint8)
    exposure = metrics.measure_exposure(gray)
    assert exposure.mean_brightness == 127.5
    assert exposure.dark_pixel_ratio == pytest.approx(2 / 6)
    assert exposure.bright_pixel_ratio == pytest.approx(2 / 6)
    assert not exposure.underexposed
    assert not exposure.overexposed


def test_exposure_uses_bgr_grayscale_and_custom_cutoffs():
    # Pure blue and pure red have grayscale intensities 29 and 76.
    frame = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    thresholds = metrics.ExposureThresholds(
        underexposure_threshold=53, overexposure_threshold=200,
        dark_pixel_cutoff=30, bright_pixel_cutoff=75,
    )
    exposure = metrics.measure_exposure(frame, thresholds)
    assert exposure.mean_brightness == 52.5
    assert exposure.underexposed
    assert not exposure.overexposed
    assert exposure.dark_pixel_ratio == exposure.bright_pixel_ratio == 0.5
