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


def test_frame_difference_is_symmetric_and_avoids_uint8_wraparound():
    a = np.array([[0, 255], [0, 10]], dtype=np.uint8)
    b = np.array([[255, 0], [0, 12]], dtype=np.uint8)
    assert metrics.frame_difference(a, b) == 128
    assert metrics.frame_difference(b, a) == 128
    assert metrics.frame_difference(a, a) == 0


def test_frame_difference_uses_grayscale_for_bgr_frames():
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    blue = black.copy()
    blue[:, :, 0] = 255
    assert metrics.frame_difference(blue, black) == 29


def test_freeze_includes_exact_duration_and_extends_through_final_frame():
    detector = metrics.FreezeDetector()
    frame = np.zeros((4, 4), dtype=np.uint8)
    detector.update(0.0, frame)
    detector.update(1.999, frame)
    assert detector.freeze_count == 0
    assert detector.frozen_seconds == 0

    detector.update(2.0, frame)
    assert detector.freeze_count == 1
    assert detector.frozen_seconds == pytest.approx(2.0)
    detector.update(2.375, frame)
    assert detector.freeze_count == 1
    assert detector.frozen_seconds == pytest.approx(2.375)
    assert detector.first_freeze_start_seconds == 0.0


def test_difference_equal_to_limit_breaks_a_run_and_short_runs_do_not_add_up():
    detector = metrics.FreezeDetector()
    for timestamp, level in [(0, 0), (1.5, 0), (1.6, 1), (3, 1)]:
        detector.update(timestamp, np.full((4, 4), level, dtype=np.uint8))
    assert detector.freeze_count == 0
    assert detector.frozen_seconds == 0
    assert detector.first_freeze_start_seconds is None


def test_freeze_sums_distinct_runs_using_consecutive_pairs_and_playback_times():
    detector = metrics.FreezeDetector(
        metrics.FreezeThresholds(freeze_diff_threshold=2, freeze_min_seconds=1)
    )
    # Each step within a run differs by 1, even as the image drifts from its start.
    for timestamp, level in [(0, 50), (0.4, 0), (0.8, 1), (1.4, 2), (2, 80), (3.5, 81)]:
        detector.update(timestamp, np.full((4, 4), level, dtype=np.uint8))
    assert detector.first_freeze_start_seconds == pytest.approx(0.4)
    assert detector.freeze_count == 2
    assert detector.frozen_seconds == pytest.approx(2.5)
