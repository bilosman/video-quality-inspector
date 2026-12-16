import cv2
import numpy as np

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
