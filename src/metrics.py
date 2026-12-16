import cv2
import numpy as np


def detect_blur(frame: np.ndarray) -> float:
    """Return Laplacian variance at native resolution. Lower scores suggest blur."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Keep both positive and negative edge responses before computing variance.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(laplacian))
