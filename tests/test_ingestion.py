from pathlib import Path

import cv2
import pytest

from src import ingestion


CLEAN = Path(__file__).resolve().parents[1] / "data/test/clean.mp4"


def test_samples_real_clip_once_per_second():
    times = []
    for timestamp, frame in ingestion.sample_frames(CLEAN, rate=1):
        assert frame.shape == (1080, 1920, 3)
        times.append(timestamp)
    assert times == pytest.approx(range(26), abs=1e-6)


class FakeCapture:
    """Each frame is its index so tests can check exactly which ones were read."""

    def __init__(self):
        self.fps = 4.0
        self.timestamps_ms = [0, 250, 500, 750, 1000, 1250]
        self.frame_count = len(self.timestamps_ms)
        self.reads = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.timestamps_ms[self.reads - 1]
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 16,
            cv2.CAP_PROP_FRAME_HEIGHT: 16,
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
        }[prop]

    def read(self):
        if self.reads == len(self.timestamps_ms):
            return False, None
        self.reads += 1
        return True, self.reads - 1

    def release(self):
        self.released = True


@pytest.fixture
def capture(monkeypatch):
    video = FakeCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: video)
    return video


def test_iterator_streams_and_releases_on_early_close(capture):
    samples = ingestion.sample_frames(CLEAN, rate=1)
    assert capture.reads == 0
    assert next(samples) == (0.0, 0)
    assert capture.reads == 1
    samples.close()
    assert capture.released


def test_decoding_marks_samples_without_dropping_intervening_frames(capture):
    with ingestion.decode_video(CLEAN, rate=1) as (_, frames):
        assert capture.reads == 0
        assert next(frames) == (0.0, 0, True)
        assert capture.reads == 1
        assert list(frames) == [
            (0.25, 1, False), (0.5, 2, False), (0.75, 3, False),
            (1.0, 4, True), (1.25, 5, False),
        ]
    assert capture.released


def test_non_integer_stride_uses_sample_times_without_drift(capture):
    # The first frame on or after each third of a second at 4 FPS.
    assert list(ingestion.sample_frames(CLEAN, rate=3)) == [
        (0.0, 0), (0.5, 2), (0.75, 3), (1.0, 4)
    ]
    assert capture.released


def test_irregular_timestamps_skip_gaps_without_repeating_frames(capture):
    capture.timestamps_ms = [0, 50, 110, 1150, 1200, 1600]
    assert list(ingestion.sample_frames(CLEAN, rate=2)) == [
        (0.0, 0), (1.15, 3), (1.6, 5)
    ]


def test_missing_timestamps_advance_from_last_known_time(capture):
    capture.timestamps_ms = [8000, 8250, 9500, 9500, float("nan"), 10250]
    assert list(ingestion.sample_frames(CLEAN, rate=4)) == [
        (0.0, 0), (0.25, 1), (1.5, 2), (1.75, 3), (2.0, 4), (2.25, 5)
    ]


def test_short_clip_at_high_sample_rate_yields_each_frame_once(capture):
    capture.timestamps_ms = [0, 250]
    capture.frame_count = 2
    assert list(ingestion.sample_frames(CLEAN, rate=10)) == [(0.0, 0), (0.25, 1)]


def test_large_finite_rate_cannot_overflow_the_interval_counter(capture):
    capture.timestamps_ms = [0, 1000, 2000, 3000]
    capture.frame_count = 4
    samples = ingestion.sample_frames(CLEAN, rate=1e308)
    assert [frame for _, frame in samples] == [0, 1, 2, 3]


def test_zero_frame_metadata_is_rejected_before_sampling(capture):
    capture.frame_count = 0
    with pytest.raises(ValueError, match="metadata"):
        list(ingestion.sample_frames(CLEAN))
    assert capture.reads == 0
    assert capture.released


@pytest.mark.parametrize("available", [0, 3])
def test_early_decode_failure_is_reported_and_releases_video(capture, available):
    capture.timestamps_ms = capture.timestamps_ms[:available]
    with pytest.raises(ValueError, match="decoded"):
        list(ingestion.sample_frames(CLEAN, rate=1))
    assert capture.released


@pytest.mark.parametrize("fps", [0.0, float("nan"), float("inf")])
def test_invalid_fps_is_rejected(capture, fps):
    capture.fps = fps
    with pytest.raises(ValueError, match="metadata"):
        ingestion.get_metadata(CLEAN)
    assert capture.released
