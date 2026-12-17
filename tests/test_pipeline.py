import csv
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from src import pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(input_dir, output_dir, *options):
    return subprocess.run(
        [
            sys.executable, "-m", "src.pipeline",
            "--input", str(input_dir),
            "--output", str(output_dir),
            *options,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def test_cli_reports_video_metadata(tmp_path):
    input_dir = tmp_path / "videos"
    input_dir.mkdir()
    shutil.copyfile(PROJECT_ROOT / "data/test/clean.mp4", input_dir / "clean.mp4")
    output_dir = tmp_path / "reports"

    result = run_cli(input_dir, output_dir)
    assert result.returncode == 0, result.stderr
    with (output_dir / "report.csv").open(newline="", encoding="utf-8") as report:
        reader = csv.DictReader(report)
        assert reader.fieldnames == [
            "filename", "width", "height", "fps", "frame_count", "duration_seconds",
            "file_size_bytes", "frames_sampled", "decode_status", "error",
            "blur_threshold", "mean_laplacian_variance", "blurred_frame_count",
            "blurred_frame_ratio",
            "underexposure_threshold", "overexposure_threshold",
            "dark_pixel_cutoff", "bright_pixel_cutoff", "mean_brightness",
            "mean_dark_pixel_ratio", "mean_bright_pixel_ratio",
            "underexposed_frame_count", "underexposed_frame_ratio",
            "overexposed_frame_count", "overexposed_frame_ratio",
            "frames_decoded", "freeze_diff_threshold", "freeze_min_seconds",
            "freeze_count", "frozen_seconds", "first_freeze_start_seconds",
        ]
        rows = list(reader)

    assert len(rows) == 1
    row = rows[0]
    # Independently measured with ffprobe for the clean fixture.
    assert row["filename"] == "clean.mp4"
    assert int(row["width"]) == 1920
    assert int(row["height"]) == 1080
    assert float(row["fps"]) == pytest.approx(60.0)
    assert int(row["frame_count"]) == 1537
    assert float(row["duration_seconds"]) == pytest.approx(25.616667, abs=1e-6)
    assert int(row["file_size_bytes"]) == (input_dir / "clean.mp4").stat().st_size
    assert int(row["frames_sampled"]) == 26
    assert row["decode_status"] == "ok"
    assert row["error"] == ""
    assert float(row["blur_threshold"]) == 100
    assert float(row["mean_laplacian_variance"]) > 0
    count = int(row["blurred_frame_count"])
    assert 0 <= count <= 26
    assert float(row["blurred_frame_ratio"]) == pytest.approx(count / 26)
    assert float(row["underexposure_threshold"]) == 40
    assert float(row["overexposure_threshold"]) == 220
    assert int(row["dark_pixel_cutoff"]) == 10
    assert int(row["bright_pixel_cutoff"]) == 245
    assert 40 < float(row["mean_brightness"]) < 220
    assert 0 <= float(row["mean_dark_pixel_ratio"]) <= 1
    assert 0 <= float(row["mean_bright_pixel_ratio"]) <= 1
    assert int(row["underexposed_frame_count"]) == int(row["overexposed_frame_count"]) == 0
    assert float(row["underexposed_frame_ratio"]) == float(row["overexposed_frame_ratio"]) == 0
    assert int(row["frames_decoded"]) == 1537
    assert float(row["freeze_diff_threshold"]) == 1
    assert float(row["freeze_min_seconds"]) == 2
    assert int(row["freeze_count"]) == 0
    assert float(row["frozen_seconds"]) == 0
    assert row["first_freeze_start_seconds"] == ""


def test_cli_detects_frozen_tail_even_with_sparse_visual_samples(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(PROJECT_ROOT / "data/test/frozen.mp4", videos / "frozen.mp4")
    output = tmp_path / "reports"

    result = run_cli(videos, output, "--sample-rate", "0.1")
    assert result.returncode == 0, result.stderr
    with (output / "report.csv").open(newline="", encoding="utf-8") as report:
        (row,) = csv.DictReader(report)
    assert int(row["frames_sampled"]) == 3  # 0, 10, 20 seconds, all before the freeze
    assert int(row["frames_decoded"]) == 1717
    assert int(row["freeze_count"]) == 1
    # The near-identical run can begin just before the 180 padded frames.
    assert float(row["first_freeze_start_seconds"]) == pytest.approx(25.6, abs=2 / 60)
    assert float(row["frozen_seconds"]) == pytest.approx(3.0, abs=2 / 60)


def test_unsampled_motion_breaks_a_freeze_and_truncated_tail_keeps_evidence(tmp_path, monkeypatch):
    path = tmp_path / "partial.mp4"
    path.touch()

    def frames():
        for i, level in enumerate([0, 100, 0, 100, 0, 0, 0, 0, 0]):
            yield i / 2, np.full((4, 4), level, dtype=np.uint8), i % 2 == 0
        raise ValueError("Early end of video")

    monkeypatch.setattr(
        pipeline, "decode_video", lambda path, rate: nullcontext(({}, frames()))
    )
    row = pipeline.inspect_video(path, rate=1)
    assert row["decode_status"] == "error"
    assert row["frames_decoded"] == 9
    assert row["frames_sampled"] == 5
    assert row["freeze_count"] == 1
    assert row["first_freeze_start_seconds"] == 2
    assert row["frozen_seconds"] == 2


def test_cli_reports_bad_file_and_continues_sampling(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "bad.mp4").write_bytes(b"invalid MP4")
    (videos / "ground_truth.csv").write_text("filename,defect\n")
    shutil.copyfile(PROJECT_ROOT / "data/test/clean.mp4", videos / "good.MP4")
    output = tmp_path / "reports"

    result = run_cli(
        videos, output, "--sample-rate", "0.5", "--blur-threshold", "0",
        "--underexposure-threshold", "0", "--overexposure-threshold", "1",
        "--dark-pixel-cutoff", "0", "--bright-pixel-cutoff", "255",
        "--freeze-diff-threshold", "0.5", "--freeze-min-seconds", "3",
    )

    assert result.returncode == 1, result.stderr
    assert "bad.mp4" in result.stderr
    with (output / "report.csv").open(newline="", encoding="utf-8") as report:
        rows = list(csv.DictReader(report))
    assert [row["filename"] for row in rows] == ["bad.mp4", "good.MP4"]
    bad, good = rows
    assert bad["decode_status"] == "error"
    assert bad["error"]
    assert bad["frame_count"] == ""
    assert bad["frames_sampled"] == "0"
    assert bad["mean_laplacian_variance"] == ""
    assert bad["blurred_frame_ratio"] == ""
    assert bad["mean_brightness"] == ""
    assert bad["mean_dark_pixel_ratio"] == bad["mean_bright_pixel_ratio"] == ""
    assert bad["underexposed_frame_ratio"] == bad["overexposed_frame_ratio"] == ""
    assert bad["frames_decoded"] == "0"
    assert bad["freeze_count"] == bad["frozen_seconds"] == ""
    assert bad["first_freeze_start_seconds"] == ""
    assert good["decode_status"] == "ok"
    assert good["frames_sampled"] == "13"  # 0, 2, ..., 24 seconds
    assert float(good["blur_threshold"]) == 0
    assert int(good["blurred_frame_count"]) == 0
    assert float(good["blurred_frame_ratio"]) == 0
    assert float(good["underexposure_threshold"]) == 0
    assert float(good["overexposure_threshold"]) == 1
    assert int(good["dark_pixel_cutoff"]) == 0
    assert int(good["bright_pixel_cutoff"]) == 255
    assert float(good["mean_dark_pixel_ratio"]) == float(good["mean_bright_pixel_ratio"]) == 0
    assert int(good["overexposed_frame_count"]) == 13
    assert float(good["overexposed_frame_ratio"]) == 1
    assert int(good["underexposed_frame_count"]) == 0
    assert float(good["freeze_diff_threshold"]) == 0.5
    assert float(good["freeze_min_seconds"]) == 3
    assert int(good["frames_decoded"]) == 1537


def test_blur_uses_strict_threshold_for_each_sample(tmp_path, monkeypatch):
    path = tmp_path / "stripes.mp4"
    path.touch()
    frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    # Alternating columns give Laplacian variances of 0, 100 and 400.
    frames[1, :, 1::2] = 5
    frames[2, :, 1::2] = 10

    def decode_video(path, rate):
        return nullcontext(({}, ((i, frame, True) for i, frame in enumerate(frames))))

    monkeypatch.setattr(pipeline, "decode_video", decode_video)

    row = pipeline.inspect_video(path, rate=1, blur_threshold=100)
    assert row["frames_sampled"] == 3
    assert row["mean_laplacian_variance"] == pytest.approx(500 / 3)
    assert row["blurred_frame_count"] == 1
    assert row["blurred_frame_ratio"] == pytest.approx(1 / 3)

    higher = pipeline.inspect_video(path, rate=1, blur_threshold=101)
    assert higher["blurred_frame_count"] == 2
    assert higher["blurred_frame_ratio"] == pytest.approx(2 / 3)
    assert higher["mean_laplacian_variance"] == row["mean_laplacian_variance"]


@pytest.mark.parametrize("truncated", [False, True])
def test_exposure_aggregates_only_sampled_frames(tmp_path, monkeypatch, truncated):
    path = tmp_path / "exposure.mp4"
    path.touch()
    # Different counts on each side make swapped dark and bright fields visible.
    levels = [0, 0, 39, 40, 220, 221, 255]

    def samples():
        for time, level in enumerate(levels):
            yield time, np.full((4, 4, 3), level, dtype=np.uint8), True
        if truncated:
            raise ValueError("Early end of video")

    monkeypatch.setattr(
        pipeline, "decode_video", lambda path, rate: nullcontext(({"frame_count": 360}, samples()))
    )
    row = pipeline.inspect_video(path, rate=1)
    assert row["decode_status"] == ("error" if truncated else "ok")
    assert row["frames_sampled"] == 7
    assert row["mean_brightness"] == pytest.approx(sum(levels) / 7)
    assert row["mean_dark_pixel_ratio"] == pytest.approx(2 / 7)
    assert row["mean_bright_pixel_ratio"] == pytest.approx(1 / 7)
    assert row["underexposed_frame_count"] == 3
    assert row["overexposed_frame_count"] == 2
    assert row["underexposed_frame_ratio"] == pytest.approx(3 / 7)
    assert row["overexposed_frame_ratio"] == pytest.approx(2 / 7)


def test_cli_rejects_empty_directory(tmp_path):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output)
    assert result.returncode == 2
    assert "No MP4 files" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("rate", ["0", "-1", "nan", "inf"])
def test_cli_rejects_invalid_sample_rate(tmp_path, rate):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, "--sample-rate", rate)
    assert result.returncode == 2
    assert "--sample-rate" in result.stderr
    assert "positive" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("threshold", ["-1", "nan", "inf"])
def test_cli_rejects_invalid_blur_threshold(tmp_path, threshold):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, "--blur-threshold", threshold)
    assert result.returncode == 2
    assert "--blur-threshold" in result.stderr
    assert "non-negative" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    "option, value",
    [
        ("--underexposure-threshold", "-1"),
        ("--underexposure-threshold", "nan"),
        ("--overexposure-threshold", "inf"),
        ("--overexposure-threshold", "40"),
        ("--dark-pixel-cutoff", "246"),
        ("--bright-pixel-cutoff", "256"),
    ],
)
def test_cli_rejects_invalid_exposure_settings(tmp_path, option, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, option, value)
    assert result.returncode == 2
    assert "255" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    "option, value",
    [
        ("--freeze-diff-threshold", "-1"),
        ("--freeze-diff-threshold", "256"),
        ("--freeze-diff-threshold", "nan"),
        ("--freeze-min-seconds", "0"),
        ("--freeze-min-seconds", "inf"),
    ],
)
def test_cli_rejects_invalid_freeze_settings(tmp_path, option, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, option, value)
    assert result.returncode == 2
    assert option in result.stderr
    assert "unrecognized arguments" not in result.stderr
    assert not output.exists()
