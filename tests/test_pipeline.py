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


def test_cli_reports_bad_file_and_continues_sampling(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "bad.mp4").write_bytes(b"invalid MP4")
    (videos / "ground_truth.csv").write_text("filename,defect\n")
    shutil.copyfile(PROJECT_ROOT / "data/test/clean.mp4", videos / "good.MP4")
    output = tmp_path / "reports"

    result = run_cli(videos, output, "--sample-rate", "0.5", "--blur-threshold", "0")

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
    assert good["decode_status"] == "ok"
    assert good["frames_sampled"] == "13"  # 0, 2, ..., 24 seconds
    assert float(good["blur_threshold"]) == 0
    assert int(good["blurred_frame_count"]) == 0
    assert float(good["blurred_frame_ratio"]) == 0


def test_blur_uses_strict_threshold_for_each_sample(tmp_path, monkeypatch):
    path = tmp_path / "stripes.mp4"
    path.touch()
    frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    # Alternating columns give Laplacian variances of 0, 100 and 400.
    frames[1, :, 1::2] = 5
    frames[2, :, 1::2] = 10
    monkeypatch.setattr(
        pipeline, "read_video", lambda path, rate: nullcontext(({}, enumerate(frames)))
    )

    row = pipeline.inspect_video(path, rate=1, blur_threshold=100)
    assert row["frames_sampled"] == 3
    assert row["mean_laplacian_variance"] == pytest.approx(500 / 3)
    assert row["blurred_frame_count"] == 1
    assert row["blurred_frame_ratio"] == pytest.approx(1 / 3)

    higher = pipeline.inspect_video(path, rate=1, blur_threshold=101)
    assert higher["blurred_frame_count"] == 2
    assert higher["blurred_frame_ratio"] == pytest.approx(2 / 3)
    assert higher["mean_laplacian_variance"] == row["mean_laplacian_variance"]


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
