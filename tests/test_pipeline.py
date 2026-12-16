import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cli_reports_video_metadata(tmp_path):
    input_dir = tmp_path / "videos"
    input_dir.mkdir()
    shutil.copyfile(PROJECT_ROOT / "data/test/clean.mp4", input_dir / "clean.mp4")
    output_dir = tmp_path / "reports"

    result = subprocess.run(
        [
            sys.executable, "-m", "src.pipeline",
            "--input", str(input_dir),
            "--output", str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    with (output_dir / "report.csv").open(newline="", encoding="utf-8") as report:
        reader = csv.DictReader(report)
        assert reader.fieldnames == [
            "filename", "width", "height", "fps", "frame_count", "duration_seconds"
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
