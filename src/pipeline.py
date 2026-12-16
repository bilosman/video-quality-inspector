import argparse
import csv
import sys
from pathlib import Path

import cv2

from .ingestion import read_video, validate_sample_rate


REPORT_FIELDS = (
    "filename", "width", "height", "fps", "frame_count", "duration_seconds",
    "file_size_bytes", "frames_sampled", "decode_status", "error",
)


def inspect_video(path: Path, rate: float) -> dict:
    row = {"filename": path.name, "frames_sampled": 0, "decode_status": "ok", "error": ""}
    try:
        row["file_size_bytes"] = path.stat().st_size
        with read_video(path, rate) as (metadata, samples):
            row.update(metadata)
            for _ in samples:
                row["frames_sampled"] += 1
    except (OSError, ValueError, cv2.error) as error:
        row["decode_status"] = "error"
        row["error"] = str(error)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect MP4 metadata and decoding.")
    parser.add_argument("--input", type=Path, required=True, help="Directory of MP4 files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for report.csv")
    parser.add_argument(
        "--sample-rate", type=float, default=1.0, help="Frames to sample per second (default: 1)"
    )
    args = parser.parse_args()

    try:
        validate_sample_rate(args.sample_rate)
    except ValueError as error:
        parser.error(f"--sample-rate: {error}")

    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")

    videos = sorted(
        path for path in args.input.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    )
    if not videos:
        parser.error(f"No MP4 files found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    exit_code = 0
    with (args.output / "report.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for path in videos:
            row = inspect_video(path, args.sample_rate)
            writer.writerow(row)
            if row["decode_status"] == "error":
                print(f"{path.name}: {row['error']}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
