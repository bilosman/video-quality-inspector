import argparse
import csv
from pathlib import Path

from .ingestion import get_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Report MP4 metadata as CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Directory of MP4 files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for report.csv")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")

    videos = sorted(
        path for path in args.input.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    )
    if not videos:
        parser.error(f"No MP4 files found in {args.input}")

    try:
        rows = [get_metadata(path) for path in videos]
    except ValueError as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "report.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
