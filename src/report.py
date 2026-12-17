import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .embeddings import DuplicatePair


REPORT_FIELDS = (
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
    "duplicate_check", "duplicate_threshold", "exact_duplicate_count",
    "similar_video_count", "max_flagged_ratio", "status", "reasons", "sample_rate",
)
PAIR_FIELDS = ("video_a", "video_b", "match_type", "cosine_similarity")


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output: Path, rows: list[dict], pairs: list[DuplicatePair]) -> None:
    """Write the same video and pair records in CSV and JSON."""
    videos = [dict.fromkeys(REPORT_FIELDS) | row for row in rows]
    duplicate_pairs = [asdict(pair) for pair in pairs]
    output.mkdir(parents=True, exist_ok=True)
    targets = [output / name for name in ("report.csv", "duplicate_pairs.csv", "report.json")]
    for target in targets:
        if target.is_dir():
            raise IsADirectoryError(f"Report path is a directory: {target}")

    # Finish serialization before replacing any previous report.
    with TemporaryDirectory(dir=output) as directory:
        temp = Path(directory)
        csv_rows = ({**video, "reasons": "|".join(video["reasons"])} for video in videos)
        _write_csv(temp / "report.csv", REPORT_FIELDS, csv_rows)
        _write_csv(temp / "duplicate_pairs.csv", PAIR_FIELDS, duplicate_pairs)
        with (temp / "report.json").open("w", encoding="utf-8") as stream:
            json.dump(
                {"videos": videos, "duplicate_pairs": duplicate_pairs},
                stream, ensure_ascii=False, allow_nan=False, indent=2,
            )
            stream.write("\n")
        for target in targets:
            (temp / target.name).replace(target)
