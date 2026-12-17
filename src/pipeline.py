import argparse
import csv
import math
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

from .embeddings import (
    DEFAULT_DUPLICATE_THRESHOLD,
    VideoEmbedding,
    find_duplicates,
    load_encoder,
    sha256,
)
from .evaluator import DEFAULT_MAX_FLAGGED_RATIO, evaluate_video, validate_max_flagged_ratio
from .ingestion import decode_video, validate_sample_rate
from .metrics import (
    DEFAULT_EXPOSURE,
    DEFAULT_FREEZE,
    ExposureThresholds,
    FreezeDetector,
    FreezeThresholds,
    detect_blur,
    measure_exposure,
    to_grayscale,
)


DEFAULT_BLUR_THRESHOLD = 100.0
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
    "similar_video_count", "max_flagged_ratio", "status", "reasons",
)
PAIR_FIELDS = ("video_a", "video_b", "match_type", "cosine_similarity")


def inspect_video(
    path: Path,
    rate: float,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    exposure_thresholds: ExposureThresholds = DEFAULT_EXPOSURE,
    freeze_thresholds: FreezeThresholds = DEFAULT_FREEZE,
    embedding: VideoEmbedding | None = None,
) -> dict:
    row = {
        "filename": path.name,
        "frames_sampled": 0,
        "decode_status": "ok",
        "error": "",
        "blur_threshold": blur_threshold,
        "blurred_frame_count": 0,
        **asdict(exposure_thresholds),
        "underexposed_frame_count": 0,
        "overexposed_frame_count": 0,
        "frames_decoded": 0,
        **asdict(freeze_thresholds),
    }
    freezes = FreezeDetector(freeze_thresholds)
    variance_sum = 0.0
    brightness_sum = 0.0
    dark_ratio_sum = 0.0
    bright_ratio_sum = 0.0
    try:
        row["file_size_bytes"] = path.stat().st_size
        with decode_video(path, rate) as (metadata, frames):
            row.update(metadata)
            for seconds, frame, sampled in frames:
                row["frames_decoded"] += 1
                gray = to_grayscale(frame)
                freezes.update(seconds, gray)
                if not sampled:
                    continue

                if embedding is not None:
                    try:
                        embedding.add(frame)
                    except (OSError, RuntimeError, ValueError, cv2.error) as error:
                        row["error"] = f"Duplicate check failed: {error}"
                        embedding = None
                score = detect_blur(gray)
                exposure = measure_exposure(gray, exposure_thresholds)
                variance_sum += score
                brightness_sum += exposure.mean_brightness
                dark_ratio_sum += exposure.dark_pixel_ratio
                bright_ratio_sum += exposure.bright_pixel_ratio
                row["frames_sampled"] += 1
                if score < blur_threshold:
                    row["blurred_frame_count"] += 1
                if exposure.underexposed:
                    row["underexposed_frame_count"] += 1
                if exposure.overexposed:
                    row["overexposed_frame_count"] += 1
    except (OSError, ValueError, cv2.error) as error:
        row["decode_status"] = "error"
        row["error"] = str(error)

    if row["frames_decoded"]:
        row["freeze_count"] = freezes.freeze_count
        row["frozen_seconds"] = round(freezes.frozen_seconds, 6)
        if freezes.first_freeze_start_seconds is not None:
            row["first_freeze_start_seconds"] = round(freezes.first_freeze_start_seconds, 6)

    count = row["frames_sampled"]
    if count:
        row["mean_laplacian_variance"] = variance_sum / count
        row["blurred_frame_ratio"] = row["blurred_frame_count"] / count
        row["mean_brightness"] = brightness_sum / count
        row["mean_dark_pixel_ratio"] = dark_ratio_sum / count
        row["mean_bright_pixel_ratio"] = bright_ratio_sum / count
        row["underexposed_frame_ratio"] = row["underexposed_frame_count"] / count
        row["overexposed_frame_ratio"] = row["overexposed_frame_count"] / count
    return row


def annotate_duplicates(rows, vectors, hashes, threshold):
    """Attach symmetric counts to the two videos in each matching pair."""
    pairs = find_duplicates(vectors, threshold, hashes=hashes)
    valid = {}
    for row in rows:
        row["duplicate_threshold"] = threshold
        name = row["filename"]
        if row["error"]:
            row["duplicate_check"] = "excluded"
            continue
        valid[name] = row
        row["exact_duplicate_count"] = 0
        if len(hashes) < 2:
            row["duplicate_check"] = "no_peer"
        elif name in vectors:
            row["duplicate_check"] = "exact_and_visual"
            row["similar_video_count"] = 0
        else:
            row["duplicate_check"] = "exact_only"

    for pair in pairs:
        field = "exact_duplicate_count" if pair.match_type == "exact_copy" else "similar_video_count"
        valid[pair.video_a][field] += 1
        valid[pair.video_b][field] += 1
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect MP4 metadata, decoding, blur, exposure, freezes and duplicates."
    )
    parser.add_argument("--input", type=Path, required=True, help="Directory of MP4 files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for report.csv")
    parser.add_argument(
        "--sample-rate", type=float, default=1.0, help="Frames to sample per second (default: 1)"
    )
    parser.add_argument(
        "--blur-threshold", type=float, default=DEFAULT_BLUR_THRESHOLD,
        help="Flag samples with Laplacian variance below this value (default: %(default)s)",
    )
    parser.add_argument(
        "--underexposure-threshold", type=float, default=DEFAULT_EXPOSURE.underexposure_threshold,
        help="Flag frames with mean brightness below this value (default: %(default)s)",
    )
    parser.add_argument(
        "--overexposure-threshold", type=float, default=DEFAULT_EXPOSURE.overexposure_threshold,
        help="Flag frames with mean brightness above this value (default: %(default)s)",
    )
    parser.add_argument(
        "--dark-pixel-cutoff", type=int, default=DEFAULT_EXPOSURE.dark_pixel_cutoff,
        help="Measure the fraction of pixels below this intensity (default: %(default)s)",
    )
    parser.add_argument(
        "--bright-pixel-cutoff", type=int, default=DEFAULT_EXPOSURE.bright_pixel_cutoff,
        help="Measure the fraction of pixels above this intensity (default: %(default)s)",
    )
    parser.add_argument(
        "--freeze-diff-threshold", type=float, default=DEFAULT_FREEZE.freeze_diff_threshold,
        help="Mean absolute grayscale difference must be below this value (default: %(default)s)",
    )
    parser.add_argument(
        "--freeze-min-seconds", type=float, default=DEFAULT_FREEZE.freeze_min_seconds,
        help="Minimum duration of a suspected freeze in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--duplicate-threshold", type=float, default=DEFAULT_DUPLICATE_THRESHOLD,
        help="Report visual matches with cosine similarity above this value (default: %(default)s)",
    )
    parser.add_argument(
        "--download-weights", action="store_true",
        help="Allow downloading missing pretrained ResNet-18 weights into the Torch cache",
    )
    parser.add_argument(
        "--max-flagged-ratio", type=float, default=DEFAULT_MAX_FLAGGED_RATIO,
        help="Fail if any blur or exposure fraction exceeds this limit (default: %(default)s)",
    )
    args = parser.parse_args()

    if not math.isfinite(args.blur_threshold) or args.blur_threshold < 0:
        parser.error("--blur-threshold must be finite and non-negative")
    if not 0 <= args.duplicate_threshold <= 1:
        parser.error("--duplicate-threshold must be between 0 and 1")

    try:
        validate_sample_rate(args.sample_rate)
    except ValueError as error:
        parser.error(f"--sample-rate: {error}")

    try:
        validate_max_flagged_ratio(args.max_flagged_ratio)
        exposure_thresholds = ExposureThresholds(
            underexposure_threshold=args.underexposure_threshold,
            overexposure_threshold=args.overexposure_threshold,
            dark_pixel_cutoff=args.dark_pixel_cutoff,
            bright_pixel_cutoff=args.bright_pixel_cutoff,
        )
        freeze_thresholds = FreezeThresholds(
            freeze_diff_threshold=args.freeze_diff_threshold,
            freeze_min_seconds=args.freeze_min_seconds,
        )
    except ValueError as error:
        parser.error(str(error))

    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")

    videos = sorted(
        path for path in args.input.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    )
    if not videos:
        parser.error(f"No MP4 files found in {args.input}")

    try:
        encoder = load_encoder(args.download_weights) if len(videos) > 1 else None
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not load ResNet-18: {error}\n")

    rows, vectors, hashes = [], {}, {}
    exit_code = 0
    for path in videos:
        embedding = VideoEmbedding(encoder) if encoder is not None else None
        row = inspect_video(
            path, args.sample_rate, args.blur_threshold, exposure_thresholds, freeze_thresholds,
            embedding=embedding,
        )
        rows.append(row)
        if not row["error"] and len(videos) > 1:
            try:
                digest = sha256(path)
                if embedding is not None:
                    vector = embedding.finish()
                    if vector is None:
                        raise ValueError("No usable samples")
                    vectors[path.name] = vector
                hashes[path.name] = digest
            except (OSError, RuntimeError, ValueError, cv2.error) as error:
                row["error"] = f"Duplicate check failed: {error}"
        if row["error"]:
            print(f"{path.name}: {row['error']}", file=sys.stderr)
            exit_code = 1

    pairs = annotate_duplicates(rows, vectors, hashes, args.duplicate_threshold)
    if len(hashes) > 1 and encoder is None:
        print("Duplicate check: exact_only. Use --download-weights to enable ResNet-18.", file=sys.stderr)

    for row in rows:
        row["max_flagged_ratio"] = args.max_flagged_ratio
        row["status"], reasons = evaluate_video(row, args.max_flagged_ratio)
        row["reasons"] = "|".join(reasons)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "report.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "duplicate_pairs.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(pair) for pair in pairs)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
