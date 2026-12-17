import csv
import os
import platform
from itertools import combinations
from pathlib import Path

from .embeddings import DuplicatePair


DETECTOR_REASONS = {
    "blur": "excessive_blur",
    "underexposure": "underexposure",
    "overexposure": "overexposure",
    "freeze": "freeze",
}


def read_labels(path: Path, filenames: set[str]) -> dict[str, str]:
    """Validate the single-source fixture labels against the complete input directory."""
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["filename", "defect"]:
            raise ValueError("Expected a filename,defect header")
        for row in reader:
            if len(row) != 2 or not row[0]:
                raise ValueError(f"Invalid label row at line {reader.line_num}")
            name, defect = row
            if name in labels:
                raise ValueError(f"Repeated label for {name}")
            if defect not in DETECTOR_REASONS and defect not in {"none", "duplicate"}:
                raise ValueError(f"Unknown defect for {name}: {defect}")
            labels[name] = defect

    if labels.keys() != filenames:
        raise ValueError(
            f"Label mismatch: missing {sorted(filenames - labels.keys())}, "
            f"unexpected {sorted(labels.keys() - filenames)}"
        )
    if "duplicate" in labels.values() and list(labels.values()).count("none") != 1:
        raise ValueError("Duplicate labels require exactly one source labeled 'none'")
    return labels


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(expected: set, predicted: set, total: int) -> dict:
    """Score positive filenames or unordered pairs against the same population."""
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    tn = total - tp - fp - fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_positives": sorted(predicted - expected),
        "false_negatives": sorted(expected - predicted),
    }


def _score_duplicates(rows, pairs, labels):
    # The generator copies a single clean source. Its copies also match each other.
    copies = [name for name, defect in labels.items() if defect == "duplicate"]
    if copies:
        copies.extend(name for name, defect in labels.items() if defect == "none")
    expected = set(combinations(sorted(copies), 2))
    exact = {
        tuple(sorted((pair.video_a, pair.video_b))) for pair in pairs
        if pair.match_type == "exact_copy"
    }
    total = len(rows) * (len(rows) - 1) // 2
    mode = rows[0]["duplicate_check"]
    return {
        "duplicate_check": mode,
        "pairs_evaluated": total,
        "expected_exact_pairs": sorted(expected),
        "exact_copy": score(expected, exact, total),
        "visual_candidate_count": (
            sum(pair.match_type == "candidate" for pair in pairs)
            if mode == "exact_and_visual" else None
        ),
        "visual_candidate_note": "The labels contain no near-duplicate ground truth.",
    }


def benchmark(
    rows: list[dict], pairs: list[DuplicatePair], labels: dict[str, str], elapsed_seconds: float
) -> dict:
    """Measure the inspection pass and score each detector independently."""
    decoded = sum(row["frames_decoded"] for row in rows)
    sampled = sum(row["frames_sampled"] for row in rows)
    performance = {
        "system": platform.system(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "timing_scope": "Model setup through quality evaluation, excluding report writes",
        "elapsed_seconds": elapsed_seconds,
        "frames_decoded": decoded,
        "frames_sampled": sampled,
        "decoded_fps": _ratio(decoded, elapsed_seconds),
        "sampled_fps": _ratio(sampled, elapsed_seconds),
    }
    result = {"scope": "single_source", "videos": len(rows), "performance": performance}
    errors = [
        row["filename"] for row in rows
        if row["error"] or row["decode_status"] != "ok" or not row["frames_sampled"]
    ]
    if errors:
        return {**result, "status": "incomplete", "unscored_videos": errors}

    detectors = {}
    for defect, reason in DETECTOR_REASONS.items():
        expected = {name for name, label in labels.items() if label == defect}
        predicted = {row["filename"] for row in rows if reason in row["reasons"]}
        detectors[defect] = score(expected, predicted, len(rows))
    return {
        **result, "status": "complete",
        "detectors": detectors,
        "duplicates": _score_duplicates(rows, pairs, labels),
    }
