DEFAULT_MAX_FLAGGED_RATIO = 0.2


def validate_max_flagged_ratio(limit: float) -> None:
    if not 0 <= limit <= 1:
        raise ValueError("--max-flagged-ratio must be between 0 and 1")


def evaluate_video(
    metrics: dict, max_flagged_ratio: float = DEFAULT_MAX_FLAGGED_RATIO
) -> tuple[str, list[str]]:
    """Evaluate an annotated video, keeping all reasons in severity order."""
    validate_max_flagged_ratio(max_flagged_ratio)
    failures = []
    reviews = []
    if metrics["decode_status"] != "ok":
        failures.append("decode_error")
    elif not metrics["frames_sampled"]:
        failures.append("no_samples")

    # A truncated video can still have measurements from the decoded portion.
    if metrics["frames_sampled"]:
        if metrics["blurred_frame_ratio"] > max_flagged_ratio:
            failures.append("excessive_blur")
        if metrics["underexposed_frame_ratio"] > max_flagged_ratio:
            failures.append("underexposure")
        if metrics["overexposed_frame_ratio"] > max_flagged_ratio:
            failures.append("overexposure")

    if metrics.get("freeze_count"):
        reviews.append("freeze")
    if metrics.get("exact_duplicate_count"):
        reviews.append("exact_duplicate")
    if metrics.get("similar_video_count"):
        reviews.append("duplicate_candidate")
    if metrics["duplicate_check"] == "excluded" and metrics["decode_status"] == "ok":
        reviews.append("duplicate_check_failed")

    if failures:
        return "FAIL", failures + reviews
    if reviews:
        return "REVIEW", reviews
    return "PASS", []
