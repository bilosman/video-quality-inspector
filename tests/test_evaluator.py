import pytest

from src.evaluator import evaluate_video


def metrics(**changes):
    return {
        "decode_status": "ok",
        "frames_sampled": 10,
        "blurred_frame_ratio": 0.0,
        "underexposed_frame_ratio": 0.0,
        "overexposed_frame_ratio": 0.0,
        "freeze_count": 0,
        "duplicate_check": "exact_and_visual",
        "exact_duplicate_count": 0,
        "similar_video_count": 0,
        **changes,
    }


@pytest.mark.parametrize(
    "field, reason",
    [
        ("blurred_frame_ratio", "excessive_blur"),
        ("underexposed_frame_ratio", "underexposure"),
        ("overexposed_frame_ratio", "overexposure"),
    ],
)
def test_each_visual_limit_is_strict_and_configurable(field, reason):
    assert evaluate_video(metrics(**{field: 0.2})) == ("PASS", [])
    flagged = metrics(**{field: 0.3})
    assert evaluate_video(flagged) == ("FAIL", [reason])
    assert evaluate_video(flagged, max_flagged_ratio=0.3) == ("PASS", [])


def test_ratios_are_evaluated_independently():
    row = metrics(
        blurred_frame_ratio=0.2, underexposed_frame_ratio=0.2, overexposed_frame_ratio=0.2
    )
    assert evaluate_video(row) == ("PASS", [])


@pytest.mark.parametrize("limit", [-0.1, 1.01, float("inf"), float("nan")])
def test_rejects_invalid_limits(limit):
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_video(metrics(), max_flagged_ratio=limit)


def test_unreadable_video_has_no_ratios_or_duplicate_evidence():
    row = {"decode_status": "error", "frames_sampled": 0, "duplicate_check": "excluded"}
    assert evaluate_video(row) == ("FAIL", ["decode_error"])


def test_zero_samples_cannot_pass_even_if_decoder_reports_success():
    row = {"decode_status": "ok", "frames_sampled": 0, "duplicate_check": "no_peer"}
    assert evaluate_video(row) == ("FAIL", ["no_samples"])


def test_partial_decode_keeps_measured_defects():
    row = metrics(
        decode_status="error", duplicate_check="excluded",
        blurred_frame_ratio=0.5, freeze_count=1,
    )
    assert evaluate_video(row) == ("FAIL", ["decode_error", "excessive_blur", "freeze"])


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"freeze_count": 2}, "freeze"),
        ({"exact_duplicate_count": 1}, "exact_duplicate"),
        ({"similar_video_count": 3}, "duplicate_candidate"),
        ({"duplicate_check": "excluded"}, "duplicate_check_failed"),
    ],
)
def test_each_review_condition_is_reported_once(changes, reason):
    assert evaluate_video(metrics(**changes)) == ("REVIEW", [reason])


@pytest.mark.parametrize("check", ["no_peer", "exact_only", "exact_and_visual"])
def test_no_detected_issues_passes(check):
    row = metrics(duplicate_check=check)
    if check != "exact_and_visual":
        del row["similar_video_count"]
    assert evaluate_video(row) == ("PASS", [])


def test_failure_takes_precedence_and_preserves_all_reasons():
    row = metrics(
        blurred_frame_ratio=0.3, underexposed_frame_ratio=0.3, overexposed_frame_ratio=0.4,
        freeze_count=1, exact_duplicate_count=1, similar_video_count=2,
    )
    assert evaluate_video(row) == ("FAIL", [
        "excessive_blur", "underexposure", "overexposure",
        "freeze", "exact_duplicate", "duplicate_candidate",
    ])
