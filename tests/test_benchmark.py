import pytest

from src.benchmark import benchmark, read_labels, score
from src.embeddings import DuplicatePair


def test_confusion_counts_and_error_identities():
    result = score({"a", "b", "c"}, {"a", "b", "d", "e"}, total=8)
    assert result == {
        "tp": 2, "fp": 2, "fn": 1, "tn": 3,
        "precision": 0.5, "recall": 2 / 3, "f1": 4 / 7, "false_positive_rate": 2 / 5,
        "false_positives": ["d", "e"], "false_negatives": ["c"],
    }


@pytest.mark.parametrize(
    "truth, predictions, total, expected",
    [
        (set(), set(), 0, (None, None, None, None)),
        (set(), set(), 2, (None, None, None, 0)),
        ({"a"}, set(), 2, (None, 0, 0, 0)),
        (set(), {"b"}, 2, (0, None, 0, 0.5)),
        ({"a"}, {"a"}, 1, (1, 1, 1, None)),
    ],
)
def test_undefined_rates_are_distinct_from_zero(truth, predictions, total, expected):
    result = score(truth, predictions, total)
    assert tuple(result[key] for key in ("precision", "recall", "f1", "false_positive_rate")) == expected


def test_labels_are_matched_by_filename_and_never_rewritten(tmp_path):
    path = tmp_path / "truth.csv"
    content = 'filename,defect\n"clip,2.mp4",duplicate\nsource.mp4,none\n'
    path.write_text(content)
    labels = read_labels(path, {"source.mp4", "clip,2.mp4"})
    assert labels == {"source.mp4": "none", "clip,2.mp4": "duplicate"}
    assert path.read_text() == content


@pytest.mark.parametrize(
    "content, message",
    [
        ("file,class\na,blur\nb,none", "filename,defect"),
        ("filename,defect\na,none\nb,typo", "defect"),
        ("filename,defect\na,none\na,blur\nb,none", "Repeated"),
        ("filename,defect\na,none\nb,blur,freeze", "row"),
        ("filename,defect\na,none\nc,freeze", "missing.*b.*unexpected.*c"),
        ("filename,defect\na,duplicate\nb,blur", "one.*none"),
    ],
)
def test_invalid_or_unmatched_labels_are_rejected(tmp_path, content, message):
    path = tmp_path / "labels.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_labels(path, {"a", "b"})


def video(name, *reasons):
    return {
        "filename": name, "reasons": list(reasons), "status": "FAIL",
        "frames_decoded": 20, "frames_sampled": 2, "decode_status": "ok",
        "error": None, "duplicate_check": "exact_and_visual",
    }


def test_independent_predictions_use_all_reasons_and_actual_frame_counts():
    rows = [
        video("a", "excessive_blur", "underexposure", "freeze"),
        video("b", "excessive_blur"),
        video("c", "overexposure"),
    ]
    labels = {"a": "freeze", "b": "blur", "c": "underexposure"}
    result = benchmark(rows, [], labels, elapsed_seconds=2)
    assert result["status"] == "complete"
    checks = result["detectors"]
    assert checks["blur"]["false_positives"] == ["a"]
    assert checks["freeze"]["f1"] == 1
    assert checks["underexposure"]["false_negatives"] == ["c"]
    assert checks["overexposure"]["false_positives"] == ["c"]
    perf = result["performance"]
    assert perf["elapsed_seconds"] == 2
    assert perf["frames_decoded"] == 60
    assert perf["frames_sampled"] == 6
    assert perf["decoded_fps"] == 30
    assert perf["sampled_fps"] == 3
    assert perf["machine"]


def test_exact_copies_are_unordered_and_distinct_from_visual_candidates():
    rows = [video("a"), video("b"), video("c"), video("d")]
    labels = {"a": "duplicate", "b": "blur", "c": "none", "d": "freeze"}
    pairs = [
        DuplicatePair("c", "a", "exact_copy", 1.0),
        DuplicatePair("d", "a", "candidate", 0.99),
        DuplicatePair("d", "b", "exact_copy", 1.0),
    ]
    duplicates = benchmark(rows, pairs, labels, elapsed_seconds=1)["duplicates"]
    assert duplicates["pairs_evaluated"] == 6
    assert duplicates["visual_candidate_count"] == 1
    exact = duplicates["exact_copy"]
    assert (exact["tp"], exact["fp"], exact["fn"], exact["tn"]) == (1, 1, 0, 4)
    assert exact["false_positives"] == [("b", "d")]


def test_candidate_cannot_rescue_a_missed_exact_pair():
    pair = DuplicatePair("b", "a", "candidate", 0.99)
    result = benchmark([video("a"), video("b")], [pair], {"a": "none", "b": "duplicate"}, 1)
    assert result["duplicates"]["exact_copy"]["false_negatives"] == [("a", "b")]


def test_processing_failure_does_not_turn_missing_predictions_into_negatives():
    bad = video("broken", "decode_error") | {"decode_status": "error", "error": "Truncated"}
    result = benchmark([bad], [], {"broken": "blur"}, 1)
    assert result["status"] == "incomplete"
    assert result["unscored_videos"] == ["broken"]
    assert "detectors" not in result
    assert "duplicates" not in result
