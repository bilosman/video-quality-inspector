import csv
import json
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


def assert_reports_agree(output):
    data = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert set(data) == {"videos", "duplicate_pairs"}
    for key, filename in (("videos", "report.csv"), ("duplicate_pairs", "duplicate_pairs.csv")):
        with (output / filename).open(newline="", encoding="utf-8") as report:
            reader = csv.DictReader(report)
            rows = list(reader)
        assert isinstance(data[key], list)
        for record, row in zip(data[key], rows, strict=True):
            assert set(record) == set(reader.fieldnames)
            for field, value in record.items():
                if field == "reasons":
                    assert value == (row[field].split("|") if row[field] else [])
                elif not row[field]:
                    assert value is None
                elif field in {"filename", "decode_status", "error", "duplicate_check",
                              "status", "video_a", "video_b", "match_type"}:
                    assert value == row[field]
                else:
                    assert type(value) in (int, float)
                    assert value == float(row[field])
    return data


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
            "underexposure_threshold", "overexposure_threshold",
            "dark_pixel_cutoff", "bright_pixel_cutoff", "mean_brightness",
            "mean_dark_pixel_ratio", "mean_bright_pixel_ratio",
            "underexposed_frame_count", "underexposed_frame_ratio",
            "overexposed_frame_count", "overexposed_frame_ratio",
            "frames_decoded", "freeze_diff_threshold", "freeze_min_seconds",
            "freeze_count", "frozen_seconds", "first_freeze_start_seconds",
            "duplicate_check", "duplicate_threshold", "exact_duplicate_count",
            "similar_video_count", "max_flagged_ratio", "status", "reasons", "sample_rate",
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
    assert float(row["underexposure_threshold"]) == 40
    assert float(row["overexposure_threshold"]) == 220
    assert int(row["dark_pixel_cutoff"]) == 10
    assert int(row["bright_pixel_cutoff"]) == 245
    assert 40 < float(row["mean_brightness"]) < 220
    assert 0 <= float(row["mean_dark_pixel_ratio"]) <= 1
    assert 0 <= float(row["mean_bright_pixel_ratio"]) <= 1
    assert int(row["underexposed_frame_count"]) == int(row["overexposed_frame_count"]) == 0
    assert float(row["underexposed_frame_ratio"]) == float(row["overexposed_frame_ratio"]) == 0
    assert int(row["frames_decoded"]) == 1537
    assert float(row["freeze_diff_threshold"]) == 1
    assert float(row["freeze_min_seconds"]) == 2
    assert int(row["freeze_count"]) == 0
    assert float(row["frozen_seconds"]) == 0
    assert row["first_freeze_start_seconds"] == ""
    assert row["duplicate_check"] == "no_peer"
    assert row["exact_duplicate_count"] == "0"
    assert row["similar_video_count"] == ""
    assert float(row["sample_rate"]) == 1
    with (output_dir / "duplicate_pairs.csv").open(newline="") as pairs:
        assert list(csv.DictReader(pairs)) == []
    data = assert_reports_agree(output_dir)
    assert data["duplicate_pairs"] == []
    (video,) = data["videos"]
    assert video["width"] == 1920
    assert video["frames_sampled"] == 26
    assert video["error"] is None
    assert video["first_freeze_start_seconds"] is None
    assert not (output_dir / "benchmark.json").exists()


def test_cli_detects_frozen_tail_even_with_sparse_visual_samples(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(PROJECT_ROOT / "data/test/frozen.mp4", videos / "frozen.mp4")
    output = tmp_path / "reports"

    result = run_cli(videos, output, "--sample-rate", "0.1")
    assert result.returncode == 0, result.stderr
    with (output / "report.csv").open(newline="", encoding="utf-8") as report:
        (row,) = csv.DictReader(report)
    assert int(row["frames_sampled"]) == 3  # 0, 10, 20 seconds, all before the freeze
    assert int(row["frames_decoded"]) == 1717
    assert int(row["freeze_count"]) == 1
    # The near-identical run can begin just before the 180 padded frames.
    assert float(row["first_freeze_start_seconds"]) == pytest.approx(25.6, abs=2 / 60)
    assert float(row["frozen_seconds"]) == pytest.approx(3.0, abs=2 / 60)
    (video,) = assert_reports_agree(output)["videos"]
    assert video["sample_rate"] == 0.1
    assert "freeze" in video["reasons"]


def test_unsampled_motion_breaks_a_freeze_and_truncated_tail_keeps_evidence(tmp_path, monkeypatch):
    path = tmp_path / "partial.mp4"
    path.touch()

    def frames():
        for i, level in enumerate([0, 100, 0, 100, 0, 0, 0, 0, 0]):
            yield i / 2, np.full((4, 4), level, dtype=np.uint8), i % 2 == 0
        raise ValueError("Early end of video")

    monkeypatch.setattr(
        pipeline, "decode_video", lambda path, rate: nullcontext(({}, frames()))
    )
    row = pipeline.inspect_video(path, rate=1)
    assert row["decode_status"] == "error"
    assert row["frames_decoded"] == 9
    assert row["frames_sampled"] == 5
    assert row["freeze_count"] == 1
    assert row["first_freeze_start_seconds"] == 2
    assert row["frozen_seconds"] == 2


def test_cli_reports_bad_file_and_continues_sampling(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "bad.mp4").write_bytes(b"invalid MP4")
    (videos / "ground_truth.csv").write_text("filename,defect\n")
    shutil.copyfile(PROJECT_ROOT / "data/test/clean.mp4", videos / "good.MP4")
    output = tmp_path / "reports"

    result = run_cli(
        videos, output, "--sample-rate", "0.5", "--blur-threshold", "0",
        "--underexposure-threshold", "0", "--overexposure-threshold", "1",
        "--dark-pixel-cutoff", "0", "--bright-pixel-cutoff", "255",
        "--freeze-diff-threshold", "0.5", "--freeze-min-seconds", "3",
    )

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
    assert bad["mean_brightness"] == ""
    assert bad["mean_dark_pixel_ratio"] == bad["mean_bright_pixel_ratio"] == ""
    assert bad["underexposed_frame_ratio"] == bad["overexposed_frame_ratio"] == ""
    assert bad["frames_decoded"] == "0"
    assert bad["freeze_count"] == bad["frozen_seconds"] == ""
    assert bad["first_freeze_start_seconds"] == ""
    assert bad["status"] == "FAIL"
    assert bad["reasons"] == "decode_error"
    assert good["decode_status"] == "ok"
    assert good["frames_sampled"] == "13"  # 0, 2, ..., 24 seconds
    assert float(good["blur_threshold"]) == 0
    assert int(good["blurred_frame_count"]) == 0
    assert float(good["blurred_frame_ratio"]) == 0
    assert float(good["underexposure_threshold"]) == 0
    assert float(good["overexposure_threshold"]) == 1
    assert int(good["dark_pixel_cutoff"]) == 0
    assert int(good["bright_pixel_cutoff"]) == 255
    assert float(good["mean_dark_pixel_ratio"]) == float(good["mean_bright_pixel_ratio"]) == 0
    assert int(good["overexposed_frame_count"]) == 13
    assert float(good["overexposed_frame_ratio"]) == 1
    assert int(good["underexposed_frame_count"]) == 0
    assert float(good["freeze_diff_threshold"]) == 0.5
    assert float(good["freeze_min_seconds"]) == 3
    assert int(good["frames_decoded"]) == 1537
    assert float(good["max_flagged_ratio"]) == 0.2
    assert good["status"] == "FAIL"
    assert good["reasons"] == "overexposure"
    bad_video, good_video = assert_reports_agree(output)["videos"]
    assert bad_video["frame_count"] is None
    assert bad_video["frames_decoded"] == 0
    assert bad_video["reasons"] == ["decode_error"]
    assert bad_video["sample_rate"] == good_video["sample_rate"] == 0.5
    assert good_video["reasons"] == ["overexposure"]


def test_blur_uses_strict_threshold_for_each_sample(tmp_path, monkeypatch):
    path = tmp_path / "stripes.mp4"
    path.touch()
    frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    # Alternating columns give Laplacian variances of 0, 100 and 400.
    frames[1, :, 1::2] = 5
    frames[2, :, 1::2] = 10

    def decode_video(path, rate):
        return nullcontext(({}, ((i, frame, True) for i, frame in enumerate(frames))))

    monkeypatch.setattr(pipeline, "decode_video", decode_video)

    row = pipeline.inspect_video(path, rate=1, blur_threshold=100)
    assert row["frames_sampled"] == 3
    assert row["mean_laplacian_variance"] == pytest.approx(500 / 3)
    assert row["blurred_frame_count"] == 1
    assert row["blurred_frame_ratio"] == pytest.approx(1 / 3)

    higher = pipeline.inspect_video(path, rate=1, blur_threshold=101)
    assert higher["blurred_frame_count"] == 2
    assert higher["blurred_frame_ratio"] == pytest.approx(2 / 3)
    assert higher["mean_laplacian_variance"] == row["mean_laplacian_variance"]


@pytest.mark.parametrize("truncated", [False, True])
def test_exposure_aggregates_only_sampled_frames(tmp_path, monkeypatch, truncated):
    path = tmp_path / "exposure.mp4"
    path.touch()
    # Different counts on each side make swapped dark and bright fields visible.
    levels = [0, 0, 39, 40, 220, 221, 255]

    def samples():
        for time, level in enumerate(levels):
            yield time, np.full((4, 4, 3), level, dtype=np.uint8), True
        if truncated:
            raise ValueError("Early end of video")

    monkeypatch.setattr(
        pipeline, "decode_video", lambda path, rate: nullcontext(({"frame_count": 360}, samples()))
    )
    row = pipeline.inspect_video(path, rate=1)
    assert row["decode_status"] == ("error" if truncated else "ok")
    assert row["frames_sampled"] == 7
    assert row["mean_brightness"] == pytest.approx(sum(levels) / 7)
    assert row["mean_dark_pixel_ratio"] == pytest.approx(2 / 7)
    assert row["mean_bright_pixel_ratio"] == pytest.approx(1 / 7)
    assert row["underexposed_frame_count"] == 3
    assert row["overexposed_frame_count"] == 2
    assert row["underexposed_frame_ratio"] == pytest.approx(3 / 7)
    assert row["overexposed_frame_ratio"] == pytest.approx(2 / 7)


def test_cli_rejects_empty_directory(tmp_path):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output)
    assert result.returncode == 2
    assert "No MP4 files" in result.stderr
    assert not output.exists()


def test_cli_benchmarks_exact_pairs_offline_with_unchanged_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty-cache"))
    for name in ("clean.mp4", "duplicate.mp4"):
        shutil.copyfile(PROJECT_ROOT / "data/test" / name, tmp_path / name)
    labels = tmp_path / "labels.csv"
    content = b"filename,defect\nduplicate.mp4,duplicate\nclean.mp4,none\n"
    labels.write_bytes(content)
    output = tmp_path / "reports"
    result = run_cli(
        tmp_path, output, "--benchmark-labels", str(labels), "--sample-rate", "0.1",
        "--blur-threshold", "0",
    )

    assert result.returncode == 0, result.stderr
    assert labels.read_bytes() == content
    assert_reports_agree(output)
    summary = json.loads((output / "benchmark.json").read_text())
    assert summary["performance"]["frames_sampled"] == 6
    assert summary["performance"]["decoded_fps"] > 0
    assert summary["detectors"]["blur"]["tn"] == 2
    assert summary["detectors"]["blur"]["precision"] is None
    assert summary["duplicates"]["pairs_evaluated"] == 1
    assert summary["duplicates"]["exact_copy"]["tp"] == 1
    assert summary["duplicates"]["visual_candidate_count"] is None


def test_cli_benchmark_rejects_mismatched_labels_before_processing(tmp_path):
    (tmp_path / "video.mp4").touch()
    labels = tmp_path / "truth.csv"
    labels.write_text("filename,defect\nother.mp4,none\n")
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, "--benchmark-labels", str(labels))
    assert result.returncode == 2
    assert "missing" in result.stderr and "unexpected" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("label_name", ["report.csv", "REPORT.CSV"])
def test_cli_cannot_overwrite_the_label_file_with_reports(tmp_path, label_name):
    (tmp_path / "video.mp4").touch()
    labels = tmp_path / label_name
    labels.write_text("filename,defect\nvideo.mp4,none\n")
    target = tmp_path / "report.csv"
    if not target.exists():
        # Exercise the same file identity on case-sensitive filesystems.
        target.hardlink_to(labels)
    result = run_cli(tmp_path, tmp_path, "--benchmark-labels", str(labels))
    assert result.returncode == 2
    assert "would overwrite" in result.stderr
    assert labels.read_text() == "filename,defect\nvideo.mp4,none\n"


def test_cli_replaces_previous_benchmark_with_incomplete_result_on_failure(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"invalid")
    labels = tmp_path / "labels.csv"
    labels.write_text("filename,defect\nbad.mp4,blur\n")
    output = tmp_path / "reports"
    output.mkdir()
    summary = output / "benchmark.json"
    summary.write_text('{"status":"complete"}')
    result = run_cli(tmp_path, output, "--benchmark-labels", str(labels))
    assert result.returncode == 1
    assert json.loads(summary.read_text())["status"] == "incomplete"
    assert_reports_agree(output)


def test_cli_preserves_quoted_unicode_filenames_and_decode_errors(tmp_path):
    name = '雪, "camera 1".mp4'
    (tmp_path / name).write_bytes(b"not a video")
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output)
    assert result.returncode == 1
    (video,) = assert_reports_agree(output)["videos"]
    assert video["filename"] == name
    assert name in video["error"]
    assert video["status"] == "FAIL"


def test_blocked_json_destination_preserves_previous_csv_reports(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    output = tmp_path / "reports"
    (output / "report.json").mkdir(parents=True)
    for name in ("report.csv", "duplicate_pairs.csv"):
        (output / name).write_text("previous run")

    result = run_cli(tmp_path, output)
    assert result.returncode == 1
    assert "Could not write reports" in result.stderr
    assert "report.json" in result.stderr
    assert "Traceback" not in result.stderr
    for name in ("report.csv", "duplicate_pairs.csv"):
        assert (output / name).read_text() == "previous run"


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


@pytest.mark.parametrize(
    "option, value",
    [
        ("--underexposure-threshold", "-1"),
        ("--underexposure-threshold", "nan"),
        ("--overexposure-threshold", "inf"),
        ("--overexposure-threshold", "40"),
        ("--dark-pixel-cutoff", "246"),
        ("--bright-pixel-cutoff", "256"),
    ],
)
def test_cli_rejects_invalid_exposure_settings(tmp_path, option, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, option, value)
    assert result.returncode == 2
    assert "255" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    "option, value",
    [
        ("--freeze-diff-threshold", "-1"),
        ("--freeze-diff-threshold", "256"),
        ("--freeze-diff-threshold", "nan"),
        ("--freeze-min-seconds", "0"),
        ("--freeze-min-seconds", "inf"),
    ],
)
def test_cli_rejects_invalid_freeze_settings(tmp_path, option, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, option, value)
    assert result.returncode == 2
    assert option in result.stderr
    assert "unrecognized arguments" not in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("value", ["-0.1", "1.01", "nan", "inf"])
def test_cli_rejects_invalid_duplicate_threshold(tmp_path, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, "--duplicate-threshold", value)
    assert result.returncode == 2
    assert "--duplicate-threshold" in result.stderr
    assert "between 0 and 1" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("value", ["-0.1", "1.01", "nan", "inf"])
def test_cli_rejects_invalid_max_flagged_ratio(tmp_path, value):
    output = tmp_path / "reports"
    result = run_cli(tmp_path, output, "--max-flagged-ratio", value)
    assert result.returncode == 2
    assert "--max-flagged-ratio" in result.stderr
    assert "between 0 and 1" in result.stderr
    assert not output.exists()


def test_cli_pass_has_empty_reasons_at_configured_limit(tmp_path, monkeypatch):
    (tmp_path / "stripes.mp4").touch()
    output = tmp_path / "reports"
    # One flat sample and two sharp samples, all with normal brightness.
    frames = np.full((3, 8, 8), 100, dtype=np.uint8)
    frames[1:, :, 1::2] = 120
    monkeypatch.setattr(
        pipeline, "decode_video",
        lambda path, rate: nullcontext(({}, ((i, frame, True) for i, frame in enumerate(frames)))),
    )
    monkeypatch.setattr(sys, "argv", [
        "pipeline", "--input", str(tmp_path), "--output", str(output),
        "--max-flagged-ratio", str(1 / 3),
    ])
    assert pipeline.main() == 0
    with (output / "report.csv").open(newline="") as report:
        (row,) = csv.DictReader(report)
    assert float(row["max_flagged_ratio"]) == float(row["blurred_frame_ratio"]) == 1 / 3
    assert row["status"] == "PASS"
    assert row["reasons"] == ""
    (video,) = assert_reports_agree(output)["videos"]
    assert video["reasons"] == []


def test_cli_reports_exact_pair_offline_and_excludes_unreadable_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty-cache"))
    videos = tmp_path / "videos"
    videos.mkdir()
    for name in ("clean.mp4", "duplicate.mp4"):
        shutil.copyfile(PROJECT_ROOT / "data/test" / name, videos / name)
    for name in ("bad1.mp4", "bad2.mp4"):
        (videos / name).write_bytes(b"identical invalid content")
    output = tmp_path / "reports"
    result = run_cli(videos, output, "--duplicate-threshold", "0.95", "--max-flagged-ratio", "1")
    assert result.returncode == 1, result.stderr
    assert "exact_only" in result.stderr
    with (output / "report.csv").open(newline="") as report:
        rows = list(csv.DictReader(report))
    for row in rows[:2]:
        assert row["decode_status"] == "error"
        assert row["duplicate_check"] == "excluded"
        assert row["exact_duplicate_count"] == ""
    for row in rows[2:]:
        assert row["duplicate_check"] == "exact_only"
        assert float(row["duplicate_threshold"]) == 0.95
        assert row["exact_duplicate_count"] == "1"
        assert row["similar_video_count"] == ""
        assert row["status"] == "REVIEW"
        assert row["reasons"] == "exact_duplicate"
    with (output / "duplicate_pairs.csv").open(newline="") as report:
        assert list(csv.DictReader(report)) == [{
            "video_a": "clean.mp4", "video_b": "duplicate.mp4",
            "match_type": "exact_copy", "cosine_similarity": "",
        }]
    (pair,) = assert_reports_agree(output)["duplicate_pairs"]
    assert pair["match_type"] == "exact_copy"
    assert pair["cosine_similarity"] is None


def test_visual_candidates_keep_both_identities_and_ignore_partial_videos(tmp_path, monkeypatch):
    output = tmp_path / "reports"
    for name in ("a.mp4", "b.mp4", "partial.mp4"):
        (tmp_path / name).write_text(name)

    def frames(path):
        yield 0, np.zeros((2, 2, 3), dtype=np.uint8), True
        yield 0.5, np.ones((2, 2, 3), dtype=np.uint8), False
        if path.name == "partial.mp4":
            raise ValueError("Truncated video")

    batches = []

    def encode(batch):
        batches.append(len(batch))
        return np.tile([1.0, 0.0], (len(batch), 1))

    monkeypatch.setattr(pipeline, "load_encoder", lambda download: encode)
    monkeypatch.setattr(
        pipeline, "decode_video", lambda path, rate: nullcontext(({}, frames(path)))
    )
    monkeypatch.setattr(sys, "argv", ["pipeline", "--input", str(tmp_path), "--output", str(output)])
    assert pipeline.main() == 1
    assert batches == [1, 1]
    with (output / "duplicate_pairs.csv").open(newline="") as report:
        (pair,) = csv.DictReader(report)
    assert (pair["video_a"], pair["video_b"]) == ("a.mp4", "b.mp4")
    assert pair["match_type"] == "candidate"
    assert float(pair["cosine_similarity"]) == pytest.approx(1)
    with (output / "report.csv").open(newline="") as report:
        a, b, partial = csv.DictReader(report)
    assert a["similar_video_count"] == b["similar_video_count"] == "1"
    assert a["exact_duplicate_count"] == b["exact_duplicate_count"] == "0"
    assert a["status"] == b["status"] == "FAIL"
    assert a["reasons"] == b["reasons"] == "excessive_blur|underexposure|duplicate_candidate"
    assert partial["duplicate_check"] == "excluded"
    assert partial["status"] == "FAIL"
    assert partial["reasons"] == "decode_error|excessive_blur|underexposure"
    data = assert_reports_agree(output)
    assert data["duplicate_pairs"][0]["cosine_similarity"] == pytest.approx(1.0)
    assert data["videos"][2]["reasons"] == ["decode_error", "excessive_blur", "underexposure"]


@pytest.mark.parametrize("failure", ["hash", "batch", "last_batch"])
def test_duplicate_failure_does_not_discard_other_videos(tmp_path, monkeypatch, failure):
    output = tmp_path / "reports"
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (tmp_path / name).write_text(name)

    def decode(path, rate):
        value = 0 if path.name == "a.mp4" else 100
        frame = np.full((2, 2, 3), value, dtype=np.uint8)
        return nullcontext(({}, ((i, frame, True) for i in range(9))))

    def digest(path):
        if failure == "hash" and path.name == "a.mp4":
            raise OSError("File disappeared")
        return path.name

    def encode(batch):
        if not batch[0].any() and (
            (failure == "batch" and len(batch) == 8)
            or (failure == "last_batch" and len(batch) == 1)
        ):
            raise RuntimeError("Inference failed")
        return np.tile([1.0, 0.0], (len(batch), 1))

    monkeypatch.setattr(pipeline, "load_encoder", lambda download: encode)
    monkeypatch.setattr(pipeline, "decode_video", decode)
    monkeypatch.setattr(pipeline, "sha256", digest)
    monkeypatch.setattr(sys, "argv", ["pipeline", "--input", str(tmp_path), "--output", str(output)])
    assert pipeline.main() == 1
    with (output / "report.csv").open(newline="") as report:
        a, b, c = csv.DictReader(report)
    assert a["decode_status"] == "ok"
    assert a["frames_sampled"] == "9"
    assert a["duplicate_check"] == "excluded"
    assert "Duplicate check failed" in a["error"]
    assert a["status"] == "FAIL"
    assert a["reasons"] == "excessive_blur|underexposure|freeze|duplicate_check_failed"
    assert b["similar_video_count"] == c["similar_video_count"] == "1"
    with (output / "duplicate_pairs.csv").open(newline="") as report:
        (pair,) = csv.DictReader(report)
    assert (pair["video_a"], pair["video_b"]) == ("b.mp4", "c.mp4")
