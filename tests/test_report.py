import pytest

from src.report import write_reports


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_nonfinite_metrics_are_rejected_before_replacing_reports(tmp_path, invalid):
    files = [tmp_path / name for name in ("report.csv", "duplicate_pairs.csv", "report.json")]
    for path in files:
        path.write_text("previous run")
    video = {"filename": "test.mp4", "fps": invalid, "reasons": []}

    with pytest.raises(ValueError, match="JSON"):
        write_reports(tmp_path, [video], [])

    assert all(path.read_text() == "previous run" for path in files)
    assert set(tmp_path.iterdir()) == set(files)
