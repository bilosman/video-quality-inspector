from pathlib import Path

import pytest

from scripts import prepare_demo


def test_existing_media_is_protected_before_running_any_command(tmp_path, monkeypatch):
    existing = tmp_path / "data/test/clean.mp4"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"original")
    monkeypatch.setattr(prepare_demo.subprocess, "run", lambda *a, **kw: pytest.fail("ran generator"))

    with pytest.raises(FileExistsError, match="data/test"):
        prepare_demo.prepare_demo(tmp_path)
    assert existing.read_bytes() == b"original"


@pytest.mark.parametrize("matching_labels", [True, False])
def test_demo_keeps_the_generator_away_from_raw_files_and_labels(tmp_path, monkeypatch, matching_labels):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    source = data / "raw/clean.mp4"
    source.write_bytes(b"original")
    labels = data / "ground_truth.csv"
    original = b"filename,defect\nclean.mp4,none\n"
    labels.write_bytes(original)

    def simulate(command, *, cwd, check):
        assert check
        assert Path(cwd) != tmp_path
        if command[0] == "ffmpeg":
            (Path(cwd) / command[-1]).write_bytes(b"synthetic")
            return
        assert command[0] == "bash"
        assert (Path(cwd) / command[-1]).read_bytes() == b"synthetic"
        generated = Path(cwd) / "data"
        (generated / "raw").mkdir(parents=True)
        (generated / "raw/clean.mp4").write_bytes(b"generated")
        (generated / "ground_truth.csv").write_bytes(original if matching_labels else b"changed")

    monkeypatch.setattr(prepare_demo.subprocess, "run", simulate)
    if matching_labels:
        prepare_demo.prepare_demo(tmp_path)
        assert (data / "test/clean.mp4").read_bytes() == b"generated"
    else:
        with pytest.raises(ValueError, match="labels"):
            prepare_demo.prepare_demo(tmp_path)
        assert not (data / "test").exists()
    assert source.read_bytes() == b"original"
    assert labels.read_bytes() == original
