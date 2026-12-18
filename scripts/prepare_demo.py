"""Build synthetic MP4s for a fresh checkout without touching the original data."""

import shutil
import subprocess
import tempfile
from pathlib import Path


def prepare_demo(root: Path) -> None:
    destination = root / "data/test"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("data/test already exists. Use a fresh checkout for the demo.")

    labels = (root / "data/ground_truth.csv").read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        # Match the frame count and timing required by the integration tests.
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
                "-i", "smptebars=size=1920x1080:rate=60,scroll=horizontal=0.02",
                "-frames:v", "1537", "-c:v", "libx264", "-preset", "ultrafast", "source.mp4",
            ],
            cwd=work, check=True,
        )
        # The existing script writes data/raw and data/ground_truth.csv relative to cwd.
        subprocess.run(
            ["bash", str(root / "generate_test_data.sh"), "source.mp4"], cwd=work, check=True
        )
        if (work / "data/ground_truth.csv").read_bytes() != labels:
            raise ValueError("Generated labels differ from data/ground_truth.csv")
        shutil.copytree(work / "data/raw", destination)


if __name__ == "__main__":
    try:
        prepare_demo(Path(__file__).resolve().parents[1])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not prepare demo: {error}")
    print("Synthetic clips are ready in data/test.")
