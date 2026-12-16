# Video Quality Inspector

The first increment lists MP4 metadata in a CSV report. It does not yet score
video quality or check that every frame decodes.

## Run

From the project root, use uv to set up the Python 3.11 environment and install
the locked dependencies.

```sh
uv sync --locked
source .venv/bin/activate
python -m src.pipeline --input data/test --output outputs
```

The CLI reads MP4 files directly inside the input directory in filename order.
It creates the output directory if needed and writes `report.csv`, replacing any
previous report at that path. The input videos and labels are left untouched.

For example, the prepared clean clip produces this row.

```csv
filename,width,height,fps,frame_count,duration_seconds
clean.mp4,1920,1080,60.0,1537,25.616667
```

OpenCV reads the reported dimensions, frame rate and frame count. Duration is
frame count divided by FPS, which can be approximate for variable-rate footage.
For now, the command stops if it finds no MP4 files or cannot read a clip's
required metadata.

## Test

With the environment active, run `python -m pytest -q`. The end-to-end test
copies the local `data/test/clean.mp4` fixture into a temporary directory, runs
the CLI and compares the CSV with values measured independently using ffprobe.
The media files are local and excluded from Git.
