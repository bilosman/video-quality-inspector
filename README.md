# Video Quality Inspector

Inspect a directory of MP4s, sample frames and report decoding problems in CSV.
Visual quality checks are planned for later increments.

## Run

From the project root, use uv to set up the Python 3.11 environment and install
the locked dependencies.

```sh
uv sync --locked
source .venv/bin/activate
python -m src.pipeline --input data/test --output outputs --sample-rate 1
```

The CLI reads MP4 files directly inside the input directory in filename order.
It creates the output directory if needed and writes `report.csv`, replacing any
previous report at that path. The input videos and labels are left untouched.

For example, the prepared clean clip produces this row.

```csv
filename,width,height,fps,frame_count,duration_seconds,file_size_bytes,frames_sampled,decode_status,error
clean.mp4,1920,1080,60.0,1537,25.616667,10498897,26,ok,
```

## Sampling

`--sample-rate` is a positive, finite number of samples per second. The default
is 1. For example, a rate of 0.5 selects one frame every two seconds.
OpenCV decodes frames sequentially. The sampler yields the first frame in each
time interval, starting at zero. It skips empty intervals and never repeats a
frame to meet a higher rate. The CLI counts samples without storing the video.

The sampler uses playback timestamps relative to the first frame. When a
timestamp is missing or stops advancing, it estimates the next time using FPS.
Duration is the reported frame count divided by FPS. Both estimates can be
inexact for variable-rate videos.

## Reading the report

Each MP4 gets one row. An unreadable file, invalid metadata or fewer decoded
frames than reported sets `decode_status` to `error`. The row gives the reason,
leaves unavailable values blank and retains the number of samples read so far.
The CLI continues with the next file. OpenCV can conceal damaged frames, and
frame counts can be inaccurate, so `ok` means no decoding problem was detected.

| Exit code | Meaning |
| --- | --- |
| 0 | All videos were processed successfully. |
| 1 | A video failed. Check the CSV and standard error. |
| 2 | Invalid arguments, missing input directory or no MP4 files. |

## Test

With the environment active, run `python -m pytest -q`. Integration tests use
the local `data/test/clean.mp4` fixture (1,537 frames at 60 FPS, verified with
ffprobe). At the default rate it yields 26 samples from 0 through 25 seconds.
Media files are excluded from Git. The remaining sampling tests use a simulated
decoder to check timing, early termination and resource release.
