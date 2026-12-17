# Video Quality Inspector

Inspect a directory of MP4s and report metadata, decoding problems, blur and
exposure measurements in CSV.

## Run

From the project root, use uv to set up the Python 3.11 environment and install
the locked dependencies.

```sh
uv sync --locked
source .venv/bin/activate
python -m src.pipeline --input data/test --output outputs --sample-rate 1 --blur-threshold 100
```

The CLI reads MP4 files directly inside the input directory in filename order.
It creates the output directory if needed and writes `report.csv`, replacing any
previous report at that path. The input videos and labels are left untouched.

## Sampling

`--sample-rate` is a positive, finite number of samples per second. The default
is 1. For example, a rate of 0.5 selects one frame every two seconds.
OpenCV decodes frames sequentially. The sampler yields the first frame in each
time interval, starting at zero. It skips empty intervals and never repeats a
frame to meet a higher rate. The CLI scores each sample without storing the video.

The sampler uses playback timestamps relative to the first frame. When a
timestamp is missing or stops advancing, it estimates the next time using FPS.
Duration is the reported frame count divided by FPS. Both estimates can be
inexact for variable-rate videos.

## Blur

For each sampled frame, the inspector converts BGR to grayscale at the original
resolution and computes the variance of the Laplacian. Sharp edges usually
produce stronger responses. A low score can also mean the scene has little
texture. Compare scores at the same resolution.

The CLI flags a sample when its score is **strictly below** `--blur-threshold`
(default 100, finite and non-negative). A score equal to the cutoff is unflagged.
The CSV records the cutoff, the mean score across samples, the number flagged
and the fraction flagged (`blurred_frame_ratio`, from 0 to 1). If decoding
stops early, these metrics cover only the samples read. With zero samples,
the mean and ratio are blank.

### Fixture results

At one sample per second and 1920 × 1080, the experimental cutoff of 100
flagged **all 159 samples**, including every frame sampled from the clean clip.

| Clip | Mean Laplacian variance | Samples flagged |
| --- | ---: | ---: |
| Clean | 52.31 | 26/26 |
| Blurry | 3.87 | 26/26 |
| Bright | 39.38 | 26/26 |
| Dark | 37.31 | 26/26 |
| Duplicate | 52.31 | 26/26 |
| Frozen | 49.20 | 29/29 |

The blurred clip scored 3.34–4.55 and the clean clip scored 23.85–92.75.
The scores separated these two clips, but the default cutoff was too high.
All six clips come from one source. Calibrate on additional sources and
evaluate on separate footage before using a cutoff to accept or reject videos.

## Exposure

Each sample uses the same grayscale image as the blur check. The inspector
flags underexposure or overexposure using the frame's mean intensity on a
0–255 scale. It also measures how much of the image is near black or white.

| CLI option | Default | What it measures |
| --- | ---: | --- |
| `--underexposure-threshold` | 40 | Flag frames with a mean below 40 |
| `--overexposure-threshold` | 220 | Flag frames with a mean above 220 |
| `--dark-pixel-cutoff` | 10 | Fraction of pixels below 10 |
| `--bright-pixel-cutoff` | 245 | Fraction of pixels above 245 |

Values equal to a boundary are excluded. Each lower limit must be smaller
than its upper limit. Pixel cutoffs are integers. The pixel fractions are
diagnostic and do not trigger frame flags.

The CSV records all four settings, the average frame brightness and the
average of each pixel fraction across samples. Underexposed and overexposed
frames each have a count and a ratio to `frames_sampled`. All averages and
ratios use only successfully sampled frames and are blank for zero samples.

### Fixture results

With the defaults at one sample per second, the dark clip was detected and
the bright clip was missed.

| Clip | Mean brightness | Dark pixels | Bright pixels | Underexposed | Overexposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 107.99 | 0.005% | 0.215% | 0/26 | 0/26 |
| Dark | 29.35 | 49.016% | 0.000% | 26/26 | 0/26 |
| Bright | 199.87 | 0.000% | 32.518% | 0/26 | 0/26 |

The bright clip's frame means ranged from 182.42 to 208.21. Even with about
a third of its pixels near white, no frame crossed 220. A whole-frame mean
can miss washed-out regions. The current thresholds remain experimental.

## Reading the report

Each MP4 gets one row. An unreadable file, invalid metadata or fewer decoded
frames than reported sets `decode_status` to `error`. The row gives the reason,
leaves unavailable values blank and retains the number of samples read so far.
The CLI continues with the next file. OpenCV can conceal damaged frames, and
frame counts can be inaccurate, so `ok` means no decoding problem was detected.
Blur and exposure flags do not affect the decoding status or the exit code.

| Exit code | Meaning |
| --- | --- |
| 0 | All videos were processed successfully. |
| 1 | A video failed. Check the CSV and standard error. |
| 2 | Invalid arguments, missing input directory or no MP4 files. |

## Test

With the environment active, run `python -m pytest -q`. Integration tests use
the local `data/test/clean.mp4` fixture (1,537 frames at 60 FPS, verified with
ffprobe). At the default rate it yields 26 samples from 0 through 25 seconds.
Media files are excluded from Git. A simulated decoder tests timing, early
termination and resource release. Synthetic stripes and checkerboards test the
blur score. Synthetic intensity patterns test exposure boundaries, pixel
fractions and aggregation across complete and truncated clips.
