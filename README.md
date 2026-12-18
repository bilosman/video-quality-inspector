# Video Quality Inspector

Inspect local MP4 datasets before ML training. The CLI checks decoding, blur,
exposure, freezes and duplicate pairs. Each video gets a `PASS`, `REVIEW` or
`FAIL` decision with supporting measurements in CSV and JSON.

On six variants of one recording, the default checks found the dark clip,
the freeze and the byte copy. Blur flagged every clip and overexposure missed
the bright one. [See the benchmark](#benchmark) before using the thresholds
to filter footage. The inspector never deletes videos.

## Quick start

Use Python 3.11 and uv from the project root. The commands below assume
Bash or Zsh. The synthetic demo also needs Bash and FFmpeg with `libx264`.
A CPU is sufficient. If the packages are already cached, use
`uv sync --locked --offline` for the first step.

```sh
uv sync --locked
source .venv/bin/activate
python -m src.pipeline --help
```

### Fresh checkout

Git excludes video files. If `data/test` is absent, run the following once
to create six synthetic MP4s for the tests and benchmark.

```sh
python scripts/prepare_demo.py
python -m pytest -q -rs
python -m src.pipeline --input data/test --output outputs --benchmark-labels data/ground_truth.csv
```

If the local fixtures already exist, skip the first command. The helper
refuses to replace `data/test`. It creates moving color bars at 1920 × 1080,
60 FPS and 1,537 frames. It runs the original generator in a temporary
directory, checks its labels against the tracked `data/ground_truth.csv`
and copies the generated clips into `data/test`. Avoid running
`generate_test_data.sh` directly in the repository. It writes to `data/raw`
and replaces the label CSV relative to its working directory.

Expect six rows in `outputs/report.csv`, 15 evaluated pairs in
`outputs/benchmark.json` and an exact match between `clean.mp4` and
`duplicate.mp4`. The demo reproduces the timings and file relationships
of the original clips, which are excluded from Git. The fixture tables
below describe the original recording and its variants. Scores depend on
the footage. For example, the default detector found underexposure on the
original dark clip and missed it on the darkened color bars.

### Inspect your own videos

Point `--input` at your directory and choose a separate report directory.
You can skip the demo and label file for this workflow.

```sh
python -m src.pipeline --input /path/to/videos --output outputs/inspection --sample-rate 1
```

### Verified environment

`.python-version` selects Python 3.11. `uv.lock` pins the Python packages,
including transitive dependencies. Bash and FFmpeg are separate tools.

| Component | Tested version |
| --- | --- |
| Python | 3.11.1 locally, 3.11.5 in a fresh environment |
| uv | 0.9.10 |
| NumPy / opencv-python | 2.4.6 / 5.1.0.95 |
| PyTorch / torchvision | 2.16.0 / 0.29.2 |
| pytest | 9.2.0 |
| FFmpeg | 9.1 with libx264 |

## Reports

The CLI reads MP4 files directly inside the input directory in filename order.
It creates the output directory if needed and writes three UTF-8 files by default.
The input videos and labels are left untouched.

| File | Contents |
| --- | --- |
| `report.csv` | One row per video, including unreadable files |
| `duplicate_pairs.csv` | One row per matching pair, or just the header when there are no matches |
| `report.json` | An object with `videos` and `duplicate_pairs` arrays in the same order as the CSV rows |

Both formats use the same field names. JSON stores numeric measurements as
numbers and uses `null` for unavailable values and absent errors. CSV leaves
those cells empty. A measured zero stays zero in both formats. JSON stores
`reasons` as an array, such as `["excessive_blur", "freeze"]` or `[]` for a
pass. CSV uses `excessive_blur|freeze` or an empty cell.

The inspector finishes writing all temporary files before replacing the
previous reports. Each file is replaced separately. If a replacement fails,
check the output directory and rerun before comparing reports.

## Architecture

[`src/pipeline.py`](src/pipeline.py) validates the CLI options and runs
one sequential decode per video. Cross-video matching happens after all
video summaries are available.

| Stage | Responsibility |
| --- | --- |
| [Ingestion](src/ingestion.py) | Read metadata, decode frames and determine which timestamps to sample. |
| [Metrics](src/metrics.py) | Compare consecutive frames for freezes and measure blur and exposure on samples. |
| [Embeddings](src/embeddings.py) | Hash file bytes and optionally compare pooled ResNet-18 vectors. |
| [Evaluation](src/evaluator.py) | Combine all findings into one decision per video, retaining every reason. |
| [Benchmark](src/benchmark.py) | Optionally compare the finished predictions with injection labels and measure throughput. |
| [Reporting](src/report.py) | Serialize shared records into matching CSV and JSON files. |

## Sampling

`--sample-rate` is a positive, finite number of samples per second. The default
is 1. For example, a rate of 0.5 selects one frame every two seconds.
The reports record the requested rate as `sample_rate`, the source frame
rate as `fps` and the actual sample count as `frames_sampled`.
OpenCV decodes frames sequentially. Blur, exposure and visual matching use the
first frame in each time interval, starting at zero. The sampler skips empty intervals and
never repeats a frame to meet a higher rate. Freeze detection uses every
decoded frame in the same pass.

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

## Freeze detection

The inspector compares each decoded frame with the previous one. It takes
the absolute difference between corresponding grayscale pixels and averages
those differences across the image. Two settings control what counts as a
suspected freeze.

| CLI option | Default | Rule |
| --- | ---: | --- |
| `--freeze-diff-threshold` | 1.0 | Each consecutive pair must have a mean difference strictly below this value (0–255). |
| `--freeze-min-seconds` | 2.0 | The uninterrupted run must last at least this many seconds. |

Duration runs from the first frame's playback timestamp to the last matching
frame's timestamp. A difference at or above the cutoff ends the run. Short
runs never add up to a freeze. When a run qualifies, its full duration counts,
including a run that reaches the end of the video.

The CSV records both settings and `frames_decoded`. It reports the number of
qualifying runs (`freeze_count`), their combined duration (`frozen_seconds`)
and the first start time (`first_freeze_start_seconds`, blank if none). If
decoding fails, results cover only the decoded portion. With no decoded
frames, freeze measurements are blank.

### Fixture results

At the defaults, the six clips produced 9,402 decoded frames, 9,396 consecutive
comparisons and 159 visual samples. Only `frozen.mp4` triggered the detector.
Its run started at 25.583 seconds and lasted 3.017 seconds. The last two
frames before the three-second padding were already similar, adding one
interval at 60 FPS. FFmpeg's `freezedetect` independently found the same start.

Static scenes and slow changes can resemble freezes. A long gap between
timestamps can also inflate the measured duration. Review the reported region
before deciding whether the footage is usable.

## Duplicate checks

For each pair of readable videos, matching SHA-256 file hashes identify an
`exact_copy`. This also works offline. If pretrained weights are cached, the
inspector also checks for visually similar clips whose bytes differ.

To allow the first download of the official ResNet-18 ImageNet weights
(about 45 MB), run the following command with the environment active.

```sh
python -m src.pipeline --input data/test --output outputs --download-weights
```

Subsequent runs use the Torch Hub cache. Only the weights are downloaded.
Frames stay local. If the weights are absent and the download option is
omitted, the CLI prints a warning and reports `exact_only`.

The CPU model uses torchvision's RGB preprocessing, replaces the classifier
with an identity layer and runs in evaluation and inference modes. Each
sample produces a normalized 512-dimensional vector. The inspector processes
up to eight frames at a time and normalizes their accumulated sum once per
video. Each frame has equal weight, including those in a short final batch.

The inspector compares the resulting video vectors using cosine similarity.
A score **strictly above** `--duplicate-threshold` (default 0.98, range 0–1)
marks a `candidate` for review. Averaging loses frame order, and different
actions in the same scene may look similar. Pair comparisons grow quadratically
with the number of videos.

### Pair report

`duplicate_pairs.csv` lists each matching pair once, with both filenames, the
match type and the cosine similarity when available. Exact matches take
precedence. Neither filename is presumed to be the original.

`report.csv` counts each match for both videos. `exact_duplicate_count` counts
byte matches and `similar_video_count` counts additional visual candidates.
Blank counts mean the check was unavailable.

| `duplicate_check` | Meaning |
| --- | --- |
| `exact_and_visual` | Hashes and visual embeddings were compared. |
| `exact_only` | Hashes were compared without pretrained weights. |
| `no_peer` | No other eligible video was available. |
| `excluded` | Decoding or duplicate analysis failed for this video. |

The six local fixtures yielded one exact pair, `clean.mp4` and
`duplicate.mp4`. This run used `exact_only`. Pretrained similarity scores
remain unverified. All variants share a source, so visual matches among
degraded clips are possible.

## Quality decisions

The inspector assigns a `status` after comparing videos. The most severe
finding wins. The `reasons` column keeps all findings, separated by `|`,
with failures first. A passing row has an empty reasons field.

| Status | Trigger | Reason codes |
| --- | --- | --- |
| FAIL | Decoding failed, or decoding succeeded with no samples | `decode_error`, `no_samples` |
| FAIL | A visual defect exceeds the allowed fraction of samples | `excessive_blur`, `underexposure`, `overexposure` |
| REVIEW | A freeze, an exact copy or a visual match was found | `freeze`, `exact_duplicate`, `duplicate_candidate` |
| REVIEW | Hashing or embedding failed for a readable video | `duplicate_check_failed` |
| PASS | No issues were found by the checks performed | |

`--max-flagged-ratio` sets the allowed fraction from 0 to 1 (default 0.2).
The inspector compares each of the three visual ratios separately against
this limit. With 10 samples, 2 blurry samples are allowed and 3 trigger
`excessive_blur`. If decoding stops early, the row still includes any
findings from the frames read. Both members of a matching pair receive
the duplicate reason. Check `duplicate_check` for the scope of matching.
`exact_only` and `no_peer` do not trigger a review by themselves.

### Fixture results

With the defaults and exact matching only, all six videos received `FAIL`
for `excessive_blur`. The blur cutoff of 100 flagged all 159 samples,
including the clean clip's 26 samples. This makes the default unsuitable
for accepting or rejecting this footage without calibration. The report
also retained `underexposure` for the dark clip, `freeze` for the frozen
clip and `exact_duplicate` for both the clean and duplicate clips. The
bright clip still had no overexposure flags.

## Reading the report

Each MP4 gets one row. An unreadable file, invalid metadata or fewer decoded
frames than reported sets `decode_status` to `error`. The row gives the reason,
leaves unavailable values blank and retains the number of samples read so far.
The CLI continues with the next file. OpenCV can conceal damaged frames, and
frame counts can be inaccurate, so `ok` means no decoding problem was detected.
The quality decision is separate from the decoding status and the exit code.
A run can finish successfully even when a video receives `FAIL` for blur.

| Exit code | Meaning |
| --- | --- |
| 0 | All videos were processed successfully. |
| 1 | Video processing, model loading or report writing failed. Check standard error. |
| 2 | Invalid arguments or labels, missing input directory or no MP4 files. |

## Benchmark

Run a fresh inspection with the labels stored alongside the test directory.

```sh
python -m src.pipeline --input data/test --output outputs --benchmark-labels data/ground_truth.csv
```

This adds `outputs/benchmark.json` to the usual reports. Runs without
`--benchmark-labels` leave any earlier benchmark file untouched. Keep each
benchmark with its matching `report.json` to retain the thresholds used.

The label CSV must have a `filename,defect` header and exactly one row per
input MP4. The inspector validates the file list before decoding. Labels
identify the injected defect. They never influence predictions. If a clip
cannot be processed, the benchmark records `incomplete`, names the affected
files and withholds scores. The regular reports retain partial findings.

### How scoring works

- Each video contributes once to each of four checks. The benchmark uses
  the individual reasons, so a video that fails for blur can also count
  as a detected freeze. It scores underexposure and overexposure separately.
- The fixture generator copies the one `none` clip to make each `duplicate`.
  All unordered pairs within that group are expected byte matches. Every
  other pair is negative for exact copying. The labels give no ground truth
  for visual similarity, so the benchmark reports a separate candidate
  count when embeddings are available.
- Each check reports true positives (TP), false positives (FP), false
  negatives (FN) and true negatives (TN), plus the filenames or pairs behind
  each error. Precision is TP / (TP + FP), recall is TP / (TP + FN), F1 is
  2TP / (2TP + FP + FN) and false-positive rate is FP / (FP + TN).
  A zero denominator produces JSON `null`, shown below as an em dash.

### Measured results

With the default thresholds and one sample per second, each video check
covered six clips. The exact-copy check covered 15 unordered pairs.

| Check | TP | FP | FN | TN | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blur | 1 | 5 | 0 | 0 | 16.7% | 100% | 28.6% | 100% |
| Underexposure | 1 | 0 | 0 | 5 | 100% | 100% | 100% | 0% |
| Overexposure | 0 | 0 | 1 | 5 | — | 0% | 0% | 0% |
| Freeze | 1 | 0 | 0 | 5 | 100% | 100% | 100% | 0% |
| Exact copy | 1 | 0 | 0 | 14 | 100% | 100% | 100% | 0% |

Blur flagged all six clips. Only `blurry.mp4` had injected blur. No sample
crossed the overexposure threshold, so the inspector missed `bright.mp4`
and overexposure precision was undefined. The exact match was `clean.mp4`
with `duplicate.mp4`. This run used `exact_only` because pretrained weights
were unavailable.

One run on an Apple M2 Pro (10 logical CPUs, macOS 26.1, arm64) took
**22.99 seconds** for **9,402 decoded frames** and **159 sampled frames**.
That works out to **409.0 decoded frames/s** and **6.92 samples/s** of
wall time. Both rates use the same interval, starting before model setup
and ending after quality decisions. It includes decoding, detection and
file hashing. It excludes label validation, scoring and report writes.
Throughput with visual embeddings is unmeasured.

All six clips came from one recording. The labels cover one injected change
per variant and can omit other visible defects. Treat these results as a
single-source smoke test. Use separate source recordings for calibration
and held-out evaluation before drawing conclusions about other footage.

## Test

With the environment active and the demo or original fixtures in place,
run `python -m pytest -q -rs`. Tests never download weights. The pretrained
smoke test runs only when the ResNet-18 checkpoint is cached.

Verification on macOS with the original fixtures and again in a clean
environment with the demo yielded 127 passed and one skipped in each run.
The skipped test required pretrained weights. Both benchmarks decoded
9,402 frames, sampled 159 and detected the exact copy.

- Integration tests expect the clean clip to yield 26 samples at the default
  rate. The freeze test samples at 0.1 FPS, so all three visual samples
  precede the frozen ending. Consecutive frames still reveal the freeze.
- Synthetic arrays, simulated decoders and deterministic feature vectors
  exercise threshold boundaries, truncated inputs, sampling, batching
  and duplicate matching. Evaluator tests cover multiple reasons and
  status precedence.
- Report tests compare CSV with JSON, including missing measurements
  and quoted filenames. Benchmark tests check label validation,
  undefined rates, pair identities and incomplete runs.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No MP4 files found | Use the directory that directly contains the MP4s. Run the demo helper once in a fresh checkout if the fixtures are missing. |
| The demo stops before copying clips | Check that Bash and FFmpeg are on `PATH`. Run `ffmpeg -encoders` and look for `libx264`. If the labels differ, check the generator and tracked CSV before proceeding. |
| A clip fails to decode | Check `error`, `frame_count` and `frames_decoded`. Inspect the stream with `ffprobe -hide_banner path/to/clip.mp4`. |
| Visual matching is unavailable | Check `duplicate_check`. Missing weights allow exact matching. If a requested download fails, check network access and Python's trusted certificates, or omit `--download-weights` for an offline run. |
| Benchmark labels fail validation | Match the CSV filenames, including case, to the input MP4s. Use a separate directory for unrelated clips. |

## Memory and scaling

Decoding streams frames. Freeze detection retains the previous grayscale
frame, and the optional encoder holds up to eight sampled frames per batch.
Memory for these checks stays bounded as video duration increases. Hashing
reads the encoded files separately. Lowering the sample rate reduces visual
analysis work, while freeze detection still decodes every frame.

The inspector keeps summaries and optional vectors for the whole directory.
For *n* videos it compares *n(n − 1)/2* pairs and stores matching pairs for
reporting. Dense matches can therefore use quadratic memory. For larger
datasets, group identical hashes first, persist per-video summaries, then
use a vector index to shortlist visual candidates. Measure recall against
exhaustive matching on a smaller set before adopting that approach.
