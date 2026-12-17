# Video Quality Inspector

Inspect a directory of MP4s and report metadata, decoding problems, blur,
exposure, suspected freezes and duplicate pairs in CSV and JSON. Each video receives
a quality decision and the reasons behind it.

## Run

From the project root, use uv to set up the Python 3.11 environment and install
the locked dependencies.

```sh
uv sync --locked
source .venv/bin/activate
python -m src.pipeline --input data/test --output outputs --sample-rate 1 --blur-threshold 100
```

The CLI reads MP4 files directly inside the input directory in filename order.
It creates the output directory if needed and writes three UTF-8 files.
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

The inspector finishes writing all three temporary files before replacing the
previous reports. Each file is replaced separately. If a replacement fails,
check the output directory and rerun before comparing reports.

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
| 2 | Invalid arguments, missing input directory or no MP4 files. |

## Test

With the environment active, run `python -m pytest -q -rs`. Integration tests use
the local clean, frozen and duplicate MP4 fixtures under `data/test`. The clean
clip yields 26 samples at the default rate. The frozen clip test samples at
0.1 FPS, so all three visual samples precede the frozen ending. The detector
still finds it by comparing consecutive frames.
Media files are excluded from Git. A simulated decoder tests timing, early
termination and resource release. Synthetic stripes and checkerboards test the
blur score. Synthetic intensity patterns test exposure boundaries, pixel
fractions and aggregation across complete and truncated clips.
Deterministic vectors test cosine similarity, pair identity and batching.
Evaluator tests cover strict ratio boundaries, missing samples, partial
decodes, status precedence and multiple simultaneous reasons.
Report tests compare every CSV field against JSON for videos and pairs,
including missing measurements, multiple reasons and quoted filenames.
The pretrained smoke test runs when the weights are cached and otherwise
reports a skip. Tests never request a weights download.
