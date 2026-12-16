#!/usr/bin/env bash

set -euo pipefail

INPUT="${1:?Usage: bash generate_test_data.sh <video.mp4>}"
OUTPUT="data/raw"
LABELS="data/ground_truth.csv"

# Check dependencies and input
command -v ffmpeg >/dev/null || {
    echo "Error: FFmpeg is not installed."
    exit 1
}

[[ -f "$INPUT" ]] || {
    echo "Error: Input video not found."
    exit 1
}

mkdir -p "$OUTPUT"

# Clean video
echo "Preparing clean video..."
ffmpeg -y -i "$INPUT" -an -c:v libx264 \
    "$OUTPUT/clean.mp4"

CLEAN="$OUTPUT/clean.mp4"

# Generate defective variants
generate() {
    local name="$1"
    local filter="$2"

    echo "Generating $name..."
    ffmpeg -y -loglevel error -i "$CLEAN" \
        -vf "$filter" -c:v libx264 "$OUTPUT/$name.mp4"
}

generate "blurry" "gblur=sigma=5"
generate "dark" "eq=brightness=-0.35"
generate "bright" "eq=brightness=0.35"
generate "frozen" "tpad=stop_mode=clone:stop_duration=3"

# Exact duplicate
cp "$CLEAN" "$OUTPUT/duplicate.mp4"

# Generate ground truth labels
cat > "$LABELS" <<EOF
filename,defect
clean.mp4,none
blurry.mp4,blur
dark.mp4,underexposure
bright.mp4,overexposure
frozen.mp4,freeze
duplicate.mp4,duplicate
EOF

echo "Done! Test videos saved to $OUTPUT"
echo "Ground truth saved to $LABELS"
