#!/usr/bin/env bash
set -euo pipefail

# ColorVideoVDP evaluation of one clip: tone-map it in all four modes (lossless .mkv),
# score each mode against the HDR source, and score how visible the temporal smoothing is
# (mode 0 vs 1, mode 2 vs 3). Results are appended to results/vdp_hdr.csv and results/vdp_change.csv.
#
# Usage: bash scripts/run_vdp.sh <clip name> <clip .mov> [key]
# PYTHON must point to an interpreter with cvvdp and torch installed.

name="$1"
input="$2"
key="${3:-0.18}"
PYTHON="${PYTHON:-python3}"
work="${VDP_WORK_DIR:-/tmp/reinhard_tm_vdp}/$name"
mkdir -p "$work" results

for m in 0 1 2 3; do
    ./reinhard_tm -i "$input" --cpu -m "$m" --key "$key" -o "$work/m$m.mkv" > /dev/null
done

"$PYTHON" scripts/eval_vdp.py --clip "$name" --ref "$input" \
    --test "$work/m0.mkv" "$work/m1.mkv" "$work/m2.mkv" "$work/m3.mkv" --csv results/vdp_hdr.csv
"$PYTHON" scripts/eval_vdp.py --clip "$name" --ref-sdr --ref "$work/m1.mkv" --test "$work/m0.mkv" --csv results/vdp_change.csv
"$PYTHON" scripts/eval_vdp.py --clip "$name" --ref-sdr --ref "$work/m3.mkv" --test "$work/m2.mkv" --csv results/vdp_change.csv

rm -rf "$work"
