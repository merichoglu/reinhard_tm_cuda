#!/usr/bin/env bash
set -euo pipefail

# Download helper for HdM-HDR-2023 / HdM-HDR-2014 FTP server (run on GPU server).
# Source: https://hdm-stuttgart.de/vmlab/hdm-hdr-2023/

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FTP_HOST="ftp://hdr-2014.hdm-stuttgart.de"
FTP_AUTH="HdM-HDR-2014:***REMOVED***"

usage() {
    cat <<EOF
Usage:
  ./data/download_data.sh pq_mov                    # Full HdM-HDR-2023 PQ ProRes .mov (12.8 GB, resumable)
  ./data/download_data.sh pq_frames [start] [count] # Slice of HdM-HDR-2023 PQ 16-bit TIFF frames (default: 185254, 120)
  ./data/download_data.sh exr [clip] [count]        # Linear EXR clip from HdM-HDR-2014 (default: beerfest_lightshow_01, all)

Recommended EXR clips for temporal flicker tests:
  beerfest_lightshow_01 (94 frames), fireplace_01 (491), carousel_fireworks_01 (439), bistro_01 (151), smith_welding (1102)
EOF
}

cmd="${1:-}"
case "$cmd" in
    pq_mov)
        OUT="$SCRIPT_DIR/hdm_hdr_2023_pq"
        mkdir -p "$OUT"
        FILE="HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_ProRes_422_HQ.mov"
        echo "Downloading $FILE (12.8 GB) into $OUT/..."
        curl -fL -C - --user "$FTP_AUTH" \
            "$FTP_HOST/HdM_HDR_2023_Color-Graded-for-HDR_PQ/$FILE" \
            -o "$OUT/$FILE"
        ;;
    pq_frames)
        START="${2:-185254}"
        COUNT="${3:-120}"
        OUT="$SCRIPT_DIR/hdm_hdr_2023_pq_frames"
        mkdir -p "$OUT"
        echo "Downloading $COUNT PQ TIFF frames starting at $START into $OUT/..."
        for ((i=0; i<COUNT; i++)); do
            idx=$((START + i))
            fname="HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit_${idx}.tif"
            curl -fsSL -C - --user "$FTP_AUTH" \
                "$FTP_HOST/HdM_HDR_2023_Color-Graded-for-HDR_PQ/$fname" \
                -o "$OUT/$fname"
        done
        echo "Done."
        ;;
    exr)
        CLIP="${2:-beerfest_lightshow_01}"
        MAX_FRAMES="${3:-0}"
        OUT="$SCRIPT_DIR/$CLIP"
        mkdir -p "$OUT"
        echo "Listing $CLIP..."
        FILES=()
        while IFS= read -r line; do
            FILES+=("$line")
        done < <(curl -fsSL --list-only --user "$FTP_AUTH" \
            "$FTP_HOST/HdM-HDR-2014_Original-HDR-Camera-Footage/$CLIP/" | grep '\.exr$' | sort)
        TOTAL="${#FILES[@]}"
        if [[ "$MAX_FRAMES" -gt 0 && "$MAX_FRAMES" -lt "$TOTAL" ]]; then
            TOTAL="$MAX_FRAMES"
        fi
        echo "Downloading $TOTAL EXR frames into $OUT/..."
        for ((i=0; i<TOTAL; i++)); do
            fname="${FILES[$i]}"
            curl -fsSL -C - --user "$FTP_AUTH" \
                "$FTP_HOST/HdM-HDR-2014_Original-HDR-Camera-Footage/$CLIP/$fname" \
                -o "$OUT/$fname"
        done
        echo "Done."
        ;;
    *)
        usage
        exit 1
        ;;
esac
