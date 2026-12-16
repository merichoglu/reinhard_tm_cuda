#!/usr/bin/env bash
set -euo pipefail

# Download helper for HdM-HDR-2023 and HdM-HDR-2014 FTP server.
# Source: https://hdm-stuttgart.de/vmlab/hdm-hdr-2023/

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FTP_HOST="ftp://hdr-2014.hdm-stuttgart.de"
FTP_AUTH="HdM-HDR-2014:***REMOVED***"
CURL_OPTS=(--disable-epsv --connect-timeout 15 --speed-time 15 --speed-limit 1024)

file_size() {
    if stat -f%z "$1" >/dev/null 2>&1; then
        stat -f%z "$1"
    else
        stat -c%s "$1"
    fi
}

fetch_file() {
    local url="$1"
    local dst="$2"
    local expected="${3:-0}"

    if [[ -f "$dst" && "$expected" -gt 0 ]]; then
        local cur
        cur="$(file_size "$dst")"
        if [[ "$cur" -eq "$expected" ]]; then
            return 0
        fi
        if [[ "$cur" -gt "$expected" ]]; then
            rm -f "$dst"
        fi
    fi

    local attempt
    for attempt in 1 2 3 4 5; do
        local rc=0
        curl -fsSL "${CURL_OPTS[@]}" -C - --user "$FTP_AUTH" "$url" -o "$dst" || rc=$?
        if [[ "$rc" -eq 0 ]]; then
            if [[ "$expected" -eq 0 ]]; then
                return 0
            fi
            local cur
            cur="$(file_size "$dst")"
            if [[ "$cur" -eq "$expected" ]]; then
                return 0
            fi
            echo "  size mismatch ($cur != $expected), retrying..." >&2
            rm -f "$dst"
        else
            if [[ "$rc" -eq 6 ]]; then
                return 6
            fi
            echo "  attempt $attempt failed for $(basename "$dst"), retrying..." >&2
            sleep 2
        fi
    done

    echo "Failed to download $url after 5 attempts." >&2
    return 1
}

download_exr_clip() {
    local clip="$1"
    local max_frames="${2:-0}"
    local out="$SCRIPT_DIR/$clip"
    mkdir -p "$out"

    echo "Listing $clip..."
    local listing
    listing="$(curl -fsSL "${CURL_OPTS[@]}" --user "$FTP_AUTH" \
        "$FTP_HOST/HdM-HDR-2014_Original-HDR-Camera-Footage/$clip/" | tr -d '\r')"

    local names=()
    local sizes=()
    while read -r _ _ _ _ sz _ _ _ fname; do
        if [[ "$fname" == *.exr ]]; then
            names+=("$fname")
            sizes+=("$sz")
        fi
    done <<< "$(printf '%s\n' "$listing" | sort -k9)"

    local total="${#names[@]}"
    if [[ "$total" -eq 0 ]]; then
        echo "No EXR files found for $clip." >&2
        return 1
    fi
    if [[ "$max_frames" -gt 0 && "$max_frames" -lt "$total" ]]; then
        total="$max_frames"
    fi

    echo "Downloading $total EXR frames into $out/..."
    local i
    for ((i = 0; i < total; i++)); do
        local fname="${names[$i]}"
        local expected="${sizes[$i]}"
        printf "\r  [%d/%d] %s" "$((i + 1))" "$total" "$fname"
        fetch_file \
            "$FTP_HOST/HdM-HDR-2014_Original-HDR-Camera-Footage/$clip/$fname" \
            "$out/$fname" \
            "$expected"
    done
    printf "\nDone: %s (%d frames)\n" "$out" "$total"
}

download_pq_clip() {
    local start="${1:-190000}"
    local count="${2:-60}"
    local out_name="${3:-hdm_hdr_2023_pq_sample}"
    local tmp_dir="$SCRIPT_DIR/tmp_pq_${start}"
    local out_mov="$SCRIPT_DIR/${out_name}.mov"
    mkdir -p "$tmp_dir"

    echo "Downloading $count HdM-HDR-2023 PQ 16-bit TIFF frames (start $start)..."
    local i
    for ((i = 0; i < count; i++)); do
        local idx=$((start + i))
        local fname="HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit_${idx}.tif"
        printf "\r  [%d/%d] %s" "$((i + 1))" "$count" "$fname"
        fetch_file \
            "$FTP_HOST/HdM_HDR_2023_Color-Graded-for-HDR_PQ/$fname" \
            "$tmp_dir/$fname" \
            12441782
    done
    printf "\n"

    if command -v ffmpeg >/dev/null 2>&1; then
        echo "Packing PQ TIFF frames into $out_mov..."
        ffmpeg -y -v error \
            -framerate 24 -start_number "$start" \
            -i "$tmp_dir/HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit_%06d.tif" \
            -frames:v "$count" \
            -vf setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc \
            -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le \
            -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc \
            -movflags +write_colr \
            "$out_mov"
        rm -rf "$tmp_dir"
        echo "Done: $out_mov (raw TIFFs deleted to save disk space)"
    else
        echo "ffmpeg not found; left raw TIFF frames in $tmp_dir"
    fi
}

download_pq_mov() {
    local out="$SCRIPT_DIR/hdm_hdr_2023_pq"
    mkdir -p "$out"
    local fname="HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_ProRes_422_HQ.mov"
    echo "Downloading $fname (12.8 GB, resumable) into $out/..."
    fetch_file \
        "$FTP_HOST/HdM_HDR_2023_Color-Graded-for-HDR_PQ/$fname" \
        "$out/$fname" \
        12836367832
    echo "Done: $out/$fname"
}

usage() {
    cat <<EOF
Usage:
  bash data/download_data.sh                         # Download default test set (beerfest EXR 94 frames + HdM-HDR-2023 PQ 60-frame .mov)
  bash data/download_data.sh exr [clip] [count]      # Linear EXR clip from HdM-HDR-2014
  bash data/download_data.sh pq_clip [start] [count] # Slice of HdM-HDR-2023 PQ TIFFs packed into a 10-bit PQ .mov
  bash data/download_data.sh pq_mov                  # Full HdM-HDR-2023 PQ ProRes .mov (12.8 GB, resumable)
EOF
}

cmd="${1:-all}"
case "$cmd" in
    all)
        download_exr_clip beerfest_lightshow_01 94
        download_pq_clip 190000 60
        ;;
    exr)
        download_exr_clip "${2:-beerfest_lightshow_01}" "${3:-0}"
        ;;
    pq_clip)
        download_pq_clip "${2:-190000}" "${3:-60}" "${4:-hdm_hdr_2023_pq_sample}"
        ;;
    pq_mov)
        download_pq_mov
        ;;
    -h|--help)
        usage
        ;;
    *)
        usage
        exit 1
        ;;
esac
