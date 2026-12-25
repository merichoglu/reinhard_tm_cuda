#!/usr/bin/env bash
set -euo pipefail

DIR="${DATA_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data}"
FTP="ftp://hdr-2014.hdm-stuttgart.de"
# HdM hands out FTP access on request, so the credentials are not stored in the repo.
AUTH="${HDM_USER:?set HDM_USER to your HdM-HDR FTP user}:${HDM_PASS:?set HDM_PASS to your HdM-HDR FTP password}"
CURL=(curl -fsSL --disable-epsv --connect-timeout 15 --speed-time 15 --speed-limit 1024 --user "$AUTH")

fsize() { stat -f%z "$1" 2>/dev/null || stat -c%s "$1"; }

fetch() {
    local url="$1" dst="$2" exp="${3:-0}"
    if [[ -f "$dst" && "$exp" -gt 0 && "$(fsize "$dst")" -eq "$exp" ]]; then return 0; fi
    local a rc
    for a in 1 2 3 4 5; do
        rc=0
        "${CURL[@]}" -C - "$url" -o "$dst" || rc=$?
        if [[ "$rc" -eq 0 && ("$exp" -eq 0 || "$(fsize "$dst")" -eq "$exp") ]]; then return 0; fi
        [[ "$rc" -eq 6 ]] && return 6
        rm -f "$dst"
        sleep 2
    done
    echo "Failed: $url" >&2
    return 1
}

download_exr() {
    local clip="$1" max="${2:-0}" out="$DIR/$1"
    mkdir -p "$out"
    local listing names=() sizes=()
    listing="$("${CURL[@]}" "$FTP/HdM-HDR-2014_Original-HDR-Camera-Footage/$clip/" | tr -d '\r')"
    while read -r _ _ _ _ sz _ _ _ f; do
        [[ "$f" == *.exr ]] && { names+=("$f"); sizes+=("$sz"); }
    done <<< "$(printf '%s\n' "$listing" | sort -k9)"
    local n="${#names[@]}"
    [[ "$max" -gt 0 && "$max" -lt "$n" ]] && n="$max"
    for ((i = 0; i < n; i++)); do
        printf "\r[%d/%d] %s" "$((i + 1))" "$n" "${names[$i]}"
        fetch "$FTP/HdM-HDR-2014_Original-HDR-Camera-Footage/$clip/${names[$i]}" "$out/${names[$i]}" "${sizes[$i]}"
    done
    printf "\n"
}

download_pq_seq() {
    local remote_dir="$1" prefix="$2" start="$3" count="$4" name="$5"
    local tmp="$DIR/tmp_pq_${name}_${start}" out="$DIR/$name.mov"
    mkdir -p "$tmp"
    local jobs=0
    for ((i = 0; i < count; i++)); do
        local idx
        idx=$(printf '%06d' "$((start + i))")
        local f="${prefix}_${idx}.tif"
        fetch "$FTP/$remote_dir/$f" "$tmp/$f" 12441782 &
        jobs=$((jobs + 1))
        # Wait for the whole batch of 4: `wait -n` needs bash 4.3, and macOS ships bash 3.2.
        if [[ "$jobs" -ge 4 ]]; then
            wait
            jobs=0
        fi
    done
    wait
    ffmpeg -y -v error -framerate 24 -start_number "$start" \
        -i "$tmp/${prefix}_%06d.tif" \
        -frames:v "$count" -vf setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc \
        -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le \
        -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc -movflags +write_colr "$out"
    rm -rf "$tmp"
}

download_pq() {
    local start="${1:-190000}" count="${2:-60}" name="${3:-hdm_hdr_2023_pq_sample}"
    download_pq_seq "HdM_HDR_2023_Color-Graded-for-HDR_PQ" "HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit" "$start" "$count" "$name"
}

download_graded() {
    local clip="$1" start="$2" count="${3:-240}" name="${4:-$1}"
    download_pq_seq "HdM-HDR-2014_Color-Graded-for-HDR/$clip" "$clip" "$start" "$count" "$name"
}

case "${1:-all}" in
    all)         download_exr beerfest_lightshow_01 94; download_pq 190000 60 ;;
    exr)         download_exr "${2:-beerfest_lightshow_01}" "${3:-0}" ;;
    pq_clip)     download_pq "${2:-190000}" "${3:-60}" "${4:-hdm_hdr_2023_pq_sample}" ;;
    graded_clip) download_graded "$2" "$3" "${4:-240}" "${5:-$2}" ;;
    *)           echo "Usage: bash scripts/download_data.sh [all | exr <clip> [count] | pq_clip [start] [count] [name] | graded_clip <clip> <start> [count] [name]]"; exit 1 ;;
esac
