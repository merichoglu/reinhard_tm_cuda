#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
FTP="ftp://hdr-2014.hdm-stuttgart.de"
AUTH="HdM-HDR-2014:***REMOVED***"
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

download_pq() {
    local start="${1:-190000}" count="${2:-60}" name="${3:-hdm_hdr_2023_pq_sample}"
    local tmp="$DIR/tmp_pq_$start" out="$DIR/$name.mov"
    mkdir -p "$tmp"
    for ((i = 0; i < count; i++)); do
        local idx=$((start + i))
        local f="HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit_${idx}.tif"
        printf "\r[%d/%d] %s" "$((i + 1))" "$count" "$f"
        fetch "$FTP/HdM_HDR_2023_Color-Graded-for-HDR_PQ/$f" "$tmp/$f" 12441782
    done
    printf "\n"
    ffmpeg -y -v error -framerate 24 -start_number "$start" \
        -i "$tmp/HdM_HDR_2023_VideoDisco_BT.2100_PQ_BT.2020_TIFF_RGB_16_bit_%06d.tif" \
        -frames:v "$count" -vf setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc \
        -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le \
        -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc -movflags +write_colr "$out"
    rm -rf "$tmp"
}

case "${1:-all}" in
    all)     download_exr beerfest_lightshow_01 94; download_pq 190000 60 ;;
    exr)     download_exr "${2:-beerfest_lightshow_01}" "${3:-0}" ;;
    pq_clip) download_pq "${2:-190000}" "${3:-60}" "${4:-hdm_hdr_2023_pq_sample}" ;;
    *)       echo "Usage: bash data/download_data.sh [all | exr <clip> [count] | pq_clip [start] [count] [name]]"; exit 1 ;;
esac
