#!/usr/bin/env bash
set -euo pipefail

make cuda

run_clip() {
    local name="$1" input="$2"
    shift 2
    local extra=("$@") out="results/$name"
    mkdir -p "$out"

    ./reinhard_tm -i "$input" --frames 15 -m 3 --bench ${extra[@]+"${extra[@]}"} | tee "$out/summary.txt"
    ./reinhard_tm -i "$input" --cpu --frames 15 -m 3 --csv "$out/cpu_local.csv" ${extra[@]+"${extra[@]}"}

    ./reinhard_tm -i "$input" -m 0 --csv "$out/m0_global.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" -m 1 --csv "$out/m1_global_t.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" -m 2 --csv "$out/m2_local.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" -m 3 --csv "$out/m3_local_t.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"

    ./reinhard_tm -i "$input" -m 1 --split -o "$out/split_global.mp4" ${extra[@]+"${extra[@]}"}
    ./reinhard_tm -i "$input" -m 3 --split -o "$out/split_local.mp4" ${extra[@]+"${extra[@]}"}

    if python3 -c "import matplotlib" >/dev/null 2>&1; then
        python3 plot_results.py \
            --global-csv "$out/m0_global.csv" --global-t-csv "$out/m1_global_t.csv" \
            --local-csv "$out/m2_local.csv" --local-t-csv "$out/m3_local_t.csv" \
            --cpu-csv "$out/cpu_local.csv" --gpu-csv "$out/m3_local_t.csv" --out-dir "$out"
    fi
}

bash data/download_data.sh exr beerfest_lightshow_01 94
run_clip beerfest_lightshow_01 data/beerfest_lightshow_01 --key 0.09
rm -rf data/beerfest_lightshow_01

bash data/download_data.sh exr fireplace_01 120
run_clip fireplace_01 data/fireplace_01
rm -rf data/fireplace_01

bash data/download_data.sh pq_clip 190000 120 hdm_hdr_2023_pq_190000
run_clip hdm_hdr_2023_pq_190000 data/hdm_hdr_2023_pq_190000.mov
rm -f data/hdm_hdr_2023_pq_190000.mov
