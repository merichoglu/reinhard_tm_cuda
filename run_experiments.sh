#!/usr/bin/env bash
set -euo pipefail

# Download -> test -> delete experiment loop for low-disk (~4 GB) CUDA machines.
# Saves CSVs, plots, and split-screen comparison MP4s under results/<clip>/.

make cuda

run_clip() {
    local name="$1"
    local input="$2"
    shift 2
    local extra=("$@")

    local out="results/$name"
    mkdir -p "$out"
    echo "=== $name ==="

    {
        echo "Clip: $name ($input)"
        ./reinhard_tm -i "$input" --frames 5 --mode 3 --verify ${extra[@]+"${extra[@]}"}
        ./reinhard_tm -i "$input" --frames 15 --mode 3 --bench ${extra[@]+"${extra[@]}"}
    } | tee "$out/summary.txt"

    ./reinhard_tm -i "$input" --cpu --frames 15 --mode 3 --csv "$out/cpu_local.csv" ${extra[@]+"${extra[@]}"}

    ./reinhard_tm -i "$input" --cuda --mode 0 --csv "$out/m0_global.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" --cuda --mode 1 --csv "$out/m1_global_t.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" --cuda --mode 2 --csv "$out/m2_local.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"
    ./reinhard_tm -i "$input" --cuda --mode 3 --csv "$out/m3_local_t.csv" ${extra[@]+"${extra[@]}"} | tee -a "$out/summary.txt"

    ./reinhard_tm -i "$input" --cuda --mode 1 --split -o "$out/split_global.mp4" ${extra[@]+"${extra[@]}"}
    ./reinhard_tm -i "$input" --cuda --mode 3 --split -o "$out/split_local.mp4" ${extra[@]+"${extra[@]}"}

    if python3 -c "import matplotlib" >/dev/null 2>&1; then
        python3 plot_results.py \
            --global-csv "$out/m0_global.csv" \
            --global-t-csv "$out/m1_global_t.csv" \
            --local-csv "$out/m2_local.csv" \
            --local-t-csv "$out/m3_local_t.csv" \
            --cpu-csv "$out/cpu_local.csv" \
            --gpu-csv "$out/m3_local_t.csv" \
            --out-dir "$out"
    else
        echo "matplotlib not installed; plot later with plot_results.py on $out"
    fi
}

# 1. beerfest_lightshow_01 (94 linear EXR frames, ~500 MB)
bash data/download_data.sh exr beerfest_lightshow_01 94
run_clip beerfest_lightshow_01 data/beerfest_lightshow_01 --key 0.09
rm -rf data/beerfest_lightshow_01

# 2. fireplace_01 (120 linear EXR frames, ~640 MB)
bash data/download_data.sh exr fireplace_01 120
run_clip fireplace_01 data/fireplace_01
rm -rf data/fireplace_01

# 3. HdM-HDR-2023 VideoDisco PQ slice (120 frames -> ~1.6 GB peak, ~120 MB .mov)
bash data/download_data.sh pq_clip 190000 120 hdm_hdr_2023_pq_190000
run_clip hdm_hdr_2023_pq_190000 data/hdm_hdr_2023_pq_190000.mov
rm -f data/hdm_hdr_2023_pq_190000.mov

echo "All experiments complete. Outputs are in results/"
