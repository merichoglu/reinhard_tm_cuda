#!/usr/bin/env bash
set -euo pipefail

make cuda

DATA_DIR="${DATA_DIR:-/tmp/reinhard_tm_data}"
export DATA_DIR
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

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
        python3 scripts/plot_results.py \
            --global-csv "$out/m0_global.csv" --global-t-csv "$out/m1_global_t.csv" \
            --local-csv "$out/m2_local.csv" --local-t-csv "$out/m3_local_t.csv" \
            --cpu-csv "$out/cpu_local.csv" --gpu-csv "$out/m3_local_t.csv" --out-dir "$out"
    fi
}

bash scripts/download_data.sh graded_clip beerfest_lightshow 101973 240 beerfest_lightshow_01
run_clip beerfest_lightshow_01 "$DATA_DIR/beerfest_lightshow_01.mov" --key 0.09
rm -f "$DATA_DIR/beerfest_lightshow_01.mov"

bash scripts/download_data.sh graded_clip fireplace 92047 240 fireplace_01
run_clip fireplace_01 "$DATA_DIR/fireplace_01.mov"
rm -f "$DATA_DIR/fireplace_01.mov"

bash scripts/download_data.sh graded_clip smith_welding 248520 240 smith_welding
run_clip smith_welding "$DATA_DIR/smith_welding.mov" --key 0.09
rm -f "$DATA_DIR/smith_welding.mov"

bash scripts/download_data.sh graded_clip carousel_fireworks 94903 240 carousel_fireworks_06
run_clip carousel_fireworks_06 "$DATA_DIR/carousel_fireworks_06.mov" --key 0.09
rm -f "$DATA_DIR/carousel_fireworks_06.mov"

bash scripts/download_data.sh pq_clip 190000 240 hdm_hdr_2023_pq_190000
run_clip hdm_hdr_2023_pq_190000 "$DATA_DIR/hdm_hdr_2023_pq_190000.mov"
rm -f "$DATA_DIR/hdm_hdr_2023_pq_190000.mov"
