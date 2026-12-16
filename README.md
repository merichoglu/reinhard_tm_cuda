# Reinhard Tone Mapping in CUDA (HDR Video and Temporal Stabilization)

CENG587 HDR Imaging project implementing Reinhard et al. (2002) Global and Local (Dodging and Burning) tone mapping on CPU and CUDA, extended to real-time HDR video (`HDM-HDR-2023`) with global and local temporal flicker reduction.

## Build

```bash
# On Linux GPU machine (CUDA)
make

# On Mac or CPU-only machine
make cpu

# Optional live GLFW/OpenGL viewer (requires GLFW and OpenGL)
make viewer
```

## Dataset (Run on GPU Server)

```bash
bash data/download_data.sh                         # Default set: beerfest EXR (94 frames) + HdM-HDR-2023 PQ sample .mov (60 frames)
bash data/download_data.sh exr beerfest_lightshow_01 94
bash data/download_data.sh pq_clip 190000 60       # Slice of HdM-HDR-2023 PQ TIFFs packed into a 10-bit PQ .mov
bash data/download_data.sh pq_mov                  # Full HdM-HDR-2023 PQ ProRes .mov (12.8 GB, resumable)
```

## Usage

```bash
# Run full download -> test -> delete experiment loop (stays under ~1.6 GB peak disk)
bash run_experiments.sh

# Verify CUDA matches CPU output
./reinhard_tm -i synthetic --frames 10 --mode 3 --verify

# Benchmark CPU vs CUDA (total ms, Gaussian ms, FPS, speedup)
./reinhard_tm -i data/beerfest_lightshow_01 --mode 3 --bench

# Export split-screen comparison (temporal OFF left, temporal ON right)
./reinhard_tm -i data/beerfest_lightshow_01 --mode 3 --split -o local_split.mp4

# Log per-frame metrics for all four modes
./reinhard_tm -i data/beerfest_lightshow_01 --mode 0 --csv m0.csv -o m0.mp4
./reinhard_tm -i data/beerfest_lightshow_01 --mode 1 --csv m1.csv -o m1.mp4
./reinhard_tm -i data/beerfest_lightshow_01 --mode 2 --csv m2.csv -o m2.mp4
./reinhard_tm -i data/beerfest_lightshow_01 --mode 3 --csv m3.csv -o m3.mp4

# Generate temporal stability and speedup plots
python3 plot_results.py --global-csv m0.csv --global-t-csv m1.csv --local-csv m2.csv --local-t-csv m3.csv --out-dir plots

# Live playback (after `make viewer`, press 0-3 to switch modes, Q/Esc to quit)
./reinhard_tm -i data/beerfest_lightshow_01 --mode 3 --live
```

## Status

- [x] 1. Add `tinyexr.h` (v1.0.9) and `stb_image_write.h` to `third_party/`.
- [x] 2. Implement `io.cpp` (EXR sequence loader, FFmpeg PQ/HLG video reader and MP4 writer, synthetic HDR clip).
- [x] 3. Implement `reinhard_cpu.cpp` (Global, Local multi-scale separable Gaussian, Global and Local temporal modes).
- [x] 4. Implement `reinhard_cuda.cu` (persistent GPU buffers, block reduction, shared-memory separable Gaussian, local scale blending and temporal EMA, CUDA-event timers).
- [x] 5. Implement `main.cpp` CLI (`--verify`, `--bench`, `--split`, `--csv`, optional `--live` GLFW preview) and `plot_results.py`.
- [ ] 6. Compile with `make cuda` on the Linux GPU server, run `--verify` and `--bench`, and collect results on HdM-HDR-2023 clips.
