# Reinhard Tone Mapping in CUDA (HDR Video + Temporal Stabilization)

CENG587 HDR Imaging project implementing Reinhard et al. (2002) Global & Local (Dodging & Burning) tone mapping on CPU and CUDA, extended to real-time HDR video (`HDM-HDR-2023`) with global and local temporal flicker reduction.

## Build

```bash
# On Linux GPU machine (CUDA)
make

# On Mac / CPU-only machine (local dev & testing)
make cpu

# Optional live GLFW/OpenGL viewer (requires GLFW + OpenGL)
make viewer
```

## Third-Party Headers

Place these two single-header libraries into `third_party/`:
- `tinyexr.h` (https://github.com/syoyo/tinyexr)
- `stb_image_write.h` (https://github.com/nothings/stb)

## Dataset (Run on GPU Server)

```bash
./data/download_data.sh pq_mov                        # Full HdM-HDR-2023 PQ ProRes .mov (12.8 GB)
./data/download_data.sh pq_frames 185254 120          # 120-frame slice of HdM-HDR-2023 PQ TIFFs
./data/download_data.sh exr beerfest_lightshow_01 94  # Linear EXR sequence (great for flicker tests)
```

## TODO Order

- [x] 1. Drop `tinyexr.h` and `stb_image_write.h` into `third_party/`.
- [ ] 2. Implement `io.cpp` (EXR sequence loader, FFmpeg HDR video reader & MP4 writer, synthetic HDR test generator).
- [ ] 3. Implement `reinhard_cpu.cpp` (Global + Local multi-scale separable Gaussian + temporal smoothing).
- [ ] 4. Implement `reinhard_cuda.cu` (persistent GPU buffers, log-avg reduction, shared-mem separable Gaussian, local scale selection, temporal EMA/interp, CUDA-event timers).
- [ ] 5. Implement `main.cpp` CLI (`--verify`, `--bench`, `--split`, `--csv`, optional `--live` GLFW preview).
- [ ] 6. Test locally with `make cpu` on synthetic clip, then verify & benchmark on remote Linux GPU server with HDM-HDR-2023 clips.
- [ ] 7. Implement `plot_results.py` to generate speedup & temporal flicker figures.
