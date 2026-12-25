# Reinhard Tone Mapping in CUDA

Real-time Reinhard et al. (2002) tone mapping for 1080p HDR video on CPU and CUDA, with temporal stabilization against flicker. CENG 587 High Dynamic Range Imaging project. The slides are in [slides/rh_global_tm.key](slides/rh_global_tm.key).

The program implements four modes, selected with `-m`.

| Mode | Operator | Temporal behavior |
| --- | --- | --- |
| 0 | Global | Each frame on its own |
| 1 | Global | Log-space EMA (exponential moving average) on exposure and white point, reset on scene cuts |
| 2 | Local (dodging and burning) | Each frame on its own |
| 3 | Local (dodging and burning) | Mode 1 exposure smoothing, plus per-pixel smoothing of the local adaptation with a motion weight |

## Method

### Global operator (modes 0 and 1)

Each frame computes the log-average luminance ℓ_t = (1/N) Σ ln(δ + L_w), scales luminance by a / e^ℓ, and compresses it with the white burn-out curve L_d = L (1 + L / L_white²) / (1 + L). L_white is the brightest scaled pixel. Color is restored with (C_w / L_w)^s L_d (s = 0.8) and then sRGB encoding.

Mode 1 replaces the per-frame exposure with a smoothed one.

- ℓ̃_t = β ℓ̃_{t−1} + (1 − β) ℓ_t, with β = exp(−Δt / τ), Δt = 1 / fps and τ = 0.5 s. At 24 FPS β ≈ 0.92, so each frame moves the exposure 8 percent toward its own value.
- The white point is smoothed with the same β on linear values.
- If |ℓ_t − ℓ̃_{t−1}| > 1.0 (the frame is more than e ≈ 2.7× brighter or darker than the smoothed exposure), both values restart from the current frame. This handles scene cuts with no delay, but strong strobes can also trigger it.

τ = 0.5 s and the 1.0 threshold are fixed defaults in `reinhard.h`. They were not tuned.

### Local operator (modes 2 and 3)

The local operator follows the dodging-and-burning scheme of Reinhard et al. (2002). It blurs the scaled luminance at 9 Gaussian scales (σ₀ = 0.35, ratio 1.6), picks for each pixel the largest scale whose center-surround difference stays below ε = 0.05 (φ = 8), and maps L_d = L / (1 + V₁*). Consecutive scales share blurs because α₂ = 1.6 α₁.

Mode 3 adds two things on top of the mode 1 exposure smoothing.

- The scale choice blends continuously between the two neighbouring scales, so a pixel does not jump between discrete scales from frame to frame.
- V₁* is smoothed over time per pixel with weight β · exp(−d² / (2 · 0.25²)), where d is the change in log luminance at that pixel. A pixel that changes a lot (motion) gets little smoothing, which prevents ghosting at moving edges.

### CUDA pipeline

Per frame, the float RGB frame is copied to the GPU, and 256 blocks reduce the log-sum and max luminance in double precision. The host then sums the 256 partial results and runs the exposure update. This step is a few scalar operations, so it stays on the CPU. Finally, one thread per pixel applies the tone curve, color and sRGB encoding, and the 8-bit result is copied back. The local modes add separable Gaussian kernels (horizontal and vertical, kernel in constant memory) and a per-pixel scale-selection kernel. GPU buffers are allocated once per video. The build uses `--fmad=false`, so GPU rounding matches the CPU reference, and in the benchmark the 8-bit outputs differ by at most 1.

## Build

```bash
make       # CUDA build (needs nvcc), produces ./reinhard_tm
make cpu   # CPU-only build, no CUDA needed
```

The program reads EXR frame folders or video files through `ffmpeg`/`ffprobe`, and PQ (BT.2100) input is decoded to linear light. It links against zlib, and TinyEXR is vendored in `third_party/`.

## Usage

```bash
./reinhard_tm -i <exr_dir | video> [-o out.mp4] [-m 0..3] [--cpu | --cuda]
              [--split] [--bench] [--csv frames.csv] [--frames N] [--key a]
```

- `--split` writes a split-screen video. The left half is the non-temporal mode and the right half is the temporal mode.
- `--bench` runs CPU and CUDA on the same frames and reports times, speedup and the largest output difference.
- `--csv` writes per-frame raw and smoothed log-average luminance, frame time and mean pixel delta.
- `--key` sets the key value a (default 0.18).

`run_experiments.sh` reproduces everything in `results/`. For each clip, it downloads a 240-frame segment, runs the benchmark, all four modes and both split-screen videos, plots the curves, and deletes the clip again. Peak disk use stays low this way, because the lab machine had a 5 GB quota.

```bash
bash run_experiments.sh
```

## Data

The project uses five 240-frame segments (10 s at 24 FPS, 1920x1080) of graded HDR video in BT.2100 PQ from the HdM-HDR datasets of Stuttgart Media University. Four come from HdM-HDR-2014 (beerfest_lightshow, fireplace, smith_welding, carousel_fireworks) and one from HdM-HDR-2023 (VideoDisco). The dark night clips use `--key 0.09`. `data/download_data.sh` fetches them from the HdM FTP server. HdM gives access on request, so set your own credentials first.

```bash
export HDM_USER=<your HdM-HDR FTP user>
export HDM_PASS=<your HdM-HDR FTP password>
```

## Results

All runs used a CENG lab computer (İNEK) with an Intel Xeon E-2224 CPU @ 3.40 GHz, an NVIDIA Quadro P2200 and 16 GB of RAM.

The first table gives the CUDA frame rate, averaged over all 240 frames.

| Clip | Mode 0 | Mode 1 | Mode 2 | Mode 3 |
| --- | --- | --- | --- | --- |
| beerfest_lightshow_01 | 136.7 | 137.9 | 54.6 | 54.1 |
| carousel_fireworks_06 | 131.9 | 137.5 | 54.6 | 54.2 |
| fireplace_01 | 132.8 | 133.7 | 54.1 | 54.6 |
| hdm_hdr_2023_pq_190000 | 139.1 | 140.0 | 55.5 | 54.9 |
| smith_welding | 135.2 | 134.5 | 51.3 | 53.2 |

The second table gives the time per frame in Mode 3, single-thread CPU against CUDA, over the first 15 frames.

| Clip | CPU (ms) | CUDA (ms) | Speedup |
| --- | --- | --- | --- |
| beerfest_lightshow_01 | 1217.5 | 18.4 | 66.0x |
| carousel_fireworks_06 | 1207.9 | 18.9 | 63.9x |
| fireplace_01 | 1237.1 | 18.5 | 66.7x |
| hdm_hdr_2023_pq_190000 | 1197.4 | 18.1 | 66.3x |
| smith_welding | 1267.3 | 18.0 | 70.2x |

Mode 1 lowers exposure jitter by 41 to 90 percent compared with Mode 0. Jitter is the mean of |ℓ_t − ℓ_{t−1}| over frames where the raw ℓ changes by at most 1.0. The reductions are 89.7% (smith_welding), 87.0% (carousel_fireworks_06), 64.2% (fireplace_01), 49.1% (hdm_hdr_2023_pq_190000) and 41.3% (beerfest_lightshow_01). Each `results/<clip>/` folder holds the per-frame CSVs, `summary.txt`, the plots and the split-screen videos.

## Reference

E. Reinhard, M. Stark, P. Shirley and J. Ferwerda. Photographic Tone Reproduction for Digital Images. ACM Transactions on Graphics (SIGGRAPH 2002), 21(3), 267 to 276, 2002.
