# Reinhard Tone Mapping in CUDA

CENG587 HDR Imaging project implementing Reinhard (2002) Global and Local (dodging and burning) tone mapping on CPU and CUDA for real-time HDR video with temporal flicker reduction.

## Build

```bash
make      # CUDA build on Linux GPU machine
make cpu  # CPU-only build (no nvcc required)
```

## Usage

```bash
# Low-disk download -> test -> delete experiment loop (stays under ~1.6 GB peak)
bash run_experiments.sh

# Manual single-clip commands
./reinhard_tm -i data/beerfest_lightshow_01 -m 3 --bench --frames 15
./reinhard_tm -i data/beerfest_lightshow_01 -m 3 --split -o split_local.mp4
./reinhard_tm -i data/hdm_hdr_2023_pq_sample.mov -m 3 --csv out.csv -o out.mp4
```

Modes (`-m`): `0` global, `1` global temporal, `2` local, `3` local temporal.
